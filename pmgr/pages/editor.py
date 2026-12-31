"""Página: editor"""

import os
import json
import warnings
import traceback
from datetime import datetime, timedelta, date

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import plotly.express as px
import streamlit as st
import yfinance as yf
import requests
from io import StringIO

from pmgr.components import (
    _render_split_notice,
)
from pmgr.config import (
    CASH_TICKER,
    _today_mx,
    _txns_fingerprint,
    is_mxn_ticker,
    quote_ccy,
)
from pmgr.data import (
    FX_MISSING,
    UNIVERSE,
    fetch_live_prices,
    fetch_range_data,
)
from pmgr.engine import (
    TXN_LABELS,
    TXN_TYPES,
    _CASH_TYPES,
    _push_undo,
    _split_label,
    adjusted_transactions_df,
    compute_realized_pnl,
    holdings_df,
    portfolio_pnl,
    transactions_df,
)
from pmgr.pages.pnl_panel import SUBTAB_APORTACIONES, render_contrib_panel
from pmgr.storage import (
    _persisted_state,
    _remember_last_portfolio,
    apply_portfolio_data,
    delete_portfolio,
    list_portfolios,
    load_portfolio,
    save_portfolio,
)
from pmgr.theme import (
    C_BLUE,
    C_CYAN,
    C_DIM,
    C_GOLD,
    C_GREEN,
    C_MUTED,
    C_PURPLE,
    C_RED,
    C_TEXT,
    C_TEXT2,
    FONT_MONO,
    RGB_GOLD,
    RGB_GREEN,
    RGB_TEXT,
    section,
    empty_state,
    money,
    md_safe,
)


# ─────────────────────────────────────────────────────────────
# CSV BACKUP / RESTORE
# ─────────────────────────────────────────────────────────────

CSV_COLUMNS = ["Ticker", "Type", "Shares", "Price", "Date", "Notes"]


def transactions_to_csv(txns: list[dict]) -> str:
    if not txns:
        return ",".join(CSV_COLUMNS) + "\n"
    df = pd.DataFrame(txns)
    for col in CSV_COLUMNS:
        if col not in df.columns:
            df[col] = ""
    cols = CSV_COLUMNS + (["MXN"] if "MXN" in df.columns and df["MXN"].notna().any() else [])   # pesos de depósitos/retiros
    return df[cols].to_csv(index=False)


def csv_rebalance_to_transactions(content: bytes, txn_date: str | None = None) -> tuple[list[dict], list[str]]:
    """
    Convierte el CSV del plan de rebalanceo (generado por _render_rebalance_result)
    en transacciones para el log.

    Columnas esperadas del CSV de rebalanceo:
      Ticker, Acción (BUY/SELL/HOLD), Precio, Acciones, Delta ($), ...

    Las filas con Acción=HOLD se ignoran automáticamente.
    """
    try:
        df = pd.read_csv(pd.io.common.BytesIO(content))
    except Exception as e:
        return [], [f"No se pudo leer el CSV: {e}"]

    # Normalizar nombres de columna
    df.columns = [c.strip() for c in df.columns]
    col_map = {c.lower(): c for c in df.columns}

    # Detectar columnas con varios nombres posibles
    def _find_col(candidates):
        for c in candidates:
            if c in col_map:
                return col_map[c]
        return None

    ticker_col  = _find_col(["ticker", "emisora", "symbol", "activo"])
    action_col  = _find_col(["acción", "accion", "action", "tipo", "type", "operación", "operacion"])
    price_col   = _find_col(["precio", "price", "precio merc.", "precio merc"])
    shares_col  = _find_col(["acciones", "shares", "títulos", "titulos", "qty"])

    missing = []
    if not ticker_col:  missing.append("Ticker")
    if not action_col:  missing.append("Acción/Action")
    if not price_col:   missing.append("Precio/Price")
    if not shares_col:  missing.append("Acciones/Shares")

    if missing:
        return [], [f"Columnas no encontradas: {', '.join(missing)}. "
                    f"Columnas disponibles: {', '.join(df.columns.tolist())}"]

    use_date = txn_date or str(_today_mx())
    errors, rows = [], []

    for i, row in df.iterrows():
        line = i + 2

        ticker = str(row[ticker_col]).strip().upper()
        if not ticker or ticker == "NAN":
            continue

        action_raw = str(row[action_col]).strip().upper()
        if action_raw in ("HOLD", "—", "-", ""):
            continue  # ignorar silenciosamente

        if action_raw in ("BUY", "COMPRA", "COMPRAR", "B", "C", "1"):
            txn_type = "BUY"
        elif action_raw in ("SELL", "VENTA", "VENDER", "S", "V", "-1"):
            txn_type = "SELL"
        else:
            errors.append(f"Fila {line}: Acción '{action_raw}' no reconocida, omitida.")
            continue

        try:
            shares = abs(float(str(row[shares_col]).replace(",", "").replace("$", "")))
            if shares < 1e-6:
                errors.append(f"Fila {line}: {ticker} — acciones = 0, omitida.")
                continue
        except Exception:
            errors.append(f"Fila {line}: {ticker} — valor de acciones inválido, omitida.")
            continue

        try:
            price = abs(float(str(row[price_col]).replace(",", "").replace("$", "")))
        except Exception:
            errors.append(f"Fila {line}: {ticker} — precio inválido, se usará 0.")
            price = 0.0

        rows.append({
            "Ticker": ticker,
            "Type":   txn_type,
            "Shares": round(shares, 8),
            "Price":  round(price, 4),
            "Date":   use_date,
            "Notes":  "Importado desde plan de rebalanceo",
        })

    return rows, errors


_TYPE_ALIASES = {
    **{k: "BUY"  for k in ("BUY", "COMPRA", "C", "B", "1")},
    **{k: "SELL" for k in ("SELL", "VENTA", "V", "S", "-1")},
    **{k: "ADJUSTMENT" for k in ("ADJUSTMENT", "AJUSTE", "ADJ")},
    **{k: "DIVIDEND"   for k in ("DIVIDEND", "DIVIDENDO", "DIV")},
    **{k: "DEPOSIT"    for k in ("DEPOSIT", "DEPOSITO", "DEPÓSITO")},
    **{k: "WITHDRAW"   for k in ("WITHDRAW", "RETIRO", "WITHDRAWAL")},
}


def csv_to_transactions(content: bytes) -> tuple[list[dict], list[str]]:
    try:
        df = pd.read_csv(pd.io.common.BytesIO(content))
    except Exception as e:
        return [], [f"No se pudo leer el CSV: {e}"]

    df.columns = [c.strip() for c in df.columns]
    rename_map = {
        "ticker":"Ticker","symbol":"Ticker","emisora":"Ticker",
        "type":"Type","tipo":"Type","accion":"Type","acción":"Type",
        "shares":"Shares","titulos":"Shares","títulos":"Shares","cantidad":"Shares","qty":"Shares",
        "price":"Price","precio":"Price","costo":"Price","avgcost":"Price","avg_cost":"Price",
        "date":"Date","fecha":"Date",
        "notes":"Notes","notas":"Notes","nota":"Notes",
        "mxn":"MXN","monto mxn":"MXN","pesos":"MXN","monto en pesos":"MXN",
    }
    df.rename(columns={c: rename_map.get(c.lower(), c) for c in df.columns}, inplace=True)

    errors, rows = [], []
    for i, row in df.iterrows():
        line = i + 2
        ticker = str(row.get("Ticker","")).strip().upper()
        if not ticker or ticker == "NAN":
            errors.append(f"Fila {line}: Ticker vacío, omitida.")
            continue
        raw_type = str(row.get("Type","BUY")).strip().upper()
        if raw_type in ("", "NAN"):
            raw_type = "BUY"
        txn_type = _TYPE_ALIASES.get(raw_type)
        if txn_type is None:
            errors.append(f"Fila {line}: tipo '{raw_type}' no reconocido, omitida."); continue
        try:
            shares = float(str(row.get("Shares",0)).replace(",", "") or 0)
            if shares != shares:   # NaN
                shares = 0.0
            if shares < 0 or (shares == 0 and txn_type not in _CASH_TYPES):
                errors.append(f"Fila {line}: Shares ≤ 0, omitida."); continue
        except Exception:
            errors.append(f"Fila {line}: Shares inválido, omitida."); continue
        try:
            price = float(str(row.get("Price",0)).replace("$","").replace(",",""))
        except Exception:
            price = 0.0
        try:
            parsed = pd.to_datetime(str(row.get("Date","")), errors="coerce")
            txn_date = parsed.strftime("%Y-%m-%d") if pd.notna(parsed) else str(_today_mx())
        except Exception:
            txn_date = str(_today_mx())
        notes = str(row.get("Notes","")).strip()
        if notes.lower() == "nan": notes = ""
        new_row = {"Ticker":ticker,"Type":txn_type,"Shares":shares,
                   "Price":price,"Date":txn_date,"Notes":notes}
        if txn_type in ("DEPOSIT", "WITHDRAW") and "MXN" in df.columns:      # monto en pesos (opcional)
            try:
                mxn = float(str(row.get("MXN", "")).replace("$", "").replace(",", ""))
            except Exception:
                mxn = 0.0
            if mxn == mxn and mxn > 0:                                       # vacío / NaN / 0 = sin capturar
                new_row["MXN"] = mxn
        rows.append(new_row)
    return rows, errors


def _logo_url(ticker: str) -> str:
    """URL del logo para usar en st.column_config.ImageColumn."""
    return f"https://assets.parqet.com/logos/symbol/{ticker.upper()}"


def _render_splits_panel() -> None:
    section("SPLITS DE ACCIONES")
    st.caption(
        "La app detecta los splits con yfinance y convierte tus transacciones anteriores a "
        "unidades post-split **solo al calcular**: tu log guardado no se modifica. "
        "Si yfinance no trae un split (o lo trae mal), agrégalo abajo; se combina con lo "
        "detectado sin duplicarse.")
    raw = transactions_df()
    if raw.empty:
        st.info("Agrega transacciones primero.")
        return
    adj = adjusted_transactions_df()
    info = adj.attrs.get("split_info", [])
    if info:
        st.dataframe(
            pd.DataFrame([{
                "Ticker": r["Ticker"], "Fecha": r["Date"].strftime("%Y-%m-%d"),
                "Split": _split_label(r["Factor"]), "Fuente": r["Source"],
                "Transacciones ajustadas": r["Txns"],
            } for r in info]),
            hide_index=True, width="stretch")
    else:
        st.success("Ningún split afecta tus transacciones: no se ajustó nada.")
    missing = st.session_state.get("_splits_unavailable") or []
    if missing:
        st.warning("Sin datos de splits de yfinance para: " + ", ".join(missing)
                   + ". Si alguno tuvo un split, agrégalo en la tabla manual.")

    section("TABLA MANUAL (RESPALDO)")
    st.caption(
        "Factor = títulos nuevos por cada título viejo: **8** para un split 8:1, **0.1** para un "
        "split inverso 1:10. Si yfinance ya trae ese split en la misma fecha, el manual lo "
        "corrige; con factor **1** se desactiva ese split detectado (p. ej. si ya editaste a mano "
        "esas transacciones a unidades post-split).")
    cur = st.session_state.get("manual_splits") or []
    base = pd.DataFrame(cur if cur else [], columns=["Ticker", "Date", "Factor"])
    base["Date"] = pd.to_datetime(base["Date"], errors="coerce")
    ed = st.data_editor(
        base, num_rows="dynamic", width="stretch", key="manual_splits_editor",
        column_config={
            "Ticker": st.column_config.TextColumn("Ticker", width="small"),
            "Date":   st.column_config.DateColumn("Fecha del split"),
            "Factor": st.column_config.NumberColumn("Factor", min_value=0.0001, format="%.4f"),
        })
    if st.button("💾 Guardar splits manuales", key="save_manual_splits", width="stretch"):
        rows, bad = [], 0
        for _, r in ed.iterrows():
            t = str(r.get("Ticker") or "").strip().upper()
            if not t and pd.isna(r.get("Date")) and pd.isna(r.get("Factor")):
                continue
            try:
                f = float(r.get("Factor"))
                ok = bool(t) and pd.notna(r.get("Date")) and np.isfinite(f) and f > 0
            except Exception:
                ok = False
            if ok:
                rows.append({"Ticker": t, "Date": pd.Timestamp(r["Date"]).strftime("%Y-%m-%d"),
                             "Factor": f})
            else:
                bad += 1
        st.session_state["manual_splits"] = rows
        st.session_state.pop("manual_splits_editor", None)
        st.session_state["_flash"] = ("✅ Splits manuales guardados"
                                      + (f" ({bad} fila{'s' if bad != 1 else ''} incompleta"
                                         f"{'s' if bad != 1 else ''} omitida{'s' if bad != 1 else ''})."
                                         if bad else "."))
        st.rerun()


def tab_editor() -> None:
    _render_split_notice()
    # ── Layout: panel izquierdo (archivos + nueva txn) | derecho (log + pesos) ──
    col_left, col_right = st.columns([1, 2], gap="large")

    with col_left:
        # ── Gestión de archivos ───────────────────────────────
        section("GESTIÓN DE ARCHIVOS")
        saved = list_portfolios()
        sel   = st.selectbox("Portafolio:", ["── Nuevo ──"] + saved)
        c1, c2 = st.columns(2)
        with c1:
            if st.button("📂 Cargar", width="stretch"):
                if sel != "── Nuevo ──":
                    data = load_portfolio(sel)
                    if data:
                        apply_portfolio_data(data, sel)
                        st.session_state["_flash"] = f"📂 Cargado: {sel}"
                        st.rerun()
        with c2:
            with st.popover("🗑️ Eliminar", width="stretch",
                            disabled=(sel == "── Nuevo ──")):
                st.warning(f"¿Eliminar **{sel}** definitivamente? También se borra de GitHub.")
                if st.button("Sí, eliminar", type="primary", key="confirm_del_pf"):
                    delete_portfolio(sel)
                    if st.session_state.get("portfolio_name") == sel:
                        st.session_state["portfolio_name"] = ""   # evita que el autoguardado lo recree
                    st.session_state["_flash"] = f"🗑️ Eliminado: {sel}"
                    st.rerun()

        st.divider()
        if "pname_in" not in st.session_state:
            st.session_state["pname_in"] = st.session_state.get("portfolio_name", "")
        pname       = st.text_input("Nombre:", key="pname_in")
        bench_input = st.text_input("Benchmark:", value=st.session_state.get("benchmark","SPY"))
        if st.button("💾 Guardar", width="stretch", type="primary"):
            if pname.strip():
                st.session_state["portfolio_name"] = pname.strip()
                st.session_state["benchmark"]      = bench_input.strip().upper()
                save_portfolio(
                    name=pname.strip(),
                    transactions=st.session_state.get("transactions", []),
                    target_weights=st.session_state.get("target_weights", {}),
                    benchmark=bench_input.strip().upper(),
                )
                st.session_state["_last_saved_fp"] = _txns_fingerprint(_persisted_state())
                _remember_last_portfolio(pname.strip())
                st.success("Guardado ✓ — a partir de ahora los cambios se guardan solos.")
            else:
                st.warning("Ingresa un nombre primero.")
        if st.session_state.get("portfolio_name"):
            _saved_at = st.session_state.get("_last_saved_at")
            st.caption("☁️ Guardado automático activo"
                       + (f" · último guardado {_saved_at}" if _saved_at else ""))
        else:
            st.caption("⚠️ Ponle nombre y presiona Guardar: sin nombre los cambios no se guardan.")

        st.divider()

        # ── Backup / Restore CSV ──────────────────────────────
        section("BACKUP / RESTAURAR")

        # Export
        txns_now = st.session_state.get("transactions", [])
        if txns_now:
            csv_bytes = transactions_to_csv(txns_now).encode("utf-8")
            pname_dl  = st.session_state.get("portfolio_name", "portafolio") or "portafolio"
            st.download_button(
                label="⬇️  Exportar transacciones (.csv)",
                data=csv_bytes,
                file_name=f"{pname_dl}_txns_{datetime.now().strftime('%Y%m%d')}.csv",
                mime="text/csv",
                width="stretch",
                help="Guarda una copia de seguridad de todas tus transacciones.",
            )
        else:
            st.caption("Sin transacciones que exportar.")

        # Import
        uploaded = st.file_uploader(
            "📤 Importar CSV de transacciones:",
            type=["csv"],
            key="csv_uploader",
            help=(
                "Columnas esperadas: Ticker, Type (BUY/SELL), Shares, Price, Date, Notes.\n"
                "También acepta variantes en español: Emisora, Tipo, Títulos, Precio, Fecha."
            ),
        )
        if uploaded is not None:
            import_mode = st.radio(
                "Al importar:",
                ["Reemplazar todo el log", "Añadir al log existente"],
                horizontal=True,
                key="csv_import_mode",
            )
            if st.button("📥 Confirmar importación", width="stretch", type="primary",
                         key="csv_confirm"):
                new_txns, errs = csv_to_transactions(uploaded.read())

                if errs:
                    for e in errs[:5]:
                        st.warning(e)
                    if len(errs) > 5:
                        st.warning(f"… y {len(errs)-5} advertencias más.")

                if new_txns:
                    _push_undo("importar CSV")
                    if import_mode == "Reemplazar todo el log":
                        st.session_state["transactions"] = new_txns
                        st.success(f"✅ {len(new_txns)} transacciones importadas (log reemplazado).")
                    else:
                        existing = st.session_state.get("transactions", [])
                        st.session_state["transactions"] = existing + new_txns
                        st.success(
                            f"✅ {len(new_txns)} transacciones añadidas "
                            f"(total: {len(existing)+len(new_txns)})."
                        )
                    st.rerun()
                else:
                    st.error("No se importó ninguna fila válida. Revisa el formato del CSV.")

        # ── Importar desde plan de rebalanceo ────────────────
        st.divider()
        section("IMPORTAR PLAN DE REBALANCEO")
        st.caption(
            "Sube el CSV que descargaste desde la pestaña **Rebalanceo** "
            "para registrar todas las operaciones en el log automáticamente."
        )

        reb_file = st.file_uploader(
            "📋 CSV del plan de rebalanceo:",
            type=["csv"],
            key="reb_csv_uploader",
            help="El archivo que descargaste con el botón '⬇️ Descargar plan (.csv)'",
        )

        if reb_file is not None:
            # Preview rápida del archivo
            preview_bytes = reb_file.read()
            reb_file.seek(0) if hasattr(reb_file, "seek") else None

            try:
                preview_df = pd.read_csv(pd.io.common.BytesIO(preview_bytes))
                st.caption(f"Archivo leído: {len(preview_df)} filas, columnas: {', '.join(preview_df.columns.tolist())}")
            except Exception:
                st.warning("No se pudo previsualizar el archivo.")

            reb_date = st.date_input(
                "Fecha de ejecución de las operaciones:",
                value=_today_mx(),
                key="reb_import_date",
                help="Fecha en que ejecutaste las órdenes en tu broker.",
            )

            if st.button("📥 Importar al log de transacciones", type="primary",
                         width="stretch", key="reb_import_btn"):
                new_txns, errs = csv_rebalance_to_transactions(
                    preview_bytes, txn_date=str(reb_date)
                )

                if errs:
                    for e_msg in errs[:5]:
                        st.warning(e_msg)
                    if len(errs) > 5:
                        st.warning(f"… y {len(errs)-5} advertencias más.")

                if new_txns:
                    _push_undo("importar plan de rebalanceo")
                    existing = st.session_state.get("transactions", [])
                    st.session_state["transactions"] = existing + new_txns
                    st.success(
                        f"✅ {len(new_txns)} operación(es) del rebalanceo añadidas al log. "
                        f"Total de transacciones: {len(existing) + len(new_txns)}."
                    )
                    # Mostrar preview de lo que se importó
                    preview_imported = pd.DataFrame(new_txns)
                    st.dataframe(
                        preview_imported,
                        column_config={
                            "Ticker": st.column_config.TextColumn("Ticker", width="small"),
                            "Type":   st.column_config.TextColumn("Tipo",   width="small"),
                            "Shares": st.column_config.NumberColumn("Acciones", format="%.5f"),
                            "Price":  st.column_config.NumberColumn("Precio",   format="$%.2f"),
                            "Date":   st.column_config.TextColumn("Fecha"),
                            "Notes":  st.column_config.TextColumn("Notas"),
                        },
                        hide_index=True,
                        width="stretch",
                    )
                    st.rerun()
                else:
                    st.error(
                        "No se pudo importar ninguna operación. "
                        "Verifica que el archivo sea el CSV del plan de rebalanceo."
                    )

        st.divider()

        # ── Formulario nueva transacción ──────────────────────
        section("REGISTRAR TRANSACCIÓN")
        _form_types = {"Compra 🟢": "BUY", "Venta 🔴": "SELL", "Dividendo 💵": "DIVIDEND",
                       "Depósito ⇣": "DEPOSIT", "Retiro ⇡": "WITHDRAW"}
        txn_type_lbl = st.radio("Tipo:", list(_form_types), horizontal=True, key="txn_type")
        tipo    = _form_types[txn_type_lbl]
        is_sell = tipo == "SELL"
        is_cash = tipo in _CASH_TYPES

        pos_now = holdings_df()
        held_list = pos_now["Ticker"].tolist() if not pos_now.empty else []
        if tipo in ("DEPOSIT", "WITHDRAW"):
            txn_ticker = CASH_TICKER
            st.caption("Movimiento de efectivo en tu cuenta del broker (no afecta posiciones).")
        else:
            # Tus posiciones primero; también se puede escribir cualquier ticker
            opts = list(dict.fromkeys(held_list + UNIVERSE))
            txn_ticker = st.selectbox(
                "Ticker:", opts, key="txn_ticker", accept_new_options=True,
                help="Escribe cualquier símbolo de Yahoo Finance si no aparece en la lista.",
            )
            txn_ticker = (txn_ticker or "").strip().upper()
            if is_mxn_ticker(txn_ticker):
                st.info("🇲🇽 **Cotiza en pesos (MXN).** Captura el precio y los dividendos en **pesos**, tal como "
                        "aparecen en tu broker: la app los convierte a dólares con el tipo de cambio de la fecha "
                        "de la operación. El portafolio se muestra siempre en USD.")

        ccy_t   = quote_ccy(txn_ticker) if tipo not in ("DEPOSIT", "WITHDRAW") else "USD"
        sym_t   = "MX$" if ccy_t == "MXN" else "$"
        pos_row      = pos_now[pos_now["Ticker"] == txn_ticker] if not pos_now.empty else pd.DataFrame()
        owned_now    = float(pos_row["Shares"].iloc[0]) if not pos_row.empty else 0.0

        if is_sell and owned_now > 0:
            st.markdown(
                f"<div style='font-size:0.72rem;color:{C_MUTED};font-family:{FONT_MONO};"
                f"margin-bottom:4px;'>Tienes <b style='color:{C_TEXT}'>{owned_now:.6f}</b> títulos — venta rápida:</div>",
                unsafe_allow_html=True)
            qb1, qb2, qb3, qb4 = st.columns(4)
            pcts = [(qb1,"25%",0.25),(qb2,"50%",0.50),(qb3,"75%",0.75),(qb4,"100% 🔴",1.0)]
            for col, label, pct in pcts:
                with col:
                    if st.button(label, key=f"qsell_{pct}", width="stretch"):
                        st.session_state["_txn_sh_val"] = round(owned_now * pct, 8)
                        st.rerun()

        # Tras confirmar: limpiar campos (debe hacerse antes de crear los widgets)
        if st.session_state.pop("_txn_reset", False):
            st.session_state["txn_sh"] = 0.0
            st.session_state["txn_px"] = 0.0
            st.session_state["txn_amt"] = 0.0
            st.session_state["txn_mxn"] = 0.0
            st.session_state["txn_notes"] = ""
        # Los botones rápidos escriben directo en el estado del campo (antes de crearlo)
        if "_txn_sh_val" in st.session_state:
            st.session_state["txn_sh"] = float(st.session_state.pop("_txn_sh_val"))
        if "_txn_px_val" in st.session_state:
            st.session_state["txn_px"] = float(st.session_state.pop("_txn_px_val"))

        if is_cash:
            txn_shares = 0.0
            txn_price = st.number_input(f"Monto ({ccy_t}):" if ccy_t == "MXN" else "Monto ($USD):",
                                        min_value=0.0, step=1.0,
                                        format="%.2f", key="txn_amt")
            txn_mxn = 0.0
            if tipo in ("DEPOSIT", "WITHDRAW"):
                txn_mxn = st.number_input(
                    "Monto en pesos (MXN):", min_value=0.0, step=10.0, format="%.2f", key="txn_mxn",
                    help="Los pesos que realmente " + ("depositaste" if tipo == "DEPOSIT" else "retiraste") +
                         " (de ahí sale tu P&L en pesos y la parte cambiaria). Si lo dejas en 0 queda sin capturar: "
                         "la app NO lo rellena con el tipo de cambio de hoy.")
                if txn_mxn > 0 and txn_price > 0:
                    st.caption(f"Tipo de cambio implícito: {txn_mxn / txn_price:,.4f} MXN por USD.")
                elif txn_price > 0:
                    st.caption("Sin monto en pesos: el P&L y la XIRR en MXN quedarán sin calcular hasta que lo captures.")
        else:
            tc1, tc2 = st.columns(2)
            with tc1:
                txn_shares = st.number_input("Títulos:", min_value=0.0, step=0.001,
                                             format="%.6f", key="txn_sh")
            with tc2:
                txn_price = st.number_input(f"Precio ({ccy_t}):" if ccy_t == "MXN" else "Precio ($):",
                                            min_value=0.0, step=0.01, format="%.4f", key="txn_px")
            _lp = fetch_live_prices((txn_ticker,)).get(txn_ticker, {}) if txn_ticker else {}
            live_px = _lp.get("price_native", _lp.get("price", 0)) or 0     # .MX: en pesos, como se captura
            if live_px > 0:
                if st.button(f"↧ Usar precio de mercado ({sym_t}{live_px:,.2f})", key="txn_use_mkt"):
                    st.session_state["_txn_px_val"] = round(float(live_px), 4)
                    st.rerun()
        txn_date  = st.date_input("Fecha:", value=_today_mx(), key="txn_dt")
        txn_notes = st.text_input("Notas (opcional):", key="txn_notes")

        # Preview del impacto ANTES de confirmar
        monto = txn_price if is_cash else txn_shares * txn_price
        if monto > 0:
            color_prev = {"BUY": C_GREEN, "SELL": C_RED, "DIVIDEND": C_CYAN,
                          "DEPOSIT": C_BLUE, "WITHDRAW": C_PURPLE}[tipo]
            pct_pos = f" ({txn_shares/owned_now:.0%} de tu posición)" if is_sell and owned_now > 0 else ""
            _what = (f"{TXN_LABELS[tipo]} de <b style='color:{C_TEXT}'>{txn_ticker}</b>" if tipo == "DIVIDEND"
                     else TXN_LABELS[tipo] if is_cash
                     else f"{TXN_LABELS[tipo]} &nbsp;·&nbsp; {txn_shares:.6f} títulos de "
                          f"<b style='color:{C_TEXT}'>{txn_ticker}</b>{pct_pos} &nbsp;·&nbsp; @ {sym_t}{txn_price:.4f}")
            st.markdown(f"""
<div style="background:rgba({RGB_TEXT},0.04);border-radius:10px;
            padding:12px 14px;margin-top:8px;font-family:{FONT_MONO};
            font-size:0.85rem;border:1px solid rgba({RGB_TEXT},0.07);">
  <span style="color:{color_prev};font-weight:700;">{_what}</span>
  <br><span style="color:{C_TEXT2};">Monto total: </span>
  <b style="color:{color_prev};">{sym_t}{monto:,.2f}{" MXN" if ccy_t == "MXN" else ""}</b>
</div>""", unsafe_allow_html=True)

        if st.button("✅ Confirmar Transacción", width="stretch", type="primary"):
            valid = txn_ticker and (monto > 0 if is_cash else (txn_shares > 0 and txn_price > 0))
            if valid:
                if is_sell:
                    # Tolerancia para permitir vender exactamente lo que se tiene
                    if txn_shares > owned_now + 1e-4:
                        st.error(
                            f"No puedes vender {txn_shares:.6f} de {txn_ticker}. "
                            f"Solo tienes {owned_now:.6f} títulos. "
                            f"Usa el botón **100%** para liquidar la posición completa."
                        )
                        st.stop()
                    if abs(txn_shares - owned_now) < 1e-4:
                        txn_shares = owned_now

                txns = list(st.session_state.get("transactions", []))
                _new_txn = {
                    "Ticker": txn_ticker,
                    "Type":   tipo,
                    "Shares": txn_shares,
                    "Price":  txn_price,
                    "Date":   str(txn_date),
                    "Notes":  txn_notes.strip(),
                }
                if tipo in ("DEPOSIT", "WITHDRAW") and txn_mxn > 0:       # pesos del movimiento (opcional)
                    _new_txn["MXN"] = float(txn_mxn)
                txns.append(_new_txn)
                st.session_state["transactions"] = txns
                st.session_state["_flash"] = (
                    f"✅ {TXN_LABELS[tipo]}: {sym_t}{monto:,.2f}" if is_cash
                    else f"✅ {TXN_LABELS[tipo]}: {txn_shares:.6f} × {txn_ticker} @ {sym_t}{txn_price:.4f}")
                st.session_state["_txn_reset"] = True
                st.rerun()
            else:
                st.warning("Completa todos los campos (títulos y precio > 0, o monto > 0).")


    # ── Panel derecho ─────────────────────────────────────────
    with col_right:
        _sub_labels = ["📋 Log de Transacciones", "📊 Posiciones Actuales", SUBTAB_APORTACIONES,
                       "🔄 Sincronizar con Broker", "🎯 Pesos Objetivo", "✂️ Splits"]
        _sub_default = st.session_state.pop("_portfolio_subtab", None)      # p. ej. «Corregir» desde Performance
        (sub_tab_txn, sub_tab_pos, sub_tab_contrib, sub_tab_sync, sub_tab_tw, sub_tab_split) = st.tabs(
            _sub_labels, default=_sub_default if _sub_default in _sub_labels else None
        )

        # ── Sub-tab: Log de transacciones ─────────────────────
        with sub_tab_txn:
            txns_df = transactions_df()
            if txns_df.empty:
                empty_state("Aún no hay transacciones", "Usa el formulario de la izquierda para registrar tu primera compra.", "🧾")
            else:
                st.caption(f"{len(txns_df)} transacciones registradas")

                # Tabla editable del log
                txns_edit = txns_df.copy()
                txns_edit["Date"] = pd.to_datetime(txns_edit["Date"], errors="coerce")

                st.caption("Tipos: BUY compra · SELL venta · ADJUSTMENT ajuste de broker "
                           "(Títulos = reales, Precio = costo promedio) · DIVIDEND / DEPOSIT / "
                           "WITHDRAW (monto en Precio, Títulos = 0)")
                if txns_df["Ticker"].map(is_mxn_ticker).any():
                    st.caption("💱 **Moneda del Precio:** tickers **.MX → pesos (MXN)**; el resto y el efectivo "
                               "(CASH) → dólares (USD). Los .MX se convierten a USD con el tipo de cambio de su fecha.")
                if "MXN" not in txns_edit.columns:
                    txns_edit["MXN"] = float("nan")
                edited_txns = st.data_editor(
                    txns_edit[["Ticker", "Type", "Shares", "Price", "Date", "Notes", "MXN"]],
                    column_config={
                        "Ticker": st.column_config.TextColumn("Ticker", width="small"),
                        "Type":   st.column_config.SelectboxColumn("Tipo", options=TXN_TYPES, width="small"),
                        "Shares": st.column_config.NumberColumn("Títulos",   format="%.6f", min_value=0),
                        "Price":  st.column_config.NumberColumn(
                            "Precio ($ / MX$)", format="%.4f", min_value=0,
                            help="Tickers .MX en pesos (MXN); los demás y CASH en dólares (USD)."),
                        "Date":   st.column_config.DateColumn("Fecha"),
                        "Notes":  st.column_config.TextColumn("Notas"),
                        "MXN":    st.column_config.NumberColumn(
                            "Monto MXN", format="%.2f", min_value=0,
                            help="Solo para depósitos y retiros: los pesos que realmente movió ese depósito/retiro "
                                 "(vacío = sin capturar; no se rellena con el tipo de cambio de hoy)."),
                    },
                    num_rows="dynamic",
                    width="stretch",
                    key="txns_editor",
                )

                col_apply, col_clear, col_undo = st.columns(3)
                with col_apply:
                    if st.button("✅ Aplicar cambios al log", width="stretch"):
                        rows = edited_txns.dropna(subset=["Ticker"]).copy()
                        rows["Ticker"] = rows["Ticker"].astype(str).str.strip().str.upper()
                        rows = rows[rows["Ticker"] != ""]
                        rows["Type"]   = rows["Type"].fillna("BUY").astype(str).str.upper()
                        rows["Shares"] = pd.to_numeric(rows["Shares"], errors="coerce").fillna(0.0)
                        rows["Price"]  = pd.to_numeric(rows["Price"],  errors="coerce").fillna(0.0)
                        rows["Notes"]  = rows["Notes"].fillna("").astype(str)
                        rows["Date"] = rows["Date"].apply(
                            lambda x: x.strftime("%Y-%m-%d") if pd.notnull(x) else str(_today_mx())
                        )
                        _push_undo("editar el log")
                        _recs = rows.to_dict("records")
                        for _r in _recs:                      # MXN solo en depósitos/retiros y nunca como NaN
                            _m = pd.to_numeric(_r.get("MXN"), errors="coerce")
                            if _r["Type"] in ("DEPOSIT", "WITHDRAW") and pd.notna(_m) and _m > 0:
                                _r["MXN"] = float(_m)
                            else:
                                _r.pop("MXN", None)
                        st.session_state["transactions"] = _recs
                        st.session_state.pop("txns_editor", None)
                        st.session_state["_flash"] = "✅ Log actualizado."
                        st.rerun()
                with col_clear:
                    with st.popover("🗑️ Borrar todo el log", width="stretch"):
                        st.warning(f"Se borrarán las {len(txns_df)} transacciones. "
                                   "Podrás deshacerlo con ↩ mientras no cierres la app.")
                        if st.button("Sí, borrar todo", type="primary", key="confirm_clear_log"):
                            _push_undo("borrar el log")
                            st.session_state["transactions"] = []
                            st.rerun()
            undo = st.session_state.get("_txns_undo")
            if undo:
                with (col_undo if not txns_df.empty else st.container()):
                    if st.button(f"↩ Deshacer ({undo['what']})", width="stretch",
                                 key="undo_txns"):
                        st.session_state["transactions"] = undo["txns"]
                        st.session_state.pop("_txns_undo", None)
                        st.session_state.pop("txns_editor", None)
                        st.session_state["_flash"] = "↩ Cambio deshecho."
                        st.rerun()

        # ── Sub-tab: Posiciones derivadas ─────────────────────
        with sub_tab_pos:
            hdf = holdings_df()
            if hdf.empty:
                st.info("Sin posiciones. Agrega transacciones primero.")
            else:
                st.caption("Calculado automáticamente desde el log (costo promedio ponderado)")
                prices_pos   = fetch_live_prices(hdf["Ticker"].tolist())
                _pnl_pos     = compute_realized_pnl(adjusted_transactions_df())
                _real_map_pos = _pnl_pos["by_ticker"]
                nav_pos = 0.0
                pos_rows = []
                for _, r in hdf.iterrows():
                    t   = r["Ticker"]
                    sh  = float(r["Shares"])
                    ac  = float(r["AvgCost"])
                    px  = prices_pos.get(t, {}).get("price", 0.0)
                    vm  = sh * px
                    nav_pos += vm
                    real_pnl = _real_map_pos.get(t, {}).get("realized_pnl", 0.0)
                    unreal   = vm - sh * ac
                    pos_rows.append({
                        "Ticker":          t,
                        "Títulos":         sh,
                        "Cto. Prom. $":    ac,
                        "Invertido $":     sh * ac,
                        "Precio Actual":   px,
                        "Valor Merc. $":   vm,
                        "P&L No Real. $":  unreal,
                        "P&L Realizado $": real_pnl,
                        "P&L Total $":     unreal + real_pnl,
                        "P&L %":           (px - ac) / ac * 100 if ac > 0 else 0.0,
                    })

                df_pos = pd.DataFrame(pos_rows)
                df_pos["% Cartera"] = df_pos["Valor Merc. $"] / nav_pos * 100 if nav_pos > 0 else 0.0

                # Mini-gráfica de ~3 meses por fila (base 100); si Yahoo no responde, la columna queda vacía
                _spark = {}
                try:
                    _h6 = fetch_range_data(tuple(sorted(hdf["Ticker"].tolist())), "6M")
                    for _t in df_pos["Ticker"]:
                        if _t in _h6.columns:
                            _s3 = _h6[_t].dropna().tail(63)
                            if len(_s3) >= 5:
                                _st = max(1, len(_s3) // 40)
                                _spark[_t] = [round(float(v), 2) for v in (_s3 / _s3.iloc[0] * 100).iloc[::_st]]
                except Exception:
                    _spark = {}
                if _spark:
                    df_pos.insert(1, "Tendencia", df_pos["Ticker"].map(_spark))

                st.dataframe(
                    df_pos,
                    column_config={
                        "Ticker":          st.column_config.TextColumn("Ticker", width="small"),
                        "Tendencia":       st.column_config.LineChartColumn(
                            "3 meses", width="small", help="Precio de los últimos ~3 meses (base 100)"),
                        "Títulos":         st.column_config.NumberColumn(format="%.5f"),
                        "Cto. Prom. $":    st.column_config.NumberColumn(format="$%.4f"),
                        "Invertido $":     st.column_config.NumberColumn(format="$%.2f"),
                        "Precio Actual":   st.column_config.NumberColumn(format="$%.2f"),
                        "Valor Merc. $":   st.column_config.NumberColumn(format="$%.2f"),
                        "P&L No Real. $":  st.column_config.NumberColumn(
                            "P&L Abierto",  format="$%+.2f",
                            help="Ganancia/pérdida latente de la posición actual"),
                        "P&L Realizado $": st.column_config.NumberColumn(
                            "P&L Realizado", format="$%+.2f",
                            help="Ganancia/pérdida ya cobrada por ventas parciales pasadas"),
                        "P&L Total $":     st.column_config.NumberColumn(
                            "P&L Total",    format="$%+.2f",
                            help="Abierto + Realizado"),
                        "P&L %":           st.column_config.NumberColumn(format="%+.2f%%"),
                        "% Cartera":       st.column_config.ProgressColumn(
                            format="%.1f%%", min_value=0, max_value=100),
                    },
                    hide_index=True,
                    width="stretch",
                )

                # ── Posiciones cerradas ────────────────────────────────
                closed_rows = []
                open_tickers = set(hdf["Ticker"].tolist())
                for t, info in _real_map_pos.items():
                    if t not in open_tickers and info["is_closed"] and info["shares_sold"] > 0:
                        closed_rows.append({
                            "Ticker":       t,
                            "Acciones vend.": info["shares_sold"],
                            "Ingresos $":   info["proceeds"],
                            "Costo base $": info["cost_sold"],
                            "P&L Real. $":  info["realized_pnl"],
                            "P&L Real. %":  info["realized_pnl"] / info["cost_sold"] * 100
                                            if info["cost_sold"] > 0 else 0.0,
                        })

                if closed_rows:
                    st.markdown("<br>", unsafe_allow_html=True)
                    st.markdown(
                        "<div style='font-size:0.62rem;font-weight:700;letter-spacing:2px;"
                        f"color:{C_DIM};text-transform:uppercase;font-family:{FONT_MONO};"
                        "margin-bottom:6px;'>POSICIONES CERRADAS (P&L REALIZADO)</div>",
                        unsafe_allow_html=True)
                    df_closed = pd.DataFrame(closed_rows).sort_values(
                        "P&L Real. $", ascending=False)
                    st.dataframe(
                        df_closed,
                        column_config={
                            "Ticker":         st.column_config.TextColumn("Ticker", width="small"),
                            "Acciones vend.": st.column_config.NumberColumn(format="%.5f"),
                            "Ingresos $":     st.column_config.NumberColumn(format="$%.2f"),
                            "Costo base $":   st.column_config.NumberColumn(format="$%.2f"),
                            "P&L Real. $":    st.column_config.NumberColumn(
                                "P&L Realizado", format="$%+.2f"),
                            "P&L Real. %":    st.column_config.NumberColumn(
                                "Retorno", format="%+.2f%%"),
                        },
                        hide_index=True,
                        width="stretch",
                    )
                    total_closed_pnl = sum(r["P&L Real. $"] for r in closed_rows)
                    clr = C_GREEN if total_closed_pnl >= 0 else C_RED
                    st.markdown(
                        f"<div style='font-family:{FONT_MONO};font-size:0.82rem;"
                        f"color:{C_TEXT2};margin-top:4px;'>Total P&L realizado posiciones cerradas: "
                        f"<b style='color:{clr};'>{money(total_closed_pnl, signed=True, dec=2)}</b></div>",
                        unsafe_allow_html=True)

                total_real_pos = _pnl_pos["total_realized"]
                total_unreal_pos = sum(r["P&L No Real. $"] for r in pos_rows)
                st.caption(md_safe(
                    f"**NAV total:** ${nav_pos:,.2f}  ·  "
                    f"P&L abierto: **{money(total_unreal_pos, signed=True, dec=2)}**  ·  "
                    f"P&L realizado (total): **{money(total_real_pos, signed=True, dec=2)}**  ·  "
                    f"P&L combinado: **{money(total_unreal_pos + total_real_pos, signed=True, dec=2)}**"
                ))

        # ── Sub-tab: Aportaciones (depósitos y retiros, estimados corregibles, comparar con el broker) ──
        with sub_tab_contrib:
            _hdf_c = holdings_df()
            _live_c = fetch_live_prices(tuple(sorted(_hdf_c["Ticker"].tolist()))) if not _hdf_c.empty else {}
            _nav_c = sum(float(r["Shares"]) * _live_c.get(r["Ticker"], {}).get("price", 0) for _, r in _hdf_c.iterrows())
            _miss_c = [r["Ticker"] for _, r in _hdf_c.iterrows() if not _live_c.get(r["Ticker"], {}).get("price", 0)]
            render_contrib_panel(portfolio_pnl(_nav_c, adjusted_transactions_df(), _miss_c))

        # ── Sub-tab: Sincronizar con broker ───────────────────
        with sub_tab_sync:
            section("SINCRONIZAR POSICIONES DESDE BROKER")
            st.markdown(
                f'<div style="background:rgba({RGB_GOLD},0.08);border:1px solid rgba({RGB_GOLD},0.25);'
                'border-radius:10px;padding:12px 16px;margin-bottom:16px;font-size:0.82rem;'
                f'color:{C_TEXT2};">'
                f'⚡ <b style="color:{C_GOLD};">Corrección rápida sin tocar el historial.</b> '
                'Ingresa los títulos y costo promedio exactamente como los muestra tu broker. '
                'Se crea una transacción de tipo ADJUSTMENT que establece el estado correcto '
                'manteniendo todo el historial anterior intacto.'
                '</div>',
                unsafe_allow_html=True,
            )

            hdf_sync = holdings_df()
            existing_tickers = hdf_sync["Ticker"].tolist() if not hdf_sync.empty else []

            # Tabla editable: una fila por ticker actual + opción de agregar nuevos
            extra_sync = st.text_input(
                "Agregar tickers nuevos (coma):",
                placeholder="AAPL, MSFT",
                key="sync_extra_tickers",
                help="Tickers que están en tu broker pero aún no están en la app",
            )
            extra_sync_list = [t.strip().upper() for t in extra_sync.split(",") if t.strip()]
            sync_tickers = list(dict.fromkeys(existing_tickers + extra_sync_list))

            if sync_tickers:
                st.caption("Completa solo los tickers que necesitas corregir. Deja en blanco los que están bien.")

                sync_data = []
                for t in sync_tickers:
                    row = hdf_sync[hdf_sync["Ticker"] == t].iloc[0] if t in existing_tickers else None
                    sync_data.append({
                        "Ticker":             t,
                        "Títulos (broker)":   float(row["Shares"]) if row is not None else 0.0,
                        "Cto. Prom. (broker)":float(row["AvgCost"]) if row is not None else 0.0,
                        "Corregir":           False,
                    })

                sync_df_edit = pd.DataFrame(sync_data)
                sync_edited = st.data_editor(
                    sync_df_edit,
                    column_config={
                        "Ticker":              st.column_config.TextColumn("Ticker", disabled=True, width="small"),
                        "Títulos (broker)":    st.column_config.NumberColumn(
                            "Títulos reales", format="%.5f",
                            help="Número exacto de títulos que muestra tu broker"),
                        "Cto. Prom. (broker)": st.column_config.NumberColumn(
                            "Costo Prom. $", format="$%.4f",
                            help="Costo promedio por acción que muestra tu broker"),
                        "Corregir":            st.column_config.CheckboxColumn(
                            "✓ Corregir",
                            help="Marca los tickers que quieres sincronizar",
                            default=False,
                        ),
                    },
                    hide_index=True,
                    width="stretch",
                    key="sync_editor",
                )

                to_sync = sync_edited[sync_edited["Corregir"] == True]

                if not to_sync.empty:
                    st.markdown(
                        f'<div style="background:rgba({RGB_GREEN},0.07);border:1px solid rgba({RGB_GREEN},0.2);'
                        f'border-radius:8px;padding:10px 14px;margin:12px 0;font-size:0.82rem;">'
                        f'Se aplicará ADJUSTMENT para <b style="color:{C_GREEN};">'
                        f'{len(to_sync)} ticker{"s" if len(to_sync)>1 else ""}</b>: '
                        f'{", ".join(to_sync["Ticker"].tolist())}'
                        f'</div>',
                        unsafe_allow_html=True,
                    )

                col_btn, col_info = st.columns([1, 2])
                with col_btn:
                    apply_sync = st.button(
                        "🔄 Aplicar Sincronización",
                        type="primary",
                        width="stretch",
                        key="apply_broker_sync",
                        disabled=to_sync.empty,
                    )

                if apply_sync and not to_sync.empty:
                    _push_undo("sincronizar con broker")
                    txns_current = list(st.session_state.get("transactions", []))
                    today_str    = str(_today_mx())
                    n_applied    = 0
                    for _, srow in to_sync.iterrows():
                        ticker    = str(srow["Ticker"])
                        shares    = float(srow["Títulos (broker)"])
                        avg_cost  = float(srow["Cto. Prom. (broker)"])
                        if shares <= 0 or avg_cost <= 0:
                            st.warning(f"⚠️ {ticker}: títulos y costo deben ser > 0. Omitido.")
                            continue
                        txns_current.append({
                            "Ticker": ticker,
                            "Type":   "ADJUSTMENT",
                            "Shares": shares,
                            "Price":  avg_cost,
                            "Date":   today_str,
                            "Notes":  "Sincronización con broker",
                        })
                        n_applied += 1

                    if n_applied > 0:
                        st.session_state["transactions"] = txns_current
                        st.session_state.pop("sync_editor", None)
                        st.session_state["_flash"] = (
                            f"✅ Sincronización aplicada: {n_applied} posición"
                            f"{'es' if n_applied>1 else ''} actualizada"
                            f"{'s' if n_applied>1 else ''}. El historial anterior se preservó."
                        )
                        st.rerun()
            else:
                st.info("Agrega posiciones en el formulario izquierdo primero.")

        # ── Sub-tab: Pesos objetivo ────────────────────────────
        with sub_tab_tw:
            section("TARGET ALLOCATION")
            hdf2 = holdings_df()
            tickers_held  = hdf2["Ticker"].unique().tolist() if not hdf2.empty else []
            extra_raw = st.text_input("Agregar tickers adicionales (coma):", placeholder="NVDA, GLD")
            extra_tickers = [t.strip().upper() for t in extra_raw.split(",") if t.strip()]
            all_tw_tickers = list(dict.fromkeys(tickers_held + extra_tickers))

            tw_current = st.session_state.get("target_weights", {})
            tw_updated: dict[str, float] = {}

            if all_tw_tickers:
                st.caption("Define el % objetivo de cada activo. Deben sumar exactamente 100%.")
                cols = st.columns(min(4, len(all_tw_tickers)))
                for i, ticker in enumerate(all_tw_tickers):
                    with cols[i % len(cols)]:
                        default_v = tw_current.get(ticker, 0.0) * 100
                        val = st.number_input(
                            f"{ticker}", min_value=0.0, max_value=100.0,
                            value=float(f"{default_v:.2f}"),
                            step=0.5, key=f"tw_{ticker}",
                        )
                        tw_updated[ticker] = val / 100

                total_w = sum(tw_updated.values())
                ok = abs(total_w - 1.0) < 0.005
                color = C_GREEN if ok else C_RED
                st.markdown(
                    f"<p style='font-family:var(--mono); font-size:0.9rem; margin-top:10px;'>"
                    f"Total: <strong style='color:{color};'>{total_w:.1%}</strong> "
                    f"{'✓' if ok else '← debe ser 100%'}</p>",
                    unsafe_allow_html=True,
                )
                if st.button("💾 Guardar pesos objetivo", width="stretch"):
                    st.session_state["target_weights"] = {k: v for k, v in tw_updated.items() if v > 0}
                    st.success("Pesos objetivo guardados.")
            else:
                st.info("Agrega transacciones primero para configurar los pesos objetivo.")

        # ── Sub-tab: Splits ────────────────────────────────────
        with sub_tab_split:
            _render_splits_panel()
