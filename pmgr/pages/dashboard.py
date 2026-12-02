"""Página: dashboard"""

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

from pmgr.indicators import (
    max_drawdown,
)
from pmgr.alerts import (
    check_alerts,
    render_alerts_banner,
)
from pmgr.components import (
    _render_split_notice,
)
from pmgr.config import (
    _today_dt,
)
from pmgr.data import (
    fetch_events_data,
    fetch_history,
    fetch_live_prices,
    fetch_pulse_data,
    get_usd_mxn,
)
from pmgr.engine import (
    TXN_LABELS,
    _CASH_TYPES,
    _sort_txns,
    _txn_amount,
    adjusted_transactions_df,
    build_portfolio_equity_from_transactions,
    build_twr_series,
    compute_cash_balance,
    compute_realized_pnl,
    holdings_df,
    transactions_df,
)
from pmgr.mktcal import (
    price_day_label,
)
from pmgr.theme import (
    C_BG,
    C_BLUE,
    C_CARD,
    C_CARD2,
    C_CYAN,
    C_CYAN_LT,
    C_DIM,
    C_GOLD,
    C_GOLD_LT,
    C_GREEN,
    C_GREEN_LT,
    C_GREEN_MD,
    C_LINE,
    C_MUTED,
    C_ORANGE,
    C_PANEL,
    C_PINK,
    C_PURPLE,
    C_PURPLE_LT,
    C_RED,
    C_TEXT,
    C_TEXT2,
    FONT_MONO,
    FONT_MONO_NAME,
    PLOTLY_CONFIG,
    RGB_BLACK,
    RGB_BLUE,
    RGB_CARD2,
    RGB_GREEN,
    RGB_MUTED,
    RGB_RED,
    RGB_TEXT,
    _pl,
    section,
    show_chart,
    empty_state,
    loading,
)


def _build_donut_html(df_live: pd.DataFrame, nav: float,
                      chart_colors: list) -> str:
    """
    Donut SVG + leyenda con logos como un único bloque HTML unificado.
    Sin Plotly — control total sobre el layout.
    """
    import math

    total = df_live["Valor"].sum()
    if total <= 0:
        return ""

    sorted_df = df_live.sort_values("Valor", ascending=False).reset_index(drop=True)
    cx, cy, R, ri = 100, 100, 88, 58   # centro, radio externo, radio interno
    angle = -90.0                        # empieza desde arriba

    svg_paths = ""
    legend_rows = ""

    for i, row in sorted_df.iterrows():
        pct   = row["Valor"] / total
        sweep = pct * 360
        clr   = chart_colors[i % len(chart_colors)]
        tick  = str(row["Emisora"])

        # Ángulos con pequeño gap entre sectores
        a1 = math.radians(angle + 0.7)
        a2 = math.radians(angle + sweep - 0.7)
        laf = 1 if sweep > 180 else 0

        x1o, y1o = cx + R  * math.cos(a1), cy + R  * math.sin(a1)
        x2o, y2o = cx + R  * math.cos(a2), cy + R  * math.sin(a2)
        x1i, y1i = cx + ri * math.cos(a1), cy + ri * math.sin(a1)
        x2i, y2i = cx + ri * math.cos(a2), cy + ri * math.sin(a2)

        pd_ = (f"M{x1o:.1f} {y1o:.1f}"
               f"A{R} {R} 0 {laf} 1 {x2o:.1f} {y2o:.1f}"
               f"L{x2i:.1f} {y2i:.1f}"
               f"A{ri} {ri} 0 {laf} 0 {x1i:.1f} {y1i:.1f}Z")
        tooltip = f"{tick} · {pct:.1%} · ${row['Valor']:,.0f}"
        svg_paths += (
            f'<path d="{pd_}" fill="{clr}" '
            f'style="cursor:default;transition:opacity .15s;" '
            f'onmouseover="this.style.opacity=\'0.7\'" '
            f'onmouseout="this.style.opacity=\'1\'">'
            f'<title>{tooltip}</title></path>\n'
        )

        logo = f"https://assets.parqet.com/logos/symbol/{tick.upper()}"
        legend_rows += (
            f'<div style="display:flex;align-items:center;gap:7px;padding:4px 0;">'
            f'<div style="width:8px;height:8px;border-radius:50%;'
            f'background:{clr};flex-shrink:0;"></div>'
            f'<img src="{logo}" width="22" height="22" '
            f'style="border-radius:5px;object-fit:contain;'
            f'background:{C_CARD};padding:1px;flex-shrink:0;" '
            f'onerror="this.style.display=\'none\'">'
            f'<span style="font-family:\'IBM Plex Mono\',monospace;font-size:0.72rem;'
            f'color:{C_TEXT2};flex:1;">{tick}</span>'
            f'<span style="font-family:\'IBM Plex Mono\',monospace;font-size:0.70rem;'
            f'color:{C_DIM};flex-shrink:0;">{pct:.1%}</span>'
            f'</div>'
        )
        angle += sweep

    nav_str = f"${nav:,.0f}" if nav < 1_000_000 else f"${nav/1_000:.0f}K"
    n = len(sorted_df)

    return (
        f'<div style="background:{C_BG};border:1px solid rgba({RGB_TEXT},0.08);'
        f'border-radius:12px;padding:14px 18px 14px 10px;'
        f'display:flex;align-items:center;gap:4px;">'
        # ── SVG donut ──
        f'<div style="flex-shrink:0;">'
        f'<svg width="190" height="190" viewBox="0 0 200 200">'
        f'{svg_paths}'
        f'<text x="100" y="95" text-anchor="middle" dominant-baseline="middle" '
        f'style="fill:{C_TEXT};font-size:16px;font-weight:700;'
        f'font-family:\'IBM Plex Mono\',monospace;">{nav_str}</text>'
        f'<text x="100" y="114" text-anchor="middle" '
        f'style="fill:{C_DIM};font-size:10px;font-family:\'IBM Plex Mono\',monospace;">'
        f'{n} activos</text>'
        f'</svg></div>'
        # ── Leyenda ──
        f'<div style="flex:1;min-width:0;padding-left:6px;">'
        f'<div style="font-size:0.58rem;color:{C_DIM};font-family:\'IBM Plex Mono\',monospace;'
        f'text-transform:uppercase;letter-spacing:2px;margin-bottom:6px;">Composición</div>'
        f'{legend_rows}'
        f'</div></div>'
    )


def tab_dashboard() -> None:
    hdf = holdings_df()
    if hdf.empty:
        empty_state("Tu dashboard está vacío", "Agrega tu primera compra en Portfolio y aquí verás tu valor, tus ganancias y el pulso del mercado.", "📡", "Portfolio → Nueva transacción")
        return

    tickers = hdf["Ticker"].unique().tolist()
    bench   = st.session_state.get("benchmark", "SPY")

    # ── Cargar todos los datos en UN solo bloque ─────────────
    # fetch_pulse_data y fetch_live_prices están cacheados;
    # usar siempre tuple(sorted(...)) para que el caché se comparta
    # entre la sección de alertas y la de Market Pulse.
    _tickers_key = tuple(sorted(tickers))
    with loading("Cargando datos de mercado…", "both"):
        prices   = fetch_live_prices(tuple(sorted(tickers + [bench])))
        fx       = get_usd_mxn()
        try:
            pulse_shared = fetch_pulse_data(_tickers_key)
        except Exception:
            pulse_shared = {}
    triggered = check_alerts(hdf, prices, pulse_shared)
    render_alerts_banner(triggered)
    _render_split_notice()

    # ── Calcular posiciones ────────────────────────────────────
    rows = []
    nav = cost_total = 0.0
    for _, row in hdf.iterrows():
        t        = str(row["Ticker"])
        shares   = float(row["Shares"])
        avg_cost = float(row["AvgCost"])
        info     = prices.get(t, {})
        price    = info.get("price",      0.0)
        prev     = info.get("prev_close", 0.0)
        imp      = shares * avg_cost
        val      = shares * price
        nav        += val
        cost_total += imp
        rows.append({
            "Emisora": t, "Títulos": shares,
            "Cto. Prom.": avg_cost, "Invertido": imp,
            "Precio": price, "Valor": val,
            "P&L $": val - imp,
            "P&L %": (val - imp) / imp if imp > 0 else 0.0,
            "Var. Día %": (price - prev) / prev if prev > 0 else 0.0,
            "Var. Día $": (price - prev) * shares if (prev > 0 and price > 0) else 0.0,
        })

    df_live = pd.DataFrame(rows)
    if df_live.empty:
        st.warning("Sin datos de precios disponibles.")
        return

    df_live["Peso"]   = df_live["Valor"] / nav if nav > 0 else 0.0
    df_live = df_live.sort_values("Valor", ascending=False).reset_index(drop=True)
    tw = st.session_state.get("target_weights", {})
    df_live["Target"] = df_live["Emisora"].map(lambda t: tw.get(t, 0.0))
    df_live["Drift"]  = df_live["Peso"] - df_live["Target"]

    # ── P&L realizado (posiciones cerradas o ventas parciales) ──
    _pnl_data     = compute_realized_pnl(adjusted_transactions_df())
    _realized_map = _pnl_data["by_ticker"]
    total_realized_pnl = _pnl_data["total_realized"]

    bench_i      = prices.get(bench, {})
    bench_today  = (bench_i.get("price",0) - bench_i.get("prev_close",0)) / bench_i.get("prev_close",1) if bench_i.get("prev_close",0) > 0 else 0.0
    daily_usd    = df_live["Var. Día $"].sum()
    daily_pct    = daily_usd / (nav - daily_usd) if (nav - daily_usd) > 0 else 0.0
    unrealized_pnl = nav - cost_total
    total_pnl      = unrealized_pnl + total_realized_pnl + _pnl_data.get("total_dividends", 0.0)
    # El % se mide sobre TODO lo que has invertido (lo que sigue abierto + el costo de lo que ya
    # vendiste); antes solo se usaba el costo de las posiciones actuales y, si habías cerrado
    # posiciones con ganancia, el porcentaje salía inflado.
    _cost_all = cost_total + sum(v.get("cost_sold", 0.0) for v in _realized_map.values())
    total_ret    = total_pnl / _cost_all if _cost_all > 0 else 0.0
    alpha_today  = daily_pct - bench_today

    # ── Métricas de riesgo (cached) ─────────────────────────
    @st.cache_data(ttl=900, show_spinner=False)
    def _risk(tickers_t, weights_t, bench_t, rf_t):
        """Riesgo del portafolio ACTUAL si se hubiera tenido el último año."""
        end = _today_dt(); start = end - timedelta(days=365)
        h = fetch_history(list(tickers_t) + [bench_t],
                          start.strftime("%Y-%m-%d"), end.strftime("%Y-%m-%d"))
        if h.empty: return {}
        tl = [t for t in tickers_t if t in h.columns]
        if not tl: return {}
        wd = dict(zip(tickers_t, weights_t))
        rets = h[tl].pct_change().iloc[1:]
        # Activos sin historia ese día (IPO reciente) no cuentan: se re-reparte su peso
        wmat = pd.DataFrame(np.tile([wd.get(t, 0) for t in tl], (len(rets), 1)),
                            index=rets.index, columns=tl).where(rets.notna(), 0.0)
        wsum = wmat.sum(axis=1)
        pr_s = ((rets.fillna(0) * wmat).sum(axis=1) / wsum.replace(0, np.nan)).dropna()
        if len(pr_s) < 5: return {}
        pr = pr_s.values
        ar = float((1+pr).prod()**(252/max(len(pr),1)) - 1)
        av = float(pr.std() * np.sqrt(252))
        # Sharpe estándar (igual que en Performance): exceso de retorno medio / volatilidad
        sh = (float(pr.mean()) * 252 - rf_t) / av if av > 0 else 0
        v95  = float(np.percentile(pr, 5))
        cv95 = float(pr[pr<=v95].mean()) if len(pr[pr<=v95]) > 0 else v95
        mdd  = max_drawdown(pd.Series(pr))
        beta = None
        if bench_t in h.columns:
            both = pd.concat([pr_s.rename("p"), h[bench_t].pct_change().rename("b")],
                             axis=1, join="inner").dropna()
            if len(both) > 30:
                bv = both["b"].var()
                beta = round(float(both["p"].cov(both["b"]) / bv), 2) if bv > 0 else None
        return {"ar":ar,"av":av,"sh":sh,"v95":v95,"cv95":cv95,"mdd":mdd,"beta":beta}

    risk = _risk(tuple(df_live["Emisora"]), tuple(df_live["Peso"]), bench,
                 float(st.session_state.get("rf_rate", 0.04)))

    # ── Colores ───────────────────────────────────────────────
    gc = lambda v, rev=False: (C_GREEN if (v>=0)^rev else C_RED)
    ic = lambda v: "▲" if v >= 0 else "▼"

    # ═══════════════════════════════════════════════════════════
    # SECCIÓN 1: HERO HEADER (HTML auto-contenido)
    # ═══════════════════════════════════════════════════════════
    def _build_monthly_hero(data: dict) -> str:
        if not data:
            return ""
        _mn = ["Ene","Feb","Mar","Abr","May","Jun","Jul","Ago","Sep","Oct","Nov","Dic"]
        _years = sorted(data.keys())
        rows_html = ""
        for _yr in _years:
            cells = ""
            for _mo in range(1, 13):
                _rv = data[_yr].get(_mo)
                if _rv is None:
                    cells += (
                        f'<td style="padding:5px 0;text-align:center;'
                        f'font-family:{FONT_MONO};font-size:0.65rem;'
                        f'color:{C_PANEL};border-radius:5px;">—</td>'
                    )
                else:
                    # Color: verde → rojo lineal, máximo visual en ±10%
                    _pct = max(-1, min(1, _rv / 0.10))
                    if _rv >= 0:
                        _a   = min(0.85, 0.15 + _pct * 0.70)
                        _bg  = f"rgba({RGB_GREEN},{_a:.2f})"
                        _txt = C_BG if _a > 0.45 else C_GREEN
                    else:
                        _a   = min(0.85, 0.15 + abs(_pct) * 0.70)
                        _bg  = f"rgba({RGB_RED},{_a:.2f})"
                        _txt = C_BG if _a > 0.45 else C_RED
                    cells += (
                        f'<td style="padding:5px 4px;text-align:center;'
                        f'background:{_bg};border-radius:5px;'
                        f'font-family:{FONT_MONO};font-size:0.68rem;'
                        f'font-weight:600;color:{_txt};white-space:nowrap;">'
                        f'{_rv:+.1%}</td>'
                    )
            rows_html += (
                f'<tr>'
                f'<td style="padding:5px 10px 5px 0;font-family:{FONT_MONO};'
                f'font-size:0.65rem;color:{C_DIM};white-space:nowrap;">{_yr}</td>'
                f'{cells}</tr>'
            )
        header_cells = "".join(
            f'<th style="padding:0 4px 6px;text-align:center;font-family:{FONT_MONO};'
            f'font-size:0.6rem;font-weight:600;color:{C_LINE};letter-spacing:0.5px;">{m}</th>'
            for m in _mn
        )
        return (
            f'<div style="background:{C_CARD2};border:1px solid rgba({RGB_TEXT},0.08);'
            f'border-radius:12px;padding:18px 24px 16px;margin-bottom:10px;">'
            f'<div style="font-size:0.58rem;font-weight:700;letter-spacing:1.5px;'
            f'color:{C_LINE};text-transform:uppercase;font-family:{FONT_MONO};'
            f'margin-bottom:10px;">Retornos Mensuales</div>'
            f'<table style="border-collapse:separate;border-spacing:3px 0;width:100%;">'
            f'<thead><tr><th style="width:36px"></th>{header_cells}</tr></thead>'
            f'<tbody>{rows_html}</tbody>'
            f'</table></div>'
        )

    def _hero_stat(label, value, color, sub=""):
        return (
            f'<div style="text-align:right;">'
            f'<div style="font-size:0.6rem;color:{C_DIM};text-transform:uppercase;'
            f'letter-spacing:1.5px;font-family:{FONT_MONO};margin-bottom:4px;">{label}</div>'
            f'<div class="pm-serif" style="font-size:2rem;font-weight:500;color:{color};'
            f'line-height:1;letter-spacing:-0.02em;">{value}</div>'
            + (f'<div style="font-size:0.8rem;color:{color};opacity:0.7;'
               f'font-family:{FONT_MONO};margin-top:2px;">{sub}</div>' if sub else "")
            + '</div>'
        )

    def _hero_chip(label, value, color):
        return (
            f'<div style="display:flex;flex-direction:column;align-items:center;'
            f'background:rgba({RGB_TEXT},0.04);border:1px solid rgba({RGB_TEXT},0.07);'
            f'border-radius:12px;padding:8px 14px;min-width:80px;">'
            f'<span style="font-size:0.58rem;color:{C_DIM};text-transform:uppercase;'
            f'letter-spacing:1px;font-family:{FONT_MONO};margin-bottom:3px;">{label}</span>'
            f'<span style="font-size:0.9rem;font-weight:600;color:{color};'
            f'font-family:{FONT_MONO};">{value}</span></div>'
        )

    sh_c  = C_GREEN if risk.get("sh",0)>1 else (C_GOLD if risk.get("sh",0)>0 else C_RED)
    chips = "".join([
        _hero_chip("Sharpe 1A",  f"{risk.get('sh',0):.2f}",  sh_c),
        _hero_chip("Vol. 1A",    f"{risk.get('av',0):.1%}",  C_GOLD),
        _hero_chip("Max DD 1A",  f"{risk.get('mdd',0):.1%}", C_RED),
        _hero_chip("VaR 95%",    f"{risk.get('v95',0):.2%}", C_RED),
        _hero_chip("Beta",       str(risk.get("beta","—")),   C_PURPLE),
        _hero_chip("Posiciones", str(len(df_live)),            C_BLUE),
    ])

    _dc = gc(daily_usd); _tc = gc(total_pnl); _ac = gc(alpha_today)
    _cash = compute_cash_balance(adjusted_transactions_df())
    _cash_html = (f"&ensp;·&ensp;<span style='color:{C_BLUE};'>Efectivo ${_cash:,.2f}</span>"
                  if _cash is not None else "")

    st.markdown(f"""
<style>
@keyframes _fi{{from{{opacity:0;transform:translateY(8px)}}to{{opacity:1;transform:translateY(0)}}}}
.pm-hero{{animation:_fi .4s ease-out both}}
</style>
<div class="pm-hero" style="
  background:{C_CARD2};
  border:1px solid rgba({RGB_TEXT},0.08);border-radius:10px;
  padding:28px 32px 22px;margin-bottom:12px;position:relative;overflow:hidden;
  box-shadow:var(--shadow);">

  <div style="display:flex;justify-content:space-between;align-items:flex-start;
              flex-wrap:wrap;gap:20px;margin-bottom:22px;">
    <!-- NAV principal — estilo Apple Stocks -->
    <div>
      <div style="display:flex;align-items:center;gap:7px;margin-bottom:10px;">
        <span class="live-dot"></span>
        <span style="font-size:0.62rem;font-weight:600;letter-spacing:1.8px;color:{C_DIM};
                     text-transform:uppercase;font-family:{FONT_MONO};">VALOR DE PORTAFOLIO</span>
      </div>
      <div class="pm-serif" style="font-size:3.9rem;font-weight:500;color:{C_TEXT};line-height:1;
                  letter-spacing:-0.03em;">${nav:,.2f}</div>
      <div style="font-size:0.8rem;color:{C_LINE};margin-top:8px;font-family:{FONT_MONO};">
        <span style="color:{C_DIM};">≈ ${nav*fx:,.0f} MXN</span>
        &ensp;·&ensp;
        <span>Invertido ${cost_total:,.0f}</span>{_cash_html}
      </div>
    </div>
    <!-- Tres métricas clave -->
    <div style="display:flex;gap:28px;flex-wrap:wrap;align-items:flex-start;padding-top:4px;">
      {_hero_stat(price_day_label(), f"{ic(daily_usd)} ${abs(daily_usd):,.2f}", _dc, f"{daily_pct:+.2%}")}
      {_hero_stat("P&amp;L Total", f"{ic(total_pnl)} ${abs(total_pnl):,.2f}", _tc, f"{total_ret:+.2%}")}
      {_hero_stat(f"vs {bench}", f"{alpha_today:+.2%}", _ac, f"{bench}: {bench_today:+.2%}")}
    </div>
  </div>

  <!-- Divisor -->
  <div style="height:1px;background:rgba({RGB_TEXT},0.07);margin-bottom:16px;"></div>

  <!-- Chips de riesgo -->
  <div style="display:flex;gap:8px;flex-wrap:wrap;">{chips}</div>
</div>
""", unsafe_allow_html=True)

    # ═══════════════════════════════════════════════════════════
    # SECCIÓN 2: GRÁFICA RENDIMIENTO + DONUT
    # Usa transacciones reales para construir el historial correcto
    # ═══════════════════════════════════════════════════════════
    _dash_txns = adjusted_transactions_df()
    _end_dash  = _today_dt()

    # Ventana: desde primera transacción o 120 días, lo que sea más largo
    _first_txn_dash = None
    if not _dash_txns.empty:
        try:
            _first_txn_dash = pd.to_datetime(_dash_txns["Date"]).min()
        except Exception:
            _first_txn_dash = None
    _start_dash = _first_txn_dash if _first_txn_dash else (_end_dash - timedelta(days=120))
    # No más de 18 meses para que el dashboard siga siendo rápido
    if (_end_dash - _start_dash).days > 540:
        _start_dash = _end_dash - timedelta(days=540)

    # Todos los tickers que hayan aparecido en transacciones (incluidos los vendidos)
    # son necesarios para calcular el NAV histórico correcto.
    _all_txn_t = (
        _dash_txns["Ticker"].unique().tolist()
        if not _dash_txns.empty else []
    )
    _all_dash_t = list(dict.fromkeys(_all_txn_t + tickers + [bench]))
    _h_dash = fetch_history(
        _all_dash_t,
        _start_dash.strftime("%Y-%m-%d"),
        _end_dash.strftime("%Y-%m-%d"),
    )

    port_c, bench_c = None, None
    if not _h_dash.empty:
        # TWR — mismo cálculo que tab Performance, sin efecto de aportaciones
        _twr_dash = build_twr_series(_dash_txns, _h_dash)
        if not _twr_dash.empty:
            port_c = _twr_dash
        else:
            # Fallback si no hay transacciones con fecha válida
            _eq_dash = build_portfolio_equity_from_transactions(_dash_txns, _h_dash)
            if _eq_dash.empty:
                _tl = [t for t in tickers if t in _h_dash.columns]
                _wd = dict(zip(df_live["Emisora"], df_live["Peso"]))
                _w  = np.array([_wd.get(t, 0) for t in _tl])
                _w /= max(_w.sum(), 1e-9)
                _pr = _h_dash[_tl].pct_change().dropna(how="all").fillna(0)
                _eq_dash = pd.Series((_pr.values @ _w + 1).cumprod() * 100,
                                     index=_pr.index)
            if not _eq_dash.empty:
                port_c = _eq_dash / _eq_dash.iloc[0] * 100

        if bench in _h_dash.columns and port_c is not None:
            _bs = _h_dash[bench].reindex(port_c.index).ffill().bfill()
            if not _bs.empty and _bs.iloc[0] > 0:
                bench_c = _bs / _bs.iloc[0] * 100

    # ── Retornos mensuales ────────────────────────────────────
    _monthly_hero: dict[int, dict[int, float]] = {}  # {year: {month: ret}}
    if port_c is not None and len(port_c) > 5:
        _dr_hero = port_c.pct_change().dropna()
        _mr_hero = ((_dr_hero + 1).resample("ME").prod() - 1)
        for _ts, _rv in _mr_hero.items():
            _y, _m = _ts.year, _ts.month
            _monthly_hero.setdefault(_y, {})[_m] = float(_rv)

    # Renderizar mini heatmap como extensión del hero (misma estética)
    if _monthly_hero:
        st.markdown(_build_monthly_hero(_monthly_hero), unsafe_allow_html=True)

    col_line, col_donut = st.columns([3, 2], gap="small")

    with col_line:
        if port_c is not None and len(port_c) > 0:
            fig_l = go.Figure()

            # Rango Y ajustado a los datos reales (sin incluir el 0)
            _all_vals = list(port_c.values)
            if bench_c is not None:
                _all_vals += list(bench_c.values)
            _y_min = min(_all_vals)
            _y_max = max(_all_vals)
            _y_pad = max((_y_max - _y_min) * 0.10, 2)
            _y_lo, _y_hi = _y_min - _y_pad, _y_max + _y_pad

            # Benchmark primero (atrás)
            if bench_c is not None:
                fig_l.add_trace(go.Scatter(
                    x=bench_c.index, y=bench_c.values, name=bench,
                    mode="lines",
                    line=dict(color=f"rgba({RGB_MUTED},0.5)", width=1.2, dash="dot"),
                    hovertemplate=f"<b>{bench}</b>: %{{y:.1f}}<extra></extra>",
                ))

            # Fill que imita el gradiente de Apple Stocks sobre fondo negro
            _line_clr = C_BLUE if float(port_c.iloc[-1]) >= 100 else C_RED
            _fill_clr = f"rgba({RGB_BLUE},0.18)" if _line_clr == C_BLUE else f"rgba({RGB_RED},0.18)"
            fig_l.add_trace(go.Scatter(
                x=port_c.index, y=port_c.values, name="Portafolio (TWR)",
                mode="lines",
                line=dict(color=_line_clr, width=2),
                fill="tozeroy", fillcolor=_fill_clr,
                hovertemplate="TWR: <b>%{y:.1f}</b><extra></extra>",
            ))

            # Punto final destacado
            fig_l.add_trace(go.Scatter(
                x=[port_c.index[-1]], y=[float(port_c.iloc[-1])],
                mode="markers", showlegend=False,
                marker=dict(color=_line_clr, size=7,
                            line=dict(color=C_TEXT, width=1.5)),
                hoverinfo="skip",
            ))

            # Anotación del delta final
            _final_port = float(port_c.iloc[-1])
            _anno_clr   = C_GREEN if _final_port >= 100 else C_RED
            fig_l.add_annotation(
                x=port_c.index[-1], y=_final_port,
                text=f"<b>{_final_port - 100:+.1f}%</b>",
                showarrow=False, xanchor="left", yanchor="middle",
                font=dict(size=12, color=_anno_clr, family=FONT_MONO_NAME),
                xshift=8,
            )

            # Línea base 100
            fig_l.add_hline(y=100, line_width=1, line_dash="dot",
                            line_color=f"rgba({RGB_TEXT},0.12)")

            fig_l.update_layout(
                **_pl(),
                paper_bgcolor=C_BG,
                plot_bgcolor=C_BG,
                title=dict(text="Rendimiento TWR (base 100)",
                           font=dict(size=11, color=C_DIM, family=FONT_MONO_NAME), x=0),
                height=308, margin=dict(t=40, b=32, l=8, r=52),
                hovermode="x unified",
                legend=dict(orientation="h", y=1.08, x=0,
                            font=dict(size=10, color=C_MUTED),
                            bgcolor=f"rgba({RGB_BLACK},0)"),
            )
            fig_l.update_xaxes(showgrid=False, zeroline=False,
                               tickfont=dict(size=9, color=C_DIM, family=FONT_MONO_NAME),
                               tickcolor=f"rgba({RGB_TEXT},0.06)")
            fig_l.update_yaxes(range=[_y_lo, _y_hi],
                               showgrid=True,
                               gridcolor=f"rgba({RGB_TEXT},0.04)",
                               zeroline=False,
                               tickfont=dict(size=9, color=C_DIM, family=FONT_MONO_NAME))
            show_chart(fig_l, width="stretch", config=PLOTLY_CONFIG)
        else:
            empty_state("Todavía no hay curva de rendimiento", "Agrega transacciones con fecha y aquí verás cómo ha evolucionado tu portafolio.", "📈")

    CHART_COLORS = [C_BLUE,C_GREEN,C_GOLD,C_PURPLE,
                    C_ORANGE,C_PINK,C_CYAN,C_GREEN_MD,
                    C_GOLD_LT,C_PURPLE_LT,C_RED,C_CYAN_LT]

    with col_donut:
        _donut_html = _build_donut_html(df_live, nav, CHART_COLORS)
        if _donut_html:
            st.markdown(_donut_html, unsafe_allow_html=True)

    # ═══════════════════════════════════════════════════════════
    # SECCIÓN 3: P&L BARRAS + DRIFT
    # ═══════════════════════════════════════════════════════════
    col_bar, col_drift_c = st.columns([3, 2], gap="small")

    with col_bar:
        # ── Combinar P&L abierto + realizado para cada ticker ────
        # Posiciones abiertas: P&L no realizado actual
        pnl_rows = []
        for _, r in df_live.iterrows():
            t = r["Emisora"]
            unreal = r["P&L $"]
            real   = _realized_map.get(t, {}).get("realized_pnl", 0.0)
            pnl_rows.append({
                "Ticker": t, "No realizado": unreal,
                "Realizado": real, "Total": unreal + real,
            })
        # Posiciones totalmente cerradas (no están en df_live)
        open_set = set(df_live["Emisora"])
        for t, info in _realized_map.items():
            if t not in open_set and info["is_closed"] and abs(info["realized_pnl"]) > 0.01:
                pnl_rows.append({
                    "Ticker": t, "No realizado": 0.0,
                    "Realizado": info["realized_pnl"],
                    "Total": info["realized_pnl"],
                })

        df_pnl = pd.DataFrame(pnl_rows).sort_values("Total")

        fig_b = go.Figure()
        # P&L no realizado — barra principal, colores sólidos Apple
        _unr_colors = [C_GREEN if v >= 0 else C_RED for v in df_pnl["No realizado"]]
        fig_b.add_trace(go.Bar(
            name="No realizado",
            x=df_pnl["Ticker"], y=df_pnl["No realizado"],
            marker=dict(
                color=_unr_colors,
                opacity=0.92,
                line=dict(width=0),
                cornerradius=4,
            ),
            hovertemplate="<b>%{x}</b><br>No realizado: <b>$%{y:+,.2f}</b><extra></extra>",
        ))
        # P&L realizado — semitransparente encima
        if df_pnl["Realizado"].abs().sum() > 0:
            _rel_colors = [f"rgba({RGB_GREEN},0.55)" if v >= 0 else f"rgba({RGB_RED},0.55)"
                           for v in df_pnl["Realizado"]]
            fig_b.add_trace(go.Bar(
                name="Realizado (ventas)",
                x=df_pnl["Ticker"], y=df_pnl["Realizado"],
                marker=dict(color=_rel_colors, line=dict(width=0), cornerradius=4),
                hovertemplate="<b>%{x}</b><br>Realizado: <b>$%{y:+,.2f}</b><extra></extra>",
            ))

        # Valor total encima de cada barra
        for _, _row in df_pnl.iterrows():
            _tot = _row["Total"]
            if abs(_tot) > 0.5:
                fig_b.add_annotation(
                    x=_row["Ticker"], y=_tot,
                    text=f"${_tot:+.0f}",
                    showarrow=False, yanchor="bottom" if _tot >= 0 else "top",
                    yshift=4 if _tot >= 0 else -4,
                    font=dict(size=9, color=C_MUTED, family=FONT_MONO_NAME),
                )

        fig_b.update_layout(
            **_pl(),
            paper_bgcolor=C_BG,
            plot_bgcolor=C_BG,
            barmode="stack",
            bargap=0.32,
            title=dict(text="P&L por posición",
                       font=dict(size=11, color=C_DIM, family=FONT_MONO_NAME), x=0),
            height=308, margin=dict(t=40, b=20, l=8, r=10),
            legend=dict(orientation="h", y=1.08, x=0,
                        font=dict(size=10, color=C_MUTED),
                        bgcolor=f"rgba({RGB_BLACK},0)"),
            hovermode="x unified",
        )
        fig_b.update_xaxes(showgrid=False, zeroline=False,
                           tickfont=dict(size=10, color=C_MUTED, family=FONT_MONO_NAME),
                           tickcolor=f"rgba({RGB_TEXT},0.05)")
        fig_b.update_yaxes(showgrid=True, gridcolor=f"rgba({RGB_TEXT},0.04)",
                           zeroline=True, zerolinecolor=f"rgba({RGB_TEXT},0.12)",
                           tickfont=dict(size=9, color=C_DIM, family=FONT_MONO_NAME),
                           tickprefix="$")
        show_chart(fig_b, width="stretch", config=PLOTLY_CONFIG)

    with col_drift_c:
        df_dr = df_live[df_live["Drift"].abs() > 0.001]
        if tw and not df_dr.empty:
            df_dr2 = df_dr.sort_values("Drift")
            # Naranja = arriba del objetivo (sobra → vender) · Azul = abajo (falta → comprar)
            _dr_colors = [C_ORANGE if v > 0 else C_BLUE for v in df_dr2["Drift"]]
            _dr_max = float(df_dr2["Drift"].abs().max() * 100) * 1.45 + 0.5
            fig_dr = go.Figure(go.Bar(
                x=df_dr2["Drift"] * 100, y=df_dr2["Emisora"],
                orientation="h",
                marker=dict(color=_dr_colors, opacity=0.9,
                            line=dict(width=0), cornerradius=4),
                hovertemplate="<b>%{y}</b>: %{x:+.1f}pp vs objetivo<extra></extra>",
                text=[f"{v:+.1f}pp" for v in df_dr2["Drift"] * 100],
                textposition="outside", cliponaxis=False,
                textfont=dict(size=10, color=C_TEXT2, family=FONT_MONO_NAME),
            ))
            fig_dr.update_layout(
                **_pl(),
                paper_bgcolor=C_BG,
                plot_bgcolor=C_BG,
                title=dict(text=f"Drift vs objetivo · <span style='color:{C_ORANGE}'>■</span> sobra "
                                f"· <span style='color:{C_BLUE}'>■</span> falta",
                           font=dict(size=11, color=C_DIM, family=FONT_MONO_NAME), x=0),
                height=308, margin=dict(t=40, b=20, l=60, r=20),
                showlegend=False,
                hovermode="y unified",
            )
            fig_dr.update_xaxes(showgrid=True, gridcolor=f"rgba({RGB_TEXT},0.04)",
                                zeroline=True, zerolinecolor=f"rgba({RGB_TEXT},0.25)",
                                tickfont=dict(size=9, color=C_DIM, family=FONT_MONO_NAME),
                                ticksuffix="pp", range=[-_dr_max, _dr_max])
            fig_dr.update_yaxes(showgrid=False, zeroline=False,
                                tickfont=dict(size=10, color=C_MUTED, family=FONT_MONO_NAME))
            show_chart(fig_dr, width="stretch", config=PLOTLY_CONFIG)
        else:
            st.info("Configura target weights para ver el drift.")

    # ═══════════════════════════════════════════════════════════
    # ═══════════════════════════════════════════════════════════
    # SECCIÓN 3.5: MARKET PULSE — Movimiento diario de cada acción
    # ═══════════════════════════════════════════════════════════
    # ── Refresh button + header + toggle ─────────────────────
    hdr_col, tog_col, btn_col = st.columns([4, 1, 1])
    with hdr_col:
        st.markdown(
            "<div style='font-size:0.72rem;font-weight:700;letter-spacing:1.2px;"
            f"color:var(--accent, {C_BLUE});text-transform:uppercase;"
            f"font-family:{FONT_MONO};margin:18px 0 10px;position:relative;"
            f"padding-bottom:8px;border-bottom:1px solid rgba({RGB_TEXT},0.07);'>"
            "<span class='live-dot'></span>MARKET PULSE — MOVIMIENTO DIARIO"
            "<div style='position:absolute;bottom:-1px;left:0;width:36px;height:2px;"
            f"background:linear-gradient(90deg,{C_BLUE},rgba({RGB_BLUE},0));border-radius:2px;'>"
            "</div></div>",
            unsafe_allow_html=True)
    with tog_col:
        st.markdown("<div style='margin-top:14px;'></div>", unsafe_allow_html=True)
        _pulse_table_mode = st.toggle("Tabla", key="pulse_table_mode",
                                      help="Alternar entre tarjetas y tabla compacta")
    with btn_col:
        st.markdown("<div style='margin-top:14px;'></div>", unsafe_allow_html=True)
        if st.button("🔄 Refresh", key="pulse_refresh",
                     help="Actualiza los precios del Market Pulse ahora mismo"):
            fetch_pulse_data.clear()
            fetch_live_prices.clear()
            st.rerun()

    # Reusar los datos ya descargados arriba (misma cache key)
    pulse = pulse_shared if pulse_shared else fetch_pulse_data(_tickers_key)

    def _rsi_label(rsi):
        if rsi is None: return "—", C_MUTED
        if rsi >= 70:   return f"RSI {rsi:.0f} ↑ OC", C_RED
        if rsi <= 30:   return f"RSI {rsi:.0f} ↓ OS", C_GREEN
        if rsi >= 55:   return f"RSI {rsi:.0f} ▲",    C_GREEN_LT
        return             f"RSI {rsi:.0f} ▼",         C_TEXT2

    def _vol_label(vr):
        if vr is None: return ""
        if vr >= 2.0:  return f"Vol ×{vr:.1f} 🔥"
        if vr >= 1.4:  return f"Vol ×{vr:.1f} ↑"
        if vr <= 0.5:  return f"Vol ×{vr:.1f} ↓"
        return             f"Vol ×{vr:.1f}"

    # Build one HTML card per stock, in a responsive grid
    cards_html = ""
    card_w = max(1, min(4, len(tickers)))  # 1-4 columns

    for _, row_data in df_live.iterrows():
        t      = str(row_data["Emisora"])
        pd_    = pulse.get(t, {})
        chg_prev = pd_.get("change_vs_prev", pd_.get("change_1d", 0.0)) or 0.0
        chg_open = pd_.get("change_vs_open", 0.0) or 0.0
        chg1w  = pd_.get("change_1w")
        rsi    = pd_.get("rsi14")
        sma    = pd_.get("above_sma20")
        vr     = pd_.get("vol_ratio")
        spark  = pd_.get("spark_prices", [])
        price  = pd_.get("price", float(row_data["Precio"]))

        # El color sigue al número grande de la tarjeta (cambio vs cierre anterior)
        chg    = chg_prev
        clr    = C_GREEN if chg >= 0 else C_RED
        bg     = f"rgba({RGB_GREEN},0.04)" if chg >= 0 else f"rgba({RGB_RED},0.04)"
        brd    = f"rgba({RGB_GREEN},0.15)" if chg >= 0 else f"rgba({RGB_RED},0.15)"
        arr    = "▲" if chg >= 0 else "▼"

        rsi_txt, rsi_clr = _rsi_label(rsi)
        vol_txt = _vol_label(vr)

        sma_tag = ""
        if sma is True:
            sma_tag = f'<span style="color:{C_GREEN_LT};font-size:0.68rem;">↑ SMA20</span>'
        elif sma is False:
            sma_tag = f'<span style="color:{C_RED};font-size:0.68rem;">↓ SMA20</span>'

        chg1w_tag = ""
        if chg1w is not None:
            c1w = C_GREEN if chg1w >= 0 else C_RED
            chg1w_tag = (f'<span style="color:{c1w};font-size:0.72rem;'
                         f'font-family:{FONT_MONO};">1S: {chg1w:+.1%}</span>')

        # ── Mini SVG sparkline (180×54 — 50% más grande que antes) ─
        spark_svg = ""
        # Filtrar NaN/inf antes de generar el SVG (IPOs recientes pueden tener datos sucios)
        spark_clean = [v for v in spark if isinstance(v, (int, float)) and np.isfinite(v)]
        try:
            if len(spark_clean) >= 4:
                w_svg, h_svg = 180, 54
                lo, hi = min(spark_clean), max(spark_clean)
                rng = hi - lo if hi != lo else 1.0
                pts = " ".join(
                    f"{i*(w_svg/(len(spark_clean)-1)):.1f},{h_svg - (v-lo)/rng*(h_svg-4):.1f}"
                    for i, v in enumerate(spark_clean)
                )
                spark_clr = C_GREEN if chg >= 0 else C_RED
                fill_id   = f"sfill_{t.replace('-','').replace('.','')}"
                pts_fill  = (f"0,{h_svg} " + pts + f" {w_svg},{h_svg}")
                last_y    = f"{h_svg - (spark_clean[-1]-lo)/rng*(h_svg-4):.1f}"
                spark_svg = (
                    f'<svg width="100%" height="{h_svg}" viewBox="0 0 {w_svg} {h_svg}" '
                    f'preserveAspectRatio="none" '
                    f'style="display:block;margin:8px 0 4px;overflow:visible;">'
                    f'<defs><linearGradient id="{fill_id}" x1="0" y1="0" x2="0" y2="1">'
                    f'<stop offset="0%" stop-color="{spark_clr}" stop-opacity=".22"/>'
                    f'<stop offset="100%" stop-color="{spark_clr}" stop-opacity="0"/>'
                    f'</linearGradient></defs>'
                    f'<polyline points="{pts_fill}" fill="url(#{fill_id})" stroke="none"/>'
                    f'<polyline points="{pts}" fill="none" stroke="{spark_clr}" '
                    f'stroke-width="1.8" stroke-linejoin="round" stroke-linecap="round"/>'
                    f'<circle cx="{w_svg}" cy="{last_y}" r="3" fill="{spark_clr}" opacity=".9"/>'
                    f'</svg>'
                )
        except Exception:
            spark_svg = ""

        # ── Colores según dirección ─────────────────────────────
        prev_clr = C_GREEN if chg_prev >= 0 else C_RED
        prev_arr = "▲" if chg_prev >= 0 else "▼"
        open_clr = C_GREEN if chg_open >= 0 else C_RED
        open_arr = "▲" if chg_open >= 0 else "▼"
        has_open = pd_.get("day_open", 0) > 0
        pnl_val  = float(row_data["P&L $"])
        pnl_clr  = C_GREEN if pnl_val >= 0 else C_RED
        weight_w = min(100, int(float(row_data["Peso"]) * 100 * 4))  # scale for bar

        # RSI badge with background
        rsi_badge = ""
        if rsi is not None:
            if rsi_clr in (C_GREEN, C_GREEN_LT):
                rsi_bg = "63,191,143"
            elif rsi_clr == C_RED:
                rsi_bg = "226,103,74"
            else:
                rsi_bg = "143,139,130"
            rsi_badge = (
                f'<span style="background:rgba({rsi_bg},.12);'
                f'color:{rsi_clr};border:1px solid {rsi_clr}22;border-radius:5px;'
                f'padding:1px 7px;font-size:0.68rem;font-family:{FONT_MONO};'
                f'font-weight:700;">{rsi_txt}</span>'
            )
        vol_badge = (
            f'<span style="color:{C_MUTED};font-size:0.68rem;font-family:{FONT_MONO};'
            f'background:rgba({RGB_TEXT},0.04);border-radius:5px;padding:1px 6px;">{vol_txt}</span>'
            if vol_txt else ""
        )

        open_row = (
            f'<div style="font-size:0.68rem;color:{open_clr};font-family:{FONT_MONO};'
            f'margin-top:1px;opacity:.85;">{open_arr} {abs(chg_open):.2%} '
            f'<span style="color:{C_DIM};font-size:.6rem;">apertura</span></div>'
            if has_open else ""
        )

        badges_html = " ".join(b for b in [rsi_badge, chg1w_tag, sma_tag, vol_badge] if b)

        cards_html += (
            f'<div class="mp-card" style="background:{bg};border:1px solid {brd};border-radius:12px;'
            f'padding:16px 18px 14px;display:flex;flex-direction:column;gap:0;min-width:0;">'
            f'<div style="display:flex;justify-content:space-between;align-items:flex-start;margin-bottom:2px;">'
            f'<div>'
            f'<div style="font-family:{FONT_MONO};font-weight:900;font-size:0.95rem;'
            f'color:{C_TEXT};letter-spacing:0.2px;line-height:1;">{t}</div>'
            f'<div style="font-family:{FONT_MONO};font-size:1.5rem;font-weight:700;'
            f'color:{C_TEXT};line-height:1.1;margin-top:3px;letter-spacing:-1px;">'
            f'${price:,.2f}</div>'
            f'</div>'
            f'<div style="text-align:right;">'
            f'<div style="font-family:{FONT_MONO};font-size:1.3rem;font-weight:700;'
            f'color:{prev_clr};line-height:1;">{prev_arr} {abs(chg_prev):.2%}</div>'
            f'<div style="font-size:0.6rem;color:{C_DIM};margin-top:1px;font-family:{FONT_MONO};">'
            f'vs cierre anterior</div>'
            f'{open_row}'
            f'</div>'
            f'</div>'
            f'{spark_svg}'
            f'<div style="height:1px;background:rgba({RGB_TEXT},0.05);margin:4px 0;"></div>'
            f'<div style="display:flex;gap:6px;flex-wrap:wrap;align-items:center;margin-top:4px;">'
            f'{badges_html}'
            f'</div>'
            f'<div style="display:flex;justify-content:space-between;align-items:center;margin-top:8px;">'
            f'<div>'
            f'<div style="font-size:0.62rem;color:{C_DIM};font-family:{FONT_MONO};'
            f'text-transform:uppercase;letter-spacing:.5px;">P&amp;L</div>'
            f'<div style="font-family:{FONT_MONO};font-weight:700;font-size:0.88rem;'
            f'color:{pnl_clr};">${pnl_val:+,.2f}</div>'
            f'</div>'
            f'<div style="text-align:right;">'
            f'<div style="font-size:0.62rem;color:{C_DIM};font-family:{FONT_MONO};'
            f'text-transform:uppercase;letter-spacing:.5px;">CARTERA</div>'
            f'<div style="font-family:{FONT_MONO};font-weight:700;font-size:0.88rem;'
            f'color:{C_TEXT2};">{float(row_data["Peso"]):.1%}</div>'
            f'</div>'
            f'</div>'
            f'<div style="height:3px;background:rgba({RGB_TEXT},0.05);border-radius:2px;margin-top:6px;overflow:hidden;">'
            f'<div style="height:100%;width:{weight_w}%;background:linear-gradient(90deg,{clr},rgba({RGB_TEXT},.1));'
            f'border-radius:2px;transition:width .4s ease;"></div>'
            f'</div>'
            f'</div>'
        )

    if _pulse_table_mode:
        # ── Modo tabla compacta ───────────────────────────────
        _tbl_rows = ""
        for _, _rd in df_live.iterrows():
            _tt   = str(_rd["Emisora"])
            _ppd  = pulse.get(_tt, {})
            _pc   = _ppd.get("change_vs_prev", _ppd.get("change_1d", 0.0)) or 0.0
            _pr   = _ppd.get("price", float(_rd["Precio"]))
            _rsi  = _ppd.get("rsi14")
            _pnl  = float(_rd["P&L $"])
            _pnlp = float(_rd["P&L %"])
            _peso = float(_rd["Peso"])
            _dc   = C_GREEN if _pc >= 0 else C_RED
            _pc_arr = "▲" if _pc >= 0 else "▼"
            _pnl_c = C_GREEN if _pnl >= 0 else C_RED
            _rsi_c = (C_RED if (_rsi or 50) >= 70 else
                      C_GREEN if (_rsi or 50) <= 30 else C_MUTED)
            _rsi_s = f"{_rsi:.0f}" if _rsi else "—"
            _tbl_rows += f"""
<tr onmouseover="this.style.background='rgba({RGB_TEXT},0.025)'"
    onmouseout="this.style.background='transparent'"
    style="border-bottom:1px solid rgba({RGB_TEXT},0.04);transition:background .15s;">
  <td style="padding:10px 16px;font-family:{FONT_MONO};font-weight:800;
             font-size:0.88rem;color:{C_BLUE};white-space:nowrap;">{_tt}</td>
  <td style="padding:10px 16px;font-family:{FONT_MONO};font-weight:700;
             font-size:0.88rem;color:{C_TEXT};white-space:nowrap;">${_pr:,.2f}</td>
  <td style="padding:10px 12px;font-family:{FONT_MONO};font-size:0.88rem;
             font-weight:700;color:{_dc};white-space:nowrap;">
    {_pc_arr} {abs(_pc):.2%}</td>
  <td style="padding:10px 12px;font-family:{FONT_MONO};font-size:0.84rem;
             font-weight:700;color:{_pnl_c};white-space:nowrap;">
    {_pnlp*100:+.2f}%</td>
  <td style="padding:10px 12px;font-family:{FONT_MONO};font-size:0.84rem;
             font-weight:700;color:{_rsi_c};white-space:nowrap;">RSI {_rsi_s}</td>
  <td style="padding:10px 16px;min-width:110px;">
    <div style="display:flex;align-items:center;gap:7px;">
      <div style="flex:1;background:rgba({RGB_TEXT},0.06);border-radius:3px;height:3px;">
        <div style="width:{min(100,_peso*100*4):.0f}%;height:100%;
                    background:{C_BLUE};border-radius:3px;"></div>
      </div>
      <span style="font-size:0.74rem;color:{C_MUTED};font-family:{FONT_MONO};
                   white-space:nowrap;">{_peso:.1%}</span>
    </div>
  </td>
</tr>"""
        _th2 = (f"padding:9px 16px;text-align:left;font-family:{FONT_MONO};"
                f"font-size:0.67rem;font-weight:700;color:{C_DIM};text-transform:uppercase;"
                f"letter-spacing:.9px;border-bottom:1px solid rgba({RGB_TEXT},0.07);"
                f"background:rgba({RGB_TEXT},0.025);white-space:nowrap;")
        st.markdown(f"""
<div style="border-radius:10px;overflow:hidden;border:1px solid rgba({RGB_TEXT},0.07);
            margin-bottom:16px;">
  <table style="width:100%;border-collapse:collapse;">
    <thead><tr>
      <th style="{_th2}">Ticker</th>
      <th style="{_th2}">Precio</th>
      <th style="{_th2}">Hoy</th>
      <th style="{_th2}">P&amp;L</th>
      <th style="{_th2}">RSI</th>
      <th style="{_th2}">Peso</th>
    </tr></thead>
    <tbody>{_tbl_rows}</tbody>
  </table>
</div>
""", unsafe_allow_html=True)
    else:
        # ── Modo tarjetas (grid) ──────────────────────────────
        st.markdown(f"""
<div style="display:grid;grid-template-columns:repeat(auto-fill,minmax(220px,1fr));
            gap:14px;margin-bottom:16px;">
  {cards_html}
</div>
""", unsafe_allow_html=True)

    # SECCIÓN 4: TABLA DE POSICIONES
    # ═══════════════════════════════════════════════════════════
    st.markdown(
        "<div style='font-size:0.72rem;font-weight:700;letter-spacing:1.2px;"
        f"color:{C_BLUE};text-transform:uppercase;font-family:{FONT_MONO};"
        "margin:20px 0 10px;position:relative;padding-bottom:8px;"
        f"border-bottom:1px solid rgba({RGB_TEXT},0.07);'>"
        "MIS POSICIONES"
        "<div style='position:absolute;bottom:-1px;left:0;width:36px;height:2px;"
        f"background:linear-gradient(90deg,{C_BLUE},rgba({RGB_BLUE},0));border-radius:2px;'>"
        "</div></div>",
        unsafe_allow_html=True)

    # ── HTML table with inline mini-sparklines ────────────────
    _rows_pos = ""
    for _, _rd in df_live.iterrows():
        _t       = str(_rd["Emisora"])
        _pd      = pulse.get(_t, {})
        _spark   = [v for v in _pd.get("spark_prices", [])
                    if isinstance(v, (int, float)) and np.isfinite(v)]
        _price   = float(_rd["Precio"])
        _pnl_pct = float(_rd["P&L %"])
        _day_pct = float(_rd["Var. Día %"])
        _peso    = float(_rd["Peso"])
        _valor   = float(_rd["Valor"])
        _pnl_usd = float(_rd["P&L $"])
        _shares  = float(_rd["Títulos"])
        _avg     = float(_rd["Cto. Prom."])
        _drift   = float(_rd.get("Drift", 0) or 0)

        _pnl_rgb  = "63,191,143" if _pnl_pct >= 0 else "226,103,74"
        _pnl_clr  = C_GREEN  if _pnl_pct >= 0 else C_RED
        _day_clr  = C_GREEN  if _day_pct >= 0 else C_RED
        _day_arr  = "▲"        if _day_pct >= 0 else "▼"
        _drclr    = (C_GREEN if _drift > 0.005 else
                     C_RED if _drift < -0.005 else C_MUTED)

        _mini = ""
        if len(_spark) >= 4:
            _ws, _hs = 80, 28
            _lo, _hi = min(_spark), max(_spark)
            _rng = _hi - _lo if _hi != _lo else 1.0
            _sc  = C_GREEN if _day_pct >= 0 else C_RED
            _fid = f"spf_{_t.replace('-','').replace('.','')}"
            _pts = " ".join(
                f"{i*(_ws/(len(_spark)-1)):.1f},{_hs-(_v-_lo)/_rng*(_hs-3):.1f}"
                for i, _v in enumerate(_spark))
            _pf  = f"0,{_hs} " + _pts + f" {_ws},{_hs}"
            _ly  = f"{_hs-(_spark[-1]-_lo)/_rng*(_hs-3):.1f}"
            _mini = (
                f'<svg width="{_ws}" height="{_hs}" viewBox="0 0 {_ws} {_hs}" '
                f'preserveAspectRatio="none">'
                f'<defs><linearGradient id="{_fid}" x1="0" y1="0" x2="0" y2="1">'
                f'<stop offset="0%" stop-color="{_sc}" stop-opacity=".18"/>'
                f'<stop offset="100%" stop-color="{_sc}" stop-opacity="0"/>'
                f'</linearGradient></defs>'
                f'<polygon points="{_pf}" fill="url(#{_fid})"/>'
                f'<polyline points="{_pts}" fill="none" stroke="{_sc}" '
                f'stroke-width="1.5" stroke-linejoin="round" stroke-linecap="round"/>'
                f'<circle cx="{_ws}" cy="{_ly}" r="2.5" fill="{_sc}"/>'
                f'</svg>'
            )

        _pw = min(100, _peso * 100 * 4)
        _rows_pos += f"""
<tr onmouseover="this.style.background='rgba({RGB_TEXT},0.025)'"
    onmouseout="this.style.background='transparent'"
    style="border-bottom:1px solid rgba({RGB_TEXT},0.04);transition:background .15s;">
  <td style="padding:12px 20px 12px 20px;white-space:nowrap;">
    <div style="font-family:{FONT_MONO};font-weight:800;font-size:0.88rem;
                color:{C_BLUE};background:rgba({RGB_BLUE},.1);
                border:1px solid rgba({RGB_BLUE},.2);border-radius:6px;
                padding:3px 10px;display:inline-block;">{_t}</div>
    <div style="font-size:0.67rem;color:{C_DIM};font-family:{FONT_MONO};
                margin-top:3px;">{_shares:.4f} × ${_avg:,.2f}</div>
  </td>
  <td style="padding:10px 16px;">
    {_mini if _mini else '<div style="width:80px;height:28px;background:rgba(236,232,223,0.025);border-radius:4px;"></div>'}
  </td>
  <td style="padding:10px 16px;font-family:{FONT_MONO};font-weight:700;
             font-size:0.9rem;color:{C_TEXT};white-space:nowrap;">${_price:,.2f}</td>
  <td style="padding:10px 12px;white-space:nowrap;">
    <div style="background:rgba({_pnl_rgb},.1);color:{_pnl_clr};
                border:1px solid rgba({_pnl_rgb},.22);border-radius:20px;
                padding:3px 10px;font-family:{FONT_MONO};
                font-size:0.82rem;font-weight:700;display:inline-block;">
      {_pnl_pct*100:+.2f}%</div>
    <div style="font-size:0.68rem;color:{C_DIM};font-family:{FONT_MONO};
                margin-top:2px;">${_pnl_usd:+,.2f}</div>
  </td>
  <td style="padding:10px 12px;font-family:{FONT_MONO};font-size:0.86rem;
             font-weight:700;color:{_day_clr};white-space:nowrap;">
    {_day_arr} {abs(_day_pct*100):.2f}%</td>
  <td style="padding:10px 16px;font-family:{FONT_MONO};font-size:0.86rem;
             color:{C_TEXT};font-weight:600;white-space:nowrap;">${_valor:,.2f}</td>
  <td style="padding:10px 20px 10px 16px;min-width:130px;">
    <div style="display:flex;align-items:center;gap:8px;">
      <div style="flex:1;background:rgba({RGB_TEXT},0.06);border-radius:4px;
                  height:4px;overflow:hidden;min-width:60px;">
        <div style="width:{_pw:.0f}%;height:100%;background:{C_BLUE};border-radius:4px;"></div>
      </div>
      <span style="font-family:{FONT_MONO};font-size:0.76rem;color:{C_MUTED};
                   white-space:nowrap;min-width:38px;text-align:right;">
        {_peso*100:.1f}%</span>
    </div>
  </td>
  <td style="padding:10px 20px 10px 12px;font-family:{FONT_MONO};
             font-size:0.82rem;font-weight:600;color:{_drclr};white-space:nowrap;">
    {f'{_drift*100:+.1f}pp' if abs(_drift) > 0.001 else '—'}</td>
</tr>"""

    _th = (f"padding:10px 16px;text-align:left;font-family:{FONT_MONO};"
           f"font-size:0.67rem;font-weight:700;color:{C_DIM};text-transform:uppercase;"
           f"letter-spacing:.9px;border-bottom:1px solid rgba({RGB_TEXT},0.07);"
           f"background:rgba({RGB_TEXT},0.025);white-space:nowrap;")
    st.markdown(f"""
<div style="border-radius:20px;overflow:hidden;border:1px solid rgba({RGB_TEXT},0.07);
            margin-bottom:8px;">
  <table style="width:100%;border-collapse:collapse;">
    <thead><tr>
      <th style="{_th}padding-left:20px;">Emisora</th>
      <th style="{_th}">Intradía</th>
      <th style="{_th}">Precio</th>
      <th style="{_th}padding-left:12px;">P&amp;L</th>
      <th style="{_th}padding-left:12px;">Hoy</th>
      <th style="{_th}">Valor</th>
      <th style="{_th}">Peso</th>
      <th style="{_th}padding-right:20px;">Drift</th>
    </tr></thead>
    <tbody>{_rows_pos}</tbody>
  </table>
</div>
""", unsafe_allow_html=True)

    # ═══════════════════════════════════════════════════════════
    # SECCIÓN 4.5: EARNINGS CALENDAR + DIVIDENDOS
    # ═══════════════════════════════════════════════════════════
    section("PRÓXIMOS EVENTOS")
    _evts = fetch_events_data(tuple(sorted(tickers)))
    _today = _today_dt().date()
    _col_earn, _col_div = st.columns(2, gap="small")

    with _col_earn:
        st.markdown(
            f"<div style='font-size:0.7rem;font-weight:700;color:{C_TEXT2};"
            f"letter-spacing:1px;text-transform:uppercase;font-family:{FONT_MONO};"
            "margin-bottom:10px;'>📅 Earnings</div>",
            unsafe_allow_html=True,
        )
        _earn_rows = []
        for _t, _ev in _evts.items():
            _ne = _ev.get("next_earnings")
            if _ne is None:
                continue
            try:
                _nd = _ne.date() if hasattr(_ne, "date") else _ne
                _days = (_nd - _today).days
                _earn_rows.append((_t, _nd, _days))
            except Exception:
                pass
        _earn_rows.sort(key=lambda x: x[2])
        if _earn_rows:
            for _et, _ed, _dd in _earn_rows:
                if _dd < -7:
                    continue
                if _dd < 0:
                    _clr, _badge = C_DIM, f"Hace {abs(_dd)}d"
                elif _dd == 0:
                    _clr, _badge = C_RED, "¡Hoy!"
                elif _dd <= 7:
                    _clr, _badge = C_GOLD, f"En {_dd}d"
                else:
                    _clr, _badge = C_BLUE, f"En {_dd}d"
                st.markdown(
                    f"<div style='display:flex;justify-content:space-between;"
                    f"align-items:center;padding:8px 12px;"
                    f"background:rgba({RGB_TEXT},0.03);border-radius:10px;"
                    f"border:1px solid rgba({RGB_TEXT},0.06);margin-bottom:5px;'>"
                    f"<span style='font-family:{FONT_MONO};font-size:0.82rem;"
                    f"color:{C_TEXT};font-weight:600;'>{_et}</span>"
                    f"<div style='text-align:right;'>"
                    f"<div style='font-family:{FONT_MONO};font-size:0.78rem;"
                    f"color:{_clr};font-weight:700;'>{_badge}</div>"
                    f"<div style='font-size:0.62rem;color:{C_DIM};'>"
                    f"{_ed.strftime('%d %b %Y')}</div></div></div>",
                    unsafe_allow_html=True,
                )
        else:
            st.caption("Sin earnings próximos disponibles.")

    with _col_div:
        st.markdown(
            f"<div style='font-size:0.7rem;font-weight:700;color:{C_TEXT2};"
            f"letter-spacing:1px;text-transform:uppercase;font-family:{FONT_MONO};"
            "margin-bottom:10px;'>💰 Dividendos</div>",
            unsafe_allow_html=True,
        )
        _div_rows = [(t, e) for t, e in _evts.items() if e.get("annual_div", 0) > 0]
        _total_annual_income = 0.0
        if _div_rows:
            for _dt, _de in _div_rows:
                _dy   = _de.get("div_yield", 0) * 100
                _ann  = _de.get("annual_div", 0)
                _ex   = _de.get("next_ex_date")
                _ex_s = _ex.strftime("%d %b") if _ex else "—"
                _sh   = float(hdf.loc[hdf["Ticker"] == _dt, "Shares"].sum()) if not hdf.empty else 0
                _inc  = _sh * _ann
                _total_annual_income += _inc
                st.markdown(
                    f"<div style='padding:8px 12px;background:rgba({RGB_TEXT},0.03);"
                    f"border-radius:10px;border:1px solid rgba({RGB_TEXT},0.06);"
                    f"margin-bottom:5px;'>"
                    f"<div style='display:flex;justify-content:space-between;'>"
                    f"<span style='font-family:{FONT_MONO};font-size:0.82rem;"
                    f"color:{C_TEXT};font-weight:600;'>{_dt}</span>"
                    f"<span style='font-family:{FONT_MONO};font-size:0.82rem;"
                    f"color:{C_GREEN};font-weight:700;'>{_dy:.2f}%</span></div>"
                    f"<div style='display:flex;gap:14px;margin-top:3px;'>"
                    f"<span style='font-size:0.65rem;color:{C_DIM};'>${_ann:.2f}/acción</span>"
                    f"<span style='font-size:0.65rem;color:{C_DIM};'>Ex-div: {_ex_s}</span>"
                    + (f"<span style='font-size:0.65rem;color:{C_MUTED};'>Ingreso: ${_inc:.2f}/año</span>" if _inc > 0 else "")
                    + f"</div></div>",
                    unsafe_allow_html=True,
                )
            if _total_annual_income > 0:
                st.markdown(
                    f"<div style='margin-top:6px;padding:6px 12px;"
                    f"background:rgba({RGB_GREEN},0.06);border-radius:8px;"
                    f"border:1px solid rgba({RGB_GREEN},0.15);font-family:{FONT_MONO};"
                    f"font-size:0.75rem;color:{C_GREEN};'>"
                    f"Total ingreso anual: <b>${_total_annual_income:.2f}</b></div>",
                    unsafe_allow_html=True,
                )
        else:
            st.caption("Ninguna posición paga dividendos.")

    # ═══════════════════════════════════════════════════════════
    # SECCIÓN 5: ACTIVIDAD RECIENTE (HTML auto-contenido)
    # ═══════════════════════════════════════════════════════════
    txns = transactions_df()
    if not txns.empty:
        recent = _sort_txns(txns).iloc[::-1].head(6)
        _act_style = {   # tipo: (color, rgb, icono, signo)
            "BUY":        (C_GREEN, "63,191,143",  "↑", "+"),
            "SELL":       (C_RED, "226,103,74",  "↓", "-"),
            "ADJUSTMENT": (C_GOLD, "227,178,60",  "⟳", ""),
            "DIVIDEND":   (C_CYAN, "124,196,216", "$", "+"),
            "DEPOSIT":    (C_BLUE, "111,155,216", "⇣", "+"),
            "WITHDRAW":   (C_PURPLE, "181,156,240", "⇡", "-"),
        }
        rows_html = ""
        for _, r in recent.iterrows():
            _tp     = str(r["Type"]).upper()
            clr, bg_rgb, icon, sign = _act_style.get(_tp, _act_style["BUY"])
            _sh, _px = float(r["Shares"]), float(r["Price"])
            is_cash = _tp in _CASH_TYPES
            monto   = _txn_amount(_sh, _px) if is_cash else _sh * _px
            tipo    = TXN_LABELS.get(_tp, _tp)
            notes_s = f" · {r['Notes']}" if str(r.get("Notes","")).strip() else ""
            _detail = (tipo if is_cash else
                       f"{tipo} · {_sh:.4f} @ ${_px:.2f}" if _tp != "ADJUSTMENT" else
                       f"{tipo} · {_sh:.4f} títulos · costo ${_px:.2f}")
            if _tp == "ADJUSTMENT":
                monto = _sh * _px
            rows_html += f"""
<div style="display:flex;justify-content:space-between;align-items:center;
            padding:10px 0;border-bottom:1px solid rgba({RGB_TEXT},0.04);">
  <div style="display:flex;align-items:center;gap:12px;">
    <div style="width:30px;height:30px;border-radius:50%;flex-shrink:0;
                background:rgba({bg_rgb},0.12);display:flex;align-items:center;
                justify-content:center;font-size:1rem;color:{clr};font-weight:700;">{icon}</div>
    <div>
      <span style="font-family:{FONT_MONO};font-weight:700;color:{C_TEXT};
                   font-size:0.88rem;">{r["Ticker"]}</span>
      <span style="font-size:0.76rem;color:{C_MUTED};margin-left:8px;">
        {_detail}{notes_s}
      </span>
    </div>
  </div>
  <div style="text-align:right;flex-shrink:0;">
    <div style="font-family:{FONT_MONO};font-weight:700;color:{clr};
                font-size:0.88rem;">{sign}${monto:,.2f}</div>
    <div style="font-size:0.7rem;color:{C_LINE};">{r["Date"].date()}</div>
  </div>
</div>"""

        st.markdown(f"""
<div style="margin-top:16px;">
  <div style="font-size:0.72rem;font-weight:700;letter-spacing:1.2px;color:{C_BLUE};
              text-transform:uppercase;font-family:{FONT_MONO};margin-bottom:12px;
              position:relative;padding-bottom:8px;border-bottom:1px solid rgba({RGB_TEXT},0.07);">
    ACTIVIDAD RECIENTE
    <div style="position:absolute;bottom:-1px;left:0;width:36px;height:2px;
                background:linear-gradient(90deg,{C_BLUE},rgba({RGB_BLUE},0));border-radius:2px;"></div>
  </div>
  <div style="background:rgba({RGB_CARD2},0.6);border:1px solid rgba({RGB_TEXT},0.07);
              border-radius:12px;padding:4px 20px 4px;
              box-shadow:0 4px 24px rgba({RGB_BLACK},0.2);">
    {rows_html}
  </div>
</div>
""", unsafe_allow_html=True)
