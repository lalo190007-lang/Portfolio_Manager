"""Página Construir: arma un portafolio desde cero por mercados (EE. UU., México, FIBRAs/REITs, renta fija, cripto).

Flujo: perfil y % por mercado → universo editable → parámetros → construir. Se comparan los activos en pesos
(CETES como tasa libre de riesgo) pero CADA activo se muestra y se compra en su moneda: dólares para los de EE. UU.,
pesos para los .MX. Nada de esta página registra compras ni pisa un portafolio sin confirmación."""

from datetime import timedelta

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from pmgr.config import _today_dt, _today_mx, is_mxn_ticker, quote_ccy
from pmgr.data import (
    fetch_cetes_checked,
    fetch_live_prices,
    fx_now,
)
from pmgr.insights import cluster_order
from pmgr.optimizer import (
    STRATEGIES,
    _portfolio_stats,
    _robust_cov,
    _robust_mu,
    apply_mu_overrides,
    get_constrained_frontier,
    optimize_to_target_weights,
)
from pmgr.storage import (
    _load_banxico_token,
    apply_portfolio_data,
    list_portfolios,
    load_portfolio,
    save_built_portfolio,
)
from pmgr.theme import (
    C_BLUE,
    C_CYAN,
    C_GOLD,
    C_GREEN,
    C_GREEN_DK,
    C_GREEN_DKR,
    C_GREEN_MD,
    C_MUTED,
    C_ORANGE,
    C_PANEL_HI,
    C_RED,
    C_RED_DK,
    C_RED_DKR,
    C_RED_STRONG,
    C_TEXT2,
    FONT_MONO_NAME,
    PLOTLY_CONFIG,
    _pl,
    RGB_BLACK,
    empty_state,
    kpi_card,
    loading,
    section,
    show_chart,
)
from pmgr.universe import (
    GBM_RULE,
    MARKET_LABELS,
    MARKETS,
    PROFILES,
    STALE,
    UNIVERSE,
    alloc_total,
    buy_list,
    check_limits_feasible,
    fixed_return_overrides,
    limit_violations,
    make_build_settings,
    market_limits,
    market_weights,
    mxn_price_frame,
    returns_from_prices,
    select_best,
)

_STRAT_LABEL = {"SmartCluster": "Equilibrada (Sharpe con tope por grupo)", "MinVar": "Mínimo riesgo",
                "MaxReturn": "Máximo retorno", "ERC": "Riesgo parejo (ERC)"}
_PROFILE_NAMES = list(PROFILES)


# ─────────────────────────────────────────────────────────────
# ESTADO DE LOS CONTROLES
# ─────────────────────────────────────────────────────────────

def _apply_profile() -> None:
    """Al elegir un perfil se cargan sus % por mercado (Personalizado conserva los actuales)."""
    prof = PROFILES.get(st.session_state.get("bld_profile"))
    if prof:
        for m in MARKETS:
            st.session_state[f"bld_alloc_{m}"] = int(prof.get(m, 0))


def _alloc_edited() -> None:
    st.session_state["bld_profile"] = "Personalizado"


def _init_state() -> None:
    st.session_state.setdefault("bld_profile", "Balanceado")
    for m in MARKETS:
        st.session_state.setdefault(f"bld_alloc_{m}", int(PROFILES["Balanceado"][m]))
    st.session_state.setdefault("bld_extra", {})          # {ticker: mercado} agregados a mano
    # Valores iniciales por estado (no por `value=`/`default=`): así sobreviven al cambiar de página sin avisos de Streamlit
    for m in MARKETS:
        st.session_state.setdefault(f"bld_inc_{m}", list(UNIVERSE[m]))
    for k, v in (("bld_max_assets", 12), ("bld_max_w", 20), ("bld_strategy", "SmartCluster"), ("bld_years", 3),
                 ("bld_cetes_auto", True), ("bld_cetes_manual", 9.0), ("bld_gbm", True), ("bld_nclusters", 4),
                 ("bld_maxcluster", 60), ("bld_cap_ccy", "MXN"), ("bld_whole", True),
                 ("bld_capital_mxn", 0.0), ("bld_capital_usd", 0.0)):
        st.session_state.setdefault(k, v)


def _alloc() -> dict[str, int]:
    return {m: int(st.session_state.get(f"bld_alloc_{m}", 0) or 0) for m in MARKETS}


def _universe_selection() -> tuple[list[str], dict[str, str]]:
    """Tickers incluidos (universo menos exclusiones, más los agregados) y su mercado."""
    mkt: dict[str, str] = {}
    out: list[str] = []
    for m in MARKETS:
        inc = st.session_state.get(f"bld_inc_{m}")
        inc = UNIVERSE[m] if inc is None else [t for t in inc if t in UNIVERSE[m]]
        for t in inc:
            mkt[t] = m
            out.append(t)
    for t, m in (st.session_state.get("bld_extra") or {}).items():
        if t not in mkt:
            mkt[t] = m
            out.append(t)
    return list(dict.fromkeys(out)), mkt


# ─────────────────────────────────────────────────────────────
# CONSTRUCCIÓN
# ─────────────────────────────────────────────────────────────

def _build(cfg: dict) -> dict:
    """Descarga, selecciona, optimiza y comprueba. Devuelve un diccionario con el resultado o con `error`."""
    tickers, mkt = cfg["tickers"], cfg["mkt"]
    end = _today_dt()
    start = end - timedelta(days=int(365.25 * cfg["years"]) + 7)
    try:
        px, fx_hist = mxn_price_frame(tickers, start.strftime("%Y-%m-%d"), (end + timedelta(days=1)).strftime("%Y-%m-%d"))
    except RuntimeError as e:
        return {"error": str(e)}
    if px.empty:
        return {"error": "Yahoo Finance no devolvió precios para el universo. Intenta de nuevo en unos minutos."}

    sel = select_best(px, cfg["alloc"], cfg["max_assets"], cfg["max_w"], mkt)
    notes = list(sel["messages"])
    missing = [t for t in tickers if t not in px.columns]
    gone = {t: "sin datos en Yahoo" for t in missing}
    gone.update(sel["dropped"])
    for t, why in gone.items():
        if t in GBM_RULE and cfg["gbm_enabled"]:
            notes.append(f"**{t}** (fondo GBM) no tiene datos suficientes en Yahoo ({why}): su retorno declarado "
                         "ligado a CETES no se puede usar sin historial para medir su riesgo, así que queda fuera.")
    if not sel["selected"]:
        return {"error": " ".join(sel["messages"]) or "No se pudo seleccionar ningún activo.", "notes": notes,
                "unavailable": gone}

    n_by = {m: len(v) for m, v in sel["by_market"].items()}
    limits = market_limits(cfg["alloc"])
    problems = check_limits_feasible(n_by, limits, cfg["max_w"])
    if problems:
        return {"error": "Los límites por mercado no se pueden cumplir con esta configuración:\n- " +
                "\n- ".join(problems), "notes": notes, "unavailable": gone}

    def _optimize(chosen: list[str]):
        rets = returns_from_prices(px, chosen)
        overrides = fixed_return_overrides(cfg["cetes"], cfg["gbm_rule"], chosen) if cfg["gbm_enabled"] else {}
        gl = {"groups": {t: mkt[t] for t in chosen}, "limits": limits}
        w = optimize_to_target_weights(
            chosen, rets, cfg["cetes"], cfg["strategy"], cfg["max_w"], n_clusters=cfg["n_clusters"],
            max_cluster_w=cfg["max_cluster_w"], min_assets=1, group_limits=gl, mu_overrides=overrides or None)
        w = {t: float(v) for t, v in w.items() if v > 1e-4}
        tot = sum(w.values())
        return {t: v / tot for t, v in w.items()}, rets, overrides, gl

    chosen = sel["selected"]
    w, rets, overrides, gl = _optimize(chosen)
    # Posiciones minúsculas (< 0.5 %) o en cero no valen el trámite: se quitan y se vuelve a optimizar con las que quedan
    # (así Rebalanceo, que optimiza lo que realmente tienes, llega a los mismos pesos). Si quitarlas hiciera imposibles
    # los límites por mercado, se conserva el resultado anterior.
    for _ in range(4):
        held = [t for t in chosen if w.get(t, 0.0) >= 0.005]
        if len(held) == len(chosen):
            break
        n_keep = {m: sum(1 for t in held if mkt[t] == m) for m in limits}
        if len(held) < 2 or check_limits_feasible(n_keep, limits, cfg["max_w"]):
            break
        w2, rets2, ov2, gl2 = _optimize(held)
        if limit_violations(w2, mkt, limits):
            break
        small = [t for t in chosen if t not in held and w.get(t, 0.0) > 0]
        if small:
            notes.append("Se quitaron por pesar menos de 0.5 %: " + ", ".join(sorted(small)) + ".")
        chosen, w, rets, overrides, gl = held, w2, rets2, ov2, gl2
    violations = limit_violations(w, mkt, limits)

    mu = apply_mu_overrides(_robust_mu(rets, chosen), chosen, overrides)
    cov = _robust_cov(rets, chosen)
    wv = np.array([w.get(t, 0.0) for t in chosen])
    ret, vol, sharpe = _portfolio_stats(wv, mu, cov, cfg["cetes"])
    frontier = get_constrained_frontier(chosen, rets, cfg["cetes"], cfg["max_w"], group_limits=gl,
                                        mu_overrides=overrides or None)
    return {
        "weights": w, "stats": (ret, vol, sharpe), "mu": dict(zip(chosen, mu)),
        "vol": dict(zip(chosen, np.sqrt(np.diag(cov)))), "frontier": frontier, "universe_used": list(chosen),
        "corr": rets[[t for t in chosen if t in w]].corr(),
        "by_market": {m: [t for t in chosen if t in w and mkt[t] == m] for m in sel["by_market"]}, "mkt": mkt, "limits": limits,
        "violations": violations, "notes": notes, "unavailable": gone, "overrides": overrides,
        "scores": sel["scores"], "cfg": cfg, "fx_last": float(fx_hist.iloc[-1]),
        "built_at": str(_today_mx()),
    }


# ─────────────────────────────────────────────────────────────
# PRESENTACIÓN
# ─────────────────────────────────────────────────────────────

def _fmt_money(v: float, ccy: str) -> str:
    return f"MX${v:,.2f}" if ccy == "MXN" else f"${v:,.2f}"


def _render_market_chart(res: dict) -> None:
    mw = market_weights(res["weights"], res["mkt"])
    ms = [m for m in MARKETS if m in res["limits"] or mw.get(m, 0) > 0]
    labels = [MARKET_LABELS[m] for m in ms]
    fig = go.Figure()
    fig.add_trace(go.Bar(x=[mw.get(m, 0) * 100 for m in ms], y=labels, orientation="h", name="Peso del portafolio",
                         marker=dict(color=[C_RED if res["violations"] and any(MARKET_LABELS[m] in v for v in res["violations"])
                                            else C_BLUE for m in ms]),
                         text=[f"{mw.get(m, 0):.1%}" for m in ms], textposition="inside"))
    fig.add_trace(go.Scatter(x=[res["limits"][m][0] * 100 if m in res["limits"] else None for m in ms], y=labels,
                             mode="markers", name="Mínimo", marker=dict(symbol="line-ns", size=18, color=C_GOLD,
                                                                        line=dict(width=2, color=C_GOLD))))
    fig.add_trace(go.Scatter(x=[res["limits"][m][1] * 100 if m in res["limits"] else None for m in ms], y=labels,
                             mode="markers", name="Máximo", marker=dict(symbol="line-ns", size=18, color=C_ORANGE,
                                                                        line=dict(width=2, color=C_ORANGE))))
    fig.update_layout(**_pl(), title="Mercados vs. límites", height=300,
                      xaxis_title="% del portafolio", bargap=0.45)
    fig.update_yaxes(autorange="reversed")
    show_chart(fig, width="stretch", config=PLOTLY_CONFIG)


def _render_frontier(res: dict) -> None:
    ret, vol, _ = res["stats"]
    fr = res["frontier"]
    fig = go.Figure()
    if fr is not None and not fr.empty:
        fig.add_trace(go.Scatter(x=fr["Volatilidad"] * 100, y=fr["Retorno"] * 100, mode="lines", name="Frontera eficiente",
                                 line=dict(color=C_CYAN, width=2)))
    tks = list(res["weights"])
    fig.add_trace(go.Scatter(x=[res["vol"][t] * 100 for t in tks], y=[res["mu"][t] * 100 for t in tks],
                             mode="markers+text", text=tks, textposition="top center", name="Activos",
                             marker=dict(color=C_MUTED, size=8, symbol="circle-open", line=dict(width=1.5))))
    fig.add_trace(go.Scatter(x=[vol * 100], y=[ret * 100], mode="markers", name="Tu portafolio",
                             marker=dict(color=C_GREEN, size=18, symbol="star", line=dict(color="white", width=1.5))))
    fig.update_layout(**_pl(), title="Frontera eficiente (en pesos)", height=360,
                      hovermode="closest", xaxis_title="Volatilidad anual (%)", yaxis_title="Retorno esperado anual (%)")
    show_chart(fig, width="stretch", config=PLOTLY_CONFIG)


def _render_corr(res: dict) -> None:
    corr = res["corr"]
    if len(corr) < 2:
        return
    order = cluster_order(corr)
    corr = corr.loc[order, order]
    n = len(order)
    fig = go.Figure(go.Heatmap(
        z=corr.values.tolist(), x=order, y=order,
        text=[[f"{corr.iloc[i, j]:.2f}" for j in range(n)] for i in range(n)], texttemplate="%{text}",
        textfont=dict(size=10 if n <= 8 else 8, family=FONT_MONO_NAME),
        colorscale=[[0.0, C_RED_STRONG], [0.2, C_RED_DK], [0.4, C_RED_DKR], [0.5, C_PANEL_HI],
                    [0.6, C_GREEN_DKR], [0.8, C_GREEN_DK], [1.0, C_GREEN_MD]],
        zmin=-1, zmax=1, hovertemplate="<b>%{x} — %{y}</b><br>Correlación: %{z:.3f}<extra></extra>",
        colorbar=dict(thickness=12, len=0.9, bgcolor=f"rgba({RGB_BLACK},0)", borderwidth=0,
                      tickfont=dict(size=9, color=C_MUTED, family=FONT_MONO_NAME))))
    fig.update_layout(**_pl(), title="Correlación (retornos diarios en pesos)", height=max(340, n * 40 + 100))
    fig.update_xaxes(showgrid=False, tickfont=dict(size=10, color=C_TEXT2, family=FONT_MONO_NAME))
    fig.update_yaxes(showgrid=False, autorange="reversed", tickfont=dict(size=10, color=C_TEXT2, family=FONT_MONO_NAME))
    show_chart(fig, width="stretch", config=PLOTLY_CONFIG)


def _weights_table(res: dict) -> pd.DataFrame:
    rows = []
    for t, w in sorted(res["weights"].items(), key=lambda kv: -kv[1]):
        rows.append({"Ticker": t, "Mercado": MARKET_LABELS.get(res["mkt"].get(t, ""), ""), "Moneda": quote_ccy(t),
                     "Peso": w, "Retorno esp. (MXN)": res["mu"].get(t, np.nan), "Riesgo (MXN)": res["vol"].get(t, np.nan),
                     "Retorno fijado": "CETES" if t in res["overrides"] else ""})
    return pd.DataFrame(rows)


def _render_buy_list(res: dict) -> pd.DataFrame | None:
    section("LISTA DE COMPRA")
    c1, c2, c3 = st.columns([1, 1.2, 1.2], vertical_alignment="bottom")
    with c1:
        ccy = st.radio("Capital en", ["MXN", "USD"], key="bld_cap_ccy", horizontal=True)
    fx = fx_now() or res.get("fx_last")
    with c2:
        cap = st.number_input(f"Capital a invertir ({ccy})", min_value=0.0, step=1000.0 if ccy == "MXN" else 100.0,
                              key="bld_capital_mxn" if ccy == "MXN" else "bld_capital_usd")
    with c3:
        whole = st.toggle("Solo títulos enteros", key="bld_whole",
                          help="Redondea hacia abajo a títulos completos (lo habitual en la BMV). "
                               "Apagado permite fracciones, como en brokers de EE. UU. con acciones fraccionadas.")
    if not fx:
        st.error("No hay tipo de cambio USD/MXN disponible para convertir el capital. Intenta de nuevo en unos minutos.")
        return None
    cap_usd = cap / fx if ccy == "MXN" else cap
    cap_mxn = cap if ccy == "MXN" else cap * fx
    st.caption(f"Tipo de cambio usado: {fx:,.4f} MXN por USD  ·  {_fmt_money(cap_mxn, 'MXN')} ≈ {_fmt_money(cap_usd, 'USD')}"
               .replace("$", "\\$"))      # sin escapar, Streamlit lee «$…$» como fórmula y se comen los montos
    if cap <= 0:
        st.info("Indica el capital para ver cuántos títulos comprar de cada activo.")
        return None
    prices = fetch_live_prices(tuple(sorted(res["weights"])))
    bl = buy_list(res["weights"], prices, cap_usd, fx, res["mkt"], whole_shares=whole)
    if bl.empty:
        return None
    no_px = bl[bl["Precio"].isna()]["Ticker"].tolist()
    if no_px:
        st.warning("Sin precio actual para: **" + ", ".join(no_px) + "** (no entran en la lista de compra).")
    ok = bl.dropna(subset=["Precio"])
    spent_usd, spent_mxn = float(ok["Monto USD"].sum()), float(ok["Monto MXN"].sum())
    k1, k2, k3 = st.columns(3)
    with k1:
        kpi_card("Capital", _fmt_money(cap_mxn, "MXN"), f"≈ {_fmt_money(cap_usd, 'USD')}", accent=C_BLUE)
    with k2:
        kpi_card("Total a comprar", _fmt_money(spent_mxn, "MXN"), f"≈ {_fmt_money(spent_usd, 'USD')}", accent=C_GREEN)
    with k3:
        kpi_card("Sobrante", _fmt_money(max(cap_mxn - spent_mxn, 0.0), "MXN"),
                 f"≈ {_fmt_money(max(cap_usd - spent_usd, 0.0), 'USD')}", accent=C_GOLD)
    show = pd.DataFrame({
        "Ticker": ok["Ticker"], "Mercado": ok["Mercado"], "Peso": ok["Peso"].map(lambda v: f"{v:.1%}"),
        "Moneda": ok["Moneda"],
        "Precio": [_fmt_money(p, c) for p, c in zip(ok["Precio"], ok["Moneda"])],
        "Títulos": ok["Títulos"].map(lambda v: f"{v:,.0f}" if whole else f"{v:,.4f}"),
        "Monto (su moneda)": [_fmt_money(a, c) for a, c in zip(ok["Monto"], ok["Moneda"])],
        "Monto USD": ok["Monto USD"].map(lambda v: f"${v:,.2f}"),
        "Monto MXN": ok["Monto MXN"].map(lambda v: f"MX${v:,.2f}"),
    })
    st.dataframe(show, hide_index=True, width="stretch", height=35 * (len(show) + 1) + 3)
    st.caption("Cada activo se muestra en la moneda en que lo compras: dólares los de EE. UU. (sin .MX), pesos los .MX. "
               "No se registra nada: cuando compres, captura las operaciones en Portfolio.")
    csv = pd.DataFrame({
        "Ticker": ok["Ticker"], "Tipo": "BUY", "Mercado": ok["Mercado"], "Peso": ok["Peso"].round(6),
        "Moneda": ok["Moneda"], "Precio": ok["Precio"].round(4), "Títulos": ok["Títulos"],
        "Monto": ok["Monto"].round(2), "Monto USD": ok["Monto USD"].round(2), "Monto MXN": ok["Monto MXN"].round(2),
        "Fecha": str(_today_mx()), "Notas": "Plan de Construir",
    })
    st.download_button("⬇️ Descargar lista de compra (.csv)", data=csv.to_csv(index=False),
                       file_name=f"construir_{_today_mx():%Y%m%d}.csv", mime="text/csv", key="bld_dl")
    return bl


def _actions(res: dict) -> None:
    section("USAR ESTE PORTAFOLIO")
    bs = make_build_settings(
        profile=res["cfg"]["profile"], alloc_pct=res["cfg"]["alloc"], mkt=res["mkt"], strategy=res["cfg"]["strategy"],
        max_w=res["cfg"]["max_w"], max_assets=res["cfg"]["max_assets"], years=res["cfg"]["years"],
        n_clusters=res["cfg"]["n_clusters"], max_cluster_w=res["cfg"]["max_cluster_w"], cetes=res["cfg"]["cetes"],
        cetes_source=res["cfg"]["cetes_source"], gbm_enabled=res["cfg"]["gbm_enabled"],
        gbm_rule=res["cfg"]["gbm_rule"], built_at=res["built_at"])
    tw = {t: round(w, 4) for t, w in res["weights"].items() if w >= 0.001}
    s = sum(tw.values())
    tw = {t: round(w / s, 4) for t, w in tw.items()}
    if res["violations"]:
        st.error("Este resultado NO cumple los límites por mercado, así que no se puede usar ni guardar:\n- " +
                 "\n- ".join(res["violations"]))
        return
    a1, a2 = st.columns(2, gap="large")
    with a1:
        st.markdown("**Usar como pesos objetivo** de tu portafolio actual")
        cur_tw = st.session_state.get("target_weights") or {}
        name_now = st.session_state.get("portfolio_name") or "(sin nombre)"
        st.caption("Solo cambia los pesos objetivo (y cómo se construyó). No registra compras ni toca tus transacciones.")
        if cur_tw:
            with st.popover("🎯 Usar como pesos objetivo", width="stretch"):
                st.warning(f"**{name_now}** ya tiene {len(cur_tw)} pesos objetivo. Se reemplazarán por los {len(tw)} de "
                           "este resultado (tus transacciones no cambian).")
                if st.button("Sí, reemplazar mis pesos objetivo", type="primary", key="bld_use_confirm"):
                    st.session_state["target_weights"] = tw
                    st.session_state["build_settings"] = bs
                    st.session_state["_flash"] = "🎯 Pesos objetivo actualizados con el resultado de Construir."
                    st.rerun()
        elif st.button("🎯 Usar como pesos objetivo", width="stretch", key="bld_use"):
            st.session_state["target_weights"] = tw
            st.session_state["build_settings"] = bs
            st.session_state["_flash"] = "🎯 Pesos objetivo guardados."
            st.rerun()
    with a2:
        st.markdown("**Guardar como portafolio nuevo**")
        st.caption("Nace sin transacciones: solo con estos pesos objetivo. Luego, en Rebalanceo, genera el plan de compra inicial.")
        nm = st.text_input("Nombre del portafolio nuevo", key="bld_new_name", placeholder="Ej. Construido 2026")
        nm = nm.strip()
        exists = nm in list_portfolios() if nm else False
        bench = st.session_state.get("benchmark", "SPY")
        if exists:
            st.warning(f"Ya existe un portafolio llamado **{nm}**. Guardar lo reemplazaría por completo "
                       "(incluidas sus transacciones).")
            confirm = st.checkbox("Entiendo que reemplaza al existente", key="bld_over_ok")
        else:
            confirm = True
        if st.button("💾 Guardar como portafolio nuevo", width="stretch", key="bld_save", disabled=(not nm or not confirm)):
            if st.session_state.get("private_mode"):
                st.warning("Modo privado: no se escribe nada.")
            elif save_built_portfolio(nm, tw, bs, bench):
                st.session_state["_bld_saved"] = nm
                st.rerun()
        saved = st.session_state.get("_bld_saved")
        if saved:
            st.success(f"Guardado: **{saved}** (sin transacciones).")
            if st.button(f"📂 Abrir «{saved}» ahora", key="bld_open"):
                data = load_portfolio(saved)
                if data:
                    apply_portfolio_data(data, saved)
                    st.session_state.pop("_bld_saved", None)
                    st.session_state["_flash"] = f"📂 Cargado: {saved}"
                    st.rerun()


def _render_result(res: dict) -> None:
    ret, vol, sharpe = res["stats"]
    cfg = res["cfg"]
    for n in res.get("notes", []):
        st.caption("ℹ️ " + n)
    if res["violations"]:
        st.error("No se lograron cumplir los límites por mercado:\n- " + "\n- ".join(res["violations"]) +
                 "\n\nAjusta los % por mercado, el peso máximo por activo o el número de activos y vuelve a construir.")
    section("RESULTADO")
    k1, k2, k3, k4 = st.columns(4)
    with k1:
        kpi_card("Retorno esperado", f"{ret:.1%}", "anual, en pesos", accent=C_GREEN if ret > 0 else C_RED)
    with k2:
        kpi_card("Riesgo", f"{vol:.1%}", "volatilidad anual", accent=C_GOLD)
    with k3:
        kpi_card("Sharpe", f"{sharpe:.2f}", f"vs. CETES {cfg['cetes']:.2%}", accent=C_BLUE)
    with k4:
        kpi_card("Activos", f"{len(res['weights'])}", f"{sum(1 for m in res['by_market'] if res['by_market'][m])} mercados")
    if res["overrides"]:
        st.caption("🏦 Retorno fijado por la regla GBM (CETES " + f"{cfg['cetes']:.2%}" + "): " +
                   ", ".join(f"{t} {v:.2%}" for t, v in res["overrides"].items()))
    wt = _weights_table(res)
    for c in ("Peso", "Retorno esp. (MXN)", "Riesgo (MXN)"):
        wt[c] = wt[c] * 100
    st.dataframe(wt, hide_index=True, width="stretch", height=35 * (len(wt) + 1) + 3, column_config={
        "Peso": st.column_config.NumberColumn("Peso", format="%.1f%%"),
        "Retorno esp. (MXN)": st.column_config.NumberColumn("Retorno esp. (MXN)", format="%.1f%%"),
        "Riesgo (MXN)": st.column_config.NumberColumn("Riesgo (MXN)", format="%.1f%%"),
    })
    g1, g2 = st.columns(2, gap="large")
    with g1:
        _render_market_chart(res)
    with g2:
        _render_frontier(res)
    _render_corr(res)
    _render_buy_list(res)
    _actions(res)


# ─────────────────────────────────────────────────────────────
# PÁGINA
# ─────────────────────────────────────────────────────────────

def tab_builder() -> None:
    _init_state()
    section("1 · MERCADOS Y PERFIL")
    st.caption("Elige cuánto de tu portafolio va a cada mercado. Cada mercado se mueve dentro de una banda alrededor de su "
               "objetivo (30 % del objetivo, entre 1.5 y 4 puntos) para que el optimizador tenga holgura.")
    st.radio("Perfil", _PROFILE_NAMES, key="bld_profile", horizontal=True, on_change=_apply_profile)
    cols = st.columns(len(MARKETS))
    for c, m in zip(cols, MARKETS):
        with c:
            st.number_input(MARKET_LABELS[m], min_value=0, max_value=100, step=5, key=f"bld_alloc_{m}",
                            on_change=_alloc_edited)
    alloc = _alloc()
    total = alloc_total(alloc)
    limits = market_limits(alloc)
    ok_total = abs(total - 100) < 1e-9
    st.markdown(
        f"<div style='font-size:0.78rem;color:{C_GREEN if ok_total else C_ORANGE};'>Total asignado: <b>{total:.0f}%</b>"
        + ("" if ok_total else " — debe sumar exactamente 100%") + "</div>", unsafe_allow_html=True)
    if limits:
        st.caption("Bandas: " + " · ".join(f"{MARKET_LABELS[m]} {lo:.1%}–{hi:.1%}" for m, (lo, hi) in limits.items()))

    section("2 · UNIVERSO")
    with st.expander("Ver y editar el universo de activos"):
        st.caption("Quita lo que no quieras comprar (exclusiones) o agrega tickers. Los tickers de EE. UU. van siempre sin "
                   ".MX y se compran en dólares; solo las empresas mexicanas, FIBRAs y fondos GBM llevan .MX y van en pesos.")
        for m in MARKETS:
            st.multiselect(MARKET_LABELS[m], UNIVERSE[m], key=f"bld_inc_{m}")
        a1, a2, a3 = st.columns([2, 1.2, 1], vertical_alignment="bottom")
        with a1:
            add_raw = st.text_input("Agregar tickers (separados por coma)", key="bld_add_raw", placeholder="AAPL, FIBRAHD15.MX")
        with a2:
            add_m = st.selectbox("Mercado", MARKETS, format_func=lambda m: MARKET_LABELS[m], key="bld_add_m")
        with a3:
            if st.button("➕ Agregar", key="bld_add_btn", width="stretch"):
                extra = dict(st.session_state.get("bld_extra") or {})
                for t in [x.strip().upper() for x in add_raw.split(",") if x.strip()]:
                    extra[t] = add_m
                st.session_state["bld_extra"] = extra
                st.rerun()
        extra = st.session_state.get("bld_extra") or {}
        if extra:
            st.caption("Agregados: " + ", ".join(f"{t} ({MARKET_LABELS[m]})" for t, m in extra.items()))
            if st.button("Quitar los agregados", key="bld_extra_clear"):
                st.session_state["bld_extra"] = {}
                st.rerun()
        warn_us = [t for t, m in extra.items() if m in ("USA", "Criptos") and is_mxn_ticker(t)]
        if warn_us:
            st.warning("Agregaste con .MX a mercados de EE. UU./cripto: " + ", ".join(warn_us) +
                       ". Un activo de EE. UU. se compra en dólares con su ticker original; revísalo.")
        st.markdown("**Cambios respecto al universo original (`Bueno.py`)**")
        for t, (why, rep) in STALE.items():
            st.caption(f"• `{t}` → " + (f"`{rep}` ({why})" if rep else f"fuera ({why})"))
    tickers, mkt = _universe_selection()

    section("3 · PARÁMETROS")
    p1, p2, p3 = st.columns(3, gap="large")
    with p1:
        max_assets = st.slider("Máximo de activos", 5, 40, key="bld_max_assets",
                               help="Se reparten entre los mercados en proporción a su peso (mínimo 1 por mercado).")
        max_w = st.slider("Peso máximo por activo (%)", 5, 50, key="bld_max_w") / 100
    with p2:
        strategy = st.selectbox("Estrategia", STRATEGIES, key="bld_strategy", format_func=lambda s: _STRAT_LABEL.get(s, s))
        years = st.slider("Historial (años)", 1, 5, key="bld_years")
    with p3:
        token = st.session_state.get("banxico_token") or _load_banxico_token()
        real, fecha = fetch_cetes_checked(token or "")
        use_real = False
        if real is not None:
            use_real = st.toggle(f"Usar CETES 28d de Banxico ({real:.2%}, {fecha})", key="bld_cetes_auto")
        else:
            st.warning("No pude obtener CETES de Banxico (falta el token o Banxico no respondió). Captura la tasa tú: "
                       "se usa como tasa libre de riesgo y para los fondos GBM.")
        if use_real:
            cetes, cetes_src = float(real), "banxico"
        else:
            cetes = st.number_input("CETES 28d (% anual)", min_value=0.0, max_value=30.0, step=0.05,
                                    key="bld_cetes_manual") / 100
            cetes_src = "manual"
        gbm_on = st.toggle("Fondos GBM: retorno ligado a CETES", key="bld_gbm",
                           help="GBMRETOBF = CETES+1 %, GBMGUBLBF = CETES, GBMPDEUB = CETES+0.5 %, GBMDINTBM = 5 % fijo. "
                                "Pisa el retorno estimado con el histórico (que en fondos de deuda no sirve).")
    with st.expander("Opciones avanzadas"):
        n_clusters = st.slider("Grupos de activos parecidos", 2, 8, key="bld_nclusters")
        max_cluster_w = st.slider("Peso máximo por grupo (%)", 20, 100, key="bld_maxcluster",
                                  help="Solo con la estrategia Equilibrada.") / 100

    st.markdown("<br>", unsafe_allow_html=True)
    prof = st.session_state.get("bld_profile", "Personalizado")
    go_btn = st.button("🏗️ Construir portafolio", type="primary", key="bld_go", disabled=(not ok_total or len(tickers) < 2))
    if not ok_total:
        st.caption("Ajusta los porcentajes por mercado para que sumen 100%.")
    if go_btn:
        cfg = dict(tickers=tickers, mkt=mkt, alloc=alloc, max_assets=int(max_assets), max_w=float(max_w),
                   strategy=strategy, years=int(years), cetes=float(cetes), cetes_source=cetes_src,
                   gbm_enabled=bool(gbm_on), gbm_rule=dict(GBM_RULE), n_clusters=int(n_clusters),
                   max_cluster_w=float(max_cluster_w), profile=prof)
        with loading("Descargando precios, eligiendo y optimizando…", "both"):
            st.session_state["build_result"] = _build(cfg)

    res = st.session_state.get("build_result")
    if not res:
        empty_state("Aún no has construido nada", "Define los mercados y presiona Construir: se eligen los mejores activos de cada "
                    "mercado, se optimiza en pesos y obtienes la lista de compra.", "🏗️")
        return
    if res.get("error"):
        st.error(res["error"])
        for n in res.get("notes", []):
            st.caption("ℹ️ " + n)
        return
    _render_result(res)
