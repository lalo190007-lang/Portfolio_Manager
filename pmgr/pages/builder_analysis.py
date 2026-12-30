"""Pestañas de análisis del resultado de «Construir»: reparto, métricas contra benchmark, historial, Monte Carlo,
estrés histórico, prueba fuera de muestra y comparación de estrategias.

Toda cifra histórica aquí es del pasado con el que se ELIGIÓ el portafolio ("en muestra"): tiende a ser optimista y
no es un pronóstico. La prueba fuera de muestra y el Monte Carlo existen justamente para no confundirlos."""

from __future__ import annotations

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from pmgr import buildlab
from pmgr.buildcore import oos_evaluate, oos_setup, rerun_core
from pmgr.catalog import profile_of
from pmgr.insights import composition_detail, exposure_by
from pmgr.optimizer import STRATEGIES
from pmgr.theme import (
    C_BG,
    C_BLUE,
    C_CYAN,
    C_GOLD,
    C_GOLD_LT,
    C_GREEN,
    C_GREEN_DK,
    C_GREEN_DKR,
    C_GREEN_MD,
    C_MUTED,
    C_ORANGE,
    C_PANEL_HI,
    C_PINK,
    C_PURPLE,
    C_PURPLE_LT,
    C_RED,
    C_RED_DKR,
    C_RED_STRONG,
    C_CYAN_LT,
    C_TEXT2,
    FONT_MONO_NAME,
    PLOTLY_CONFIG,
    RGB_BLACK,
    _pl,
    kpi_card,
    loading,
    show_chart,
)

CHART_COLORS = [C_BLUE, C_GREEN, C_GOLD, C_PURPLE, C_ORANGE, C_PINK, C_CYAN, C_GREEN_MD,
                C_GOLD_LT, C_PURPLE_LT, C_RED, C_CYAN_LT]
_STRAT_LABEL = {"SmartCluster": "Equilibrada", "MinVar": "Mínimo riesgo", "MaxReturn": "Máximo retorno",
                "ERC": "Riesgo parejo (ERC)"}
IN_SAMPLE_NOTE = ("Cifras **en muestra**: se calculan con el mismo historial con el que se eligieron y optimizaron los activos, "
                  "así que tienden a verse mejor de lo que será el futuro. No son un pronóstico.")


def _pct(v, d: int = 1) -> str:
    return "—" if v is None or (isinstance(v, float) and not np.isfinite(v)) else f"{v:.{d}%}"


def _num(v, d: int = 2) -> str:
    return "—" if v is None or (isinstance(v, float) and not np.isfinite(v)) else f"{v:.{d}f}"


def _mxn(v: float) -> str:
    return f"MX${v:,.0f}"


def _tbl(df: pd.DataFrame, extra_h: int = 0) -> None:
    st.dataframe(df, hide_index=True, width="stretch", height=35 * (len(df) + 1) + 3 + extra_h)


def _lab(res: dict) -> dict:
    return res.setdefault("lab", {})


# ─────────────────────────────────────────────────────────────
# REPARTO
# ─────────────────────────────────────────────────────────────

def _donut(res: dict) -> None:
    items = sorted(res["weights"].items(), key=lambda kv: -kv[1])
    fig = go.Figure(go.Pie(labels=[t for t, _ in items], values=[w * 100 for _, w in items], hole=0.58, sort=False,
                           marker=dict(colors=[CHART_COLORS[i % len(CHART_COLORS)] for i in range(len(items))],
                                       line=dict(color=C_PANEL_HI, width=2)),
                           textinfo="percent", textposition="inside", insidetextorientation="horizontal",
                           textfont=dict(size=11, color=C_BG),
                           hovertemplate="<b>%{label}</b><br>%{value:.1f}%<extra></extra>"))
    fig.update_layout(**_pl(), title="Pesos del portafolio", height=380, showlegend=True,
                      legend=dict(orientation="v", x=1.02, y=0.5, font=dict(size=11, family=FONT_MONO_NAME)),
                      annotations=[dict(text=f"<b>{len(items)}</b><br>activos", x=0.5, y=0.5, showarrow=False,
                                        font=dict(size=14, color=C_TEXT2))])
    show_chart(fig, width="stretch", config=PLOTLY_CONFIG)


def _exposure_chart(title: str, exp: pd.Series, color: str, members: dict | None = None) -> None:
    exp = exp[exp > 0.0005]
    if exp.empty:
        st.caption(f"Sin datos de {title.lower()} para estos activos.")
        return
    fig = go.Figure(go.Bar(x=exp.values * 100, y=list(exp.index), orientation="h", marker=dict(color=color),
                           text=[f"{v:.1%}" for v in exp.values], textposition="auto",
                           customdata=[(members or {}).get(k, "") for k in exp.index],
                           hovertemplate="%{y}: %{x:.1f}%<br>%{customdata}<extra></extra>"))
    fig.update_layout(**_pl(), title=title, height=max(260, 34 * len(exp) + 90), xaxis_title="% del portafolio")
    fig.update_yaxes(autorange="reversed")
    show_chart(fig, width="stretch", config=PLOTLY_CONFIG)


def _composition_table(detail: pd.DataFrame) -> None:
    st.markdown("**Qué hay en cada sector**")
    view = detail.assign(**{c: detail[c].map(lambda v: f"{v:.1%}") for c in ("Total del sector", "Peso")})
    st.dataframe(view, width="stretch", hide_index=True, height=35 * (len(view) + 1) + 3)


def render_split(res: dict, market_chart) -> None:
    g1, g2 = st.columns(2, gap="large")
    with g1:
        _donut(res)
    with g2:
        market_chart(res)
    names = {t: (profile_of(t) or {}).get("name") for t in res["weights"]}
    detail = composition_detail(res["weights"], res["sector_of"], res["country_of"], names)

    def members(col: str) -> dict:          # qué tickers hay detrás de cada barra (aparece al pasar el cursor)
        return {lab: ", ".join(g.sort_values("Peso", ascending=False)["Ticker"]) for lab, g in detail.groupby(col)}

    g3, g4 = st.columns(2, gap="large")
    with g3:
        _exposure_chart("Reparto por sector", exposure_by(res["weights"], res["sector_of"]), C_BLUE, members("Sector"))
    with g4:
        _exposure_chart("Reparto por país", exposure_by(res["weights"], res["country_of"]), C_PURPLE, members("País"))
    _composition_table(detail)
    st.caption("Sector y país vienen del catálogo guardado en el repositorio. Los ETF y fondos se agrupan como «Fondos/ETF» "
               "porque aquí no se desglosa lo que tienen adentro.")


# ─────────────────────────────────────────────────────────────
# MÉTRICAS
# ─────────────────────────────────────────────────────────────

def _risk_vs_weight(rc: pd.DataFrame) -> None:
    if rc.empty:
        return
    rc = rc.sort_values("Aporte al riesgo", ascending=True)
    fig = go.Figure()
    fig.add_trace(go.Bar(y=list(rc.index), x=rc["Peso"] * 100, orientation="h", name="Peso", marker=dict(color=C_BLUE)))
    fig.add_trace(go.Bar(y=list(rc.index), x=rc["Aporte al riesgo"] * 100, orientation="h", name="Aporte al riesgo",
                         marker=dict(color=C_ORANGE)))
    fig.update_layout(**_pl(), title="Aporte al riesgo vs. peso", barmode="group", height=max(300, 30 * len(rc) + 120),
                      xaxis_title="% del portafolio / % del riesgo total")
    show_chart(fig, width="stretch", config=PLOTLY_CONFIG)


def render_metrics(res: dict) -> None:
    cfg, w, rets = res["cfg"], res["weights"], res["rets"]
    m = buildlab.metrics_vs_benchmark(w, rets, res.get("bench_r"), cfg["cetes"], res["dy_of"], res["sector_of"])
    if "perf" not in m:
        st.info("No hay historial suficiente para calcular métricas.")
        return
    perf, rel, conc, bp = m["perf"], m["rel"], m["conc"], m.get("bench_perf") or {}
    bname = buildlab.BENCHMARKS.get(res["bench"], res["bench"])
    st.caption(f"Contra **{bname}**, todo en pesos. " + IN_SAMPLE_NOTE)
    k = st.columns(4)
    with k[0]:
        kpi_card("Beta", _num(rel.get("Beta")), "sensibilidad al benchmark", accent=C_BLUE)
    with k[1]:
        a = rel.get("Alpha anual")
        kpi_card("Alfa anual", _pct(a), "lo que rindió sobre su beta (en muestra)",
                 accent=C_GREEN if (a or 0) > 0 else C_RED)
    with k[2]:
        kpi_card("Sharpe", _num(perf["Sharpe Ratio"]), f"vs. CETES {cfg['cetes']:.2%}", accent=C_GOLD)
    with k[3]:
        kpi_card("Caída máxima", _pct(perf["Max Drawdown"]), "peor tramo del historial", accent=C_RED)

    def row(label, key, fmt, bkey=None):
        return {"Métrica": label, "Portafolio": fmt(perf.get(key)), "Benchmark": fmt(bp.get(bkey or key)) if bp else "—"}
    rows = [row("Retorno anualizado", "Retorno Anualizado", _pct), row("Volatilidad anual", "Volatilidad Anual", _pct),
            row("Sharpe", "Sharpe Ratio", _num), row("Sortino", "Sortino Ratio", _num), row("Calmar", "Calmar Ratio", _num),
            row("Caída máxima (drawdown)", "Max Drawdown", _pct),
            row("VaR 95 % diario", "VaR 95%", lambda v: _pct(v, 2)),
            row("CVaR 95 % diario", "CVaR 95%", lambda v: _pct(v, 2))]
    if rel:
        rows += [{"Métrica": "Beta", "Portafolio": _num(rel["Beta"]), "Benchmark": "1.00"},
                 {"Métrica": "Alfa anual (Jensen)", "Portafolio": _pct(rel["Alpha anual"]), "Benchmark": "—"},
                 {"Métrica": "Correlación con el benchmark", "Portafolio": _num(rel["Correlación"]), "Benchmark": "1.00"},
                 {"Métrica": "Tracking error", "Portafolio": _pct(rel["Tracking error"]), "Benchmark": "—"},
                 {"Métrica": "Information ratio", "Portafolio": _num(rel["Information ratio"]), "Benchmark": "—"},
                 {"Métrica": "Captura alcista / bajista", "Portafolio": f"{_pct(rel['Captura alcista'], 0)} / {_pct(rel['Captura bajista'], 0)}",
                  "Benchmark": "100% / 100%"}]
    else:
        rows.append({"Métrica": "Beta, alfa, correlación, tracking error, information ratio", "Portafolio": "sin benchmark",
                     "Benchmark": "—"})
    rows += [{"Métrica": "Ratio de diversificación", "Portafolio": _num(m.get("div_ratio")), "Benchmark": "—"},
             {"Métrica": "Núm. efectivo de activos", "Portafolio": _num(conc["n_eff"], 1), "Benchmark": "—"},
             {"Métrica": "Correlación media entre activos", "Portafolio": _num(m.get("avg_corr")), "Benchmark": "—"},
             {"Métrica": "Mayor posición / 3 mayores", "Portafolio": f"{_pct(conc['top1'])} / {_pct(conc['top3'])}", "Benchmark": "—"},
             {"Métrica": "Rendimiento por dividendo (12 m)", "Portafolio": _pct(m.get("dy"), 2), "Benchmark": "—"}]
    sx = m.get("sector_exposure")
    if sx is not None and len(sx):
        rows.append({"Métrica": "Mayor sector", "Portafolio": f"{sx.index[0]} ({_pct(float(sx.iloc[0]))})", "Benchmark": "—"})
    _tbl(pd.DataFrame(rows))
    st.caption("**VaR 95 %**: pérdida diaria que solo se superó en el 5 % de los peores días; **CVaR**: pérdida promedio en esos días "
               "(del historial, no un máximo posible). **Tracking error**: volatilidad anual de la diferencia contra el benchmark. "
               "**Núm. efectivo de activos**: 1/HHI, cuántas posiciones iguales equivaldrían a tus pesos. El dividendo es el de los últimos "
               "12 meses al generar las listas, no una promesa.")
    _risk_vs_weight(buildlab.risk_contribution(w, rets))
    st.caption("Si un activo aporta mucho más riesgo que peso, es el que más mueve al portafolio.")


# ─────────────────────────────────────────────────────────────
# HISTORIAL
# ─────────────────────────────────────────────────────────────

def _heatmap_monthly(r: pd.Series) -> None:
    tb = buildlab.monthly_table(r)
    if tb.empty:
        return
    mons = ["Ene", "Feb", "Mar", "Abr", "May", "Jun", "Jul", "Ago", "Sep", "Oct", "Nov", "Dic"]
    z = (tb.values * 100)
    mx = float(np.nanmax(np.abs(z))) or 1.0
    fig = go.Figure(go.Heatmap(
        z=z.tolist(), x=mons, y=[str(y) for y in tb.index],
        text=[["" if np.isnan(v) else f"{v:.1f}" for v in row] for row in z], texttemplate="%{text}",
        textfont=dict(size=10, family=FONT_MONO_NAME),
        colorscale=[[0.0, C_RED_STRONG], [0.25, C_RED_DKR], [0.5, C_PANEL_HI], [0.75, C_GREEN_DKR], [1.0, C_GREEN_DK]],
        zmin=-mx, zmax=mx, hoverongaps=False, hovertemplate="%{y} %{x}: %{z:.2f}%<extra></extra>",
        colorbar=dict(thickness=12, len=0.9, bgcolor=f"rgba({RGB_BLACK},0)", borderwidth=0, ticksuffix="%",
                      tickfont=dict(size=9, color=C_MUTED, family=FONT_MONO_NAME))))
    fig.update_layout(**_pl(), title="Retornos mensuales (%) — en muestra", height=max(200, 36 * len(tb) + 110))
    fig.update_xaxes(showgrid=False)
    fig.update_yaxes(showgrid=False, autorange="reversed")
    show_chart(fig, width="stretch", config=PLOTLY_CONFIG)


def render_history(res: dict) -> None:
    cfg, w, rets, bench_r = res["cfg"], res["weights"], res["rets"], res.get("bench_r")
    pr = buildlab.portfolio_series(rets, w)
    if len(pr) < 30:
        st.info("No hay historial suficiente.")
        return
    st.caption(IN_SAMPLE_NOTE + " Pesos constantes durante todo el periodo, en pesos mexicanos.")
    bname = buildlab.BENCHMARKS.get(res["bench"], res["bench"])
    idx = pr.index
    b = bench_r.reindex(idx).dropna() if bench_r is not None else None
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=idx, y=buildlab.equity_curve(pr), name="Portafolio", line=dict(color=C_GREEN, width=2.2)))
    if b is not None and len(b) > 20:
        fig.add_trace(go.Scatter(x=b.index, y=buildlab.equity_curve(b), name=bname, line=dict(color=C_GOLD, width=1.6, dash="dot")))
    fig.update_layout(**_pl(), title="Desempeño histórico vs. benchmark (base 100)", height=360, yaxis_title="Valor (base 100)",
                      hovermode="x unified")
    show_chart(fig, width="stretch", config=PLOTLY_CONFIG)
    dd = buildlab.drawdowns(pr) * 100
    fig2 = go.Figure()
    fig2.add_trace(go.Scatter(x=dd.index, y=dd.values, name="Portafolio", fill="tozeroy", line=dict(color=C_RED, width=1.4),
                              fillcolor="rgba(226,103,74,0.25)"))
    if b is not None and len(b) > 20:
        ddb = buildlab.drawdowns(b) * 100
        fig2.add_trace(go.Scatter(x=ddb.index, y=ddb.values, name=bname, line=dict(color=C_GOLD, width=1.2, dash="dot")))
    fig2.update_layout(**_pl(), title="Caída desde el máximo (drawdown)", height=300, yaxis_title="%", hovermode="x unified")
    show_chart(fig2, width="stretch", config=PLOTLY_CONFIG)
    _heatmap_monthly(pr)


# ─────────────────────────────────────────────────────────────
# MONTE CARLO
# ─────────────────────────────────────────────────────────────

def _fan(mc: dict) -> None:
    mths = np.arange(mc["months"] + 1) / 12
    f = mc["fan"]
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=mths, y=f[95], line=dict(width=0), showlegend=False, hoverinfo="skip"))
    fig.add_trace(go.Scatter(x=mths, y=f[5], fill="tonexty", fillcolor="rgba(111,155,216,0.18)", line=dict(width=0),
                             name="Rango 5–95 %", hoverinfo="skip"))
    fig.add_trace(go.Scatter(x=mths, y=f[75], line=dict(width=0), showlegend=False, hoverinfo="skip"))
    fig.add_trace(go.Scatter(x=mths, y=f[25], fill="tonexty", fillcolor="rgba(111,155,216,0.35)", line=dict(width=0),
                             name="Rango 25–75 %", hoverinfo="skip"))
    fig.add_trace(go.Scatter(x=mths, y=f[50], name="Mediana", line=dict(color=C_GREEN, width=2.4)))
    fig.add_trace(go.Scatter(x=mths, y=mc["invested"], name="Lo aportado", line=dict(color=C_GOLD, width=1.6, dash="dot")))
    fig.update_layout(**_pl(), title="Abanico de escenarios (MXN)", height=380, xaxis_title="Años", yaxis_title="Valor (MXN)",
                      hovermode="x unified")
    show_chart(fig, width="stretch", config=PLOTLY_CONFIG)


def render_montecarlo(res: dict, capital_mxn: float = 0.0) -> None:
    """`capital_mxn` = lo que se va a invertir (Paso 1 de la página), en pesos: es el capital inicial de la simulación."""
    cfg, w, rets = res["cfg"], res["weights"], res["rets"]
    pr = buildlab.portfolio_series(rets, w)
    if len(pr) < 120:
        st.info("Se necesitan al menos ~6 meses de historial para simular.")
        return
    perf = buildlab.compute_performance_metrics(pr, cfg["cetes"])
    hist = float(perf["Retorno Anualizado"])
    st.warning("**Esto es un escenario, no un pronóstico.** La simulación usa la volatilidad y las rachas que tuvo el portafolio, "
               "pero NO supone que se repita su rendimiento pasado (que está inflado por haber elegido lo que mejor salió): "
               "parte de una tasa supuesta (CETES + una prima) que tú eliges.")
    c1, c2 = st.columns([1.4, 1], gap="large")
    pr_vol = float(pr.std() * (252 ** 0.5))
    with c1:
        sc_opts = list(buildlab.MC_SCENARIOS) + [buildlab.MC_HISTORICAL, "Manual"]
        sc = st.radio("Tasa anual compuesta supuesta", sc_opts, key="bld_mc_sc", horizontal=True,
                      help="La tasa es CETES + una prima por riesgo: Sharpe supuesto × volatilidad del portafolio (tope "
                           f"{buildlab.MC_PREMIUM_CAP * 100:.0f} puntos; nunca más de lo que rindió en el historial). Conservador = sin prima, "
                           "Neutral = Sharpe 0.20, Optimista = Sharpe 0.40; puedes editar el Sharpe supuesto. «Histórico» usa todo el "
                           "rendimiento pasado, que en un portafolio elegido por haber rendido bien está inflado: solo para comparar.")
        sharpe = None
        if sc in buildlab.MC_SCENARIOS:
            sharpe = st.number_input("Prima por riesgo (Sharpe supuesto)", min_value=0.0, max_value=buildlab.MC_SHARPE_CAP, step=0.05,
                                     format="%.2f", key=f"bld_mc_lam_{sc}",
                                     help="Cuántos puntos de retorno sobre CETES se supone que paga cada punto de volatilidad. "
                                          f"Tope {buildlab.MC_SHARPE_CAP:.2f}: ningún mercado de largo plazo da de forma sostenida "
                                          "mucho más. Es un supuesto tuyo, no un dato.")
    with c2:
        if sc == "Manual":
            mu = st.number_input("Tasa anual (%)", min_value=-30.0, max_value=60.0, step=0.5, key="bld_mc_manual") / 100
        else:
            mu = buildlab.assumed_return(hist, cfg["cetes"], sc, pr_vol, sharpe)
            st.metric("Tasa supuesta", f"{mu:.1%}", help=f"CETES {cfg['cetes']:.2%} + la prima por riesgo. "
                                                         f"En el historial el portafolio rindió {hist:.1%} (en muestra).")
            if sc == buildlab.MC_HISTORICAL:
                st.caption("⚠️ Usa el rendimiento pasado completo: casi seguro es más optimista que el futuro.")
            else:
                prem = buildlab.mc_premium(pr_vol, sharpe)
                capped = " · limitada a lo que rindió el historial" if mu < cfg["cetes"] + prem - 1e-9 else ""
                at_cap = " (tope)" if prem >= buildlab.MC_PREMIUM_CAP - 1e-9 else ""
                st.caption(f"Supuesto: CETES {cfg['cetes']:.2%} + {sharpe:.2f} × volatilidad {pr_vol:.1%} = prima {prem:.1%}{at_cap}"
                           f"{capped}.")
    d1, d2, d3 = st.columns(3, gap="large")
    init = max(float(capital_mxn or 0.0), 0.0)
    with d1:
        if init > 0:
            st.metric("Capital inicial", _mxn(init), help="Es lo que indicaste en «¿Cuánto vas a invertir?», en pesos (si lo diste en "
                                                         "dólares, al tipo de cambio de hoy).")
        else:
            st.caption("Capital inicial: indica cuánto vas a invertir arriba, en el Paso 1.")
    with d2:
        monthly = st.number_input("Aportación mensual (MXN)", min_value=0.0, step=500.0, format="%.0f", key="bld_mc_monthly",
                                  help="Opcional: se aporta al cierre de cada mes.")
    with d3:
        goal = st.number_input("Meta a alcanzar (MXN)", min_value=0.0, step=50000.0, format="%.0f", key="bld_mc_goal",
                               help="Opcional. 0 = sin meta.")
    if init <= 0 and monthly <= 0:
        st.info("Indica cuánto vas a invertir (Paso 1) o una aportación mensual.")
        return
    mc = buildlab.monte_carlo(pr, mu, float(init), float(monthly), goal=float(goal) or None)
    if not mc:
        st.info("No hay historial suficiente para simular.")
        return
    st.caption(f"Volatilidad usada (histórica del portafolio): {mc['vol_hist']:.1%} anual · 3,000 trayectorias · "
               "en pesos nominales (sin inflación) · aportaciones al cierre de cada mes.")
    _fan(mc)
    t = mc["table"]
    show = pd.DataFrame({
        "Horizonte": [f"{int(h)} año(s)" for h in t["Horizonte"]], "Aportado": [_mxn(v) for v in t["Aportado"]],
        "Mal (5 %)": [_mxn(v) for v in t["P5"]], "25 %": [_mxn(v) for v in t["P25"]],
        "Mediana": [_mxn(v) for v in t["P50"]], "75 %": [_mxn(v) for v in t["P75"]],
        "Bien (95 %)": [_mxn(v) for v in t["P95"]],
        "Prob. perder": [_pct(v, 0) for v in t["Prob. perder"]]})
    if goal:
        show["Prob. meta"] = [_pct(v, 0) for v in t["Prob. meta"]]
    _tbl(show)
    st.caption("**Mal (5 %)**: valor por debajo del cual solo queda 1 de cada 20 trayectorias (no es el peor caso posible). **Bien (95 %)**: "
               "valor que solo supera 1 de cada 20. **Prob. perder**: probabilidad de terminar con menos de lo aportado. **Prob. meta**: "
               "probabilidad de llegar a tu meta. Cambia la tasa supuesta para ver qué tan sensible es el resultado.")


# ─────────────────────────────────────────────────────────────
# ESTRÉS
# ─────────────────────────────────────────────────────────────

def render_stress(res: dict) -> None:
    """Las crisis se calculan UNA vez, al construir (no hay botón): aquí solo se muestran."""
    lab = _lab(res)
    st.caption("Tus pesos aplicados a las crisis que ya usa la app, **medido en dólares** (como la página Riesgo). Si un activo no existía "
               "entonces, se estima con su beta × lo que hizo el mercado. Pesos constantes.",
               help="Cada crisis va de máximo a mínimo del S&P 500. El pasado no es un límite de lo que puede doler.")
    rows = lab.get("stress")
    rp = res.get("real_plan")
    if rows and rp and rp.get("weights"):          # con monto: lo que de verdad se compra (pesos reales y sobrante como efectivo)
        rows = buildlab.stress_reweight(rows, rp["weights"], rp["invested"], rp["cost"])
        st.caption("Con tu monto: se aplican los pesos **reales** de la lista de compra (ya redondeados a títulos) y el sobrante cuenta como "
                   "efectivo que no rinde, así que los números son sobre todo tu capital.")
    if not rows or not any(r.get("ok") for r in rows):
        why = next((r.get("reason") for r in (rows or []) if r.get("reason")), None) or lab.get("stress_err") or "sin datos de las crisis"
        st.warning(f"No se pudieron calcular las crisis históricas al construir ({why}). Vuelve a construir para intentarlo otra vez.")
        if not rows:
            return
    out, details = [], {}
    for r in rows:
        if not r.get("ok"):
            out.append({"Escenario": r["name"], "Periodo": f"{r['start']} → {r['end']}", "S&P 500": "—", "Portafolio": "—",
                        "Peor caída": "—", "Activos estimados": r.get("reason", "sin datos")})
            continue
        details[r["name"]] = r["detail"]
        out.append({"Escenario": r["name"], "Periodo": f"{r['start']} → {r['end']}", "S&P 500": _pct(r["bench"]),
                    "Portafolio": _pct(r["portfolio"]), "Peor caída": _pct(r["maxdd"]),
                    "Activos estimados": f"{r['n_proxy']} de {len(r['detail'])}"})
    _tbl(pd.DataFrame(out))
    ok = [r for r in rows if r.get("ok")]
    if ok:
        fig = go.Figure()
        fig.add_trace(go.Bar(x=[r["name"] for r in ok], y=[r["portfolio"] * 100 for r in ok], name="Portafolio",
                             marker=dict(color=C_RED)))
        fig.add_trace(go.Bar(x=[r["name"] for r in ok], y=[r["bench"] * 100 for r in ok], name="S&P 500",
                             marker=dict(color=C_GOLD)))
        fig.update_layout(**_pl(), title="Rendimiento en cada crisis (%)", barmode="group", height=320)
        show_chart(fig, width="stretch", config=PLOTLY_CONFIG)
    if details:
        pick = st.selectbox("Detalle por activo", list(details), key="bld_stress_pick")
        d = details[pick].copy()
        if rp and rp.get("weights"):
            d["Peso"] = d["Ticker"].map(lambda t: rp["weights"].get(t, 0.0)) * rp["invested"]       # sobre todo el capital; el resto es efectivo
        d["Peso"] = d["Peso"].map(lambda v: f"{v:.1%}")
        d["Rendimiento"] = d["Rendimiento"].map(lambda v: f"{v:.1%}")
        _tbl(d)


# ─────────────────────────────────────────────────────────────
# FUERA DE MUESTRA
# ─────────────────────────────────────────────────────────────

def _stat_rows(st_in: dict, st_out: dict) -> pd.DataFrame:
    rows = []
    for name in ("Portafolio", "Mismos activos en partes iguales", "Benchmark"):
        for tag, stt in (("En muestra", st_in), ("Fuera de muestra", st_out)):
            p = stt.get(name)
            if not p:
                continue
            rows.append({"Qué": name, "Periodo": tag, "Retorno acumulado": _pct(p["Retorno Período"]),
                         "Retorno anualizado": _pct(p["Retorno Anualizado"]) + ("*" if p["Retorno Anual Est"] else ""),
                         "Volatilidad": _pct(p["Volatilidad Anual"]), "Sharpe": _num(p["Sharpe Ratio"]),
                         "Caída máxima": _pct(p["Max Drawdown"])})
    return pd.DataFrame(rows)


OOS_TIE = 0.005          # diferencia de rendimiento (0.5 puntos) por debajo de la cual se considera empate


def oos_verdict(ev: dict) -> dict | None:
    """Veredicto en palabras de la prueba fuera de muestra: ¿el portafolio le ganó al benchmark y a los mismos activos en partes iguales?
    {kind: gano_ambos | solo_benchmark | solo_iguales | ninguno | solo_iguales_sin_bench..., text, caveat}. None si no hay con qué comparar."""
    out = ev.get("out") or {}
    pf, eq, bm = out.get("Portafolio"), out.get("Mismos activos en partes iguales"), out.get("Benchmark")
    if not pf or not eq:
        return None
    p, e = float(pf["Retorno Período"]), float(eq["Retorno Período"])
    d_eq = p - e
    wins_eq = d_eq > OOS_TIE
    ties_eq = abs(d_eq) <= OOS_TIE

    def rel(d: float, tie: bool, name: tuple[str, str, str]) -> str:
        a, de, con = name                       # «le ganó AL benchmark» · «quedó por debajo DEL benchmark» · «empató CON el benchmark»
        if tie:
            return f"empató {con} ({d * 100:+.1f} pts)"
        return f"le ganó {a} ({d * 100:+.1f} pts)" if d > 0 else f"quedó por debajo {de} ({d * 100:+.1f} pts)"

    n = int(out.get("n_days", 0) or 0)
    caveat = (f"Es **un solo período** de {n} días hábiles: una ventana no prueba que el método sirva ni que no, porque pudo ganar o perder "
              "por la racha de esos meses. Tómalo como una señal; confirma con la otra ventana (1 o 2 años) y con la pestaña Estrategias.")
    if n < 252:
        caveat += " Con menos de un año de datos pesa todavía menos."
    t_eq = rel(d_eq, ties_eq, ("a los mismos activos en partes iguales", "de los mismos activos en partes iguales",
                               "con los mismos activos en partes iguales"))
    if not bm:
        kind = "gano_iguales" if wins_eq else ("empate" if ties_eq else "pierde_iguales")
        head = "Sin benchmark para comparar. "
        return {"kind": kind, "head": "Veredicto parcial", "text": head + f"Fuera de muestra el portafolio {t_eq}.", "caveat": caveat}
    b = float(bm["Retorno Período"])
    d_bm = p - b
    wins_bm, ties_bm = d_bm > OOS_TIE, abs(d_bm) <= OOS_TIE
    t_bm = rel(d_bm, ties_bm, ("al benchmark", "del benchmark", "con el benchmark"))
    good_bm, good_eq = wins_bm or ties_bm, wins_eq or ties_eq
    if wins_bm and wins_eq:
        kind, head = "gano_ambos", "Funcionó en esta ventana"
    elif not good_bm and not good_eq:
        kind, head = "ninguno", "No funcionó en esta ventana"
    elif good_bm and not good_eq:
        kind, head = "solo_benchmark", "Resultado mixto: el optimizador no aportó"
    elif good_eq and not good_bm:
        kind, head = "solo_iguales", "Resultado mixto: no superó al mercado"
    else:
        kind, head = "empate", "Empate en esta ventana"
    return {"kind": kind, "head": head, "text": f"Fuera de muestra el portafolio {t_bm} y {t_eq}.", "caveat": caveat}


def _show_verdict(v: dict) -> None:
    msg = f"**{v['head']}.** {v['text']}"
    {"gano_ambos": st.success, "ninguno": st.warning}.get(v["kind"], st.info)(msg)
    st.caption(v["caveat"])


def render_oos(res: dict) -> None:
    lab = _lab(res)
    st.caption("Para saber si el método funciona de verdad: se elige y optimiza usando SOLO datos hasta una fecha de corte (mismos "
               "filtros y ajustes) y luego se mide qué pasó con esos pesos DESPUÉS, datos que el método nunca vio.")
    try:
        from pmgr.catalog import load_catalog
        fecha = load_catalog().get("date") or "la fecha en que se guardaron las listas"
    except Exception:
        fecha = "la fecha en que se guardaron las listas"
    st.warning(f"**Esta prueba es más favorable de lo que habría sido en la vida real (sesgo de supervivencia).** El universo son "
               f"las empresas y fondos que están en los índices **hoy**: las que quebraron, se deslistaron o salieron del índice en "
               f"estos años ya no están, y las que están pasaron por algo parecido a ganarse su lugar. Además los filtros de "
               f"capitalización, liquidez, dividendo y sector, y la etiqueta de sector de cada activo, son los de las listas guardadas "
               f"el **{fecha}**, no los que se habrían visto en la fecha de corte, y se usa la tasa CETES de hoy para toda la ventana. "
               "Úsala para comparar métodos entre sí (con el mismo sesgo), no como el rendimiento que habrías obtenido.")
    yrs = st.radio("Años que se apartan para medir", [1, 2], key="bld_oos_years", horizontal=True)
    if st.button("Correr prueba fuera de muestra", key="bld_oos_go"):
        with loading("Eligiendo y optimizando con datos hasta el corte…", "both"):
            setup = oos_setup(res, float(yrs))
            if "error" in setup:
                lab["oos"] = {"error": setup["error"], "years": yrs}
            else:
                core = setup["core"]
                ev = oos_evaluate(res, setup["cut"], core["weights"], core["chosen"])
                lab["oos"] = {"years": yrs, "cut": setup["cut"], "weights": core["weights"], "ev": ev,
                              "same": sorted(set(core["weights"]) & set(res["weights"])),
                              "violations": core["violations"]}
    o = lab.get("oos")
    if not o:
        return
    if o.get("error"):
        st.error(o["error"])
        return
    ev, cut = o["ev"], o["cut"]
    st.markdown(f"**Corte:** {cut:%d/%m/%Y} · se eligió con datos hasta ahí y se midió {ev['out'].get('n_days', 0)} días después.")
    if not ev["out"]:
        st.warning("Quedaron muy pocos días fuera de muestra para medir.")
        return
    verdict = oos_verdict(ev)
    if verdict:
        _show_verdict(verdict)
    tbl = _stat_rows(ev["in"], ev["out"])
    _tbl(tbl)
    if any(p.get("Retorno Anual Est") for p in ev["out"].values() if isinstance(p, dict)):
        st.caption("* Con menos de un año de datos, el retorno anualizado es solo indicativo: fíate más del acumulado.")
    pf_o, eq_o = ev["out"].get("Portafolio"), ev["out"].get("Mismos activos en partes iguales")
    bm_o = ev["out"].get("Benchmark")
    msg = [f"Fuera de muestra el portafolio rindió **{_pct(pf_o['Retorno Período'])}**"]
    if bm_o:
        msg.append(f"contra **{_pct(bm_o['Retorno Período'])}** del benchmark")
    if eq_o:
        msg.append(f"y **{_pct(eq_o['Retorno Período'])}** de los mismos activos en partes iguales")
    st.markdown(" ".join(msg) + ".")
    pi, po = ev["in"].get("Portafolio"), pf_o
    if pi and po:
        st.caption(f"Sharpe en muestra {_num(pi['Sharpe Ratio'])} → fuera de muestra {_num(po['Sharpe Ratio'])}. Una caída grande "
                   "entre los dos es lo normal cuando se elige lo que mejor salió en el pasado; si fuera de muestra no le gana "
                   "al benchmark ni a las partes iguales, el optimizador no está aportando.")
    ro = ev["rets_out"]
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=ro.index, y=buildlab.equity_curve(buildlab.portfolio_series(ro, o["weights"])), name="Portafolio",
                             line=dict(color=C_GREEN, width=2.2)))
    fig.add_trace(go.Scatter(x=ro.index, y=buildlab.equity_curve(buildlab.portfolio_series(
        ro, {t: 1 / len(o["weights"]) for t in o["weights"]})), name="Partes iguales", line=dict(color=C_BLUE, width=1.4)))
    if ev["bench_out"] is not None and len(ev["bench_out"]) > 5:
        fig.add_trace(go.Scatter(x=ev["bench_out"].index, y=buildlab.equity_curve(ev["bench_out"]),
                                 name=buildlab.BENCHMARKS.get(res["bench"], res["bench"]), line=dict(color=C_GOLD, width=1.4, dash="dot")))
    fig.update_layout(**_pl(), title=f"Después del corte ({cut:%d/%m/%Y}), base 100", height=330, hovermode="x unified")
    show_chart(fig, width="stretch", config=PLOTLY_CONFIG)
    ow = pd.DataFrame({"Ticker": list(o["weights"]), "Peso al corte": [f"{v:.1%}" for v in o["weights"].values()],
                       "¿Sigue en el resultado actual?": ["sí" if t in res["weights"] else "no" for t in o["weights"]]})
    with st.expander("Qué habría elegido el método en esa fecha"):
        _tbl(ow)
    if o.get("violations"):
        st.caption("⚠️ Con los datos del corte no se cumplían del todo los límites por mercado: " + "; ".join(o["violations"]))


# ─────────────────────────────────────────────────────────────
# COMPARAR ESTRATEGIAS
# ─────────────────────────────────────────────────────────────

def render_compare(res: dict) -> None:
    """Cada estrategia se corre con EL MISMO método que el resultado principal (selección, estabilidad, peso mínimo, límites): así la
    fila «elegida» coincide con tu portafolio. La prueba fuera de muestra de cada una es la de la pestaña «Fuera de muestra» (1 año)."""
    lab = _lab(res)
    cfg = res["cfg"]
    st.caption("Mismos datos, mismos límites; cambia solo la estrategia. Incluye la prueba fuera de muestra de cada una (1 año apartado) "
               "para no juzgarlas solo por lo que ya pasó.",
               help="Cada estrategia pasa por el mismo método que tu portafolio (elegir, estabilizar y limpiar posiciones chicas), así que la "
                    "fila marcada «elegida» es tu portafolio.")
    if res.get("est_used"):
        st.caption("ℹ️ Tu portafolio se eligió con el rendimiento esperado por análisis; aquí todas las estrategias, incluida la elegida, "
                   "usan solo el historial.")
    if st.button("Comparar las estrategias", key="bld_cmp_go"):
        with loading("Corriendo cada estrategia con el mismo método…", "both"):
            rows, weights, series = [], {}, {}
            setup_err, cut = None, None
            for s in STRATEGIES:
                core = rerun_core(res, s)
                if "error" in core:
                    rows.append({"s": s, "err": core["error"].splitlines()[0]})
                    continue
                w, rets = core["weights"], core["rets"]
                weights[s] = w
                pr = buildlab.portfolio_series(rets, w)
                p = buildlab.compute_performance_metrics(pr, cfg["cetes"]) if len(pr) > 30 else {}
                series[s] = pr
                row = {"s": s, "n": len(w), "top": max(w.values()) if w else np.nan, "ins": p, "viol": core["violations"], "oos": {}}
                setup = oos_setup(res, 1.0, strategy=s)
                if "error" in setup:
                    setup_err = setup["error"]
                else:
                    cut = setup["cut"]
                    ev = oos_evaluate(res, cut, setup["core"]["weights"], setup["core"]["chosen"])
                    row["oos"] = ev["out"].get("Portafolio") or {}
                rows.append(row)
            lab["cmp"] = {"rows": rows, "weights": weights, "series": series, "oos_err": setup_err, "cut": cut}
    c = lab.get("cmp")
    if not c:
        return
    out = []
    for r in c["rows"]:
        if r.get("err"):
            out.append({"Estrategia": _STRAT_LABEL.get(r["s"], r["s"]), "Activos": "—", "Mayor peso": "—", "Retorno (en muestra)": "—",
                        "Volatilidad": "—", "Sharpe (en muestra)": "—", "Caída máx.": "—", "Retorno fuera de muestra": "—",
                        "Sharpe fuera de muestra": "—", "Límites": "no se pudo: " + r["err"][:60]})
            continue
        p, q = r["ins"], r["oos"]
        out.append({"Estrategia": _STRAT_LABEL.get(r["s"], r["s"]) + (" ← elegida" if r["s"] == cfg["strategy"] else ""),
                    "Activos": r["n"], "Mayor peso": _pct(r["top"]),
                    "Retorno (en muestra)": _pct(p.get("Retorno Anualizado")), "Volatilidad": _pct(p.get("Volatilidad Anual")),
                    "Sharpe (en muestra)": _num(p.get("Sharpe Ratio")), "Caída máx.": _pct(p.get("Max Drawdown")),
                    "Retorno fuera de muestra": _pct(q.get("Retorno Período")) if q else "—",
                    "Sharpe fuera de muestra": _num(q.get("Sharpe Ratio")) if q else "—",
                    "Límites": "ok" if not r["viol"] else "no cumple"})
    _tbl(pd.DataFrame(out))
    if c.get("oos_err"):
        st.caption("Sin prueba fuera de muestra: " + c["oos_err"])
    fig = go.Figure()
    for i, (s, pr) in enumerate(c["series"].items()):
        fig.add_trace(go.Scatter(x=pr.index, y=buildlab.equity_curve(pr), name=_STRAT_LABEL.get(s, s),
                                 line=dict(color=CHART_COLORS[i % len(CHART_COLORS)], width=1.8)))
    fig.update_layout(**_pl(), title="Desempeño histórico por estrategia (en muestra, base 100)", height=340, hovermode="x unified")
    show_chart(fig, width="stretch", config=PLOTLY_CONFIG)
    allt = sorted({t for w in c["weights"].values() for t, v in w.items() if v >= 0.005})
    fw = go.Figure()
    for i, (s, w) in enumerate(c["weights"].items()):
        fw.add_trace(go.Bar(x=allt, y=[w.get(t, 0) * 100 for t in allt], name=_STRAT_LABEL.get(s, s),
                            marker=dict(color=CHART_COLORS[i % len(CHART_COLORS)])))
    fw.update_layout(**_pl(), title="Pesos por estrategia (%)", barmode="group", height=340)
    show_chart(fw, width="stretch", config=PLOTLY_CONFIG)
    st.caption("Las cifras «en muestra» favorecen a la estrategia que optimizó justo ese historial; la columna fuera de muestra "
               "es la más honesta, aunque con un solo año es ruidosa.")
