"""Análisis que combina transacciones y precios: atribución de rendimiento, costo de oportunidad,
concentración, riesgo, escenarios históricos y simulador "qué pasa si".

Todo es cálculo puro (sin Streamlit): recibe DataFrames/diccionarios y devuelve DataFrames o
diccionarios, así se prueba por separado. Las transacciones deben venir YA ajustadas por splits
(`adjusted_transactions_df()`) y los precios son los cierres ajustados de `fetch_history`."""

from __future__ import annotations

import numpy as np
import pandas as pd

from pmgr.config import CASH_TICKER, TRADING_DAYS


# ─────────────────────────────────────────────────────────────
# FLUJOS DE CAJA POR POSICIÓN
# ─────────────────────────────────────────────────────────────

def _cash_amount(shares: float, price: float) -> float:
    return price if shares == 0 else shares * price


def position_flows(txns: pd.DataFrame) -> dict:
    """
    Por ticker, lo que pasó con TU dinero:
      flows  : [(fecha, monto)]  monto > 0 = pusiste dinero (compra) · < 0 = recibiste (venta, dividendo)
      shares : títulos al final
      buys   : total comprado ($)
      buy_list / sell_list : operaciones individuales
    Misma lógica de posición que `compute_positions` (venta limitada a lo que había, el ajuste
    del broker fija los títulos y se valora al costo informado).
    """
    out: dict = {}
    if txns is None or txns.empty:
        return out
    df = txns.copy()
    df["Date"] = pd.to_datetime(df["Date"], errors="coerce")
    df = df.dropna(subset=["Date"]).sort_values("Date", kind="stable")
    for _, r in df.iterrows():
        t, tp = str(r["Ticker"]), str(r["Type"]).upper()
        if t == CASH_TICKER or tp in ("DEPOSIT", "WITHDRAW"):
            continue
        sh, px, d = float(r["Shares"]), float(r["Price"]), pd.Timestamp(r["Date"]).normalize()
        e = out.setdefault(t, {"flows": [], "shares": 0.0, "buys": 0.0, "first_buy_price": None,
                               "first_date": None, "buy_list": [], "sell_list": []})
        if tp == "BUY":
            amt = sh * px
            e["shares"] += sh
            e["flows"].append((d, amt)); e["buys"] += amt
            e["buy_list"].append((d, sh, px, amt))
            if e["first_buy_price"] is None and px > 0:
                e["first_buy_price"], e["first_date"] = px, d
        elif tp == "SELL":
            sold = min(sh, e["shares"])
            if sold <= 0:
                continue
            e["shares"] -= sold
            e["flows"].append((d, -sold * px))
            e["sell_list"].append((d, sold, px))
        elif tp == "ADJUSTMENT":
            delta = sh - e["shares"]
            amt = delta * px
            e["shares"] = sh
            if amt:
                e["flows"].append((d, amt))
            if amt > 0:
                e["buys"] += amt
                if e["first_buy_price"] is None and px > 0:
                    e["first_buy_price"], e["first_date"] = px, d
        elif tp == "DIVIDEND":
            amt = _cash_amount(sh, px)
            if amt:
                e["flows"].append((d, -amt))
    return out


def _idx(series_index: pd.DatetimeIndex, d) -> int:
    """Primer día de mercado en o después de `d` (igual que el motor de TWR); tras el último día, el último."""
    return min(int(series_index.searchsorted(pd.Timestamp(d))), len(series_index) - 1)


def benchmark_replica(flows: list, bench_px: pd.Series, end_value: float, price_only: pd.Series | None = None,
                      with_series: bool = False) -> dict | None:
    """
    "Portafolio gemelo": cada peso que pusiste (o retiraste) se habría puesto (retirado) en el
    benchmark ese mismo día (al cierre; si no hubo mercado, el siguiente día hábil). Devuelve cuánto
    valdría hoy y cuánto más/menos ganaste que eso:
      alpha = valor actual real − valor del gemelo  (en dólares)
    `flows` = [(fecha, monto)]: > 0 pusiste, < 0 retiraste. Para el gemelo del portafolio son los DEPÓSITOS y
    RETIROS de `pmgr/pnl.py` (reales o estimados); la atribución por posición lo usa con las compras/ventas de
    cada una (es otra pregunta: qué habría hecho el índice con el dinero de ESA acción).
    · price_only: el mismo benchmark SIN ajustar por dividendos (solo splits). La diferencia con `bench_px`
      (ajustado, que sí trae dividendos reinvertidos) es la parte del resultado que son dividendos.
    · with_series: agrega `series` (DataFrame diario: net acumulado y valor del gemelo) para graficar.
    · `negative`: el gemelo vendió más unidades de las que tenía (retiros mayores a lo acumulado) o vale ≤ 0.
    """
    s = bench_px.dropna() if bench_px is not None else pd.Series(dtype=float)
    if s.empty or not flows:
        return None
    flows = sorted(flows, key=lambda f: pd.Timestamp(f[0]))
    idx = [_idx(s.index, d) for d, _ in flows]
    units = net = 0.0
    run = []
    for (d, amt), i in zip(flows, idx):
        units += amt / float(s.iloc[i])
        net += amt
        run.append(units)
    p_end = float(s.iloc[-1])
    v_b = units * p_end
    out = {"net": net, "bench_value": v_b, "bench_pnl": v_b - net,
           "actual_value": end_value, "actual_pnl": end_value - net, "alpha": end_value - v_b,
           "units": units, "bench_end_px": p_end,
           "negative": bool(min(run) < -1e-9 or v_b <= 0)}
    if price_only is not None:
        q = price_only.dropna()
        if not q.empty:
            u_q = sum(amt / float(q.iloc[_idx(q.index, d)]) for d, amt in flows)
            v_q = u_q * float(q.iloc[-1])
            out.update({"price_only_value": v_q, "dividends_value": v_b - v_q})
    if with_series:
        n = len(s)
        du, dn = np.zeros(n), np.zeros(n)
        for (d, amt), i in zip(flows, idx):
            du[i] += amt / float(s.iloc[i])
            dn[i] += amt
        i0 = min(idx)
        out["series"] = pd.DataFrame({"net": np.cumsum(dn)[i0:], "twin": np.cumsum(du)[i0:] * s.values[i0:]},
                                     index=s.index[i0:])
    return out


def _last_prices(prices_df: pd.DataFrame) -> dict:
    return {c: float(prices_df[c].dropna().iloc[-1]) for c in prices_df.columns
            if not prices_df[c].dropna().empty}


# ─────────────────────────────────────────────────────────────
# ATRIBUCIÓN DE RENDIMIENTO
# ─────────────────────────────────────────────────────────────

def attribution(txns: pd.DataFrame, prices_df: pd.DataFrame, bench: str) -> pd.DataFrame:
    """
    De dónde salió tu ganancia, por posición (abiertas y cerradas). Columnas ($):
      Ganancia   = valor actual + ventas + dividendos − compras
      Mercado    = lo que habría ganado el benchmark con ESE mismo dinero en las mismas fechas
      Alfa       = Ganancia − Mercado  (si la acción le ganó o no al índice, en dólares)
      Selección  = Alfa que habrías tenido con el mismo monto en cada acción (qué tan bien elegiste)
      Tamaño     = Alfa extra o perdido por haber puesto más/menos dinero que el promedio en ella
      Momento    = Ganancia − lo que habría dado comprar todo el primer día y mantener
    Selección + Tamaño = Alfa (por construcción). Mercado + Alfa = Ganancia.
    """
    flows = position_flows(txns)
    last = _last_prices(prices_df)
    bpx = prices_df[bench] if bench in prices_df.columns else None
    rows, missing = [], []
    for t, e in flows.items():
        if e["buys"] <= 0:
            continue
        if t not in last:
            missing.append(t); continue
        v_end = e["shares"] * last[t]
        net = sum(a for _, a in e["flows"])
        pnl = v_end - net
        rep = benchmark_replica(e["flows"], bpx, v_end) if bpx is not None else None
        fbp = e["first_buy_price"]
        bh = e["buys"] * (last[t] / fbp - 1.0) if fbp else np.nan
        rows.append({
            "Ticker": t, "Estado": "Abierta" if e["shares"] > 1e-8 else "Cerrada",
            "Comprado": e["buys"], "Ganancia": pnl,
            "Mercado": rep["bench_pnl"] if rep else np.nan,
            "Alfa": rep["alpha"] if rep else np.nan,
            "Momento": pnl - bh if fbp else np.nan,
        })
    df = pd.DataFrame(rows)
    if df.empty:
        df.attrs["missing"] = missing
        return df
    ok = df["Alfa"].notna()
    df["Selección"] = np.nan
    df["Tamaño"] = np.nan
    if ok.any():
        I = df.loc[ok, "Comprado"]
        I_bar = float(I.mean())
        a = df.loc[ok, "Alfa"] / I                      # alfa por dólar comprado
        df.loc[ok, "Selección"] = I_bar * a
        df.loc[ok, "Tamaño"] = (I - I_bar) * a
    df = df.sort_values("Ganancia", ascending=False).reset_index(drop=True)
    df.attrs["missing"] = missing
    return df


# ─────────────────────────────────────────────────────────────
# COSTO DE OPORTUNIDAD
# ─────────────────────────────────────────────────────────────

def target_replica(flows: list, prices_df: pd.DataFrame, weights: dict, end_value: float) -> dict | None:
    """Gemelo con tus pesos objetivo: cada flujo se reparte según `weights` entre los activos que
    ya tenían precio ese día (los pesos se re-normalizan entre ellos)."""
    cols = [t for t in weights if t in prices_df.columns and weights[t] > 0
            and not prices_df[t].dropna().empty]
    if not cols or not flows:
        return None
    px = prices_df[cols].ffill()
    first_ok = {t: prices_df[t].first_valid_index() for t in cols}
    idx = px.index
    units = {t: 0.0 for t in cols}
    net = 0.0
    covered = total = 0.0
    wsum_all = sum(weights[t] for t in cols)
    for d, amt in flows:
        i = _idx(idx, d)
        avail = [t for t in cols if first_ok[t] is not None and idx[i] >= first_ok[t]
                 and pd.notna(px[t].iloc[i])]
        net += amt
        total += abs(amt)
        if not avail:
            continue
        ws = sum(weights[t] for t in avail)
        covered += abs(amt) * (ws / wsum_all)
        for t in avail:
            units[t] += amt * (weights[t] / ws) / float(px[t].iloc[i])
    v_t = sum(units[t] * float(px[t].iloc[-1]) for t in cols)
    return {"net": net, "target_value": v_t, "target_pnl": v_t - net,
            "actual_value": end_value, "alpha": end_value - v_t,
            "coverage": covered / total if total else 0.0,
            "negative": bool(min(units.values()) < -1e-9 or v_t <= 0)}


def opportunity_cost(txns: pd.DataFrame, prices_df: pd.DataFrame, bench: str,
                     target_weights: dict | None = None, *, contribs: list, my_value: float,
                     price_only: pd.Series | None = None) -> dict:
    """
    · twin_bench / twin_target: tu dinero tal cual vs ese mismo dinero en el benchmark / en tus pesos objetivo.
      El dinero son los DEPÓSITOS y RETIROS (`contribs`, de `pmgr/pnl.py`: reales o estimados): cada depósito compra
      el benchmark al cierre de ese día y cada retiro vende. Compras, ventas y rebalanceos NO son aportaciones.
      `my_value` = posiciones + efectivo (el mismo valor del Dashboard).
    · sells: cada venta vs lo que valdría hoy si la hubieras conservado
    · buys : cada compra vs lo que habría hecho el benchmark desde ese día
    """
    flows = position_flows(txns)
    last = _last_prices(prices_df)
    bpx = prices_df[bench] if bench in prices_df.columns else None
    dep_flows = [(pd.Timestamp(c["date"]).normalize(), c["usd"] if c["kind"] == "DEPOSIT" else -c["usd"])
                 for c in contribs]
    missing = sorted(t for t, e in flows.items() if t not in last and (e["shares"] > 1e-8 or e["flows"]))
    res = {"missing": missing,
           "twin_bench": benchmark_replica(dep_flows, bpx, my_value, price_only, with_series=True) if bpx is not None else None,
           "twin_target": None, "sells": pd.DataFrame(), "buys": pd.DataFrame()}
    if target_weights:
        res["twin_target"] = target_replica(dep_flows, prices_df, target_weights, my_value)

    b_end = float(bpx.dropna().iloc[-1]) if bpx is not None and not bpx.dropna().empty else None
    sells, buys = [], []
    for t, e in flows.items():
        if t not in last:
            continue
        for d, sold, px in e["sell_list"]:
            sells.append({"Fecha": d.date(), "Ticker": t, "Títulos": sold, "Vendiste a": px,
                          "Hoy": last[t], "Cambio": last[t] / px - 1.0 if px > 0 else np.nan,
                          "Si la conservabas": (last[t] - px) * sold})
        for d, sh, px, amt in e["buy_list"]:
            r = last[t] / px - 1.0 if px > 0 else np.nan
            rb = np.nan
            if bpx is not None and b_end:
                s = bpx.dropna()
                rb = b_end / float(s.iloc[_idx(s.index, d)]) - 1.0
            buys.append({"Fecha": d.date(), "Ticker": t, "Monto": amt, "Compraste a": px,
                         "Hoy": last[t], "Rendimiento": r, "Benchmark": rb,
                         "Alfa $": amt * (r - rb) if pd.notna(r) and pd.notna(rb) else np.nan})
    res["sells"] = pd.DataFrame(sells).sort_values("Si la conservabas", ascending=False).reset_index(drop=True) if sells else pd.DataFrame()
    res["buys"] = pd.DataFrame(buys).sort_values("Alfa $", ascending=False).reset_index(drop=True) if buys else pd.DataFrame()
    return res


# ─────────────────────────────────────────────────────────────
# CONCENTRACIÓN Y RIESGO
# ─────────────────────────────────────────────────────────────

def concentration_stats(weights: dict) -> dict:
    """HHI, número efectivo de posiciones (1/HHI) y peso de las mayores."""
    w = np.array([v for v in weights.values() if v > 0], dtype=float)
    if w.size == 0:
        return {"hhi": np.nan, "n_eff": np.nan, "top1": np.nan, "top3": np.nan, "n": 0}
    w = w / w.sum()
    srt = np.sort(w)[::-1]
    hhi = float((w ** 2).sum())
    return {"hhi": hhi, "n_eff": 1.0 / hhi, "top1": float(srt[0]), "top3": float(srt[:3].sum()), "n": int(w.size)}


def exposure_by(weights: dict, labels: dict, unknown: str = "Sin clasificar") -> pd.Series:
    """Suma de pesos por etiqueta (sector, país…), de mayor a menor."""
    acc: dict = {}
    for t, w in weights.items():
        lab = labels.get(t) or unknown
        acc[lab] = acc.get(lab, 0.0) + w
    return pd.Series(acc, dtype=float).sort_values(ascending=False)


def composition_detail(weights: dict, sectors: dict, countries: dict, names: dict, unknown: str = "Sin clasificar") -> pd.DataFrame:
    """Un renglón por activo, agrupados por sector (el de más peso primero; dentro, de mayor a menor peso)."""
    w = {t: v for t, v in weights.items() if v > 0.0005}
    total = exposure_by(w, sectors, unknown)
    order = {lab: i for i, lab in enumerate(total.index)}
    rows = sorted(w, key=lambda t: (order[sectors.get(t) or unknown], -w[t], t))
    return pd.DataFrame([{"Sector": sectors.get(t) or unknown, "Total del sector": total[sectors.get(t) or unknown], "Ticker": t,
                          "Empresa": names.get(t) or "—", "País": countries.get(t) or unknown, "Peso": w[t]} for t in rows],
                        columns=["Sector", "Total del sector", "Ticker", "Empresa", "País", "Peso"])


def cluster_order(corr: pd.DataFrame) -> list:
    """Ordena los activos para que los que se mueven parecido queden juntos en el heatmap."""
    cols = list(corr.columns)
    if len(cols) < 3:
        return cols
    try:
        from scipy.cluster.hierarchy import leaves_list, linkage
        from scipy.spatial.distance import squareform
        c = corr.fillna(0.0).clip(-1, 1).values.copy()
        np.fill_diagonal(c, 1.0)
        d = np.sqrt(np.clip(0.5 * (1.0 - c), 0.0, None))
        np.fill_diagonal(d, 0.0)
        order = leaves_list(linkage(squareform(d, checks=False), method="average"))
        return [cols[i] for i in order]
    except Exception:
        return cols


MIN_OBS = 60      # días mínimos de historial para que un activo cuente en las métricas de riesgo


def portfolio_risk(weights: dict, returns_df: pd.DataFrame, bench_r: pd.Series | None = None,
                   rf: float = 0.0) -> dict:
    """
    Riesgo histórico de ESTOS pesos aplicados a los rendimientos diarios pasados (pesos constantes).
    Los activos sin historial se omiten y el resto se re-normaliza (`covered` dice cuánto peso cubrió).
    """
    pos = [t for t, w in weights.items() if w > 0]
    empty = {"vol": np.nan, "ret": np.nan, "sharpe": np.nan, "beta": np.nan, "var95": np.nan,
             "maxdd": np.nan, "avg_corr": np.nan, "div_ratio": np.nan, "covered": 0.0, "n_obs": 0,
             "excluded": list(pos), "series": pd.Series(dtype=float)}
    # Un activo reciente (IPO, historial corto) acortaría la ventana de TODOS al exigir fechas en común:
    # se deja fuera (y se avisa) en vez de anular todas las métricas.
    have = [t for t in pos if t in returns_df.columns]
    cnt = returns_df[have].notna().sum() if have else pd.Series(dtype=int)
    cols = [t for t in have if cnt[t] >= MIN_OBS]
    excluded = [t for t in pos if t not in cols]
    if not cols:
        return empty
    w = np.array([weights[t] for t in cols], dtype=float)
    covered = float(w.sum() / sum(weights[t] for t in pos))
    w = w / w.sum()
    R = returns_df[cols].dropna(how="any")
    if len(R) < 30:
        return {**empty, "covered": covered, "n_obs": len(R), "excluded": excluded}
    pr = pd.Series(R.values @ w, index=R.index)
    vol = float(pr.std() * np.sqrt(TRADING_DAYS))
    ann = float((1 + pr).prod() ** (TRADING_DAYS / len(pr)) - 1)
    cum = (1 + pr).cumprod()
    maxdd = float((cum / cum.cummax() - 1).min())
    var95 = float(-np.percentile(pr, 5))
    beta = np.nan
    if bench_r is not None:
        j = pd.concat([pr.rename("p"), bench_r.rename("b")], axis=1, join="inner").dropna()
        if len(j) >= 30 and j["b"].var() > 0:
            beta = float(j["p"].cov(j["b"]) / j["b"].var())
    cov = R.cov().values
    sig = np.sqrt(np.diag(cov))
    port_sig = float(np.sqrt(w @ cov @ w))
    div_ratio = float((w * sig).sum() / port_sig) if port_sig > 0 else np.nan
    avg_corr = np.nan
    if len(cols) > 1:
        C = R.corr().values
        W = np.outer(w, w); np.fill_diagonal(W, 0.0)
        avg_corr = float((W * C).sum() / W.sum()) if W.sum() > 0 else np.nan
    return {"vol": vol, "ret": ann, "sharpe": (ann - rf) / vol if vol > 0 else np.nan, "beta": beta,
            "var95": var95, "maxdd": maxdd, "avg_corr": avg_corr, "div_ratio": div_ratio,
            "covered": covered, "n_obs": len(R), "excluded": excluded, "series": cum}


# ─────────────────────────────────────────────────────────────
# ESCENARIOS HISTÓRICOS
# ─────────────────────────────────────────────────────────────

SCENARIOS = [
    # nombre, inicio, fin (de máximo a mínimo del S&P 500)
    ("Crisis financiera 2008", "2007-10-09", "2009-03-09"),
    ("Corrección 2018 (Q4)", "2018-09-20", "2018-12-24"),
    ("Crash COVID 2020", "2020-02-19", "2020-03-23"),
    ("Mercado bajista 2022", "2022-01-03", "2022-10-12"),
    ("Aranceles 2025", "2025-02-19", "2025-04-08"),
]


def historical_stress(weights: dict, scenario_px: pd.DataFrame, bench: str, betas: dict | None = None,
                       invested: float = 1.0) -> dict:
    """
    Qué habría pasado con ESTOS pesos (constantes) durante un tramo real del mercado.
    · Si el activo ya existía y tiene precios en el tramo, se usan sus rendimientos reales.
    · Si no existía (p. ej. una acción reciente), se estima como beta × rendimiento del benchmark.
    Devuelve rendimiento del tramo, peor caída intermedia y el detalle por activo.
    `invested` (0–1): la parte del capital que de verdad está invertida; el resto es efectivo sin rendimiento (el rendimiento y la caída
    del portafolio se miden sobre TODO el capital). Con 1 (por omisión) todo está invertido, como siempre.
    """
    betas = betas or {}
    if scenario_px is None or scenario_px.empty or bench not in scenario_px.columns:
        return {"ok": False, "reason": "Sin datos del benchmark en ese período."}
    px = scenario_px.sort_index()
    b = px[bench].dropna()
    if len(b) < 5:
        return {"ok": False, "reason": "Muy pocos días de datos en ese período."}
    b_ret = b.pct_change().fillna(0.0)
    cols = [t for t, w in weights.items() if w > 0]
    wsum = sum(weights[t] for t in cols)
    daily, detail = {}, []
    span = len(b)
    for t in cols:
        s = px[t].dropna() if t in px.columns else pd.Series(dtype=float)
        real = (len(s) >= 0.8 * span and s.index[0] <= b.index[min(5, span - 1)])
        beta = float(betas.get(t) or 1.0)
        if real:
            r = s.pct_change().reindex(b.index).fillna(0.0)
            tot = float(s.iloc[-1] / s.iloc[0] - 1.0)
            method = "real"
        else:
            r = beta * b_ret
            tot = float((1 + r).prod() - 1.0)
            method = f"beta {beta:.2f}"
        daily[t] = r
        detail.append({"Ticker": t, "Peso": weights[t] / wsum, "Método": method, "Rendimiento": tot})
    D = pd.DataFrame(daily)
    w = np.array([weights[t] / wsum for t in D.columns]) * float(min(max(invested, 0.0), 1.0))
    pr = pd.Series(D.values @ w, index=D.index)
    cum = (1 + pr).cumprod()
    out = pd.DataFrame(detail).sort_values("Rendimiento").reset_index(drop=True)
    return {"ok": True, "bench": float(b.iloc[-1] / b.iloc[0] - 1.0), "portfolio": float(cum.iloc[-1] - 1.0),
            "maxdd": float((cum / cum.cummax() - 1).min()), "detail": out, "daily": D,
            "days": int(span), "n_proxy": int((out["Método"] != "real").sum())}


# ─────────────────────────────────────────────────────────────
# SIMULADOR "¿QUÉ PASA SI…?"
# ─────────────────────────────────────────────────────────────

def apply_trades(values: dict, trades: list) -> tuple[dict, list, list]:
    """
    values: {ticker: valor actual en USD}; trades: [(ticker, monto_con_signo)] (+ compra, − venta).
    Una venta no puede pasar de lo que tienes. Devuelve (valores_después, aplicadas, avisos).
    """
    after = dict(values)
    applied, notes = [], []
    for t, amt in trades:
        t = str(t).strip().upper()
        if not t or not amt or not np.isfinite(amt):
            continue
        cur = after.get(t, 0.0)
        if amt < 0 and cur <= 0:
            notes.append(f"{t}: no tienes posición para vender."); continue
        if amt < 0 and -amt > cur + 1e-9:
            notes.append(f"{t}: la venta (${-amt:,.0f}) superaba tu posición (${cur:,.0f}); se vendió todo.")
            amt = -cur
        after[t] = cur + amt
        applied.append((t, amt))
    after = {t: v for t, v in after.items() if v > 1e-9}
    return after, applied, notes


def weights_from_values(values: dict) -> dict:
    tot = sum(v for v in values.values() if v > 0)
    return {t: v / tot for t, v in values.items() if v > 0} if tot > 0 else {}


# ─────────────────────────────────────────────────────────────
# ETIQUETAS DE SECTOR / PAÍS
# ─────────────────────────────────────────────────────────────

_SECTOR_ES = {
    "Technology": "Tecnología", "Healthcare": "Salud", "Financial Services": "Finanzas",
    "Consumer Cyclical": "Consumo discrecional", "Consumer Defensive": "Consumo básico",
    "Industrials": "Industriales", "Energy": "Energía", "Utilities": "Servicios públicos",
    "Real Estate": "Bienes raíces", "Basic Materials": "Materiales",
    "Communication Services": "Comunicaciones",
}
_COUNTRY_ES = {
    "United States": "Estados Unidos", "Canada": "Canadá", "Mexico": "México", "China": "China",
    "United Kingdom": "Reino Unido", "Germany": "Alemania", "France": "Francia", "Japan": "Japón",
    "Switzerland": "Suiza", "Netherlands": "Países Bajos", "Ireland": "Irlanda", "Taiwan": "Taiwán",
    "South Korea": "Corea del Sur", "Brazil": "Brasil", "Spain": "España", "Italy": "Italia",
    "Israel": "Israel", "India": "India", "Singapore": "Singapur", "Bermuda": "Bermudas",
}
_FUND_TYPES = ("ETF", "MUTUALFUND", "INDEX")


def is_fund(p: dict | None) -> bool:
    return bool(p) and str(p.get("type") or "").upper() in _FUND_TYPES


def sector_label(p: dict | None) -> str | None:
    """Sector en español; los fondos se agrupan por su categoría (no hay desglose interno)."""
    if not p:
        return None
    if is_fund(p):
        return "Fondos/ETF · " + (p.get("category") or "diversificado")
    s = p.get("sector")
    return _SECTOR_ES.get(s, s) if s else None


def country_label(p: dict | None) -> str | None:
    if not p:
        return None
    if is_fund(p):
        return "Fondos/ETF (sin desglose)"
    c = p.get("country")
    return _COUNTRY_ES.get(c, c) if c else None
