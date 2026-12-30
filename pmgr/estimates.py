"""Rendimiento esperado a 12 meses «por análisis» de cada activo y del portafolio (página Construir).

Cuatro fuentes, cada una calculada y mostrada por separado:
  · Analistas      precio objetivo medio contra el precio actual (con recorte por optimismo) + dividendo.
  · Fundamentales  dividendo + crecimiento esperado (con tope) + ajuste por valuación contra su sector y su propia historia.
  · Riesgo         tasa libre de riesgo (CETES) + prima por riesgo: el ancla, siempre disponible.
  · Técnico        un ajuste chico y con tope (± unos puntos) según momentum y tendencia.

Se combinan con pesos visibles y editables. Cada fuente se pondera además por su confiabilidad (pocos analistas o mucha
dispersión pesan menos). Si falta un dato (ETFs, FIBRAs con pocos analistas, fondos GBM, cripto) se usa lo que haya y se
dice: NUNCA se inventa un dato. Este módulo no importa Streamlit ni Yahoo: recibe los datos ya descargados (`raw`) y
devuelve números; se puede probar desde un script.

Todo se expresa en pesos (como el resto de Construir). Un activo en dólares se convierte con un supuesto de tipo de
cambio editable (por defecto el que implica la paridad de tasas CETES / T-Bill)."""

from __future__ import annotations

import json
import math
import os
from functools import lru_cache

import numpy as np
import pandas as pd

from pmgr import buildlab

DATA_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "universe_data")
Z80 = 1.2816                       # percentil 90 de la normal: rango «mal año» (P10) – «muy buen año» (P90)
HORIZON_DAYS = 365

# Supuestos de fábrica (fracciones; los pesos son relativos). Todos se pueden cambiar en pantalla.
DEFAULTS = {
    "w_analyst": 45.0, "w_fund": 30.0, "w_risk": 25.0,      # pesos relativos de las tres fuentes
    "haircut": 0.30,                                         # parte del alza «prometida» por analistas que se descuenta
    "up_cap": 0.60, "down_cap": 0.40,                        # tope del alza / baja que se le acepta a los analistas
    "g_cap": 0.15, "g_floor": -0.10,                         # crecimiento que se acredita: entre −10 % y +15 %
    "reval": 0.25, "val_cap": 0.08,                          # parte de la brecha de valuación que se cierra en 12 m, y su tope
    "sharpe": 0.20, "tech_cap": 0.03,                        # Sharpe supuesto del ancla; tope del ajuste técnico
    "fx_mode": "parity", "fx_manual": 0.0,                   # tipo de cambio: paridad de tasas | sin cambio | manual (% anual)
}
MU_FLOOR, MU_CEIL = -0.40, 0.80      # ninguna estimación individual sale de este rango
N_FULL = 8                           # con 8 o más analistas, la confiabilidad por cantidad es completa
CONF_ALTA, CONF_MEDIA = 0.60, 0.35
VALUATION_SKIP_SECTORS = {"Real Estate"}      # el P/E no es una buena vara para FIBRAs y REITs


def lognormal_range(mu: float, sigma: float, z: float = Z80) -> tuple[float, float]:
    """(P10, P90) del retorno a 12 m si el log-retorno es normal y el retorno MEDIO es `mu` y su desviación `sigma`. Así el mal
    año nunca baja de −100 % y el buen año es más amplio que el malo (como en la realidad), a diferencia de mu ± z·sigma."""
    sigma = max(float(sigma), 1e-9)
    m = math.log(max(1.0 + mu, 1e-6)) - 0.5 * sigma ** 2
    return math.exp(m - z * sigma) - 1.0, math.exp(m + z * sigma) - 1.0


def lognormal_median(mu: float, sigma: float) -> float:
    """Retorno de un año «normal» (mediana) cuando el retorno MEDIO esperado es `mu`: un poco menor que `mu` si hay volatilidad."""
    return math.exp(math.log(max(1.0 + mu, 1e-6)) - 0.5 * max(float(sigma), 0.0) ** 2) - 1.0


def clean_settings(s: dict | None) -> dict:
    """Completa y acota los supuestos (un valor raro de un campo vacío no tumba el cálculo)."""
    out = dict(DEFAULTS)
    for k, v in (s or {}).items():
        if k in out and v is not None:
            out[k] = v
    for k in ("w_analyst", "w_fund", "w_risk"):
        out[k] = max(0.0, float(out[k]))
    out["haircut"] = min(max(float(out["haircut"]), 0.0), 0.9)
    out["up_cap"] = min(max(float(out["up_cap"]), 0.0), 2.0)
    out["down_cap"] = min(max(float(out["down_cap"]), 0.0), 0.95)
    out["g_cap"] = min(max(float(out["g_cap"]), 0.0), 0.5)
    out["g_floor"] = min(max(float(out["g_floor"]), -0.5), 0.0)
    out["reval"] = min(max(float(out["reval"]), 0.0), 1.0)
    out["val_cap"] = min(max(float(out["val_cap"]), 0.0), 0.3)
    out["sharpe"] = min(max(float(out["sharpe"]), 0.0), buildlab.MC_SHARPE_CAP)
    out["tech_cap"] = min(max(float(out["tech_cap"]), 0.0), 0.10)
    out["fx_manual"] = float(out["fx_manual"])
    if out["fx_mode"] not in ("parity", "none", "manual"):
        out["fx_mode"] = "parity"
    return out


def _num(x) -> float | None:
    """float válido o None (NaN, vacío, texto)."""
    try:
        v = float(x)
    except (TypeError, ValueError):
        return None
    return v if math.isfinite(v) else None


# ─────────────────────────────────────────────────────────────
# DATOS CRUDOS (lo que Yahoo entrega) → `raw`
# ─────────────────────────────────────────────────────────────

def raw_from_info(ticker: str, info: dict, dy: float | None = None) -> dict:
    """Campos que usa la estimación, desde el `info` de Yahoo. `dy` = rendimiento por dividendo ya calculado con
    `data._dividend_info` (Yahoo cambió `dividendYield` de fracción a porcentaje; esa función lo resuelve)."""
    info = info or {}
    qt = str(info.get("quoteType") or "")
    price = _num(info.get("currentPrice")) or _num(info.get("regularMarketPrice")) or _num(info.get("previousClose"))
    return {
        "ticker": ticker, "type": qt, "ccy": str(info.get("currency") or ""), "fin_ccy": str(info.get("financialCurrency") or ""),
        "price": price, "name": info.get("longName") or info.get("shortName") or ticker,
        "target_mean": _num(info.get("targetMeanPrice")), "target_high": _num(info.get("targetHighPrice")),
        "target_low": _num(info.get("targetLowPrice")), "n_analysts": int(_num(info.get("numberOfAnalystOpinions")) or 0),
        "dy": _num(dy) if dy is not None else None,
        "fwd_pe": _num(info.get("forwardPE")), "trailing_pe": _num(info.get("trailingPE")),
        "rev_growth": _num(info.get("revenueGrowth")), "sector": info.get("sector") or None,
        "industry": info.get("industry") or None, "category": info.get("category") or None,
        "eps_g1": None, "eps_g0": None, "eps_n1": 0, "eps_q": {}, "notes": [],
    }


def is_equity(raw: dict | None) -> bool:
    return bool(raw) and str(raw.get("type") or "").upper() == "EQUITY"


# ─────────────────────────────────────────────────────────────
# VALUACIÓN: contra el sector (foto guardada) y contra la historia propia
# ─────────────────────────────────────────────────────────────

@lru_cache(maxsize=1)
def load_sector_valuation() -> dict:
    """{"date", "medians": {"US|Technology": {"median": x, "n": n}, "US|*": …}}. Vacío si no existe el archivo."""
    try:
        with open(os.path.join(DATA_DIR, "sector_valuation.json"), encoding="utf-8") as f:
            return json.load(f)
    except Exception:
        return {"date": None, "medians": {}}


def region_of(ticker: str) -> str:
    return "MX" if str(ticker).upper().endswith(".MX") else "US"


SECTOR_MIN_N = 6
PE_MIN, PE_MAX = 3.0, 80.0           # P/E adelantado fuera de este rango no se usa (utilidades anómalas)


def compute_sector_valuation(rows: list[dict]) -> dict:
    """rows: [{"ticker", "sector", "fwd_pe", "type"}] → medianas del P/E adelantado por (región, sector) y por región."""
    groups: dict[str, list[float]] = {}
    for r in rows:
        pe = _num(r.get("fwd_pe"))
        if str(r.get("type") or "").upper() != "EQUITY" or pe is None or not (PE_MIN <= pe <= PE_MAX):
            continue
        reg = region_of(r["ticker"])
        groups.setdefault(f"{reg}|*", []).append(pe)
        if r.get("sector"):
            groups.setdefault(f"{reg}|{r['sector']}", []).append(pe)
    return {k: {"median": float(np.median(v)), "n": len(v)} for k, v in groups.items()}


def sector_median_pe(ticker: str, sector: str | None, medians: dict | None = None) -> dict | None:
    """Mediana de P/E adelantado de su sector en su región; si el grupo es chico (< 6) usa toda la región."""
    med = (load_sector_valuation().get("medians") if medians is None else medians) or {}
    reg = region_of(ticker)
    for key in ((f"{reg}|{sector}" if sector else None), f"{reg}|*"):
        m = med.get(key) if key else None
        if m and m.get("n", 0) >= SECTOR_MIN_N:
            return {"median": float(m["median"]), "n": int(m["n"]), "key": key}
    return None


EPS_MAX_AGE_DAYS = 150      # el último trimestre reportado debe ser de hace menos de ~5 meses (si no, Yahoo está desactualizado)


def own_pe_history(eps_q: dict, price_native: pd.Series | None, today=None) -> dict | None:
    """P/E propio hoy contra su mediana histórica, con la utilidad de los últimos 4 trimestres (UDM) en cada fecha de
    reporte y el precio de ese día. Necesita ≥ 8 trimestres reportados y ≥ 4 puntos con UDM positiva dentro de los
    precios disponibles, y que el último trimestre sea reciente (`today` − 150 días): con un historial viejo, «UDM» no es la de
    hoy y el P/E propio saldría falso. {median, current, n, gap = mediana/actual − 1} o None."""
    if not eps_q or price_native is None or len(price_native) < 60:
        return None
    if today is not None and (pd.Timestamp(today) - pd.Timestamp(max(eps_q))).days > EPS_MAX_AGE_DAYS:
        return None
    pr = price_native.dropna().sort_index()
    pr.index = pd.to_datetime(pr.index).tz_localize(None) if getattr(pr.index, "tz", None) else pd.to_datetime(pr.index)
    items = sorted(((pd.Timestamp(d).tz_localize(None) if getattr(pd.Timestamp(d), "tzinfo", None) else pd.Timestamp(d), _num(v))
                    for d, v in eps_q.items()), key=lambda x: x[0])
    items = [(d, v) for d, v in items if v is not None]
    if len(items) < 8:
        return None
    pes = []
    for i in range(3, len(items)):
        d = items[i][0]
        ttm = sum(v for _, v in items[i - 3:i + 1])
        if ttm <= 0 or d < pr.index[0] or d > pr.index[-1]:
            continue
        p = float(pr.asof(d))
        if p > 0 and p / ttm <= 200:
            pes.append(p / ttm)
    ttm_now = sum(v for _, v in items[-4:])
    if len(pes) < 4 or ttm_now <= 0:
        return None
    cur = float(pr.iloc[-1]) / ttm_now
    if not (cur > 0):
        return None
    med = float(np.median(pes))
    return {"median": med, "current": cur, "n": len(pes), "gap": med / cur - 1.0}


# ─────────────────────────────────────────────────────────────
# FUENTES
# ─────────────────────────────────────────────────────────────

def analyst_component(raw: dict, s: dict) -> dict | None:
    """Retorno a 12 m según los analistas, en la moneda del activo. None si no hay precio objetivo creíble."""
    p, tm = _num(raw.get("price")), _num(raw.get("target_mean"))
    n = int(raw.get("n_analysts") or 0)
    if not p or p <= 0 or not tm or tm <= 0 or n < 1:
        return None
    ratio = tm / p
    if ratio > 4.0 or ratio < 0.25:                       # un cociente así casi siempre es un dato mal puesto (moneda, split)
        return {"ret": None, "discarded": f"objetivo {tm:,.2f} contra precio {p:,.2f} (cociente {ratio:.1f}×): se descartó por parecer un dato erróneo"}
    up = ratio - 1.0
    up_adj = up * (1.0 - s["haircut"])
    up_use = min(max(up_adj, -s["down_cap"]), s["up_cap"])
    dy = _num(raw.get("dy")) or 0.0
    hi, lo = _num(raw.get("target_high")), _num(raw.get("target_low"))
    disp = (hi - lo) / tm if (hi and lo and n >= 3 and hi >= lo) else None
    f_n = min(1.0, n / N_FULL)
    f_d = 1.0 if disp is None else min(1.0, max(0.3, 1.0 - (disp - 0.3)))   # ≤ 30 % de dispersión no resta; ≥ 100 % deja 30 %
    return {"ret": up_use + dy, "rel": f_n * f_d, "upside": up, "upside_adj": up_adj, "capped": abs(up_use - up_adj) > 1e-12,
            "n": n, "disp": disp, "dy": dy, "target": tm, "price": p, "f_n": f_n, "f_d": f_d}


def fundamental_component(raw: dict, s: dict, own_pe: dict | None = None) -> dict | None:
    """Dividendo + crecimiento esperado (con tope) + ajuste por valuación, en la moneda del activo. None sin crecimiento
    ni valuación utilizables (un dividendo solo no es una estimación de retorno)."""
    dy = _num(raw.get("dy")) or 0.0
    g, g_src, rel = None, None, 1.0
    for key, src, nkey in (("eps_g1", "utilidades del próximo año (analistas)", "eps_n1"), ("eps_g0", "utilidades del año en curso (analistas)", "eps_n1")):
        v = _num(raw.get(key))
        if v is not None:
            g, g_src = v, src
            n1 = int(raw.get(nkey) or 0)
            rel = 1.0 if n1 >= 3 else 0.7
            break
    if g is None:
        v = _num(raw.get("rev_growth"))
        if v is not None:
            g, g_src, rel = v, "ingresos de los últimos 12 meses (dato pasado)", 0.5
    out = {"dy": dy, "g_raw": g, "g_src": g_src}
    adj, gaps = 0.0, {}
    if raw.get("sector") not in VALUATION_SKIP_SECTORS:
        pe = _num(raw.get("fwd_pe"))
        if pe is not None and PE_MIN <= pe <= PE_MAX:
            sm = sector_median_pe(raw["ticker"], raw.get("sector"))
            if sm:
                gaps["sector"] = {"gap": min(max(sm["median"] / pe - 1.0, -0.5), 0.5), "pe": pe, **sm}
        if own_pe:
            gaps["own"] = {"gap": min(max(own_pe["gap"], -0.5), 0.5), **own_pe}
    if gaps:
        gap = float(np.mean([v["gap"] for v in gaps.values()]))
        adj = min(max(s["reval"] * gap, -s["val_cap"]), s["val_cap"])
    out["gaps"], out["val_adj"] = gaps, adj
    if g is None and not gaps:
        return None
    g_use = 0.0 if g is None else min(max(g, s["g_floor"]), s["g_cap"])
    if not gaps:
        rel *= 0.8
    out.update({"ret": dy + g_use + adj, "g_used": g_use, "g_capped": g is not None and abs(g_use - g) > 1e-12,
                "rel": rel if g is not None else 0.4})
    return out


def risk_component(vol: float, rf: float, s: dict) -> dict:
    """Ancla: tasa libre de riesgo + prima por riesgo (la misma fórmula y tope del Monte Carlo), en pesos."""
    prem = buildlab.mc_premium(max(vol, 0.0), s["sharpe"])
    return {"ret": rf + prem, "rel": 1.0, "rf": rf, "premium": prem, "vol": vol}


def technical_adjust(px_mxn: pd.Series | None, s: dict) -> dict | None:
    """Ajuste chico (± tech_cap) por momentum de 12 meses sin el último mes y por precio contra su media de 200 días."""
    if px_mxn is None or s["tech_cap"] <= 0:
        return None
    p = px_mxn.dropna()
    if len(p) < 130:
        return None
    n = len(p)
    back = min(252, n - 1)
    mom = float(p.iloc[-22] / p.iloc[-1 - back] - 1.0)
    trend = float(p.iloc[-1] / p.iloc[-min(200, n):].mean() - 1.0)
    score = 0.5 * math.tanh(mom / 0.5) + 0.5 * math.tanh(trend / 0.25)
    return {"adj": s["tech_cap"] * score, "mom": mom, "trend": trend, "score": score, "months": back / 21.0}


def fx_assumption(s: dict, cetes: float | None, tbill: float | None) -> dict:
    """Cambio anual supuesto del USD/MXN (+ = el dólar sube, el peso se deprecia) y de dónde sale."""
    if s["fx_mode"] == "manual":
        return {"d": s["fx_manual"] / 100.0, "label": f"manual: {s['fx_manual']:+.1f} % anual", "mode": "manual"}
    if s["fx_mode"] == "none":
        return {"d": 0.0, "label": "sin cambio (0 % anual)", "mode": "none"}
    if cetes is not None and tbill is not None and cetes > -0.5 and tbill > -0.5:
        d = (1 + cetes) / (1 + tbill) - 1.0
        return {"d": d, "label": f"paridad de tasas: CETES {cetes:.2%} contra T-Bill {tbill:.2%} → {d:+.1%} anual", "mode": "parity"}
    return {"d": 0.0, "label": "sin cambio (no hay T-Bill para calcular la paridad)", "mode": "none", "missing": True}


def to_mxn_return(r_native: float, ccy: str, fx_d: float) -> float:
    """Retorno en la moneda del activo → pesos: (1 + r)(1 + Δ tipo de cambio) − 1 si cotiza en dólares."""
    if str(ccy).upper() == "MXN":
        return float(r_native)
    return (1.0 + float(r_native)) * (1.0 + fx_d) - 1.0


# ─────────────────────────────────────────────────────────────
# ESTIMACIÓN POR ACTIVO
# ─────────────────────────────────────────────────────────────

def level_of(conf: float) -> str:
    return "Alta" if conf >= CONF_ALTA else ("Media" if conf >= CONF_MEDIA else "Baja")


def estimate_asset(ticker: str, raw: dict | None, px_mxn: pd.Series | None, vol: float, rf: float, fx_d: float, s: dict,
                   fixed: float | None = None, own_pe: dict | None = None, why_missing: str | None = None) -> dict:
    """Estimación de un activo. `raw` = datos de Yahoo (o None si no hubo), `px_mxn` = su precio en pesos (histórico),
    `vol` = volatilidad anual en pesos, `fixed` = retorno fijado por regla (fondos GBM). Todo lo devuelto está en pesos."""
    s = clean_settings(s)
    ccy = (raw or {}).get("ccy") or ("MXN" if str(ticker).upper().endswith(".MX") else "USD")
    reasons: list[str] = []
    missing: list[str] = []
    comps: dict[str, dict] = {}
    notes = list((raw or {}).get("notes") or [])

    risk = risk_component(vol, rf, s)
    comps["risk"] = {**risk, "ret_mxn": risk["ret"]}
    if fixed is not None:
        out = {"ticker": ticker, "ccy": ccy, "mu": float(fixed), "components": {"risk": comps["risk"]}, "tech": None, "conf": 0.95,
               "level": "Alta", "sigma_est": 0.01, "low": float(fixed) - Z80 * 0.01, "high": float(fixed) + Z80 * 0.01, "vol": vol, "median": float(fixed),
               "shares": {"risk": 1.0}, "reasons": [f"Retorno fijado por la regla del fondo GBM: {fixed:.2%} (no depende de analistas ni de la historia)."],
               "missing": [], "fixed": True, "notes": notes}
        return out

    an = analyst_component(raw, s) if raw else None
    if an is not None and an.get("ret") is None:
        notes.append("Analistas: " + an["discarded"] + ".")
        an = None
    fu = fundamental_component(raw, s, own_pe) if (raw and is_equity(raw)) else None
    if an:
        comps["analyst"] = {**an, "ret_mxn": to_mxn_return(an["ret"], ccy, fx_d)}
    if fu:
        comps["fund"] = {**fu, "ret_mxn": to_mxn_return(fu["ret"], ccy, fx_d)}

    # ── Por qué falta lo que falta ──
    if raw is None:
        missing.append(why_missing or "Yahoo no entregó datos de este activo")
    else:
        if not is_equity(raw):
            missing.append("es un fondo/ETF (o cripto): Yahoo no publica precio objetivo de analistas ni crecimiento de utilidades")
        else:
            if "analyst" not in comps and not any("Analistas:" in n for n in notes):
                missing.append("sin precio objetivo de analistas en Yahoo")
            if "fund" not in comps:
                missing.append("sin crecimiento esperado ni valuación utilizables")

    # ── Combinación con pesos × confiabilidad ──
    wts = {"analyst": s["w_analyst"], "fund": s["w_fund"], "risk": s["w_risk"]}
    eff = {k: wts[k] * float(comps[k].get("rel", 1.0)) for k in comps}
    if sum(eff.values()) <= 0:                         # el usuario puso 0 a todo lo disponible: queda el ancla
        eff = {"risk": 1.0}
    tot = sum(eff.values())
    shares = {k: v / tot for k, v in eff.items()}
    base = sum(shares[k] * comps[k]["ret_mxn"] for k in shares)
    tech = technical_adjust(px_mxn, s)
    mu = min(max(base + (tech["adj"] if tech else 0.0), MU_FLOOR), MU_CEIL)

    # ── Confianza ──
    wa, wf = wts["analyst"], wts["fund"]
    cov = ((wa * float(comps["analyst"]["rel"]) if "analyst" in comps else 0.0) +
           (wf * float(comps["fund"]["rel"]) if "fund" in comps else 0.0)) / (wa + wf) if (wa + wf) > 0 else 0.0
    rets = [c["ret_mxn"] for c in comps.values()]
    agree = 0.5 if len(rets) < 2 else 1.0 - min(1.0, (max(rets) - min(rets)) / 0.30)
    conf = 0.65 * cov + 0.35 * agree
    sigma_est = 0.03 + 0.07 * (1.0 - conf)
    sig = math.sqrt(max(vol, 0.0) ** 2 + sigma_est ** 2)
    lo, hi = lognormal_range(mu, sig)
    out = {"ticker": ticker, "ccy": ccy, "mu": mu, "components": comps, "tech": tech, "conf": conf, "level": level_of(conf),
           "sigma_est": sigma_est, "vol": vol, "low": lo, "high": hi, "median": lognormal_median(mu, sig),
           "shares": shares, "missing": missing, "fixed": False, "notes": notes, "base": base}
    out["reasons"] = _reasons(out, raw, s, fx_d)
    return out


def _pct(x: float, d: int = 1) -> str:
    return f"{x * 100:+.{d}f}%"


def _reasons(e: dict, raw: dict | None, s: dict, fx_d: float) -> list[str]:
    R: list[str] = []
    c = e["components"]
    usd = str(e["ccy"]).upper() != "MXN"
    if "analyst" in c:
        a = c["analyst"]
        t = (f"Analistas: objetivo medio {a['target']:,.2f} contra precio {a['price']:,.2f} ({_pct(a['upside'])}); con el recorte por "
             f"optimismo de {s['haircut']:.0%} queda {_pct(a['upside_adj'])}" + (" (limitado por el tope)" if a.get("capped") else "") +
             f" + dividendo {a['dy']:.1%} → {_pct(a['ret'])}. {a['n']} analista(s)")
        t += f", dispersión {a['disp']:.0%} entre objetivo alto y bajo" if a.get("disp") is not None else ", pocos para medir dispersión"
        if a["rel"] < 0.5:
            t += f"; por eso solo pesa {e['shares'].get('analyst', 0):.0%} de la mezcla"
        R.append(t + ".")
    if "fund" in c:
        f = c["fund"]
        parts = [f"dividendo {f['dy']:.1%}"]
        if f["g_raw"] is not None:
            parts.append(f"crecimiento {_pct(f['g_used'])} ({f['g_src']}" + (f"; Yahoo dice {_pct(f['g_raw'])}, limitado por el tope" if f["g_capped"] else "") + ")")
        for k, lbl in (("sector", "su sector"), ("own", "su propia historia")):
            g = f["gaps"].get(k)
            if g and k == "sector":
                parts.append(f"P/E adelantado {g['pe']:.1f} contra {g['median']:.1f} de {lbl} ({g['n']} empresas)")
            elif g:
                parts.append(f"P/E actual {g['current']:.1f} contra {g['median']:.1f} de {lbl} ({g['n']} fechas)")
        if f["gaps"]:
            parts.append(f"ajuste por valuación {_pct(f['val_adj'])}")
        R.append("Fundamentales: " + " · ".join(parts) + f" → {_pct(f['ret'])}.")
    r = c["risk"]
    R.append(f"Riesgo (ancla): CETES {r['rf']:.2%} + prima {r['premium']:.1%} (Sharpe supuesto {s['sharpe']:.2f} × volatilidad {r['vol']:.1%}) → {_pct(r['ret'])}.")
    if e.get("tech"):
        t = e["tech"]
        R.append(f"Técnico: momentum {_pct(t['mom'], 0)}, precio {_pct(t['trend'], 0)} contra su media de 200 días → ajuste {_pct(t['adj'], 2)} (tope ±{s['tech_cap']:.0%}).")
    else:
        R.append("Técnico: sin ajuste (menos de 130 días de historia o apagado).")
    if usd:
        R.append(f"Moneda: cotiza en dólares; para llevarlo a pesos se supuso que el dólar cambia {_pct(fx_d)} al año.")
    for m in e["missing"]:
        R.append("Dato faltante: " + m + ".")
    for n in e.get("notes", []):
        R.append("Aviso: " + n)
    return R


def estimate_many(raws: dict, px_mxn: pd.DataFrame, vols: dict, rf: float, fx_d: float, s: dict,
                  fixed: dict | None = None, native_px: pd.DataFrame | None = None, failed: dict | None = None,
                  tickers: list[str] | None = None, today=None) -> dict:
    """{ticker: estimación} para `tickers` (o todos los de `raws`). `native_px` (precio en su moneda) sirve para el P/E propio."""
    out = {}
    for t in (tickers if tickers is not None else list(raws)):
        raw = raws.get(t)
        own = None
        if raw and is_equity(raw) and native_px is not None and t in native_px.columns and str(raw.get("fin_ccy") or raw.get("ccy")) == str(raw.get("ccy")):
            own = own_pe_history(raw.get("eps_q") or {}, native_px[t], today=today)
            if own is None and raw.get("eps_q"):
                raw = dict(raw, notes=list(raw.get("notes") or []) +
                           [f"P/E contra su propia historia no se usó: Yahoo trae utilidades por trimestre solo hasta {max(raw['eps_q'])}"])
        v = vols.get(t)
        if v is None or not np.isfinite(v):
            v = float(px_mxn[t].pct_change().std() * math.sqrt(252)) if (t in px_mxn.columns and px_mxn[t].notna().sum() > 30) else 0.25
        out[t] = estimate_asset(t, raw, px_mxn[t] if t in px_mxn.columns else None, float(v), rf, fx_d, s,
                                fixed=(fixed or {}).get(t), own_pe=own, why_missing=(failed or {}).get(t))
    return out


# ─────────────────────────────────────────────────────────────
# PORTAFOLIO
# ─────────────────────────────────────────────────────────────

def portfolio_estimate(weights: dict, ests: dict, port_vol: float, capital: float | None = None, invested: float = 1.0,
                       cost: float = 0.0) -> dict:
    """Esperado y rango (mal / normal / muy buen año) del portafolio. La incertidumbre de la estimación se suma a la volatilidad
    histórica (supuesto conservador: los errores de estimación de los activos van juntos).
    `invested` (0–1): parte del capital realmente invertida en `weights`; el resto es efectivo sin rendimiento, así que los
    retornos (esperado y rango) se miden sobre TODO el capital (= invertido × retorno de lo invertido − `cost`, la parte del capital que se
    va en comisiones). `port_vol` es el de lo invertido."""
    ws = {t: w for t, w in weights.items() if w > 0 and t in ests}
    tot = sum(ws.values())
    if tot <= 0:
        return {}
    ws = {t: w / tot for t, w in ws.items()}
    mu = sum(w * ests[t]["mu"] for t, w in ws.items())
    sig_e = sum(w * ests[t]["sigma_est"] for t, w in ws.items())
    sig = math.sqrt(max(port_vol, 0.0) ** 2 + sig_e ** 2)
    lo, hi = lognormal_range(mu, sig)
    med = lognormal_median(mu, sig)
    conf = sum(w * ests[t]["conf"] for t, w in ws.items())
    data_w = sum(w for t, w in ws.items() if ("analyst" in ests[t]["components"] or "fund" in ests[t]["components"]) or ests[t].get("fixed"))
    f = float(min(max(invested, 0.0), 1.0))
    c = max(float(cost), 0.0)
    out = {"mu": mu * f - c, "median": med * f - c, "low": lo * f - c, "high": hi * f - c, "sigma": sig, "sigma_est": sig_e, "vol": port_vol, "conf": conf,
           "level": level_of(conf), "data_weight": data_w, "n": len(ws), "invested": f, "cost": c}
    if capital:
        out["capital"] = float(capital)
        out["money"] = {k: float(capital) * out[k] for k in ("low", "median", "mu", "high")}
    return out


def weights_change(w_a: dict, w_b: dict) -> dict:
    """Cuánto cambian los pesos entre dos portafolios: rotación (½ Σ|Δ|), activos que entran / salen / se quedan."""
    ks = set(w_a) | set(w_b)
    turn = 0.5 * sum(abs(w_a.get(k, 0.0) - w_b.get(k, 0.0)) for k in ks)
    A, B = {k for k, v in w_a.items() if v > 0}, {k for k, v in w_b.items() if v > 0}
    return {"turnover": turn, "enter": sorted(B - A), "leave": sorted(A - B), "stay": sorted(A & B),
            "delta": {k: w_b.get(k, 0.0) - w_a.get(k, 0.0) for k in ks}}


# ─────────────────────────────────────────────────────────────
# BITÁCORA: guardar la estimación con su fecha y compararla después con lo que pasó
# ─────────────────────────────────────────────────────────────

LOG_MAX = 30


def make_log_entry(date_s: str, weights: dict, ests: dict, port: dict, settings: dict, fx: dict, prices_mxn: dict,
                   capital: float | None = None, label: str = "") -> dict:
    """Foto de una estimación: por activo el esperado, su rango, su confianza y el precio en pesos del día; y el portafolio."""
    ws = {t: float(w) for t, w in weights.items() if w > 0}
    return {
        "date": date_s, "horizon_days": HORIZON_DAYS, "label": label, "capital": capital,
        "settings": {k: (float(v) if isinstance(v, (int, float)) else v) for k, v in clean_settings(settings).items()},
        "fx": {"d": float(fx.get("d", 0.0)), "label": fx.get("label", "")},
        "weights": {t: round(w, 5) for t, w in ws.items()},
        "assets": {t: {"mu": round(e["mu"], 5), "low": round(e["low"], 5), "high": round(e["high"], 5), "conf": round(e["conf"], 3),
                       "level": e["level"], "price_mxn": (round(float(prices_mxn[t]), 6) if prices_mxn.get(t) else None),
                       "parts": {k: round(float(c["ret_mxn"]), 5) for k, c in e["components"].items()}}
                   for t, e in ests.items() if t in ws},
        "portfolio": {k: (round(float(v), 5) if isinstance(v, float) else v) for k, v in port.items() if k in ("mu", "median", "low", "high", "conf", "level", "sigma")},
    }


def upsert_log(log: list | None, entry: dict) -> list:
    """Agrega la entrada; si ya hay una del mismo día con los mismos activos la reemplaza. Conserva las últimas LOG_MAX."""
    out = [e for e in (log or []) if not (e.get("date") == entry["date"] and set(e.get("weights", {})) == set(entry["weights"]))]
    out.append(entry)
    return out[-LOG_MAX:]


def evaluate_log_entry(entry: dict, px_mxn: pd.DataFrame, today: pd.Timestamp | str) -> dict:
    """Lo que pasó desde la fecha de la estimación (comprando ese día a los pesos guardados y sin mover nada), contra lo esperado
    prorrateado por los días transcurridos. {days, done, per_asset{t: real}, real_port, exp_port, exp_prorated, in_range…}."""
    d0 = pd.Timestamp(entry["date"])
    days = max((pd.Timestamp(today) - d0).days, 0)
    frac = min(days / entry.get("horizon_days", HORIZON_DAYS), 1.0)
    per, num, den = {}, 0.0, 0.0
    for t, w in entry.get("weights", {}).items():
        if t not in px_mxn.columns:
            continue
        s = px_mxn[t].dropna()
        if s.empty or s.index[0] > d0 + pd.Timedelta(days=7):
            continue
        p0 = float(s.asof(d0)) if s.index[0] <= d0 else float(s.iloc[0])
        if not p0 > 0:
            continue
        per[t] = float(s.iloc[-1]) / p0 - 1.0
        num += w * per[t]
        den += w
    pe = entry.get("portfolio", {})
    mu = pe.get("mu")
    out = {"days": days, "done": days >= entry.get("horizon_days", HORIZON_DAYS), "frac": frac, "per_asset": per,
           "covered": den, "real_port": (num / den) if den > 0 else None, "exp_port": mu}
    if mu is not None:
        out["exp_prorated"] = (1 + mu) ** frac - 1.0 if mu > -1 else -1.0
        sg = pe.get("sigma")
        if sg is not None and mu > -1:       # el rango se acorta con la raíz del tiempo (no compuesto como el retorno esperado)
            out["low_prorated"], out["high_prorated"] = lognormal_range(out["exp_prorated"], float(sg) * math.sqrt(frac))
        elif pe.get("low") is not None and pe.get("high") is not None:
            out["low_prorated"] = (1 + pe["low"]) ** frac - 1.0
            out["high_prorated"] = (1 + pe["high"]) ** frac - 1.0
    return out
