"""Núcleo de «Construir»: dado un frame de precios en pesos, elige los activos, optimiza y comprueba límites.

Es el mismo procedimiento para el resultado principal, para la prueba fuera de muestra (con datos recortados) y para
la comparación de estrategias (solo cambia la estrategia). Sin controles de Streamlit: se puede probar desde un script.
Con los ajustes avanzados apagados el resultado es idéntico al de la versión anterior."""

from __future__ import annotations

import numpy as np
import pandas as pd

from pmgr import buildlab, estimates
from pmgr.config import quote_ccy
from pmgr.optimizer import (
    _portfolio_stats,
    _robust_cov,
    _robust_mu,
    apply_mu_overrides,
    optimize_to_target_weights,
)
from pmgr.universe import (
    BROAD_ETFS,
    FRACTIONAL_USD,
    check_limits_feasible,
    fixed_return_overrides,
    limit_violations,
    market_limits,
    native_prices,
    returns_from_prices,
    prices_from_px,
    select_best,
    simulate_plan,
    slots_per_market,
    stale_assets,
)


def optimize_assets(chosen: list[str], rets: pd.DataFrame, cfg: dict, mkt: dict, limits: dict, strategy: str,
                    bench_r: pd.Series | None, sector_of: dict, dy_of: dict, anchor: dict | None = None,
                    stability: float = 0.0, est_mu: dict | None = None) -> dict:
    """Optimiza `chosen` con la estrategia dada y los límites de `cfg` (mercados + ajustes avanzados).
    `anchor`/`stability`: pesos de referencia y qué tanto se penaliza alejarse de ellos (0 = sin ancla).
    `est_mu`: {ticker: retorno esperado en pesos} (rendimiento por análisis); sustituye al retorno del historial en esos
    activos. Lo declarado por la regla GBM manda sobre todo."""
    overrides = fixed_return_overrides(cfg["cetes"], cfg["gbm_rule"], chosen) if cfg["gbm_enabled"] else {}
    mu_over = {**{t: float(v) for t, v in (est_mu or {}).items() if t in chosen}, **overrides}
    gl = {"groups": {t: mkt[t] for t in chosen}, "limits": limits}
    extra, extra_notes = buildlab.build_extra_limits(cfg.get("extra"), chosen, rets, bench_r, sector_of, dy_of)
    w = optimize_to_target_weights(
        chosen, rets, cfg["cetes"], strategy, cfg["max_w"], n_clusters=cfg["n_clusters"],
        max_cluster_w=cfg["max_cluster_w"], min_assets=1, group_limits=gl, mu_overrides=mu_over or None,
        extra_limits=extra, current_weights=anchor, stability=stability if anchor else 0.0)
    w = {t: float(v) for t, v in w.items() if v > 1e-4}
    tot = sum(w.values())
    return {"w": {t: v / tot for t, v in w.items()}, "rets": rets, "overrides": overrides, "mu_over": mu_over, "gl": gl,
            "extra": extra, "extra_notes": extra_notes}


# ─────────────────────────────────────────────────────────────
# ESTABILIDAD: varias fechas de corte y ventanas
# ─────────────────────────────────────────────────────────────
# Con una sola fecha final y una sola ventana, mover la fecha unos días cambia mucho a quién se elige y cuánto pesa (el
# puntaje y el optimizador son muy sensibles al ruido de unos pocos días). Para estabilizar:
#  1. el puntaje con el que se elige a los activos es el PROMEDIO del puntaje en varias fechas de corte;
#  2. los pesos finales son el PROMEDIO de las optimizaciones de esos mismos activos en varios cortes y ventanas.
# Un promedio de pesos que cumplen límites lineales (bandas por mercado, peso máximo por activo, sectores, beta, dividendo,
# fijos) también los cumple; lo demás (volatilidad máxima, peso mínimo) se comprueba y, si hiciera falta, se repara.
# Los activos son siempre los mismos en todas las corridas: el máximo de activos no cambia.

STAB_OFFSETS = (0, 21, 42, 63)      # días hábiles hacia atrás desde el último dato (cortes) para promediar los PESOS
STAB_SCORE_OFFSETS = tuple(range(0, 253, 21))   # cortes para promediar el PUNTAJE de selección (13: hasta un año atrás)
STAB_SCORE_DECAY = 0.85             # cada corte anterior pesa 85 % del siguiente más reciente
STAB_WINDOWS = (1.0, 2 / 3)         # fracción de la historia disponible que usa cada corrida
STAB_MIN_ROWS = 150                 # una corrida con menos retornos que esto no se usa
STAB_REPAIR = 5.0                   # qué tanto pesa quedarse cerca del promedio al reparar límites


def stability_scenarios(n_rows: int) -> list[tuple[int, float, int, int]]:
    """[(corte, ventana, inicio, fin)] sobre las filas de precios; la primera es siempre (0, completa) = el resultado de siempre."""
    out = []
    for off in STAB_OFFSETS:
        for frac in STAB_WINDOWS:
            end = n_rows - off
            start = max(0, end - int(round(frac * n_rows)))
            if end - start >= STAB_MIN_ROWS + 1 or (off == 0 and frac == STAB_WINDOWS[0]):
                out.append((off, frac, start, end))
    return out


def _turnover(a: dict, b: dict) -> float:
    ks = set(a) | set(b)
    return 0.5 * sum(abs(a.get(k, 0.0) - b.get(k, 0.0)) for k in ks)


def optimize_ensemble(chosen: list[str], px: pd.DataFrame, cfg: dict, mkt: dict, limits: dict, strategy: str,
                      bench_r: pd.Series | None, sector_of: dict, dy_of: dict, est_mu: dict | None = None) -> dict:
    """Como `optimize_assets` pero con el promedio de las optimizaciones en varios cortes/ventanas. Devuelve lo mismo
    que `optimize_assets` (con `rets`, `extra`, … de la corrida completa) más `scen_w` (pesos de cada corrida) y `repaired`."""
    base = optimize_assets(chosen, returns_from_prices(px, chosen), cfg, mkt, limits, strategy, bench_r, sector_of, dy_of,
                           est_mu=est_mu)
    scen_w = [base["w"]]
    for off, frac, i0, i1 in stability_scenarios(len(px))[1:]:
        sl = px.iloc[i0:i1]
        r_s = returns_from_prices(sl, chosen)
        if len(r_s) < STAB_MIN_ROWS:
            continue
        b_s = bench_r[(bench_r.index >= sl.index[0]) & (bench_r.index <= sl.index[-1])] if bench_r is not None else None
        try:
            scen_w.append(optimize_assets(chosen, r_s, cfg, mkt, limits, strategy, b_s, sector_of, dy_of, est_mu=est_mu)["w"])
        except Exception:               # una corrida rara no tumba el promedio
            continue
    out = dict(base, scen_w=scen_w, repaired=False)
    if len(scen_w) < 2:
        return out
    avg = {t: sum(w.get(t, 0.0) for w in scen_w) / len(scen_w) for t in chosen}
    avg = {t: v for t, v in avg.items() if v > 1e-4}
    tot = sum(avg.values())
    avg = {t: v / tot for t, v in avg.items()}
    cov = _robust_cov(base["rets"], chosen)

    def _bad(w: dict) -> int:
        return len(limit_violations(w, mkt, limits)) + len(buildlab.extra_violations(w, base["extra"], cov, chosen))

    if _bad(avg):                       # repara: el óptimo más cercano al promedio que sí cumple todo
        try:
            fix = optimize_assets(chosen, base["rets"], cfg, mkt, limits, strategy, bench_r, sector_of, dy_of,
                                  anchor=avg, stability=STAB_REPAIR, est_mu=est_mu)["w"]
        except Exception:
            fix = None
        cands = [(w, tag) for w, tag in ((avg, False), (fix, True), (base["w"], None)) if w]
        best = min(cands, key=lambda c: (_bad(c[0]), _turnover(c[0], avg)))
        out["w"], out["repaired"] = best[0], best[1]
    else:
        out["w"] = avg
    return out


def stability_report(w: dict, scen_w: list[dict], sel_freq: dict | None = None) -> dict:
    """Qué tan estable es cada peso: cuánto se mueve entre corridas (cortes/ventanas) y qué tan seguido se elige el activo.
    `overall` = 1 − rotación media entre cada corrida y el resultado (100 % = todas las corridas dan lo mismo)."""
    if len(scen_w) < 2:
        return {}
    per = {}
    for t, v in w.items():
        xs = np.array([s.get(t, 0.0) for s in scen_w])
        dev = float(np.mean(np.abs(xs - v)))
        rel = dev / max(v, 0.02)
        per[t] = {"lo": float(xs.min()), "hi": float(xs.max()), "dev": dev, "score": float(max(0.0, 1.0 - rel)),
                  "label": "Alta" if rel <= 0.25 else ("Media" if rel <= 0.60 else "Baja"),
                  "sel": None if not sel_freq else sel_freq.get(t)}
    turns = [_turnover(s, w) for s in scen_w]
    overall = float(max(0.0, 1.0 - np.mean(turns)))
    sel = [sel_freq[t] for t in w if sel_freq and t in sel_freq]
    return {"overall": overall, "label": "Alta" if overall >= 0.85 else ("Media" if overall >= 0.70 else "Baja"),
            "n_runs": len(scen_w), "per_asset": per, "turnover_max": float(max(turns)),
            "sel_overall": float(np.mean(sel)) if sel else None}


def _run_core(px: pd.DataFrame, cfg: dict, mkt: dict, bench_r: pd.Series | None, sector_of: dict, dy_of: dict,
              strategy: str | None = None, unavailable: dict | None = None, fx: pd.Series | None = None,
              est: dict | None = None) -> dict:
    """px: precios en pesos del universo (solo columnas del universo). Devuelve el resultado o {"error": ...}.
    `fx` (USD/MXN) permite detectar los activos que casi no cotizan; sin él ese filtro no se aplica.
    `est` (opcional) = {"mu": {ticker: retorno esperado en pesos}, "bonus": Series de puntos, "pool": {tickers}}: elige entre
    los del `pool` con el puntaje + `bonus` y optimiza con `mu`. Sin él, el resultado es idéntico al de siempre."""
    strategy = strategy or cfg["strategy"]
    notes: list[str] = []
    gone = dict(unavailable or {})
    ex = cfg.get("extra") or {}
    fixed = {t: w for t, w in (ex.get("fixed") or {}).items() if w > 0}
    if fx is not None and len(fx):
        stale = {t: why for t, why in stale_assets(px, fx).items() if t not in fixed}      # un activo fijo lo pidió el usuario
        if stale:
            gone.update(stale)
            px = px.drop(columns=list(stale))
            notes.append("Se dejaron fuera por casi no cotizar (su riesgo medido no es real): " + ", ".join(sorted(stale)) + ".")
    stable = bool(cfg.get("stable"))
    sel = select_best(px, cfg["alloc"], cfg["max_assets"], cfg["max_w"], mkt,
                      score_offsets=STAB_SCORE_OFFSETS if stable else (0,), score_decay=STAB_SCORE_DECAY if stable else 1.0,
                      score_bonus=(est or {}).get("bonus"), restrict=set((est or {}).get("pool") or ()) or None,
                      diversify=_diversify_rule(sector_of) if cfg.get("diversify") else None)
    est_mu = (est or {}).get("mu") or None
    notes += list(sel["messages"])
    gone.update(sel["dropped"])
    chosen = list(sel["selected"])
    if sel["messages"] and not chosen:                        # la selección misma es imposible: ese es el motivo real
        return {"error": " ".join(sel["messages"]), "notes": notes, "unavailable": gone}
    for t in fixed:                                           # los activos fijos entran aunque el puntaje no los eligiera
        if t not in chosen and t in px.columns and px[t].notna().sum() >= 120:
            chosen.append(t)
            sel["by_market"].setdefault(mkt[t], []).append(t)
            notes.append(f"**{t}** entra porque lo fijaste en {fixed[t]:.1%}.")
    # Los fijos cuentan dentro del máximo de activos: salen los de menor puntaje (que no sean fijos) mientras su mercado
    # siga pudiendo cumplir su mínimo
    if fixed and len(chosen) > cfg["max_assets"]:
        lim0 = market_limits(cfg["alloc"])
        score = sel["scores"]["total"] if len(sel["scores"]) else pd.Series(dtype=float)
        for t in sorted((x for x in chosen if x not in fixed), key=lambda x: float(score.get(x, -1e9))):
            if len(chosen) <= cfg["max_assets"]:
                break
            trial = [x for x in chosen if x != t]
            if check_limits_feasible({m: sum(1 for x in trial if mkt[x] == m) for m in lim0}, lim0, cfg["max_w"]):
                continue
            chosen = trial
            sel["by_market"][mkt[t]] = [x for x in sel["by_market"].get(mkt[t], []) if x != t]
            notes.append(f"**{t}** salió para respetar el máximo de {cfg['max_assets']} activos (los fijos cuentan dentro del máximo).")
        if len(chosen) > cfg["max_assets"]:
            notes.append(f"Con tus activos fijos y los límites por mercado no se pudo quedar en {cfg['max_assets']} activos: "
                         f"quedaron {len(chosen)}.")
    if not chosen:
        return {"error": " ".join(sel["messages"]) or "No se pudo seleccionar ningún activo.", "notes": notes,
                "unavailable": gone}

    n_by = {m: len(v) for m, v in sel["by_market"].items()}
    limits = market_limits(cfg["alloc"])
    problems = check_limits_feasible(n_by, limits, cfg["max_w"])
    min_w = float((ex or {}).get("min_w") or 0.0)
    if min_w > 0 and min_w * len(chosen) > 1.0 + 1e-9:
        problems.append(f"Con {len(chosen)} activos, un peso mínimo de {min_w:.1%} suma {min_w * len(chosen):.0%}: "
                        f"baja el mínimo a {1 / len(chosen):.1%} o reduce el número de activos")
    if fixed and sum(fixed.values()) > 1.0 + 1e-9:
        problems.append(f"Los activos fijos suman {sum(fixed.values()):.0%}, más del 100 %")
    if problems:
        return {"error": "Los límites no se pueden cumplir con esta configuración:\n- " + "\n- ".join(problems),
                "notes": notes, "unavailable": gone}

    def _opt(tks: list[str]) -> dict:
        if stable:
            return optimize_ensemble(tks, px, cfg, mkt, limits, strategy, bench_r, sector_of, dy_of, est_mu=est_mu)
        return optimize_assets(tks, returns_from_prices(px, tks), cfg, mkt, limits, strategy, bench_r, sector_of, dy_of, est_mu=est_mu)

    o = _opt(chosen)
    w, rets, overrides, gl, extra, mu_over = o["w"], o["rets"], o["overrides"], o["gl"], o["extra"], o["mu_over"]
    notes += o["extra_notes"]
    # Posiciones minúsculas (< 0.5 %) o en cero no valen el trámite: se quitan y se vuelve a optimizar con las que quedan
    # (así Rebalanceo, que optimiza lo que realmente tienes, llega a los mismos pesos). Si quitarlas hiciera imposibles
    # los límites por mercado, se conserva el resultado anterior.
    for _ in range(4):
        held = [t for t in chosen if w.get(t, 0.0) >= 0.005 or t in fixed]
        if len(held) == len(chosen):
            break
        n_keep = {m: sum(1 for t in held if mkt[t] == m) for m in limits}
        if len(held) < 2 or check_limits_feasible(n_keep, limits, cfg["max_w"]):
            break
        o2 = _opt(held)
        if limit_violations(o2["w"], mkt, limits):
            break
        small = [t for t in chosen if t not in held and w.get(t, 0.0) > 0]
        if small:
            notes.append("Se quitaron por pesar menos de 0.5 %: " + ", ".join(sorted(small)) + ".")
        chosen, w, rets, overrides, gl, extra, o = held, o2["w"], o2["rets"], o2["overrides"], o2["gl"], o2["extra"], o2
        mu_over = o2["mu_over"]
    violations = limit_violations(w, mkt, limits)

    mu = apply_mu_overrides(_robust_mu(rets, chosen), chosen, mu_over)
    cov = _robust_cov(rets, chosen)
    wv = np.array([w.get(t, 0.0) for t in chosen])
    ret, vol, sharpe = _portfolio_stats(wv, mu, cov, cfg["cetes"])
    if mu_over and set(mu_over) - set(overrides):       # con estimaciones: el retorno solo-historial queda aparte, como referencia
        mu_h = apply_mu_overrides(_robust_mu(rets, chosen), chosen, overrides)
        hist_stats = _portfolio_stats(wv, mu_h, cov, cfg["cetes"])
    else:
        mu_h, hist_stats = mu, (ret, vol, sharpe)
    return {
        "hist_mu": dict(zip(chosen, mu_h)), "hist_stats": tuple(hist_stats),
        "weights": w, "stats": (ret, vol, sharpe), "mu": dict(zip(chosen, mu)), "cov": cov,
        "vol": dict(zip(chosen, np.sqrt(np.diag(cov)))), "chosen": list(chosen), "rets": rets, "extra": extra,
        "extra_violations": buildlab.extra_violations(w, extra, cov, chosen),
        "by_market": {m: [t for t in chosen if t in w and mkt[t] == m] for m in sel["by_market"]}, "limits": limits,
        "violations": violations, "notes": notes, "unavailable": gone, "overrides": overrides, "mu_over": mu_over, "gl": gl,
        "scores": sel["scores"], "strategy": strategy,
        "stability": stability_report(w, o.get("scen_w", []), sel.get("sel_freq")) if stable else {},
    }


# ─────────────────────────────────────────────────────────────
# EL MONTO MANDA: cuántos activos caben y cuáles se pueden comprar
# ─────────────────────────────────────────────────────────────
# Con un monto chico, 12 posiciones pesan muy poco cada una y un título de la BMV puede costar más que lo que le toca a su
# lugar en el portafolio (la BMV se compra en títulos completos; EE. UU. se compra por monto: el broker permite fracciones).
# Con `cfg["capital_mxn"] > 0`:
#  1. el máximo de activos baja a lo que cabe: cada posición debería pesar al menos MIN_POSITION_MXN (sin bajar de lo que los
#     límites por mercado necesitan);
#  2. los activos en pesos cuyo título cuesta más que una fracción FIT del presupuesto de un lugar de su mercado (nunca más que
#     el peso máximo por activo × monto) no compiten;
#  3. se arma la lista de compra con los precios del último dato y se exige que sobre ≤ LEFTOVER_MAX y se cumplan los límites;
#     si no, se prueba con un FIT más estricto. Si ninguno lo logra se queda el que mejor quedó y se explica por qué.
# Sin monto (0) nada de esto aplica y el resultado es el de siempre.

# Pocos activos (el monto manda): cada acción pesa mucho y dos del mismo sector se hunden juntas. En EE. UU., con 1–4 cupos van a ETF amplios
# (se compran por fracciones) los primeros y las acciones que siguen son de sectores distintos; con 5 o más cupos la selección es la de siempre.
DIV_ETF_SLOTS = {1: 1, 2: 2, 3: 1, 4: 1}    # cupos de EE. UU. → cuántos van a un ETF amplio (con 2 cupos, los dos: ninguna acción pesa 20 %)
DIV_DISTINCT = ("USA", "Mexico")            # mercados donde no se repite el sector
DIV_MAX_SLOTS = 4                           # solo en mercados con tantos cupos o menos


def _diversify_rule(sector_of: dict) -> dict:
    return {"etf_families": [set(f) for f in BROAD_ETFS], "etf_markets": {"USA": dict(DIV_ETF_SLOTS)}, "group_of": dict(sector_of or {}),
            "distinct": set(DIV_DISTINCT), "max_slots": DIV_MAX_SLOTS}


MIN_POSITION_MXN = 1000.0
LEFTOVER_MAX = 0.05
FIT_STEPS = (1.0, 0.5, 0.25)


def _available_by_market(px: pd.DataFrame, mkt: dict, min_obs: int = 120) -> dict[str, int]:
    out: dict[str, int] = {}
    for c in px.columns:
        if int(px[c].notna().sum()) >= min_obs:
            out[mkt.get(c, "")] = out.get(mkt.get(c, ""), 0) + 1
    return out


def effective_max_assets(cfg: dict, px: pd.DataFrame, mkt: dict, cap_mxn: float) -> int:
    """Máximo de activos que caben en `cap_mxn` (posiciones de al menos MIN_POSITION_MXN), nunca menos de lo que necesitan los
    límites por mercado ni más de lo que el usuario puso."""
    top = int(cfg["max_assets"])
    eff = max(1, min(top, int(cap_mxn // MIN_POSITION_MXN)))
    avail = _available_by_market(px, mkt)
    for n in range(eff, top + 1):
        if not slots_per_market(cfg["alloc"], n, avail, cfg["max_w"])[1]:
            return n
    return top


def unaffordable_titles(px: pd.DataFrame, cfg: dict, mkt: dict, cap_mxn: float, fit: float, n_max: int,
                        fixed: set) -> tuple[set, dict]:
    """Activos en pesos que no compiten: su título cuesta más que `fit` × el presupuesto de un lugar de su mercado (o más que el peso
    máximo por activo × monto). Cada mercado conserva al menos los activos que necesita para llenar sus lugares."""
    avail = _available_by_market(px, mkt)
    n_by, msgs = slots_per_market(cfg["alloc"], n_max, avail, cfg["max_w"])
    if msgs:
        return set(), {}
    last = px.ffill().iloc[-1]
    caps: dict[str, float] = {}
    excl: set = set()
    for m, n in n_by.items():
        pct = float(cfg["alloc"].get(m) or 0.0)
        cap_m = min(fit * cap_mxn * pct / 100.0 / max(n, 1), cfg["max_w"] * cap_mxn)
        cands = [t for t in px.columns if mkt.get(t) == m and quote_ccy(t) == "MXN" and t not in fixed]
        if not cands:
            continue
        caps[m] = cap_m
        bad = [t for t in cands if np.isfinite(last.get(t, np.nan)) and float(last[t]) > cap_m]
        keep_n = sum(1 for t in px.columns if mkt.get(t) == m) - len(bad)
        if keep_n < n:           # no se puede dejar al mercado sin candidatos: se rescatan los más baratos
            bad = sorted(bad, key=lambda t: float(last[t]))[max(0, n - keep_n):]
        excl |= set(bad)
    return excl, caps


def min_capital_for_fit(weights: dict, px_last: pd.Series, fx_last: float, mkt: dict, limits: dict, max_w: float, start_mxn: float,
                        whole: bool = True, fees: dict | None = None, leftover_max: float = LEFTOVER_MAX, step: float = 1.15,
                        max_steps: int = 40) -> float | None:
    """Monto mínimo (en pesos, a partir de `start_mxn`) con el que ESTOS pesos se pueden comprar cumpliendo los límites y sobrando
    ≤ `leftover_max`; None si ni subiendo mucho el monto se logra (un título cuesta demasiado para su peso)."""
    prices = prices_from_px(px_last, fx_last, list(weights))
    cap = max(float(start_mxn), 500.0)
    for _ in range(max_steps):
        sim = simulate_plan(weights, prices, cap, fx_last, mkt, limits, max_w, whole=whole, fractional_usd=FRACTIONAL_USD, fees=fees)
        if not sim["rmsgs"] and sim["left_pct"] <= leftover_max and sim["n_buy"] == len(weights):
            return cap
        cap *= step
    return None


def run_pipeline(px: pd.DataFrame, cfg: dict, mkt: dict, bench_r: pd.Series | None, sector_of: dict, dy_of: dict,
                 strategy: str | None = None, unavailable: dict | None = None, fx: pd.Series | None = None,
                 est: dict | None = None) -> dict:
    """Elige, optimiza y comprueba (ver `_run_core`). Con `cfg["capital_mxn"] > 0` primero ajusta el máximo de activos y los candidatos
    al monto (ver arriba); `cfg["cap_fit"]` fija la regla ya decidida (prueba fuera de muestra, otras estrategias, estimaciones: el mismo método
    que el resultado principal, sin volver a buscarla)."""
    cap = float(cfg.get("capital_mxn") or 0.0)
    if cap <= 0:
        return _run_core(px, cfg, mkt, bench_r, sector_of, dy_of, strategy=strategy, unavailable=unavailable, fx=fx, est=est)
    whole = bool(cfg.get("whole_mx", True))
    fixed = {t for t, w in ((cfg.get("extra") or {}).get("fixed") or {}).items() if w > 0}
    fx_last = float(fx.dropna().iloc[-1]) if fx is not None and len(fx.dropna()) else None
    eff = effective_max_assets(cfg, px, mkt, cap)
    given = cfg.get("cap_fit")
    if given is not None:
        steps = [given.get("phi")]
    elif not whole or fx_last is None:
        steps = [None]            # todo fraccionado (o sin tipo de cambio para planear): no hay títulos que no alcancen
    else:
        steps = list(FIT_STEPS)
    best, last_err, attempts = None, None, []
    for phi in steps:
        excl, caps = unaffordable_titles(px, cfg, mkt, cap, phi, eff, fixed) if (phi is not None and whole) else (set(), {})
        px_a = px.drop(columns=[c for c in excl if c in px.columns])
        cfg_a = {**cfg, "max_assets": eff, "diversify": True}
        r = _run_core(px_a, cfg_a, mkt, bench_r, sector_of, dy_of, strategy=strategy, unavailable=unavailable, fx=fx, est=est)
        if "error" in r:
            attempts.append({"phi": phi, "error": r["error"].splitlines()[0]})
            last_err = r
            continue
        sim = None
        if fx_last:
            sim = simulate_plan(r["weights"], prices_from_px(px.ffill().iloc[-1], fx_last, list(r["weights"])), cap, fx_last, mkt,
                                r["limits"], cfg["max_w"], whole=whole, fractional_usd=FRACTIONAL_USD, fees=cfg.get("fees"))
        ok = sim is not None and not sim["rmsgs"] and sim["left_pct"] <= LEFTOVER_MAX and not r["violations"]
        attempts.append({"phi": phi, "n_excluded": len(excl), "n_assets": len(r["weights"]),
                         "left_pct": None if sim is None else sim["left_pct"], "limits_ok": None if sim is None else not sim["rmsgs"]})
        notes = list(r["notes"])
        if eff < int(cfg["max_assets"]):
            if cap / eff >= MIN_POSITION_MXN:
                notes.append(f"Con {cap:,.0f} pesos se arman hasta **{eff} activos** (no {cfg['max_assets']}): cada posición debería pesar al "
                             f"menos {MIN_POSITION_MXN:,.0f} pesos para que valga la pena su comisión y su redondeo.")
            else:
                notes.append(f"Con {cap:,.0f} pesos se arman **{eff} activos** (no {cfg['max_assets']}), que es lo mínimo para llenar todos los "
                             f"mercados; aun así cada posición queda en unos {cap / eff:,.0f} pesos, por debajo de los {MIN_POSITION_MXN:,.0f} "
                             "que conviene: sube el monto o quita mercados.")
        n_us = len((r.get("by_market") or {}).get("USA", []))
        etf_us = [t for t in (r.get("by_market") or {}).get("USA", []) if any(t in f for f in BROAD_ETFS)]
        if 0 < n_us <= DIV_MAX_SLOTS:
            first = "sus dos lugares van" if len(etf_us) >= 2 else ("el primer lugar va" if etf_us else "")
            share = min(float(cfg["alloc"].get("USA") or 0.0) / n_us, float(cfg["max_w"]) * 100)
            notes.append(f"Con {cap:,.0f} pesos EE. UU. tiene solo {n_us} lugar{'es' if n_us > 1 else ''}: cada acción pesaría ~{share:.0f} % del portafolio. "
                         + (f"Para no depender de una o dos acciones, {first} a ETF amplio ({', '.join(etf_us)})" +
                            (" y las acciones que siguen son de sectores distintos. " if n_us > len(etf_us) else ". ") if etf_us else
                             "Las acciones que se eligieron son de sectores distintos. ") + "Con más monto se eligen solo acciones.")
        if excl:
            notes.append(f"No compitieron {len(excl)} activos de la BMV cuyo título cuesta más de lo que le toca a su lugar en el portafolio "
                         "(en pesos se compran títulos completos).")
        r = {**r, "notes": notes, "cap_fit": {"phi": phi},
             "cap_plan": {"cap_mxn": cap, "eff_max_assets": eff, "max_assets": int(cfg["max_assets"]), "phi": phi,
                          "n_excluded": len(excl), "price_caps": caps, "attempts": list(attempts), "min_position": MIN_POSITION_MXN,
                          "ok": ok, "left_pct": None if sim is None else sim["left_pct"],
                          "rmsgs": [] if sim is None else list(sim["rmsgs"])}}
        score = (len(r["cap_plan"]["rmsgs"]) + len(r["violations"]), r["cap_plan"]["left_pct"] if sim is not None else 0.0)
        if best is None or score < best[0]:
            best = (score, r)
        if ok:
            break
    return best[1] if best else (last_err or {"error": "No se pudo construir el portafolio.", "notes": [], "unavailable": {}})


def extra_from_settings(bs: dict | None, tickers: list[str], rets: pd.DataFrame, bench_r: pd.Series | None = None):
    """Ajustes avanzados guardados con el portafolio → `extra_limits` para esos tickers (Rebalanceo los respeta).
    None si el portafolio no tiene ajustes activos. Sector y dividendo salen del catálogo guardado en el repositorio."""
    ex = (bs or {}).get("extra")
    if not ex or not buildlab.extra_active(ex):
        return None
    from pmgr.catalog import dividend_of, labels_for
    out, _ = buildlab.build_extra_limits(ex, list(tickers), rets, bench_r, labels_for(tickers, "sector"),
                                         dividend_of(tickers))
    return out


# ─────────────────────────────────────────────────────────────
# PRUEBA FUERA DE MUESTRA
# ─────────────────────────────────────────────────────────────

MIN_TRAIN_DAYS = 250


def rerun_core(res: dict, strategy: str) -> dict:
    """Vuelve a correr el método COMPLETO del resultado (selección, estabilidad, quitar < 0.5 %, límites) con otra estrategia y los
    mismos datos y ajustes. Con la estrategia del resultado y sin estimaciones da exactamente los mismos pesos."""
    px = res["px"]
    return run_pipeline(px, res["cfg"], res["mkt"], res.get("bench_r"), res["sector_of"], res["dy_of"], strategy=strategy,
                        unavailable={t: why for t, why in (res.get("unavailable") or {}).items() if t not in px.columns},
                        fx=res.get("fx"))


def oos_setup(res: dict, holdout_years: float, strategy: str | None = None) -> dict:
    """Elige y optimiza usando SOLO datos hasta `holdout_years` antes del final (mismos ajustes que el resultado
    principal; `strategy` cambia solo la estrategia). Devuelve {cut, core, bench_tr} o {"error": ...}."""
    px, cfg = res["px"], res["cfg"]
    cut = buildlab.split_date(px.index, holdout_years)
    px_tr = px[px.index <= cut]
    if len(px_tr) < MIN_TRAIN_DAYS:
        return {"error": f"Con {holdout_years:g} año(s) apartados quedan solo {len(px_tr)} días para elegir y optimizar "
                         f"(se necesitan al menos {MIN_TRAIN_DAYS}). Sube «Historial (años)» y vuelve a construir."}
    bench_r = res.get("bench_r")
    bench_tr = bench_r[bench_r.index <= cut] if bench_r is not None else None
    core = run_pipeline(px_tr, cfg, res["mkt"], bench_tr, res["sector_of"], res["dy_of"], strategy=strategy,
                        unavailable={t: "sin datos al momento del corte" for t in cfg["tickers"] if t not in px_tr.columns},
                        fx=res.get("fx"))
    if "error" in core:
        return {"error": "Con los datos hasta el corte no se pudo construir el portafolio: " + core["error"]}
    return {"cut": cut, "core": core, "bench_tr": bench_tr}


def oos_evaluate(res: dict, cut, weights: dict, chosen: list[str]) -> dict:
    """Mide los pesos elegidos al corte: antes (en muestra) y después (fuera de muestra)."""
    px, rf = res["px"], res["cfg"]["cetes"]
    rets = returns_from_prices(px, chosen)
    bench_r = res.get("bench_r")
    b_in = bench_r[bench_r.index <= cut] if bench_r is not None else None
    b_out = bench_r[bench_r.index > cut] if bench_r is not None else None
    w = {t: v for t, v in weights.items() if v > 0}
    return {"in": buildlab.holdout_stats(w, rets[rets.index <= cut], b_in, rf),
            "out": buildlab.holdout_stats(w, rets[rets.index > cut], b_out, rf),
            "rets_out": rets[rets.index > cut], "bench_out": b_out}


# ─────────────────────────────────────────────────────────────
# RENDIMIENTO ESPERADO POR ANÁLISIS: usarlo para elegir y ponderar
# ─────────────────────────────────────────────────────────────
# El rendimiento por análisis necesita datos de Yahoo activo por activo (analistas, utilidades): pedirlos para todo el universo
# (1,303 activos) hace que Yahoo bloquee. Por eso, si se usan para elegir, compiten solo los candidatos mejor puntuados por el
# método de siempre (EST_POOL_FACTOR × los cupos de cada mercado), que son los que ya habrían tenido opción de entrar.

EST_POOL_FACTOR = 3          # candidatos por cupo
EST_SELECT_WEIGHT = 2.0      # puntos de puntaje por cada desviación estándar de Sharpe estimado (el puntaje normal suma ~6 z)


def candidate_pool(core: dict, mkt: dict, factor: int = EST_POOL_FACTOR, extra: list[str] | None = None) -> list[str]:
    """Activos elegidos + los mejor puntuados de cada mercado (hasta `factor` veces sus cupos) + los fijados por el usuario."""
    sc = core.get("scores")
    pool: list[str] = list(core.get("chosen", []))
    if sc is not None and len(sc):
        n_by = {m: len(v) for m, v in core.get("by_market", {}).items()}
        for m, n in n_by.items():
            cands = [c for c in sc.index if mkt.get(c) == m]
            pool += sc.loc[cands, "total"].sort_values(ascending=False).head(max(n * factor, n + 4)).index.tolist()
    pool += [t for t in (extra or [])]
    return list(dict.fromkeys(pool))


def compute_estimates(px: pd.DataFrame, fx: pd.Series | None, tickers: list[str], raws: dict, settings: dict, rf: float, fx_d: float,
                      fixed: dict | None = None, failed: dict | None = None, today=None) -> dict:
    """Estimación de cada ticker (en pesos). `px` = precios en pesos; `fx` sirve para recuperar el precio en su moneda (P/E propio)."""
    tickers = [t for t in tickers if t in px.columns]
    if not tickers:
        return {}
    r = px[tickers].pct_change(fill_method=None)
    vols = {t: float(r[t].std() * np.sqrt(252)) for t in tickers}
    native = native_prices(px[tickers], fx) if fx is not None and len(fx) else None
    return estimates.estimate_many(raws, px, vols, rf, fx_d, settings, fixed=fixed, native_px=native, failed=failed, tickers=tickers,
                                   today=today)


def est_run_inputs(ests: dict, px: pd.DataFrame, mkt: dict, rf: float, pool: list[str]) -> dict:
    """Lo que `run_pipeline(est=...)` necesita: retorno esperado de cada candidato y un bono de puntaje = z del Sharpe estimado
    dentro de su mercado (se elige por mercado, así que se compara con sus pares)."""
    pool = [t for t in pool if t in ests and t in px.columns]
    r = px[pool].pct_change(fill_method=None)
    vol = r.std() * np.sqrt(252)
    sh = pd.Series({t: (ests[t]["mu"] - rf) / max(float(vol[t]), 0.02) for t in pool})
    bonus = pd.Series(0.0, index=pool)
    for m in {mkt.get(t) for t in pool}:
        grp = [t for t in pool if mkt.get(t) == m]
        x = sh[grp]
        sd = float(x.std(ddof=0)) if len(grp) >= 3 else 0.0
        bonus[grp] = EST_SELECT_WEIGHT * ((x - x.mean()) / sd if sd > 1e-9 else 0.0)
    return {"mu": {t: float(ests[t]["mu"]) for t in pool}, "bonus": bonus, "pool": set(pool)}


def compare_runs(base: dict, alt: dict, ests: dict | None = None) -> dict:
    """Qué cambia al usar las estimaciones: pesos, activos que entran/salen, estabilidad y retorno esperado de cada portafolio."""
    ch = estimates.weights_change(base["weights"], alt["weights"])

    def _mu_est(w: dict) -> float | None:
        if not ests:
            return None
        ws = {t: v for t, v in w.items() if t in ests}
        s = sum(ws.values())
        return sum(v * ests[t]["mu"] for t, v in ws.items()) / s if s > 0 else None

    return {**ch, "w_base": dict(base["weights"]), "w_alt": dict(alt["weights"]),
            "stab_base": base.get("stability") or {}, "stab_alt": alt.get("stability") or {},
            "mu_est_base": _mu_est(base["weights"]), "mu_est_alt": _mu_est(alt["weights"]),
            "hist_base": base.get("hist_stats", base["stats"]), "hist_alt": alt.get("hist_stats", alt["stats"]),
            "violations_alt": list(alt.get("violations", []))}
