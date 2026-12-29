"""Núcleo de «Construir»: dado un frame de precios en pesos, elige los activos, optimiza y comprueba límites.

Es el mismo procedimiento para el resultado principal, para la prueba fuera de muestra (con datos recortados) y para
la comparación de estrategias (solo cambia la estrategia). Sin controles de Streamlit: se puede probar desde un script.
Con los ajustes avanzados apagados el resultado es idéntico al de la versión anterior."""

from __future__ import annotations

import numpy as np
import pandas as pd

from pmgr import buildlab
from pmgr.optimizer import (
    _portfolio_stats,
    _robust_cov,
    _robust_mu,
    apply_mu_overrides,
    optimize_to_target_weights,
)
from pmgr.universe import (
    check_limits_feasible,
    fixed_return_overrides,
    limit_violations,
    market_limits,
    returns_from_prices,
    select_best,
    stale_assets,
)


def optimize_assets(chosen: list[str], rets: pd.DataFrame, cfg: dict, mkt: dict, limits: dict, strategy: str,
                    bench_r: pd.Series | None, sector_of: dict, dy_of: dict, anchor: dict | None = None,
                    stability: float = 0.0) -> dict:
    """Optimiza `chosen` con la estrategia dada y los límites de `cfg` (mercados + ajustes avanzados).
    `anchor`/`stability`: pesos de referencia y qué tanto se penaliza alejarse de ellos (0 = sin ancla)."""
    overrides = fixed_return_overrides(cfg["cetes"], cfg["gbm_rule"], chosen) if cfg["gbm_enabled"] else {}
    gl = {"groups": {t: mkt[t] for t in chosen}, "limits": limits}
    extra, extra_notes = buildlab.build_extra_limits(cfg.get("extra"), chosen, rets, bench_r, sector_of, dy_of)
    w = optimize_to_target_weights(
        chosen, rets, cfg["cetes"], strategy, cfg["max_w"], n_clusters=cfg["n_clusters"],
        max_cluster_w=cfg["max_cluster_w"], min_assets=1, group_limits=gl, mu_overrides=overrides or None,
        extra_limits=extra, current_weights=anchor, stability=stability if anchor else 0.0)
    w = {t: float(v) for t, v in w.items() if v > 1e-4}
    tot = sum(w.values())
    return {"w": {t: v / tot for t, v in w.items()}, "rets": rets, "overrides": overrides, "gl": gl, "extra": extra,
            "extra_notes": extra_notes}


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
                      bench_r: pd.Series | None, sector_of: dict, dy_of: dict) -> dict:
    """Como `optimize_assets` pero con el promedio de las optimizaciones en varios cortes/ventanas. Devuelve lo mismo
    que `optimize_assets` (con `rets`, `extra`, … de la corrida completa) más `scen_w` (pesos de cada corrida) y `repaired`."""
    base = optimize_assets(chosen, returns_from_prices(px, chosen), cfg, mkt, limits, strategy, bench_r, sector_of, dy_of)
    scen_w = [base["w"]]
    for off, frac, i0, i1 in stability_scenarios(len(px))[1:]:
        sl = px.iloc[i0:i1]
        r_s = returns_from_prices(sl, chosen)
        if len(r_s) < STAB_MIN_ROWS:
            continue
        b_s = bench_r[(bench_r.index >= sl.index[0]) & (bench_r.index <= sl.index[-1])] if bench_r is not None else None
        try:
            scen_w.append(optimize_assets(chosen, r_s, cfg, mkt, limits, strategy, b_s, sector_of, dy_of)["w"])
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
                                  anchor=avg, stability=STAB_REPAIR)["w"]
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


def run_pipeline(px: pd.DataFrame, cfg: dict, mkt: dict, bench_r: pd.Series | None, sector_of: dict, dy_of: dict,
                 strategy: str | None = None, unavailable: dict | None = None, fx: pd.Series | None = None) -> dict:
    """px: precios en pesos del universo (solo columnas del universo). Devuelve el resultado o {"error": ...}.
    `fx` (USD/MXN) permite detectar los activos que casi no cotizan; sin él ese filtro no se aplica."""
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
                      score_offsets=STAB_SCORE_OFFSETS if stable else (0,), score_decay=STAB_SCORE_DECAY if stable else 1.0)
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
            return optimize_ensemble(tks, px, cfg, mkt, limits, strategy, bench_r, sector_of, dy_of)
        return optimize_assets(tks, returns_from_prices(px, tks), cfg, mkt, limits, strategy, bench_r, sector_of, dy_of)

    o = _opt(chosen)
    w, rets, overrides, gl, extra = o["w"], o["rets"], o["overrides"], o["gl"], o["extra"]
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
    violations = limit_violations(w, mkt, limits)

    mu = apply_mu_overrides(_robust_mu(rets, chosen), chosen, overrides)
    cov = _robust_cov(rets, chosen)
    wv = np.array([w.get(t, 0.0) for t in chosen])
    ret, vol, sharpe = _portfolio_stats(wv, mu, cov, cfg["cetes"])
    return {
        "weights": w, "stats": (ret, vol, sharpe), "mu": dict(zip(chosen, mu)), "cov": cov,
        "vol": dict(zip(chosen, np.sqrt(np.diag(cov)))), "chosen": list(chosen), "rets": rets, "extra": extra,
        "extra_violations": buildlab.extra_violations(w, extra, cov, chosen),
        "by_market": {m: [t for t in chosen if t in w and mkt[t] == m] for m in sel["by_market"]}, "limits": limits,
        "violations": violations, "notes": notes, "unavailable": gone, "overrides": overrides, "gl": gl,
        "scores": sel["scores"], "strategy": strategy,
        "stability": stability_report(w, o.get("scen_w", []), sel.get("sel_freq")) if stable else {},
    }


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


def oos_setup(res: dict, holdout_years: float) -> dict:
    """Elige y optimiza usando SOLO datos hasta `holdout_years` antes del final (mismos ajustes que el resultado
    principal). Devuelve {cut, core, bench_tr} o {"error": ...}."""
    px, cfg = res["px"], res["cfg"]
    cut = buildlab.split_date(px.index, holdout_years)
    px_tr = px[px.index <= cut]
    if len(px_tr) < MIN_TRAIN_DAYS:
        return {"error": f"Con {holdout_years:g} año(s) apartados quedan solo {len(px_tr)} días para elegir y optimizar "
                         f"(se necesitan al menos {MIN_TRAIN_DAYS}). Sube «Historial (años)» y vuelve a construir."}
    bench_r = res.get("bench_r")
    bench_tr = bench_r[bench_r.index <= cut] if bench_r is not None else None
    core = run_pipeline(px_tr, cfg, res["mkt"], bench_tr, res["sector_of"], res["dy_of"],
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
