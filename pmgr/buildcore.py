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
)


def optimize_assets(chosen: list[str], rets: pd.DataFrame, cfg: dict, mkt: dict, limits: dict, strategy: str,
                    bench_r: pd.Series | None, sector_of: dict, dy_of: dict) -> dict:
    """Optimiza `chosen` con la estrategia dada y los límites de `cfg` (mercados + ajustes avanzados)."""
    overrides = fixed_return_overrides(cfg["cetes"], cfg["gbm_rule"], chosen) if cfg["gbm_enabled"] else {}
    gl = {"groups": {t: mkt[t] for t in chosen}, "limits": limits}
    extra, extra_notes = buildlab.build_extra_limits(cfg.get("extra"), chosen, rets, bench_r, sector_of, dy_of)
    w = optimize_to_target_weights(
        chosen, rets, cfg["cetes"], strategy, cfg["max_w"], n_clusters=cfg["n_clusters"],
        max_cluster_w=cfg["max_cluster_w"], min_assets=1, group_limits=gl, mu_overrides=overrides or None,
        extra_limits=extra)
    w = {t: float(v) for t, v in w.items() if v > 1e-4}
    tot = sum(w.values())
    return {"w": {t: v / tot for t, v in w.items()}, "rets": rets, "overrides": overrides, "gl": gl, "extra": extra,
            "extra_notes": extra_notes}


def run_pipeline(px: pd.DataFrame, cfg: dict, mkt: dict, bench_r: pd.Series | None, sector_of: dict, dy_of: dict,
                 strategy: str | None = None, unavailable: dict | None = None) -> dict:
    """px: precios en pesos del universo (solo columnas del universo). Devuelve el resultado o {"error": ...}."""
    strategy = strategy or cfg["strategy"]
    notes: list[str] = []
    sel = select_best(px, cfg["alloc"], cfg["max_assets"], cfg["max_w"], mkt)
    notes += list(sel["messages"])
    gone = dict(unavailable or {})
    gone.update(sel["dropped"])
    chosen = list(sel["selected"])
    ex = cfg.get("extra") or {}
    fixed = {t: w for t, w in (ex.get("fixed") or {}).items() if w > 0}
    for t in fixed:                                           # los activos fijos entran aunque el puntaje no los eligiera
        if t not in chosen and t in px.columns and px[t].notna().sum() >= 120:
            chosen.append(t)
            sel["by_market"].setdefault(mkt[t], []).append(t)
            notes.append(f"**{t}** entra porque lo fijaste en {fixed[t]:.1%}.")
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

    o = optimize_assets(chosen, returns_from_prices(px, chosen), cfg, mkt, limits, strategy, bench_r, sector_of, dy_of)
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
        o2 = optimize_assets(held, returns_from_prices(px, held), cfg, mkt, limits, strategy, bench_r, sector_of, dy_of)
        if limit_violations(o2["w"], mkt, limits):
            break
        small = [t for t in chosen if t not in held and w.get(t, 0.0) > 0]
        if small:
            notes.append("Se quitaron por pesar menos de 0.5 %: " + ", ".join(sorted(small)) + ".")
        chosen, w, rets, overrides, gl, extra = held, o2["w"], o2["rets"], o2["overrides"], o2["gl"], o2["extra"]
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
                        unavailable={t: "sin datos al momento del corte" for t in cfg["tickers"] if t not in px_tr.columns})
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
