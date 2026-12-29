"""Descarga de los datos de analistas y fundamentales para el rendimiento esperado (Yahoo vía yfinance).

Reglas aprendidas con el universo real (1,303 activos):
  · Yahoo te bloquea (429 «Too Many Requests») si pides cientos de fichas seguidas con muchos hilos: aquí se usan 3 hilos,
    una pausa corta entre peticiones y un freno: al primer bloqueo se deja de pedir y se dice cuáles faltaron.
  · Solo se descarga lo necesario (los activos elegidos y, si se usan las estimaciones para elegir, los candidatos).
  · Los ETF, fondos y cripto no tienen analistas ni crecimiento: no se les piden esos datos (daría 404).
  · Caché de 6 horas por activo, compartido entre sesiones; un fallo NUNCA se guarda en caché.
Reutiliza lo que ya hace Por Acción (`ticker.info`, el rendimiento por dividendo de `data._dividend_info`), pero sin sus
noticias ni historial de 1 año por activo, que multiplican las peticiones.
Sin Streamlit: se puede usar y probar desde un script."""

from __future__ import annotations

import threading
import time
from concurrent.futures import ThreadPoolExecutor

import pandas as pd

from pmgr import estimates

TTL_SECONDS = 6 * 3600
MAX_WORKERS = 3
PAUSE = 0.25
_CACHE: dict[str, tuple[float, dict]] = {}
_LOCK = threading.Lock()


class RateLimited(Exception):
    """Yahoo respondió «Too Many Requests»."""


def clear_cache() -> None:
    with _LOCK:
        _CACHE.clear()


def _is_rate_limit(e: Exception) -> bool:
    m = str(e).lower()
    return "too many requests" in m or "rate limit" in m or "429" in m


def _yf_ticker(t: str):
    import yfinance as yf
    return yf.Ticker(t)


def _fetch_one(t: str) -> dict:
    """Datos crudos de un activo. Lanza RateLimited o RuntimeError si Yahoo no entregó la ficha."""
    from pmgr.data import _dividend_info
    tk = _yf_ticker(t)
    try:
        info = tk.info or {}
    except Exception as e:
        if _is_rate_limit(e):
            raise RateLimited(str(e)) from e
        raise RuntimeError(f"Yahoo no entregó la ficha ({type(e).__name__}: {str(e)[:80]})") from e
    if len(info) < 6 or not (info.get("currentPrice") or info.get("regularMarketPrice") or info.get("previousClose")):
        raise RuntimeError("Yahoo devolvió una ficha vacía (activo sin datos o límite temporal)")
    dy, _ = _dividend_info(info)
    raw = estimates.raw_from_info(t, info, dy=dy if dy > 0 else 0.0)
    if estimates.is_equity(raw):
        # crecimiento esperado de utilidades (analistas): +1y = próximo año fiscal, 0y = año en curso
        try:
            ee = tk.earnings_estimate
            if ee is not None and len(ee):
                for per, gk in (("+1y", "eps_g1"), ("0y", "eps_g0")):
                    if per in ee.index:
                        g = estimates._num(ee.loc[per].get("growth"))
                        if g is not None:
                            raw[gk] = g
                            if per == "+1y":
                                raw["eps_n1"] = int(estimates._num(ee.loc[per].get("numberOfAnalysts")) or 0)
                if raw["eps_g1"] is None and raw["eps_g0"] is None:
                    raw["notes"].append("Yahoo no publica crecimiento esperado de utilidades de este activo")
        except Exception as e:
            if _is_rate_limit(e):
                raise RateLimited(str(e)) from e
            raw["notes"].append("no se pudo leer el crecimiento esperado de utilidades (Yahoo no respondió)")
        # utilidades reportadas por trimestre → P/E propio contra su historia
        try:
            ed = tk.get_earnings_dates(limit=16)
            if ed is not None and not ed.empty and "Reported EPS" in ed.columns:
                s = ed["Reported EPS"].dropna()
                raw["eps_q"] = {str(pd.Timestamp(k).date()): float(v) for k, v in s.items()}
        except Exception as e:
            if _is_rate_limit(e):
                raise RateLimited(str(e)) from e
    raw["asof"] = time.strftime("%Y-%m-%d")
    return raw


def _get(t: str, ttl: float, now: float) -> dict | None:
    with _LOCK:
        hit = _CACHE.get(t)
    if hit and now - hit[0] < ttl:
        return hit[1]
    return None


def fetch_inputs(tickers, ttl: float = TTL_SECONDS, workers: int = MAX_WORKERS, progress=None) -> dict:
    """{"data": {t: raw}, "failed": {t: motivo}, "rate_limited": bool, "from_cache": n}. Nunca lanza.
    Al primer bloqueo de Yahoo se dejan de pedir los que faltan (siguen sin caché para reintentar después)."""
    tickers = list(dict.fromkeys(str(t) for t in tickers))
    data: dict[str, dict] = {}
    failed: dict[str, str] = {}
    now = time.time()
    todo = []
    for t in tickers:
        c = _get(t, ttl, now)
        if c is not None:
            data[t] = c
        else:
            todo.append(t)
    n_cache = len(data)
    stop = threading.Event()
    done = [0]

    def work(t: str):
        if stop.is_set():
            return t, None, "Yahoo limitó las peticiones; no se pidió (reintenta en unos minutos)"
        time.sleep(PAUSE)
        for attempt in range(2):
            try:
                raw = _fetch_one(t)
                with _LOCK:
                    _CACHE[t] = (time.time(), raw)
                return t, raw, None
            except RateLimited:
                stop.set()
                return t, None, "Yahoo limitó las peticiones (demasiadas seguidas); reintenta en unos minutos"
            except Exception as e:
                if attempt == 1:
                    return t, None, str(e)[:120]
                time.sleep(1.0)
        return t, None, "sin respuesta"

    if todo:
        with ThreadPoolExecutor(max_workers=max(1, min(workers, len(todo)))) as ex:
            for t, raw, why in ex.map(work, todo):
                done[0] += 1
                if raw is not None:
                    data[t] = raw
                else:
                    failed[t] = why or "sin datos"
                if progress:
                    try:
                        progress(done[0], len(todo), f"Datos de analistas: {done[0]}/{len(todo)}")
                    except Exception:
                        pass
    return {"data": data, "failed": failed, "rate_limited": stop.is_set(), "from_cache": n_cache}
