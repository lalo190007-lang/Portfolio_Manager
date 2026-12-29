"""Catálogo del universo amplio: listas guardadas en el repositorio (pmgr/universe_data/), filtros, búsqueda y
descarga de precios por lotes.

Las listas las genera `tools/build_universe.py` y llevan su fecha: construir un portafolio NUNCA depende de una
página externa para saber qué hay en el universo. Este módulo no importa Streamlit al cargarse (lo usan las
pruebas y las herramientas); lo que necesita de Streamlit (caché) lo importa dentro de la función."""

from __future__ import annotations

import hashlib
import json
import math
import os
from functools import lru_cache

import pandas as pd

DATA_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "universe_data")

LIST_ORDER = ["base", "sp500", "nasdaq100", "sp400", "etfs", "adrs", "ipc", "bmv", "fibras"]

# Capitalización (USD): etiqueta → piso. De mayor a menor.
CAP_BUCKETS = [("Mega (≥ 200 mil M)", 2e11), ("Grande (10–200 mil M)", 1e10), ("Mediana (2–10 mil M)", 2e9),
               ("Pequeña (< 2 mil M)", 0.0)]
CAP_UNKNOWN = "Sin dato"
# Liquidez: volumen promedio diario en USD (últimos ~3 meses).
LIQ_STEPS = [("Cualquiera", 0.0), ("Media o mejor (≥ 5 M USD/día)", 5e6), ("Alta (≥ 50 M USD/día)", 5e7),
             ("Muy alta (≥ 500 M USD/día)", 5e8)]


@lru_cache(maxsize=1)
def load_catalog() -> dict:
    """{"date", "lists": {clave: {label, source, tickers}}, "meta": {ticker: {...}}, "no_data": [...]}.
    Si los archivos no existen devuelve un catálogo vacío (la página lo avisa y sigue con el universo base)."""
    try:
        with open(os.path.join(DATA_DIR, "lists.json"), encoding="utf-8") as f:
            L = json.load(f)
        with open(os.path.join(DATA_DIR, "meta.json"), encoding="utf-8") as f:
            M = json.load(f)
    except Exception:
        return {"date": None, "lists": {}, "meta": {}, "no_data": [], "fx": None}
    return {"date": L.get("date"), "lists": L.get("lists", {}), "meta": M.get("tickers", {}),
            "no_data": L.get("no_data", []), "fx": M.get("fx_usdmxn")}


def cap_bucket(mc) -> str:
    if mc is None or (isinstance(mc, float) and math.isnan(mc)) or not mc:
        return CAP_UNKNOWN
    for label, floor in CAP_BUCKETS:
        if mc >= floor:
            return label
    return CAP_BUCKETS[-1][0]


def profile_of(ticker: str) -> dict | None:
    """Perfil en el formato de `insights.sector_label/country_label` (sector EN de Yahoo, tipo, categoría)."""
    m = load_catalog()["meta"].get(ticker)
    if not m:
        return None
    return {"name": m.get("n"), "sector": m.get("s"), "industry": m.get("i"), "country": m.get("c"),
            "type": m.get("t"), "category": m.get("g") or m.get("cat")}


def labels_for(tickers, kind: str = "sector") -> dict:
    """{ticker: etiqueta en español} de sector o país, con las mismas funciones que usa el resto de la app."""
    from pmgr.insights import country_label, sector_label
    fn = sector_label if kind == "sector" else country_label
    out = {}
    for t in tickers:
        p = profile_of(t)
        lab = fn(p) if p else None
        if lab:
            out[t] = lab
    return out


def dividend_of(tickers) -> dict:
    """{ticker: rendimiento por dividendo de 12 m (fracción)} de lo que está en el catálogo."""
    meta = load_catalog()["meta"]
    return {t: float(meta[t].get("dy") or 0.0) for t in tickers if t in meta}


def catalog_frame(list_keys: list[str], market_override: dict[str, str] | None = None) -> pd.DataFrame:
    """Una fila por ticker de las listas elegidas, con su clasificación. `market_override` (el universo base
    original) manda sobre la clasificación automática, para que lo que ya tenías se comporte igual."""
    cat = load_catalog()
    meta, lists = cat["meta"], cat["lists"]
    member: dict[str, list[str]] = {}
    for k in list_keys:
        for t in lists.get(k, {}).get("tickers", []):
            member.setdefault(t, []).append(k)
    rows = []
    for t, ks in member.items():
        m = meta.get(t)
        if not m:
            continue
        p = profile_of(t)
        from pmgr.insights import country_label, sector_label
        rows.append({
            "Ticker": t, "Nombre": m.get("n") or t, "Mercado": (market_override or {}).get(t) or m.get("m") or "USA",
            "Tipo": "ETF" if m.get("t") == "ETF" else "Acción", "Sector": sector_label(p) or "Sin clasificar",
            "Industria": m.get("i") or "", "País": country_label(p) or "Sin dato",
            "Cap. (USD)": m.get("mc"), "Cap": cap_bucket(m.get("mc")), "Liquidez (USD/día)": m.get("adv") or 0.0,
            "Dividendo": m.get("dy") or 0.0, "Listas": ", ".join(cat["lists"][k]["label"].split(" (")[0] for k in ks)})
    cols = ["Ticker", "Nombre", "Mercado", "Tipo", "Sector", "Industria", "País", "Cap. (USD)", "Cap",
            "Liquidez (USD/día)", "Dividendo", "Listas"]
    df = pd.DataFrame(rows, columns=cols)
    return df.sort_values("Ticker").reset_index(drop=True)


def apply_filters(df: pd.DataFrame, sectors=None, industries=None, caps=None, min_adv: float = 0.0,
                  min_dy: float = 0.0, types=None) -> pd.DataFrame:
    """Filtra el catálogo. Los ETF no tienen capitalización de empresa: el filtro de capitalización solo aplica a
    acciones (un ETF no se descarta por no tener dato). Filtros vacíos = sin filtro."""
    out = df
    if types:
        out = out[out["Tipo"].isin(types)]
    if sectors:
        out = out[out["Sector"].isin(sectors)]
    if industries:
        out = out[out["Industria"].isin(industries)]
    if caps:
        out = out[(out["Tipo"] == "ETF") | out["Cap"].isin(caps)]
    if min_adv and min_adv > 0:
        out = out[out["Liquidez (USD/día)"] >= min_adv]
    if min_dy and min_dy > 0:
        out = out[out["Dividendo"] >= min_dy]
    return out


def search_catalog(query: str, limit: int = 40) -> pd.DataFrame:
    """Busca en TODO el catálogo (no solo las listas elegidas) por ticker o nombre."""
    q = (query or "").strip().lower()
    if not q:
        return pd.DataFrame()
    cat = load_catalog()
    hits = []
    for t, m in cat["meta"].items():
        tl, nm = t.lower(), (m.get("n") or "").lower()
        if tl == q:
            score = 0
        elif tl.startswith(q):
            score = 1
        elif q in tl:
            score = 2
        elif q in nm:
            score = 3
        else:
            continue
        hits.append((score, t))
    hits.sort()
    keys = [t for _, t in hits[:limit]]
    if not keys:
        return pd.DataFrame()
    allk = list(cat["lists"])
    df = catalog_frame(allk)
    return df[df["Ticker"].isin(keys)].set_index("Ticker").loc[[k for k in keys if k in set(df["Ticker"])]].reset_index()


def market_for(ticker: str, market_override: dict[str, str] | None = None, default: str | None = None) -> str:
    """Mercado de un ticker: universo base original → catálogo → por sufijo (.MX = México) → `default`/EE. UU."""
    if market_override and ticker in market_override:
        return market_override[ticker]
    m = load_catalog()["meta"].get(ticker)
    if m and m.get("m"):
        return m["m"]
    if default:
        return default
    return "Mexico" if ticker.upper().endswith(".MX") else "USA"


# ─────────────────────────────────────────────────────────────
# DESCARGA POR LOTES
# ─────────────────────────────────────────────────────────────

def _bucket_count(n: int, per: int = 80) -> int:
    """Número de lotes (potencia de 2) para ~`per` tickers cada uno: estable ante cambios pequeños del universo, así
    el caché de cada lote se reutiliza aunque agregues o quites unos cuantos tickers."""
    b = 1
    while n / b > per:
        b *= 2
    return b


def split_batches(tickers: list[str], per: int = 80) -> list[list[str]]:
    tks = sorted(set(tickers))
    nb = _bucket_count(len(tks), per)
    buckets: list[list[str]] = [[] for _ in range(nb)]
    for t in tks:
        buckets[int(hashlib.md5(t.encode()).hexdigest(), 16) % nb].append(t)
    return [b for b in buckets if b]


def _batch_cached():
    """Función con caché de Streamlit (6 h) para UN lote. Lanza si el lote no devuelve nada (para no cachear vacíos)."""
    import streamlit as st
    from pmgr.data import _download_history

    @st.cache_data(ttl=6 * 3600, show_spinner=False)
    def _one(chunk: tuple, start: str, end: str) -> pd.DataFrame:
        df, reason = _download_history(list(chunk), start, end)
        if df.empty:
            raise RuntimeError(reason or "sin datos")
        return df
    return _one


def batch_history(tickers: list[str], start: str, end: str, progress=None, per: int = 80
                  ) -> tuple[pd.DataFrame, dict[str, str]]:
    """Precios de cierre (nativos) por lotes, con caché por lote y avance. Si un lote falla, sigue con los demás.
    Devuelve (precios, {ticker_fallido: motivo}). `progress(hechos, total, texto)` es opcional."""
    one = _batch_cached()
    batches = split_batches(list(tickers), per)
    frames, failed = [], {}
    for k, chunk in enumerate(batches, 1):
        try:
            df = one(tuple(chunk), start, end)
            frames.append(df)
            for t in chunk:
                if t not in df.columns:
                    failed[t] = "sin datos en Yahoo"
        except Exception as e:
            for t in chunk:
                failed[t] = f"lote falló: {str(e)[:80]}"
        if progress:
            progress(k, len(batches), f"Descargando precios… lote {k} de {len(batches)}")
    if not frames:
        return pd.DataFrame(), failed
    out = pd.concat(frames, axis=1)
    out = out.loc[:, ~out.columns.duplicated()].sort_index()
    return out, failed
