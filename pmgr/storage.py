"""Credenciales, Gist, guardado/carga automáticos del portafolio."""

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

from pmgr.config import (
    PORTFOLIO_DIR,
    _ANTHROPIC_KEY_FILE,
    _BANXICO_TOKEN_FILE,
    _now_mx,
    _today_mx,
    _txns_fingerprint,
)


# ─────────────────────────────────────────────────────────────
# PERSISTENCIA DE CREDENCIALES
# ─────────────────────────────────────────────────────────────

def _read_credential(filepath: str) -> str:
    """Lee una credencial de archivo local o de st.secrets."""
    try:
        if os.path.exists(filepath):
            with open(filepath, "r", encoding="utf-8") as f:
                val = f.read().strip()
            if val:
                return val
    except Exception:
        pass
    return ""


def _write_credential(filepath: str, value: str) -> None:
    try:
        with open(filepath, "w", encoding="utf-8") as f:
            f.write(value.strip())
    except Exception:
        pass


def _load_anthropic_key() -> str:
    # 1. st.secrets (Streamlit Cloud)
    try:
        k = st.secrets.get("ANTHROPIC_API_KEY", "")
        if k:
            return k
    except Exception:
        pass
    # 2. Archivo local
    return _read_credential(_ANTHROPIC_KEY_FILE)


def _load_banxico_token() -> str:
    try:
        k = st.secrets.get("BANXICO_TOKEN", "")
        if k:
            return k
    except Exception:
        pass
    return _read_credential(_BANXICO_TOKEN_FILE)


# ─────────────────────────────────────────────────────────────
# GITHUB GIST — PERSISTENCIA EN LA NUBE
# No requiere librerías extra: usa requests (ya en requirements).
# Guarda portafolios Y credenciales (Anthropic, Banxico) en un
# Gist privado. Al reiniciar la app, todo se restaura solo.
# ─────────────────────────────────────────────────────────────

_GITHUB_TOKEN_FILE  = os.path.join(PORTFOLIO_DIR, ".github_token")


_GITHUB_GIST_ID_FILE = os.path.join(PORTFOLIO_DIR, ".github_gist_id")


_GIST_PF_PREFIX     = "pf_"          # portafolios: pf_NombrePortafolio.json


_GIST_CREDS_FILE    = "credentials.json"  # tokens: anthropic_key, banxico_token


def _load_github_token() -> str:
    try:
        k = st.secrets.get("GITHUB_TOKEN", "")
        if k:
            return k
    except Exception:
        pass
    return _read_credential(_GITHUB_TOKEN_FILE)


def _load_gist_id() -> str:
    try:
        k = st.secrets.get("GITHUB_GIST_ID", "")
        if k:
            return k
    except Exception:
        pass
    return _read_credential(_GITHUB_GIST_ID_FILE)


def _gist_headers() -> dict:
    return {
        "Authorization": f"Bearer {_load_github_token()}",
        "Accept": "application/vnd.github+json",
        "X-GitHub-Api-Version": "2022-11-28",
    }


def _gist_create() -> str:
    """Crea un Gist privado nuevo y devuelve su ID."""
    try:
        r = requests.post(
            "https://api.github.com/gists",
            headers=_gist_headers(),
            json={
                "description": "Portfolio Manager — datos persistentes",
                "public": False,
                "files": {"README.md": {"content": "Creado automáticamente por Portfolio Manager."}},
            },
            timeout=15,
        )
        if r.status_code == 201:
            gid = r.json().get("id", "")
            _write_credential(_GITHUB_GIST_ID_FILE, gid)
            return gid
    except Exception:
        pass
    return ""


def _gist_find_existing() -> str:
    """
    Busca en los Gists del usuario uno con descripción de Portfolio Manager.
    Útil al reiniciar cuando se pierde el GIST_ID del filesystem efímero.
    Devuelve el ID si lo encuentra, o "" si no hay ninguno.
    """
    if not _load_github_token():
        return ""
    try:
        page = 1
        while page <= 5:  # máximo 5 páginas = 500 gists
            r = requests.get(
                "https://api.github.com/gists",
                headers=_gist_headers(),
                params={"per_page": 100, "page": page},
                timeout=15,
            )
            if r.status_code != 200:
                break
            items = r.json()
            if not items:
                break
            for gist in items:
                desc = gist.get("description", "")
                if "Portfolio Manager" in desc:
                    gid = gist["id"]
                    _write_credential(_GITHUB_GIST_ID_FILE, gid)
                    return gid
            if len(items) < 100:
                break
            page += 1
    except Exception:
        pass
    return ""


def _gist_get_files() -> dict:
    """Devuelve el dict de archivos del Gist o {} si falla (caché 60 s)."""
    gid = _load_gist_id()
    if not gid:
        return {}
    return _gist_get_files_cached(gid, str(hash(_load_github_token())))


@st.cache_data(ttl=60, show_spinner=False)
def _gist_get_files_cached(gid: str, _token_key: str) -> dict:
    try:
        r = requests.get(
            f"https://api.github.com/gists/{gid}",
            headers=_gist_headers(),
            timeout=10,
        )
        if r.status_code == 200:
            return r.json().get("files", {})
    except Exception:
        pass
    return {}


def _gist_patch(files_patch: dict) -> bool:
    """
    Actualiza archivos en el Gist.
    files_patch = {"nombre.json": {"content": "..."}}
    Para borrar: {"nombre.json": None}
    """
    gid = _load_gist_id()
    if not gid or not _load_github_token():
        return False
    try:
        r = requests.patch(
            f"https://api.github.com/gists/{gid}",
            headers=_gist_headers(),
            json={"files": files_patch},
            timeout=15,
        )
        if r.status_code == 200:
            _gist_get_files_cached.clear()
        return r.status_code == 200
    except Exception:
        return False


def _gist_save_portfolio(name: str, data: dict) -> bool:
    """Guarda un portafolio en el Gist."""
    content = json.dumps(data, indent=2, default=str)
    return _gist_patch({f"{_GIST_PF_PREFIX}{name}.json": {"content": content}})


def _gist_delete_portfolio(name: str) -> None:
    """Elimina un portafolio del Gist."""
    _gist_patch({f"{_GIST_PF_PREFIX}{name}.json": None})


def _gist_save_credentials() -> None:
    """
    Persiste en el Gist los tokens actuales (Anthropic, Banxico).
    Se llama automáticamente cuando el usuario guarda cualquier credencial.
    """
    if not _load_gist_id():
        return
    creds: dict = {}
    if ak := _load_anthropic_key():
        creds["anthropic_key"] = ak
    if bt := _load_banxico_token():
        creds["banxico_token"] = bt
    if creds:
        _gist_patch({_GIST_CREDS_FILE: {"content": json.dumps(creds)}})


def _gist_sync_once() -> None:
    """
    Al inicio de la sesión, restaura desde el Gist todo lo que
    no exista en el sistema de archivos local (efímero en Cloud).
    Solo se ejecuta UNA vez por sesión.
    """
    if st.session_state.get("_gist_synced"):
        return
    st.session_state["_gist_synced"] = True

    if not _load_github_token() or not _load_gist_id():
        return

    files = _gist_get_files()
    if not files:
        return

    synced = 0
    for fname, fdata in files.items():
        # ── Portafolios ──────────────────────────────────────
        if fname.startswith(_GIST_PF_PREFIX) and fname.endswith(".json") and fdata:
            pname = fname[len(_GIST_PF_PREFIX):-5]
            if _hidden_name(pname):
                continue
            path  = _portfolio_path(pname)
            if not os.path.exists(path):
                try:
                    data = json.loads(fdata.get("content", "{}"))
                    with open(path, "w", encoding="utf-8") as f:
                        json.dump(data, f, indent=2, default=str)
                    synced += 1
                except Exception:
                    pass

        # Nota: las API keys (Anthropic, Banxico) NO se guardan en el Gist
        # para evitar que GitHub las detecte y las bloquee.
        # Usar Streamlit Secrets para persistir esas credenciales.

    if synced:
        st.session_state["_gist_sync_count"] = synced


# ─────────────────────────────────────────────────────────────
# PERSISTENCIA (JSON)
# ─────────────────────────────────────────────────────────────

def _hidden_name(name) -> bool:
    """Un nombre que empieza con punto es un archivo interno (`.builder_prefs.json`, `.last_portfolio`…), nunca un portafolio: ni se lista, ni se
    carga, ni se guarda, ni se sincroniza con el Gist."""
    return str(name or "").strip().startswith(".")


def _portfolio_path(name: str) -> str:
    return os.path.join(PORTFOLIO_DIR, f"{name}.json")


def save_portfolio(name: str, transactions: list[dict], target_weights: dict, benchmark: str = "SPY") -> None:
    if st.session_state.get("private_mode") or _hidden_name(name):
        return                      # modo privado = solo lectura: nunca se escribe el portafolio
    data = {
        "name": name,
        "updated_at": datetime.now().isoformat(),
        "benchmark": benchmark,
        "target_weights": target_weights,
        "transactions": transactions,
        "thesis":   st.session_state.get("thesis", {}),
        "alerts":   st.session_state.get("alerts", []),
        "extra_benchmarks":  st.session_state.get("extra_benchmarks", []),
        "perf_custom_start": st.session_state.get("perf_custom_start"),
        "perf_use_custom":   st.session_state.get("perf_use_custom", False),
        "watchlist":         st.session_state.get("watchlist", []),
        "manual_splits":     st.session_state.get("manual_splits", []),
        "manual_profiles":   st.session_state.get("manual_profiles", {}),
        "reb_reminder":      st.session_state.get("reb_reminder"),
        # Cómo se construyó (moneda de optimización, límites por mercado, regla GBM, CETES): lo respeta Rebalanceo
        "build_settings":    st.session_state.get("build_settings"),
        "estimate_log":      st.session_state.get("estimate_log") or [],
    }
    # 1. Guardar localmente (siempre)
    with open(_portfolio_path(name), "w", encoding="utf-8") as f:
        json.dump(data, f, indent=2, default=str)
    # 2. Sincronizar al Gist (si está configurado)
    _gist_save_portfolio(name, data)


def save_built_portfolio(name: str, target_weights: dict, build_settings: dict, benchmark: str = "SPY",
                         estimate_log: list | None = None) -> bool:
    """Guarda un portafolio NUEVO nacido en Construir: sin transacciones, solo pesos objetivo y los ajustes con
    que se construyó. No toca la sesión ni los demás portafolios. False si el modo privado lo impide.
    (Quien llama decide antes si es seguro sobrescribir un nombre que ya existe.)"""
    if st.session_state.get("private_mode") or _hidden_name(name):
        return False
    data = {
        "name": name, "updated_at": datetime.now().isoformat(), "benchmark": benchmark,
        "target_weights": target_weights, "transactions": [],
        "thesis": {}, "alerts": [], "extra_benchmarks": [], "perf_custom_start": None,
        "perf_use_custom": False, "watchlist": [], "manual_splits": [], "manual_profiles": {},
        "reb_reminder": None, "build_settings": build_settings, "estimate_log": list(estimate_log or []),
    }
    with open(_portfolio_path(name), "w", encoding="utf-8") as f:
        json.dump(data, f, indent=2, default=str)
    _gist_save_portfolio(name, data)
    return True


def load_portfolio(name: str) -> dict | None:
    if _hidden_name(name):
        return None
    path = _portfolio_path(name)
    data = None
    if os.path.exists(path):
        with open(path, encoding="utf-8") as f:
            data = json.load(f)
    else:
        # Intentar desde el Gist (el archivo local se borró al reiniciar Cloud)
        files = _gist_get_files()
        fname = f"{_GIST_PF_PREFIX}{name}.json"
        if fname in files and files[fname]:
            try:
                data = json.loads(files[fname].get("content", "{}"))
                with open(path, "w", encoding="utf-8") as f:
                    json.dump(data, f, indent=2, default=str)
            except Exception:
                data = None
    if data is None:
        return None
    # Backward-compat: archivos viejos usaban "holdings" como posiciones agregadas
    if "transactions" not in data and "holdings" in data:
        migrated = []
        for h in data.get("holdings", []):
            migrated.append({
                "Ticker": h.get("Ticker", ""),
                "Type":   "BUY",
                "Shares": h.get("Shares", 0),
                "Price":  h.get("AvgCost", 0),
                "Date":   h.get("Date", str(_today_mx())),
                "Notes":  "Importado",
            })
        data["transactions"] = migrated
    return data


def list_portfolios() -> list[str]:
    # Sincronizar desde Gist una vez por sesión (restaura archivos tras reinicio)
    _gist_sync_once()
    return sorted(
        f[:-5]
        for f in os.listdir(PORTFOLIO_DIR)
        if f.endswith(".json") and not _hidden_name(f)
    )


def delete_portfolio(name: str) -> None:
    if _hidden_name(name):
        return                      # nunca se borran archivos internos (`.builder_prefs.json`…) como si fueran portafolios
    path = _portfolio_path(name)
    if os.path.exists(path):
        os.remove(path)
    # Eliminar también del Gist
    _gist_delete_portfolio(name)
    if _get_last_portfolio(local_only=True) == name:
        _write_credential(_LAST_PF_FILE, "")


# ── Guardado / carga automáticos ─────────────────────────────
_LAST_PF_FILE   = os.path.join(PORTFOLIO_DIR, ".last_portfolio")


_GIST_LAST_FILE = "last_portfolio.txt"


# ── Lo último que se usó en Construir (monto y ajustes principales) ─────────────────
# Un archivo chico aparte (no es parte de ningún portafolio): al volver a la app el monto, el perfil y los ajustes principales ya están.
# Mismo esquema que `.last_portfolio`: archivo local y, si hay Gist configurado, también ahí (la nube de Streamlit borra los archivos).
_BUILDER_PREFS_FILE = os.path.join(PORTFOLIO_DIR, ".builder_prefs.json")
_GIST_BUILDER_PREFS = "builder_prefs.json"


def load_builder_prefs() -> dict:
    """Lo último que se guardó de Construir, o {} (sin archivo, ilegible o en modo privado: nada se restaura)."""
    if st.session_state.get("private_mode"):
        return {}
    for raw in (_read_credential(_BUILDER_PREFS_FILE), None):
        if raw is None:
            f = _gist_get_files().get(_GIST_BUILDER_PREFS) or {}
            raw = f.get("content") or ""
        try:
            data = json.loads(raw) if raw else {}
            if isinstance(data, dict) and data:
                return data
        except Exception:
            continue
    return {}


def save_builder_prefs(prefs: dict) -> bool:
    """Guarda lo de Construir. Modo privado = solo lectura: no escribe nada. Nunca lanza error."""
    if st.session_state.get("private_mode"):
        return False
    try:
        txt = json.dumps(prefs, ensure_ascii=False, sort_keys=True)
    except Exception:
        return False
    _write_credential(_BUILDER_PREFS_FILE, txt)
    _gist_patch({_GIST_BUILDER_PREFS: {"content": txt}})
    return True


_PERSISTED_KEYS = ("transactions", "target_weights", "benchmark", "thesis", "alerts",
                   "extra_benchmarks", "perf_custom_start", "perf_use_custom", "watchlist",
                   "manual_splits", "manual_profiles", "reb_reminder", "build_settings", "estimate_log")


def _persisted_state() -> dict:
    return {k: st.session_state.get(k) for k in _PERSISTED_KEYS}


def _remember_last_portfolio(name: str) -> None:
    if not name or _get_last_portfolio(local_only=True) == name:
        return
    _write_credential(_LAST_PF_FILE, name)
    _gist_patch({_GIST_LAST_FILE: {"content": name}})


def _get_last_portfolio(local_only: bool = False) -> str:
    name = _read_credential(_LAST_PF_FILE)
    if name or local_only:
        return name
    f = _gist_get_files().get(_GIST_LAST_FILE) or {}
    return (f.get("content") or "").strip()


def apply_portfolio_data(data: dict, name: str) -> None:
    """Carga un portafolio guardado en la sesión (botón Cargar y auto-carga)."""
    st.session_state["portfolio_name"]   = data.get("name", name)
    st.session_state["pname_in"]         = data.get("name", name)
    st.session_state["benchmark"]        = data.get("benchmark", "SPY")
    st.session_state["transactions"]     = data.get("transactions", [])
    st.session_state["target_weights"]   = data.get("target_weights", {})
    st.session_state["thesis"]           = data.get("thesis", {})
    st.session_state["alerts"]           = data.get("alerts", [])
    st.session_state["extra_benchmarks"] = data.get("extra_benchmarks", [])
    st.session_state["perf_custom_start"]= data.get("perf_custom_start")
    st.session_state["perf_use_custom"]  = data.get("perf_use_custom", False)
    st.session_state["watchlist"]        = data.get("watchlist", [])
    st.session_state["manual_splits"]    = data.get("manual_splits", [])
    st.session_state["manual_profiles"]  = data.get("manual_profiles", {})
    st.session_state["reb_reminder"]     = data.get("reb_reminder")
    st.session_state["build_settings"]   = data.get("build_settings")
    st.session_state["estimate_log"]     = data.get("estimate_log") or []
    # Recién cargado = ya guardado: no re-escribir hasta que cambie algo
    st.session_state["_last_saved_fp"]   = _txns_fingerprint(_persisted_state())
    _remember_last_portfolio(st.session_state["portfolio_name"])


def autoload_last_portfolio() -> None:
    """Una vez por sesión: abre el último portafolio usado (URL → archivo → Gist → único)."""
    if st.session_state.get("_autoload_done"):
        return
    st.session_state["_autoload_done"] = True
    if st.session_state.get("transactions"):
        return
    saved = list_portfolios()
    candidates = []
    try:
        candidates.append(st.query_params.get("pf", ""))
    except Exception:
        pass
    candidates.append(_get_last_portfolio())
    if len(saved) == 1:
        candidates.append(saved[0])
    for name in candidates:
        if name and name in saved:
            data = load_portfolio(name)
            if data:
                apply_portfolio_data(data, name)
                return


def autosave_portfolio() -> None:
    """Guarda automáticamente si algo del portafolio cambió desde el último guardado."""
    name = st.session_state.get("portfolio_name", "")
    if not name or _hidden_name(name) or st.session_state.get("private_mode"):
        return
    fp = _txns_fingerprint(_persisted_state())
    if fp == st.session_state.get("_last_saved_fp"):
        return
    try:
        save_portfolio(name, st.session_state.get("transactions", []),
                       st.session_state.get("target_weights", {}),
                       st.session_state.get("benchmark", "SPY"))
        st.session_state["_last_saved_fp"] = fp
        st.session_state["_last_saved_at"] = _now_mx().strftime("%H:%M:%S")
        _remember_last_portfolio(name)
    except Exception as e:
        st.session_state["_autosave_error"] = str(e)
