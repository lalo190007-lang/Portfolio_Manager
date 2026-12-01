"""
╔══════════════════════════════════════════════════════════════╗
║          PORTFOLIO MANAGER  ·  Gestión & Rebalanceo          ║
║          Seguimiento · Comparación vs Benchmark              ║
╚══════════════════════════════════════════════════════════════╝

Uso: python -m streamlit run portfolio_manager.py
"""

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

warnings.filterwarnings("ignore")

# ─────────────────────────────────────────────────────────────
# CONFIGURACIÓN
# ─────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="Portfolio Manager",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="auto",   # abierta en computadora, cerrada en celular
)

PORTFOLIO_DIR = "pm_portfolios"
os.makedirs(PORTFOLIO_DIR, exist_ok=True)

_ANTHROPIC_KEY_FILE = os.path.join(PORTFOLIO_DIR, ".anthropic_key")
_BANXICO_TOKEN_FILE  = os.path.join(PORTFOLIO_DIR, ".banxico_token")

TRADING_DAYS = 252

# El servidor de Streamlit Cloud corre en UTC; el usuario vive en CDMX.
_MX_TZ = "America/Mexico_City"
_NY_TZ = "America/New_York"


def _now_mx() -> pd.Timestamp:
    return pd.Timestamp.now(tz=_MX_TZ)


def _today_mx() -> date:
    return _now_mx().date()


def _today_dt() -> datetime:
    """datetime naive con la hora actual de CDMX (para rangos de históricos)."""
    return _now_mx().tz_localize(None).to_pydatetime()

# ─────────────────────────────────────────────────────────────
# CALENDARIO NYSE — FERIADOS 2025-2027
# ─────────────────────────────────────────────────────────────
_NYSE_HOLIDAYS: dict[date, str] = {
    # 2025
    date(2025, 1, 1):  "Año Nuevo",
    date(2025, 1, 20): "Día de MLK Jr.",
    date(2025, 2, 17): "Día de los Presidentes",
    date(2025, 4, 18): "Viernes Santo",
    date(2025, 5, 26): "Memorial Day",
    date(2025, 6, 19): "Juneteenth",
    date(2025, 7, 4):  "Día de la Independencia",
    date(2025, 9, 1):  "Labor Day",
    date(2025, 11, 27):"Thanksgiving",
    date(2025, 12, 25):"Navidad",
    # 2026
    date(2026, 1, 1):  "Año Nuevo",
    date(2026, 1, 19): "Día de MLK Jr.",
    date(2026, 2, 16): "Día de los Presidentes",
    date(2026, 4, 3):  "Viernes Santo",
    date(2026, 5, 25): "Memorial Day",
    date(2026, 6, 19): "Juneteenth",
    date(2026, 7, 3):  "Día de la Independencia (obs.)",
    date(2026, 9, 7):  "Labor Day",
    date(2026, 11, 26):"Thanksgiving",
    date(2026, 12, 25):"Navidad",
    # 2027
    date(2027, 1, 1):  "Año Nuevo",
    date(2027, 1, 18): "Día de MLK Jr.",
    date(2027, 2, 15): "Día de los Presidentes",
    date(2027, 3, 26): "Viernes Santo",
    date(2027, 5, 31): "Memorial Day",
    date(2027, 6, 18): "Juneteenth (obs.)",
    date(2027, 7, 5):  "Día de la Independencia (obs.)",
    date(2027, 9, 6):  "Labor Day",
    date(2027, 11, 25):"Thanksgiving",
    date(2027, 12, 24):"Navidad (obs.)",
}
def _nth_weekday(year: int, month: int, weekday: int, n: int) -> date:
    """n-ésimo `weekday` (0=lun) del mes; n=-1 → el último."""
    if n > 0:
        d = date(year, month, 1)
        d += timedelta(days=(weekday - d.weekday()) % 7)
        return d + timedelta(weeks=n - 1)
    d = date(year, month + 1, 1) - timedelta(days=1) if month < 12 else date(year, 12, 31)
    return d - timedelta(days=(d.weekday() - weekday) % 7)


def _easter(year: int) -> date:
    a, b, c = year % 19, year // 100, year % 100
    d, e = b // 4, b % 4
    f = (b + 8) // 25
    g = (b - f + 1) // 3
    h = (19 * a + b - d - g + 15) % 30
    i, k = c // 4, c % 4
    l = (32 + 2 * e + 2 * i - h - k) % 7
    m = (a + 11 * h + 22 * l) // 451
    month = (h + l - 7 * m + 114) // 31
    day = ((h + l - 7 * m + 114) % 31) + 1
    return date(year, month, day)


def _observed(d: date) -> date:
    """Sábado → viernes previo, domingo → lunes siguiente (regla NYSE)."""
    if d.weekday() == 5:
        return d - timedelta(days=1)
    if d.weekday() == 6:
        return d + timedelta(days=1)
    return d


def _nyse_holidays_for_year(y: int) -> dict[date, str]:
    h = {}
    ny = date(y, 1, 1)
    if ny.weekday() != 5:          # Año Nuevo en sábado NO se recorre al 31-dic
        h[_observed(ny)] = "Año Nuevo" + (" (obs.)" if _observed(ny) != ny else "")
    h[_nth_weekday(y, 1, 0, 3)]  = "Día de MLK Jr."
    h[_nth_weekday(y, 2, 0, 3)]  = "Día de los Presidentes"
    h[_easter(y) - timedelta(days=2)] = "Viernes Santo"
    h[_nth_weekday(y, 5, 0, -1)] = "Memorial Day"
    for md, name in (((6, 19), "Juneteenth"), ((7, 4), "Día de la Independencia"),
                     ((12, 25), "Navidad")):
        d = date(y, *md)
        h[_observed(d)] = name + (" (obs.)" if _observed(d) != d else "")
    h[_nth_weekday(y, 9, 0, 1)]  = "Labor Day"
    h[_nth_weekday(y, 11, 3, 4)] = "Thanksgiving"
    return h


def _nyse_early_closes_for_year(y: int) -> dict[date, str]:
    """Sesiones que cierran a las 13:00 ET."""
    e = {}
    jul3, jul4 = date(y, 7, 3), date(y, 7, 4)
    if jul3.weekday() < 4 and jul4.weekday() < 5:          # 3-jul lun-jue y 4-jul entre semana
        e[jul3] = "Víspera de Independencia"
    e[_nth_weekday(y, 11, 3, 4) + timedelta(days=1)] = "Día después de Thanksgiving"
    dec24 = date(y, 12, 24)
    if dec24.weekday() < 4:                                  # lun-jue (vie = feriado obs.)
        e[dec24] = "Nochebuena"
    return e


_THIS_YEAR = pd.Timestamp.now(tz="America/New_York").year
# La lista escrita a mano (2025-2027) manda; años siguientes se calculan por regla.
for _y in range(2025, _THIS_YEAR + 4):
    for _d, _n in _nyse_holidays_for_year(_y).items():
        _NYSE_HOLIDAYS.setdefault(_d, _n)
_NYSE_HOLIDAY_DATES = frozenset(_NYSE_HOLIDAYS.keys())
_NYSE_EARLY_CLOSES: dict[date, str] = {}
for _y in range(2025, _THIS_YEAR + 4):
    _NYSE_EARLY_CLOSES.update(_nyse_early_closes_for_year(_y))

# Reuniones de política monetaria de la Fed (anuncio el 2º día, 14:00 ET).
# Fuente: calendario publicado por la Reserva Federal — actualizar cada año.
_FOMC_DATES: list[date] = [
    date(2026, 1, 28), date(2026, 3, 18), date(2026, 4, 29), date(2026, 6, 17),
    date(2026, 7, 29), date(2026, 9, 16), date(2026, 10, 28), date(2026, 12, 9),
]

_DIAS_ES  = ["lun", "mar", "mié", "jue", "vie", "sáb", "dom"]
_MESES_ES = ["ene", "feb", "mar", "abr", "may", "jun", "jul", "ago", "sep", "oct", "nov", "dic"]


def _fmt_dia(d) -> str:
    """date → 'vie 16 oct'."""
    return f"{_DIAS_ES[d.weekday()]} {d.day} {_MESES_ES[d.month - 1]}"


def _is_trading_date(d: date) -> bool:
    return d.weekday() < 5 and d not in _NYSE_HOLIDAY_DATES


def _session_times(d: date) -> tuple[pd.Timestamp, pd.Timestamp]:
    """Apertura y cierre (hora NY) de la sesión del día d."""
    base = pd.Timestamp(d).tz_localize(_NY_TZ)
    close_h = 13 if d in _NYSE_EARLY_CLOSES else 16
    return base + pd.Timedelta(hours=9, minutes=30), base + pd.Timedelta(hours=close_h)


def _get_market_status(now_et: pd.Timestamp | None = None) -> dict:
    """
    Estado del mercado NYSE.
    status: 'open' | 'pre' (4:00–9:30) | 'post' (cierre–20:00) | 'closed' (madrugada/noche)
            | 'holiday' | 'weekend'
    Además: hora de apertura/cierre, siguiente evento y última sesión con precios.
    """
    if now_et is None:
        now_et = pd.Timestamp.now(tz=_NY_TZ)
    today = now_et.date()
    is_trading = _is_trading_date(today)

    if today.weekday() >= 5:
        status, holiday_name = "weekend", "Fin de semana"
    elif not is_trading:
        status, holiday_name = "holiday", _NYSE_HOLIDAYS[today]
    else:
        holiday_name = None
        o, c = _session_times(today)
        pre_start  = o.normalize() + pd.Timedelta(hours=4)
        post_end   = o.normalize() + pd.Timedelta(hours=20)
        if now_et < pre_start:   status = "closed"
        elif now_et < o:         status = "pre"
        elif now_et < c:         status = "open"
        elif now_et < post_end:  status = "post"
        else:                    status = "closed"

    # Próxima sesión que todavía no abre
    d = today
    for _ in range(15):
        if _is_trading_date(d) and _session_times(d)[0] > now_et:
            break
        d += timedelta(days=1)
    next_open_dt = _session_times(d)[0]

    # Última sesión que ya abrió (de ahí vienen los precios "de hoy")
    d = today
    for _ in range(15):
        if _is_trading_date(d) and _session_times(d)[0] <= now_et:
            break
        d -= timedelta(days=1)
    last_session = d

    open_dt, close_dt = _session_times(today) if is_trading else (None, None)
    return {
        "status": status,
        "holiday_name": holiday_name,
        "is_trading_day": is_trading,
        "next_open": next_open_dt.date() if not is_trading else None,
        "next_open_dt": next_open_dt,
        "open_dt": open_dt,
        "close_dt": close_dt,
        "early_close": _NYSE_EARLY_CLOSES.get(today) if is_trading else None,
        "last_session": last_session,
        "now_et": now_et,
        "date": today,
    }


def price_day_label(mkt: dict | None = None) -> str:
    """Etiqueta honesta para el cambio diario: 'Hoy' solo si la sesión es la de hoy."""
    mkt = mkt or _get_market_status()
    if mkt["status"] == "open":
        return "Hoy"
    if mkt["last_session"] == mkt["date"]:
        return "Hoy (cierre)"
    return f"Últ. cierre ({_fmt_dia(mkt['last_session'])})"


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
# TASA LIBRE DE RIESGO — CETES 28D (BANXICO SIE API)
# ─────────────────────────────────────────────────────────────

@st.cache_data(ttl=3600, show_spinner=False)
def fetch_cetes_rate(token: str) -> tuple[float, str]:
    """
    Retorna (tasa_decimal, descripción) de CETES 28 días desde Banxico SIE.
    Serie SF43936 — tasa de rendimiento anual en porcentaje.
    Si falla, devuelve (0.09, 'fallback').
    """
    if not token:
        return 0.09, "fallback"
    try:
        url = "https://www.banxico.org.mx/SieAPIRest/service/v1/series/SF43936/datos/oportuno"
        resp = requests.get(
            url,
            headers={"Bmx-Token": token},
            timeout=10,
        )
        if resp.status_code == 200:
            data = resp.json()
            series = data.get("bmx", {}).get("series", [])
            if series:
                datos = series[0].get("datos", [])
                if datos:
                    last = datos[-1]
                    fecha = last.get("fecha", "")
                    valor = float(last.get("dato", "9").replace(",", "."))
                    return round(valor / 100, 6), fecha
    except Exception:
        pass
    return 0.09, "fallback"

@st.cache_data(ttl=21600, show_spinner=False)
def fetch_tbill_rate() -> tuple[float, str]:
    """T-Bill 13 semanas (^IRX, cotiza en %): tasa libre de riesgo en USD."""
    try:
        h = yf.Ticker("^IRX").history(period="1mo")["Close"].dropna()
        if not h.empty and 0 < float(h.iloc[-1]) < 20:
            return round(float(h.iloc[-1]) / 100, 6), str(h.index[-1].date())
    except Exception:
        pass
    return 0.04, "fallback"


# ─────────────────────────────────────────────────────────────
# ESTILOS CSS  (Aesthetic: terminal financiero refinado)
# ─────────────────────────────────────────────────────────────
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Fraunces:opsz,wght@9..144,400;9..144,500;9..144,600;9..144,700&family=Instrument+Sans:wght@400;500;600;700&family=IBM+Plex+Mono:wght@400;500;600&display=swap');

/* ══════════════════════════════════════════════════════════
   SISTEMA DE DISEÑO — "Tinta y papel"
   Fondo tinta cálido, texto hueso, líneas finas. El color se
   reserva para el significado: jade = gana, terracota = pierde,
   talavera = dato, maíz = acento / interacción.
   ══════════════════════════════════════════════════════════ */
:root {
    --bg:        #0c0e0d;
    --surface:   #101312;
    --card:      #141716;
    --card-hi:   #1c201e;
    --border:    rgba(236,232,223,0.09);
    --border-hi: rgba(236,232,223,0.22);
    --accent:    #e3b23c;
    --accent-ink:#1a1405;
    --green:     #3fbf8f;
    --red:       #e2674a;
    --blue:      #6f9bd8;
    --amber:     #e3b23c;
    --purple:    #b59cf0;
    --muted:     #8f8b82;
    --muted-2:   #4a4844;
    --text:      #f2efe8;
    --text-2:    #b4b0a6;
    --text-dim:  #6b6861;
    --serif:     'Fraunces', 'Iowan Old Style', Georgia, serif;
    --sans:      'Instrument Sans', -apple-system, 'Segoe UI', sans-serif;
    --mono:      'IBM Plex Mono', 'SFMono-Regular', Consolas, monospace;
    --radius-sm: 6px;
    --radius:    10px;
    --radius-lg: 14px;
    --shadow:    0 1px 0 rgba(236,232,223,0.03) inset, 0 10px 30px rgba(0,0,0,0.35);
}

/* ── Base ─────────────────────────────────────────────────── */
html, body, [class*="css"], .stApp, .stMarkdown, button, input, textarea, label {
    font-family: var(--sans);
    -webkit-font-smoothing: antialiased;
}
.stApp {
    color: var(--text);
    background:
        radial-gradient(1100px 520px at 88% -8%, rgba(227,178,60,0.055), transparent 62%),
        radial-gradient(900px 480px at -6% 4%, rgba(111,155,216,0.045), transparent 60%),
        var(--bg);
}
[data-testid="stHeader"] { background: transparent; }
[data-testid="stMainBlockContainer"], .block-container { padding-top: 2.2rem; max-width: 1380px; }
h1, h2, h3, h4 { font-family: var(--serif); font-weight: 500; letter-spacing: -0.01em; color: var(--text); }
h3 { font-size: 1.25rem; }
[data-testid="stCaptionContainer"], .stCaption { color: var(--muted) !important; }
a { color: var(--accent); }
code { font-family: var(--mono); color: var(--accent); background: rgba(227,178,60,0.08);
       border-radius: 4px; }
::selection { background: rgba(227,178,60,0.3); }

/* ── Cabecera de página (masthead editorial) ──────────────── */
.pm-masthead {
    display: flex; justify-content: space-between; align-items: flex-end; gap: 16px;
    flex-wrap: wrap; padding-bottom: 14px; margin-bottom: 16px;
    border-bottom: 1px solid var(--border-hi); position: relative;
}
.pm-masthead::after {
    content: ''; position: absolute; left: 0; bottom: -1px; width: 56px; height: 2px;
    background: var(--accent);
}
.pm-kicker {
    font-family: var(--mono); font-size: 0.64rem; font-weight: 500; letter-spacing: 0.22em;
    text-transform: uppercase; color: var(--accent); margin-bottom: 4px;
}
.pm-title {
    font-family: var(--serif); font-size: 2.35rem; font-weight: 500; line-height: 1;
    letter-spacing: -0.02em; color: var(--text); font-variation-settings: 'opsz' 144;
}
.pm-date {
    font-family: var(--mono); font-size: 0.7rem; letter-spacing: 0.08em; text-transform: uppercase;
    color: var(--muted); text-align: right; line-height: 1.6;
}
.pm-date b { color: var(--text-2); font-weight: 500; }
@media (max-width: 640px) {
    .pm-title { font-size: 1.9rem; }
    .pm-date { text-align: left; }
}

/* ── Sidebar ──────────────────────────────────────────────── */
[data-testid="stSidebar"] {
    background: var(--surface);
    border-right: 1px solid var(--border);
}
[data-testid="stSidebarNav"]::before {
    content: 'Portfolio Manager';
    display: block; padding: 2px 1.25rem 2px;
    font-family: var(--serif); font-size: 1.32rem; font-weight: 500; letter-spacing: -0.01em;
    color: var(--text); font-variation-settings: 'opsz' 144;
}
[data-testid="stSidebarNav"]::after {
    content: 'Cuaderno de inversión';
    display: block; padding: 0 1.25rem 14px; margin-bottom: 4px;
    font-family: var(--mono); font-size: 0.58rem; letter-spacing: 0.2em; text-transform: uppercase;
    color: var(--accent); order: -1;
}
[data-testid="stSidebarNav"] { display: flex; flex-direction: column; }
[data-testid="stSidebarNav"]::before { order: -2; }
[data-testid="stSidebarNav"] > * { order: 0; }
[data-testid="stNavSectionHeader"], [data-testid="stSidebarNavSeparator"] + div header {
    font-family: var(--mono) !important; font-size: 0.6rem !important; font-weight: 500 !important;
    letter-spacing: 0.2em !important; text-transform: uppercase !important; color: var(--text-dim) !important;
}
[data-testid="stSidebarNavLink"] {
    border-radius: var(--radius-sm) !important; border-left: 2px solid transparent;
    transition: background .15s ease, border-color .15s ease;
}
[data-testid="stSidebarNavLink"] span { font-size: 0.9rem; color: var(--text-2); }
[data-testid="stSidebarNavLink"]:hover { background: rgba(236,232,223,0.04) !important; }
[data-testid="stSidebarNavLink"][aria-current="page"] {
    background: rgba(227,178,60,0.09) !important; border-left-color: var(--accent);
}
[data-testid="stSidebarNavLink"][aria-current="page"] span { color: var(--text); font-weight: 600; }
[data-testid="stSidebar"] [data-testid="stMarkdownContainer"] p {
    font-size: 0.82rem; line-height: 1.65; color: var(--text-2);
}

/* ── Pestañas internas ────────────────────────────────────── */
.stTabs [data-baseweb="tab-list"] {
    background: transparent; border-bottom: 1px solid var(--border);
    gap: 4px; margin-bottom: 22px; padding: 0;
}
.stTabs [data-baseweb="tab"] {
    border-radius: 0; padding: 8px 14px; background: transparent; border: none;
    color: var(--muted); font-weight: 500; font-size: 0.86rem;
}
.stTabs [aria-selected="true"] { color: var(--text) !important; font-weight: 600 !important; }
.stTabs [data-baseweb="tab-highlight"] { background: var(--accent) !important; height: 2px; }
.stTabs [data-baseweb="tab-border"] { display: none; }

/* ── Tarjetas KPI ─────────────────────────────────────────── */
.pm-card {
    background: var(--card);
    border: 1px solid var(--border);
    border-radius: var(--radius);
    padding: 16px 18px 15px; margin-bottom: 12px; min-width: 0;
    position: relative; overflow: hidden;
    transition: border-color .2s ease, transform .2s ease;
}
.pm-card::before {
    content: ''; position: absolute; left: 0; top: 0; bottom: 0; width: 2px;
    background: var(--border-hi);
}
.pm-card:hover { border-color: var(--border-hi); transform: translateY(-1px); }
.pm-card-label {
    font-family: var(--mono); font-size: 0.6rem; font-weight: 500; text-transform: uppercase;
    letter-spacing: 0.16em; color: var(--muted); margin-bottom: 9px;
}
.pm-card-value {
    /* Se adapta al ancho: en filas de 5-6 tarjetas el número no se parte en dos líneas */
    font-family: var(--serif); font-size: clamp(1.15rem, 1.75vw, 2.05rem); font-weight: 500;
    color: var(--text); letter-spacing: -0.02em; line-height: 1.08;
    font-variant-numeric: lining-nums tabular-nums; font-variation-settings: 'opsz' 96;
    white-space: nowrap; overflow: hidden; text-overflow: ellipsis;
}
.pm-card-sub { font-size: 0.74rem; color: var(--muted); margin-top: 7px; line-height: 1.35; }
.pm-card-green::before { background: var(--green); }
.pm-card-red::before   { background: var(--red); }
.pm-card-blue::before  { background: var(--blue); }
.pm-card-amber::before { background: var(--amber); }

/* ── Badges ───────────────────────────────────────────────── */
.badge-pos, .badge-neg, .badge-neu {
    border-radius: 4px; padding: 2px 8px; font-size: 0.78rem; font-weight: 600;
    font-family: var(--mono);
}
.badge-pos { color: var(--green); background: rgba(63,191,143,0.12); border: 1px solid rgba(63,191,143,0.25); }
.badge-neg { color: var(--red);   background: rgba(226,103,74,0.12); border: 1px solid rgba(226,103,74,0.25); }
.badge-neu { color: var(--amber); background: rgba(227,178,60,0.10); border: 1px solid rgba(227,178,60,0.22); }

/* ── Encabezado de sección ────────────────────────────────── */
.section-label {
    display: flex; align-items: center; gap: 12px;
    font-family: var(--mono); font-size: 0.66rem; font-weight: 500;
    text-transform: uppercase; letter-spacing: 0.2em; color: var(--text-2);
    margin: 34px 0 16px;
}
.section-label::before {
    content: ''; width: 7px; height: 7px; background: var(--accent); flex-shrink: 0;
    transform: rotate(45deg);
}
.section-label::after {
    content: ''; flex: 1; height: 1px; background: var(--border);
}

/* ── Filas de operaciones ─────────────────────────────────── */
.trade-buy  { color: var(--green); font-weight: 600; font-family: var(--mono); }
.trade-sell { color: var(--red);   font-weight: 600; font-family: var(--mono); }
.trade-hold { color: var(--muted); font-family: var(--mono); }

/* ── Botones ──────────────────────────────────────────────── */
.stButton > button, .stDownloadButton > button, .stFormSubmitButton > button,
[data-testid="stPopover"] button, [data-testid^="stBaseButton"] {
    border-radius: var(--radius-sm) !important;
    font-family: var(--sans) !important; font-weight: 600 !important; font-size: 0.85rem !important;
    letter-spacing: 0.005em !important;
    transition: background .15s ease, border-color .15s ease, color .15s ease, transform .15s ease !important;
}
.stButton > button[kind="primary"], .stFormSubmitButton > button[kind="primary"],
[data-testid="stBaseButton-primary"], [data-testid="stBaseButton-primaryFormSubmit"] {
    background: var(--accent) !important; color: var(--accent-ink) !important;
    border: 1px solid var(--accent) !important; box-shadow: none !important;
}
.stButton > button[kind="primary"]:hover, [data-testid="stBaseButton-primary"]:hover,
[data-testid="stBaseButton-primaryFormSubmit"]:hover {
    background: #f0c458 !important; border-color: #f0c458 !important; transform: translateY(-1px);
}
.stButton > button[kind="primary"] p, [data-testid="stBaseButton-primary"] p { color: var(--accent-ink) !important; }
.stButton > button:not([kind="primary"]), .stDownloadButton > button,
[data-testid="stBaseButton-secondary"], [data-testid="stBaseButton-secondaryFormSubmit"],
[data-testid="stPopover"] button {
    background: transparent !important; border: 1px solid var(--border-hi) !important;
    color: var(--text-2) !important;
}
.stButton > button:not([kind="primary"]):hover, .stDownloadButton > button:hover,
[data-testid="stBaseButton-secondary"]:hover, [data-testid="stPopover"] button:hover {
    background: rgba(236,232,223,0.05) !important; border-color: var(--accent) !important;
    color: var(--text) !important;
}
.stButton > button:disabled, [data-testid^="stBaseButton"]:disabled { opacity: 0.4 !important; }

/* ── Campos ───────────────────────────────────────────────── */
div[data-baseweb="input"] > div, div[data-baseweb="base-input"],
div[data-baseweb="select"] > div, div[data-baseweb="textarea"] {
    background: rgba(236,232,223,0.03) !important;
    border: 1px solid var(--border) !important;
    border-radius: var(--radius-sm) !important;
    color: var(--text) !important;
}
div[data-baseweb="input"] > div:focus-within, div[data-baseweb="select"] > div:focus-within,
div[data-baseweb="textarea"]:focus-within {
    border-color: var(--accent) !important; box-shadow: 0 0 0 3px rgba(227,178,60,0.12) !important;
}
[data-testid="stWidgetLabel"] p, .stRadio > label p, .stSelectbox label p {
    font-size: 0.78rem !important; color: var(--text-2) !important; font-weight: 500 !important;
}
[data-testid="stNumberInput"] input, [data-testid="stDateInput"] input { font-family: var(--mono) !important; }
[data-baseweb="tag"] {
    background: rgba(227,178,60,0.14) !important; border: 1px solid rgba(227,178,60,0.3) !important;
    border-radius: 4px !important;
}
[data-baseweb="tag"] span { color: var(--text) !important; font-family: var(--mono); font-size: 0.74rem; }

/* ── Contenedores nativos ─────────────────────────────────── */
[data-testid="stVerticalBlockBorderWrapper"] {
    border-radius: var(--radius) !important; border-color: var(--border) !important;
}
[data-testid="stExpander"] details {
    border: 1px solid var(--border) !important; border-radius: var(--radius) !important;
    background: rgba(236,232,223,0.015);
}
[data-testid="stExpander"] summary { font-weight: 500; color: var(--text-2); }
[data-testid="stExpander"] summary:hover { color: var(--text); }
[data-testid="stAlert"], .stAlert {
    border-radius: var(--radius) !important; border: 1px solid var(--border) !important;
}
[data-testid="stDataFrame"], [data-testid="stDataEditor"] {
    border-radius: var(--radius) !important; overflow: hidden !important;
    border: 1px solid var(--border) !important;
}
[data-testid="stPlotlyChart"] {
    background: var(--card) !important;
    border: 1px solid var(--border) !important;
    border-radius: var(--radius-lg) !important;
    overflow: hidden !important;
    transition: border-color 0.2s ease;
}
[data-testid="stPlotlyChart"]:hover { border-color: var(--border-hi) !important; }
.js-plotly-plot .plotly .bg { fill: transparent !important; }
[data-testid="stMetricValue"] {
    font-family: var(--serif) !important; font-size: 1.6rem !important; font-weight: 500 !important;
    font-variant-numeric: lining-nums tabular-nums;
}
[data-testid="stMetricLabel"] {
    font-family: var(--mono) !important; font-size: 0.62rem !important; color: var(--muted) !important;
    text-transform: uppercase !important; letter-spacing: 0.16em !important;
}
hr { border-color: var(--border) !important; }

/* ── Scrollbar ────────────────────────────────────────────── */
::-webkit-scrollbar { width: 6px; height: 6px; }
::-webkit-scrollbar-track { background: transparent; }
::-webkit-scrollbar-thumb { background: rgba(236,232,223,0.14); border-radius: 3px; }
::-webkit-scrollbar-thumb:hover { background: rgba(227,178,60,0.5); }

/* ── Punto "en vivo" ──────────────────────────────────────── */
@keyframes _lp { 0%,100%{opacity:1;transform:scale(1)} 50%{opacity:.35;transform:scale(.65)} }
.live-dot {
    width: 6px; height: 6px; border-radius: 50%;
    background: var(--green);
    display: inline-block; vertical-align: middle; margin-right: 7px;
    animation: _lp 2.4s ease-in-out infinite;
}
.glow-green, .glow-red, .glow-blue { text-shadow: none; }

/* ── Tarjetas de mercado ──────────────────────────────────── */
@keyframes _fi2 { from{opacity:0;transform:translateY(5px)} to{opacity:1;transform:none} }
.mp-card {
    transition: transform .2s ease, border-color .2s ease;
    animation: _fi2 .28s ease-out both;
}
.mp-card:hover { transform: translateY(-2px); }

.ticker-chip {
    display: inline-flex; align-items: center;
    background: rgba(111,155,216,.12); border: 1px solid rgba(111,155,216,.28);
    border-radius: 4px; padding: 2px 8px;
    font-family: var(--mono); font-size: .7rem; font-weight: 600;
    color: var(--blue); letter-spacing: .04em;
}

/* ── Tipografía de portada ────────────────────────────────── */
.hero-title {
    font-family: var(--serif); font-size: 2rem; font-weight: 500; letter-spacing: -0.02em;
    color: var(--text); line-height: 1; margin-bottom: 4px;
}
.hero-sub {
    font-size: 0.66rem; color: var(--muted); font-family: var(--mono);
    letter-spacing: 0.18em; text-transform: uppercase;
}
.pm-serif { font-family: var(--serif) !important; font-variant-numeric: lining-nums tabular-nums;
            font-variation-settings: 'opsz' 144; }
</style>
""", unsafe_allow_html=True)


# ─────────────────────────────────────────────────────────────
# CONSTANTES DE UNIVERSO
# ─────────────────────────────────────────────────────────────
@st.cache_data(ttl=86400, show_spinner=False)
def get_market_universe() -> list[str]:
    """
    Obtiene el universo completo: S&P 500 desde Wikipedia + activos base.
    Caché en disco por 24h — evita request a Wikipedia en cada arranque.
    """
    import json as _json, os as _os, time as _time
    _cache_file = _os.path.join(_os.path.dirname(_os.path.abspath(__file__)),
                                ".universe_cache.json")
    _ttl_sec    = 86400  # 24 horas

    # Leer caché local si existe y es reciente
    try:
        if _os.path.exists(_cache_file):
            with open(_cache_file, "r") as _f:
                _cached = _json.load(_f)
            if _time.time() - _cached.get("ts", 0) < _ttl_sec:
                return _cached["tickers"]
    except Exception:
        pass

    base_assets = [
        # Sector ETFs del S&P 500
        "XLK","XLF","XLV","XLY","XLI","XLE","XLU","XLRE","XLB","XLC","XLP",
        "SPY","QQQ","IWM","DIA","GLD","SLV","TLT","VXX",
        # Commodities ETFs (físicos y de futuros)
        "PSLV","PHYS","SGOL","IAU",        # oro/plata físicos Sprott/iShares
        "USO","UCO","DBO",                  # petróleo
        "DBC","PDBC","GSG",                 # commodities diversificados
        "COPX","CPER","JJC",                # cobre
        "WEAT","CORN","SOYB",               # agrícolas
        "BTC-USD","ETH-USD","SOL-USD",
        "AAPL","MSFT","AMZN","GOOGL","GOOG","META","TSLA","NVDA",
        "AMD","INTC","NFLX","ADBE","CRM","ORCL","CSCO","ACN",
        "PLTR","SOFI","NU","COIN","HOOD","DKNG","ROKU", "KR",
        "JPM","BAC","WFC","C","GS","MS","V","MA","AXP",
        "JNJ","UNH","LLY","PFE","MRK","ABBV","TMO",
        "PG","KO","PEP","COST","WMT","TGT","HD","MCD",
        "XOM","CVX","COP","SLB","EOG","SHOP",
        "BA","CAT","GE","LMT","RTX","HON", "SPCX", "MU", "WDC", "CCL",
        "DIS","CMCSA","TMUS","VZ","T","SNDK","TTWO","INCY","FIX","ALL","ALB","CBOE", "STX" , "SHOP", "RCL", 
    ]
    try:
        url = "https://en.wikipedia.org/wiki/List_of_S%26P_500_companies"
        headers = {
            "User-Agent": (
                "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
                "AppleWebKit/537.36 (KHTML, like Gecko) "
                "Chrome/91.0.4472.124 Safari/537.36"
            )
        }
        resp = requests.get(url, headers=headers, timeout=10)
        resp.raise_for_status()
        sp500_df = pd.read_html(StringIO(resp.text))[0]
        sp500_tickers = [t.replace(".", "-") for t in sp500_df["Symbol"].tolist()]
        result = sorted(list(set(base_assets + sp500_tickers)))
        # Guardar en caché local
        try:
            with open(_cache_file, "w") as _f:
                _json.dump({"ts": _time.time(), "tickers": result}, _f)
        except Exception:
            pass
        return result
    except Exception:
        result = sorted(list(set(base_assets)))
        try:
            with open(_cache_file, "w") as _f:
                _json.dump({"ts": _time.time(), "tickers": result}, _f)
        except Exception:
            pass
        return result


UNIVERSE: list[str] = get_market_universe()


# ─────────────────────────────────────────────────────────────
# CAPA DE DATOS
# ─────────────────────────────────────────────────────────────

@st.cache_data(ttl=120, show_spinner=False)
def fetch_live_prices(tickers: list[str]) -> dict:
    """
    Precios en tiempo real.

    Descarga 5d de datos diarios y verifica la fecha del último bar:
    - Último bar = HOY  → price=hoy, prev_close=bar anterior (ayer)
    - Último bar = AYER → tenemos el prev_close; pide precio actual con fast_info
    - Último bar = HOY pero solo 1 bar → tenemos precio; pide prev_close con fast_info
    """
    prices: dict = {}
    if not tickers:
        return prices
    clean = [t for t in tickers if t and str(t).strip() not in ("", "nan")]
    if not clean:
        return prices

    # Si el mercado ya cerró (o aún no abrió), el último bar disponible es el
    # precio vigente — fast_info devolvería el mismo cierre (→ 0.00%).
    _mkt_now   = _get_market_status()
    today_date = _mkt_now["date"]
    _market_currently_open = _mkt_now["status"] == "open"

    close_df = pd.DataFrame()
    try:
        raw = yf.download(
            clean, period="5d", interval="1d",
            auto_adjust=True, prepost=False,
            progress=False, threads=True,
        )
        if not raw.empty:
            if isinstance(raw.columns, pd.MultiIndex):
                close_df = raw["Close"]
            elif len(clean) == 1:
                close_df = raw[["Close"]].rename(columns={"Close": clean[0]})
            else:
                close_df = raw
    except Exception:
        pass

    needs_today_price: list[str] = []   # tienen prev_close, les falta el precio de hoy
    needs_prev_close:  list[str] = []   # tienen precio de hoy, les falta prev_close
    needs_full:        list[str] = []   # no tienen nada del batch

    # Si hoy es feriado o fin de semana, el último bar disponible ya ES el precio correcto
    is_trading_day = _mkt_now["is_trading_day"]

    for t in clean:
        if close_df.empty or t not in close_df.columns:
            needs_full.append(t)
            continue

        vals = close_df[t].dropna()
        if vals.empty:
            needs_full.append(t)
            continue

        try:
            last_date = vals.index[-1].date()
        except Exception:
            last_date = None

        if last_date == today_date:
            if len(vals) >= 2:
                try:
                    gap = (vals.index[-1].date() - vals.index[-2].date()).days
                except Exception:
                    gap = 1
                if gap <= 3:
                    prices[t] = {
                        "price":      float(vals.iloc[-1]),
                        "prev_close": float(vals.iloc[-2]),
                    }
                else:
                    prices[t] = {"price": float(vals.iloc[-1]), "prev_close": 0.0}
                    needs_prev_close.append(t)
            else:
                prices[t] = {"price": float(vals.iloc[-1]), "prev_close": 0.0}
                needs_prev_close.append(t)
        else:
            if not is_trading_day:
                # Feriado o fin de semana: el último bar es el cierre del último día hábil
                # — usarlo como precio actual y el bar anterior como prev_close
                if len(vals) >= 2:
                    try:
                        gap = (vals.index[-1].date() - vals.index[-2].date()).days
                    except Exception:
                        gap = 1
                    if gap <= 3:
                        prices[t] = {
                            "price":      float(vals.iloc[-1]),
                            "prev_close": float(vals.iloc[-2]),
                        }
                    else:
                        prices[t] = {"price": float(vals.iloc[-1]), "prev_close": 0.0}
                        needs_prev_close.append(t)
                else:
                    prices[t] = {"price": float(vals.iloc[-1]), "prev_close": float(vals.iloc[-1])}
            elif _market_currently_open:
                # Mercado abierto ahora: el bar de hoy aún no llegó al batch diario
                prices[t] = {"price": 0.0, "prev_close": float(vals.iloc[-1])}
                needs_today_price.append(t)
            else:
                # Antes de apertura o después de cierre: el último bar es el precio vigente
                if len(vals) >= 2:
                    try:
                        gap = (vals.index[-1].date() - vals.index[-2].date()).days
                    except Exception:
                        gap = 1
                    prices[t] = {
                        "price":      float(vals.iloc[-1]),
                        "prev_close": float(vals.iloc[-2]) if gap <= 4 else float(vals.iloc[-1]),
                    }
                else:
                    prices[t] = {"price": float(vals.iloc[-1]), "prev_close": float(vals.iloc[-1])}

    # Pedir solo lo que falta con fast_info (llamadas individuales, no batch)
    for t in needs_today_price:
        try:
            lp = yf.Ticker(t).fast_info.last_price
            prices[t]["price"] = float(lp) if lp else prices[t]["prev_close"]
        except Exception:
            prices[t]["price"] = prices[t]["prev_close"]

    for t in needs_prev_close:
        try:
            pc = yf.Ticker(t).fast_info.previous_close
            prices[t]["prev_close"] = float(pc) if pc else prices[t]["price"]
        except Exception:
            prices[t]["prev_close"] = prices[t]["price"]

    for t in needs_full:
        try:
            fi = yf.Ticker(t).fast_info
            prices[t] = {
                "price":      float(fi.last_price     or 0),
                "prev_close": float(fi.previous_close or 0),
            }
        except Exception:
            prices[t] = {"price": 0.0, "prev_close": 0.0}

    return prices


@st.cache_data(ttl=60, show_spinner=False)
def fetch_pulse_data(tickers: list[str]) -> dict:
    """
    Datos en tiempo real para las tarjetas Market Pulse.

    Fuente de verdad:
      prev_close      — último cierre diario (sin pre/post market)
      day_open        — primer bar de la sesión regular de hoy (prepost=False)
      price           — fast_info.last_price (tick más reciente)
      change_vs_prev  — (price - prev_close) / prev_close  → +9.64% como Yahoo
      change_vs_open  — (price - day_open)   / day_open    → movimiento intradiario

    Clave: prepost=False en todos los downloads para excluir pre/after market.
    """
    if not tickers:
        return {}

    result = {}

    # ── 1. Intraday sesión regular hoy (1m, sin pre/post) ─────
    # prepost=False es crítico: excluye las barras antes de 9:30am
    # que distorsionan el "open" y el sparkline
    try:
        intra_raw = yf.download(
            tickers, period="1d", interval="1m",
            auto_adjust=True, prepost=False,
            progress=False, threads=True,
        )
        if isinstance(intra_raw.columns, pd.MultiIndex):
            intra_close = intra_raw["Close"]
        else:
            intra_close = intra_raw[["Close"]].rename(
                columns={"Close": tickers[0]}) if len(tickers) == 1 else intra_raw
    except Exception:
        intra_close = pd.DataFrame()

    # ── 2. Histórico mensual → RSI / SMA20 / retorno 1S / prev_close de respaldo ──
    try:
        hist_1m = yf.download(
            tickers, period="1mo", interval="1d",
            auto_adjust=True, prepost=False,
            progress=False, threads=True,
        )
        if isinstance(hist_1m.columns, pd.MultiIndex):
            close_1m = hist_1m["Close"]
            vol_1m   = hist_1m["Volume"]
        else:
            close_1m = hist_1m[["Close"]].rename(
                columns={"Close": tickers[0]}) if len(tickers) == 1 else hist_1m
            vol_1m   = hist_1m[["Volume"]].rename(
                columns={"Volume": tickers[0]}) if len(tickers) == 1 else hist_1m
    except Exception:
        close_1m = pd.DataFrame()
        vol_1m   = pd.DataFrame()
    daily_close = close_1m

    # ── 4. Precios live via batch (reutiliza fetch_live_prices) ──
    live_prices = fetch_live_prices(tuple(sorted(tickers)))

    for t in tickers:
        # Precio y prev_close desde el batch ya cacheado
        price      = live_prices.get(t, {}).get("price",      0.0)
        prev_close = live_prices.get(t, {}).get("prev_close", 0.0)

        # Fallback: si el batch diario tiene mejor prev_close, usarlo
        if prev_close <= 0 and not daily_close.empty and t in daily_close.columns:
            dc = daily_close[t].dropna()
            if len(dc) >= 2:
                prev_close = float(dc.iloc[-2])

        # Apertura de hoy: primer bar de la sesión regular
        day_open = 0.0
        spark_p, spark_t = [], []
        if not intra_close.empty and t in intra_close.columns:
            s = intra_close[t].dropna()
            if not s.empty:
                day_open = float(s.iloc[0])       # primer bar = apertura oficial
                spark_p  = [round(float(v), 2) for v in s.values]
                spark_t  = [str(i.strftime("%H:%M")) for i in s.index]

        # Variaciones
        change_vs_prev = (price - prev_close) / prev_close if prev_close > 0 else 0.0
        change_vs_open = (price - day_open)   / day_open   if day_open   > 0 else 0.0

        # RSI / SMA20 / retorno semanal
        chg_1w = None
        rsi14  = None
        above_sma20 = None
        vol_ratio   = None

        if not close_1m.empty and t in close_1m.columns:
            cl = close_1m[t].dropna()
            if len(cl) >= 5:
                chg_1w = float(cl.iloc[-1] / cl.iloc[-5] - 1)
            if len(cl) >= 14:
                delta = cl.diff()
                gain  = delta.clip(lower=0).rolling(14).mean()
                loss  = (-delta.clip(upper=0)).rolling(14).mean()
                rs    = gain / loss.replace(0, np.nan)
                rsi_s = 100 - 100 / (1 + rs)
                v     = rsi_s.iloc[-1]
                rsi14 = float(v) if not (isinstance(v, float) and np.isnan(v)) else None
            if len(cl) >= 20:
                sma20       = cl.rolling(20).mean().iloc[-1]
                above_sma20 = bool(cl.iloc[-1] > sma20)

        if not vol_1m.empty and t in vol_1m.columns:
            vl = vol_1m[t].dropna()
            if len(vl) >= 5:
                avg_v     = vl.iloc[:-1].mean()
                vol_ratio = float(vl.iloc[-1] / avg_v) if avg_v > 0 else None

        result[t] = {
            "price":          price,
            "prev_close":     prev_close,
            "day_open":       day_open,
            "change_vs_prev": change_vs_prev,
            "change_vs_open": change_vs_open,
            "change_1d":      change_vs_prev,   # alias
            "change_1w":      chg_1w,
            "rsi14":          rsi14,
            "above_sma20":    above_sma20,
            "vol_ratio":      vol_ratio,
            "spark_prices":   spark_p,
            "spark_times":    spark_t,
        }

    return result


@st.cache_data(ttl=3600, show_spinner=False)
def fetch_range_data(tickers: tuple, period: str) -> pd.DataFrame:
    """
    Cierres diarios ajustados para el período solicitado.
    period: '1M' | '6M' | 'YTD' | '1A'
    Devuelve DataFrame con columnas = tickers, índice = fecha.
    """
    _map = {"1M": "1mo", "6M": "6mo", "YTD": "ytd", "1A": "1y"}
    yf_period = _map.get(period, "1mo")
    if not tickers:
        return pd.DataFrame()
    try:
        raw = yf.download(
            list(tickers), period=yf_period, interval="1d",
            auto_adjust=True, prepost=False, progress=False, threads=True,
        )
        if raw.empty:
            return pd.DataFrame()
        if isinstance(raw.columns, pd.MultiIndex):
            df = raw["Close"]
        else:
            df = raw[["Close"]].rename(columns={"Close": tickers[0]})
        df = df.dropna(how="all")
        # Aseguramos que el índice sea DatetimeIndex sin timezone
        if hasattr(df.index, "tz") and df.index.tz is not None:
            df.index = df.index.tz_localize(None)
        return df
    except Exception:
        return pd.DataFrame()


def _dividend_info(info: dict) -> tuple[float, float]:
    """
    (rendimiento como fracción, dividendo anual por acción).
    Se calcula dividendo/precio porque Yahoo cambió `dividendYield` de fracción
    a porcentaje (0.47 ahora significa 0.47%, no 47%).
    """
    price = float(info.get("currentPrice") or info.get("regularMarketPrice")
                  or info.get("previousClose") or 0)
    rate = info.get("dividendRate") or info.get("trailingAnnualDividendRate")
    if rate and price > 0:
        return float(rate) / price, float(rate)
    etf_yield = info.get("yield")            # ETFs: ya viene como fracción
    if etf_yield:
        return float(etf_yield), float(etf_yield) * price
    dy = info.get("dividendYield")
    if dy:
        return float(dy) / 100, float(dy) / 100 * price
    return 0.0, 0.0


@st.cache_data(ttl=7200, show_spinner=False)
def fetch_events_data(tickers: tuple) -> dict:
    """
    Obtiene earnings dates y datos de dividendos para cada ticker.
    Retorna dict: {ticker: {next_earnings, div_yield, annual_div, next_ex_date, last_div}}
    TTL = 2h (los eventos no cambian con frecuencia).
    """
    result = {}
    for t in tickers:
        entry = {"next_earnings": None, "div_yield": 0.0,
                 "annual_div": 0.0, "next_ex_date": None, "last_div": 0.0}
        try:
            tk = yf.Ticker(t)
            # ── Earnings date ──────────────────────────────────────
            try:
                cal = tk.calendar
                if cal is not None:
                    ed = None
                    if isinstance(cal, dict):
                        ed = cal.get("Earnings Date")
                        if hasattr(ed, "__iter__") and not isinstance(ed, str):
                            ed = list(ed)[0] if ed else None
                    elif hasattr(cal, "columns") and "Earnings Date" in cal.columns:
                        ed = cal["Earnings Date"].iloc[0] if not cal.empty else None
                    elif hasattr(cal, "index") and "Earnings Date" in cal.index:
                        val = cal.loc["Earnings Date"]
                        ed = val.iloc[0] if hasattr(val, "iloc") else val
                    if ed is not None:
                        entry["next_earnings"] = pd.Timestamp(ed)
            except Exception:
                pass
            # ── Dividend info ──────────────────────────────────────
            try:
                info = tk.info or {}
                entry["div_yield"], entry["annual_div"] = _dividend_info(info)
                entry["beta"] = info.get("beta")
                ex_ts = info.get("exDividendDate")
                if ex_ts:
                    entry["next_ex_date"] = datetime.fromtimestamp(int(ex_ts))
            except Exception:
                pass
            try:
                divs = tk.dividends
                if not divs.empty:
                    entry["last_div"] = float(divs.iloc[-1])
            except Exception:
                pass
        except Exception:
            pass
        result[t] = entry
    return result


class _HistoryUnavailable(Exception):
    """La descarga de históricos no devolvió datos (no se guarda en caché)."""


_HIST_FAILS: dict = {}     # (tickers, start, end) → (hora del fallo, motivo)
_HIST_STATUS: dict = {}    # último motivo de fallo, para mostrarlo en pantalla


def _closes_from_download(raw, tickers: list[str]) -> pd.DataFrame:
    if raw is None or raw.empty:
        return pd.DataFrame()
    if isinstance(raw.columns, pd.MultiIndex):
        df = raw["Close"].copy()
    else:
        df = raw[["Close"]].copy() if "Close" in raw.columns else raw.copy()
        if len(tickers) == 1:
            df.columns = [tickers[0]]
    df.index = pd.to_datetime(df.index).tz_localize(None)
    return df.dropna(how="all", axis=1).dropna(how="all")


def _yf_errors_dict() -> dict | None:
    """Diccionario interno donde yfinance anota los errores (no lanza excepción).
    En yfinance ≥1.x `yf.shared` ya no es atributo del paquete: se importa el submódulo."""
    try:
        import yfinance.shared as _sh
        e = getattr(_sh, "_ERRORS", None)
        return e if isinstance(e, dict) else None
    except Exception:
        return None


def _yf_error_summary() -> str:
    """Mensaje de error que yfinance guarda internamente (no lanza excepción)."""
    errs = dict(_yf_errors_dict() or {})
    if not errs:
        return ""
    msgs = list(dict.fromkeys(str(m)[:160] for m in errs.values()))
    return f"{len(errs)} ticker(s) sin respuesta — {msgs[0]}"


def _download_history(tickers: list[str], start: str, end: str) -> tuple[pd.DataFrame, str]:
    """
    Descarga cierres ajustados con reintentos: (1) lote, (2) lote sin hilos para
    lo que faltó, (3) uno por uno. Devuelve (precios, motivo si algo falló).
    """
    import time
    # yfinance trata `end` como exclusivo: sumar 1 día para incluir la fecha final
    end_incl = (pd.Timestamp(end) + pd.Timedelta(days=1)).strftime("%Y-%m-%d")
    if pd.Timestamp(start) >= pd.Timestamp(end_incl):
        return pd.DataFrame(), f"El rango de fechas está vacío ({start} → {end})."

    frames, reason = [], ""
    missing = list(tickers)
    for attempt, threads in enumerate((True, False)):
        if not missing:
            break
        if attempt:
            time.sleep(1.5)
        try:
            got = _closes_from_download(
                yf.download(missing, start=start, end=end_incl, auto_adjust=True,
                            progress=False, threads=threads), missing)
        except Exception as e:
            got, reason = pd.DataFrame(), f"{type(e).__name__}: {str(e)[:160]}"
        if not got.empty:
            frames.append(got)
            missing = [t for t in missing if t not in got.columns]
        else:
            reason = _yf_error_summary() or reason

    if missing and len(missing) <= 30:
        for t in list(missing):
            try:
                h = yf.Ticker(t).history(start=start, end=end_incl, auto_adjust=True)["Close"].dropna()
                if not h.empty:
                    h.index = pd.to_datetime(h.index).tz_localize(None).normalize()
                    frames.append(h.rename(t).to_frame())
                    missing.remove(t)
            except Exception as e:
                reason = reason or f"{type(e).__name__}: {str(e)[:160]}"

    if not frames:
        return pd.DataFrame(), (reason or _yf_error_summary()
                                or "Yahoo Finance no devolvió datos para ese rango.")
    df = pd.concat(frames, axis=1)
    df = df.loc[:, ~df.columns.duplicated()].sort_index()
    df = df[[t for t in tickers if t in df.columns]]
    return df.ffill().dropna(how="all"), ""


@st.cache_data(ttl=900, show_spinner=False)
def _fetch_history_cached(tickers: tuple, start: str, end: str) -> pd.DataFrame:
    df, reason = _download_history(list(tickers), start, end)
    if df.empty:
        # Lanzar para que st.cache_data NO guarde el resultado vacío 15 minutos
        raise _HistoryUnavailable(reason)
    return df


def fetch_history(tickers: list[str], start: str, end: str) -> pd.DataFrame:
    """
    Histórico de precios de cierre (ajustados). Tolera fallos temporales de Yahoo:
    no guarda en caché una descarga vacía, reintenta, y si aun así falla devuelve
    la última descarga buena de esta sesión. El motivo queda en _HIST_STATUS.
    """
    import time
    clean = list(dict.fromkeys(
        str(t).strip() for t in (tickers or [])
        if t and str(t).strip() and str(t).strip().upper() not in ("NAN", "NONE", CASH_TICKER)))
    if not clean:
        return pd.DataFrame()
    key = (tuple(clean), start, end)
    good_key = (tuple(clean), start)
    try:
        last_good = st.session_state.setdefault("_hist_last_good", {})
    except Exception:
        last_good = {}

    failed = _HIST_FAILS.get(key)
    if failed and time.time() - failed[0] < 45:        # no martillar a Yahoo en cada clic
        _HIST_STATUS.update(error=failed[1], stale=good_key in last_good)
        return last_good.get(good_key, pd.DataFrame())
    try:
        df = _fetch_history_cached(*key)
        _HIST_FAILS.pop(key, None)
        _HIST_STATUS.update(error="", stale=False)
        last_good[good_key] = df
        return df
    except Exception as e:
        reason = str(e) or type(e).__name__
        _HIST_FAILS[key] = (time.time(), reason)
        _HIST_STATUS.update(error=reason, stale=good_key in last_good)
        return last_good.get(good_key, pd.DataFrame())


def clear_history_cache() -> None:
    _fetch_history_cached.clear()
    _HIST_FAILS.clear()
    _HIST_STATUS.clear()


@st.cache_data(ttl=300, show_spinner=False)
def get_usd_mxn() -> float:
    try:
        p = yf.Ticker("USDMXN=X").fast_info.last_price
        return float(p) if p and p > 0 else 17.5
    except Exception:
        return 17.5


# ─────────────────────────────────────────────────────────────
# PERSISTENCIA (JSON)
# ─────────────────────────────────────────────────────────────

def _portfolio_path(name: str) -> str:
    return os.path.join(PORTFOLIO_DIR, f"{name}.json")


def save_portfolio(name: str, transactions: list[dict], target_weights: dict, benchmark: str = "SPY") -> None:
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
    }
    # 1. Guardar localmente (siempre)
    with open(_portfolio_path(name), "w", encoding="utf-8") as f:
        json.dump(data, f, indent=2, default=str)
    # 2. Sincronizar al Gist (si está configurado)
    _gist_save_portfolio(name, data)


def load_portfolio(name: str) -> dict | None:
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
        f.replace(".json", "")
        for f in os.listdir(PORTFOLIO_DIR)
        if f.endswith(".json")
    )


def delete_portfolio(name: str) -> None:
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
_PERSISTED_KEYS = ("transactions", "target_weights", "benchmark", "thesis", "alerts",
                   "extra_benchmarks", "perf_custom_start", "perf_use_custom", "watchlist",
                   "manual_splits")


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
    if not name:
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


# ─────────────────────────────────────────────────────────────
# MOTOR DE REBALANCEO  (la lógica correcta y transparente)
# ─────────────────────────────────────────────────────────────

def calculate_rebalance(
    holdings: pd.DataFrame,
    target_weights: dict,
    prices: dict,
    new_capital: float = 0.0,
    mode: str = "active",
    min_trade_usd: float = 5.0,
    commission_per_trade: float = 0.0,
    drift_threshold: float = 0.0,   # no operar si |drift| < este valor (ej. 0.02 = 2%)
) -> dict:
    """
    Calcula el rebalanceo. Retorna trades con razón por operación y detección de swaps.
    """
    result = {
        "ok": False, "error": None,
        "nav": 0.0, "total_capital": 0.0,
        "current_weights": {}, "target_weights": target_weights,
        "trades": [], "swap_pairs": [],
        "buys_total": 0.0, "sells_total": 0.0,
        "turnover": 0.0, "estimated_commissions": 0.0,
    }

    # ── 1. Valores actuales ───────────────────────────────────────────
    position_values: dict[str, float] = {}
    for _, row in holdings.iterrows():
        ticker = str(row.get("Ticker", "")).strip()
        shares = float(row.get("Shares", 0))
        price  = float(prices.get(ticker, {}).get("price", 0))
        if ticker and price > 0:
            position_values[ticker] = shares * price

    nav = sum(position_values.values())
    total_capital = nav + new_capital
    result["nav"] = nav
    result["total_capital"] = total_capital

    if total_capital <= 0:
        result["error"] = "Capital total es cero. Agrega posiciones o capital nuevo."
        return result

    # ── 2. Pesos actuales ─────────────────────────────────────────────
    current_weights = {t: v / nav for t, v in position_values.items()} if nav > 0 else {}
    result["current_weights"] = current_weights

    # ── 3. Validar y normalizar pesos objetivo ────────────────────────
    tw_sum = sum(target_weights.values())
    if abs(tw_sum - 1.0) > 0.02:
        result["error"] = f"Los pesos objetivo suman {tw_sum:.2%}, deben sumar 100%."
        return result
    target_weights = {t: w / tw_sum for t, w in target_weights.items()}

    # ── 4. Calcular deltas y acciones ─────────────────────────────────
    all_tickers = set(list(position_values.keys()) + list(target_weights.keys()))
    trades = []

    for ticker in sorted(all_tickers):
        current_val   = position_values.get(ticker, 0.0)
        curr_w        = current_weights.get(ticker, 0.0)
        target_weight = target_weights.get(ticker, 0.0)
        target_val    = target_weight * total_capital
        delta_val     = target_val - current_val
        drift         = target_weight - curr_w
        price         = float(prices.get(ticker, {}).get("price", 0))
        is_existing   = ticker in position_values

        # Modo pasivo: no vender
        if mode == "passive" and delta_val < 0:
            delta_val     = 0.0
            target_val    = current_val
            target_weight = current_val / total_capital if total_capital > 0 else 0

        # Umbral de drift: no operar si el drift es pequeño en posiciones existentes
        below_threshold = (drift_threshold > 0 and is_existing
                           and abs(drift) < drift_threshold and target_weight > 0.001)

        if below_threshold:
            action = "HOLD"
            delta_val = 0.0
        elif delta_val > min_trade_usd:
            action = "BUY"
        elif delta_val < -min_trade_usd:
            action = "SELL"
        else:
            action = "HOLD"

        # Razón por operación — explica la decisión
        if action == "BUY":
            if not is_existing:
                reason = f"Posición nueva · target {target_weight:.1%}"
            elif new_capital > 0 and delta_val <= new_capital * 1.05:
                reason = f"Subponderado {abs(drift):.1%} · {curr_w:.1%} → {target_weight:.1%} (capital nuevo)"
            else:
                reason = f"Subponderado {abs(drift):.1%} · {curr_w:.1%} → {target_weight:.1%}"
        elif action == "SELL":
            if target_weight < 0.005:
                reason = "Liquidar posición · target 0%"
            else:
                reason = f"Sobreponderado {abs(drift):.1%} · {curr_w:.1%} → {target_weight:.1%}"
        else:
            if below_threshold:
                reason = f"Drift {drift:+.1%} < umbral {drift_threshold:.1%} · sin cambio"
            elif abs(delta_val) < min_trade_usd:
                reason = f"Delta ${abs(delta_val):.0f} < mínimo ${min_trade_usd:.0f}"
            else:
                reason = f"En rango · drift {drift:+.1%}"

        shares_to_trade = delta_val / price if price > 0 else 0.0
        trades.append({
            "Ticker":        ticker,
            "Precio":        price,
            "Peso Actual":   curr_w,
            "Peso Objetivo": target_weight,
            "Drift":         drift,
            "Val. Actual":   current_val,
            "Val. Objetivo": target_val,
            "Delta USD":     delta_val,
            "Acciones":      shares_to_trade,
            "Acción":        action,
            "Razón":         reason,
        })

    # Modo pasivo: no hay ventas que financien, así que las compras no pueden
    # superar el capital nuevo → repartirlo proporcional a lo que falta en cada activo.
    if mode == "passive":
        buy_need = sum(t["Delta USD"] for t in trades if t["Acción"] == "BUY")
        if buy_need > new_capital + 0.01:
            scale = new_capital / buy_need if buy_need > 0 else 0.0
            for t in trades:
                if t["Acción"] != "BUY":
                    continue
                full = t["Delta USD"]
                t["Delta USD"] = full * scale
                t["Acciones"]  = t["Delta USD"] / t["Precio"] if t["Precio"] > 0 else 0.0
                if t["Delta USD"] < min_trade_usd:
                    t["Acción"] = "HOLD"
                    t["Razón"]  = (f"Sin capital suficiente · requería ${full:,.0f}"
                                   if new_capital > 0 else "Modo pasivo sin capital nuevo")
                    t["Delta USD"] = 0.0
                    t["Acciones"]  = 0.0
                else:
                    t["Razón"] += f" · {scale:.0%} de lo necesario (capital limitado)"

    # Ordenar: ventas → compras → holds (dentro de cada grupo, mayor monto primero)
    _order = {"SELL": 0, "BUY": 1, "HOLD": 2}
    trades.sort(key=lambda x: (_order.get(x["Acción"], 2), -abs(x["Delta USD"])))
    result["trades"] = trades

    # ── 5. Detectar pares de swap (venta financia compra) ────────────
    sells_list = [(t["Ticker"], abs(t["Delta USD"])) for t in trades if t["Acción"] == "SELL"]
    buys_list  = [(t["Ticker"], t["Delta USD"])       for t in trades if t["Acción"] == "BUY"]
    used_s, used_b = set(), set()
    swap_pairs = []
    for s_t, s_amt in sorted(sells_list, key=lambda x: -x[1]):
        if s_t in used_s: continue
        for b_t, b_amt in sorted(buys_list, key=lambda x: -x[1]):
            if b_t in used_b: continue
            if s_amt == 0 or b_amt == 0: continue
            match_ratio = min(s_amt, b_amt) / max(s_amt, b_amt)
            if match_ratio >= 0.30:
                swap_pairs.append({
                    "sell": s_t, "buy": b_t,
                    "sell_usd": s_amt, "buy_usd": b_amt,
                    "match": match_ratio,
                })
                used_s.add(s_t); used_b.add(b_t)
                break
    result["swap_pairs"] = swap_pairs

    # ── 6. Métricas ───────────────────────────────────────────────────
    buys_tot  = sum(t["Delta USD"]       for t in trades if t["Acción"] == "BUY")
    sells_tot = abs(sum(t["Delta USD"]   for t in trades if t["Acción"] == "SELL"))
    n_trades  = sum(1                    for t in trades if t["Acción"] != "HOLD")
    result["buys_total"]             = buys_tot
    result["sells_total"]            = sells_tot
    result["turnover"]               = sells_tot / nav if nav > 0 else 0.0
    result["estimated_commissions"]  = n_trades * commission_per_trade
    result["n_trades"]               = n_trades
    result["ok"] = True
    return result


# ─────────────────────────────────────────────────────────────
# MÉTRICAS DE PERFORMANCE
# ─────────────────────────────────────────────────────────────

def compute_performance_metrics(returns: pd.Series, rf_annual: float = 0.0) -> dict:
    """
    Calcula métricas de rendimiento de una serie de retornos diarios.

    Notas sobre anualización:
    - Con < 252 días de datos la anualización es indicativa, no confiable.
    - 'Retorno Período' es siempre el retorno real acumulado sin anualizar.
    - 'Retorno Anualizado' solo se presenta si hay ≥ 180 días de datos;
      de lo contrario se devuelve None para que la UI lo marque como
      estimado.
    """
    if returns.empty or len(returns) < 5:
        return {}

    n_days   = len(returns)
    rf_daily = rf_annual / TRADING_DAYS
    excess   = returns - rf_daily

    # ── Retorno real del período (sin anualizar) ──────────────────
    period_return = (1 + returns).prod() - 1

    # ── Anualización (solo si hay datos suficientes) ──────────────
    # Con < 180 días la anualización exagera enormemente cualquier
    # retorno positivo — se marca como estimado.
    if n_days >= TRADING_DAYS:
        # Período completo de ≥ 1 año → anualización fiable
        ann_return      = (1 + returns).prod() ** (TRADING_DAYS / n_days) - 1
        ann_return_est  = False
    else:
        # Período < 1 año → anualizar matemáticamente pero avisar
        ann_return      = (1 + returns).prod() ** (TRADING_DAYS / n_days) - 1
        ann_return_est  = True   # flag: "este dato es una proyección, no histórico"

    ann_vol = returns.std() * np.sqrt(TRADING_DAYS)

    # Sharpe — se calcula sobre retornos del período, no anualizado,
    # para evitar inflar el ratio cuando n_days es pequeño.
    # Usamos la versión estándar (anualizada) pero con el vol correcto.
    sharpe = (excess.mean() / returns.std() * np.sqrt(TRADING_DAYS)
              if returns.std() > 0 else 0.0)

    # ── Drawdown ──────────────────────────────────────────────────
    cum    = (1 + returns).cumprod()
    peak   = cum.cummax()
    dd     = (cum - peak) / peak
    max_dd = dd.min()

    # ── Calmar — solo fiable con ≥ 1 año ─────────────────────────
    calmar = ann_return / abs(max_dd) if max_dd != 0 else 0.0

    # ── Sortino ───────────────────────────────────────────────────
    downside    = returns[returns < rf_daily]
    sortino_vol = downside.std() * np.sqrt(TRADING_DAYS) if len(downside) > 1 else ann_vol
    sortino     = (ann_return - rf_annual) / sortino_vol if sortino_vol > 0 else 0.0

    # ── Win rate, VaR, CVaR ───────────────────────────────────────
    win_rate = (returns > 0).mean()
    var_95   = returns.quantile(0.05)
    cvar_95  = returns[returns <= var_95].mean() if len(returns[returns <= var_95]) > 0 else var_95

    return {
        "Retorno Período":    period_return,    # siempre real, sin anualizar
        "Retorno Anualizado": ann_return,        # puede ser proyección si < 1 año
        "Retorno Anual Est":  ann_return_est,    # True = proyección (<1 año de datos)
        "N Días":             n_days,
        "Volatilidad Anual":  ann_vol,
        "Sharpe Ratio":       sharpe,
        "Sortino Ratio":      sortino,
        "Max Drawdown":       max_dd,
        "Calmar Ratio":       calmar,
        "Win Rate":           win_rate,
        "VaR 95%":            var_95,
        "CVaR 95%":           cvar_95,
    }


def build_portfolio_equity(holdings: pd.DataFrame, prices_df: pd.DataFrame) -> pd.Series:
    """Construye la curva de valor del portafolio a lo largo del tiempo.
    NOTA: usa posiciones actuales para TODO el historial — solo usar como fallback.
    """
    if prices_df.empty or holdings.empty:
        return pd.Series(dtype=float)

    equity = pd.Series(0.0, index=prices_df.index)
    for _, row in holdings.iterrows():
        ticker = str(row.get("Ticker", "")).strip()
        shares = float(row.get("Shares", 0))
        if ticker in prices_df.columns and shares > 0:
            equity = equity + prices_df[ticker] * shares

    return equity.dropna()


def _replay_portfolio(txns: pd.DataFrame, prices_df: pd.DataFrame) -> tuple[pd.Series, dict]:
    """
    Recorre los días hábiles de `prices_df` aplicando las transacciones en orden.
    Devuelve (NAV diario, flujos de capital por día hábil).

    · Una transacción con fecha no hábil (fin de semana/feriado) se aplica — y su
      flujo se registra — el siguiente día hábil, así el TWR no ve un salto falso.
    · ADJUSTMENT fija los títulos; su flujo se valora al cierre del día para que
      la corrección no aparezca como ganancia/pérdida.
    · DIVIDEND sale del NAV invertido como efectivo → flujo negativo (cuenta como retorno).
    """
    if txns.empty or prices_df.empty:
        return pd.Series(dtype=float), {}

    txns = _sort_txns(txns)
    positions: dict[str, float] = {}
    nav_dict: dict = {}
    cf: dict = {}
    ptr, n = 0, len(txns)
    cols = set(prices_df.columns)

    for day in prices_df.index:
        flow = 0.0
        touched = False
        while ptr < n and txns.at[ptr, "Date"] <= day:
            t  = str(txns.at[ptr, "Ticker"])
            sh = float(txns.at[ptr, "Shares"])
            px = float(txns.at[ptr, "Price"])
            tp = str(txns.at[ptr, "Type"]).upper()
            if tp == "BUY":
                positions[t] = positions.get(t, 0.0) + sh
                flow += sh * px
                touched = True
            elif tp == "SELL":
                sold = min(sh, positions.get(t, 0.0))
                positions[t] = positions.get(t, 0.0) - sold
                flow -= sold * px
                touched = True
            elif tp == "ADJUSTMENT":
                old = positions.get(t, 0.0)
                mkt = prices_df.at[day, t] if t in cols else float("nan")
                mkt = float(mkt) if pd.notna(mkt) and mkt > 0 else px
                positions[t] = sh
                flow += (sh - old) * mkt
                touched = True
            elif tp == "DIVIDEND":
                flow -= _txn_amount(sh, px)
            ptr += 1

        if flow:
            cf[day] = cf.get(day, 0.0) + flow

        if not positions:
            continue
        nav = 0.0
        for t, s in positions.items():
            if s < 1e-9 or t not in cols:
                continue
            p = prices_df.at[day, t]
            if pd.notna(p) and p > 0:
                nav += s * p
        # Registrar también NAV=0 tras liquidar todo, para no perder el flujo de esa venta
        if nav > 0 or touched or day in cf:
            nav_dict[day] = nav

    return pd.Series(nav_dict, dtype=float), cf


def build_portfolio_equity_from_transactions(
    txns: pd.DataFrame,
    prices_df: pd.DataFrame,
) -> pd.Series:
    """
    Curva de valor REAL del portafolio reconstruida desde el historial de
    transacciones: en cada día se usan los títulos que realmente se tenían.
    """
    nav, _ = _replay_portfolio(txns, prices_df)
    return nav[nav > 0]


def build_twr_series(txns: pd.DataFrame, prices_df: pd.DataFrame) -> pd.Series:
    """
    Time-Weighted Return (TWR) — retorno puro sin efecto de aportaciones.
    Los flujos ocurren al cierre del día (la posición nueva se valora al cierre):

        r(d)   = (NAV(d) − CF(d)) / NAV(d−1) − 1
        TWR(d) = TWR(d−1) × (1 + r(d))

    Serie base 100 que sube/baja solo por movimientos de precio.
    """
    nav_series, daily_cf = _replay_portfolio(txns, prices_df)
    if len(nav_series) < 2:
        return pd.Series(dtype=float)

    twr_values = [100.0]
    dates      = [nav_series.index[0]]
    for i in range(1, len(nav_series)):
        day      = nav_series.index[i]
        prev_nav = nav_series.iloc[i - 1]
        curr_nav = nav_series.iloc[i]
        cf       = daily_cf.get(day, 0.0)
        r = (curr_nav - cf) / prev_nav - 1.0 if prev_nav > 1.0 else 0.0
        r = max(-0.50, min(0.50, r))   # acotar errores de datos
        twr_values.append(twr_values[-1] * (1.0 + r))
        dates.append(day)

    return pd.Series(twr_values, index=dates)


# ─────────────────────────────────────────────────────────────
# ESTADO DE SESIÓN
# ─────────────────────────────────────────────────────────────

def init_state() -> None:
    defaults = {
        "portfolio_name": "",
        "transactions":   [],
        "target_weights": {},
        "benchmark":      "SPY",
        "rf_rate":        0.09,
        # thesis: {ticker: {thesis, target_price, exit_date, catalyst, added_date}}
        "thesis":         {},
        # alerts: [{type, ticker, condition, threshold, active}]
        "alerts":         [],
        # extra benchmarks for multi-benchmark comparison
        "extra_benchmarks": [],
        # custom performance start date (persisted per portfolio)
        "perf_custom_start": None,
        "perf_use_custom":   False,
        "watchlist":         [],
        # splits manuales (respaldo de yfinance): [{Ticker, Date, Factor}]
        "manual_splits":     [],
    }
    for k, v in defaults.items():
        if k not in st.session_state:
            st.session_state[k] = v

    # Auto-cargar credenciales persistidas
    if not st.session_state.get("anthropic_api_key"):
        loaded = _load_anthropic_key()
        if loaded:
            st.session_state["anthropic_api_key"] = loaded

    if not st.session_state.get("banxico_token"):
        loaded = _load_banxico_token()
        if loaded:
            st.session_state["banxico_token"] = loaded


TXN_TYPES = ["BUY", "SELL", "ADJUSTMENT", "DIVIDEND", "DEPOSIT", "WITHDRAW"]
TXN_LABELS = {
    "BUY": "Compra", "SELL": "Venta", "ADJUSTMENT": "Ajuste broker",
    "DIVIDEND": "Dividendo", "DEPOSIT": "Depósito", "WITHDRAW": "Retiro",
}
_CASH_TYPES = ("DIVIDEND", "DEPOSIT", "WITHDRAW")
CASH_TICKER = "CASH"


def _txn_amount(shares: float, price: float) -> float:
    """Monto de una transacción de efectivo: se guarda en Price con Shares=0."""
    return price if shares == 0 else shares * price


def _sort_txns(txns: pd.DataFrame) -> pd.DataFrame:
    """Orden cronológico estable: dentro del mismo día respeta el orden de captura."""
    df = txns.copy()
    df["Date"] = pd.to_datetime(df["Date"], errors="coerce").fillna(pd.Timestamp(_today_mx()))
    df["_ord"] = range(len(df))
    return df.sort_values(["Date", "_ord"], kind="stable").drop(columns="_ord").reset_index(drop=True)


def transactions_df() -> pd.DataFrame:
    """Retorna el log completo de transacciones como DataFrame."""
    txns = st.session_state.get("transactions", [])
    if not txns:
        return pd.DataFrame(columns=["Ticker","Type","Shares","Price","Date","Notes"])
    df = pd.DataFrame(txns)
    for col in ["Ticker","Type","Notes","Date"]:
        if col not in df.columns:
            df[col] = ""
    for col in ["Shares","Price"]:
        if col not in df.columns:
            df[col] = 0.0
    df["Shares"] = pd.to_numeric(df["Shares"], errors="coerce").fillna(0)
    df["Price"]  = pd.to_numeric(df["Price"],  errors="coerce").fillna(0)
    df["Ticker"] = df["Ticker"].astype(str).str.strip().str.upper()
    df["Type"]   = df["Type"].astype(str).str.upper()
    df["Notes"]  = df["Notes"].fillna("").astype(str)
    return df[df["Ticker"] != ""].reset_index(drop=True)


# ─────────────────────────────────────────────────────────────
# STOCK SPLITS — se ajustan AL CALCULAR; el log guardado nunca se modifica
# ─────────────────────────────────────────────────────────────
# Factor = títulos nuevos por cada título viejo (yfinance): 8.0 = split 8:1,
# 0.1 = split inverso 1:10. Una transacción ANTERIOR a la fecha del split
# (ex-date) se convierte a unidades post-split: títulos × factor, precio ÷ factor.
# El monto (títulos × precio) no cambia, así que costo promedio, P&L y flujos
# de efectivo quedan idénticos; solo cambian las unidades. Una transacción de
# la fecha del split en adelante ya está en unidades post-split y no se toca.
_SPLIT_TYPES    = ("BUY", "SELL", "ADJUSTMENT")
_SPLIT_DUP_DAYS = 5          # mismo factor a ≤5 días entre yfinance y manual = duplicado
_SPLIT_TTL      = 24 * 3600


class _SplitsUnavailable(Exception):
    """Ningún ticker devolvió datos de splits: no se cachea (pudo ser un bloqueo temporal)."""


def _yf_splits_raw(ticker: str) -> list | None:
    """[(date, factor)] de yfinance; [] si no tiene splits; None si la descarga falló.
    Sin llamadas a streamlit: se ejecuta en hilos."""
    errs = _yf_errors_dict()
    try:
        if errs is not None:
            errs.pop(ticker, None)
        s = yf.Ticker(ticker).splits
        if errs is not None and ticker in errs:
            return None
    except Exception:
        return None
    out = []
    try:
        for idx, val in (s.items() if s is not None else []):
            f = float(val)
            if not np.isfinite(f) or f <= 0 or abs(f - 1.0) < 1e-12:
                continue
            out.append((pd.Timestamp(idx).date(), f))   # fecha local de la bolsa = ex-date
    except Exception:
        return None
    return out


@st.cache_data(ttl=_SPLIT_TTL, show_spinner=False)
def _fetch_splits_batch(tickers: tuple) -> dict:
    """{ticker: [(date, factor)] | None}, en paralelo y cacheado 24 h."""
    from concurrent.futures import ThreadPoolExecutor
    res: dict = {}
    if tickers:
        with ThreadPoolExecutor(max_workers=min(8, len(tickers))) as ex:
            for t, r in zip(tickers, ex.map(_yf_splits_raw, tickers)):
                res[t] = r
        if all(v is None for v in res.values()):
            raise _SplitsUnavailable("yfinance no devolvió splits para ningún ticker")
    return res


def _merge_splits(auto: list, manual: list) -> list:
    """Une los splits de yfinance con los manuales SIN duplicar.
    · misma fecha → gana el manual (es una corrección deliberada; factor 1 lo desactiva)
    · otra fecha ≤5 días pero mismo factor → es el mismo split: se queda el de yfinance
    Devuelve [(date, factor, fuente)] ordenado por fecha, sin los factor = 1."""
    merged = {d: (f, "yfinance") for d, f in auto}
    for d, f in manual:
        if d in merged:
            merged[d] = (f, "manual")
        elif any(src == "yfinance" and abs((k - d).days) <= _SPLIT_DUP_DAYS
                 and abs(v / f - 1.0) < 1e-6 for k, (v, src) in merged.items()):
            continue
        else:
            merged[d] = (f, "manual")
    return sorted((d, f, src) for d, (f, src) in merged.items() if abs(f - 1.0) > 1e-12)


def _manual_splits_by_ticker() -> dict:
    out: dict = {}
    for r in st.session_state.get("manual_splits") or []:
        try:
            t = str(r.get("Ticker", "")).strip().upper()
            d = pd.to_datetime(r.get("Date"), errors="coerce")
            f = float(r.get("Factor"))
            if t and pd.notna(d) and np.isfinite(f) and f > 0:
                out.setdefault(t, []).append((d.date(), f))
        except Exception:
            continue
    return out


def get_splits(tickers) -> dict:
    """{ticker: [(date, factor, fuente)]} combinando yfinance (caché 24 h) y la tabla manual.
    Nunca lanza: si yfinance falla se usa solo lo manual y se anota en _splits_unavailable."""
    import time
    tks = tuple(sorted({str(t).strip().upper() for t in tickers
                        if str(t).strip() and str(t).strip().upper() != CASH_TICKER}))
    manual = _manual_splits_by_ticker()
    auto: dict = {}
    if tks:
        ss = st.session_state
        if time.time() - ss.get("_splits_fail_ts", 0.0) < 300:      # enfriamiento tras un fallo total
            auto = dict(ss.get("_splits_last_good", {}))
        else:
            try:
                auto = _fetch_splits_batch(tks)
                ss["_splits_last_good"] = auto
            except Exception:
                ss["_splits_fail_ts"] = time.time()
                auto = dict(ss.get("_splits_last_good", {}))
        st.session_state["_splits_unavailable"] = [t for t in tks if auto.get(t) is None]
    out = {}
    for t in set(tks) | set(manual):
        lst = _merge_splits(auto.get(t) or [], manual.get(t, []))
        if lst:
            out[t] = lst
    return out


def apply_split_adjustments(txns: pd.DataFrame, splits: dict) -> pd.DataFrame:
    """Copia de `txns` en unidades post-split. Idempotente: un DataFrame ya ajustado
    (marca attrs['split_adjusted']) se devuelve tal cual, así nunca se aplica dos veces."""
    if txns.attrs.get("split_adjusted"):
        return txns
    df = txns.copy()
    info: list = []
    if not df.empty and splits:
        dates = pd.to_datetime(df["Date"], errors="coerce").fillna(pd.Timestamp(_today_mx())).dt.normalize()
        factor = pd.Series(1.0, index=df.index)
        for t, lst in splits.items():
            m = (df["Ticker"] == t) & df["Type"].isin(_SPLIT_TYPES)
            if not m.any():
                continue
            for d, f, src in lst:
                hit = m & (dates < pd.Timestamp(d))
                n = int(hit.sum())
                if n:
                    factor[hit] *= f
                    info.append({"Ticker": t, "Date": d, "Factor": f, "Source": src, "Txns": n})
        chg = factor != 1.0
        if chg.any():
            df.loc[chg, "Shares"] = df.loc[chg, "Shares"] * factor[chg]
            df.loc[chg, "Price"]  = df.loc[chg, "Price"] / factor[chg]
    df.attrs["split_adjusted"] = True
    df.attrs["split_info"] = sorted(info, key=lambda r: r["Date"], reverse=True)
    return df


def adjusted_transactions_df() -> pd.DataFrame:
    """Log de transacciones en unidades post-split. Úsalo para TODO cálculo (posiciones,
    costo promedio, P&L, TWR…); `transactions_df()` queda para mostrar/editar el log tal cual se guardó."""
    raw = transactions_df()
    if raw.empty:
        return raw
    tks = raw.loc[raw["Type"].isin(_SPLIT_TYPES), "Ticker"].unique().tolist()
    return apply_split_adjustments(raw, get_splits(tks))


def _split_label(f: float) -> str:
    return f"{f:g}:1" if f >= 1 else f"1:{1.0 / f:g} (inverso)"


def _render_split_notice(days: int = 90) -> None:
    """Aviso cuando un split reciente cambió las unidades de transacciones anteriores."""
    try:
        info = adjusted_transactions_df().attrs.get("split_info", [])
    except Exception:
        return
    cutoff = _today_mx() - timedelta(days=days)
    for r in info:
        if r["Date"] < cutoff:
            continue
        f = r["Factor"]
        price_txt = f"precio ÷{f:g}" if f >= 1 else f"precio ×{1.0 / f:g}"
        st.info(
            f"✂️ **{r['Ticker']}** hizo un split {_split_label(f)} el {r['Date']:%d/%m/%Y} "
            f"({'manual' if r['Source'] == 'manual' else 'detectado en yfinance'}). "
            f"Ajusté {r['Txns']} "
            f"{'transacciones anteriores' if r['Txns'] != 1 else 'transacción anterior'} "
            f"(títulos ×{f:g}, {price_txt}) solo al calcular: "
            f"tu log guardado no cambió y el costo total y el P&L realizado quedan igual. "
            f"Detalle y tabla manual en Portfolio → ✂️ Splits.")


def compute_positions(txns: pd.DataFrame) -> pd.DataFrame:
    """
    Agrega el log de transacciones a posiciones actuales.
    Método: Costo Promedio Ponderado.
    Retorna DataFrame con columnas: Ticker, Shares, AvgCost
    """
    if txns.empty:
        return pd.DataFrame(columns=["Ticker","Shares","AvgCost"])

    positions: dict[str, dict] = {}
    for _, row in _sort_txns(txns).iterrows():
        t      = str(row["Ticker"])
        shares = float(row["Shares"])
        price  = float(row["Price"])
        ttype  = str(row["Type"]).upper()
        if ttype not in ("BUY", "SELL", "ADJUSTMENT"):
            continue

        if t not in positions:
            positions[t] = {"shares": 0.0, "avg_cost": 0.0}

        if ttype == "BUY":
            old_sh   = positions[t]["shares"]
            old_cost = positions[t]["avg_cost"]
            new_sh   = old_sh + shares
            if new_sh > 0:
                positions[t]["avg_cost"] = (old_cost * old_sh + price * shares) / new_sh
            positions[t]["shares"] = new_sh

        elif ttype == "SELL":
            positions[t]["shares"] = max(0.0, positions[t]["shares"] - shares)
            # El costo promedio NO cambia en ventas (método promedio ponderado)

        elif ttype == "ADJUSTMENT":
            # Sincronización con broker: Shares = títulos reales, Price = costo promedio real
            positions[t]["shares"]   = shares
            positions[t]["avg_cost"] = price

    rows = [
        {"Ticker": t, "Shares": round(p["shares"], 8), "AvgCost": p["avg_cost"]}
        for t, p in positions.items()
        if p["shares"] > 1e-8
    ]
    if not rows:
        return pd.DataFrame(columns=["Ticker","Shares","AvgCost"])
    return pd.DataFrame(rows)


def compute_realized_pnl(txns: pd.DataFrame) -> dict:
    """
    P&L realizado (costo promedio ponderado) + dividendos cobrados.
    En cada SELL: P&L = (precio_venta - avg_cost_en_ese_momento) × acciones_vendidas
    """
    if txns.empty:
        return {"by_ticker": {}, "total_realized": 0.0, "total_dividends": 0.0}

    state: dict[str, dict] = {}

    for _, row in _sort_txns(txns).iterrows():
        t      = str(row["Ticker"])
        shares = float(row["Shares"])
        price  = float(row["Price"])
        ttype  = str(row["Type"]).upper()
        if ttype in ("DEPOSIT", "WITHDRAW"):
            continue

        if t not in state:
            state[t] = {"shares": 0.0, "avg_cost": 0.0, "realized_pnl": 0.0,
                        "shares_sold": 0.0, "proceeds": 0.0, "cost_sold": 0.0,
                        "dividends": 0.0}
        s = state[t]

        if ttype == "BUY":
            new_sh = s["shares"] + shares
            if new_sh > 0:
                s["avg_cost"] = (s["avg_cost"] * s["shares"] + price * shares) / new_sh
            s["shares"] = new_sh
        elif ttype == "SELL":
            sold = min(shares, s["shares"])   # no vender más de lo que hay
            if sold > 0 and s["avg_cost"] > 0:
                s["realized_pnl"] += (price - s["avg_cost"]) * sold
                s["proceeds"]     += price * sold
                s["cost_sold"]    += s["avg_cost"] * sold
                s["shares_sold"]  += sold
            s["shares"] = max(0.0, s["shares"] - sold)
        elif ttype == "ADJUSTMENT":
            s["shares"]   = shares
            s["avg_cost"] = price
        elif ttype == "DIVIDEND":
            s["dividends"] += _txn_amount(shares, price)

    by_ticker = {}
    total_realized = total_div = 0.0
    for t, s in state.items():
        by_ticker[t] = {
            "realized_pnl":  round(s["realized_pnl"], 4),
            "shares_sold":   round(s["shares_sold"],  8),
            "proceeds":      round(s["proceeds"],     4),
            "cost_sold":     round(s["cost_sold"],    4),
            "shares_open":   round(s["shares"],       8),
            "avg_cost_open": round(s["avg_cost"],     4),
            "dividends":     round(s["dividends"],    4),
            "is_closed":     s["shares"] < 1e-8,
        }
        total_realized += s["realized_pnl"]
        total_div      += s["dividends"]

    return {"by_ticker": by_ticker, "total_realized": round(total_realized, 4),
            "total_dividends": round(total_div, 4)}


def compute_cash_balance(txns: pd.DataFrame) -> float | None:
    """
    Efectivo disponible en el broker. Solo tiene sentido si el usuario registra
    depósitos; si no hay ningún DEPOSIT devuelve None.
    """
    if txns.empty or not (txns["Type"] == "DEPOSIT").any():
        return None
    cash = 0.0
    for _, r in txns.iterrows():
        tp, amt = r["Type"], float(r["Shares"]) * float(r["Price"])
        if tp == "DEPOSIT":    cash += _txn_amount(float(r["Shares"]), float(r["Price"]))
        elif tp == "WITHDRAW": cash -= _txn_amount(float(r["Shares"]), float(r["Price"]))
        elif tp == "DIVIDEND": cash += _txn_amount(float(r["Shares"]), float(r["Price"]))
        elif tp == "BUY":      cash -= amt
        elif tp == "SELL":     cash += amt
    return cash


def compute_money_summary(txns: pd.DataFrame, current_nav: float) -> dict:
    """Aportado, retirado, dividendos y ganancia total del portafolio (en USD)."""
    buys = sells = divs = 0.0
    held: dict[str, float] = {}
    for _, r in (_sort_txns(txns).iterrows() if not txns.empty else []):
        t, sh, px, tp = r["Ticker"], float(r["Shares"]), float(r["Price"]), r["Type"]
        if tp == "BUY":
            buys += sh * px; held[t] = held.get(t, 0) + sh
        elif tp == "SELL":
            sells += sh * px; held[t] = max(0.0, held.get(t, 0) - sh)
        elif tp == "DIVIDEND":
            divs += _txn_amount(sh, px)
        elif tp == "ADJUSTMENT":
            delta = (sh - held.get(t, 0)) * px      # corrección valorada al costo informado
            if delta >= 0: buys += delta
            else:          sells -= delta
            held[t] = sh
    return {"buys": buys, "sells": sells, "dividends": divs,
            "net_contrib": buys - sells,
            "gain": current_nav + sells + divs - buys,
            "xirr": compute_xirr(txns, current_nav)}


def compute_xirr(txns: pd.DataFrame, current_nav: float,
                 as_of: date | None = None) -> float | None:
    """
    Rendimiento ponderado por dinero (XIRR anual): toma en cuenta CUÁNDO y
    CUÁNTO aportaste. Compras = salida de dinero, ventas/dividendos = entrada,
    valor actual del portafolio = entrada final.
    """
    if txns.empty or current_nav <= 0:
        return None
    from scipy.optimize import brentq
    as_of = as_of or _today_mx()
    flows: list[tuple[date, float]] = []
    held: dict[str, float] = {}
    for _, r in _sort_txns(txns).iterrows():
        d, t, sh, px, tp = r["Date"].date(), r["Ticker"], float(r["Shares"]), float(r["Price"]), r["Type"]
        if tp == "BUY":
            flows.append((d, -sh * px)); held[t] = held.get(t, 0) + sh
        elif tp == "SELL":
            flows.append((d, sh * px));  held[t] = max(0.0, held.get(t, 0) - sh)
        elif tp == "DIVIDEND":
            flows.append((d, _txn_amount(sh, px)))
        elif tp == "ADJUSTMENT":
            # Corrección: los títulos agregados/quitados se valoran al costo informado
            flows.append((d, -(sh - held.get(t, 0)) * px)); held[t] = sh
    flows.append((as_of, current_nav))
    if not any(f < 0 for _, f in flows):
        return None
    d0 = min(d for d, _ in flows)
    yrs = [(d - d0).days / 365.25 for d, _ in flows]
    if max(yrs) < 1 / 365.25:
        return None

    def npv(rate):
        return sum(f / (1 + rate) ** y for (_, f), y in zip(flows, yrs))
    try:
        return float(brentq(npv, -0.99, 100.0, maxiter=200))
    except Exception:
        return None


def _push_undo(what: str) -> None:
    """Guarda una copia del log antes de un cambio masivo para poder deshacerlo."""
    st.session_state["_txns_undo"] = {
        "what": what,
        "txns": [dict(t) for t in st.session_state.get("transactions", [])],
    }


def _txns_fingerprint(obj) -> str:
    import hashlib
    return hashlib.md5(json.dumps(obj, sort_keys=True, default=str).encode()).hexdigest()


def holdings_df() -> pd.DataFrame:
    """
    Posiciones actuales derivadas del log de transacciones.
    Memoizado en session_state usando un hash de las transacciones.
    Evita recalcular en cada re-render de Streamlit.
    """
    txns = st.session_state.get("transactions", [])
    adj  = adjusted_transactions_df()
    # La clave cubre TODAS las transacciones y los splits aplicados: editar una
    # intermedia, o detectar/agregar un split, también recalcula
    cache_key = "_hdf_cache_" + _txns_fingerprint(
        [txns, [(r["Ticker"], str(r["Date"]), r["Factor"], r["Txns"])
                for r in adj.attrs.get("split_info", [])]])

    if cache_key not in st.session_state:
        # Invalidate any old cache entry
        for k in list(st.session_state.keys()):
            if k.startswith("_hdf_cache_"):
                del st.session_state[k]
        st.session_state[cache_key] = compute_positions(adj)

    return st.session_state[cache_key]


def all_tickers() -> list[str]:
    hdf = holdings_df()
    tw  = st.session_state.get("target_weights", {})
    tickers = list(set(
        hdf["Ticker"].astype(str).tolist() +
        list(tw.keys()) +
        [st.session_state.get("benchmark", "SPY")]
    ))
    return [t for t in tickers if t.strip()]


# ─────────────────────────────────────────────────────────────
# COMPONENTES UI
# ─────────────────────────────────────────────────────────────

PLOTLY_LAYOUT = dict(
    template="plotly_dark",
    paper_bgcolor="rgba(0,0,0,0)",
    plot_bgcolor="rgba(0,0,0,0)",
    font_family="IBM Plex Mono, monospace",
    font_color="#8f8b82",
    margin=dict(t=40, b=40, l=50, r=20),
    colorway=["#6f9bd8", "#3fbf8f", "#e3b23c", "#b59cf0", "#e8964a", "#7cc4d8", "#e08fb5",
              "#e2674a", "#8fd9bb", "#c9a8f5"],
    legend=dict(
        bgcolor="rgba(20,23,22,0.85)",
        bordercolor="rgba(236,232,223,0.08)",
        borderwidth=1,
        font=dict(color="#b4b0a6", size=11),
    ),
    xaxis=dict(gridcolor="rgba(236,232,223,0.05)", showgrid=True, zerolinecolor="rgba(236,232,223,0.08)"),
    yaxis=dict(gridcolor="rgba(236,232,223,0.05)", showgrid=True, zerolinecolor="rgba(236,232,223,0.08)"),
    hovermode="x unified",
    hoverlabel=dict(
        bgcolor="rgba(20,23,22,0.97)",
        font_color="#f2efe8",
        font_family="IBM Plex Mono, monospace",
        font_size=12,
        bordercolor="rgba(236,232,223,0.12)",
    ),
)

PLOTLY_CONFIG = {
    "displayModeBar": "hover",   # siempre visible tapaba los títulos de las gráficas
    "displaylogo": False,
    "modeBarButtonsToRemove": ["lasso2d", "select2d"],
}


def kpi_card(label: str, value: str, sub: str = "", accent: str = "") -> None:
    accent_style = f"color: {accent};" if accent else ""
    _cls = ""
    if accent == "#3fbf8f":   _cls = "pm-card-green"
    elif accent == "#e2674a": _cls = "pm-card-red"
    elif accent == "#6f9bd8": _cls = "pm-card-blue"
    elif accent == "#e3b23c": _cls = "pm-card-amber"
    st.markdown(f"""
    <div class="pm-card {_cls}">
        <div class="pm-card-label">{label}</div>
        <div class="pm-card-value" style="{accent_style}">{value}</div>
        {"<div class='pm-card-sub'>" + sub + "</div>" if sub else ""}
    </div>
    """, unsafe_allow_html=True)


def section(title: str) -> None:
    st.markdown(f'<div class="section-label">{title}</div>', unsafe_allow_html=True)


def badge(value: float, fmt: str = ".2%", threshold: float = 0.0) -> str:
    s = f"{value:{fmt}}"
    if value > threshold:
        return f'<span class="badge-pos">▲ {s}</span>'
    elif value < threshold:
        return f'<span class="badge-neg">▼ {s}</span>'
    else:
        return f'<span class="badge-neu">— {s}</span>'


# ─────────────────────────────────────────────────────────────
# TAB 1: DASHBOARD EN VIVO
# ─────────────────────────────────────────────────────────────


# Keys of PLOTLY_LAYOUT that conflict when we pass custom versions
_LAYOUT_CONFLICT_KEYS = frozenset({
    "template","paper_bgcolor","plot_bgcolor","font_family","font_color",
    "margin","legend","xaxis","yaxis","hovermode","hoverlabel",
})

def _pl(*exclude):
    """Return PLOTLY_LAYOUT minus any keys we want to override."""
    skip = _LAYOUT_CONFLICT_KEYS | set(exclude)
    return {k: v for k, v in PLOTLY_LAYOUT.items() if k not in skip}


def _build_donut_html(df_live: pd.DataFrame, nav: float,
                      chart_colors: list) -> str:
    """
    Donut SVG + leyenda con logos como un único bloque HTML unificado.
    Sin Plotly — control total sobre el layout.
    """
    import math

    total = df_live["Valor"].sum()
    if total <= 0:
        return ""

    sorted_df = df_live.sort_values("Valor", ascending=False).reset_index(drop=True)
    cx, cy, R, ri = 100, 100, 88, 58   # centro, radio externo, radio interno
    angle = -90.0                        # empieza desde arriba

    svg_paths = ""
    legend_rows = ""

    for i, row in sorted_df.iterrows():
        pct   = row["Valor"] / total
        sweep = pct * 360
        clr   = chart_colors[i % len(chart_colors)]
        tick  = str(row["Emisora"])

        # Ángulos con pequeño gap entre sectores
        a1 = math.radians(angle + 0.7)
        a2 = math.radians(angle + sweep - 0.7)
        laf = 1 if sweep > 180 else 0

        x1o, y1o = cx + R  * math.cos(a1), cy + R  * math.sin(a1)
        x2o, y2o = cx + R  * math.cos(a2), cy + R  * math.sin(a2)
        x1i, y1i = cx + ri * math.cos(a1), cy + ri * math.sin(a1)
        x2i, y2i = cx + ri * math.cos(a2), cy + ri * math.sin(a2)

        pd_ = (f"M{x1o:.1f} {y1o:.1f}"
               f"A{R} {R} 0 {laf} 1 {x2o:.1f} {y2o:.1f}"
               f"L{x2i:.1f} {y2i:.1f}"
               f"A{ri} {ri} 0 {laf} 0 {x1i:.1f} {y1i:.1f}Z")
        tooltip = f"{tick} · {pct:.1%} · ${row['Valor']:,.0f}"
        svg_paths += (
            f'<path d="{pd_}" fill="{clr}" '
            f'style="cursor:default;transition:opacity .15s;" '
            f'onmouseover="this.style.opacity=\'0.7\'" '
            f'onmouseout="this.style.opacity=\'1\'">'
            f'<title>{tooltip}</title></path>\n'
        )

        logo = f"https://assets.parqet.com/logos/symbol/{tick.upper()}"
        legend_rows += (
            f'<div style="display:flex;align-items:center;gap:7px;padding:4px 0;">'
            f'<div style="width:8px;height:8px;border-radius:50%;'
            f'background:{clr};flex-shrink:0;"></div>'
            f'<img src="{logo}" width="22" height="22" '
            f'style="border-radius:5px;object-fit:contain;'
            f'background:#141716;padding:1px;flex-shrink:0;" '
            f'onerror="this.style.display=\'none\'">'
            f'<span style="font-family:\'IBM Plex Mono\',monospace;font-size:0.72rem;'
            f'color:#b4b0a6;flex:1;">{tick}</span>'
            f'<span style="font-family:\'IBM Plex Mono\',monospace;font-size:0.70rem;'
            f'color:#6b6861;flex-shrink:0;">{pct:.1%}</span>'
            f'</div>'
        )
        angle += sweep

    nav_str = f"${nav:,.0f}" if nav < 1_000_000 else f"${nav/1_000:.0f}K"
    n = len(sorted_df)

    return (
        f'<div style="background:#0c0e0d;border:1px solid rgba(236,232,223,0.08);'
        f'border-radius:12px;padding:14px 18px 14px 10px;'
        f'display:flex;align-items:center;gap:4px;">'
        # ── SVG donut ──
        f'<div style="flex-shrink:0;">'
        f'<svg width="190" height="190" viewBox="0 0 200 200">'
        f'{svg_paths}'
        f'<text x="100" y="95" text-anchor="middle" dominant-baseline="middle" '
        f'style="fill:#f2efe8;font-size:16px;font-weight:700;'
        f'font-family:\'IBM Plex Mono\',monospace;">{nav_str}</text>'
        f'<text x="100" y="114" text-anchor="middle" '
        f'style="fill:#6b6861;font-size:10px;font-family:\'IBM Plex Mono\',monospace;">'
        f'{n} activos</text>'
        f'</svg></div>'
        # ── Leyenda ──
        f'<div style="flex:1;min-width:0;padding-left:6px;">'
        f'<div style="font-size:0.58rem;color:#6b6861;font-family:\'IBM Plex Mono\',monospace;'
        f'text-transform:uppercase;letter-spacing:2px;margin-bottom:6px;">Composición</div>'
        f'{legend_rows}'
        f'</div></div>'
    )


def tab_dashboard() -> None:
    hdf = holdings_df()
    if hdf.empty:
        st.info("📂 Agrega posiciones en **Portfolio Editor** para ver el dashboard.")
        return

    tickers = hdf["Ticker"].unique().tolist()
    bench   = st.session_state.get("benchmark", "SPY")

    # ── Cargar todos los datos en UN solo bloque ─────────────
    # fetch_pulse_data y fetch_live_prices están cacheados;
    # usar siempre tuple(sorted(...)) para que el caché se comparta
    # entre la sección de alertas y la de Market Pulse.
    _tickers_key = tuple(sorted(tickers))
    with st.spinner("⚡ Cargando datos de mercado…"):
        prices   = fetch_live_prices(tuple(sorted(tickers + [bench])))
        fx       = get_usd_mxn()
        try:
            pulse_shared = fetch_pulse_data(_tickers_key)
        except Exception:
            pulse_shared = {}
    triggered = check_alerts(hdf, prices, pulse_shared)
    render_alerts_banner(triggered)
    _render_split_notice()

    # ── Calcular posiciones ────────────────────────────────────
    rows = []
    nav = cost_total = 0.0
    for _, row in hdf.iterrows():
        t        = str(row["Ticker"])
        shares   = float(row["Shares"])
        avg_cost = float(row["AvgCost"])
        info     = prices.get(t, {})
        price    = info.get("price",      0.0)
        prev     = info.get("prev_close", 0.0)
        imp      = shares * avg_cost
        val      = shares * price
        nav        += val
        cost_total += imp
        rows.append({
            "Emisora": t, "Títulos": shares,
            "Cto. Prom.": avg_cost, "Invertido": imp,
            "Precio": price, "Valor": val,
            "P&L $": val - imp,
            "P&L %": (val - imp) / imp if imp > 0 else 0.0,
            "Var. Día %": (price - prev) / prev if prev > 0 else 0.0,
            "Var. Día $": (price - prev) * shares,
        })

    df_live = pd.DataFrame(rows)
    if df_live.empty:
        st.warning("Sin datos de precios disponibles.")
        return

    df_live["Peso"]   = df_live["Valor"] / nav if nav > 0 else 0.0
    df_live = df_live.sort_values("Valor", ascending=False).reset_index(drop=True)
    tw = st.session_state.get("target_weights", {})
    df_live["Target"] = df_live["Emisora"].map(lambda t: tw.get(t, 0.0))
    df_live["Drift"]  = df_live["Peso"] - df_live["Target"]

    # ── P&L realizado (posiciones cerradas o ventas parciales) ──
    _pnl_data     = compute_realized_pnl(adjusted_transactions_df())
    _realized_map = _pnl_data["by_ticker"]
    total_realized_pnl = _pnl_data["total_realized"]

    bench_i      = prices.get(bench, {})
    bench_today  = (bench_i.get("price",0) - bench_i.get("prev_close",0)) / bench_i.get("prev_close",1) if bench_i.get("prev_close",0) > 0 else 0.0
    daily_usd    = df_live["Var. Día $"].sum()
    daily_pct    = daily_usd / (nav - daily_usd) if (nav - daily_usd) > 0 else 0.0
    unrealized_pnl = nav - cost_total
    total_pnl      = unrealized_pnl + total_realized_pnl + _pnl_data.get("total_dividends", 0.0)
    total_ret    = total_pnl / cost_total if cost_total > 0 else 0.0
    alpha_today  = daily_pct - bench_today

    # ── Métricas de riesgo (cached) ─────────────────────────
    @st.cache_data(ttl=900, show_spinner=False)
    def _risk(tickers_t, weights_t, bench_t, rf_t):
        """Riesgo del portafolio ACTUAL si se hubiera tenido el último año."""
        end = _today_dt(); start = end - timedelta(days=365)
        h = fetch_history(list(tickers_t) + [bench_t],
                          start.strftime("%Y-%m-%d"), end.strftime("%Y-%m-%d"))
        if h.empty: return {}
        tl = [t for t in tickers_t if t in h.columns]
        if not tl: return {}
        wd = dict(zip(tickers_t, weights_t))
        rets = h[tl].pct_change().iloc[1:]
        # Activos sin historia ese día (IPO reciente) no cuentan: se re-reparte su peso
        wmat = pd.DataFrame(np.tile([wd.get(t, 0) for t in tl], (len(rets), 1)),
                            index=rets.index, columns=tl).where(rets.notna(), 0.0)
        wsum = wmat.sum(axis=1)
        pr_s = ((rets.fillna(0) * wmat).sum(axis=1) / wsum.replace(0, np.nan)).dropna()
        if len(pr_s) < 5: return {}
        pr = pr_s.values
        ar = float((1+pr).prod()**(252/max(len(pr),1)) - 1)
        av = float(pr.std() * np.sqrt(252))
        sh = (ar - rf_t) / av if av > 0 else 0
        v95  = float(np.percentile(pr, 5))
        cv95 = float(pr[pr<=v95].mean()) if len(pr[pr<=v95]) > 0 else v95
        cum  = (1+pr).cumprod()
        dd   = (cum - np.maximum.accumulate(cum)) / np.maximum.accumulate(cum)
        mdd  = float(dd.min())
        beta = None
        if bench_t in h.columns:
            both = pd.concat([pr_s.rename("p"), h[bench_t].pct_change().rename("b")],
                             axis=1, join="inner").dropna()
            if len(both) > 30:
                bv = both["b"].var()
                beta = round(float(both["p"].cov(both["b"]) / bv), 2) if bv > 0 else None
        return {"ar":ar,"av":av,"sh":sh,"v95":v95,"cv95":cv95,"mdd":mdd,"beta":beta}

    risk = _risk(tuple(df_live["Emisora"]), tuple(df_live["Peso"]), bench,
                 float(st.session_state.get("rf_rate", 0.04)))

    # ── Colores ───────────────────────────────────────────────
    gc = lambda v, rev=False: ("#3fbf8f" if (v>=0)^rev else "#e2674a")
    ic = lambda v: "▲" if v >= 0 else "▼"

    # ═══════════════════════════════════════════════════════════
    # SECCIÓN 1: HERO HEADER (HTML auto-contenido)
    # ═══════════════════════════════════════════════════════════
    def _build_monthly_hero(data: dict) -> str:
        if not data:
            return ""
        _mn = ["Ene","Feb","Mar","Abr","May","Jun","Jul","Ago","Sep","Oct","Nov","Dic"]
        _years = sorted(data.keys())
        rows_html = ""
        for _yr in _years:
            cells = ""
            for _mo in range(1, 13):
                _rv = data[_yr].get(_mo)
                if _rv is None:
                    cells += (
                        f'<td style="padding:5px 0;text-align:center;'
                        f'font-family:IBM Plex Mono,monospace;font-size:0.65rem;'
                        f'color:#262a28;border-radius:5px;">—</td>'
                    )
                else:
                    # Color: verde → rojo lineal, máximo visual en ±10%
                    _pct = max(-1, min(1, _rv / 0.10))
                    if _rv >= 0:
                        _a   = min(0.85, 0.15 + _pct * 0.70)
                        _bg  = f"rgba(63,191,143,{_a:.2f})"
                        _txt = "#0c0e0d" if _a > 0.45 else "#3fbf8f"
                    else:
                        _a   = min(0.85, 0.15 + abs(_pct) * 0.70)
                        _bg  = f"rgba(226,103,74,{_a:.2f})"
                        _txt = "#0c0e0d" if _a > 0.45 else "#e2674a"
                    cells += (
                        f'<td style="padding:5px 4px;text-align:center;'
                        f'background:{_bg};border-radius:5px;'
                        f'font-family:IBM Plex Mono,monospace;font-size:0.68rem;'
                        f'font-weight:600;color:{_txt};white-space:nowrap;">'
                        f'{_rv:+.1%}</td>'
                    )
            rows_html += (
                f'<tr>'
                f'<td style="padding:5px 10px 5px 0;font-family:IBM Plex Mono,monospace;'
                f'font-size:0.65rem;color:#6b6861;white-space:nowrap;">{_yr}</td>'
                f'{cells}</tr>'
            )
        header_cells = "".join(
            f'<th style="padding:0 4px 6px;text-align:center;font-family:IBM Plex Mono,monospace;'
            f'font-size:0.6rem;font-weight:600;color:#4a4844;letter-spacing:0.5px;">{m}</th>'
            for m in _mn
        )
        return (
            f'<div style="background:#121514;border:1px solid rgba(236,232,223,0.08);'
            f'border-radius:12px;padding:18px 24px 16px;margin-bottom:10px;">'
            f'<div style="font-size:0.58rem;font-weight:700;letter-spacing:1.5px;'
            f'color:#4a4844;text-transform:uppercase;font-family:IBM Plex Mono,monospace;'
            f'margin-bottom:10px;">Retornos Mensuales</div>'
            f'<table style="border-collapse:separate;border-spacing:3px 0;width:100%;">'
            f'<thead><tr><th style="width:36px"></th>{header_cells}</tr></thead>'
            f'<tbody>{rows_html}</tbody>'
            f'</table></div>'
        )

    def _hero_stat(label, value, color, sub=""):
        return (
            f'<div style="text-align:right;">'
            f'<div style="font-size:0.6rem;color:#6b6861;text-transform:uppercase;'
            f'letter-spacing:1.5px;font-family:IBM Plex Mono,monospace;margin-bottom:4px;">{label}</div>'
            f'<div class="pm-serif" style="font-size:2rem;font-weight:500;color:{color};'
            f'line-height:1;letter-spacing:-0.02em;">{value}</div>'
            + (f'<div style="font-size:0.8rem;color:{color};opacity:0.7;'
               f'font-family:IBM Plex Mono,monospace;margin-top:2px;">{sub}</div>' if sub else "")
            + '</div>'
        )

    def _hero_chip(label, value, color):
        return (
            f'<div style="display:flex;flex-direction:column;align-items:center;'
            f'background:rgba(236,232,223,0.04);border:1px solid rgba(236,232,223,0.07);'
            f'border-radius:12px;padding:8px 14px;min-width:80px;">'
            f'<span style="font-size:0.58rem;color:#6b6861;text-transform:uppercase;'
            f'letter-spacing:1px;font-family:IBM Plex Mono,monospace;margin-bottom:3px;">{label}</span>'
            f'<span style="font-size:0.9rem;font-weight:600;color:{color};'
            f'font-family:IBM Plex Mono,monospace;">{value}</span></div>'
        )

    sh_c  = "#3fbf8f" if risk.get("sh",0)>1 else ("#e3b23c" if risk.get("sh",0)>0 else "#e2674a")
    chips = "".join([
        _hero_chip("Sharpe 1A",  f"{risk.get('sh',0):.2f}",  sh_c),
        _hero_chip("Vol. 1A",    f"{risk.get('av',0):.1%}",  "#e3b23c"),
        _hero_chip("Max DD 1A",  f"{risk.get('mdd',0):.1%}", "#e2674a"),
        _hero_chip("VaR 95%",    f"{risk.get('v95',0):.2%}", "#e2674a"),
        _hero_chip("Beta",       str(risk.get("beta","—")),   "#b59cf0"),
        _hero_chip("Posiciones", str(len(df_live)),            "#6f9bd8"),
    ])

    _dc = gc(daily_usd); _tc = gc(total_pnl); _ac = gc(alpha_today)
    _cash = compute_cash_balance(adjusted_transactions_df())
    _cash_html = (f"&ensp;·&ensp;<span style='color:#6f9bd8;'>Efectivo ${_cash:,.2f}</span>"
                  if _cash is not None else "")

    st.markdown(f"""
<style>
@keyframes _fi{{from{{opacity:0;transform:translateY(8px)}}to{{opacity:1;transform:translateY(0)}}}}
.pm-hero{{animation:_fi .4s ease-out both}}
</style>
<div class="pm-hero" style="
  background:#121514;
  border:1px solid rgba(236,232,223,0.08);border-radius:10px;
  padding:28px 32px 22px;margin-bottom:12px;position:relative;overflow:hidden;
  box-shadow:var(--shadow);">

  <div style="display:flex;justify-content:space-between;align-items:flex-start;
              flex-wrap:wrap;gap:20px;margin-bottom:22px;">
    <!-- NAV principal — estilo Apple Stocks -->
    <div>
      <div style="display:flex;align-items:center;gap:7px;margin-bottom:10px;">
        <span class="live-dot"></span>
        <span style="font-size:0.62rem;font-weight:600;letter-spacing:1.8px;color:#6b6861;
                     text-transform:uppercase;font-family:IBM Plex Mono,monospace;">VALOR DE PORTAFOLIO</span>
      </div>
      <div class="pm-serif" style="font-size:3.9rem;font-weight:500;color:#f2efe8;line-height:1;
                  letter-spacing:-0.03em;">${nav:,.2f}</div>
      <div style="font-size:0.8rem;color:#4a4844;margin-top:8px;font-family:IBM Plex Mono,monospace;">
        <span style="color:#6b6861;">≈ ${nav*fx:,.0f} MXN</span>
        &ensp;·&ensp;
        <span>Invertido ${cost_total:,.0f}</span>{_cash_html}
      </div>
    </div>
    <!-- Tres métricas clave -->
    <div style="display:flex;gap:28px;flex-wrap:wrap;align-items:flex-start;padding-top:4px;">
      {_hero_stat(price_day_label(), f"{ic(daily_usd)} ${abs(daily_usd):,.2f}", _dc, f"{daily_pct:+.2%}")}
      {_hero_stat("P&amp;L Total", f"{ic(total_pnl)} ${abs(total_pnl):,.2f}", _tc, f"{total_ret:+.2%}")}
      {_hero_stat(f"vs {bench}", f"{alpha_today:+.2%}", _ac, f"{bench}: {bench_today:+.2%}")}
    </div>
  </div>

  <!-- Divisor -->
  <div style="height:1px;background:rgba(236,232,223,0.07);margin-bottom:16px;"></div>

  <!-- Chips de riesgo -->
  <div style="display:flex;gap:8px;flex-wrap:wrap;">{chips}</div>
</div>
""", unsafe_allow_html=True)

    # ═══════════════════════════════════════════════════════════
    # SECCIÓN 2: GRÁFICA RENDIMIENTO + DONUT
    # Usa transacciones reales para construir el historial correcto
    # ═══════════════════════════════════════════════════════════
    _dash_txns = adjusted_transactions_df()
    _end_dash  = _today_dt()

    # Ventana: desde primera transacción o 120 días, lo que sea más largo
    _first_txn_dash = None
    if not _dash_txns.empty:
        try:
            _first_txn_dash = pd.to_datetime(_dash_txns["Date"]).min()
        except Exception:
            _first_txn_dash = None
    _start_dash = _first_txn_dash if _first_txn_dash else (_end_dash - timedelta(days=120))
    # No más de 18 meses para que el dashboard siga siendo rápido
    if (_end_dash - _start_dash).days > 540:
        _start_dash = _end_dash - timedelta(days=540)

    # Todos los tickers que hayan aparecido en transacciones (incluidos los vendidos)
    # son necesarios para calcular el NAV histórico correcto.
    _all_txn_t = (
        _dash_txns["Ticker"].unique().tolist()
        if not _dash_txns.empty else []
    )
    _all_dash_t = list(dict.fromkeys(_all_txn_t + tickers + [bench]))
    _h_dash = fetch_history(
        _all_dash_t,
        _start_dash.strftime("%Y-%m-%d"),
        _end_dash.strftime("%Y-%m-%d"),
    )

    port_c, bench_c = None, None
    if not _h_dash.empty:
        # TWR — mismo cálculo que tab Performance, sin efecto de aportaciones
        _twr_dash = build_twr_series(_dash_txns, _h_dash)
        if not _twr_dash.empty:
            port_c = _twr_dash
        else:
            # Fallback si no hay transacciones con fecha válida
            _eq_dash = build_portfolio_equity_from_transactions(_dash_txns, _h_dash)
            if _eq_dash.empty:
                _tl = [t for t in tickers if t in _h_dash.columns]
                _wd = dict(zip(df_live["Emisora"], df_live["Peso"]))
                _w  = np.array([_wd.get(t, 0) for t in _tl])
                _w /= max(_w.sum(), 1e-9)
                _pr = _h_dash[_tl].pct_change().dropna(how="all").fillna(0)
                _eq_dash = pd.Series((_pr.values @ _w + 1).cumprod() * 100,
                                     index=_pr.index)
            if not _eq_dash.empty:
                port_c = _eq_dash / _eq_dash.iloc[0] * 100

        if bench in _h_dash.columns and port_c is not None:
            _bs = _h_dash[bench].reindex(port_c.index).ffill().bfill()
            if not _bs.empty and _bs.iloc[0] > 0:
                bench_c = _bs / _bs.iloc[0] * 100

    # ── Retornos mensuales ────────────────────────────────────
    _monthly_hero: dict[int, dict[int, float]] = {}  # {year: {month: ret}}
    if port_c is not None and len(port_c) > 5:
        _dr_hero = port_c.pct_change().dropna()
        _mr_hero = ((_dr_hero + 1).resample("ME").prod() - 1)
        for _ts, _rv in _mr_hero.items():
            _y, _m = _ts.year, _ts.month
            _monthly_hero.setdefault(_y, {})[_m] = float(_rv)

    # Renderizar mini heatmap como extensión del hero (misma estética)
    if _monthly_hero:
        st.markdown(_build_monthly_hero(_monthly_hero), unsafe_allow_html=True)

    col_line, col_donut = st.columns([3, 2], gap="small")

    with col_line:
        if port_c is not None and len(port_c) > 0:
            fig_l = go.Figure()

            # Rango Y ajustado a los datos reales (sin incluir el 0)
            _all_vals = list(port_c.values)
            if bench_c is not None:
                _all_vals += list(bench_c.values)
            _y_min = min(_all_vals)
            _y_max = max(_all_vals)
            _y_pad = max((_y_max - _y_min) * 0.10, 2)
            _y_lo, _y_hi = _y_min - _y_pad, _y_max + _y_pad

            # Benchmark primero (atrás)
            if bench_c is not None:
                fig_l.add_trace(go.Scatter(
                    x=bench_c.index, y=bench_c.values, name=bench,
                    mode="lines",
                    line=dict(color="rgba(143,139,130,0.5)", width=1.2, dash="dot"),
                    hovertemplate=f"<b>{bench}</b>: %{{y:.1f}}<extra></extra>",
                ))

            # Fill que imita el gradiente de Apple Stocks sobre fondo negro
            _line_clr = "#6f9bd8" if float(port_c.iloc[-1]) >= 100 else "#e2674a"
            _fill_clr = "rgba(111,155,216,0.18)" if _line_clr == "#6f9bd8" else "rgba(226,103,74,0.18)"
            fig_l.add_trace(go.Scatter(
                x=port_c.index, y=port_c.values, name="Portafolio (TWR)",
                mode="lines",
                line=dict(color=_line_clr, width=2),
                fill="tozeroy", fillcolor=_fill_clr,
                hovertemplate="TWR: <b>%{y:.1f}</b><extra></extra>",
            ))

            # Punto final destacado
            fig_l.add_trace(go.Scatter(
                x=[port_c.index[-1]], y=[float(port_c.iloc[-1])],
                mode="markers", showlegend=False,
                marker=dict(color=_line_clr, size=7,
                            line=dict(color="#f2efe8", width=1.5)),
                hoverinfo="skip",
            ))

            # Anotación del delta final
            _final_port = float(port_c.iloc[-1])
            _anno_clr   = "#3fbf8f" if _final_port >= 100 else "#e2674a"
            fig_l.add_annotation(
                x=port_c.index[-1], y=_final_port,
                text=f"<b>{_final_port - 100:+.1f}%</b>",
                showarrow=False, xanchor="left", yanchor="middle",
                font=dict(size=12, color=_anno_clr, family="IBM Plex Mono"),
                xshift=8,
            )

            # Línea base 100
            fig_l.add_hline(y=100, line_width=1, line_dash="dot",
                            line_color="rgba(236,232,223,0.12)")

            fig_l.update_layout(
                **_pl(),
                paper_bgcolor="#0c0e0d",
                plot_bgcolor="#0c0e0d",
                title=dict(text="Rendimiento TWR (base 100)",
                           font=dict(size=11, color="#6b6861", family="IBM Plex Mono"), x=0),
                height=308, margin=dict(t=40, b=32, l=8, r=52),
                hovermode="x unified",
                legend=dict(orientation="h", y=1.08, x=0,
                            font=dict(size=10, color="#8f8b82"),
                            bgcolor="rgba(0,0,0,0)"),
            )
            fig_l.update_xaxes(showgrid=False, zeroline=False,
                               tickfont=dict(size=9, color="#6b6861", family="IBM Plex Mono"),
                               tickcolor="rgba(236,232,223,0.06)")
            fig_l.update_yaxes(range=[_y_lo, _y_hi],
                               showgrid=True,
                               gridcolor="rgba(236,232,223,0.04)",
                               zeroline=False,
                               tickfont=dict(size=9, color="#6b6861", family="IBM Plex Mono"))
            st.plotly_chart(fig_l, width="stretch", config=PLOTLY_CONFIG)
        else:
            st.info("Sin datos históricos aún. Agrega transacciones con fecha para ver la curva.")

    CHART_COLORS = ["#6f9bd8","#3fbf8f","#e3b23c","#b59cf0",
                    "#e8964a","#e08fb5","#7cc4d8","#6fd0a8",
                    "#ecc45f","#c9a8f5","#e2674a","#9ad6e0"]

    with col_donut:
        _donut_html = _build_donut_html(df_live, nav, CHART_COLORS)
        if _donut_html:
            st.markdown(_donut_html, unsafe_allow_html=True)

    # ═══════════════════════════════════════════════════════════
    # SECCIÓN 3: P&L BARRAS + DRIFT
    # ═══════════════════════════════════════════════════════════
    col_bar, col_drift_c = st.columns([3, 2], gap="small")

    with col_bar:
        # ── Combinar P&L abierto + realizado para cada ticker ────
        # Posiciones abiertas: P&L no realizado actual
        pnl_rows = []
        for _, r in df_live.iterrows():
            t = r["Emisora"]
            unreal = r["P&L $"]
            real   = _realized_map.get(t, {}).get("realized_pnl", 0.0)
            pnl_rows.append({
                "Ticker": t, "No realizado": unreal,
                "Realizado": real, "Total": unreal + real,
            })
        # Posiciones totalmente cerradas (no están en df_live)
        open_set = set(df_live["Emisora"])
        for t, info in _realized_map.items():
            if t not in open_set and info["is_closed"] and abs(info["realized_pnl"]) > 0.01:
                pnl_rows.append({
                    "Ticker": t, "No realizado": 0.0,
                    "Realizado": info["realized_pnl"],
                    "Total": info["realized_pnl"],
                })

        df_pnl = pd.DataFrame(pnl_rows).sort_values("Total")

        fig_b = go.Figure()
        # P&L no realizado — barra principal, colores sólidos Apple
        _unr_colors = ["#3fbf8f" if v >= 0 else "#e2674a" for v in df_pnl["No realizado"]]
        fig_b.add_trace(go.Bar(
            name="No realizado",
            x=df_pnl["Ticker"], y=df_pnl["No realizado"],
            marker=dict(
                color=_unr_colors,
                opacity=0.92,
                line=dict(width=0),
                cornerradius=4,
            ),
            hovertemplate="<b>%{x}</b><br>No realizado: <b>$%{y:+,.2f}</b><extra></extra>",
        ))
        # P&L realizado — semitransparente encima
        if df_pnl["Realizado"].abs().sum() > 0:
            _rel_colors = ["rgba(63,191,143,0.55)" if v >= 0 else "rgba(226,103,74,0.55)"
                           for v in df_pnl["Realizado"]]
            fig_b.add_trace(go.Bar(
                name="Realizado (ventas)",
                x=df_pnl["Ticker"], y=df_pnl["Realizado"],
                marker=dict(color=_rel_colors, line=dict(width=0), cornerradius=4),
                hovertemplate="<b>%{x}</b><br>Realizado: <b>$%{y:+,.2f}</b><extra></extra>",
            ))

        # Valor total encima de cada barra
        for _, _row in df_pnl.iterrows():
            _tot = _row["Total"]
            if abs(_tot) > 0.5:
                fig_b.add_annotation(
                    x=_row["Ticker"], y=_tot,
                    text=f"${_tot:+.0f}",
                    showarrow=False, yanchor="bottom" if _tot >= 0 else "top",
                    yshift=4 if _tot >= 0 else -4,
                    font=dict(size=9, color="#8f8b82", family="IBM Plex Mono"),
                )

        fig_b.update_layout(
            **_pl(),
            paper_bgcolor="#0c0e0d",
            plot_bgcolor="#0c0e0d",
            barmode="stack",
            bargap=0.32,
            title=dict(text="P&L por posición",
                       font=dict(size=11, color="#6b6861", family="IBM Plex Mono"), x=0),
            height=308, margin=dict(t=40, b=20, l=8, r=10),
            legend=dict(orientation="h", y=1.08, x=0,
                        font=dict(size=10, color="#8f8b82"),
                        bgcolor="rgba(0,0,0,0)"),
            hovermode="x unified",
        )
        fig_b.update_xaxes(showgrid=False, zeroline=False,
                           tickfont=dict(size=10, color="#8f8b82", family="IBM Plex Mono"),
                           tickcolor="rgba(236,232,223,0.05)")
        fig_b.update_yaxes(showgrid=True, gridcolor="rgba(236,232,223,0.04)",
                           zeroline=True, zerolinecolor="rgba(236,232,223,0.12)",
                           tickfont=dict(size=9, color="#6b6861", family="IBM Plex Mono"),
                           tickprefix="$")
        st.plotly_chart(fig_b, width="stretch", config=PLOTLY_CONFIG)

    with col_drift_c:
        df_dr = df_live[df_live["Drift"].abs() > 0.001]
        if tw and not df_dr.empty:
            df_dr2 = df_dr.sort_values("Drift")
            # Naranja = arriba del objetivo (sobra → vender) · Azul = abajo (falta → comprar)
            _dr_colors = ["#e8964a" if v > 0 else "#6f9bd8" for v in df_dr2["Drift"]]
            _dr_max = float(df_dr2["Drift"].abs().max() * 100) * 1.45 + 0.5
            fig_dr = go.Figure(go.Bar(
                x=df_dr2["Drift"] * 100, y=df_dr2["Emisora"],
                orientation="h",
                marker=dict(color=_dr_colors, opacity=0.9,
                            line=dict(width=0), cornerradius=4),
                hovertemplate="<b>%{y}</b>: %{x:+.1f}pp vs objetivo<extra></extra>",
                text=[f"{v:+.1f}pp" for v in df_dr2["Drift"] * 100],
                textposition="outside", cliponaxis=False,
                textfont=dict(size=10, color="#b4b0a6", family="IBM Plex Mono"),
            ))
            fig_dr.update_layout(
                **_pl(),
                paper_bgcolor="#0c0e0d",
                plot_bgcolor="#0c0e0d",
                title=dict(text="Drift vs objetivo · <span style='color:#e8964a'>■</span> sobra "
                                "· <span style='color:#6f9bd8'>■</span> falta",
                           font=dict(size=11, color="#6b6861", family="IBM Plex Mono"), x=0),
                height=308, margin=dict(t=40, b=20, l=60, r=20),
                showlegend=False,
                hovermode="y unified",
            )
            fig_dr.update_xaxes(showgrid=True, gridcolor="rgba(236,232,223,0.04)",
                                zeroline=True, zerolinecolor="rgba(236,232,223,0.25)",
                                tickfont=dict(size=9, color="#6b6861", family="IBM Plex Mono"),
                                ticksuffix="pp", range=[-_dr_max, _dr_max])
            fig_dr.update_yaxes(showgrid=False, zeroline=False,
                                tickfont=dict(size=10, color="#8f8b82", family="IBM Plex Mono"))
            st.plotly_chart(fig_dr, width="stretch", config=PLOTLY_CONFIG)
        else:
            st.info("Configura target weights para ver el drift.")

    # ═══════════════════════════════════════════════════════════
    # ═══════════════════════════════════════════════════════════
    # SECCIÓN 3.5: MARKET PULSE — Movimiento diario de cada acción
    # ═══════════════════════════════════════════════════════════
    # ── Refresh button + header + toggle ─────────────────────
    hdr_col, tog_col, btn_col = st.columns([4, 1, 1])
    with hdr_col:
        st.markdown(
            "<div style='font-size:0.72rem;font-weight:700;letter-spacing:1.2px;"
            "color:var(--accent, #6f9bd8);text-transform:uppercase;"
            "font-family:IBM Plex Mono,monospace;margin:18px 0 10px;position:relative;"
            "padding-bottom:8px;border-bottom:1px solid rgba(236,232,223,0.07);'>"
            "<span class='live-dot'></span>MARKET PULSE — MOVIMIENTO DIARIO"
            "<div style='position:absolute;bottom:-1px;left:0;width:36px;height:2px;"
            "background:linear-gradient(90deg,#6f9bd8,rgba(111,155,216,0));border-radius:2px;'>"
            "</div></div>",
            unsafe_allow_html=True)
    with tog_col:
        st.markdown("<div style='margin-top:14px;'></div>", unsafe_allow_html=True)
        _pulse_table_mode = st.toggle("Tabla", key="pulse_table_mode",
                                      help="Alternar entre tarjetas y tabla compacta")
    with btn_col:
        st.markdown("<div style='margin-top:14px;'></div>", unsafe_allow_html=True)
        if st.button("🔄 Refresh", key="pulse_refresh",
                     help="Actualiza los precios del Market Pulse ahora mismo"):
            fetch_pulse_data.clear()
            fetch_live_prices.clear()
            st.rerun()

    # Reusar los datos ya descargados arriba (misma cache key)
    pulse = pulse_shared if pulse_shared else fetch_pulse_data(_tickers_key)

    def _rsi_label(rsi):
        if rsi is None: return "—", "#8f8b82"
        if rsi >= 70:   return f"RSI {rsi:.0f} ↑ OC", "#e2674a"
        if rsi <= 30:   return f"RSI {rsi:.0f} ↓ OS", "#3fbf8f"
        if rsi >= 55:   return f"RSI {rsi:.0f} ▲",    "#8fd9bb"
        return             f"RSI {rsi:.0f} ▼",         "#b4b0a6"

    def _vol_label(vr):
        if vr is None: return ""
        if vr >= 2.0:  return f"Vol ×{vr:.1f} 🔥"
        if vr >= 1.4:  return f"Vol ×{vr:.1f} ↑"
        if vr <= 0.5:  return f"Vol ×{vr:.1f} ↓"
        return             f"Vol ×{vr:.1f}"

    # Build one HTML card per stock, in a responsive grid
    cards_html = ""
    card_w = max(1, min(4, len(tickers)))  # 1-4 columns

    for _, row_data in df_live.iterrows():
        t      = str(row_data["Emisora"])
        pd_    = pulse.get(t, {})
        chg_prev = pd_.get("change_vs_prev", pd_.get("change_1d", 0.0)) or 0.0
        chg_open = pd_.get("change_vs_open", 0.0) or 0.0
        chg1w  = pd_.get("change_1w")
        rsi    = pd_.get("rsi14")
        sma    = pd_.get("above_sma20")
        vr     = pd_.get("vol_ratio")
        spark  = pd_.get("spark_prices", [])
        price  = pd_.get("price", float(row_data["Precio"]))

        # El color sigue al número grande de la tarjeta (cambio vs cierre anterior)
        chg    = chg_prev
        clr    = "#3fbf8f" if chg >= 0 else "#e2674a"
        bg     = "rgba(63,191,143,0.04)" if chg >= 0 else "rgba(226,103,74,0.04)"
        brd    = "rgba(63,191,143,0.15)" if chg >= 0 else "rgba(226,103,74,0.15)"
        arr    = "▲" if chg >= 0 else "▼"

        rsi_txt, rsi_clr = _rsi_label(rsi)
        vol_txt = _vol_label(vr)

        sma_tag = ""
        if sma is True:
            sma_tag = '<span style="color:#8fd9bb;font-size:0.68rem;">↑ SMA20</span>'
        elif sma is False:
            sma_tag = '<span style="color:#e2674a;font-size:0.68rem;">↓ SMA20</span>'

        chg1w_tag = ""
        if chg1w is not None:
            c1w = "#3fbf8f" if chg1w >= 0 else "#e2674a"
            chg1w_tag = (f'<span style="color:{c1w};font-size:0.72rem;'
                         f'font-family:IBM Plex Mono,monospace;">1S: {chg1w:+.1%}</span>')

        # ── Mini SVG sparkline (180×54 — 50% más grande que antes) ─
        spark_svg = ""
        # Filtrar NaN/inf antes de generar el SVG (IPOs recientes pueden tener datos sucios)
        spark_clean = [v for v in spark if isinstance(v, (int, float)) and np.isfinite(v)]
        try:
            if len(spark_clean) >= 4:
                w_svg, h_svg = 180, 54
                lo, hi = min(spark_clean), max(spark_clean)
                rng = hi - lo if hi != lo else 1.0
                pts = " ".join(
                    f"{i*(w_svg/(len(spark_clean)-1)):.1f},{h_svg - (v-lo)/rng*(h_svg-4):.1f}"
                    for i, v in enumerate(spark_clean)
                )
                spark_clr = "#3fbf8f" if chg >= 0 else "#e2674a"
                fill_id   = f"sfill_{t.replace('-','').replace('.','')}"
                pts_fill  = (f"0,{h_svg} " + pts + f" {w_svg},{h_svg}")
                last_y    = f"{h_svg - (spark_clean[-1]-lo)/rng*(h_svg-4):.1f}"
                spark_svg = (
                    f'<svg width="100%" height="{h_svg}" viewBox="0 0 {w_svg} {h_svg}" '
                    f'preserveAspectRatio="none" '
                    f'style="display:block;margin:8px 0 4px;overflow:visible;">'
                    f'<defs><linearGradient id="{fill_id}" x1="0" y1="0" x2="0" y2="1">'
                    f'<stop offset="0%" stop-color="{spark_clr}" stop-opacity=".22"/>'
                    f'<stop offset="100%" stop-color="{spark_clr}" stop-opacity="0"/>'
                    f'</linearGradient></defs>'
                    f'<polyline points="{pts_fill}" fill="url(#{fill_id})" stroke="none"/>'
                    f'<polyline points="{pts}" fill="none" stroke="{spark_clr}" '
                    f'stroke-width="1.8" stroke-linejoin="round" stroke-linecap="round"/>'
                    f'<circle cx="{w_svg}" cy="{last_y}" r="3" fill="{spark_clr}" opacity=".9"/>'
                    f'</svg>'
                )
        except Exception:
            spark_svg = ""

        # ── Colores según dirección ─────────────────────────────
        prev_clr = "#3fbf8f" if chg_prev >= 0 else "#e2674a"
        prev_arr = "▲" if chg_prev >= 0 else "▼"
        open_clr = "#3fbf8f" if chg_open >= 0 else "#e2674a"
        open_arr = "▲" if chg_open >= 0 else "▼"
        has_open = pd_.get("day_open", 0) > 0
        pnl_val  = float(row_data["P&L $"])
        pnl_clr  = "#3fbf8f" if pnl_val >= 0 else "#e2674a"
        weight_w = min(100, int(float(row_data["Peso"]) * 100 * 4))  # scale for bar

        # RSI badge with background
        rsi_badge = ""
        if rsi is not None:
            if rsi_clr in ("#3fbf8f", "#8fd9bb"):
                rsi_bg = "63,191,143"
            elif rsi_clr == "#e2674a":
                rsi_bg = "226,103,74"
            else:
                rsi_bg = "143,139,130"
            rsi_badge = (
                f'<span style="background:rgba({rsi_bg},.12);'
                f'color:{rsi_clr};border:1px solid {rsi_clr}22;border-radius:5px;'
                f'padding:1px 7px;font-size:0.68rem;font-family:IBM Plex Mono,monospace;'
                f'font-weight:700;">{rsi_txt}</span>'
            )
        vol_badge = (
            f'<span style="color:#8f8b82;font-size:0.68rem;font-family:IBM Plex Mono,monospace;'
            f'background:rgba(236,232,223,0.04);border-radius:5px;padding:1px 6px;">{vol_txt}</span>'
            if vol_txt else ""
        )

        open_row = (
            f'<div style="font-size:0.68rem;color:{open_clr};font-family:IBM Plex Mono,monospace;'
            f'margin-top:1px;opacity:.85;">{open_arr} {abs(chg_open):.2%} '
            f'<span style="color:#6b6861;font-size:.6rem;">apertura</span></div>'
            if has_open else ""
        )

        badges_html = " ".join(b for b in [rsi_badge, chg1w_tag, sma_tag, vol_badge] if b)

        cards_html += (
            f'<div class="mp-card" style="background:{bg};border:1px solid {brd};border-radius:12px;'
            f'padding:16px 18px 14px;display:flex;flex-direction:column;gap:0;min-width:0;">'
            f'<div style="display:flex;justify-content:space-between;align-items:flex-start;margin-bottom:2px;">'
            f'<div>'
            f'<div style="font-family:IBM Plex Mono,monospace;font-weight:900;font-size:0.95rem;'
            f'color:#f2efe8;letter-spacing:0.2px;line-height:1;">{t}</div>'
            f'<div style="font-family:IBM Plex Mono,monospace;font-size:1.5rem;font-weight:700;'
            f'color:#f2efe8;line-height:1.1;margin-top:3px;letter-spacing:-1px;">'
            f'${price:,.2f}</div>'
            f'</div>'
            f'<div style="text-align:right;">'
            f'<div style="font-family:IBM Plex Mono,monospace;font-size:1.3rem;font-weight:700;'
            f'color:{prev_clr};line-height:1;">{prev_arr} {abs(chg_prev):.2%}</div>'
            f'<div style="font-size:0.6rem;color:#6b6861;margin-top:1px;font-family:IBM Plex Mono,monospace;">'
            f'vs cierre anterior</div>'
            f'{open_row}'
            f'</div>'
            f'</div>'
            f'{spark_svg}'
            f'<div style="height:1px;background:rgba(236,232,223,0.05);margin:4px 0;"></div>'
            f'<div style="display:flex;gap:6px;flex-wrap:wrap;align-items:center;margin-top:4px;">'
            f'{badges_html}'
            f'</div>'
            f'<div style="display:flex;justify-content:space-between;align-items:center;margin-top:8px;">'
            f'<div>'
            f'<div style="font-size:0.62rem;color:#6b6861;font-family:IBM Plex Mono,monospace;'
            f'text-transform:uppercase;letter-spacing:.5px;">P&amp;L</div>'
            f'<div style="font-family:IBM Plex Mono,monospace;font-weight:700;font-size:0.88rem;'
            f'color:{pnl_clr};">${pnl_val:+,.2f}</div>'
            f'</div>'
            f'<div style="text-align:right;">'
            f'<div style="font-size:0.62rem;color:#6b6861;font-family:IBM Plex Mono,monospace;'
            f'text-transform:uppercase;letter-spacing:.5px;">CARTERA</div>'
            f'<div style="font-family:IBM Plex Mono,monospace;font-weight:700;font-size:0.88rem;'
            f'color:#b4b0a6;">{float(row_data["Peso"]):.1%}</div>'
            f'</div>'
            f'</div>'
            f'<div style="height:3px;background:rgba(236,232,223,0.05);border-radius:2px;margin-top:6px;overflow:hidden;">'
            f'<div style="height:100%;width:{weight_w}%;background:linear-gradient(90deg,{clr},rgba(236,232,223,.1));'
            f'border-radius:2px;transition:width .4s ease;"></div>'
            f'</div>'
            f'</div>'
        )

    if _pulse_table_mode:
        # ── Modo tabla compacta ───────────────────────────────
        _tbl_rows = ""
        for _, _rd in df_live.iterrows():
            _tt   = str(_rd["Emisora"])
            _ppd  = pulse.get(_tt, {})
            _pc   = _ppd.get("change_vs_prev", _ppd.get("change_1d", 0.0)) or 0.0
            _pr   = _ppd.get("price", float(_rd["Precio"]))
            _rsi  = _ppd.get("rsi14")
            _pnl  = float(_rd["P&L $"])
            _pnlp = float(_rd["P&L %"])
            _peso = float(_rd["Peso"])
            _dc   = "#3fbf8f" if _pc >= 0 else "#e2674a"
            _pc_arr = "▲" if _pc >= 0 else "▼"
            _pnl_c = "#3fbf8f" if _pnl >= 0 else "#e2674a"
            _rsi_c = ("#e2674a" if (_rsi or 50) >= 70 else
                      "#3fbf8f" if (_rsi or 50) <= 30 else "#8f8b82")
            _rsi_s = f"{_rsi:.0f}" if _rsi else "—"
            _tbl_rows += f"""
<tr onmouseover="this.style.background='rgba(236,232,223,0.025)'"
    onmouseout="this.style.background='transparent'"
    style="border-bottom:1px solid rgba(236,232,223,0.04);transition:background .15s;">
  <td style="padding:10px 16px;font-family:IBM Plex Mono,monospace;font-weight:800;
             font-size:0.88rem;color:#6f9bd8;white-space:nowrap;">{_tt}</td>
  <td style="padding:10px 16px;font-family:IBM Plex Mono,monospace;font-weight:700;
             font-size:0.88rem;color:#f2efe8;white-space:nowrap;">${_pr:,.2f}</td>
  <td style="padding:10px 12px;font-family:IBM Plex Mono,monospace;font-size:0.88rem;
             font-weight:700;color:{_dc};white-space:nowrap;">
    {_pc_arr} {abs(_pc):.2%}</td>
  <td style="padding:10px 12px;font-family:IBM Plex Mono,monospace;font-size:0.84rem;
             font-weight:700;color:{_pnl_c};white-space:nowrap;">
    {_pnlp*100:+.2f}%</td>
  <td style="padding:10px 12px;font-family:IBM Plex Mono,monospace;font-size:0.84rem;
             font-weight:700;color:{_rsi_c};white-space:nowrap;">RSI {_rsi_s}</td>
  <td style="padding:10px 16px;min-width:110px;">
    <div style="display:flex;align-items:center;gap:7px;">
      <div style="flex:1;background:rgba(236,232,223,0.06);border-radius:3px;height:3px;">
        <div style="width:{min(100,_peso*100*4):.0f}%;height:100%;
                    background:#6f9bd8;border-radius:3px;"></div>
      </div>
      <span style="font-size:0.74rem;color:#8f8b82;font-family:IBM Plex Mono,monospace;
                   white-space:nowrap;">{_peso:.1%}</span>
    </div>
  </td>
</tr>"""
        _th2 = ("padding:9px 16px;text-align:left;font-family:IBM Plex Mono,monospace;"
                "font-size:0.67rem;font-weight:700;color:#6b6861;text-transform:uppercase;"
                "letter-spacing:.9px;border-bottom:1px solid rgba(236,232,223,0.07);"
                "background:rgba(236,232,223,0.025);white-space:nowrap;")
        st.markdown(f"""
<div style="border-radius:10px;overflow:hidden;border:1px solid rgba(236,232,223,0.07);
            margin-bottom:16px;">
  <table style="width:100%;border-collapse:collapse;">
    <thead><tr>
      <th style="{_th2}">Ticker</th>
      <th style="{_th2}">Precio</th>
      <th style="{_th2}">Hoy</th>
      <th style="{_th2}">P&amp;L</th>
      <th style="{_th2}">RSI</th>
      <th style="{_th2}">Peso</th>
    </tr></thead>
    <tbody>{_tbl_rows}</tbody>
  </table>
</div>
""", unsafe_allow_html=True)
    else:
        # ── Modo tarjetas (grid) ──────────────────────────────
        st.markdown(f"""
<div style="display:grid;grid-template-columns:repeat(auto-fill,minmax(220px,1fr));
            gap:14px;margin-bottom:16px;">
  {cards_html}
</div>
""", unsafe_allow_html=True)

    # SECCIÓN 4: TABLA DE POSICIONES
    # ═══════════════════════════════════════════════════════════
    st.markdown(
        "<div style='font-size:0.72rem;font-weight:700;letter-spacing:1.2px;"
        "color:#6f9bd8;text-transform:uppercase;font-family:IBM Plex Mono,monospace;"
        "margin:20px 0 10px;position:relative;padding-bottom:8px;"
        "border-bottom:1px solid rgba(236,232,223,0.07);'>"
        "MIS POSICIONES"
        "<div style='position:absolute;bottom:-1px;left:0;width:36px;height:2px;"
        "background:linear-gradient(90deg,#6f9bd8,rgba(111,155,216,0));border-radius:2px;'>"
        "</div></div>",
        unsafe_allow_html=True)

    # ── HTML table with inline mini-sparklines ────────────────
    _rows_pos = ""
    for _, _rd in df_live.iterrows():
        _t       = str(_rd["Emisora"])
        _pd      = pulse.get(_t, {})
        _spark   = [v for v in _pd.get("spark_prices", [])
                    if isinstance(v, (int, float)) and np.isfinite(v)]
        _price   = float(_rd["Precio"])
        _pnl_pct = float(_rd["P&L %"])
        _day_pct = float(_rd["Var. Día %"])
        _peso    = float(_rd["Peso"])
        _valor   = float(_rd["Valor"])
        _pnl_usd = float(_rd["P&L $"])
        _shares  = float(_rd["Títulos"])
        _avg     = float(_rd["Cto. Prom."])
        _drift   = float(_rd.get("Drift", 0) or 0)

        _pnl_rgb  = "63,191,143" if _pnl_pct >= 0 else "226,103,74"
        _pnl_clr  = "#3fbf8f"  if _pnl_pct >= 0 else "#e2674a"
        _day_clr  = "#3fbf8f"  if _day_pct >= 0 else "#e2674a"
        _day_arr  = "▲"        if _day_pct >= 0 else "▼"
        _drclr    = ("#3fbf8f" if _drift > 0.005 else
                     "#e2674a" if _drift < -0.005 else "#8f8b82")

        _mini = ""
        if len(_spark) >= 4:
            _ws, _hs = 80, 28
            _lo, _hi = min(_spark), max(_spark)
            _rng = _hi - _lo if _hi != _lo else 1.0
            _sc  = "#3fbf8f" if _day_pct >= 0 else "#e2674a"
            _fid = f"spf_{_t.replace('-','').replace('.','')}"
            _pts = " ".join(
                f"{i*(_ws/(len(_spark)-1)):.1f},{_hs-(_v-_lo)/_rng*(_hs-3):.1f}"
                for i, _v in enumerate(_spark))
            _pf  = f"0,{_hs} " + _pts + f" {_ws},{_hs}"
            _ly  = f"{_hs-(_spark[-1]-_lo)/_rng*(_hs-3):.1f}"
            _mini = (
                f'<svg width="{_ws}" height="{_hs}" viewBox="0 0 {_ws} {_hs}" '
                f'preserveAspectRatio="none">'
                f'<defs><linearGradient id="{_fid}" x1="0" y1="0" x2="0" y2="1">'
                f'<stop offset="0%" stop-color="{_sc}" stop-opacity=".18"/>'
                f'<stop offset="100%" stop-color="{_sc}" stop-opacity="0"/>'
                f'</linearGradient></defs>'
                f'<polygon points="{_pf}" fill="url(#{_fid})"/>'
                f'<polyline points="{_pts}" fill="none" stroke="{_sc}" '
                f'stroke-width="1.5" stroke-linejoin="round" stroke-linecap="round"/>'
                f'<circle cx="{_ws}" cy="{_ly}" r="2.5" fill="{_sc}"/>'
                f'</svg>'
            )

        _pw = min(100, _peso * 100 * 4)
        _rows_pos += f"""
<tr onmouseover="this.style.background='rgba(236,232,223,0.025)'"
    onmouseout="this.style.background='transparent'"
    style="border-bottom:1px solid rgba(236,232,223,0.04);transition:background .15s;">
  <td style="padding:12px 20px 12px 20px;white-space:nowrap;">
    <div style="font-family:IBM Plex Mono,monospace;font-weight:800;font-size:0.88rem;
                color:#6f9bd8;background:rgba(111,155,216,.1);
                border:1px solid rgba(111,155,216,.2);border-radius:6px;
                padding:3px 10px;display:inline-block;">{_t}</div>
    <div style="font-size:0.67rem;color:#6b6861;font-family:IBM Plex Mono,monospace;
                margin-top:3px;">{_shares:.4f} × ${_avg:,.2f}</div>
  </td>
  <td style="padding:10px 16px;">
    {_mini if _mini else '<div style="width:80px;height:28px;background:rgba(236,232,223,0.025);border-radius:4px;"></div>'}
  </td>
  <td style="padding:10px 16px;font-family:IBM Plex Mono,monospace;font-weight:700;
             font-size:0.9rem;color:#f2efe8;white-space:nowrap;">${_price:,.2f}</td>
  <td style="padding:10px 12px;white-space:nowrap;">
    <div style="background:rgba({_pnl_rgb},.1);color:{_pnl_clr};
                border:1px solid rgba({_pnl_rgb},.22);border-radius:20px;
                padding:3px 10px;font-family:IBM Plex Mono,monospace;
                font-size:0.82rem;font-weight:700;display:inline-block;">
      {_pnl_pct*100:+.2f}%</div>
    <div style="font-size:0.68rem;color:#6b6861;font-family:IBM Plex Mono,monospace;
                margin-top:2px;">${_pnl_usd:+,.2f}</div>
  </td>
  <td style="padding:10px 12px;font-family:IBM Plex Mono,monospace;font-size:0.86rem;
             font-weight:700;color:{_day_clr};white-space:nowrap;">
    {_day_arr} {abs(_day_pct*100):.2f}%</td>
  <td style="padding:10px 16px;font-family:IBM Plex Mono,monospace;font-size:0.86rem;
             color:#f2efe8;font-weight:600;white-space:nowrap;">${_valor:,.2f}</td>
  <td style="padding:10px 20px 10px 16px;min-width:130px;">
    <div style="display:flex;align-items:center;gap:8px;">
      <div style="flex:1;background:rgba(236,232,223,0.06);border-radius:4px;
                  height:4px;overflow:hidden;min-width:60px;">
        <div style="width:{_pw:.0f}%;height:100%;background:#6f9bd8;border-radius:4px;"></div>
      </div>
      <span style="font-family:IBM Plex Mono,monospace;font-size:0.76rem;color:#8f8b82;
                   white-space:nowrap;min-width:38px;text-align:right;">
        {_peso*100:.1f}%</span>
    </div>
  </td>
  <td style="padding:10px 20px 10px 12px;font-family:IBM Plex Mono,monospace;
             font-size:0.82rem;font-weight:600;color:{_drclr};white-space:nowrap;">
    {f'{_drift*100:+.1f}pp' if abs(_drift) > 0.001 else '—'}</td>
</tr>"""

    _th = ("padding:10px 16px;text-align:left;font-family:IBM Plex Mono,monospace;"
           "font-size:0.67rem;font-weight:700;color:#6b6861;text-transform:uppercase;"
           "letter-spacing:.9px;border-bottom:1px solid rgba(236,232,223,0.07);"
           "background:rgba(236,232,223,0.025);white-space:nowrap;")
    st.markdown(f"""
<div style="border-radius:20px;overflow:hidden;border:1px solid rgba(236,232,223,0.07);
            margin-bottom:8px;">
  <table style="width:100%;border-collapse:collapse;">
    <thead><tr>
      <th style="{_th}padding-left:20px;">Emisora</th>
      <th style="{_th}">Intradía</th>
      <th style="{_th}">Precio</th>
      <th style="{_th}padding-left:12px;">P&amp;L</th>
      <th style="{_th}padding-left:12px;">Hoy</th>
      <th style="{_th}">Valor</th>
      <th style="{_th}">Peso</th>
      <th style="{_th}padding-right:20px;">Drift</th>
    </tr></thead>
    <tbody>{_rows_pos}</tbody>
  </table>
</div>
""", unsafe_allow_html=True)

    # ═══════════════════════════════════════════════════════════
    # SECCIÓN 4.5: EARNINGS CALENDAR + DIVIDENDOS
    # ═══════════════════════════════════════════════════════════
    section("PRÓXIMOS EVENTOS")
    _evts = fetch_events_data(tuple(sorted(tickers)))
    _today = _today_dt().date()
    _col_earn, _col_div = st.columns(2, gap="small")

    with _col_earn:
        st.markdown(
            "<div style='font-size:0.7rem;font-weight:700;color:#b4b0a6;"
            "letter-spacing:1px;text-transform:uppercase;font-family:IBM Plex Mono,monospace;"
            "margin-bottom:10px;'>📅 Earnings</div>",
            unsafe_allow_html=True,
        )
        _earn_rows = []
        for _t, _ev in _evts.items():
            _ne = _ev.get("next_earnings")
            if _ne is None:
                continue
            try:
                _nd = _ne.date() if hasattr(_ne, "date") else _ne
                _days = (_nd - _today).days
                _earn_rows.append((_t, _nd, _days))
            except Exception:
                pass
        _earn_rows.sort(key=lambda x: x[2])
        if _earn_rows:
            for _et, _ed, _dd in _earn_rows:
                if _dd < -7:
                    continue
                if _dd < 0:
                    _clr, _badge = "#6b6861", f"Hace {abs(_dd)}d"
                elif _dd == 0:
                    _clr, _badge = "#e2674a", "¡Hoy!"
                elif _dd <= 7:
                    _clr, _badge = "#e3b23c", f"En {_dd}d"
                else:
                    _clr, _badge = "#6f9bd8", f"En {_dd}d"
                st.markdown(
                    f"<div style='display:flex;justify-content:space-between;"
                    f"align-items:center;padding:8px 12px;"
                    f"background:rgba(236,232,223,0.03);border-radius:10px;"
                    f"border:1px solid rgba(236,232,223,0.06);margin-bottom:5px;'>"
                    f"<span style='font-family:IBM Plex Mono,monospace;font-size:0.82rem;"
                    f"color:#f2efe8;font-weight:600;'>{_et}</span>"
                    f"<div style='text-align:right;'>"
                    f"<div style='font-family:IBM Plex Mono,monospace;font-size:0.78rem;"
                    f"color:{_clr};font-weight:700;'>{_badge}</div>"
                    f"<div style='font-size:0.62rem;color:#6b6861;'>"
                    f"{_ed.strftime('%d %b %Y')}</div></div></div>",
                    unsafe_allow_html=True,
                )
        else:
            st.caption("Sin earnings próximos disponibles.")

    with _col_div:
        st.markdown(
            "<div style='font-size:0.7rem;font-weight:700;color:#b4b0a6;"
            "letter-spacing:1px;text-transform:uppercase;font-family:IBM Plex Mono,monospace;"
            "margin-bottom:10px;'>💰 Dividendos</div>",
            unsafe_allow_html=True,
        )
        _div_rows = [(t, e) for t, e in _evts.items() if e.get("annual_div", 0) > 0]
        _total_annual_income = 0.0
        if _div_rows:
            for _dt, _de in _div_rows:
                _dy   = _de.get("div_yield", 0) * 100
                _ann  = _de.get("annual_div", 0)
                _ex   = _de.get("next_ex_date")
                _ex_s = _ex.strftime("%d %b") if _ex else "—"
                _sh   = float(hdf.loc[hdf["Ticker"] == _dt, "Shares"].sum()) if not hdf.empty else 0
                _inc  = _sh * _ann
                _total_annual_income += _inc
                st.markdown(
                    f"<div style='padding:8px 12px;background:rgba(236,232,223,0.03);"
                    f"border-radius:10px;border:1px solid rgba(236,232,223,0.06);"
                    f"margin-bottom:5px;'>"
                    f"<div style='display:flex;justify-content:space-between;'>"
                    f"<span style='font-family:IBM Plex Mono,monospace;font-size:0.82rem;"
                    f"color:#f2efe8;font-weight:600;'>{_dt}</span>"
                    f"<span style='font-family:IBM Plex Mono,monospace;font-size:0.82rem;"
                    f"color:#3fbf8f;font-weight:700;'>{_dy:.2f}%</span></div>"
                    f"<div style='display:flex;gap:14px;margin-top:3px;'>"
                    f"<span style='font-size:0.65rem;color:#6b6861;'>${_ann:.2f}/acción</span>"
                    f"<span style='font-size:0.65rem;color:#6b6861;'>Ex-div: {_ex_s}</span>"
                    + (f"<span style='font-size:0.65rem;color:#8f8b82;'>Ingreso: ${_inc:.2f}/año</span>" if _inc > 0 else "")
                    + f"</div></div>",
                    unsafe_allow_html=True,
                )
            if _total_annual_income > 0:
                st.markdown(
                    f"<div style='margin-top:6px;padding:6px 12px;"
                    f"background:rgba(63,191,143,0.06);border-radius:8px;"
                    f"border:1px solid rgba(63,191,143,0.15);font-family:IBM Plex Mono,monospace;"
                    f"font-size:0.75rem;color:#3fbf8f;'>"
                    f"Total ingreso anual: <b>${_total_annual_income:.2f}</b></div>",
                    unsafe_allow_html=True,
                )
        else:
            st.caption("Ninguna posición paga dividendos.")

    # ═══════════════════════════════════════════════════════════
    # SECCIÓN 5: ACTIVIDAD RECIENTE (HTML auto-contenido)
    # ═══════════════════════════════════════════════════════════
    txns = transactions_df()
    if not txns.empty:
        recent = _sort_txns(txns).iloc[::-1].head(6)
        _act_style = {   # tipo: (color, rgb, icono, signo)
            "BUY":        ("#3fbf8f", "63,191,143",  "↑", "+"),
            "SELL":       ("#e2674a", "226,103,74",  "↓", "-"),
            "ADJUSTMENT": ("#e3b23c", "227,178,60",  "⟳", ""),
            "DIVIDEND":   ("#7cc4d8", "124,196,216", "$", "+"),
            "DEPOSIT":    ("#6f9bd8", "111,155,216", "⇣", "+"),
            "WITHDRAW":   ("#b59cf0", "181,156,240", "⇡", "-"),
        }
        rows_html = ""
        for _, r in recent.iterrows():
            _tp     = str(r["Type"]).upper()
            clr, bg_rgb, icon, sign = _act_style.get(_tp, _act_style["BUY"])
            _sh, _px = float(r["Shares"]), float(r["Price"])
            is_cash = _tp in _CASH_TYPES
            monto   = _txn_amount(_sh, _px) if is_cash else _sh * _px
            tipo    = TXN_LABELS.get(_tp, _tp)
            notes_s = f" · {r['Notes']}" if str(r.get("Notes","")).strip() else ""
            _detail = (tipo if is_cash else
                       f"{tipo} · {_sh:.4f} @ ${_px:.2f}" if _tp != "ADJUSTMENT" else
                       f"{tipo} · {_sh:.4f} títulos · costo ${_px:.2f}")
            if _tp == "ADJUSTMENT":
                monto = _sh * _px
            rows_html += f"""
<div style="display:flex;justify-content:space-between;align-items:center;
            padding:10px 0;border-bottom:1px solid rgba(236,232,223,0.04);">
  <div style="display:flex;align-items:center;gap:12px;">
    <div style="width:30px;height:30px;border-radius:50%;flex-shrink:0;
                background:rgba({bg_rgb},0.12);display:flex;align-items:center;
                justify-content:center;font-size:1rem;color:{clr};font-weight:700;">{icon}</div>
    <div>
      <span style="font-family:IBM Plex Mono,monospace;font-weight:700;color:#f2efe8;
                   font-size:0.88rem;">{r["Ticker"]}</span>
      <span style="font-size:0.76rem;color:#8f8b82;margin-left:8px;">
        {_detail}{notes_s}
      </span>
    </div>
  </div>
  <div style="text-align:right;flex-shrink:0;">
    <div style="font-family:IBM Plex Mono,monospace;font-weight:700;color:{clr};
                font-size:0.88rem;">{sign}${monto:,.2f}</div>
    <div style="font-size:0.7rem;color:#4a4844;">{r["Date"].date()}</div>
  </div>
</div>"""

        st.markdown(f"""
<div style="margin-top:16px;">
  <div style="font-size:0.72rem;font-weight:700;letter-spacing:1.2px;color:#6f9bd8;
              text-transform:uppercase;font-family:IBM Plex Mono,monospace;margin-bottom:12px;
              position:relative;padding-bottom:8px;border-bottom:1px solid rgba(236,232,223,0.07);">
    ACTIVIDAD RECIENTE
    <div style="position:absolute;bottom:-1px;left:0;width:36px;height:2px;
                background:linear-gradient(90deg,#6f9bd8,rgba(111,155,216,0));border-radius:2px;"></div>
  </div>
  <div style="background:rgba(18,21,20,0.6);border:1px solid rgba(236,232,223,0.07);
              border-radius:12px;padding:4px 20px 4px;
              box-shadow:0 4px 24px rgba(0,0,0,0.2);">
    {rows_html}
  </div>
</div>
""", unsafe_allow_html=True)

# ─────────────────────────────────────────────────────────────
# CSV BACKUP / RESTORE
# ─────────────────────────────────────────────────────────────

CSV_COLUMNS = ["Ticker", "Type", "Shares", "Price", "Date", "Notes"]

def transactions_to_csv(txns: list[dict]) -> str:
    if not txns:
        return ",".join(CSV_COLUMNS) + "\n"
    df = pd.DataFrame(txns)
    for col in CSV_COLUMNS:
        if col not in df.columns:
            df[col] = ""
    return df[CSV_COLUMNS].to_csv(index=False)


def csv_rebalance_to_transactions(content: bytes, txn_date: str | None = None) -> tuple[list[dict], list[str]]:
    """
    Convierte el CSV del plan de rebalanceo (generado por _render_rebalance_result)
    en transacciones para el log.

    Columnas esperadas del CSV de rebalanceo:
      Ticker, Acción (BUY/SELL/HOLD), Precio, Acciones, Delta ($), ...

    Las filas con Acción=HOLD se ignoran automáticamente.
    """
    try:
        df = pd.read_csv(pd.io.common.BytesIO(content))
    except Exception as e:
        return [], [f"No se pudo leer el CSV: {e}"]

    # Normalizar nombres de columna
    df.columns = [c.strip() for c in df.columns]
    col_map = {c.lower(): c for c in df.columns}

    # Detectar columnas con varios nombres posibles
    def _find_col(candidates):
        for c in candidates:
            if c in col_map:
                return col_map[c]
        return None

    ticker_col  = _find_col(["ticker", "emisora", "symbol", "activo"])
    action_col  = _find_col(["acción", "accion", "action", "tipo", "type", "operación", "operacion"])
    price_col   = _find_col(["precio", "price", "precio merc.", "precio merc"])
    shares_col  = _find_col(["acciones", "shares", "títulos", "titulos", "qty"])

    missing = []
    if not ticker_col:  missing.append("Ticker")
    if not action_col:  missing.append("Acción/Action")
    if not price_col:   missing.append("Precio/Price")
    if not shares_col:  missing.append("Acciones/Shares")

    if missing:
        return [], [f"Columnas no encontradas: {', '.join(missing)}. "
                    f"Columnas disponibles: {', '.join(df.columns.tolist())}"]

    use_date = txn_date or str(_today_mx())
    errors, rows = [], []

    for i, row in df.iterrows():
        line = i + 2

        ticker = str(row[ticker_col]).strip().upper()
        if not ticker or ticker == "NAN":
            continue

        action_raw = str(row[action_col]).strip().upper()
        if action_raw in ("HOLD", "—", "-", ""):
            continue  # ignorar silenciosamente

        if action_raw in ("BUY", "COMPRA", "COMPRAR", "B", "C", "1"):
            txn_type = "BUY"
        elif action_raw in ("SELL", "VENTA", "VENDER", "S", "V", "-1"):
            txn_type = "SELL"
        else:
            errors.append(f"Fila {line}: Acción '{action_raw}' no reconocida, omitida.")
            continue

        try:
            shares = abs(float(str(row[shares_col]).replace(",", "").replace("$", "")))
            if shares < 1e-6:
                errors.append(f"Fila {line}: {ticker} — acciones = 0, omitida.")
                continue
        except Exception:
            errors.append(f"Fila {line}: {ticker} — valor de acciones inválido, omitida.")
            continue

        try:
            price = abs(float(str(row[price_col]).replace(",", "").replace("$", "")))
        except Exception:
            errors.append(f"Fila {line}: {ticker} — precio inválido, se usará 0.")
            price = 0.0

        rows.append({
            "Ticker": ticker,
            "Type":   txn_type,
            "Shares": round(shares, 8),
            "Price":  round(price, 4),
            "Date":   use_date,
            "Notes":  "Importado desde plan de rebalanceo",
        })

    return rows, errors


_TYPE_ALIASES = {
    **{k: "BUY"  for k in ("BUY", "COMPRA", "C", "B", "1")},
    **{k: "SELL" for k in ("SELL", "VENTA", "V", "S", "-1")},
    **{k: "ADJUSTMENT" for k in ("ADJUSTMENT", "AJUSTE", "ADJ")},
    **{k: "DIVIDEND"   for k in ("DIVIDEND", "DIVIDENDO", "DIV")},
    **{k: "DEPOSIT"    for k in ("DEPOSIT", "DEPOSITO", "DEPÓSITO")},
    **{k: "WITHDRAW"   for k in ("WITHDRAW", "RETIRO", "WITHDRAWAL")},
}


def csv_to_transactions(content: bytes) -> tuple[list[dict], list[str]]:
    try:
        df = pd.read_csv(pd.io.common.BytesIO(content))
    except Exception as e:
        return [], [f"No se pudo leer el CSV: {e}"]

    df.columns = [c.strip() for c in df.columns]
    rename_map = {
        "ticker":"Ticker","symbol":"Ticker","emisora":"Ticker",
        "type":"Type","tipo":"Type","accion":"Type","acción":"Type",
        "shares":"Shares","titulos":"Shares","títulos":"Shares","cantidad":"Shares","qty":"Shares",
        "price":"Price","precio":"Price","costo":"Price","avgcost":"Price","avg_cost":"Price",
        "date":"Date","fecha":"Date",
        "notes":"Notes","notas":"Notes","nota":"Notes",
    }
    df.rename(columns={c: rename_map.get(c.lower(), c) for c in df.columns}, inplace=True)

    errors, rows = [], []
    for i, row in df.iterrows():
        line = i + 2
        ticker = str(row.get("Ticker","")).strip().upper()
        if not ticker or ticker == "NAN":
            errors.append(f"Fila {line}: Ticker vacío, omitida.")
            continue
        raw_type = str(row.get("Type","BUY")).strip().upper()
        if raw_type in ("", "NAN"):
            raw_type = "BUY"
        txn_type = _TYPE_ALIASES.get(raw_type)
        if txn_type is None:
            errors.append(f"Fila {line}: tipo '{raw_type}' no reconocido, omitida."); continue
        try:
            shares = float(str(row.get("Shares",0)).replace(",", "") or 0)
            if shares != shares:   # NaN
                shares = 0.0
            if shares < 0 or (shares == 0 and txn_type not in _CASH_TYPES):
                errors.append(f"Fila {line}: Shares ≤ 0, omitida."); continue
        except Exception:
            errors.append(f"Fila {line}: Shares inválido, omitida."); continue
        try:
            price = float(str(row.get("Price",0)).replace("$","").replace(",",""))
        except Exception:
            price = 0.0
        try:
            parsed = pd.to_datetime(str(row.get("Date","")), errors="coerce")
            txn_date = parsed.strftime("%Y-%m-%d") if pd.notna(parsed) else str(_today_mx())
        except Exception:
            txn_date = str(_today_mx())
        notes = str(row.get("Notes","")).strip()
        if notes.lower() == "nan": notes = ""
        rows.append({"Ticker":ticker,"Type":txn_type,"Shares":shares,
                     "Price":price,"Date":txn_date,"Notes":notes})
    return rows, errors


def _logo_url(ticker: str) -> str:
    """URL del logo para usar en st.column_config.ImageColumn."""
    return f"https://assets.parqet.com/logos/symbol/{ticker.upper()}"


def _render_splits_panel() -> None:
    section("SPLITS DE ACCIONES")
    st.caption(
        "La app detecta los splits con yfinance y convierte tus transacciones anteriores a "
        "unidades post-split **solo al calcular**: tu log guardado no se modifica. "
        "Si yfinance no trae un split (o lo trae mal), agrégalo abajo; se combina con lo "
        "detectado sin duplicarse.")
    raw = transactions_df()
    if raw.empty:
        st.info("Agrega transacciones primero.")
        return
    adj = adjusted_transactions_df()
    info = adj.attrs.get("split_info", [])
    if info:
        st.dataframe(
            pd.DataFrame([{
                "Ticker": r["Ticker"], "Fecha": r["Date"].strftime("%Y-%m-%d"),
                "Split": _split_label(r["Factor"]), "Fuente": r["Source"],
                "Transacciones ajustadas": r["Txns"],
            } for r in info]),
            hide_index=True, width="stretch")
    else:
        st.success("Ningún split afecta tus transacciones: no se ajustó nada.")
    missing = st.session_state.get("_splits_unavailable") or []
    if missing:
        st.warning("Sin datos de splits de yfinance para: " + ", ".join(missing)
                   + ". Si alguno tuvo un split, agrégalo en la tabla manual.")

    section("TABLA MANUAL (RESPALDO)")
    st.caption(
        "Factor = títulos nuevos por cada título viejo: **8** para un split 8:1, **0.1** para un "
        "split inverso 1:10. Si yfinance ya trae ese split en la misma fecha, el manual lo "
        "corrige; con factor **1** se desactiva ese split detectado (p. ej. si ya editaste a mano "
        "esas transacciones a unidades post-split).")
    cur = st.session_state.get("manual_splits") or []
    base = pd.DataFrame(cur if cur else [], columns=["Ticker", "Date", "Factor"])
    base["Date"] = pd.to_datetime(base["Date"], errors="coerce")
    ed = st.data_editor(
        base, num_rows="dynamic", width="stretch", key="manual_splits_editor",
        column_config={
            "Ticker": st.column_config.TextColumn("Ticker", width="small"),
            "Date":   st.column_config.DateColumn("Fecha del split"),
            "Factor": st.column_config.NumberColumn("Factor", min_value=0.0001, format="%.4f"),
        })
    if st.button("💾 Guardar splits manuales", key="save_manual_splits", width="stretch"):
        rows, bad = [], 0
        for _, r in ed.iterrows():
            t = str(r.get("Ticker") or "").strip().upper()
            if not t and pd.isna(r.get("Date")) and pd.isna(r.get("Factor")):
                continue
            try:
                f = float(r.get("Factor"))
                ok = bool(t) and pd.notna(r.get("Date")) and np.isfinite(f) and f > 0
            except Exception:
                ok = False
            if ok:
                rows.append({"Ticker": t, "Date": pd.Timestamp(r["Date"]).strftime("%Y-%m-%d"),
                             "Factor": f})
            else:
                bad += 1
        st.session_state["manual_splits"] = rows
        st.session_state.pop("manual_splits_editor", None)
        st.session_state["_flash"] = ("✅ Splits manuales guardados"
                                      + (f" ({bad} fila{'s' if bad != 1 else ''} incompleta"
                                         f"{'s' if bad != 1 else ''} omitida{'s' if bad != 1 else ''})."
                                         if bad else "."))
        st.rerun()


def tab_editor() -> None:
    _render_split_notice()
    # ── Layout: panel izquierdo (archivos + nueva txn) | derecho (log + pesos) ──
    col_left, col_right = st.columns([1, 2], gap="large")

    with col_left:
        # ── Gestión de archivos ───────────────────────────────
        section("GESTIÓN DE ARCHIVOS")
        saved = list_portfolios()
        sel   = st.selectbox("Portafolio:", ["── Nuevo ──"] + saved)
        c1, c2 = st.columns(2)
        with c1:
            if st.button("📂 Cargar", width="stretch"):
                if sel != "── Nuevo ──":
                    data = load_portfolio(sel)
                    if data:
                        apply_portfolio_data(data, sel)
                        st.session_state["_flash"] = f"📂 Cargado: {sel}"
                        st.rerun()
        with c2:
            with st.popover("🗑️ Eliminar", width="stretch",
                            disabled=(sel == "── Nuevo ──")):
                st.warning(f"¿Eliminar **{sel}** definitivamente? También se borra de GitHub.")
                if st.button("Sí, eliminar", type="primary", key="confirm_del_pf"):
                    delete_portfolio(sel)
                    if st.session_state.get("portfolio_name") == sel:
                        st.session_state["portfolio_name"] = ""   # evita que el autoguardado lo recree
                    st.session_state["_flash"] = f"🗑️ Eliminado: {sel}"
                    st.rerun()

        st.divider()
        if "pname_in" not in st.session_state:
            st.session_state["pname_in"] = st.session_state.get("portfolio_name", "")
        pname       = st.text_input("Nombre:", key="pname_in")
        bench_input = st.text_input("Benchmark:", value=st.session_state.get("benchmark","SPY"))
        if st.button("💾 Guardar", width="stretch", type="primary"):
            if pname.strip():
                st.session_state["portfolio_name"] = pname.strip()
                st.session_state["benchmark"]      = bench_input.strip().upper()
                save_portfolio(
                    name=pname.strip(),
                    transactions=st.session_state.get("transactions", []),
                    target_weights=st.session_state.get("target_weights", {}),
                    benchmark=bench_input.strip().upper(),
                )
                st.session_state["_last_saved_fp"] = _txns_fingerprint(_persisted_state())
                _remember_last_portfolio(pname.strip())
                st.success("Guardado ✓ — a partir de ahora los cambios se guardan solos.")
            else:
                st.warning("Ingresa un nombre primero.")
        if st.session_state.get("portfolio_name"):
            _saved_at = st.session_state.get("_last_saved_at")
            st.caption("☁️ Guardado automático activo"
                       + (f" · último guardado {_saved_at}" if _saved_at else ""))
        else:
            st.caption("⚠️ Ponle nombre y presiona Guardar: sin nombre los cambios no se guardan.")

        st.divider()

        # ── Backup / Restore CSV ──────────────────────────────
        section("BACKUP / RESTAURAR")

        # Export
        txns_now = st.session_state.get("transactions", [])
        if txns_now:
            csv_bytes = transactions_to_csv(txns_now).encode("utf-8")
            pname_dl  = st.session_state.get("portfolio_name", "portafolio") or "portafolio"
            st.download_button(
                label="⬇️  Exportar transacciones (.csv)",
                data=csv_bytes,
                file_name=f"{pname_dl}_txns_{datetime.now().strftime('%Y%m%d')}.csv",
                mime="text/csv",
                width="stretch",
                help="Guarda una copia de seguridad de todas tus transacciones.",
            )
        else:
            st.caption("Sin transacciones que exportar.")

        # Import
        uploaded = st.file_uploader(
            "📤 Importar CSV de transacciones:",
            type=["csv"],
            key="csv_uploader",
            help=(
                "Columnas esperadas: Ticker, Type (BUY/SELL), Shares, Price, Date, Notes.\n"
                "También acepta variantes en español: Emisora, Tipo, Títulos, Precio, Fecha."
            ),
        )
        if uploaded is not None:
            import_mode = st.radio(
                "Al importar:",
                ["Reemplazar todo el log", "Añadir al log existente"],
                horizontal=True,
                key="csv_import_mode",
            )
            if st.button("📥 Confirmar importación", width="stretch", type="primary",
                         key="csv_confirm"):
                new_txns, errs = csv_to_transactions(uploaded.read())

                if errs:
                    for e in errs[:5]:
                        st.warning(e)
                    if len(errs) > 5:
                        st.warning(f"… y {len(errs)-5} advertencias más.")

                if new_txns:
                    _push_undo("importar CSV")
                    if import_mode == "Reemplazar todo el log":
                        st.session_state["transactions"] = new_txns
                        st.success(f"✅ {len(new_txns)} transacciones importadas (log reemplazado).")
                    else:
                        existing = st.session_state.get("transactions", [])
                        st.session_state["transactions"] = existing + new_txns
                        st.success(
                            f"✅ {len(new_txns)} transacciones añadidas "
                            f"(total: {len(existing)+len(new_txns)})."
                        )
                    st.rerun()
                else:
                    st.error("No se importó ninguna fila válida. Revisa el formato del CSV.")

        # ── Importar desde plan de rebalanceo ────────────────
        st.divider()
        section("IMPORTAR PLAN DE REBALANCEO")
        st.caption(
            "Sube el CSV que descargaste desde la pestaña **Rebalanceo** "
            "para registrar todas las operaciones en el log automáticamente."
        )

        reb_file = st.file_uploader(
            "📋 CSV del plan de rebalanceo:",
            type=["csv"],
            key="reb_csv_uploader",
            help="El archivo que descargaste con el botón '⬇️ Descargar plan (.csv)'",
        )

        if reb_file is not None:
            # Preview rápida del archivo
            preview_bytes = reb_file.read()
            reb_file.seek(0) if hasattr(reb_file, "seek") else None

            try:
                preview_df = pd.read_csv(pd.io.common.BytesIO(preview_bytes))
                st.caption(f"Archivo leído: {len(preview_df)} filas, columnas: {', '.join(preview_df.columns.tolist())}")
            except Exception:
                st.warning("No se pudo previsualizar el archivo.")

            reb_date = st.date_input(
                "Fecha de ejecución de las operaciones:",
                value=_today_mx(),
                key="reb_import_date",
                help="Fecha en que ejecutaste las órdenes en tu broker.",
            )

            if st.button("📥 Importar al log de transacciones", type="primary",
                         width="stretch", key="reb_import_btn"):
                new_txns, errs = csv_rebalance_to_transactions(
                    preview_bytes, txn_date=str(reb_date)
                )

                if errs:
                    for e_msg in errs[:5]:
                        st.warning(e_msg)
                    if len(errs) > 5:
                        st.warning(f"… y {len(errs)-5} advertencias más.")

                if new_txns:
                    _push_undo("importar plan de rebalanceo")
                    existing = st.session_state.get("transactions", [])
                    st.session_state["transactions"] = existing + new_txns
                    st.success(
                        f"✅ {len(new_txns)} operación(es) del rebalanceo añadidas al log. "
                        f"Total de transacciones: {len(existing) + len(new_txns)}."
                    )
                    # Mostrar preview de lo que se importó
                    preview_imported = pd.DataFrame(new_txns)
                    st.dataframe(
                        preview_imported,
                        column_config={
                            "Ticker": st.column_config.TextColumn("Ticker", width="small"),
                            "Type":   st.column_config.TextColumn("Tipo",   width="small"),
                            "Shares": st.column_config.NumberColumn("Acciones", format="%.5f"),
                            "Price":  st.column_config.NumberColumn("Precio",   format="$%.2f"),
                            "Date":   st.column_config.TextColumn("Fecha"),
                            "Notes":  st.column_config.TextColumn("Notas"),
                        },
                        hide_index=True,
                        width="stretch",
                    )
                    st.rerun()
                else:
                    st.error(
                        "No se pudo importar ninguna operación. "
                        "Verifica que el archivo sea el CSV del plan de rebalanceo."
                    )

        st.divider()

        # ── Formulario nueva transacción ──────────────────────
        section("REGISTRAR TRANSACCIÓN")
        _form_types = {"Compra 🟢": "BUY", "Venta 🔴": "SELL", "Dividendo 💵": "DIVIDEND",
                       "Depósito ⇣": "DEPOSIT", "Retiro ⇡": "WITHDRAW"}
        txn_type_lbl = st.radio("Tipo:", list(_form_types), horizontal=True, key="txn_type")
        tipo    = _form_types[txn_type_lbl]
        is_sell = tipo == "SELL"
        is_cash = tipo in _CASH_TYPES

        pos_now = holdings_df()
        held_list = pos_now["Ticker"].tolist() if not pos_now.empty else []
        if tipo in ("DEPOSIT", "WITHDRAW"):
            txn_ticker = CASH_TICKER
            st.caption("Movimiento de efectivo en tu cuenta del broker (no afecta posiciones).")
        else:
            # Tus posiciones primero; también se puede escribir cualquier ticker
            opts = list(dict.fromkeys(held_list + UNIVERSE))
            txn_ticker = st.selectbox(
                "Ticker:", opts, key="txn_ticker", accept_new_options=True,
                help="Escribe cualquier símbolo de Yahoo Finance si no aparece en la lista.",
            )
            txn_ticker = (txn_ticker or "").strip().upper()
            if txn_ticker.endswith(".MX"):
                st.warning("⚠️ Los tickers .MX cotizan en **pesos** y el portafolio suma todo "
                           "en dólares: el valor y el P&L de esta posición saldrían mezclados. "
                           "Si existe, usa el ADR o ETF en dólares.")

        pos_row      = pos_now[pos_now["Ticker"] == txn_ticker] if not pos_now.empty else pd.DataFrame()
        owned_now    = float(pos_row["Shares"].iloc[0]) if not pos_row.empty else 0.0

        if is_sell and owned_now > 0:
            st.markdown(
                f"<div style='font-size:0.72rem;color:#8f8b82;font-family:IBM Plex Mono,monospace;"
                f"margin-bottom:4px;'>Tienes <b style='color:#f2efe8'>{owned_now:.6f}</b> títulos — venta rápida:</div>",
                unsafe_allow_html=True)
            qb1, qb2, qb3, qb4 = st.columns(4)
            pcts = [(qb1,"25%",0.25),(qb2,"50%",0.50),(qb3,"75%",0.75),(qb4,"100% 🔴",1.0)]
            for col, label, pct in pcts:
                with col:
                    if st.button(label, key=f"qsell_{pct}", width="stretch"):
                        st.session_state["_txn_sh_val"] = round(owned_now * pct, 8)
                        st.rerun()

        # Tras confirmar: limpiar campos (debe hacerse antes de crear los widgets)
        if st.session_state.pop("_txn_reset", False):
            st.session_state["txn_sh"] = 0.0
            st.session_state["txn_px"] = 0.0
            st.session_state["txn_amt"] = 0.0
            st.session_state["txn_notes"] = ""
        # Los botones rápidos escriben directo en el estado del campo (antes de crearlo)
        if "_txn_sh_val" in st.session_state:
            st.session_state["txn_sh"] = float(st.session_state.pop("_txn_sh_val"))
        if "_txn_px_val" in st.session_state:
            st.session_state["txn_px"] = float(st.session_state.pop("_txn_px_val"))

        if is_cash:
            txn_shares = 0.0
            txn_price = st.number_input("Monto ($USD):", min_value=0.0, step=1.0,
                                        format="%.2f", key="txn_amt")
        else:
            tc1, tc2 = st.columns(2)
            with tc1:
                txn_shares = st.number_input("Títulos:", min_value=0.0, step=0.001,
                                             format="%.6f", key="txn_sh")
            with tc2:
                txn_price = st.number_input("Precio ($):", min_value=0.0, step=0.01,
                                            format="%.4f", key="txn_px")
            live_px = fetch_live_prices((txn_ticker,)).get(txn_ticker, {}).get("price", 0) \
                if txn_ticker else 0
            if live_px > 0:
                if st.button(f"↧ Usar precio de mercado (${live_px:,.2f})", key="txn_use_mkt"):
                    st.session_state["_txn_px_val"] = round(float(live_px), 4)
                    st.rerun()
        txn_date  = st.date_input("Fecha:", value=_today_mx(), key="txn_dt")
        txn_notes = st.text_input("Notas (opcional):", key="txn_notes")

        # Preview del impacto ANTES de confirmar
        monto = txn_price if is_cash else txn_shares * txn_price
        if monto > 0:
            color_prev = {"BUY": "#3fbf8f", "SELL": "#e2674a", "DIVIDEND": "#7cc4d8",
                          "DEPOSIT": "#6f9bd8", "WITHDRAW": "#b59cf0"}[tipo]
            pct_pos = f" ({txn_shares/owned_now:.0%} de tu posición)" if is_sell and owned_now > 0 else ""
            _what = (f"{TXN_LABELS[tipo]} de <b style='color:#f2efe8'>{txn_ticker}</b>" if tipo == "DIVIDEND"
                     else TXN_LABELS[tipo] if is_cash
                     else f"{TXN_LABELS[tipo]} &nbsp;·&nbsp; {txn_shares:.6f} títulos de "
                          f"<b style='color:#f2efe8'>{txn_ticker}</b>{pct_pos} &nbsp;·&nbsp; @ ${txn_price:.4f}")
            st.markdown(f"""
<div style="background:rgba(236,232,223,0.04);border-radius:10px;
            padding:12px 14px;margin-top:8px;font-family:IBM Plex Mono,monospace;
            font-size:0.85rem;border:1px solid rgba(236,232,223,0.07);">
  <span style="color:{color_prev};font-weight:700;">{_what}</span>
  <br><span style="color:#b4b0a6;">Monto total: </span>
  <b style="color:{color_prev};">${monto:,.2f}</b>
</div>""", unsafe_allow_html=True)

        if st.button("✅ Confirmar Transacción", width="stretch", type="primary"):
            valid = txn_ticker and (monto > 0 if is_cash else (txn_shares > 0 and txn_price > 0))
            if valid:
                if is_sell:
                    # Tolerancia para permitir vender exactamente lo que se tiene
                    if txn_shares > owned_now + 1e-4:
                        st.error(
                            f"No puedes vender {txn_shares:.6f} de {txn_ticker}. "
                            f"Solo tienes {owned_now:.6f} títulos. "
                            f"Usa el botón **100%** para liquidar la posición completa."
                        )
                        st.stop()
                    if abs(txn_shares - owned_now) < 1e-4:
                        txn_shares = owned_now

                txns = list(st.session_state.get("transactions", []))
                txns.append({
                    "Ticker": txn_ticker,
                    "Type":   tipo,
                    "Shares": txn_shares,
                    "Price":  txn_price,
                    "Date":   str(txn_date),
                    "Notes":  txn_notes.strip(),
                })
                st.session_state["transactions"] = txns
                st.session_state["_flash"] = (
                    f"✅ {TXN_LABELS[tipo]}: ${monto:,.2f}" if is_cash
                    else f"✅ {TXN_LABELS[tipo]}: {txn_shares:.6f} × {txn_ticker} @ ${txn_price:.4f}")
                st.session_state["_txn_reset"] = True
                st.rerun()
            else:
                st.warning("Completa todos los campos (títulos y precio > 0, o monto > 0).")


    # ── Panel derecho ─────────────────────────────────────────
    with col_right:
        sub_tab_txn, sub_tab_pos, sub_tab_sync, sub_tab_tw, sub_tab_split = st.tabs(
            ["📋 Log de Transacciones", "📊 Posiciones Actuales",
             "🔄 Sincronizar con Broker", "🎯 Pesos Objetivo", "✂️ Splits"]
        )

        # ── Sub-tab: Log de transacciones ─────────────────────
        with sub_tab_txn:
            txns_df = transactions_df()
            if txns_df.empty:
                st.info("Sin transacciones. Usa el formulario izquierdo para agregar.")
            else:
                st.caption(f"{len(txns_df)} transacciones registradas")

                # Tabla editable del log
                txns_edit = txns_df.copy()
                txns_edit["Date"] = pd.to_datetime(txns_edit["Date"], errors="coerce")

                st.caption("Tipos: BUY compra · SELL venta · ADJUSTMENT ajuste de broker "
                           "(Títulos = reales, Precio = costo promedio) · DIVIDEND / DEPOSIT / "
                           "WITHDRAW (monto en Precio, Títulos = 0)")
                edited_txns = st.data_editor(
                    txns_edit[["Ticker", "Type", "Shares", "Price", "Date", "Notes"]],
                    column_config={
                        "Ticker": st.column_config.TextColumn("Ticker", width="small"),
                        "Type":   st.column_config.SelectboxColumn("Tipo", options=TXN_TYPES, width="small"),
                        "Shares": st.column_config.NumberColumn("Títulos",   format="%.6f", min_value=0),
                        "Price":  st.column_config.NumberColumn("Precio ($)", format="%.4f", min_value=0),
                        "Date":   st.column_config.DateColumn("Fecha"),
                        "Notes":  st.column_config.TextColumn("Notas"),
                    },
                    num_rows="dynamic",
                    width="stretch",
                    key="txns_editor",
                )

                col_apply, col_clear, col_undo = st.columns(3)
                with col_apply:
                    if st.button("✅ Aplicar cambios al log", width="stretch"):
                        rows = edited_txns.dropna(subset=["Ticker"]).copy()
                        rows["Ticker"] = rows["Ticker"].astype(str).str.strip().str.upper()
                        rows = rows[rows["Ticker"] != ""]
                        rows["Type"]   = rows["Type"].fillna("BUY").astype(str).str.upper()
                        rows["Shares"] = pd.to_numeric(rows["Shares"], errors="coerce").fillna(0.0)
                        rows["Price"]  = pd.to_numeric(rows["Price"],  errors="coerce").fillna(0.0)
                        rows["Notes"]  = rows["Notes"].fillna("").astype(str)
                        rows["Date"] = rows["Date"].apply(
                            lambda x: x.strftime("%Y-%m-%d") if pd.notnull(x) else str(_today_mx())
                        )
                        _push_undo("editar el log")
                        st.session_state["transactions"] = rows.to_dict("records")
                        st.session_state.pop("txns_editor", None)
                        st.session_state["_flash"] = "✅ Log actualizado."
                        st.rerun()
                with col_clear:
                    with st.popover("🗑️ Borrar todo el log", width="stretch"):
                        st.warning(f"Se borrarán las {len(txns_df)} transacciones. "
                                   "Podrás deshacerlo con ↩ mientras no cierres la app.")
                        if st.button("Sí, borrar todo", type="primary", key="confirm_clear_log"):
                            _push_undo("borrar el log")
                            st.session_state["transactions"] = []
                            st.rerun()
            undo = st.session_state.get("_txns_undo")
            if undo:
                with (col_undo if not txns_df.empty else st.container()):
                    if st.button(f"↩ Deshacer ({undo['what']})", width="stretch",
                                 key="undo_txns"):
                        st.session_state["transactions"] = undo["txns"]
                        st.session_state.pop("_txns_undo", None)
                        st.session_state.pop("txns_editor", None)
                        st.session_state["_flash"] = "↩ Cambio deshecho."
                        st.rerun()

        # ── Sub-tab: Posiciones derivadas ─────────────────────
        with sub_tab_pos:
            hdf = holdings_df()
            if hdf.empty:
                st.info("Sin posiciones. Agrega transacciones primero.")
            else:
                st.caption("Calculado automáticamente desde el log (costo promedio ponderado)")
                prices_pos   = fetch_live_prices(hdf["Ticker"].tolist())
                _pnl_pos     = compute_realized_pnl(adjusted_transactions_df())
                _real_map_pos = _pnl_pos["by_ticker"]
                nav_pos = 0.0
                pos_rows = []
                for _, r in hdf.iterrows():
                    t   = r["Ticker"]
                    sh  = float(r["Shares"])
                    ac  = float(r["AvgCost"])
                    px  = prices_pos.get(t, {}).get("price", 0.0)
                    vm  = sh * px
                    nav_pos += vm
                    real_pnl = _real_map_pos.get(t, {}).get("realized_pnl", 0.0)
                    unreal   = vm - sh * ac
                    pos_rows.append({
                        "Ticker":          t,
                        "Títulos":         sh,
                        "Cto. Prom. $":    ac,
                        "Invertido $":     sh * ac,
                        "Precio Actual":   px,
                        "Valor Merc. $":   vm,
                        "P&L No Real. $":  unreal,
                        "P&L Realizado $": real_pnl,
                        "P&L Total $":     unreal + real_pnl,
                        "P&L %":           (px - ac) / ac * 100 if ac > 0 else 0.0,
                    })

                df_pos = pd.DataFrame(pos_rows)
                df_pos["% Cartera"] = df_pos["Valor Merc. $"] / nav_pos * 100 if nav_pos > 0 else 0.0

                st.dataframe(
                    df_pos,
                    column_config={
                        "Ticker":          st.column_config.TextColumn("Ticker", width="small"),
                        "Títulos":         st.column_config.NumberColumn(format="%.5f"),
                        "Cto. Prom. $":    st.column_config.NumberColumn(format="$%.4f"),
                        "Invertido $":     st.column_config.NumberColumn(format="$%.2f"),
                        "Precio Actual":   st.column_config.NumberColumn(format="$%.2f"),
                        "Valor Merc. $":   st.column_config.NumberColumn(format="$%.2f"),
                        "P&L No Real. $":  st.column_config.NumberColumn(
                            "P&L Abierto",  format="$%+.2f",
                            help="Ganancia/pérdida latente de la posición actual"),
                        "P&L Realizado $": st.column_config.NumberColumn(
                            "P&L Realizado", format="$%+.2f",
                            help="Ganancia/pérdida ya cobrada por ventas parciales pasadas"),
                        "P&L Total $":     st.column_config.NumberColumn(
                            "P&L Total",    format="$%+.2f",
                            help="Abierto + Realizado"),
                        "P&L %":           st.column_config.NumberColumn(format="%+.2f%%"),
                        "% Cartera":       st.column_config.ProgressColumn(
                            format="%.1f%%", min_value=0, max_value=100),
                    },
                    hide_index=True,
                    width="stretch",
                )

                # ── Posiciones cerradas ────────────────────────────────
                closed_rows = []
                open_tickers = set(hdf["Ticker"].tolist())
                for t, info in _real_map_pos.items():
                    if t not in open_tickers and info["is_closed"] and info["shares_sold"] > 0:
                        closed_rows.append({
                            "Ticker":       t,
                            "Acciones vend.": info["shares_sold"],
                            "Ingresos $":   info["proceeds"],
                            "Costo base $": info["cost_sold"],
                            "P&L Real. $":  info["realized_pnl"],
                            "P&L Real. %":  info["realized_pnl"] / info["cost_sold"] * 100
                                            if info["cost_sold"] > 0 else 0.0,
                        })

                if closed_rows:
                    st.markdown("<br>", unsafe_allow_html=True)
                    st.markdown(
                        "<div style='font-size:0.62rem;font-weight:700;letter-spacing:2px;"
                        "color:#6b6861;text-transform:uppercase;font-family:IBM Plex Mono,monospace;"
                        "margin-bottom:6px;'>POSICIONES CERRADAS (P&L REALIZADO)</div>",
                        unsafe_allow_html=True)
                    df_closed = pd.DataFrame(closed_rows).sort_values(
                        "P&L Real. $", ascending=False)
                    st.dataframe(
                        df_closed,
                        column_config={
                            "Ticker":         st.column_config.TextColumn("Ticker", width="small"),
                            "Acciones vend.": st.column_config.NumberColumn(format="%.5f"),
                            "Ingresos $":     st.column_config.NumberColumn(format="$%.2f"),
                            "Costo base $":   st.column_config.NumberColumn(format="$%.2f"),
                            "P&L Real. $":    st.column_config.NumberColumn(
                                "P&L Realizado", format="$%+.2f"),
                            "P&L Real. %":    st.column_config.NumberColumn(
                                "Retorno", format="%+.2f%%"),
                        },
                        hide_index=True,
                        width="stretch",
                    )
                    total_closed_pnl = sum(r["P&L Real. $"] for r in closed_rows)
                    clr = "#3fbf8f" if total_closed_pnl >= 0 else "#e2674a"
                    st.markdown(
                        f"<div style='font-family:IBM Plex Mono,monospace;font-size:0.82rem;"
                        f"color:#b4b0a6;margin-top:4px;'>Total P&L realizado posiciones cerradas: "
                        f"<b style='color:{clr};'>${total_closed_pnl:+,.2f}</b></div>",
                        unsafe_allow_html=True)

                total_real_pos = _pnl_pos["total_realized"]
                total_unreal_pos = sum(r["P&L No Real. $"] for r in pos_rows)
                st.caption(
                    f"**NAV total:** ${nav_pos:,.2f}  ·  "
                    f"P&L abierto: **${total_unreal_pos:+,.2f}**  ·  "
                    f"P&L realizado (total): **${total_real_pos:+,.2f}**  ·  "
                    f"P&L combinado: **${total_unreal_pos + total_real_pos:+,.2f}**"
                )

        # ── Sub-tab: Sincronizar con broker ───────────────────
        with sub_tab_sync:
            section("SINCRONIZAR POSICIONES DESDE BROKER")
            st.markdown(
                '<div style="background:rgba(227,178,60,0.08);border:1px solid rgba(227,178,60,0.25);'
                'border-radius:10px;padding:12px 16px;margin-bottom:16px;font-size:0.82rem;'
                'color:#b4b0a6;">'
                '⚡ <b style="color:#e3b23c;">Corrección rápida sin tocar el historial.</b> '
                'Ingresa los títulos y costo promedio exactamente como los muestra tu broker. '
                'Se crea una transacción de tipo ADJUSTMENT que establece el estado correcto '
                'manteniendo todo el historial anterior intacto.'
                '</div>',
                unsafe_allow_html=True,
            )

            hdf_sync = holdings_df()
            existing_tickers = hdf_sync["Ticker"].tolist() if not hdf_sync.empty else []

            # Tabla editable: una fila por ticker actual + opción de agregar nuevos
            extra_sync = st.text_input(
                "Agregar tickers nuevos (coma):",
                placeholder="AAPL, MSFT",
                key="sync_extra_tickers",
                help="Tickers que están en tu broker pero aún no están en la app",
            )
            extra_sync_list = [t.strip().upper() for t in extra_sync.split(",") if t.strip()]
            sync_tickers = list(dict.fromkeys(existing_tickers + extra_sync_list))

            if sync_tickers:
                st.caption("Completa solo los tickers que necesitas corregir. Deja en blanco los que están bien.")

                sync_data = []
                for t in sync_tickers:
                    row = hdf_sync[hdf_sync["Ticker"] == t].iloc[0] if t in existing_tickers else None
                    sync_data.append({
                        "Ticker":             t,
                        "Títulos (broker)":   float(row["Shares"]) if row is not None else 0.0,
                        "Cto. Prom. (broker)":float(row["AvgCost"]) if row is not None else 0.0,
                        "Corregir":           False,
                    })

                sync_df_edit = pd.DataFrame(sync_data)
                sync_edited = st.data_editor(
                    sync_df_edit,
                    column_config={
                        "Ticker":              st.column_config.TextColumn("Ticker", disabled=True, width="small"),
                        "Títulos (broker)":    st.column_config.NumberColumn(
                            "Títulos reales", format="%.5f",
                            help="Número exacto de títulos que muestra tu broker"),
                        "Cto. Prom. (broker)": st.column_config.NumberColumn(
                            "Costo Prom. $", format="$%.4f",
                            help="Costo promedio por acción que muestra tu broker"),
                        "Corregir":            st.column_config.CheckboxColumn(
                            "✓ Corregir",
                            help="Marca los tickers que quieres sincronizar",
                            default=False,
                        ),
                    },
                    hide_index=True,
                    width="stretch",
                    key="sync_editor",
                )

                to_sync = sync_edited[sync_edited["Corregir"] == True]

                if not to_sync.empty:
                    st.markdown(
                        f'<div style="background:rgba(63,191,143,0.07);border:1px solid rgba(63,191,143,0.2);'
                        f'border-radius:8px;padding:10px 14px;margin:12px 0;font-size:0.82rem;">'
                        f'Se aplicará ADJUSTMENT para <b style="color:#3fbf8f;">'
                        f'{len(to_sync)} ticker{"s" if len(to_sync)>1 else ""}</b>: '
                        f'{", ".join(to_sync["Ticker"].tolist())}'
                        f'</div>',
                        unsafe_allow_html=True,
                    )

                col_btn, col_info = st.columns([1, 2])
                with col_btn:
                    apply_sync = st.button(
                        "🔄 Aplicar Sincronización",
                        type="primary",
                        width="stretch",
                        key="apply_broker_sync",
                        disabled=to_sync.empty,
                    )

                if apply_sync and not to_sync.empty:
                    _push_undo("sincronizar con broker")
                    txns_current = list(st.session_state.get("transactions", []))
                    today_str    = str(_today_mx())
                    n_applied    = 0
                    for _, srow in to_sync.iterrows():
                        ticker    = str(srow["Ticker"])
                        shares    = float(srow["Títulos (broker)"])
                        avg_cost  = float(srow["Cto. Prom. (broker)"])
                        if shares <= 0 or avg_cost <= 0:
                            st.warning(f"⚠️ {ticker}: títulos y costo deben ser > 0. Omitido.")
                            continue
                        txns_current.append({
                            "Ticker": ticker,
                            "Type":   "ADJUSTMENT",
                            "Shares": shares,
                            "Price":  avg_cost,
                            "Date":   today_str,
                            "Notes":  "Sincronización con broker",
                        })
                        n_applied += 1

                    if n_applied > 0:
                        st.session_state["transactions"] = txns_current
                        st.session_state.pop("sync_editor", None)
                        st.session_state["_flash"] = (
                            f"✅ Sincronización aplicada: {n_applied} posición"
                            f"{'es' if n_applied>1 else ''} actualizada"
                            f"{'s' if n_applied>1 else ''}. El historial anterior se preservó."
                        )
                        st.rerun()
            else:
                st.info("Agrega posiciones en el formulario izquierdo primero.")

        # ── Sub-tab: Pesos objetivo ────────────────────────────
        with sub_tab_tw:
            section("TARGET ALLOCATION")
            hdf2 = holdings_df()
            tickers_held  = hdf2["Ticker"].unique().tolist() if not hdf2.empty else []
            extra_raw = st.text_input("Agregar tickers adicionales (coma):", placeholder="NVDA, GLD")
            extra_tickers = [t.strip().upper() for t in extra_raw.split(",") if t.strip()]
            all_tw_tickers = list(dict.fromkeys(tickers_held + extra_tickers))

            tw_current = st.session_state.get("target_weights", {})
            tw_updated: dict[str, float] = {}

            if all_tw_tickers:
                st.caption("Define el % objetivo de cada activo. Deben sumar exactamente 100%.")
                cols = st.columns(min(4, len(all_tw_tickers)))
                for i, ticker in enumerate(all_tw_tickers):
                    with cols[i % len(cols)]:
                        default_v = tw_current.get(ticker, 0.0) * 100
                        val = st.number_input(
                            f"{ticker}", min_value=0.0, max_value=100.0,
                            value=float(f"{default_v:.2f}"),
                            step=0.5, key=f"tw_{ticker}",
                        )
                        tw_updated[ticker] = val / 100

                total_w = sum(tw_updated.values())
                ok = abs(total_w - 1.0) < 0.005
                color = "#3fbf8f" if ok else "#e2674a"
                st.markdown(
                    f"<p style='font-family:var(--mono); font-size:0.9rem; margin-top:10px;'>"
                    f"Total: <strong style='color:{color};'>{total_w:.1%}</strong> "
                    f"{'✓' if ok else '← debe ser 100%'}</p>",
                    unsafe_allow_html=True,
                )
                if st.button("💾 Guardar pesos objetivo", width="stretch"):
                    st.session_state["target_weights"] = {k: v for k, v in tw_updated.items() if v > 0}
                    st.success("Pesos objetivo guardados.")
            else:
                st.info("Agrega transacciones primero para configurar los pesos objetivo.")

        # ── Sub-tab: Splits ────────────────────────────────────
        with sub_tab_split:
            _render_splits_panel()


# ─────────────────────────────────────────────────────────────
# MOTOR DE OPTIMIZACIÓN (MPT) — ESTRATEGIAS
# ─────────────────────────────────────────────────────────────

from scipy.optimize import minimize as _sp_minimize

STRATEGIES = ["SmartCluster", "MinVar", "MaxReturn", "ERC"]

def _portfolio_stats(w, mu, cov, rf):
    ret = float(np.dot(w, mu))
    vol = float(np.sqrt(w @ cov @ w))
    sharpe = (ret - rf) / vol if vol > 1e-9 else 0.0
    return ret, vol, sharpe

def _get_cluster_constraints(tickers: list[str], mu: np.ndarray, vol: np.ndarray,
                              returns_df: pd.DataFrame,
                              n_clusters: int = 4, max_cluster_w: float = 0.40) -> tuple:
    """
    Agrupa activos usando clustering jerárquico (complete linkage) sobre la
    MATRIZ DE CORRELACIONES, con rebalanceo forzado de clusters para evitar
    que un solo cluster absorba la mayoría de activos.

    Garantías:
      · Ningún cluster tiene más de ceil(n / n_clusters * 1.5) activos
      · Si un cluster queda vacío, se redistribuyen los excedentes
    """
    from scipy.cluster.hierarchy import linkage, fcluster
    from scipy.spatial.distance  import squareform

    n = len(tickers)
    # Ajustar n_clusters: máximo n//2, mínimo 2
    n_clusters = min(n_clusters, max(2, n // 2))

    # ── 1. Distancia de correlación ────────────────────────────
    corr = returns_df[tickers].corr().fillna(0).values
    corr = (corr + corr.T) / 2
    np.fill_diagonal(corr, 1.0)
    corr = np.clip(corr, -1.0, 1.0)
    dist_matrix = np.sqrt(np.clip((1 - corr) / 2, 0.0, 1.0))
    np.fill_diagonal(dist_matrix, 0.0)

    condensed = squareform(dist_matrix, checks=False)

    # ── 2. Complete linkage: más balanceado que Ward para stocks ─
    Z         = linkage(condensed, method="complete")
    labels_raw = fcluster(Z, t=n_clusters, criterion="maxclust") - 1  # 0-indexed
    labels    = labels_raw.astype(int)

    # ── 3. Rebalancear: evitar clusters con > max_per_cluster ──
    # Máximo permitido por cluster = ceil(n / n_clusters) + 1
    import math
    max_per = math.ceil(n / n_clusters) + 1
    assignment = list(labels)

    for k in range(n_clusters):
        members = [i for i, lbl in enumerate(assignment) if lbl == k]
        while len(members) > max_per:
            # Mover el miembro más alejado del centroide del cluster
            # (el que tiene mayor distancia promedio con los otros del cluster)
            avg_dists = []
            for i in members:
                others = [j for j in members if j != i]
                avg_d = np.mean([dist_matrix[i, j] for j in others]) if others else 0
                avg_dists.append((avg_d, i))
            avg_dists.sort(reverse=True)  # más alejado primero
            orphan = avg_dists[0][1]

            # Asignar al cluster más cercano que tenga espacio
            best_k, best_d = None, np.inf
            for kk in range(n_clusters):
                if kk == k: continue
                kk_members = [i for i, lbl in enumerate(assignment) if lbl == kk]
                if len(kk_members) >= max_per: continue
                # Distancia promedio al cluster candidato
                if kk_members:
                    d = np.mean([dist_matrix[orphan, j] for j in kk_members])
                else:
                    d = 0.0
                if d < best_d:
                    best_d, best_k = d, kk

            if best_k is not None:
                assignment[orphan] = best_k
                members = [i for i, lbl in enumerate(assignment) if lbl == k]
            else:
                break  # no hay espacio en ningún otro cluster

    labels = np.array(assignment, dtype=int)

    # ── 4. Construir restricciones ─────────────────────────────
    constraints = []
    for k in range(n_clusters):
        idx_k = [i for i, lbl in enumerate(labels) if lbl == k]
        if not idx_k:
            continue
        def cluster_ineq(w, idxs=idx_k, limit=max_cluster_w):
            return limit - np.sum(w[idxs])
        constraints.append({"type": "ineq", "fun": cluster_ineq})

    return constraints, labels


def _project_to_bounds(w, lo: np.ndarray, hi: np.ndarray) -> np.ndarray:
    """Lleva un vector de pesos al conjunto factible: dentro de [lo, hi] y sumando 1."""
    w = np.clip(np.asarray(w, dtype=float), lo, hi)
    if w.sum() <= 0:
        w = np.clip(np.repeat(1.0 / len(w), len(w)), lo, hi)
    for _ in range(100):
        diff = 1.0 - w.sum()
        if abs(diff) < 1e-10:
            break
        free = (w < hi - 1e-12) if diff > 0 else (w > lo + 1e-12)
        if not free.any():
            break
        w[free] += diff / free.sum()
        w = np.clip(w, lo, hi)
    return w


def _run_optimization(mu: np.ndarray, cov: np.ndarray, returns_df: pd.DataFrame,
                      rf: float, strategy: str, max_w: float,
                      extra_constraints: list[dict] | None = None,
                      bounds: list[tuple] | None = None,
                      w_ref: np.ndarray | None = None,
                      stability: float = 0.0) -> np.ndarray:
    """
    w_ref / stability: ancla al portafolio actual. El objetivo se mide relativo a
    su valor con los pesos actuales y se le suma stability × rotación, de modo
    que un cambio solo se propone si la mejora lo justifica (con stability=1,
    mover 10% del portafolio exige ~10% de mejora). Sin ancla el optimizador
    parte de cero en cada corrida y lo que compró un mes lo vende al siguiente
    por diferencias mínimas en las estimaciones.
    """
    n   = len(mu)
    if bounds is None:
        bounds = [(0.0, max_w)] * n
    eq_sum  = {"type": "eq", "fun": lambda w: np.sum(w) - 1.0}
    constrs = [eq_sum] + (extra_constraints or [])

    # base(w): objetivo clásico de cada estrategia.
    # anchored(w): el mismo objetivo en unidades fijas (Sharpe, volatilidad, …) que NO
    # dependen del portafolio actual; `unit` es cuánta mejora exige cada 100% de
    # rotación con stability=1. Con unidades relativas al portafolio actual el
    # ajuste se hacía "a plazos": un poco cada mes en la misma dirección.
    eq_w = np.repeat(1 / n, n)
    if strategy in ("MaxSharpe", "SmartCluster"):
        # SmartCluster es MaxSharpe con tope por grupo (restricciones externas)
        def base(w):
            r, v, _ = _portfolio_stats(w, mu, cov, rf)
            return -(r - rf) / v if v > 1e-9 else 1e9
        anchored, unit = base, 1.0                       # 10% de rotación ↔ 0.10 de Sharpe
    elif strategy == "MinVar":
        def base(w): return float(w @ cov @ w)
        def anchored(w): return float(np.sqrt(w @ cov @ w + 1e-14))
        unit = 0.25 * float(np.sqrt(eq_w @ cov @ eq_w))  # ↔ 2.5% de la vol. de referencia
    elif strategy == "MaxReturn":
        def base(w): return -float(np.dot(w, mu))
        anchored, unit = base, 0.25 * max(float(np.mean(np.abs(mu))), 0.02)
    elif strategy == "ERC":
        def base(w):
            pv = float(w @ cov @ w)
            rc = w * (cov @ w)
            return np.sum((rc - pv / n) ** 2)
        def anchored(w):                                 # dispersión de aportes al riesgo
            pv = float(w @ cov @ w)
            rc = w * (cov @ w) / max(pv, 1e-14)
            return float(np.sqrt(np.sum((rc - 1 / n) ** 2) + 1e-14))
        unit = 0.10
    else:
        return eq_w

    lo_arr = np.array([b[0] for b in bounds])
    hi_arr = np.array([b[1] for b in bounds])
    starts = [_project_to_bounds(eq_w, lo_arr, hi_arr)]
    obj = base
    if w_ref is not None and float(np.sum(w_ref)) > 0:
        ref = np.asarray(w_ref, dtype=float)
        starts.insert(0, _project_to_bounds(ref, lo_arr, hi_arr))
        if stability > 0:
            def obj(w):
                turnover = 0.5 * np.sum(np.sqrt((w - ref) ** 2 + 1e-10))
                return anchored(w) + stability * unit * turnover

    def _feasible(w) -> bool:
        return all(c["fun"](w) >= -1e-6 for c in constrs if c["type"] == "ineq")

    best, best_val = None, np.inf
    for s0 in starts:
        res = _sp_minimize(obj, s0, method="SLSQP", bounds=bounds, constraints=constrs,
                           options={"maxiter": 1000, "ftol": 1e-10})
        cand = _project_to_bounds(res.x if np.all(np.isfinite(res.x)) else s0, lo_arr, hi_arr)
        val = obj(cand) + (0.0 if _feasible(cand) else 1e6)
        if val < best_val:
            best, best_val = cand, val
    return best


def optimize_to_target_weights(tickers: list[str], returns_df: pd.DataFrame,
                                rf: float, strategy: str, max_w: float,
                                n_clusters: int = 4,
                                max_cluster_w: float = 0.40,
                                locked_tickers: list[str] | None = None,
                                min_assets: int = 1,
                                max_assets: int | None = None,
                                current_weights: dict | None = None,
                                stability: float = 0.0) -> dict[str, float]:
    """
    Corre MPT sobre los tickers dados. Retorna {ticker: weight}.

    locked_tickers  : nunca bajan de su peso actual (o de un mínimo si son nuevos).
    min_assets      : los primeros N tickers conservan un peso mínimo.
    max_assets      : máximo de activos con peso > 0 (dos pasadas). None = sin límite.
    current_weights : pesos actuales; ancla del optimizador (ver _run_optimization).
    stability       : 0 = ignora el portafolio actual; mayor = cambia menos.
    SmartCluster    : MaxSharpe con tope por grupo de activos correlacionados.
    """
    locked_tickers = [t for t in (locked_tickers or []) if t in tickers]
    cur = current_weights or {}
    rets = returns_df[tickers].dropna(how="all")
    if len(rets) < 30 or len(tickers) < 2:
        eq = 1.0 / len(tickers)
        return {t: eq for t in tickers}

    def _single_pass(tkrs: list[str], rets_df: pd.DataFrame, locked: list[str]):
        """Una pasada de optimización → (pesos, etiquetas de cluster, tickers de la pasada)."""
        r   = rets_df[tkrs].dropna(how="all")
        mu_ = _robust_mu(r, tkrs)
        cov_= _robust_cov(r, tkrs)
        vol_= np.sqrt(np.diag(cov_))
        n_  = len(tkrs)

        lf   = max(1 / (2 * max(n_, 1)), 0.01)
        e_min = min(max(min_assets, 0), n_)

        bds = []
        for i_, t_ in enumerate(tkrs):
            if t_ in locked:
                # Protegido: su piso es el peso que ya tiene (dentro del optimizador,
                # no como parche posterior, para que el resto se ajuste coherente)
                lo_ = cur.get(t_, 0.0) if cur.get(t_, 0.0) > 0 else lf
            elif i_ < e_min:
                lo_ = lf
            else:
                lo_ = 0.0
            bds.append((lo_, max(max_w, lo_)))

        tlo = sum(b[0] for b in bds)
        if tlo > 0.95:
            sc_ = 0.95 / tlo
            bds = [(lo * sc_, max(hi, lo * sc_)) for lo, hi in bds]

        extra_ = []
        clabels_ = None
        if strategy == "SmartCluster":
            _, clabels_ = _get_cluster_constraints(
                tkrs, mu_, vol_, r, n_clusters=n_clusters, max_cluster_w=max_cluster_w)
            for k in sorted(set(int(x) for x in clabels_)):
                idx_k = [i for i, lbl in enumerate(clabels_) if int(lbl) == k]
                # Si los pisos del grupo ya superan el tope, el tope se relaja a ese mínimo
                limit = max(max_cluster_w, sum(bds[i][0] for i in idx_k) + 0.01)
                extra_.append({"type": "ineq",
                               "fun": (lambda w, idxs=idx_k, lim=limit: lim - np.sum(w[idxs]))})

        ref_ = np.array([cur.get(t_, 0.0) for t_ in tkrs]) if cur else None
        w_ = _run_optimization(mu_, cov_, r.fillna(0), rf, strategy, max_w,
                               bounds=bds, extra_constraints=extra_,
                               w_ref=ref_, stability=stability)
        res_ = {t_: float(w_[i_]) for i_, t_ in enumerate(tkrs)}
        for t_all in tickers:
            res_.setdefault(t_all, 0.0)
        return res_, clabels_, tkrs

    # ── PASADA 1: universo completo ───────────────────────────
    result, cluster_labels, pass_tickers = _single_pass(tickers, rets, locked_tickers)
    dropped: list[str] = []

    # ── PASADA 2 (si max_assets está activo) ─────────────────
    if max_assets is not None:
        locked_set = set(locked_tickers)
        non_zero   = [t for t in tickers if result.get(t, 0) > 0.005]
        if len(non_zero) > max_assets:
            kept = [t for t in tickers if t in locked_set]
            # Preferencia por lo que ya se tiene: un activo nuevo solo desplaza a uno
            # actual si su peso óptimo es claramente mayor (evita entrar/salir cada mes)
            ranked = sorted((t for t in tickers if t not in locked_set),
                            key=lambda t: -(result[t] + (0.03 if cur.get(t, 0) > 0 else 0.0)))
            kept += ranked[:max(0, max_assets - len(kept))]
            kept = [t for t in tickers if t in set(kept)]      # orden original
            if len(kept) >= 2:
                dropped = [t for t in non_zero if t not in kept]
                result, cluster_labels, pass_tickers = _single_pass(kept, rets, locked_tickers)

    # ── Info para visualización / explicación ─────────────────
    st.session_state["opt_dropped_by_limit"] = dropped
    if cluster_labels is not None:
        mu_full  = _robust_mu(rets, tickers)
        vol_full = np.sqrt(np.diag(_robust_cov(rets, tickers)))
        st.session_state["smart_cluster_labels"] = {
            t: int(cluster_labels[i]) for i, t in enumerate(pass_tickers)}
        st.session_state["smart_cluster_mu"]  = {t: float(mu_full[i])  for i, t in enumerate(tickers)}
        st.session_state["smart_cluster_vol"] = {t: float(vol_full[i]) for i, t in enumerate(tickers)}

    return result

def _robust_mu(returns_df: pd.DataFrame, tickers: list[str],
               shrink: float = 0.3, cap: float = 0.60) -> np.ndarray:
    """
    Estimador de retorno esperado robusto para optimización MPT.

    Problemas del estimador naive (mean * 252):
      - Activos con historial corto (SNDK ~1 año) tienen medias infladas
      - Sin shrinkage los extremos dominan la optimización
      - Acciones con run-ups recientes extrapolados dan >90% "esperado"

    Esta función aplica:
      1. Media aritmética anualizada (base)
      2. Shrinkage de James-Stein hacia la media del grupo
         mu_shrunk = (1-k)*mu_individual + k*mu_mean_group
         k=0.3 por defecto: modera sin destruir la señal
      3. Cap simétrico: mu se limita a [-cap, +cap] (default ±60%)
         Para referencia: S&P 500 ha promediado ~10% anual históricamente.
         60% permite capturar growth stocks sin permitir extrapolaciones absurdas.
    """
    rets  = returns_df[tickers].dropna(how="all")
    # Media solo sobre los días con datos (rellenar con 0 los días previos a una
    # IPO subestimaba su retorno y su riesgo)
    mu    = rets.mean().fillna(0).values * TRADING_DAYS

    # James-Stein shrinkage hacia la media del grupo; más fuerte con poca historia:
    # un activo con 3 meses de datos se acerca más al promedio que uno con 3 años.
    n_obs  = rets.notna().sum().values
    k      = np.clip(np.maximum(shrink, 1 - n_obs / TRADING_DAYS), shrink, 0.9)
    mu_bar = mu.mean()
    mu_sh  = (1 - k) * mu + k * mu_bar

    # Cap simétrico
    mu_capped = np.clip(mu_sh, -cap, cap)

    return mu_capped


def _robust_cov(returns_df: pd.DataFrame, tickers: list[str], shrink: float = 0.10) -> np.ndarray:
    """
    Covarianza anualizada usando solo los días en que ambos activos cotizaban
    (sin rellenar con ceros), encogida hacia la diagonal y forzada a ser
    semidefinida positiva para que el optimizador sea estable.
    """
    r   = returns_df[tickers].dropna(how="all")
    cov = r.cov(min_periods=20).values * TRADING_DAYS
    var = np.nan_to_num(np.diag(cov), nan=np.nanmean(np.diag(cov)))
    cov = np.where(np.isnan(cov), 0.0, cov)
    np.fill_diagonal(cov, var)
    cov = (1 - shrink) * cov + shrink * np.diag(var)
    w, v = np.linalg.eigh((cov + cov.T) / 2)
    return (v * np.clip(w, 1e-8, None)) @ v.T


def get_frontier_points(tickers: list[str], returns_df: pd.DataFrame,
                        rf: float, max_w: float, n_pts: int = 400) -> pd.DataFrame:
    """Genera puntos de la frontera eficiente para graficar."""
    rets = returns_df[tickers].dropna(how="all")
    if len(rets) < 30: return pd.DataFrame()
    mu  = _robust_mu(rets, list(rets.columns))
    cov = _robust_cov(rets, list(rets.columns))
    rows = []
    for _ in range(n_pts):
        w = np.random.dirichlet(np.ones(len(tickers)))
        w = np.clip(w, 0, max_w); w /= w.sum()
        r, v, s = _portfolio_stats(w, mu, cov, rf)
        rows.append({"Retorno": r, "Volatilidad": v, "Sharpe": s})
    return pd.DataFrame(rows)


# ─────────────────────────────────────────────────────────────
# ANÁLISIS TÉCNICO + FUNDAMENTAL POR ACTIVO
# ─────────────────────────────────────────────────────────────

@st.cache_data(ttl=3600, show_spinner=False)
def score_asset(ticker: str, price_series: pd.Series) -> dict:
    """
    Calcula score técnico (0-100) y obtiene datos fundamentales básicos.
    """
    result = {
        "Ticker": ticker, "Tech Score": 50, "Señal": "—",
        "RSI": None, "Sobre SMA50": None, "Mom 3M": None,
        "PE": None, "ROE": None, "Margen": None, "Crec. Rev.": None,
        "Fund. Score": 50,
    }

    # ── Técnico ────────────────────────────────────────────
    s = price_series.dropna()
    if len(s) >= 20:
        # RSI-14
        delta = s.diff()
        gain  = delta.clip(lower=0).rolling(14).mean()
        loss  = (-delta.clip(upper=0)).rolling(14).mean()
        rs    = gain / loss.replace(0, np.nan)
        rsi   = (100 - 100 / (1 + rs)).iloc[-1]
        result["RSI"] = round(float(rsi), 1) if not np.isnan(rsi) else None

        # SMA 50
        if len(s) >= 50:
            sma50 = s.rolling(50).mean().iloc[-1]
            result["Sobre SMA50"] = bool(s.iloc[-1] > sma50)

        # Momentum 3M (~63 días)
        if len(s) >= 63:
            mom = (s.iloc[-1] / s.iloc[-63]) - 1
            result["Mom 3M"] = round(float(mom), 4)

        # Score técnico
        score = 50
        if result["RSI"] is not None:
            if   result["RSI"] < 30: score += 20   # sobreventa = oportunidad
            elif result["RSI"] > 70: score -= 15   # sobrecompra
            elif result["RSI"] > 55: score += 8
            else:                    score -= 5
        if result["Sobre SMA50"] is True:  score += 15
        elif result["Sobre SMA50"] is False: score -= 10
        if result["Mom 3M"] is not None:
            if result["Mom 3M"] >  0.10: score += 12
            elif result["Mom 3M"] > 0:   score +=  5
            elif result["Mom 3M"] < -0.10: score -= 12
            else:                          score -=  5

        score = max(0, min(100, score))
        result["Tech Score"] = score
        if   score >= 75: result["Señal"] = "🚀 Fuerte Compra"
        elif score >= 60: result["Señal"] = "📈 Compra"
        elif score <= 25: result["Señal"] = "🔴 Venta Fuerte"
        elif score <= 40: result["Señal"] = "📉 Venta"
        else:             result["Señal"] = "😐 Neutral"

    # ── Fundamental (yfinance info) ────────────────────────
    try:
        info = yf.Ticker(ticker).info
        pe   = info.get("trailingPE") or info.get("forwardPE")
        roe  = info.get("returnOnEquity")
        mgn  = info.get("profitMargins")
        rev  = info.get("revenueGrowth")

        result["PE"]         = round(float(pe),  2) if pe  else None
        result["ROE"]        = round(float(roe)*100, 1) if roe else None
        result["Margen"]     = round(float(mgn)*100, 1) if mgn else None
        result["Crec. Rev."] = round(float(rev)*100, 1) if rev else None

        # Score fundamental
        fs = 50
        if pe:
            if   0 < pe < 15: fs += 15
            elif 15 <= pe < 25: fs += 5
            elif pe > 40: fs -= 10
        if roe:
            if   roe > 0.20: fs += 15
            elif roe > 0.10: fs += 5
            elif roe < 0:    fs -= 10
        if mgn:
            if   mgn > 0.20: fs += 10
            elif mgn < 0.05: fs -= 5
        if rev:
            if   rev > 0.15: fs += 10
            elif rev < 0:    fs -= 8

        result["Fund. Score"] = max(0, min(100, fs))
    except Exception:
        pass

    result["Score Total"] = round(result["Tech Score"] * 0.55 + result["Fund. Score"] * 0.45)
    return result


@st.cache_data(ttl=600, show_spinner=False)
def analyze_candidates(candidates: list[str], history_start: str, history_end: str) -> pd.DataFrame:
    """Descarga historial y calcula scores para una lista de candidatos."""
    if not candidates:
        return pd.DataFrame()
    prices = fetch_history(candidates, history_start, history_end)
    rows = []
    for t in candidates:
        s = prices[t] if t in prices.columns else pd.Series(dtype=float)
        row = score_asset(t, s)
        # Rendimiento en el período
        if not s.dropna().empty and len(s.dropna()) > 1:
            row["Ret. Período"] = round((s.dropna().iloc[-1] / s.dropna().iloc[0] - 1) * 100, 2)
        else:
            row["Ret. Período"] = None
        rows.append(row)
    return pd.DataFrame(rows).set_index("Ticker")


# ─────────────────────────────────────────────────────────────
# TAB 3: REBALANCEO
# ─────────────────────────────────────────────────────────────

def _build_rebalance_explanation(
    valid_tickers: list,
    opt_weights: dict,
    current_weights: dict,
    mu_arr: np.ndarray,
    cov_arr: np.ndarray,
    rf: float,
    strategy: str,
    locked: list,
    min_assets: int,
    max_w: float | None = None,
    stability: float = 0.0,
    dropped: list | None = None,
) -> str:
    """
    Explica cada peso con la razón que realmente lo movió. Cada frase es
    coherente con la dirección del cambio: si un activo baja, se dice qué lo
    hizo bajar y, aparte, qué tenía a favor (antes se listaban atributos sueltos
    y salían frases contradictorias como "diversificador eficiente; peso residual").
    """
    n = len(valid_tickers)
    dropped = set(dropped or [])
    vol_arr = np.sqrt(np.diag(cov_arr))
    w_arr   = np.array([opt_weights.get(t, 0) for t in valid_tickers])
    port_r  = float(np.dot(w_arr, mu_arr))
    port_v  = float(np.sqrt(w_arr @ cov_arr @ w_arr))
    port_sh = (port_r - rf) / port_v if port_v > 0 else 0.0
    cov_w   = cov_arr @ w_arr                      # covarianza de cada activo con el portafolio
    floor_w = max(1 / (2 * max(n, 1)), 0.01)
    turnover = 0.5 * sum(abs(opt_weights.get(t, 0) - current_weights.get(t, 0))
                         for t in set(opt_weights) | set(current_weights))
    locked_total = sum(opt_weights.get(t, 0) for t in locked)
    mu_rank = {t: r for r, t in enumerate(sorted(valid_tickers, key=lambda t: -mu_arr[valid_tickers.index(t)]), 1)}

    lines = [
        f"**Resultado:** retorno esperado **{port_r:.1%}**, volatilidad **{port_v:.1%}**, "
        f"Sharpe **{port_sh:.2f}**. Cambio total propuesto: **{turnover:.0%}** del portafolio.\n",
    ]
    if stability > 0:
        lines.append("El optimizador parte de lo que ya tienes: solo propone un cambio cuando la "
                     "mejora lo justifica, así no compra un mes lo que vende al siguiente.\n")
    else:
        lines.append("Modo **Libre**: se ignora tu portafolio actual y se calcula el ideal desde cero, "
                     "por eso los cambios pueden ser grandes y variar de un mes a otro.\n")
    if locked and locked_total > 0:
        lines.append(f"🔒 Los protegidos (**{', '.join(locked)}**) ocupan **{locked_total:.0%}** y no "
                     f"pueden bajar; el resto del portafolio se reparte en el {1 - locked_total:.0%} "
                     "restante, por eso proteger un activo puede reducir el peso de otros.\n")

    lines.append("### Por qué cada activo queda con ese peso\n")

    def _detail(i: int) -> tuple[float, float, float, float]:
        vol_t = float(vol_arr[i])
        sh_t  = (float(mu_arr[i]) - rf) / vol_t if vol_t > 0 else 0.0
        rho   = float(cov_w[i] / (vol_t * port_v)) if vol_t > 0 and port_v > 0 else 0.0
        return float(mu_arr[i]), vol_t, sh_t, max(-1.0, min(1.0, rho))

    order = sorted(range(n), key=lambda i: -abs(opt_weights.get(valid_tickers[i], 0)
                                               - current_weights.get(valid_tickers[i], 0)))
    for i in order:
        t = valid_tickers[i]
        new_w, old_w = opt_weights.get(t, 0.0), current_weights.get(t, 0.0)
        delta = new_w - old_w
        mu_t, vol_t, sh_t, rho = _detail(i)
        up, down = delta > 0.01, delta < -0.01
        diversifies = rho < 0.35

        # ── Restricciones que mandan sobre cualquier otra razón ──
        if t in dropped:
            why = ("Sale por el **límite de posiciones** que fijaste: su peso óptimo fue de los "
                   "más bajos. No es una señal de que sea mala posición; sube el límite o "
                   "protégela si quieres conservarla.")
        elif t in locked and not up:
            why = "Protegida: se mantiene en su peso actual."
        elif max_w is not None and new_w >= max_w - 0.003 and up:
            why = (f"Sube hasta el **tope de {max_w:.0%}** por activo que fijaste; sin ese tope "
                   "tendría más peso.")
        elif strategy in ("SmartCluster", "MaxSharpe"):
            edge = sh_t - rho * port_sh        # >0 → aporta más retorno que el riesgo que añade
            if up:
                why = (f"Sube porque aporta más retorno del que añade en riesgo: Sharpe propio "
                       f"{sh_t:.2f} y correlación {rho:.2f} con el resto del portafolio.")
            elif down:
                if edge < 0:
                    why = (f"Baja porque su retorno esperado ({mu_t:.0%}) no compensa el riesgo que "
                           f"añade (volatilidad {vol_t:.0%}, Sharpe propio {sh_t:.2f} frente a "
                           f"{port_sh:.2f} del portafolio).")
                    if diversifies:
                        why += (f" A su favor: baja correlación con el resto ({rho:.2f}), pero "
                                "diversificar no alcanza si el retorno esperado es bajo.")
                else:
                    why = ("Baja por los límites (tope por activo o por grupo, o el espacio que "
                           "ocupan los protegidos), no porque sea mala posición.")
            else:
                why = ("Se mantiene: cambiar su peso mejoraría muy poco el portafolio."
                       if stability > 0 else "Su peso actual ya está cerca del óptimo.")
        elif strategy == "MinVar":
            adds_risk = rho * vol_t > port_v
            if up:
                why = (f"Sube porque reduce el riesgo total: volatilidad {vol_t:.0%} y correlación "
                       f"{rho:.2f} con el resto.")
            elif down:
                why = (f"Baja porque añade riesgo al conjunto: volatilidad {vol_t:.0%} "
                       f"(el portafolio queda en {port_v:.0%}) y correlación {rho:.2f}."
                       if adds_risk else
                       "Baja para dar espacio a activos que reducen más el riesgo.")
                if diversifies and adds_risk:
                    why += " Su baja correlación ayuda, pero su volatilidad pesa más."
            else:
                why = "Se mantiene: moverla casi no cambia el riesgo del portafolio."
        elif strategy == "ERC":
            if up:
                why = (f"Sube: con volatilidad {vol_t:.0%} aportaba menos riesgo que su parte "
                       "y se le da más peso para igualar.")
            elif down:
                why = (f"Baja: con volatilidad {vol_t:.0%} aportaba más riesgo que los demás.")
            else:
                why = "Se mantiene: su aporte al riesgo ya está equilibrado."
        else:   # MaxReturn
            if up:
                why = f"Sube: su retorno esperado ({mu_t:.0%}) es de los más altos (#{mu_rank[t]} de {n})."
            elif down:
                why = f"Baja: su retorno esperado ({mu_t:.0%}) es de los más bajos (#{mu_rank[t]} de {n})."
            else:
                why = "Se mantiene."

        if (min_assets > 0 and old_w > 0 and down and t not in dropped
                and new_w <= floor_w + 0.003):
            why += (f" Queda en el mínimo ({new_w:.1%}) porque activaste *Conservar todas mis "
                    "posiciones*; sin eso saldría del portafolio.")

        if old_w <= 0.0005 and new_w > 0.005:
            tag = "🆕"
        elif new_w <= 0.005 and old_w > 0.0005:
            tag = "⛔"
        else:
            tag = "🟢" if up else ("🔴" if down else "⚪")
        change = f"{delta * 100:+.1f} pts" if abs(delta) > 0.005 else "sin cambio"
        lines.append(f"{tag} **{t}** — {old_w:.1%} → **{new_w:.1%}** ({change})\n\n"
                     f"&nbsp;&nbsp;&nbsp;{why}\n")

    lines.append("### Ten en cuenta\n")
    lines.append("- Los retornos y riesgos esperados se estiman con ~3 años de historia y cambian "
                 "un poco cada mes; son una guía, no una predicción.")
    high_vol = [valid_tickers[i] for i in range(n) if vol_arr[i] > 0.5 and w_arr[i] > 0.005]
    if high_vol:
        lines.append(f"- Activos con volatilidad alta (>50% anual): **{', '.join(high_vol)}**.")
    return "\n".join(lines)


def _build_rebalance_ai_prompt(
    strategy: str, opt_weights: dict, current_weights: dict,
    mu_dict: dict, vol_dict: dict, opt_ret: float, opt_vol: float,
    opt_sharpe: float, locked: list, min_assets: int,
) -> str:
    """Prompt para explicación narrativa del rebalanceo con IA."""
    cambios = []
    for t in opt_weights:
        nw = opt_weights.get(t, 0)
        ow = current_weights.get(t, 0)
        cambios.append(
            f"{t}: {ow:.1%} → {nw:.1%} | "
            f"ret={mu_dict.get(t,0):.1%} vol={vol_dict.get(t,0):.1%}"
        )

    return f"""Eres un asesor financiero experto. Explica en español, de forma clara y útil para un inversor individual, POR QUÉ el algoritmo de optimización tomó las siguientes decisiones de rebalanceo. Usa lenguaje accesible, evita jerga técnica excesiva.

Responde en máximo 400 palabras con 3 secciones:
## ¿Qué hizo el optimizador?
## ¿Por qué estos cambios tienen sentido?
## ¿Qué deberías vigilar?

=== CONTEXTO ===
Estrategia: {strategy}
Activos protegidos (no vender): {locked if locked else 'ninguno'}
Mínimo de posiciones: {min_assets}

=== RESULTADO ===
Retorno esperado: {opt_ret:.1%} | Volatilidad: {opt_vol:.1%} | Sharpe: {opt_sharpe:.2f}

=== CAMBIOS DE PESO (actual → nuevo) ===
{chr(10).join(cambios)}
"""


_REB_VIEWS   = ["Rebalancear", "Buscar ideas"]
_REB_SOURCES = ["Mis pesos objetivo", "Optimizador"]
_REB_IDEAS   = ["Sugerencias de swaps", "Descubrir activos"]
_REB_MODES   = ["Comprar y vender", "Solo comprar"]

_STABILITY_LEVELS = {"Poco": 2.0, "Moderado": 1.0, "Libre": 0.0}

_STRATEGY_INFO = {
    "SmartCluster": ("Equilibrado (SmartCluster)",
                     "Busca el mejor retorno por unidad de riesgo, limitando cuánto pesa "
                     "cada grupo de activos que se mueven parecido."),
    "MinVar":       ("Mínimo riesgo",
                     "La combinación con menor volatilidad posible."),
    "MaxReturn":    ("Máximo retorno",
                     "Concentra en los activos con mayor retorno esperado. Más riesgo."),
    "ERC":          ("Riesgo repartido (ERC)",
                     "Cada activo aporta la misma cantidad de riesgo al portafolio."),
}


def _clamp_state(key: str, lo, hi, default) -> None:
    """
    Deja el valor guardado de un control dentro de su rango ANTES de dibujarlo.
    Sin esto, cuando el rango cambia (p. ej. agregas activos al universo) el
    control se queda pegado al valor anterior o Streamlit lanza un error.
    """
    v = st.session_state.get(key, default)
    try:
        v = type(default)(v)
    except Exception:
        v = default
    st.session_state[key] = min(max(v, lo), hi)


def _reb_settings() -> dict:
    """Ajustes compartidos por todo el rebalanceo (antes duplicados en cada sub-pestaña)."""
    with st.container(border=True):
        c1, c2, c3 = st.columns([1.2, 1.6, 1], vertical_alignment="bottom")
        with c1:
            cap = st.number_input("Dinero nuevo a invertir (USD)", min_value=0.0,
                                  step=100.0, key="reb_cap")
        with c2:
            mode = st.radio(
                "¿Qué operaciones permito?", _REB_MODES, key="reb_mode", horizontal=True,
                help="Solo comprar: reparte el dinero nuevo sin vender nada.",
            )
        with c3:
            with st.popover("⚙️ Ajustes finos", width="stretch"):
                comm = st.number_input("Comisión por operación ($)", min_value=0.0,
                                       step=0.5, key="reb_comm")
                min_t = st.number_input("No operar montos menores a ($)", min_value=1.0,
                                        step=5.0, key="reb_min")
                drift = st.slider(
                    "Ignorar desviaciones menores a (puntos %)",
                    min_value=0, max_value=15, step=1, key="reb_drift",
                    help="Ej: 3 → una posición solo se toca si está a más de 3 puntos "
                         "porcentuales de su objetivo. Evita operaciones pequeñas.",
                )
    return {"capital": float(cap), "passive": mode == _REB_MODES[1],
            "commission": float(comm), "min_trade": float(min_t), "drift": drift / 100.0}


def _current_weights(hdf: pd.DataFrame, prices: dict) -> tuple[dict, float]:
    vals = {str(r["Ticker"]): float(r["Shares"]) * float(prices.get(r["Ticker"], {}).get("price", 0) or 0)
            for _, r in hdf.iterrows()}
    nav = sum(vals.values())
    return ({t: v / nav for t, v in vals.items()} if nav > 0 else {}), nav


def _reb_reset_editor() -> None:
    st.session_state["_reb_tw_ver"] = st.session_state.get("_reb_tw_ver", 0) + 1
    st.session_state.pop("_reb_tw_base", None)


def _reb_manual_weights(hdf: pd.DataFrame, cur_w: dict) -> dict | None:
    """
    Tabla editable de pesos objetivo. Acepta cualquier número de activos
    (se agregan filas). Devuelve los pesos (suman 1) o None si aún no suman 100%.
    """
    held = hdf["Ticker"].tolist()
    tw = st.session_state.get("target_weights", {}) or {}

    def _sig(weights: dict) -> str:
        return _txns_fingerprint([sorted(held), sorted((t, round(w, 6)) for t, w in weights.items())])

    def _frame(pairs: list[tuple[str, float]]) -> pd.DataFrame:
        return pd.DataFrame({
            "Ticker":     [t for t, _ in pairs],
            "Actual %":   [round(cur_w.get(t, 0) * 100, 2) for t, _ in pairs],
            "Objetivo %": [round(w, 2) for _, w in pairs],
        })

    # La tabla base solo se reconstruye si los pesos guardados cambiaron por fuera
    # (otra página, botón rápido, operaciones registradas); mientras editas queda fija.
    if ("_reb_tw_base" not in st.session_state
            or st.session_state.get("_reb_tw_for") != _sig(tw)):
        ticks = sorted(set(held) | set(tw), key=lambda t: (-tw.get(t, 0), -cur_w.get(t, 0), t))
        st.session_state["_reb_tw_base"] = _frame([(t, tw.get(t, 0) * 100) for t in ticks])
        st.session_state["_reb_tw_for"]  = _sig(tw)
        st.session_state["_reb_tw_ver"]  = st.session_state.get("_reb_tw_ver", 0) + 1
    ver = st.session_state.get("_reb_tw_ver", 0)
    ed_key = f"reb_tw_ed_{ver}"
    base = st.session_state["_reb_tw_base"]

    col_ed, col_side = st.columns([3, 2], gap="large")
    with col_ed:
        st.caption("Edita la columna **Objetivo**. Para sumar activos usa **Agregar activos** "
                   "a la derecha — no hay límite de cantidad.")
        edited = st.data_editor(
            base, key=ed_key, num_rows="dynamic", hide_index=True, width="stretch",
            disabled=["Actual %"],
            column_config={
                "Ticker": st.column_config.TextColumn(
                    "Ticker", width="small",
                    help="Agrega una fila al final para incluir otro activo"),
                "Actual %": st.column_config.NumberColumn("Hoy", format="%.1f%%", width="small"),
                "Objetivo %": st.column_config.NumberColumn(
                    "Objetivo ✏️", format="%.1f%%", min_value=0.0, max_value=100.0, step=0.5,
                    width="small", help="Edita esta columna"),
            },
        )

    rows: dict[str, float] = {}
    listed: list[str] = []
    for _, r in edited.iterrows():
        t = str(r["Ticker"] if r["Ticker"] is not None else "").strip().upper()
        if not t or t in ("NAN", "NONE"):
            continue
        listed.append(t)
        w = r["Objetivo %"]
        if pd.notna(w) and float(w) > 0:
            rows[t] = rows.get(t, 0.0) + float(w)
    listed = list(dict.fromkeys(listed))
    total = sum(rows.values())
    ok = abs(total - 100.0) <= 0.5 and len(rows) > 0

    def _apply(new_w: dict) -> None:
        st.session_state["target_weights"] = {t: w for t, w in new_w.items() if w > 0}
        _reb_reset_editor()
        st.rerun()

    with col_side:
        clr = "#3fbf8f" if ok else "#e8964a"
        if ok:
            msg = "✓ Suma 100%"
        elif total < 100:
            msg = f"Faltan {100 - total:.1f} puntos"
        else:
            msg = f"Sobran {total - 100:.1f} puntos"
        st.markdown(
            f"<div style='background:rgba(236,232,223,0.03);border:1px solid rgba(236,232,223,0.08);"
            f"border-radius:12px;padding:12px 16px;margin-bottom:10px;font-family:IBM Plex Mono,monospace;'>"
            f"<div style='font-size:0.62rem;color:#8f8b82;letter-spacing:1px;'>TOTAL ASIGNADO</div>"
            f"<div style='font-size:1.6rem;font-weight:700;color:{clr};line-height:1.2;'>{total:.1f}%</div>"
            f"<div style='font-size:0.74rem;color:{clr};'>{msg}</div>"
            f"<div style='font-size:0.7rem;color:#8f8b82;margin-top:4px;'>{len(rows)} activos con peso</div>"
            f"</div>",
            unsafe_allow_html=True,
        )
        if st.button("↔ Ajustar a 100%", width="stretch", key="reb_tw_norm",
                     disabled=(total <= 0 or ok),
                     help="Escala todos los pesos en la misma proporción para que sumen 100%"):
            _apply({t: w / total for t, w in rows.items()})
        b1, b2 = st.columns(2)
        with b1:
            if st.button("Pesos iguales", width="stretch", key="reb_tw_equal",
                         help="Mismo peso para todos los activos de la tabla"):
                ticks = listed or held
                _apply({t: 1.0 / len(ticks) for t in ticks})
        with b2:
            if st.button("Copiar actuales", width="stretch", key="reb_tw_copy",
                         help="Usa como objetivo los pesos que tienes hoy"):
                _apply(dict(cur_w))
        with st.form("reb_tw_add_form", clear_on_submit=True, border=False):
            f1, f2 = st.columns([2, 1], vertical_alignment="bottom")
            with f1:
                add_raw = st.text_input("Agregar activos", placeholder="KO, AAPL, MSFT",
                                        key="reb_tw_add")
            with f2:
                add_go = st.form_submit_button("➕ Agregar", width="stretch")
        if add_go:
            new_t = [t for t in dict.fromkeys(x.strip().upper() for x in add_raw.split(","))
                     if t and t not in listed]
            if new_t:
                # Conserva lo ya editado y agrega los nuevos con 0% para asignarles peso
                st.session_state["_reb_tw_base"] = _frame(
                    [(t, rows.get(t, 0.0)) for t in listed] + [(t, 0.0) for t in new_t])
                st.session_state["_reb_tw_ver"] = ver + 1
                st.rerun()

    if not ok:
        st.warning("Los pesos objetivo deben sumar 100% para calcular el plan. "
                   "Edita la tabla o usa **↔ Ajustar a 100%**. "
                   "Los cambios se guardan cuando la suma es correcta.")
        return None

    weights = {t: w / total for t, w in rows.items()}
    if set(tw) != set(weights) or any(abs(tw[t] - weights[t]) > 1e-4 for t in weights):
        # Guardado automático: la tabla editada pasa a ser la nueva base
        st.session_state["target_weights"] = weights
        st.session_state["_reb_tw_base"] = _frame([(t, rows.get(t, 0.0)) for t in listed])
        st.session_state["_reb_tw_for"]  = _sig(weights)
        st.session_state["_reb_tw_ver"]  = ver + 1
        st.rerun()
    return weights


def _run_portfolio_optimization(
    hdf: pd.DataFrame, universe: list[str], extra: list[str], bench: str, rf_rate: float,
    strategy: str, max_w: float, locked: list[str], min_assets: int,
    max_assets: int | None, max_new: int | None,
    n_clusters: int, max_cluster_w: float, use_tech: bool, tech_min_score: int,
    stability: float = 1.0,
) -> bool:
    """Corre el optimizador y deja el resultado en session_state. True si tuvo éxito."""
    for _k in ["opt_stats", "opt_frontier", "opt_weights_generated", "opt_cov",
               "opt_valid_t", "opt_mu", "opt_vol_assets",
               "ai_rebalance_explanation", "opt_tech_report", "opt_notes"]:
        st.session_state.pop(_k, None)
    notes: list[str] = []
    cur_w, _ = _current_weights(hdf, fetch_live_prices(tuple(sorted(hdf["Ticker"].tolist()))))

    end_h   = _today_dt()
    start_h = end_h - timedelta(days=365 * 3)
    with st.spinner("Descargando historial (3 años)…"):
        hist = fetch_history(universe + [bench],
                             start_h.strftime("%Y-%m-%d"), end_h.strftime("%Y-%m-%d"))
    valid = [t for t in universe if not hist.empty and t in hist.columns
             and hist[t].notna().sum() > 30]
    no_data = [t for t in universe if t not in valid]
    if no_data:
        notes.append(f"Sin historial suficiente, no se incluyeron: **{', '.join(no_data)}**.")
    if len(valid) < 2:
        st.error("No hay suficientes datos históricos para optimizar (se necesitan al menos 2 activos).")
        return False
    ret_df = hist[valid].pct_change().dropna(how="all")

    # ── Filtro técnico ────────────────────────────────────────
    tech_report = []
    if use_tech:
        with st.spinner("Calculando señales técnicas…"):
            end_t = _today_dt()
            scores = analyze_candidates(valid, (end_t - timedelta(days=180)).strftime("%Y-%m-%d"),
                                        end_t.strftime("%Y-%m-%d"))
        kept = []
        for t in valid:
            if t in locked:
                kept.append(t); continue
            score = 50
            if not scores.empty and t in scores.index:
                row = scores.loc[t]
                score = int(row.get("Tech Score", 50) * 0.55 + row.get("Fund. Score", 50) * 0.45)
            if score >= tech_min_score:
                kept.append(t)
            else:
                tech_report.append((t, score, scores.loc[t, "Señal"]
                                    if not scores.empty and t in scores.index else "—"))
        if len(kept) < 2:
            notes.append("El filtro técnico eliminaba demasiados activos; no se aplicó.")
            tech_report = []
        else:
            valid = kept
            ret_df = hist[valid].pct_change().dropna(how="all")

    # El peso máximo debe permitir llegar a 100% con los activos disponibles
    feasible = 1.0 / len(valid) + 0.005
    if max_w < feasible:
        notes.append(f"Con {len(valid)} activos el peso máximo por activo no puede ser menor a "
                     f"{feasible:.0%}; se usó ese valor.")
        max_w = feasible

    # ── Límite de activos nuevos (antes de optimizar) ─────────
    extra_in = [t for t in extra if t in valid]
    if max_new is not None and max_new < len(extra_in):
        with st.spinner("Eligiendo los mejores candidatos nuevos…"):
            pre = optimize_to_target_weights(
                valid, ret_df, rf_rate, strategy, max_w, n_clusters=n_clusters,
                max_cluster_w=max_cluster_w, locked_tickers=locked, min_assets=2, max_assets=None,
                current_weights=cur_w, stability=stability)
        ranked = sorted(extra_in, key=lambda t: -pre.get(t, 0))
        drop = set(ranked[max_new:])
        if drop:
            valid = [t for t in valid if t not in drop]
            ret_df = hist[valid].pct_change().dropna(how="all")
            notes.append(f"Por el límite de activos nuevos se dejaron fuera: "
                         f"**{', '.join(sorted(drop))}**.")

    with st.spinner(f"Optimizando {len(valid)} activos…"):
        w = optimize_to_target_weights(
            valid, ret_df, rf_rate, strategy, max_w, n_clusters=n_clusters,
            max_cluster_w=max_cluster_w, locked_tickers=locked,
            min_assets=min(min_assets, len(valid)), max_assets=max_assets,
            current_weights=cur_w, stability=stability)

    mu_arr  = _robust_mu(ret_df, valid)
    cov_arr = _robust_cov(ret_df, valid)
    w_arr   = np.array([w.get(t, 0) for t in valid])
    st.session_state.update({
        "opt_weights_generated": w,
        "opt_strategy_used":     strategy,
        "opt_locked2":           list(locked),
        "opt_min_assets_used":   int(min_assets),
        "opt_tech_report":       tech_report,
        "opt_cov":               cov_arr,
        "opt_stats":             _portfolio_stats(w_arr, mu_arr, cov_arr, rf_rate),
        "opt_frontier":          get_frontier_points(valid, ret_df, rf_rate, max_w),
        "opt_valid_t":           valid,
        "opt_mu":                dict(zip(valid, mu_arr)),
        "opt_vol_assets":        dict(zip(valid, np.sqrt(np.diag(cov_arr)))),
        "opt_universe_used":     sorted(universe),
        "opt_notes":             notes,
        "opt_cur_w":             dict(cur_w),
        "opt_max_w_used":        float(max_w),
        "opt_stability_used":    float(stability),
        "opt_turnover":          0.5 * sum(abs(w.get(t, 0) - cur_w.get(t, 0))
                                           for t in set(w) | set(cur_w)),
    })
    return True


def _reb_optimizer_panel(hdf: pd.DataFrame, bench: str, rf_rate: float) -> dict | None:
    """Configuración + resultado del optimizador. Devuelve los pesos óptimos o None."""
    import math
    held = hdf["Ticker"].unique().tolist()

    with st.container(border=True):
        c1, c2 = st.columns(2, gap="large")
        with c1:
            strategy = st.selectbox(
                "Estrategia", STRATEGIES, key="opt_strategy",
                format_func=lambda s: _STRATEGY_INFO.get(s, (s, ""))[0])
            st.caption(_STRATEGY_INFO.get(strategy, ("", ""))[1])
            extra_raw = st.text_input(
                "Activos adicionales a considerar (separados por coma)",
                placeholder="AAPL, MSFT, GLD", key="opt_extra",
                help="Sin límite de cantidad. Se suman a tus posiciones actuales.")
        extra = [t for t in dict.fromkeys(x.strip().upper() for x in extra_raw.split(","))
                 if t and t not in held]
        universe = held + extra
        n = len(universe)
        with c2:
            lo_w = min(100, max(5, math.ceil(100 / max(n, 1)) + 1))
            _clamp_state("opt_maxw", lo_w, 100, 25)
            max_w = st.slider("Peso máximo por activo (%)", min_value=lo_w, max_value=100,
                              key="opt_maxw") / 100
            st.session_state["opt_locked"] = [
                t for t in st.session_state.get("opt_locked", []) if t in universe]
            locked = st.multiselect(
                "🔒 No vender estos activos", options=universe, key="opt_locked",
                help="El optimizador nunca los dejará por debajo de su peso actual.")
            stab_lbl = st.radio(
                "¿Cuánto puede cambiar mi portafolio?", list(_STABILITY_LEVELS),
                key="opt_stability", horizontal=True,
                help="Poco / Moderado: parte de lo que ya tienes y solo propone cambios que "
                     "valgan la pena, así las recomendaciones no se contradicen de un mes a otro. "
                     "Libre: ignora tu portafolio y calcula el ideal desde cero.")
            stability = _STABILITY_LEVELS[stab_lbl]
        st.markdown(
            f"<div style='font-family:IBM Plex Mono,monospace;font-size:0.74rem;color:#8f8b82;'>"
            f"Universo ({n} activos): <span style='color:#d6d2c8;'>{' · '.join(held)}</span>"
            + (f" <span style='color:#3fbf8f;'>+ {' · '.join(extra)}</span>" if extra else "")
            + "</div>", unsafe_allow_html=True)

        with st.expander("Opciones avanzadas"):
            a1, a2 = st.columns(2, gap="large")
            with a1:
                keep_all = st.toggle(
                    "Conservar todas mis posiciones actuales", key="opt_keep_all",
                    help="Activado: ninguna posición actual se liquida por completo. "
                         "Desactivado: el optimizador puede sacar activos del portafolio.")
                limit_n = st.toggle("Limitar el número de posiciones", key="opt_limit_n",
                                    help="Por defecto no hay límite: puedes tener 10, 20 o más.")
                max_assets = None
                if limit_n and n >= 2:
                    _clamp_state("opt_max_assets", 2, n, n)
                    max_assets = int(st.number_input(
                        "Máximo de posiciones en el resultado", min_value=2, max_value=n,
                        step=1, key="opt_max_assets"))
                    if max_assets >= n:
                        max_assets = None
                max_new = None
                if extra:
                    _clamp_state("opt_max_new", 0, len(extra), len(extra))
                    max_new = int(st.number_input(
                        "Máximo de activos nuevos a incorporar", min_value=0,
                        max_value=len(extra), step=1, key="opt_max_new",
                        help="De los adicionales, cuántos pueden entrar como máximo."))
            with a2:
                n_clusters, max_cluster_w = 4, 0.40
                if strategy == "SmartCluster":
                    nc_max = max(2, min(8, n // 2))
                    if nc_max > 2:
                        _clamp_state("opt_nclusters", 2, nc_max, min(4, nc_max))
                        n_clusters = st.slider("Grupos de activos parecidos", min_value=2,
                                               max_value=nc_max, key="opt_nclusters")
                    else:
                        n_clusters = 2
                    lo_c = min(100, max(20, math.ceil(100 / n_clusters) + 5))
                    _clamp_state("opt_maxcluster", lo_c, 100, max(40, lo_c))
                    max_cluster_w = st.slider("Peso máximo por grupo (%)", min_value=lo_c,
                                              max_value=100, key="opt_maxcluster") / 100
                use_tech = st.toggle(
                    "Excluir activos con señal técnica de venta", key="opt_use_tech",
                    help="Calcula RSI, momentum y fundamentales; los de peor puntaje no "
                         "entran al optimizador. Los protegidos nunca se excluyen.")
                tech_min = 35
                if use_tech:
                    tech_min = st.slider("Puntaje mínimo para incluir", min_value=10,
                                         max_value=70, value=35, step=5, key="opt_tech_score")
            min_assets = len(held) if keep_all else 0
            if max_assets is not None and keep_all and max_assets < len(held):
                st.caption("⚠️ El límite de posiciones es menor que las que tienes hoy: "
                           "se liquidarán las de menor peso óptimo.")
                min_assets = 0

        run = st.button("🧠 Calcular pesos óptimos", type="primary", key="run_opt",
                        disabled=(n < 2))
        if n < 2:
            st.caption("Se necesitan al menos 2 activos para optimizar.")

    if run:
        _run_portfolio_optimization(
            hdf, universe, extra, bench, rf_rate, strategy, max_w, list(locked),
            min_assets, max_assets, max_new, n_clusters, max_cluster_w, use_tech, tech_min,
            stability=stability)

    w = st.session_state.get("opt_weights_generated")
    if not w:
        st.info("Elige la estrategia y presiona **Calcular pesos óptimos**. "
                "El plan de operaciones aparecerá abajo.")
        return None

    if (st.session_state.get("opt_universe_used") != sorted(universe)
            or st.session_state.get("opt_strategy_used") != strategy):
        st.warning("Cambiaste la estrategia o el universo: el resultado de abajo es del "
                   "cálculo anterior. Presiona **Calcular pesos óptimos** para actualizarlo.")
    for note in st.session_state.get("opt_notes", []):
        st.caption("ℹ️ " + note)
    _render_optimizer_summary(hdf, rf_rate)
    return {t: v for t, v in w.items() if v > 0.001}


def _render_optimizer_summary(hdf: pd.DataFrame, rf_rate: float) -> None:
    opt_ret, opt_vol, opt_sharpe = st.session_state["opt_stats"]
    strat   = st.session_state.get("opt_strategy_used", "")
    opt_w   = st.session_state.get("opt_weights_generated", {})
    valid_t = st.session_state.get("opt_valid_t", [])
    mu_d    = st.session_state.get("opt_mu", {})
    vol_d   = st.session_state.get("opt_vol_assets", {})
    locked  = st.session_state.get("opt_locked2", [])
    n_pos   = sum(1 for v in opt_w.values() if v > 0.005)

    k1, k2, k3, k4 = st.columns(4)
    with k1: kpi_card("Retorno esperado", f"{opt_ret:.1%}", "anual, estimado",
                      accent="#3fbf8f" if opt_ret > 0 else "#e2674a")
    with k2: kpi_card("Volatilidad", f"{opt_vol:.1%}", "anual", accent="#e3b23c")
    with k3: kpi_card("Sharpe", f"{opt_sharpe:.2f}", "retorno por unidad de riesgo",
                      accent="#6f9bd8")
    with k4: kpi_card("Cambio propuesto", f"{st.session_state.get('opt_turnover', 0):.0%}",
                      f"del portafolio · {n_pos} posiciones")
    dropped = st.session_state.get("opt_dropped_by_limit", [])
    if dropped:
        st.caption("✂️ Fuera por el límite de posiciones: **" + ", ".join(dropped) + "**. "
                   "Sube el límite o protégelas si quieres conservarlas.")

    tech_rep = st.session_state.get("opt_tech_report", [])
    if tech_rep:
        st.caption("🚫 Excluidos por señal técnica: "
                   + ", ".join(f"**{t}** (puntaje {sc})" for t, sc, _ in tech_rep))

    cb, _ = st.columns([1, 2])
    with cb:
        if st.button("💾 Guardar como mis pesos objetivo", key="adopt_opt_weights",
                     width="stretch",
                     help="Los copia a 'Mis pesos objetivo' para darles seguimiento en el Dashboard"):
            st.session_state["target_weights"] = {k: v for k, v in opt_w.items() if v > 0.001}
            _reb_reset_editor()
            st.session_state["_flash"] = "💾 Pesos óptimos guardados como tus pesos objetivo."
            st.rerun()

    with st.expander("📈 ¿Por qué estos pesos? — frontera eficiente, grupos y explicación"):
        frontier = st.session_state.get("opt_frontier", pd.DataFrame())
        show_cl = strat == "SmartCluster" and "smart_cluster_labels" in st.session_state
        g1, g2 = st.columns(2) if show_cl else (st.container(), None)
        if not frontier.empty:
            fig_ef = go.Figure()
            fig_ef.add_trace(go.Scatter(
                x=frontier["Volatilidad"] * 100, y=frontier["Retorno"] * 100, mode="markers",
                marker=dict(color=frontier["Sharpe"], colorscale="Viridis", size=4, opacity=0.5),
                name="Combinaciones posibles",
                hovertemplate="Vol: %{x:.1f}%  Ret: %{y:.1f}%<extra></extra>"))
            fig_ef.add_trace(go.Scatter(
                x=[vol_d.get(t, 0) * 100 for t in valid_t], y=[mu_d.get(t, 0) * 100 for t in valid_t],
                mode="markers+text", text=valid_t, textposition="top center",
                marker=dict(color="#8f8b82", size=8, symbol="circle-open", line=dict(width=1.5)),
                name="Activos", hovertemplate="%{text}<br>Vol:%{x:.1f}% Ret:%{y:.1f}%<extra></extra>"))
            fig_ef.add_trace(go.Scatter(
                x=[opt_vol * 100], y=[opt_ret * 100], mode="markers",
                marker=dict(color="#3fbf8f", size=18, symbol="star",
                            line=dict(color="white", width=1.5)), name="Portafolio óptimo"))
            fig_ef.update_layout(
                **_pl(), title="Frontera eficiente", height=360, hovermode="closest",
                xaxis_title="Volatilidad (%)", yaxis_title="Retorno esperado (%)",
                xaxis=dict(gridcolor="rgba(236,232,223,0.04)"),
                yaxis=dict(gridcolor="rgba(236,232,223,0.04)"),
                legend=dict(bgcolor="rgba(0,0,0,0)", orientation="h", y=-0.25))
            with g1:
                st.plotly_chart(fig_ef, width="stretch", config=PLOTLY_CONFIG)
        if show_cl:
            sc_labels = st.session_state["smart_cluster_labels"]
            sc_mu, sc_vol = st.session_state["smart_cluster_mu"], st.session_state["smart_cluster_vol"]
            ccols = ["#6f9bd8", "#3fbf8f", "#e3b23c", "#e2674a", "#b59cf0", "#e8964a", "#7cc4d8", "#e08fb5"]
            fig_sc = go.Figure()
            for k in sorted(set(sc_labels.values())):
                tk = [t for t, lbl in sc_labels.items() if lbl == k and t in sc_mu]
                fig_sc.add_trace(go.Scatter(
                    x=[sc_vol[t] * 100 for t in tk], y=[sc_mu[t] * 100 for t in tk],
                    mode="markers+text", name=f"Grupo {k + 1}", text=tk, textposition="top center",
                    marker=dict(size=[max(12, opt_w.get(t, 0) * 200) for t in tk],
                                color=ccols[k % len(ccols)], line=dict(color="white", width=1))))
            fig_sc.update_layout(
                **_pl(), title="Grupos de activos parecidos (tamaño = peso)", height=360,
                hovermode="closest", xaxis_title="Volatilidad (%)", yaxis_title="Retorno (%)",
                xaxis=dict(gridcolor="rgba(236,232,223,0.04)"),
                yaxis=dict(gridcolor="rgba(236,232,223,0.04)"),
                legend=dict(bgcolor="rgba(0,0,0,0)", orientation="h", y=-0.25))
            with g2:
                st.plotly_chart(fig_sc, width="stretch", config=PLOTLY_CONFIG)

        cur_w, _ = _current_weights(hdf, fetch_live_prices(tuple(sorted(hdf["Ticker"].tolist()))))
        min_used = st.session_state.get("opt_min_assets_used", 0)
        t_rules, t_ai = st.tabs(["📋 Explicación por reglas", "🤖 Narrativa con IA"])
        with t_rules:
            if valid_t:
                vol_arr = np.array([vol_d.get(t, 0) for t in valid_t])
                cov = st.session_state.get("opt_cov")
                if cov is None or len(cov) != len(valid_t):
                    cov = np.diag(vol_arr ** 2)
                st.markdown(_build_rebalance_explanation(
                    valid_tickers=valid_t, opt_weights=opt_w, current_weights=cur_w,
                    mu_arr=np.array([mu_d.get(t, 0) for t in valid_t]), cov_arr=cov,
                    rf=rf_rate, strategy=strat, locked=locked, min_assets=min_used,
                    max_w=st.session_state.get("opt_max_w_used"),
                    stability=st.session_state.get("opt_stability_used", 0.0),
                    dropped=dropped))
        with t_ai:
            ai_key = "ai_rebalance_explanation"
            gen = st.button("✨ Generar con IA", type="primary", key="gen_reb_ai")
            if gen:
                with st.spinner("Claude analizando…"):
                    st.session_state[ai_key] = _call_claude(_build_rebalance_ai_prompt(
                        strategy=strat, opt_weights=opt_w, current_weights=cur_w,
                        mu_dict=mu_d, vol_dict=vol_d, opt_ret=opt_ret, opt_vol=opt_vol,
                        opt_sharpe=opt_sharpe, locked=locked, min_assets=min_used),
                        max_tokens=3000)
            if ai_key in st.session_state:
                st.markdown(st.session_state[ai_key].replace("$", "\\$"))
            elif not (_load_anthropic_key() or st.session_state.get("anthropic_api_key", "")):
                st.caption("Configura tu API Key en ⚙️ Configuración (barra lateral).")


def tab_rebalance() -> None:
    hdf = holdings_df()
    if hdf.empty:
        st.info("📂  Agrega posiciones en **Portfolio** primero.")
        return

    bench   = st.session_state.get("benchmark", "SPY")
    rf_rate = st.session_state.get("rf_rate", 0.04)

    # Tickers enviados desde "Buscar ideas" → abrir el optimizador con ellos
    pend = st.session_state.pop("_pending_opt_extra", None)
    if pend:
        cur = [t.strip().upper() for t in st.session_state.get("opt_extra", "").split(",")
               if t.strip()]
        st.session_state["opt_extra"]  = ", ".join(dict.fromkeys(cur + list(pend)))
        st.session_state["reb_view"]   = _REB_VIEWS[0]
        st.session_state["reb_source"] = _REB_SOURCES[1]

    if st.session_state.pop("_reb_goto_opt", False):
        st.session_state["reb_view"]   = _REB_VIEWS[0]
        st.session_state["reb_source"] = _REB_SOURCES[1]

    view = st.radio("Sección", _REB_VIEWS, key="reb_view", horizontal=True,
                    label_visibility="collapsed")

    if view == _REB_VIEWS[1]:
        st.caption("Encuentra candidatos y mándalos al optimizador con un clic.")
        idea = st.radio("Herramienta", _REB_IDEAS, key="reb_idea", horizontal=True,
                        label_visibility="collapsed")
        if idea == _REB_IDEAS[0]:
            _render_swap_advisor(hdf)
        else:
            _render_discovery_tab()
        return

    held = hdf["Ticker"].tolist()
    prices_held = fetch_live_prices(tuple(sorted(held)))
    cur_w, nav = _current_weights(hdf, prices_held)
    if nav <= 0:
        st.error("No se pudieron obtener precios de tus posiciones. Intenta de nuevo en un momento.")
        return

    cfg = _reb_settings()

    section("1 · ¿A QUÉ PESOS QUIERES LLEGAR?")
    source = st.radio("Origen de los pesos", _REB_SOURCES, key="reb_source", horizontal=True,
                      label_visibility="collapsed")
    if source == _REB_SOURCES[0]:
        weights = _reb_manual_weights(hdf, cur_w)
    else:
        weights = _reb_optimizer_panel(hdf, bench, rf_rate)

    section("2 · PLAN DE OPERACIONES")
    if not weights:
        st.caption("Aparecerá aquí en cuanto haya pesos objetivo válidos.")
        return

    prices = fetch_live_prices(tuple(sorted(set(held) | set(weights))))
    no_px = [t for t in weights if float(prices.get(t, {}).get("price", 0) or 0) <= 0]
    if no_px:
        st.warning(f"Sin precio disponible para **{', '.join(no_px)}** (revisa el ticker). "
                   "Se excluyeron y el resto se re-escaló a 100%.")
        weights = {t: w for t, w in weights.items() if t not in no_px}
        tot = sum(weights.values())
        if tot <= 0:
            return
        weights = {t: w / tot for t, w in weights.items()}

    result = calculate_rebalance(
        holdings=hdf, target_weights=weights, prices=prices,
        new_capital=cfg["capital"], mode="passive" if cfg["passive"] else "active",
        min_trade_usd=cfg["min_trade"], commission_per_trade=cfg["commission"],
        drift_threshold=cfg["drift"],
    )
    if cfg["passive"] and cfg["capital"] <= 0:
        st.info("En modo **Solo comprar** necesitas indicar dinero nuevo a invertir "
                "(arriba) para que haya operaciones.")
    _render_rebalance_result(result, new_capital=cfg["capital"], key_prefix="reb")


def _render_swap_advisor(hdf: pd.DataFrame) -> None:
    section("SMART SWAP ADVISOR")
    st.caption(
        "Analiza todas tus posiciones con técnico + fundamental, "
        "busca candidatos automáticamente y propone swaps específicos "
        "que puedes aprobar o rechazar uno a uno."
    )

    col_s1, col_s2 = st.columns([1, 2], gap="large")

    with col_s1:
        section("CONFIGURACIÓN")

        n_candidates = st.slider("Candidatos a escanear:", 5, 30, 12, key="sw_ncand")
        candidate_pool_raw = st.text_input(
            "Pool manual (opcional, coma):",
            placeholder="NVDA, META, AAPL…",
            key="sw_pool",
            help="Vacío = escanea automáticamente el S&P 500.",
        )
        tech_w2    = st.slider("Peso análisis técnico (%):", 20, 80, 55, key="sw_tw") / 100
        fund_w2    = 1 - tech_w2
        sell_thr   = st.slider("Score mín. para mantener:", 20, 60, 35, key="sw_sell",
                               help="Posiciones bajo este score se marcan como candidatas a venta.")
        buy_thr    = st.slider("Score mín. para comprar:", 55, 85, 62, key="sw_buy")
        max_swaps  = st.slider("Máx. swaps a proponer:", 1, 5, 1, key="sw_maxswaps")

        # Locked tickers (no vender aunque el score sea bajo)
        tickers_now = hdf["Ticker"].unique().tolist() if not hdf.empty else []
        sw_locked   = st.multiselect(
            "🔒 No vender nunca:",
            options=tickers_now,
            default=[],
            key="sw_locked",
            help="Estas posiciones NO aparecerán como candidatas a venta aunque tengan score bajo.",
        )

        period_days2 = st.selectbox("Período análisis:", [90, 180, 365], index=1,
                                    key="sw_days", format_func=lambda d: f"{d} días")

        run_sw = st.button("🔍 Analizar & Generar Swaps", type="primary",
                           width="stretch", key="run_sw")

    with col_s2:
        if run_sw or "sw_result" in st.session_state:
            if run_sw:
                end_sw   = _today_dt()
                start_sw = end_sw - timedelta(days=period_days2)

                # Analizar posiciones actuales
                with st.spinner("Analizando posiciones actuales…"):
                    curr_scores = analyze_candidates(
                        tickers_now,
                        start_sw.strftime("%Y-%m-%d"),
                        end_sw.strftime("%Y-%m-%d"),
                    )

                # Seleccionar candidatos a venta (bajo score, no locked)
                sells_pool = []
                if not curr_scores.empty:
                    for t in tickers_now:
                        if t in sw_locked:
                            continue
                        if t in curr_scores.index:
                            sc = curr_scores.loc[t]
                            score = (sc.get("Tech Score", 50) * tech_w2 +
                                     sc.get("Fund. Score", 50) * fund_w2)
                            if score < sell_thr:
                                sells_pool.append((t, round(score), sc))

                sells_pool.sort(key=lambda x: x[1])  # peor primero

                # Buscar candidatos de compra
                pool_raw2 = [t.strip().upper()
                             for t in candidate_pool_raw.replace("\n"," ").split(",")
                             if t.strip()]
                if not pool_raw2:
                    import random as _rnd2
                    _avail2 = [t for t in UNIVERSE if t not in tickers_now]
                    _seed2  = int(_today_dt().strftime("%Y%m%d"))
                    _rng2   = _rnd2.Random(_seed2)
                    _rng2.shuffle(_avail2)
                    pool_raw2 = _avail2[:n_candidates * 6]   # pool amplio
                candidates2 = [t for t in pool_raw2 if t not in tickers_now][:n_candidates * 3]

                with st.spinner(f"Escaneando {len(candidates2)} candidatos…"):
                    cand_scores = analyze_candidates(
                        candidates2,
                        start_sw.strftime("%Y-%m-%d"),
                        end_sw.strftime("%Y-%m-%d"),
                    )

                # Recalcular score con pesos del usuario
                if not cand_scores.empty:
                    cand_scores["_score"] = (
                        cand_scores["Tech Score"] * tech_w2 +
                        cand_scores["Fund. Score"] * fund_w2
                    )
                    top_buys = (cand_scores[cand_scores["_score"] >= buy_thr]
                                .sort_values("_score", ascending=False)
                                .head(max_swaps * 2))
                else:
                    top_buys = pd.DataFrame()

                # Recalcular score para posiciones actuales también
                if not curr_scores.empty:
                    curr_scores["_score"] = (
                        curr_scores["Tech Score"] * tech_w2 +
                        curr_scores["Fund. Score"] * fund_w2
                    )

                st.session_state["sw_result"] = {
                    "sells_pool": sells_pool,
                    "top_buys":   top_buys,
                    "curr_scores": curr_scores,
                    "cand_scores": cand_scores,
                    "max_swaps":  max_swaps,
                    "sw_locked":  sw_locked,
                    "tech_w": tech_w2,
                    "fund_w": fund_w2,
                }
                # Reset per-swap decisions whenever a fresh analysis runs
                st.session_state["sw_decisions"] = {}

            res = st.session_state.get("sw_result", {})
            sells_pool  = res.get("sells_pool", [])
            top_buys    = res.get("top_buys", pd.DataFrame())
            curr_scores = res.get("curr_scores", pd.DataFrame())

            # ── Estado de posiciones actuales ─────────────
            section("ESTADO DE TUS POSICIONES")
            if not curr_scores.empty:
                df_curr = curr_scores.copy()
                df_curr["Mom 3M"] = pd.to_numeric(df_curr["Mom 3M"], errors="coerce") * 100
                df_curr["Score"] = df_curr["_score"].round(0).astype(int) if "_score" in df_curr.columns else 50
                df_curr["Estado"] = df_curr.apply(lambda r: (
                    "🔒 Protegida" if r.name in res.get("sw_locked",[])
                    else ("🔴 Candidata a venta" if r["Score"] < sell_thr
                          else ("🟡 Vigilar" if r["Score"] < (sell_thr + 10)
                                else "🟢 OK"))),
                    axis=1
                )
                st.dataframe(
                    df_curr[["Score","Estado","Señal","Tech Score",
                             "Fund. Score","RSI","Mom 3M","Ret. Período"]].reset_index(),
                    column_config={
                        "Ticker":      st.column_config.TextColumn("Ticker", width="small"),
                        "Score":       st.column_config.ProgressColumn("Score", format="%d",
                                                                        min_value=0, max_value=100),
                        "Estado":      st.column_config.TextColumn("Estado"),
                        "Señal":       st.column_config.TextColumn("Señal"),
                        "Tech Score":  st.column_config.NumberColumn("Técnico", format="%d"),
                        "Fund. Score": st.column_config.NumberColumn("Fundamental", format="%d"),
                        "RSI":         st.column_config.NumberColumn("RSI", format="%.1f"),
                        "Mom 3M":      st.column_config.NumberColumn("Mom 3M", format="%.1f%%"),
                        "Ret. Período":st.column_config.NumberColumn("Ret. %", format="%.1f%%"),
                    },
                    hide_index=True, width="stretch",
                )

            st.markdown("<br>", unsafe_allow_html=True)

            # ── Swaps propuestos ──────────────────────────
            section("SWAPS PROPUESTOS")

            # Per-swap decisions: {swap_index: True=accepted / False=rejected}
            sw_decisions = st.session_state.get("sw_decisions", {})

            if not sells_pool and top_buys.empty:
                st.success("✅ Todas tus posiciones tienen score aceptable y no hay "
                           "candidatos superiores. No se proponen swaps.")
            else:
                # Construir pares SELL → BUY
                n_pairs   = min(res.get("max_swaps", 3), max(len(sells_pool), 1))
                sell_list = [s[0] for s in sells_pool[:n_pairs]]
                buy_list  = (top_buys.index.tolist()[:n_pairs]
                             if not top_buys.empty else [])

                if not sell_list:
                    st.info("✅ Ninguna posición está por debajo del umbral de venta — "
                            "tu portafolio tiene señales técnicas/fundamentales aceptables. "
                            "Si quieres ver más candidatas a venta, **sube** el slider "
                            "'Score mín. para mantener' (ej. a 45–55).")
                if not buy_list:
                    st.info("Sin candidatos con score alto suficiente. "
                            "Baja el umbral 'Score mín. para comprar' o amplía el pool.")

                # ── Renderizar cada par con botones de decisión ──
                for i, (sell_t, sell_score, sell_row) in enumerate(sells_pool[:n_pairs]):
                    buy_t     = buy_list[i] if i < len(buy_list) else None
                    buy_row   = (top_buys.loc[buy_t]
                                 if buy_t and buy_t in top_buys.index else None)
                    buy_score = int(buy_row["_score"]) if buy_row is not None else None

                    sell_sig   = sell_row.get("Señal","—") if hasattr(sell_row,"get") else "—"
                    sell_ret   = sell_row.get("Ret. Período") if hasattr(sell_row,"get") else None
                    sell_ret_s = f"{sell_ret:+.1f}%" if sell_ret is not None else "n/d"

                    buy_sig   = (buy_row.get("Señal","—")
                                 if buy_row is not None and hasattr(buy_row,"get") else "—")
                    buy_ret   = (buy_row.get("Ret. Período")
                                 if buy_row is not None and hasattr(buy_row,"get") else None)
                    buy_ret_s = f"{buy_ret:+.1f}%" if buy_ret is not None else "n/d"

                    decision = sw_decisions.get(i)  # None=pending, True=accepted, False=rejected

                    # Card visual state based on decision
                    if decision is True:
                        card_border  = "rgba(63,191,143,0.45)"
                        card_bg      = "rgba(63,191,143,0.04)"
                        status_badge = ("<span style='background:rgba(63,191,143,0.15);"
                                        "color:#3fbf8f;padding:2px 10px;border-radius:20px;"
                                        "font-size:0.7rem;font-weight:700;'>✅ ACEPTADO</span>")
                    elif decision is False:
                        card_border  = "rgba(143,139,130,0.25)"
                        card_bg      = "rgba(18,21,20,0.6)"
                        status_badge = ("<span style='background:rgba(143,139,130,0.15);"
                                        "color:#8f8b82;padding:2px 10px;border-radius:20px;"
                                        "font-size:0.7rem;font-weight:700;'>❌ RECHAZADO</span>")
                    else:
                        card_border  = "rgba(236,232,223,0.08)"
                        card_bg      = "rgba(20,23,22,0.85)"
                        status_badge = ("<span style='background:rgba(227,178,60,0.15);"
                                        "color:#e3b23c;padding:2px 10px;border-radius:20px;"
                                        "font-size:0.7rem;font-weight:700;'>⏳ PENDIENTE</span>")

                    # Pre-build buy panel HTML to avoid backslash in f-string
                    if buy_t:
                        buy_name_html  = (f"<div style='font-size:1.3rem;font-weight:800;"
                                          f"color:#f2efe8;font-family:IBM Plex Mono,monospace;'>"
                                          f"{buy_t}</div>")
                        buy_sig_html   = (f"<div style='font-size:0.78rem;color:#b4b0a6;"
                                          f"margin-top:4px;'>{buy_sig}</div>")
                        buy_score_clr  = "color:#3fbf8f;"
                        buy_score_html = (f"<div style='font-size:0.72rem;color:#8f8b82;"
                                          f"margin-top:2px;'>Ret: {buy_ret_s} &nbsp;·&nbsp; "
                                          f"Score: <span style='{buy_score_clr}'>"
                                          f"{buy_score}</span></div>"
                                          if buy_score is not None else "")
                    else:
                        buy_name_html  = ("<div style='font-size:0.85rem;color:#8f8b82;'>"
                                          "Sin candidato disponible</div>")
                        buy_sig_html   = ""
                        buy_score_html = ""

                    st.markdown(f"""
<div style="background:{card_bg};border:1px solid {card_border};
        border-radius:10px;padding:18px 20px;margin-bottom:6px;">
  <div style="display:flex;justify-content:space-between;align-items:center;margin-bottom:12px;">
<div style="font-size:0.62rem;font-weight:700;letter-spacing:2px;color:#6b6861;
            text-transform:uppercase;font-family:IBM Plex Mono,monospace;">SWAP #{i+1}</div>
{status_badge}
  </div>
  <div style="display:grid;grid-template-columns:1fr 40px 1fr;gap:12px;align-items:center;">
<div style="background:rgba(226,103,74,0.07);border:1px solid rgba(226,103,74,0.2);
            border-radius:12px;padding:14px 16px;">
  <div style="font-size:0.65rem;color:#e2674a;text-transform:uppercase;
              letter-spacing:1px;font-family:IBM Plex Mono,monospace;margin-bottom:6px;">VENDER</div>
  <div style="font-size:1.3rem;font-weight:800;color:#f2efe8;
              font-family:IBM Plex Mono,monospace;">{sell_t}</div>
  <div style="font-size:0.78rem;color:#b4b0a6;margin-top:4px;">{sell_sig}</div>
  <div style="font-size:0.72rem;color:#8f8b82;margin-top:2px;">
    Ret: {sell_ret_s} &nbsp;·&nbsp; Score: <span style="color:#e2674a;">{sell_score}</span>
  </div>
</div>
<div style="text-align:center;font-size:1.4rem;color:#6b6861;">→</div>
<div style="background:rgba(63,191,143,0.07);border:1px solid rgba(63,191,143,0.2);
            border-radius:12px;padding:14px 16px;">
  <div style="font-size:0.65rem;color:#3fbf8f;text-transform:uppercase;
              letter-spacing:1px;font-family:IBM Plex Mono,monospace;margin-bottom:6px;">COMPRAR</div>
  {buy_name_html}
  {buy_sig_html}
  {buy_score_html}
</div>
  </div>
</div>""", unsafe_allow_html=True)

                    # Accept / Reject buttons (or Undo if already decided)
                    if decision is None:
                        _bc1, _bc2, _bc3 = st.columns([2, 1, 1])
                        with _bc2:
                            if st.button("✅ Aceptar", key=f"sw_accept_{i}",
                                         type="primary", width="stretch"):
                                st.session_state.setdefault("sw_decisions", {})[i] = True
                                st.rerun()
                        with _bc3:
                            if st.button("❌ Rechazar", key=f"sw_reject_{i}",
                                         width="stretch"):
                                st.session_state.setdefault("sw_decisions", {})[i] = False
                                st.rerun()
                    else:
                        _, _bundo = st.columns([5, 1])
                        with _bundo:
                            if st.button("↩️ Deshacer", key=f"sw_undo_{i}",
                                         width="stretch"):
                                st.session_state["sw_decisions"].pop(i, None)
                                st.rerun()
                    st.markdown("<div style='margin-bottom:4px;'></div>",
                                unsafe_allow_html=True)

                # Tabla completa de candidatos
                if not top_buys.empty:
                    with st.expander(f"📋 Todos los candidatos analizados ({len(top_buys)})"):
                        disp_cand = top_buys[["_score","Señal","Tech Score",
                                               "Fund. Score","RSI","Mom 3M","Ret. Período"]].copy()
                        disp_cand = disp_cand.rename(columns={"_score":"Score"})
                        disp_cand["Mom 3M"] = pd.to_numeric(disp_cand["Mom 3M"], errors="coerce") * 100
                        st.dataframe(
                            disp_cand.reset_index(),
                            column_config={
                                "Ticker":      st.column_config.TextColumn("Ticker", width="small"),
                                "Score":       st.column_config.ProgressColumn("Score", format="%.0f",
                                                                                min_value=0, max_value=100),
                                "Señal":       st.column_config.TextColumn("Señal"),
                                "Tech Score":  st.column_config.NumberColumn("Técnico", format="%d"),
                                "Fund. Score": st.column_config.NumberColumn("Fundamental", format="%d"),
                                "RSI":         st.column_config.NumberColumn("RSI", format="%.1f"),
                                "Mom 3M":      st.column_config.NumberColumn("Mom 3M", format="%.1f%%"),
                                "Ret. Período":st.column_config.NumberColumn("Ret. %", format="%.1f%%"),
                            },
                            hide_index=True, width="stretch",
                        )

                # ── Resumen y acción sobre swaps aceptados ─
                accepted_idx = [idx for idx, v in sw_decisions.items() if v is True]
                if accepted_idx:
                    st.markdown("<br>", unsafe_allow_html=True)
                    section("RESUMEN — SWAPS ACEPTADOS")

                    for idx in sorted(accepted_idx):
                        if idx >= len(sells_pool[:n_pairs]):
                            continue
                        _st, _ss, _ = sells_pool[idx]
                        _bt = buy_list[idx] if idx < len(buy_list) else None
                        if _bt:
                            st.markdown(
                                f"**Swap #{idx+1}:** Vender `{_st}` (score {_ss})"
                                f" → Comprar `{_bt}`"
                            )
                        else:
                            st.markdown(
                                f"**Swap #{idx+1}:** Vender `{_st}` (score {_ss})"
                                f" — sin candidato de compra disponible"
                            )

                    accepted_buys = [buy_list[idx] for idx in sorted(accepted_idx)
                                     if idx < len(buy_list) and buy_list[idx]]
                    if accepted_buys:
                        st.markdown("<br>", unsafe_allow_html=True)
                        st.markdown(
                            "<div style='font-size:0.62rem;font-weight:700;letter-spacing:2px;"
                            "color:#6b6861;text-transform:uppercase;font-family:IBM Plex Mono,monospace;"
                            "margin-bottom:8px;'>LLEVAR AL OPTIMIZADOR</div>",
                            unsafe_allow_html=True)
                        st.caption(
                            "Solo los swaps **aceptados** se añaden al universo del "
                            "**🧠 Optimizador** para que el algoritmo decida "
                            "el peso óptimo de cada uno.")
                        st.code(", ".join(accepted_buys), language=None)
                        if st.button("➕ Agregar aceptados al universo de optimización",
                                     type="primary", width="stretch",
                                     key="sw_to_opt"):
                            st.session_state["_pending_opt_extra"] = list(accepted_buys)
                            st.session_state["_flash"] = (
                                f"✅ {', '.join(accepted_buys)} añadidos al universo de "
                                "🧠 Optimizador.")
                            st.rerun()
        else:
            st.info("Configura los parámetros y presiona **Analizar & Generar Swaps**.")


# ─────────────────────────────────────────────────────────────
# Plan de operaciones (resultado del rebalanceo)
# ─────────────────────────────────────────────────────────────

def _render_rebalance_result(result: dict, new_capital: float = 0.0,
                             key_prefix: str = "reb") -> None:
    if not result.get("ok"):
        st.error(result.get("error", "Error desconocido."))
        return

    trades = result.get("trades", [])
    sells  = [t for t in trades if t["Acción"] == "SELL"]
    buys   = [t for t in trades if t["Acción"] == "BUY"]
    holds  = [t for t in trades if t["Acción"] == "HOLD"]
    orders = sells + buys
    D = "&#36;"   # "$" escapado: dos signos en una línea se interpretarían como fórmula

    def _why(t: dict) -> str:
        # El detalle "6.5% → 15.0%" ya está en la columna de pesos: no repetirlo
        import re
        return re.sub(r" · \d+\.\d%\s*→\s*\d+\.\d%", "", t.get("Razón", "")).replace("$", D)

    if not orders:
        st.success("✅ Tu portafolio ya está alineado con el objetivo: no hace falta operar.")
    else:
        sells_tot, buys_tot = result["sells_total"], result["buys_total"]
        comm = result.get("estimated_commissions", 0) or 0
        net = buys_tot - sells_tot + comm          # efectivo que hay que poner
        if net > 0.5:
            cash_lbl, cash_val, cash_clr = "Efectivo a aportar", f"{D}{net:,.2f}", "#6f9bd8"
            cash_sub = (f"de tus {D}{new_capital:,.0f} nuevos" if new_capital > 0
                        else "no cubierto por las ventas")
        elif net < -0.5:
            cash_lbl, cash_val, cash_clr = "Efectivo que sobra", f"{D}{-net:,.2f}", "#3fbf8f"
            cash_sub = "queda libre tras operar"
        else:
            cash_lbl, cash_val, cash_clr = "Efectivo neto", f"{D}0", "#8f8b82"
            cash_sub = "las ventas pagan las compras"

        def _stat(label, value, sub, clr):
            return (f"<div style='flex:1;min-width:150px;background:rgba(236,232,223,0.03);"
                    f"border:1px solid rgba(236,232,223,0.08);border-radius:12px;padding:12px 16px;'>"
                    f"<div style='font-size:0.6rem;letter-spacing:1px;color:#8f8b82;"
                    f"text-transform:uppercase;'>{label}</div>"
                    f"<div style='font-size:1.25rem;font-weight:700;color:{clr};line-height:1.3;'>{value}</div>"
                    f"<div style='font-size:0.68rem;color:#6b6861;'>{sub}</div></div>")

        st.markdown(
            "<div style='display:flex;gap:10px;flex-wrap:wrap;font-family:IBM Plex Mono,monospace;"
            "margin-bottom:12px;'>"
            + _stat("Vender", f"{D}{sells_tot:,.2f}",
                    f"{len(sells)} orden{'es' if len(sells) != 1 else ''}", "#e2674a" if sells else "#8f8b82")
            + _stat("Comprar", f"{D}{buys_tot:,.2f}",
                    f"{len(buys)} orden{'es' if len(buys) != 1 else ''}", "#3fbf8f" if buys else "#8f8b82")
            + _stat(cash_lbl, cash_val, cash_sub, cash_clr)
            + _stat("Rotación", f"{result['turnover']:.1%}",
                    (f"comisiones {D}{comm:,.2f}" if comm > 0 else "del portafolio que se vende"),
                    "#e3b23c")
            + "</div>",
            unsafe_allow_html=True,
        )

        # ── Una sola tabla de órdenes: primero ventas, luego compras ──
        max_w = max([max(t["Peso Actual"], t["Peso Objetivo"]) for t in orders] + [0.01])
        rows_html = ""
        for i, t in enumerate(orders, 1):
            sell = t["Acción"] == "SELL"
            clr, rgb = ("#e2674a", "226,103,74") if sell else ("#3fbf8f", "63,191,143")
            wa, wo = t["Peso Actual"], t["Peso Objetivo"]
            bar = (f"<div style='position:relative;height:6px;background:rgba(236,232,223,0.06);"
                   f"border-radius:3px;margin-top:4px;min-width:90px;'>"
                   f"<div style='position:absolute;left:0;top:0;height:6px;border-radius:3px;"
                   f"width:{wa / max_w * 100:.0f}%;background:rgba(143,139,130,0.55);'></div>"
                   f"<div style='position:absolute;top:-2px;height:10px;width:2px;"
                   f"left:{min(wo / max_w * 100, 99):.0f}%;background:{clr};'></div></div>")
            rows_html += (
                f"<tr style='border-bottom:1px solid rgba(236,232,223,0.05);'>"
                f"<td style='padding:9px 10px;color:#6b6861;'>{i}</td>"
                f"<td style='padding:9px 10px;'><span style='background:rgba({rgb},0.14);color:{clr};"
                f"border-radius:6px;padding:3px 9px;font-weight:700;font-size:0.72rem;'>"
                f"{'VENDER' if sell else 'COMPRAR'}</span></td>"
                f"<td style='padding:9px 10px;color:#f2efe8;font-weight:700;'>{t['Ticker']}</td>"
                f"<td style='padding:9px 10px;text-align:right;color:{clr};font-weight:700;'>"
                f"{D}{abs(t['Delta USD']):,.2f}</td>"
                f"<td style='padding:9px 10px;text-align:right;color:#d6d2c8;'>{abs(t.get('Acciones', 0)):.4f}</td>"
                f"<td style='padding:9px 10px;text-align:right;color:#8f8b82;'>{D}{t['Precio']:,.2f}</td>"
                f"<td style='padding:9px 10px;color:#d6d2c8;white-space:nowrap;'>"
                f"{wa:.1%} → <b style='color:#f2efe8;'>{wo:.1%}</b>{bar}</td>"
                f"<td style='padding:9px 10px;color:#8f8b82;font-family:Instrument Sans,sans-serif;"
                f"font-size:0.74rem;'>{_why(t)}</td></tr>"
            )
        th = ("padding:8px 10px;font-size:0.62rem;letter-spacing:.8px;color:#6b6861;"
              "text-transform:uppercase;font-weight:700;white-space:nowrap;")
        st.markdown(
            "<div style='overflow-x:auto;border:1px solid rgba(236,232,223,0.08);border-radius:10px;'>"
            "<table style='width:100%;border-collapse:collapse;font-family:IBM Plex Mono,monospace;"
            "font-size:0.8rem;'><thead><tr style='background:rgba(236,232,223,0.03);'>"
            f"<th style='{th}text-align:left;'>#</th><th style='{th}text-align:left;'>Orden</th>"
            f"<th style='{th}text-align:left;'>Ticker</th><th style='{th}text-align:right;'>Monto USD</th>"
            f"<th style='{th}text-align:right;'>Títulos</th><th style='{th}text-align:right;'>Precio</th>"
            f"<th style='{th}text-align:left;'>Peso: hoy → objetivo</th>"
            f"<th style='{th}text-align:left;'>Motivo</th></tr></thead>"
            f"<tbody>{rows_html}</tbody></table></div>"
            "<div style='font-size:0.68rem;color:#6b6861;margin:6px 2px 12px;'>"
            "Ejecuta primero las ventas y luego las compras. En tu broker captura el "
            "<b>Monto USD</b> (o los títulos si no acepta montos). La marca de color en la barra "
            "es el peso objetivo.</div>",
            unsafe_allow_html=True,
        )

        swaps = result.get("swap_pairs", [])
        if swaps:
            st.caption("🔄 Swaps (la venta financia la compra): " + " · ".join(
                f"**{sp['sell']}** → **{sp['buy']}**" for sp in swaps))

        exec_df = pd.DataFrame([{
            "Ticker": t["Ticker"], "Acción": t["Acción"], "Monto $": round(abs(t["Delta USD"]), 2),
            "Títulos": round(abs(t.get("Acciones", 0)), 6), "Precio": round(t["Precio"], 4),
            "Razón": t.get("Razón", ""),
        } for t in orders])
        a1, a2, _ = st.columns([1.3, 1, 1.2])
        with a2:
            st.download_button(
                "⬇️ Descargar (.csv)", data=exec_df.to_csv(index=False), width="stretch",
                file_name=f"rebalanceo_{_now_mx().strftime('%Y%m%d_%H%M')}.csv",
                mime="text/csv", key=f"{key_prefix}_dl_plan")
        with a1:
            with st.popover("✅ Ya las ejecuté — registrar en mi log", width="stretch"):
                st.caption("Se agregan como compras/ventas. Corrige títulos o precio si tu broker "
                           "ejecutó distinto; pon 0 títulos para omitir una orden.")
                held = holdings_df().set_index("Ticker")["Shares"].to_dict()
                reg_df = pd.DataFrame([{
                    "Ticker":  t["Ticker"],
                    "Tipo":    t["Acción"],
                    "Títulos": round(min(abs(t.get("Acciones", 0)), held.get(t["Ticker"], 0.0))
                                     if t["Acción"] == "SELL" else abs(t.get("Acciones", 0)), 6),
                    "Precio":  round(float(t["Precio"]), 4),
                } for t in orders])
                reg_edit = st.data_editor(
                    reg_df, hide_index=True, width="stretch", key=f"{key_prefix}_reg_ed",
                    disabled=["Ticker", "Tipo"],
                    column_config={
                        "Títulos": st.column_config.NumberColumn(format="%.6f", min_value=0),
                        "Precio":  st.column_config.NumberColumn(format="$%.4f", min_value=0),
                    },
                )
                reg_date = st.date_input("Fecha de ejecución:", value=_today_mx(),
                                         key=f"{key_prefix}_reg_dt")
                valid_rows = reg_edit[(reg_edit["Títulos"] > 0) & (reg_edit["Precio"] > 0)]
                if st.button(f"Registrar {len(valid_rows)} operación(es)", type="primary",
                             key=f"{key_prefix}_reg_btn", disabled=valid_rows.empty):
                    _push_undo("registrar rebalanceo")
                    new_rows = [{
                        "Ticker": r["Ticker"], "Type": r["Tipo"],
                        "Shares": float(min(r["Títulos"], held.get(r["Ticker"], 0.0))
                                        if r["Tipo"] == "SELL" else r["Títulos"]),
                        "Price": float(r["Precio"]), "Date": str(reg_date),
                        "Notes": "Rebalanceo ejecutado",
                    } for _, r in valid_rows.iterrows()]
                    st.session_state["transactions"] = (
                        list(st.session_state.get("transactions", [])) + new_rows)
                    _reb_reset_editor()
                    st.session_state["_flash"] = (f"✅ {len(new_rows)} operaciones registradas. "
                                                  "Puedes deshacerlo en Portfolio → Log.")
                    st.rerun()

    if holds:
        with st.expander(f"📌 Sin cambio — {len(holds)} posición{'es' if len(holds) != 1 else ''}"):
            st.markdown("".join(
                f"<div style='display:flex;justify-content:space-between;gap:12px;padding:6px 0;"
                f"border-bottom:1px solid rgba(236,232,223,0.04);font-family:IBM Plex Mono,monospace;"
                f"font-size:0.8rem;'><span style='font-weight:700;color:#f2efe8;min-width:70px;'>{t['Ticker']}</span>"
                f"<span style='color:#8f8b82;flex:1;'>{_why(t)}</span>"
                f"<span style='color:#b4b0a6;'>{t['Peso Actual']:.1%} → {t['Peso Objetivo']:.1%}</span></div>"
                for t in holds), unsafe_allow_html=True)

    # ── Pesos: hoy vs objetivo (barras horizontales: caben 10, 20 o más activos) ──
    cw, tw = result["current_weights"], result["target_weights"]
    all_t = sorted(set(cw) | set(tw), key=lambda t: (tw.get(t, 0), cw.get(t, 0)))
    fig_ba = go.Figure()
    fig_ba.add_trace(go.Bar(
        name="Hoy", y=all_t, x=[cw.get(t, 0) * 100 for t in all_t], orientation="h",
        marker_color="rgba(143,139,130,0.6)",
        hovertemplate="%{y}: %{x:.1f}%<extra>Hoy</extra>"))
    fig_ba.add_trace(go.Bar(
        name="Objetivo", y=all_t, x=[tw.get(t, 0) * 100 for t in all_t], orientation="h",
        marker_color="#6f9bd8",
        hovertemplate="%{y}: %{x:.1f}%<extra>Objetivo</extra>"))
    _ba_layout = dict(PLOTLY_LAYOUT)
    _ba_layout.update({
        "barmode": "group", "height": max(240, 34 * len(all_t) + 90),
        "hovermode": "y unified",
        "margin": dict(t=36, b=30, l=70, r=20),
        "legend": dict(orientation="h", y=1.0, yanchor="bottom", x=0, bgcolor="rgba(0,0,0,0)",
                       traceorder="reversed"),
    })
    fig_ba.update_layout(**_ba_layout)
    st.caption("Pesos de cada activo: hoy vs objetivo")
    fig_ba.update_xaxes(ticksuffix="%")
    st.plotly_chart(fig_ba, width="stretch", config=PLOTLY_CONFIG)


# ─────────────────────────────────────────────────────────────
# TAB 4: PERFORMANCE VS BENCHMARK
# ─────────────────────────────────────────────────────────────

# ─────────────────────────────────────────────────────────────
# DEEP ANALYSIS ENGINE
# ─────────────────────────────────────────────────────────────

@st.cache_data(ttl=3600, show_spinner=False)
def fetch_deep_analysis(ticker: str) -> dict:
    """
    Análisis completo de un activo:
      · Fundamentales: EBITDA, EV/EBITDA, ratios clave
      · Consenso de analistas: buy/hold/sell, precio objetivo
      · Noticias recientes (últimas 5)
      · Histórico: retornos 1M/3M/6M/1Y, volatilidad, Sharpe, max DD
    """
    out = {
        "ticker": ticker, "name": ticker, "sector": "—", "industry": "—",
        "currency": "USD", "price": 0.0, "change_1d": 0.0,
        # Valuación
        "pe":  None, "forward_pe": None, "peg": None,
        "ev_ebitda": None, "pb": None, "ps": None,
        # Calidad
        "roe": None, "roa": None, "profit_margin": None,
        "op_margin": None, "rev_growth": None, "earn_growth": None,
        "ebitda": None, "fcf": None,
        # Salud financiera
        "debt_equity": None, "current_ratio": None,
        # Analistas
        "analyst_key": None, "n_analysts": 0,
        "target_mean": None, "target_high": None, "target_low": None,
        "upside": None,
        "buy": 0, "hold": 0, "sell": 0,
        # Noticias
        "news": [],
        # Histórico
        "ret_1m": None, "ret_3m": None, "ret_6m": None, "ret_1y": None,
        "vol_1y": None, "sharpe_1y": None, "max_dd_1y": None,
        # Scores
        "score_fund": 50, "score_analyst": 50, "score_hist": 50, "score_total": 50,
        "ok": False, "error": None,
    }

    try:
        tk   = yf.Ticker(ticker)
        info = tk.info or {}

        # ── Identidad y precio ───────────────────────────────
        out["name"]      = info.get("longName") or info.get("shortName") or ticker
        out["sector"]    = info.get("sector",   "—")
        out["industry"]  = info.get("industry", "—")
        out["currency"]  = info.get("currency", "USD")
        out["price"]     = float(info.get("currentPrice") or info.get("regularMarketPrice") or 0)
        prev = float(info.get("regularMarketPreviousClose") or info.get("previousClose") or 0)
        out["change_1d"] = (out["price"] - prev) / prev if prev > 0 else 0.0

        # ── Valuación ────────────────────────────────────────
        def _f(key): return round(float(v), 2) if (v := info.get(key)) is not None else None

        out["pe"]         = _f("trailingPE")
        out["forward_pe"] = _f("forwardPE")
        out["peg"]        = _f("pegRatio")
        out["ev_ebitda"]  = _f("enterpriseToEbitda")
        out["pb"]         = _f("priceToBook")
        out["ps"]         = _f("priceToSalesTrailing12Months")

        # ── Calidad / Rentabilidad ───────────────────────────
        out["roe"]          = _f("returnOnEquity")
        out["roa"]          = _f("returnOnAssets")
        out["profit_margin"]= _f("profitMargins")
        out["op_margin"]    = _f("operatingMargins")
        out["rev_growth"]   = _f("revenueGrowth")
        out["earn_growth"]  = _f("earningsGrowth")
        ebitda = info.get("ebitda")
        fcf    = info.get("freeCashflow")
        out["ebitda"] = int(ebitda) if ebitda else None
        out["fcf"]    = int(fcf)    if fcf    else None

        # ── Salud financiera ─────────────────────────────────
        out["debt_equity"]  = _f("debtToEquity")
        out["current_ratio"]= _f("currentRatio")

        # ── Consenso analistas ───────────────────────────────
        out["analyst_key"] = info.get("recommendationKey", "—")
        out["n_analysts"]  = int(info.get("numberOfAnalystOpinions") or 0)
        out["target_mean"] = _f("targetMeanPrice")
        out["target_high"] = _f("targetHighPrice")
        out["target_low"]  = _f("targetLowPrice")
        if out["target_mean"] and out["price"] > 0:
            out["upside"] = (out["target_mean"] - out["price"]) / out["price"]

        # Buy / Hold / Sell counts desde recommendations_summary
        try:
            rec = tk.recommendations
            if rec is not None and not rec.empty:
                # Tomar últimos 3 meses
                last = rec.tail(3)
                for col in last.columns:
                    cl = col.lower()
                    if "strong buy" in cl or "strongbuy" in cl:
                        out["buy"]  += int(last[col].sum())
                    elif "buy" in cl:
                        out["buy"]  += int(last[col].sum())
                    elif "hold" in cl or "neutral" in cl:
                        out["hold"] += int(last[col].sum())
                    elif "sell" in cl or "underperform" in cl:
                        out["sell"] += int(last[col].sum())
        except Exception:
            pass

        # ── Noticias ─────────────────────────────────────────
        try:
            out["news"] = _parse_news(tk.news or [], 5)
        except Exception:
            pass

        # ── Histórico 1 año ───────────────────────────────────
        try:
            hist = tk.history(period="1y", auto_adjust=True)
            if not hist.empty and len(hist) > 20:
                prices = hist["Close"]
                rets   = prices.pct_change().dropna()

                def _ret(days):
                    if len(prices) >= days:
                        return round((prices.iloc[-1] / prices.iloc[-days] - 1) * 100, 2)
                    return None

                out["ret_1m"]  = _ret(21)
                out["ret_3m"]  = _ret(63)
                out["ret_6m"]  = _ret(126)
                out["ret_1y"]  = _ret(252)
                vol = rets.std() * np.sqrt(252)
                out["vol_1y"]  = round(float(vol) * 100, 2)
                ann_ret = (prices.iloc[-1] / prices.iloc[0]) ** (252 / len(prices)) - 1
                out["sharpe_1y"] = round((ann_ret - 0.045) / float(vol), 2) if vol > 0 else None
                peak   = prices.cummax()
                dd     = (prices - peak) / peak
                out["max_dd_1y"] = round(float(dd.min()) * 100, 2)
        except Exception:
            pass

        # ── Scores ────────────────────────────────────────────
        out["score_fund"]     = _score_fundamental(out)
        out["score_analyst"]  = _score_analyst(out)
        out["score_hist"]     = _score_historical(out)
        out["score_total"]    = round(
            out["score_fund"]    * 0.40 +
            out["score_analyst"] * 0.35 +
            out["score_hist"]    * 0.25
        )
        out["ok"] = True

    except Exception as e:
        out["error"] = str(e)

    return out


def _news_age(ts: int) -> str:
    if not ts:
        return ""
    try:
        delta = datetime.now() - datetime.fromtimestamp(ts)
        if delta.days == 0:
            h = delta.seconds // 3600
            return f"hace {h}h" if h > 0 else "hace menos de 1h"
        return f"hace {delta.days}d"
    except Exception:
        return ""


def _score_fundamental(d: dict) -> int:
    s = 50
    # P/E
    pe = d.get("pe")
    if pe:
        if   0 < pe < 12:  s += 18
        elif 12 <= pe < 20: s += 10
        elif 20 <= pe < 30: s += 3
        elif pe > 50:       s -= 12
    # Forward P/E mejor que trailing = expectativa positiva
    fpe = d.get("forward_pe")
    if pe and fpe and fpe < pe:
        s += 5
    # PEG
    peg = d.get("peg")
    if peg:
        if   0 < peg < 1:   s += 12
        elif 1 <= peg < 2:  s += 4
        elif peg > 3:        s -= 8
    # EV/EBITDA
    ev = d.get("ev_ebitda")
    if ev:
        if   0 < ev < 10:  s += 10
        elif 10 <= ev < 20: s += 3
        elif ev > 30:        s -= 8
    # ROE
    roe = d.get("roe")
    if roe:
        if   roe > 0.30:  s += 14
        elif roe > 0.15:  s += 7
        elif roe < 0:     s -= 12
    # Margen
    mg = d.get("profit_margin")
    if mg:
        if   mg > 0.25:  s += 10
        elif mg > 0.10:  s += 4
        elif mg < 0.02:  s -= 6
    # Crecimiento ingresos
    rg = d.get("rev_growth")
    if rg:
        if   rg > 0.20:  s += 12
        elif rg > 0.08:  s += 5
        elif rg < 0:     s -= 10
    # Deuda
    de = d.get("debt_equity")
    if de:
        if   de < 30:   s += 6
        elif de < 80:   s += 2
        elif de > 200:  s -= 10
    return max(0, min(100, s))


def _score_analyst(d: dict) -> int:
    s = 50
    # Recomendación clave
    key = (d.get("analyst_key") or "").lower()
    if   "strong_buy" in key or "strongbuy" in key: s += 30
    elif "buy"        in key:                        s += 18
    elif "hold"       in key or "neutral" in key:    s +=  0
    elif "underperform" in key or "sell" in key:     s -= 20
    # Upside vs precio objetivo
    up = d.get("upside")
    if up is not None:
        if   up > 0.30:  s += 20
        elif up > 0.15:  s += 12
        elif up > 0.05:  s +=  5
        elif up < -0.15: s -= 18
        elif up < -0.05: s -= 10
    # Consenso buy/hold/sell
    total = d["buy"] + d["hold"] + d["sell"]
    if total > 0:
        buy_pct = d["buy"] / total
        if   buy_pct > 0.75: s += 10
        elif buy_pct > 0.50: s +=  4
        elif buy_pct < 0.25: s -= 10
    return max(0, min(100, s))


def _score_historical(d: dict) -> int:
    s = 50
    r1y = d.get("ret_1y")
    if r1y is not None:
        if   r1y > 40:  s += 18
        elif r1y > 15:  s += 10
        elif r1y > 0:   s +=  3
        elif r1y < -20: s -= 15
        elif r1y < -5:  s -=  7
    sh = d.get("sharpe_1y")
    if sh is not None:
        if   sh > 2.0:  s += 15
        elif sh > 1.0:  s +=  8
        elif sh > 0.5:  s +=  2
        elif sh < 0:    s -= 12
    vol = d.get("vol_1y")
    if vol is not None:
        if   vol < 20:  s += 8
        elif vol < 35:  s += 3
        elif vol > 60:  s -= 8
    r3m = d.get("ret_3m")
    if r3m is not None:
        if   r3m > 15:  s += 8
        elif r3m > 5:   s += 3
        elif r3m < -10: s -= 8
    return max(0, min(100, s))


def _fmt_big(n) -> str:
    """Formatea números grandes: 45_000_000_000 → '$45.0B'"""
    if n is None: return "—"
    if abs(n) >= 1e12: return f"${n/1e12:.1f}T"
    if abs(n) >= 1e9:  return f"${n/1e9:.1f}B"
    if abs(n) >= 1e6:  return f"${n/1e6:.1f}M"
    return f"${n:,.0f}"


def _analyst_badge(key: str) -> str:
    k = (key or "").lower()
    if "strong_buy" in k or "strongbuy" in k:
        return ("🟢", "STRONG BUY",  "#3fbf8f")
    elif "buy" in k:
        return ("🟢", "BUY",         "#8fd9bb")
    elif "hold" in k or "neutral" in k:
        return ("🟡", "HOLD",        "#e3b23c")
    elif "underperform" in k:
        return ("🔴", "UNDERPERFORM","#e8964a")
    elif "sell" in k:
        return ("🔴", "SELL",        "#e2674a")
    return ("⚪", "—", "#8f8b82")


def _score_color(s: int) -> str:
    if s >= 70: return "#3fbf8f"
    if s >= 50: return "#e3b23c"
    return "#e2674a"


def _render_candidate_card(d: dict, idx: int) -> None:
    """Renderiza una tarjeta de candidato con análisis completo."""
    is_selected = set(_opt_extra_list())
    selected    = d["ticker"] in is_selected
    border_c    = "#3fbf8f" if selected else "rgba(236,232,223,0.07)"
    score_c     = _score_color(d["score_total"])
    emoji_k, label_k, color_k = _analyst_badge(d.get("analyst_key",""))
    chg_color   = "#3fbf8f" if d["change_1d"] >= 0 else "#e2674a"
    chg_sign    = "▲" if d["change_1d"] >= 0 else "▼"

    st.markdown(f"""
    <div style="background:rgba(20,23,22,0.9); border:1.5px solid {border_c};
                border-radius:12px; padding:20px 22px; margin-bottom:18px;
                transition: border-color 0.2s;">

      <!-- HEADER -->
      <div style="display:flex; align-items:flex-start; justify-content:space-between;
                  margin-bottom:14px;">
        <div>
          <span style="font-size:1.4rem; font-weight:800; color:#f2efe8;
                       font-family:'IBM Plex Mono',monospace; letter-spacing:-0.5px;">
            {d['ticker']}
          </span>
          <span style="font-size:0.8rem; color:#b4b0a6; margin-left:10px;">
            {d['name'][:35]}{"…" if len(d['name'])>35 else ""}
          </span><br>
          <span style="font-size:0.75rem; color:#8f8b82;">{d['sector']} · {d['industry'][:30]}</span>
        </div>
        <div style="text-align:right;">
          <div style="font-size:1.3rem; font-weight:700; color:#f2efe8;
                      font-family:'IBM Plex Mono',monospace;">${d['price']:,.2f}</div>
          <div style="font-size:0.85rem; color:{chg_color}; font-family:'IBM Plex Mono',monospace;">
            {chg_sign} {abs(d['change_1d']):.2%} {price_day_label().lower()}
          </div>
        </div>
      </div>

      <!-- SCORES -->
      <div style="display:grid; grid-template-columns:repeat(4,1fr); gap:10px;
                  margin-bottom:16px;">
        <div style="background:rgba(236,232,223,0.04); border-radius:10px;
                    padding:8px 10px; text-align:center;">
          <div style="font-size:0.65rem; color:#8f8b82; text-transform:uppercase;
                      font-family:'IBM Plex Mono',monospace; margin-bottom:3px;">Score Total</div>
          <div style="font-size:1.4rem; font-weight:800; color:{score_c};
                      font-family:'IBM Plex Mono',monospace;">{d['score_total']}</div>
        </div>
        <div style="background:rgba(236,232,223,0.04); border-radius:10px;
                    padding:8px 10px; text-align:center;">
          <div style="font-size:0.65rem; color:#8f8b82; text-transform:uppercase;
                      font-family:'IBM Plex Mono',monospace; margin-bottom:3px;">Fundamental</div>
          <div style="font-size:1.2rem; font-weight:700; color:{_score_color(d['score_fund'])};
                      font-family:'IBM Plex Mono',monospace;">{d['score_fund']}</div>
        </div>
        <div style="background:rgba(236,232,223,0.04); border-radius:10px;
                    padding:8px 10px; text-align:center;">
          <div style="font-size:0.65rem; color:#8f8b82; text-transform:uppercase;
                      font-family:'IBM Plex Mono',monospace; margin-bottom:3px;">Analistas</div>
          <div style="font-size:1.2rem; font-weight:700; color:{_score_color(d['score_analyst'])};
                      font-family:'IBM Plex Mono',monospace;">{d['score_analyst']}</div>
        </div>
        <div style="background:rgba(236,232,223,0.04); border-radius:10px;
                    padding:8px 10px; text-align:center;">
          <div style="font-size:0.65rem; color:#8f8b82; text-transform:uppercase;
                      font-family:'IBM Plex Mono',monospace; margin-bottom:3px;">Histórico</div>
          <div style="font-size:1.2rem; font-weight:700; color:{_score_color(d['score_hist'])};
                      font-family:'IBM Plex Mono',monospace;">{d['score_hist']}</div>
        </div>
      </div>
    </div>
    """, unsafe_allow_html=True)

    # ── Detalles en expander ──────────────────────────────────
    with st.expander(f"Ver análisis completo de {d['ticker']}"):
        col_f, col_a, col_h = st.columns(3)

        # Fundamentales
        with col_f:
            st.markdown("**📊 Fundamentales**")
            metrics = [
                ("P/E",           d["pe"],           "{:.1f}"),
                ("P/E Forward",   d["forward_pe"],   "{:.1f}"),
                ("PEG",           d["peg"],           "{:.2f}"),
                ("EV/EBITDA",     d["ev_ebitda"],    "{:.1f}"),
                ("P/Book",        d["pb"],            "{:.2f}"),
                ("ROE",           d["roe"],           "{:.1%}" if d["roe"] else "{:.2f}"),
                ("Margen Neto",   d["profit_margin"],"{:.1%}" if d["profit_margin"] else "{:.2f}"),
                ("Crec. Ingresos",d["rev_growth"],   "{:.1%}" if d["rev_growth"] else "{:.2f}"),
                ("Deuda/Capital", d["debt_equity"],  "{:.1f}"),
                ("EBITDA",        None, ""),
                ("Free Cash Flow",None, ""),
            ]
            # Reemplazar EBITDA y FCF con formato big
            rows_f = []
            for label, val, fmt in metrics[:-2]:
                if val is not None:
                    try:
                        if "%" in fmt:
                            disp = fmt.format(val)
                        else:
                            disp = fmt.format(val)
                    except Exception:
                        disp = str(val)
                    rows_f.append(f"- **{label}**: `{disp}`")
            rows_f.append(f"- **EBITDA**: `{_fmt_big(d['ebitda'])}`")
            rows_f.append(f"- **Free Cash Flow**: `{_fmt_big(d['fcf'])}`")
            st.markdown("\n".join(rows_f))

        # Analistas
        with col_a:
            st.markdown("**🎯 Consenso Analistas**")
            total_an = d["buy"] + d["hold"] + d["sell"]
            st.markdown(f"""
- **Recomendación**: <span style="color:{color_k}; font-weight:700;">{emoji_k} {label_k}</span>
- **N° analistas**: `{d['n_analysts']}`
- **Precio objetivo**: `${d['target_mean'] or '—'}`
- **Rango**: `${d['target_low'] or '—'}` – `${d['target_high'] or '—'}`
- **Upside**: `{f"{d['upside']:+.1%}" if d['upside'] is not None else '—'}`
""", unsafe_allow_html=True)
            if total_an > 0:
                buy_w  = int(d["buy"]  / total_an * 100)
                hold_w = int(d["hold"] / total_an * 100)
                sell_w = 100 - buy_w - hold_w
                st.markdown(
                    f'<div style="display:flex; height:10px; border-radius:5px; overflow:hidden; margin-top:8px;">'
                    f'<div style="width:{buy_w}%;  background:#3fbf8f;"></div>'
                    f'<div style="width:{hold_w}%; background:#e3b23c;"></div>'
                    f'<div style="width:{sell_w}%; background:#e2674a;"></div>'
                    f'</div>'
                    f'<div style="font-size:0.72rem; color:#8f8b82; margin-top:4px; font-family:var(--mono);">'
                    f'🟢 {d["buy"]} compra &nbsp; 🟡 {d["hold"]} mantener &nbsp; 🔴 {d["sell"]} vender'
                    f'</div>', unsafe_allow_html=True
                )
            # Noticias
            if d["news"]:
                st.markdown("**📰 Noticias recientes**")
                for n in d["news"]:
                    if n["title"]:
                        age_str = f" · *{n['age']}*" if n["age"] else ""
                        pub_str = f" — {n['publisher']}" if n["publisher"] else ""
                        link    = n.get("link","")
                        if link:
                            st.markdown(f"- [{n['title'][:70]}]({link}){pub_str}{age_str}")
                        else:
                            st.markdown(f"- {n['title'][:70]}{pub_str}{age_str}")

        # Histórico
        with col_h:
            st.markdown("**📈 Rendimiento Histórico**")
            def _ret_badge(v):
                if v is None: return "—"
                c = "#3fbf8f" if v > 0 else "#e2674a"
                return f'<span style="color:{c}; font-family:var(--mono);">{v:+.1f}%</span>'

            st.markdown(
                f"- **Retorno 1M**: {_ret_badge(d['ret_1m'])}<br>"
                f"- **Retorno 3M**: {_ret_badge(d['ret_3m'])}<br>"
                f"- **Retorno 6M**: {_ret_badge(d['ret_6m'])}<br>"
                f"- **Retorno 1A**: {_ret_badge(d['ret_1y'])}<br>"
                f"- **Volatilidad 1A**: `{d['vol_1y'] or '—'}%`<br>"
                f"- **Sharpe 1A**: `{d['sharpe_1y'] or '—'}`<br>"
                f"- **Max Drawdown**: "
                + (f'<span style="color:#e2674a;font-family:var(--mono);">'
                   f'{d["max_dd_1y"]}%</span>' if d["max_dd_1y"] is not None else "—"),
                unsafe_allow_html=True,
            )


def _opt_extra_list() -> list[str]:
    """Tickers en 'Activos adicionales a considerar' del Optimizador."""
    return list(dict.fromkeys(
        t.strip().upper() for t in str(st.session_state.get("opt_extra", "")).split(",") if t.strip()))


def _opt_extra_set(tickers: list[str]) -> None:
    # El campo de texto no está dibujado en la vista de ideas, así que se puede
    # escribir su valor directamente; aparece ya lleno al abrir el Optimizador.
    st.session_state["opt_extra"] = ", ".join(dict.fromkeys(tickers))


def _render_opt_extra_bar(key: str) -> None:
    """Muestra qué candidatos ya están en el Optimizador y un botón para ir a él."""
    extra = _opt_extra_list()
    c1, c2 = st.columns([3, 1], vertical_alignment="center")
    with c1:
        if extra:
            chips = " ".join(
                f"<span style='background:rgba(111,155,216,0.15);border:1px solid rgba(111,155,216,0.4);"
                f"border-radius:20px;padding:3px 12px;font-family:IBM Plex Mono,monospace;font-weight:700;"
                f"font-size:0.78rem;color:#6f9bd8;'>{t}</span>" for t in extra)
            st.markdown(f"<div style='line-height:2.1;'><span style='color:#8f8b82;font-size:0.8rem;'>"
                        f"Ya en el Optimizador ({len(extra)}):</span> {chips}</div>",
                        unsafe_allow_html=True)
        else:
            st.caption("Usa **➕ Agregar al optimizador** en las tarjetas: los activos quedan "
                       "cargados automáticamente en *Activos adicionales a considerar*.")
    with c2:
        if st.button("🧠 Ir al Optimizador →", key=f"goto_opt_{key}", width="stretch",
                     type="primary" if extra else "secondary"):
            st.session_state["_reb_goto_opt"] = True
            st.rerun()


def _render_discovery_tab() -> None:
    section("DESCUBRIMIENTO DE ACTIVOS")
    st.caption(
        "Analiza candidatos con fundamentales (EBITDA, ratios, márgenes), "
        "consenso de analistas, noticias recientes e historial de rendimiento. "
        "Elige los que más te convenzan y llévalos al optimizador."
    )

    col_cfg, col_res = st.columns([1, 3], gap="large")

    with col_cfg:
        section("CONFIGURACIÓN")
        n_show = st.slider("Mejores candidatos a mostrar:", 3, 25, 5, key="disc_n")
        pool_raw = st.text_area(
            "Tickers a analizar (uno por línea o coma):",
            placeholder="NVDA\nMETA\nMSFT\nAMZN\nGOOGL",
            height=160,
            key="disc_pool",
            help="Deja vacío para usar los primeros activos del universo S&P 500.",
        )
        # Excluir los que ya tengo
        hdf_now     = holdings_df()
        already_own = set(hdf_now["Ticker"].tolist() if not hdf_now.empty else [])
        excl = st.multiselect(
            "Excluir de candidatos:",
            sorted(already_own),
            default=sorted(already_own),
            key="disc_excl",
            help="Por defecto se excluyen activos que ya tienes.",
        )

        # Pesos del score
        st.markdown("**Ponderación del score total:**")
        w_fund = st.slider("Fundamentales %:", 10, 70, 40, 5, key="disc_wf")
        w_an   = st.slider("Analistas %:",     10, 70, 35, 5, key="disc_wa")
        w_hist = max(0, 100 - w_fund - w_an)
        st.caption(f"Histórico: {w_hist}% (calculado automáticamente)")

        run_disc = st.button("🔍 Analizar candidatos", type="primary",
                             width="stretch", key="run_disc")

    with col_res:
        if run_disc or "disc_results" in st.session_state:
            if run_disc:
                # Construir pool
                raw = [t.strip().upper().replace(",","")
                       for t in pool_raw.replace("\n"," ").split()
                       if t.strip()]
                if not raw:
                    import random as _rnd
                    _available = [t for t in UNIVERSE if t not in excl]
                    # Semilla diaria: mismo resultado durante el día, varía cada día
                    _seed = int(_today_dt().strftime("%Y%m%d"))
                    _rng  = _rnd.Random(_seed)
                    _rng.shuffle(_available)
                    raw = _available[:n_show * 8]   # pool amplio para que haya variedad

                candidates = [t for t in raw if t not in excl][:n_show * 8]

                if not candidates:
                    st.warning("Sin candidatos válidos. Revisa los tickers o quita exclusiones.")
                    st.stop()

                progress = st.progress(0, text="Iniciando análisis...")
                results  = []
                for i, ticker in enumerate(candidates):
                    progress.progress(
                        (i + 1) / len(candidates),
                        text=f"Analizando {ticker} ({i+1}/{len(candidates)})…"
                    )
                    d = fetch_deep_analysis(ticker)
                    if d["ok"]:
                        results.append(d)
                progress.empty()

                if not results:
                    st.error("No se obtuvieron datos. Verifica los tickers.")
                    st.stop()

                # Recalcular score con pesos del usuario
                for d in results:
                    d["score_total"] = round(
                        d["score_fund"]    * (w_fund / 100) +
                        d["score_analyst"] * (w_an   / 100) +
                        d["score_hist"]    * (w_hist  / 100)
                    )

                # Ordenar y tomar top N
                results.sort(key=lambda x: x["score_total"], reverse=True)
                st.session_state["disc_results"]    = results[:n_show]
                st.session_state["disc_w_fund"]     = w_fund
                st.session_state["disc_w_an"]       = w_an
                st.session_state["disc_w_hist"]     = w_hist

            results = st.session_state.get("disc_results", [])
            if not results:
                st.info("Sin resultados.")
                return

            # ── Resumen comparativo ───────────────────────────
            section(f"TOP {len(results)} CANDIDATOS (ordenados por score)")

            # Tabla rápida de comparación
            df_sum = pd.DataFrame([{
                "Ticker":    d["ticker"],
                "Nombre":    d["name"][:25],
                "Score":     d["score_total"],
                "Fund.":     d["score_fund"],
                "Analistas": d["score_analyst"],
                "Histór.":   d["score_hist"],
                "Recom.":    (d.get("analyst_key") or "—").replace("_"," ").upper(),
                "Upside":    d["upside"] * 100 if d["upside"] is not None else None,
                "Ret. 1A":   d["ret_1y"],
                "Sharpe 1A": d["sharpe_1y"],
                "P/E":       d["pe"],
                "EV/EBITDA": d["ev_ebitda"],
                "ROE":       d["roe"] * 100 if d["roe"] is not None else None,
            } for d in results])

            st.dataframe(
                df_sum,
                column_config={
                    "Ticker":    st.column_config.TextColumn("Ticker",   width="small"),
                    "Nombre":    st.column_config.TextColumn("Empresa",  width="medium"),
                    "Score":     st.column_config.ProgressColumn("Score Total", format="%d",
                                                                  min_value=0, max_value=100),
                    "Fund.":     st.column_config.NumberColumn("Fund.",  format="%d"),
                    "Analistas": st.column_config.NumberColumn("Anal.",  format="%d"),
                    "Histór.":   st.column_config.NumberColumn("Hist.",  format="%d"),
                    "Recom.":    st.column_config.TextColumn("Recom.",   width="medium"),
                    "Upside":    st.column_config.NumberColumn("Upside", format="%+.1f%%"),
                    "Ret. 1A":   st.column_config.NumberColumn("Ret. 1A",format="%+.1f%%"),
                    "Sharpe 1A": st.column_config.NumberColumn("Sharpe", format="%.2f"),
                    "P/E":       st.column_config.NumberColumn("P/E",    format="%.1f"),
                    "EV/EBITDA": st.column_config.NumberColumn("EV/EBITDA", format="%.1f"),
                    "ROE":       st.column_config.NumberColumn("ROE",    format="%.1f%%"),
                },
                hide_index=True, width="stretch",
            )

            st.markdown("<br>", unsafe_allow_html=True)

            # ── Instrucción de selección ──────────────────────
            _render_opt_extra_bar("disc_top")

            # ── Tarjetas detalladas ───────────────────────────
            for i, d in enumerate(results):
                _render_candidate_card(d, i)

                # Seleccionar = agregar de una vez a "Activos adicionales" del Optimizador
                is_sel = d["ticker"] in _opt_extra_list()
                btn_label = (f"✅ En el optimizador — quitar {d['ticker']}" if is_sel
                             else f"➕ Agregar {d['ticker']} al optimizador")
                if st.button(btn_label, key=f"sel_{d['ticker']}_{i}",
                             width="stretch", type="primary" if is_sel else "secondary"):
                    _opt_extra_set([t for t in _opt_extra_list() if t != d["ticker"]] if is_sel
                                   else _opt_extra_list() + [d["ticker"]])
                    st.rerun()
                st.markdown("<br>", unsafe_allow_html=True)

            _render_opt_extra_bar("disc")
        else:
            st.info(
                "Configura el análisis en el panel izquierdo y presiona "
                "**Analizar candidatos** para ver los resultados."
            )


def compute_relative_metrics(port_r: pd.Series, bench_r: pd.Series, rf_annual: float = 0.0) -> dict:
    """Riesgo y rendimiento del portafolio RELATIVO al benchmark (retornos diarios)."""
    both = pd.concat([port_r.rename("p"), bench_r.rename("b")], axis=1, join="inner").dropna()
    if len(both) < 20:
        return {}
    p, b = both["p"], both["b"]
    rf_d = rf_annual / TRADING_DAYS
    var_b = float(b.var())
    beta = float(p.cov(b) / var_b) if var_b > 0 else float("nan")
    corr = float(p.corr(b))
    active = p - b
    te = float(active.std() * np.sqrt(TRADING_DAYS))
    up, down = b > 0, b < 0

    def _capture(mask) -> float:
        if mask.sum() < 5 or abs(b[mask].mean()) < 1e-12:
            return float("nan")
        return float(p[mask].mean() / b[mask].mean())

    return {
        "Beta":             beta,
        # Alfa de Jensen: lo que rindió por encima de lo que explica su beta
        "Alpha anual":      float(((p - rf_d).mean() - beta * (b - rf_d).mean()) * TRADING_DAYS),
        "Correlación":      corr,
        "R²":               corr ** 2,
        "Tracking error":   te,
        "Information ratio": float(active.mean() * TRADING_DAYS / te) if te > 0 else float("nan"),
        "Captura alcista":  _capture(up),
        "Captura bajista":  _capture(down),
        "N":                len(both),
    }


def _extreme_stats(r: pd.Series) -> dict:
    """Mejor/peor día y mes, y % de meses positivos."""
    if r.empty:
        return {}
    monthly = (1 + r).resample("ME").prod() - 1
    return {
        "Mejor día": float(r.max()), "Peor día": float(r.min()),
        "Mejor mes": float(monthly.max()) if len(monthly) else float("nan"),
        "Peor mes":  float(monthly.min()) if len(monthly) else float("nan"),
        "Meses positivos": float((monthly > 0).mean()) if len(monthly) else float("nan"),
    }


def _period_returns(level: pd.Series, as_of: pd.Timestamp | None = None) -> dict:
    """Rendimiento de una serie de nivel (base 100) en ventanas estándar."""
    s = level.dropna()
    if len(s) < 2:
        return {}
    end = s.index[-1]
    last = float(s.iloc[-1])
    windows = {
        "1 semana":  end - pd.Timedelta(days=7),
        "1 mes":     end - pd.DateOffset(months=1),
        "3 meses":   end - pd.DateOffset(months=3),
        "6 meses":   end - pd.DateOffset(months=6),
        "Año en curso": pd.Timestamp(year=end.year, month=1, day=1) - pd.Timedelta(days=1),
        "1 año":     end - pd.DateOffset(years=1),
    }
    out = {}
    for name, cut in windows.items():
        if cut < s.index[0]:
            continue                      # la serie no cubre esa ventana completa
        base = float(s[:cut].iloc[-1])
        if base > 0:
            out[name] = last / base - 1
    out["Desde el inicio"] = last / float(s.iloc[0]) - 1
    return out


def compute_position_returns(txns: pd.DataFrame, prices_df: pd.DataFrame,
                             bench: str | None = None) -> tuple[dict, pd.DataFrame]:
    """
    Rendimiento de CADA acción mientras estuvo en cartera (abiertas y cerradas).

    Rendimiento ponderado por tiempo de la posición: mientras la tienes, cada día
    rinde lo que su precio (cierre / cierre anterior); el día que entras cuenta
    desde tu precio de compra y el día que sales, hasta tu precio de venta.
    Comprar más o vender una parte a medio camino no altera el porcentaje, y si
    vendiste todo y recompraste después, los tramos se encadenan.

    Devuelve ({ticker: serie de nivel base 100 en los días con posición}, tabla resumen).
    """
    if txns.empty or prices_df.empty:
        return {}, pd.DataFrame()
    tx = _sort_txns(txns)
    days = prices_df.index
    bench_r = prices_df[bench].pct_change() if bench and bench in prices_df.columns else None
    curves: dict[str, pd.Series] = {}
    rows = []

    for t, g in tx.groupby("Ticker", sort=False):
        if t == CASH_TICKER or t not in prices_df.columns:
            continue
        g = g.reset_index(drop=True)
        px = prices_df[t]
        ptr, n = 0, len(g)
        shares = v_prev = p_prev = 0.0
        bought = sold = divs = 0.0          # contabilidad (a tus precios / costo)
        level, bench_level = 100.0, 100.0
        lv: dict = {}
        first = last = None

        for day in days:
            p = px.at[day]
            priced = pd.notna(p) and p > 0
            buys_v = sells_v = div_v = 0.0   # flujos del día para el rendimiento
            s0 = shares                      # títulos al empezar el día
            while ptr < n and g.at[ptr, "Date"] <= day:
                sh, pr = float(g.at[ptr, "Shares"]), float(g.at[ptr, "Price"])
                tp = str(g.at[ptr, "Type"]).upper()
                if tp == "BUY":
                    shares += sh; buys_v += sh * pr; bought += sh * pr
                elif tp == "SELL":
                    s_ = min(sh, shares)
                    shares -= s_; sells_v += s_ * pr; sold += s_ * pr
                elif tp == "DIVIDEND":
                    a = _txn_amount(sh, pr); div_v += a; divs += a
                elif tp == "ADJUSTMENT":
                    # Corrección de broker: neutra para el % (se valora al cierre);
                    # en la contabilidad entra al costo que informaste
                    delta = sh - shares
                    mk = float(p) if priced else pr
                    if delta >= 0:
                        buys_v += delta * mk; bought += delta * pr
                    else:
                        sells_v += -delta * mk; sold += -delta * pr
                    shares = sh
                ptr += 1
            if not priced:
                continue
            v = shares * float(p)
            r = None
            if s0 > 1e-9 and shares > 1e-9 and p_prev > 0:
                # Ya la tenía y la sigo teniendo: rinde lo que el precio (+ dividendo)
                r = float(p) / p_prev - 1.0 + div_v / (s0 * p_prev)
            elif v_prev + buys_v > 1e-9:
                # Día de entrada (desde mi precio de compra) o de salida total
                # (hasta mi precio de venta)
                r = (v + sells_v + div_v) / (v_prev + buys_v) - 1.0
            if r is not None:
                level *= 1.0 + max(r, -0.999)
                lv[day] = level
                first = first or day
                last = day
                if bench_r is not None and v_prev > 1e-9 and pd.notna(bench_r.at[day]):
                    bench_level *= 1.0 + float(bench_r.at[day])
            v_prev, p_prev = v, float(p)

        if not lv:
            continue
        curves[t] = pd.Series(lv)
        is_open = shares > 1e-8
        gain = v_prev + sold + divs - bought
        rows.append({
            "Ticker": t,
            "Estado": "Abierta" if is_open else "Cerrada",
            "Desde": first.date(),
            "Hasta": None if is_open else last.date(),
            "Días": len(lv),
            "Invertido": bought,
            "Valor actual": v_prev,
            "Ganancia": gain,
            "Rendimiento": (level / 100.0 - 1.0) * 100,
            "Sobre invertido": gain / bought * 100 if bought > 0 else float("nan"),
            "Benchmark": (bench_level / 100.0 - 1.0) * 100 if bench_r is not None else float("nan"),
        })

    summary = pd.DataFrame(rows)
    if not summary.empty:
        summary["Diferencia"] = summary["Rendimiento"] - summary["Benchmark"]
        summary = summary.sort_values("Rendimiento", ascending=False).reset_index(drop=True)
    return curves, summary


_POS_COLORS = ["#6f9bd8", "#3fbf8f", "#e3b23c", "#b59cf0", "#e8964a", "#7cc4d8", "#d9577a",
               "#b59cf0", "#6fd0a8", "#e08fb5", "#e8964a", "#7cc4d8", "#ecc45f", "#c9a8f5",
               "#e2674a", "#9ad6e0"]


def _render_position_returns(txns: pd.DataFrame, tickers: list[str], bench: str,
                             first_txn_date) -> None:
    """Sección de Performance: rendimiento por acción a lo largo de todo el historial."""
    if txns.empty or first_txn_date is None:
        return
    section("RENDIMIENTO POR ACCIÓN — TODO TU HISTORIAL")
    px_all = fetch_history(tickers + [bench], str(first_txn_date), str(_today_mx()))
    curves, summ = compute_position_returns(txns, px_all, bench)
    if summ.empty:
        st.caption("Aún no hay historial suficiente para calcular el rendimiento por acción.")
        return
    st.caption(
        "Cuánto rindió cada acción **mientras la tuviste**, desde tu precio de compra hasta hoy "
        "(o hasta tu precio de venta), incluyendo las que ya vendiste. No depende de cuánto dinero "
        "pusiste en cada una, así que son comparables entre sí.")

    # ── Resumen ──
    n_all, n_open = len(summ), int((summ["Estado"] == "Abierta").sum())
    winners = int((summ["Rendimiento"] > 0).sum())
    best, worst = summ.iloc[0], summ.iloc[-1]
    has_bench = summ["Benchmark"].notna().any()
    beat = int((summ["Diferencia"] > 0).sum()) if has_bench else None
    k1, k2, k3, k4 = st.columns(4)
    with k1: kpi_card("Acciones en tu historial", f"{n_all}",
                      f"{n_open} abiertas · {n_all - n_open} cerradas")
    with k2: kpi_card("Con ganancia", f"{winners} de {n_all}", f"{winners / n_all:.0%} de aciertos",
                      accent="#3fbf8f" if winners * 2 >= n_all else "#e2674a")
    with k3: kpi_card("Mejor", f"{best['Ticker']} {best['Rendimiento']:+.0f}%",
                      f"peor: {worst['Ticker']} {worst['Rendimiento']:+.0f}%", accent="#3fbf8f")
    with k4:
        if beat is not None:
            kpi_card(f"Le ganaron a {bench}", f"{beat} de {n_all}",
                     "en los mismos días que las tuviste",
                     accent="#3fbf8f" if beat * 2 >= n_all else "#e2674a")
        else:
            kpi_card(f"Vs {bench}", "—", "sin datos del benchmark")

    # ── Gráfica: una línea por acción ──
    all_t = summ["Ticker"].tolist()
    open_t = summ.loc[summ["Estado"] == "Abierta", "Ticker"].tolist()
    if "perf_pos_sel" not in st.session_state:
        st.session_state["perf_pos_sel"] = (open_t or all_t)[:12]
    st.session_state["perf_pos_sel"] = [t for t in st.session_state["perf_pos_sel"] if t in all_t]
    c_sel, c_btn, c_mode = st.columns([4, 1.2, 1.6], vertical_alignment="bottom")
    with c_btn:
        if st.button("Ver todas", key="perf_pos_all", width="stretch",
                     help="Incluye también las posiciones ya cerradas"):
            st.session_state["perf_pos_sel"] = all_t
            st.rerun()
    with c_sel:
        sel = st.multiselect("Acciones a graficar", all_t, key="perf_pos_sel",
                             format_func=lambda t: t if t in open_t else f"{t} (cerrada)")
    with c_mode:
        aligned = st.toggle("Alinear desde la compra", key="perf_pos_aligned",
                            help="Pone a todas a partir del día 0 para comparar su trayectoria "
                                 "sin importar en qué fecha las compraste.")
    if sel:
        fig = go.Figure()
        for i, t in enumerate(all_t):
            if t not in sel:
                continue
            s = curves[t] - 100.0
            clr = _POS_COLORS[i % len(_POS_COLORS)]
            closed = t not in open_t
            if aligned:
                x, y = list(range(len(s))), s.values
            else:
                # Huecos (NaN) en los días sin posición: la línea se corta si vendiste y recompraste
                full = s.reindex(px_all.index[(px_all.index >= s.index[0]) & (px_all.index <= s.index[-1])])
                x, y = full.index, full.values
            fig.add_trace(go.Scatter(
                x=x, y=y, name=f"{t} {s.iloc[-1]:+.0f}%", mode="lines", connectgaps=False,
                line=dict(color=clr, width=1.6 if closed else 2.2, dash="dot" if closed else "solid"),
                hovertemplate=f"<b>{t}</b> %{{y:+.1f}}%<extra></extra>"))
        fig.add_hline(y=0, line_width=1, line_color="rgba(236,232,223,0.25)")
        _lay = dict(PLOTLY_LAYOUT)
        _lay.update({"height": 420, "hovermode": "x unified" if not aligned else "closest",
                     "yaxis_title": "Rendimiento desde tu compra (%)",
                     "xaxis_title": "Días de mercado en cartera" if aligned else None})
        fig.update_layout(**_lay)
        fig.update_yaxes(ticksuffix="%")
        st.plotly_chart(fig, width="stretch", config=PLOTLY_CONFIG)
        st.caption("Línea punteada = posición ya cerrada. El número junto al ticker es su "
                   "rendimiento total.")

    # ── Tabla ──
    show = summ.copy()
    show["Desde"] = show["Desde"].astype(str)
    show["Hasta"] = show["Hasta"].apply(lambda d: "hoy" if d is None or pd.isna(d) else str(d))
    st.dataframe(
        show[["Ticker", "Estado", "Desde", "Hasta", "Días", "Rendimiento", "Benchmark",
              "Diferencia", "Ganancia", "Invertido", "Sobre invertido"]],
        column_config={
            "Ticker": st.column_config.TextColumn("Ticker", width="small"),
            "Estado": st.column_config.TextColumn("Estado", width="small"),
            "Días": st.column_config.NumberColumn("Días", format="%d", width="small",
                                                  help="Días de mercado con la posición abierta"),
            "Rendimiento": st.column_config.NumberColumn(
                "Rendimiento", format="%+.1f%%",
                help="Lo que rindió la acción mientras la tuviste (ponderado por tiempo)"),
            "Benchmark": st.column_config.NumberColumn(
                f"{bench} mismos días", format="%+.1f%%",
                help=f"Lo que hizo {bench} exactamente en los días que tuviste la acción"),
            "Diferencia": st.column_config.NumberColumn(
                "Vs benchmark", format="%+.1f pts",
                help="Positivo = la acción le ganó al índice mientras la tuviste"),
            "Ganancia": st.column_config.NumberColumn(
                "Ganancia total", format="$%+.2f",
                help="Realizada + no realizada + dividendos"),
            "Invertido": st.column_config.NumberColumn(
                "Total comprado", format="$%.2f", help="Suma de todas tus compras de esa acción"),
            "Sobre invertido": st.column_config.NumberColumn(
                "Ganancia / comprado", format="%+.1f%%",
                help="Ganancia total entre todo lo que compraste. Difiere del rendimiento "
                     "cuando compraste o vendiste en varias fechas."),
        },
        hide_index=True, width="stretch",
    )
    missing = [t for t in tickers if t not in px_all.columns and t != CASH_TICKER]
    if missing:
        st.caption(f"⚠️ Sin precios para **{', '.join(missing)}**: no aparecen en esta sección.")


def _render_history_error(start_dt, end_dt, tickers: list[str]) -> None:
    """Explica por qué no hay históricos y ofrece reintentar (antes: un mensaje genérico)."""
    reason = _HIST_STATUS.get("error", "")
    today = _today_mx()
    if start_dt.date() > end_dt.date():
        st.error(f"La fecha de inicio ({start_dt.date()}) es posterior a la final ({end_dt.date()}). "
                 "Corrige el período arriba.")
    elif start_dt.date() >= today:
        st.info(f"El período empieza el {start_dt.date()}: todavía no hay días de mercado que mostrar. "
                "Elige una fecha de inicio anterior o vuelve cuando cierre la primera sesión.")
    else:
        st.error("No se pudieron descargar los precios históricos de Yahoo Finance. "
                 "Suele ser un bloqueo temporal por exceso de peticiones; no afecta tus datos.")
        if reason:
            st.caption(f"Detalle técnico: {reason}")
        st.caption(f"Período pedido: {start_dt.date()} → {end_dt.date()} · {len(tickers)} tickers.")
    if st.button("↻ Reintentar descarga", key="perf_retry_hist", type="primary"):
        clear_history_cache()
        st.rerun()


def tab_performance() -> None:
    hdf = holdings_df()
    if hdf.empty:
        st.info("📂  Agrega posiciones en **Portfolio Editor** primero.")
        return

    bench   = st.session_state.get("benchmark", "SPY")
    rf_rate = st.session_state.get("rf_rate", 0.045)

    # Incluir TODOS los tickers que hayan aparecido en transacciones,
    # no solo los actuales. Si una acción fue vendida completamente,
    # sus precios históricos siguen siendo necesarios para calcular
    # el NAV de los períodos en que estuvo en el portafolio.
    _txns_for_tickers = adjusted_transactions_df()
    _all_txn_tickers = (
        _txns_for_tickers["Ticker"].unique().tolist()
        if not _txns_for_tickers.empty else []
    )
    tickers = list(dict.fromkeys(_all_txn_tickers + hdf["Ticker"].unique().tolist()))

    # ── Fecha de inicio: primera transacción o fallback a 1 año ──
    txns = adjusted_transactions_df()
    first_txn_date: date | None = None
    if not txns.empty:
        try:
            first_txn_date = pd.to_datetime(txns["Date"]).min().date()
        except Exception:
            first_txn_date = None

    end_dt   = _today_dt()
    default_start = first_txn_date if first_txn_date else (end_dt - timedelta(days=365)).date()

    # ── Restore saved custom date if available ───────────────
    _saved_custom = st.session_state.get("perf_custom_start")
    _use_custom   = st.session_state.get("perf_use_custom", False)
    if _saved_custom:
        try:
            _saved_custom = pd.to_datetime(_saved_custom).date()
        except Exception:
            _saved_custom = default_start

    col_ctrl, col_bench_extra, col_info = st.columns([1, 1, 2])
    with col_ctrl:
        period_mode = st.radio(
            "Período:",
            ["Desde primera compra", "Personalizado"],
            index=1 if _use_custom else 0,
            horizontal=True, key="perf_period_mode",
        )
    with col_bench_extra:
        extra_bench_raw = st.text_input(
            "Benchmarks extra (coma):", placeholder="QQQ, IWM, SOXX",
            key="extra_bench_input",
            help="Compara vs múltiples índices simultáneamente",
        )
        extra_benches = [t.strip().upper() for t in extra_bench_raw.split(",") if t.strip()]
    with col_info:
        if first_txn_date:
            days_since = (_today_mx() - first_txn_date).days
            st.markdown(
                f"<div style='font-family:var(--mono);font-size:0.82rem;color:#b4b0a6;padding-top:28px;'>"
                f"Primera compra: <b style='color:#f2efe8'>{first_txn_date}</b>"
                f"&nbsp;·&nbsp;{days_since} días</div>",
                unsafe_allow_html=True,
            )

    if period_mode == "Personalizado":
        col_d1, col_d2, col_d3 = st.columns([1, 1, 1])
        with col_d1:
            custom_start = st.date_input(
                "Desde:", value=_saved_custom or default_start, key="perf_start")
        with col_d2:
            custom_end = st.date_input("Hasta:", value=_today_mx(), key="perf_end")
        with col_d3:
            st.markdown("<br>", unsafe_allow_html=True)
            if st.button("💾 Guardar fecha como predeterminada",
                         width="stretch", key="save_perf_date",
                         help="Guarda esta fecha de inicio para este portafolio"):
                st.session_state["perf_custom_start"] = str(custom_start)
                st.session_state["perf_use_custom"]   = True
                st.success(f"✅ Fecha guardada: {custom_start}")
        start_dt = datetime.combine(custom_start, datetime.min.time())
        end_dt   = datetime.combine(custom_end,   datetime.min.time())
    else:
        start_dt = datetime.combine(default_start, datetime.min.time())
        # Clear saved custom if user switches to "desde primera compra"
        if _use_custom:
            st.session_state["perf_use_custom"] = False

    currency = st.radio(
        "Moneda de los rendimientos:", ["USD", "MXN"], key="perf_ccy", horizontal=True,
        help="MXN = lo que ganaste medido en pesos: incluye la variación del tipo de cambio.",
    )

    extra_benches = [t.strip().upper() for t in
                     st.session_state.get("extra_bench_input", "").split(",") if t.strip()]
    with st.spinner("Descargando histórico..."):
        all_bench_t = list(dict.fromkeys([bench] + extra_benches))
        prices_df = fetch_history(
            tickers + all_bench_t,
            start_dt.strftime("%Y-%m-%d"),
            end_dt.strftime("%Y-%m-%d"),
        )

    if prices_df.empty:
        _render_history_error(start_dt, end_dt, tickers + all_bench_t)
        return
    if _HIST_STATUS.get("error") and _HIST_STATUS.get("stale"):
        st.warning("Yahoo Finance no respondió ahora; se muestran los últimos precios descargados "
                   "en esta sesión.")
    _no_px = [t for t in tickers if t not in prices_df.columns and t != CASH_TICKER]
    if _no_px:
        st.caption(f"⚠️ Sin precios históricos para **{', '.join(_no_px)}**: no se incluyen en la "
                   "curva ni en las métricas (revisa el ticker o si dejó de cotizar).")
    if bench not in prices_df.columns:
        st.caption(f"⚠️ Sin datos del benchmark **{bench}**: las comparaciones no estarán disponibles.")

    # ── Curva de equity del portafolio (basada en transacciones reales) ──
    # Usa el historial de compras/ventas para saber exactamente qué se
    # tenía en cada fecha — no los holdings actuales para todo el período.
    equity = build_portfolio_equity_from_transactions(txns, prices_df)

    if equity.empty:
        # Fallback: si no hay transacciones con fecha, usar holdings actuales
        equity = build_portfolio_equity(hdf, prices_df)

    if equity.empty:
        st.error("No hay datos suficientes para construir la curva de portafolio.")
        return

    # Normalizar a base 100 desde el primer día con datos
    base = equity.iloc[0]
    eq_norm = equity / base * 100

    bench_series = prices_df[bench].dropna() if bench in prices_df.columns else pd.Series(dtype=float)
    # Alinear benchmark al mismo punto de inicio que el portafolio
    if not bench_series.empty:
        bench_aligned = bench_series.reindex(equity.index).ffill().bfill()
        bench_norm = bench_aligned / bench_aligned.iloc[0] * 100
    else:
        bench_norm = pd.Series(dtype=float)

    # ── TWR: retorno limpio sin efecto de aportaciones ───────────
    # Usa Modified Dietz diario para eliminar los "saltos" por depósitos.
    # Todas las métricas (Sharpe, Max DD, retorno anual) usan esta serie.
    twr_series = build_twr_series(txns, prices_df)
    if twr_series.empty:
        twr_series = eq_norm   # fallback: NAV normalizado

    # Alinear TWR al índice del equity para que tengan la misma base temporal
    twr_aligned = twr_series.reindex(equity.index).ffill().bfill()

    # Retornos diarios limpios (sin efecto de depósitos)
    port_returns  = twr_aligned.pct_change().dropna()
    # Benchmark en las mismas fechas que el portafolio (antes usaba todo el rango
    # pedido, aunque tu primera compra fuera posterior)
    bench_returns = (bench_aligned.pct_change().dropna() if not bench_series.empty
                     else pd.Series(dtype=float))

    # ── Vista en pesos: (1 + r_USD)·(1 + r_tipo_de_cambio) − 1 ──
    fx_series = pd.Series(dtype=float)
    if currency == "MXN":
        _fx_df = fetch_history(["USDMXN=X"], start_dt.strftime("%Y-%m-%d"), end_dt.strftime("%Y-%m-%d"))
        if not _fx_df.empty:
            fx_series = _fx_df.iloc[:, 0].dropna()
        if fx_series.empty:
            st.warning("No se pudo descargar el tipo de cambio; se muestran los rendimientos en USD.")
            currency = "USD"
    if currency == "MXN":
        _fx_r = fx_series.pct_change()

        def _to_mxn(r: pd.Series) -> pd.Series:
            return (1 + r) * (1 + _fx_r.reindex(r.index).fillna(0)) - 1

        port_returns  = _to_mxn(port_returns)
        bench_returns = _to_mxn(bench_returns)
        twr_aligned   = pd.concat([pd.Series([100.0], index=twr_aligned.index[:1]),
                                   100 * (1 + port_returns).cumprod()])
        _fx_on_eq     = fx_series.reindex(equity.index).ffill().bfill()
        eq_norm       = (equity * _fx_on_eq) / float(equity.iloc[0] * _fx_on_eq.iloc[0]) * 100
        if not bench_norm.empty:
            bench_norm = bench_norm * _fx_on_eq / float(_fx_on_eq.iloc[0])
        st.caption(f"💱 Rendimientos en **pesos**: USD/MXN pasó de "
                   f"{float(_fx_on_eq.iloc[0]):.2f} a {float(_fx_on_eq.iloc[-1]):.2f} en el período.")

    port_metrics  = compute_performance_metrics(port_returns, rf_rate)
    bench_metrics = compute_performance_metrics(bench_returns, rf_rate) if not bench_returns.empty else {}

    # ── Tu dinero: cuánto pusiste, cuánto ganaste ─────────────
    section("TU DINERO")
    _live_now = fetch_live_prices(tuple(sorted(hdf["Ticker"].tolist())))
    _nav_now  = sum(float(r["Shares"]) * _live_now.get(r["Ticker"], {}).get("price", 0)
                    for _, r in hdf.iterrows())
    _ms = compute_money_summary(txns, _nav_now)
    _fx_now = get_usd_mxn() if currency == "MXN" else 1.0
    _cur = "MXN " if currency == "MXN" else ""
    mk1, mk2, mk3, mk4, mk5 = st.columns(5)
    with mk1: kpi_card("Aportado neto", f"{_cur}${_ms['net_contrib'] * _fx_now:,.0f}",
                       f"compras ${_ms['buys']:,.0f} − ventas ${_ms['sells']:,.0f}")
    with mk2: kpi_card("Valor actual", f"{_cur}${_nav_now * _fx_now:,.0f}")
    with mk3: kpi_card("Ganancia total", f"{_cur}${_ms['gain'] * _fx_now:+,.0f}",
                       "incluye ventas y dividendos",
                       accent="#3fbf8f" if _ms["gain"] >= 0 else "#e2674a")
    with mk4: kpi_card("Dividendos cobrados", f"{_cur}${_ms['dividends'] * _fx_now:,.2f}",
                       "regístralos como Dividendo")
    with mk5:
        _x = _ms["xirr"]
        kpi_card("XIRR (anual)", f"{_x:+.1%}" if _x is not None else "—",
                 "ponderado por dinero · USD",
                 accent=("#3fbf8f" if (_x or 0) >= 0 else "#e2674a") if _x is not None else "")
    st.caption("**TWR** (abajo) mide la habilidad de inversión sin importar cuándo aportaste. "
               "**XIRR** mide el rendimiento real de TU dinero: pesa más los periodos en que "
               "tenías más capital invertido.")

    # ── KPIs comparativos ─────────────────────────────────────
    section("MÉTRICAS COMPARATIVAS")

    # Aviso si el período es corto (anualización poco confiable)
    n_days_port  = port_metrics.get("N Días", 0)
    ann_est_port = port_metrics.get("Retorno Anual Est", False)
    if ann_est_port:
        st.warning(
            f"⚠️ **Período corto ({n_days_port} días de datos — menos de 1 año).** "
            f"El Retorno Anualizado es una **proyección matemática**, no un histórico real. "
            f"Usa el **Retorno del Período** como referencia principal."
        )

    mc1, mc2 = st.columns(2)
    with mc1:
        st.markdown(f"**Tu Portafolio** *(TWR — sin efecto de aportaciones)*")
        k_cols = st.columns(3)
        # Retorno del período como métrica principal (sin anualizar, siempre real)
        port_period = port_metrics.get("Retorno Período", 0)
        port_ann    = port_metrics.get("Retorno Anualizado", 0)
        ann_label   = "Retorno Anual*" if ann_est_port else "Retorno Anual"
        with k_cols[0]:
            color = "#3fbf8f" if port_period >= 0 else "#e2674a"
            kpi_card("Retorno Período", f"{port_period:.1%}", accent=color)
        with k_cols[1]:
            color = "#3fbf8f" if port_metrics.get("Sharpe Ratio", 0) > 0 else "#e2674a"
            kpi_card("Sharpe", f"{port_metrics.get('Sharpe Ratio', 0):.2f}", accent=color)
        with k_cols[2]:
            color = "#e2674a" if port_metrics.get("Max Drawdown", 0) < 0 else "#3fbf8f"
            kpi_card("Max DD", f"{port_metrics.get('Max Drawdown', 0):.1%}", accent=color)
        if ann_est_port:
            st.caption(f"\\* Retorno anualizado proyectado: **{port_ann:.1%}** "
                       f"(basado en {n_days_port} días — dato indicativo)")
        else:
            st.caption(f"Retorno anualizado: **{port_ann:.1%}**")

    with mc2:
        st.markdown(f"**{bench} (Benchmark)**")
        k_cols2 = st.columns(3)
        bench_period = bench_metrics.get("Retorno Período", 0)
        bench_ann    = bench_metrics.get("Retorno Anualizado", 0)
        bench_est    = bench_metrics.get("Retorno Anual Est", False)
        with k_cols2[0]:
            color = "#3fbf8f" if bench_period >= 0 else "#e2674a"
            kpi_card("Retorno Período", f"{bench_period:.1%}", accent=color)
        with k_cols2[1]:
            color = "#3fbf8f" if bench_metrics.get("Sharpe Ratio", 0) > 0 else "#e2674a"
            kpi_card("Sharpe", f"{bench_metrics.get('Sharpe Ratio', 0):.2f}", accent=color)
        with k_cols2[2]:
            color = "#e2674a" if bench_metrics.get("Max Drawdown", 0) < 0 else "#3fbf8f"
            kpi_card("Max DD", f"{bench_metrics.get('Max Drawdown', 0):.1%}", accent=color)
        st.caption(f"Retorno anualizado: **{bench_ann:.1%}**")

    # ── Riesgo frente al benchmark: beta, alfa, correlación, capturas ──
    rel = compute_relative_metrics(port_returns, bench_returns, rf_rate)
    if rel:
        section(f"RIESGO Y RENDIMIENTO FRENTE A {bench}")

        def _fmt(v, f):
            return "—" if v is None or (isinstance(v, float) and np.isnan(v)) else format(v, f)

        _beta, _alpha = rel["Beta"], rel["Alpha anual"]
        _cu, _cd = rel["Captura alcista"], rel["Captura bajista"]
        r1, r2, r3, r4, r5, r6 = st.columns(6)
        with r1: kpi_card("Beta", _fmt(_beta, ".2f"),
                          "más volátil que el índice" if _beta > 1.05 else
                          "menos volátil que el índice" if _beta < 0.95 else "similar al índice",
                          accent="#b59cf0")
        with r2: kpi_card("Alfa anual", _fmt(_alpha, "+.1%"), "por encima de lo que explica su beta",
                          accent="#3fbf8f" if _alpha >= 0 else "#e2674a")
        with r3: kpi_card("Correlación", _fmt(rel["Correlación"], ".2f"),
                          f"R² {_fmt(rel['R²'], '.0%')} del movimiento")
        with r4: kpi_card("Tracking error", _fmt(rel["Tracking error"], ".1%"),
                          f"Info ratio {_fmt(rel['Information ratio'], '.2f')}")
        with r5: kpi_card("Captura alcista", _fmt(_cu, ".0%"), "de las subidas del índice",
                          accent="#3fbf8f" if not np.isnan(_cu) and _cu >= 1 else "")
        with r6: kpi_card("Captura bajista", _fmt(_cd, ".0%"), "de las caídas del índice",
                          accent="#3fbf8f" if not np.isnan(_cd) and _cd < 1 else "#e2674a")
        st.caption(
            f"**Beta {_fmt(_beta, '.2f')}:** si {bench} se mueve 1%, tu portafolio se ha movido en "
            f"promedio {_fmt(_beta, '.2f')}%. **Alfa:** rendimiento extra que no viene de simplemente "
            f"seguir al índice. **Capturas:** lo ideal es más de 100% en las subidas y menos de 100% "
            f"en las caídas. Calculado con {rel['N']} días.")

    # ── Rendimiento por periodo ───────────────────────────────
    _pr_port  = _period_returns(twr_aligned)
    _pr_bench = _period_returns(bench_norm) if not bench_norm.empty else {}
    if _pr_port:
        section("RENDIMIENTO POR PERIODO")
        _th = ("padding:8px 14px;font-size:0.62rem;letter-spacing:.8px;color:#6b6861;"
               "text-transform:uppercase;font-weight:700;text-align:right;")
        _rows_pr = ""
        for _name, _pv in _pr_port.items():
            _bv = _pr_bench.get(_name)
            _df = _pv - _bv if _bv is not None else None
            _c  = lambda v: "#3fbf8f" if v >= 0 else "#e2674a"
            _rows_pr += (
                f"<tr style='border-bottom:1px solid rgba(236,232,223,0.05);'>"
                f"<td style='padding:8px 14px;color:#d6d2c8;'>{_name}</td>"
                f"<td style='padding:8px 14px;text-align:right;font-weight:700;color:{_c(_pv)};'>{_pv:+.1%}</td>"
                + (f"<td style='padding:8px 14px;text-align:right;color:{_c(_bv)};'>{_bv:+.1%}</td>"
                   f"<td style='padding:8px 14px;text-align:right;font-weight:700;color:{_c(_df)};'>"
                   f"{_df * 100:+.1f} pts</td>" if _bv is not None else
                   "<td style='padding:8px 14px;text-align:right;color:#6b6861;'>—</td>"
                   "<td style='padding:8px 14px;text-align:right;color:#6b6861;'>—</td>")
                + "</tr>")
        st.markdown(
            "<div style='overflow-x:auto;border:1px solid rgba(236,232,223,0.08);border-radius:10px;'>"
            "<table style='width:100%;border-collapse:collapse;font-family:IBM Plex Mono,monospace;"
            "font-size:0.82rem;'><thead><tr style='background:rgba(236,232,223,0.03);'>"
            f"<th style='{_th}text-align:left;'>Periodo</th><th style='{_th}'>Tu portafolio</th>"
            f"<th style='{_th}'>{bench}</th><th style='{_th}'>Diferencia</th></tr></thead>"
            f"<tbody>{_rows_pr}</tbody></table></div>",
            unsafe_allow_html=True)
        st.caption("Rendimiento TWR (sin efecto de aportaciones). Solo aparecen los periodos que "
                   "tu historial cubre completos.")

    st.markdown("<br>", unsafe_allow_html=True)

    # ── Gráfico de performance ────────────────────────────────
    section("RENDIMIENTO ACUMULADO (BASE 100)")
    st.caption(
        "📐 **TWR (Time-Weighted Return):** la curva azul muestra rendimiento "
        "puro — las aportaciones mensuales de capital **no** inflan la línea. "
        "Activa 'NAV Real' en la leyenda para ver el valor bruto del portafolio."
    )
    fig_perf = go.Figure()
    # Curva principal: TWR (suave, sin saltos por aportaciones)
    fig_perf.add_trace(go.Scatter(
        x=twr_aligned.index, y=twr_aligned.values,
        name="Tu Portafolio (TWR)",
        line=dict(color="#6f9bd8", width=2.5),
        hovertemplate="%{y:.1f}<extra>Portafolio TWR</extra>",
    ))
    # Curva secundaria: NAV real (visible solo si el usuario la activa)
    fig_perf.add_trace(go.Scatter(
        x=eq_norm.index, y=eq_norm.values,
        name="NAV Real (con aportaciones)",
        line=dict(color="#6f9bd8", width=1.2, dash="dot"),
        opacity=0.45,
        visible="legendonly",   # oculta por defecto, activar desde la leyenda
        hovertemplate="%{y:.1f}<extra>NAV Real</extra>",
    ))
    if not bench_norm.empty:
        fig_perf.add_trace(go.Scatter(
            x=bench_norm.index, y=bench_norm.values,
            name=bench,
            line=dict(color="#8f8b82", width=1.5, dash="dash"),
            hovertemplate="%{y:.1f}<extra>" + bench + "</extra>",
        ))
    # Extra benchmarks
    _extra_colors = ["#e3b23c","#b59cf0","#e8964a","#7cc4d8","#e08fb5"]
    for _ei, _eb in enumerate(extra_benches):
        if _eb in prices_df.columns:
            _eb_s = prices_df[_eb].dropna()
            if not _eb_s.empty:
                _eb_aligned = _eb_s.reindex(equity.index).ffill().bfill()
                _eb_norm    = _eb_aligned / _eb_aligned.iloc[0] * 100
                if currency == "MXN":
                    _eb_norm = _eb_norm * _fx_on_eq / float(_fx_on_eq.iloc[0])
                fig_perf.add_trace(go.Scatter(
                    x=_eb_norm.index, y=_eb_norm.values, name=_eb,
                    line=dict(color=_extra_colors[_ei % len(_extra_colors)],
                              width=1.5, dash="dashdot"),
                    hovertemplate="%{y:.1f}<extra>" + _eb + "</extra>",
                ))
    perf_layout = {**PLOTLY_LAYOUT}
    perf_layout["xaxis"] = {
        **PLOTLY_LAYOUT["xaxis"],
        "rangeselector": dict(
            bgcolor="#141716",
            font_color="#b4b0a6",
            buttons=[
                dict(count=1, label="1M", step="month", stepmode="backward"),
                dict(count=6, label="6M", step="month", stepmode="backward"),
                dict(count=1, label="YTD", step="year", stepmode="todate"),
                dict(count=1, label="1A", step="year", stepmode="backward"),
                dict(step="all", label="MAX"),
            ],
        ),
    }
    fig_perf.update_layout(**perf_layout, yaxis_title="Valor (Base 100)", height=420)
    st.plotly_chart(fig_perf, width="stretch", config=PLOTLY_CONFIG)

    # ── Drawdown ──────────────────────────────────────────────
    section("UNDERWATER — CAÍDAS DESDE MÁXIMOS")
    cum  = (1 + port_returns).cumprod()
    peak = cum.cummax()
    dd   = (cum - peak) / peak * 100

    bench_dd_series = pd.Series(dtype=float)
    if not bench_returns.empty:
        cum_b  = (1 + bench_returns).cumprod()
        peak_b = cum_b.cummax()
        bench_dd_series = (cum_b - peak_b) / peak_b * 100

    max_dd_val  = float(dd.min())
    max_dd_date = dd.idxmin()
    curr_dd_val = float(dd.iloc[-1]) if len(dd) else 0.0

    fig_dd = go.Figure()
    # Severity zones
    fig_dd.add_hrect(y0=-10, y1=0,   fillcolor="rgba(226,103,74,0.04)", line_width=0)
    fig_dd.add_hrect(y0=-20, y1=-10, fillcolor="rgba(226,103,74,0.08)", line_width=0)
    fig_dd.add_hrect(y0=-100,y1=-20, fillcolor="rgba(226,103,74,0.13)", line_width=0)
    # Severity labels
    for lvl, lbl in [(-5,"Leve"),(-15,"Moderado"),(-30,"Severo")]:
        fig_dd.add_annotation(x=dd.index[min(5,len(dd)-1)], y=lvl,
            text=lbl, showarrow=False,
            font=dict(size=9, color="rgba(226,103,74,0.4)", family="IBM Plex Mono"),
            xanchor="left")
    # Benchmark line
    if not bench_dd_series.empty:
        fig_dd.add_trace(go.Scatter(
            x=bench_dd_series.index, y=bench_dd_series.values,
            name=bench, line=dict(color="#8f8b82", width=1.2, dash="dot"),
            hovertemplate="%{y:.1f}%<extra>" + bench + "</extra>",
        ))
    # Portfolio fill
    fig_dd.add_trace(go.Scatter(
        x=dd.index, y=dd.values,
        fill="tozeroy", name="Portafolio",
        line=dict(color="#e2674a", width=2),
        fillcolor="rgba(226,103,74,0.18)",
        hovertemplate="%{y:.2f}%<extra>Drawdown</extra>",
    ))
    # Max DD marker
    if max_dd_date is not None:
        fig_dd.add_annotation(
            x=max_dd_date, y=max_dd_val,
            text=f"Máx DD<br>{max_dd_val:.1f}%",
            showarrow=True, arrowhead=2, arrowcolor="#e2674a", arrowsize=0.8,
            font=dict(size=10, color="#e2674a", family="IBM Plex Mono"),
            bgcolor="rgba(12,14,13,0.85)", bordercolor="#e2674a",
            borderwidth=1, borderpad=4, ax=30, ay=-30,
        )
    # Rango del eje Y: 50% de margen bajo el max DD real (mínimo -15% para que no se vea flat)
    _dd_floor  = min(max_dd_val * 1.5, -15.0)
    # Si también el benchmark tiene drawdowns más profundos, incluirlos
    if not bench_dd_series.empty:
        _dd_floor = min(_dd_floor, float(bench_dd_series.min()) * 1.3)
    _dd_floor  = min(_dd_floor, -5.0)   # nunca menos de -5% de margen visual

    fig_dd.update_layout(**PLOTLY_LAYOUT, height=320)
    fig_dd.update_yaxes(title_text="Caída desde máximo (%)",
                        range=[_dd_floor, 0.5],
                        ticksuffix="%",
                        showgrid=True, gridcolor="rgba(236,232,223,0.05)")
    fig_dd.update_xaxes(showgrid=False)
    st.plotly_chart(fig_dd, width="stretch", config=PLOTLY_CONFIG)

    # Stats row
    _in_dd = curr_dd_val < -0.5
    _dd_clr = "#e2674a" if _in_dd else "#3fbf8f"
    st.markdown(
        f"<div style='display:flex;gap:32px;font-family:IBM Plex Mono,monospace;"
        f"font-size:0.82rem;color:#8f8b82;margin-top:-8px;margin-bottom:16px;'>"
        f"<span>Máx Drawdown: <b style='color:#e2674a;'>{max_dd_val:.2f}%</b></span>"
        f"<span>DD actual: <b style='color:{_dd_clr};'>{curr_dd_val:.2f}%</b></span>"
        f"<span>{'⚠️ En drawdown' if _in_dd else '✓ En máximos'}</span>"
        f"</div>", unsafe_allow_html=True)

    # ── Beta y correlación móviles ────────────────────────────
    _both = pd.concat([port_returns.rename("p"), bench_returns.rename("b")],
                      axis=1, join="inner").dropna()
    _win = 60 if len(_both) >= 90 else (30 if len(_both) >= 50 else 0)
    if _win:
        section(f"BETA Y CORRELACIÓN MÓVILES ({_win} DÍAS)")
        _roll_beta = (_both["p"].rolling(_win).cov(_both["b"]) / _both["b"].rolling(_win).var()).dropna()
        _roll_corr = _both["p"].rolling(_win).corr(_both["b"]).dropna()
        fig_rb = go.Figure()
        fig_rb.add_trace(go.Scatter(x=_roll_beta.index, y=_roll_beta.values, name="Beta",
                                    line=dict(color="#b59cf0", width=2),
                                    hovertemplate="Beta %{y:.2f}<extra></extra>"))
        fig_rb.add_trace(go.Scatter(x=_roll_corr.index, y=_roll_corr.values, name="Correlación",
                                    line=dict(color="#7cc4d8", width=1.5, dash="dot"),
                                    hovertemplate="Correlación %{y:.2f}<extra></extra>"))
        fig_rb.add_hline(y=1, line_width=1, line_dash="dot", line_color="rgba(236,232,223,0.25)")
        fig_rb.update_layout(**PLOTLY_LAYOUT, height=300)
        fig_rb.update_layout(legend=dict(orientation="h", y=1.0, yanchor="bottom", x=0,
                                         bgcolor="rgba(0,0,0,0)"))
        st.plotly_chart(fig_rb, width="stretch", config=PLOTLY_CONFIG)
        st.caption(f"Cómo ha cambiado tu exposición a {bench}. Beta arriba de 1 (línea punteada): "
                   "en ese tramo el portafolio amplificaba los movimientos del índice.")

    # ── Rendimiento de cada acción en todo el historial ───────
    _render_position_returns(txns, tickers, bench, first_txn_date)

    # ── Posiciones: beta, riesgo y aporte ─────────────────────
    section("POSICIONES — BETA, RIESGO Y APORTE")
    _realized = compute_realized_pnl(txns)["by_ticker"]
    _bench_r_full = prices_df[bench].pct_change() if bench in prices_df.columns else None
    _pos_rows, _w_beta, _w_cov = [], 0.0, 0.0
    for _, _r in hdf.iterrows():
        _t   = str(_r["Ticker"])
        _px  = float(_live_now.get(_t, {}).get("price", 0) or 0)
        _val = float(_r["Shares"]) * _px
        _w   = _val / _nav_now if _nav_now > 0 else 0.0
        _row = {"Ticker": _t, "Peso": _w * 100, "Beta": None, "Volatilidad": None,
                "Rend. precio": None}
        if _t in prices_df.columns:
            _s = prices_df[_t].dropna()
            _rt = _s.pct_change().dropna()
            if len(_rt) >= 20:
                _row["Volatilidad"] = float(_rt.std() * np.sqrt(TRADING_DAYS)) * 100
                if _bench_r_full is not None:
                    _j = pd.concat([_rt.rename("a"), _bench_r_full.rename("b")], axis=1,
                                   join="inner").dropna()
                    if len(_j) >= 20 and _j["b"].var() > 0:
                        _row["Beta"] = float(_j["a"].cov(_j["b"]) / _j["b"].var())
                        _w_beta += _w * _row["Beta"]; _w_cov += _w
            if len(_s) >= 2:
                _row["Rend. precio"] = float(_s.iloc[-1] / _s.iloc[0] - 1) * 100
        _unreal = _val - float(_r["Shares"]) * float(_r["AvgCost"])
        _real   = _realized.get(_t, {}).get("realized_pnl", 0.0) + _realized.get(_t, {}).get("dividends", 0.0)
        _row["Ganancia $"] = _unreal + _real
        _pos_rows.append(_row)
    if _pos_rows:
        _pos_df = pd.DataFrame(_pos_rows).sort_values("Peso", ascending=False)
        _tot_gain = _pos_df["Ganancia $"].sum()
        _pos_df["Aporte"] = (_pos_df["Ganancia $"] / abs(_tot_gain) * 100) if abs(_tot_gain) > 0.01 else 0.0
        st.dataframe(
            _pos_df[["Ticker", "Peso", "Beta", "Volatilidad", "Rend. precio", "Ganancia $", "Aporte"]],
            column_config={
                "Ticker": st.column_config.TextColumn("Ticker", width="small"),
                "Peso": st.column_config.ProgressColumn("Peso", format="%.1f%%", min_value=0,
                                                        max_value=float(max(_pos_df["Peso"].max(), 1))),
                "Beta": st.column_config.NumberColumn(f"Beta vs {bench}", format="%.2f"),
                "Volatilidad": st.column_config.NumberColumn("Volatilidad anual", format="%.0f%%"),
                "Rend. precio": st.column_config.NumberColumn(
                    "Rend. del precio", format="%+.1f%%",
                    help="Cambio del precio del activo en el período mostrado (no tu rendimiento)"),
                "Ganancia $": st.column_config.NumberColumn(
                    "Tu ganancia", format="$%+.2f",
                    help="No realizada + realizada + dividendos de esa posición"),
                "Aporte": st.column_config.NumberColumn(
                    "Aporte a la ganancia", format="%+.0f%%",
                    help="Qué parte de la ganancia total de las posiciones actuales viene de cada una"),
            },
            hide_index=True, width="stretch",
        )
        if _w_cov > 0:
            st.caption(f"Beta ponderada de tus posiciones actuales: **{_w_beta / _w_cov:.2f}**. "
                       "Puede diferir de la beta histórica de arriba, que refleja lo que tuviste "
                       "en cada momento. Beta y volatilidad se calculan con los precios del período.")

    # ── Tabla completa de métricas ────────────────────────────
    section("MÉTRICAS COMPLETAS")
    _ann_note = " *" if ann_est_port else ""
    all_metric_labels = [
        ("Retorno Período",              ".1%"),   # siempre real, sin anualizar
        (f"Retorno Anualizado{_ann_note}",".1%"),  # puede ser proyección
        ("Volatilidad Anual",            ".1%"),
        ("Sharpe Ratio",                 ".2f"),
        ("Sortino Ratio",                ".2f"),
        ("Calmar Ratio",                 ".2f"),
        ("Max Drawdown",                 ".1%"),
        ("Win Rate",                     ".1%"),
        ("VaR 95%",                      ".2%"),
        ("CVaR 95%",                     ".2%"),
    ]
    # Mapear nombre de display → clave real en el dict
    _label_key = {
        f"Retorno Anualizado{_ann_note}": "Retorno Anualizado",
    }
    rows = []
    for label, fmt in all_metric_labels:
        key = _label_key.get(label, label)
        pv   = port_metrics.get(key, 0)
        bv   = bench_metrics.get(key, 0)
        diff = pv - bv
        rows.append({
            "Métrica":    label,
            "Portafolio": f"{pv:{fmt}}",
            bench:        f"{bv:{fmt}}",
            "Diferencia": f"{diff:+{fmt}}",
        })
    _xp, _xb = _extreme_stats(port_returns), _extreme_stats(bench_returns)
    for label, fmt in [("Mejor día", ".2%"), ("Peor día", ".2%"), ("Mejor mes", ".1%"),
                       ("Peor mes", ".1%"), ("Meses positivos", ".0%")]:
        pv, bv = _xp.get(label, float("nan")), _xb.get(label, float("nan"))
        rows.append({
            "Métrica":    label,
            "Portafolio": "—" if pd.isna(pv) else f"{pv:{fmt}}",
            bench:        "—" if pd.isna(bv) else f"{bv:{fmt}}",
            "Diferencia": "—" if pd.isna(pv) or pd.isna(bv) else f"{pv - bv:+{fmt}}",
        })
    for label, key, fmt in [("Beta", "Beta", ".2f"), ("Alfa anual", "Alpha anual", "+.1%"),
                            ("Correlación", "Correlación", ".2f"), ("R²", "R²", ".0%"),
                            ("Tracking error", "Tracking error", ".1%"),
                            ("Information ratio", "Information ratio", ".2f"),
                            ("Captura alcista", "Captura alcista", ".0%"),
                            ("Captura bajista", "Captura bajista", ".0%")]:
        v = rel.get(key, float("nan")) if rel else float("nan")
        rows.append({"Métrica": f"{label} (vs {bench})",
                     "Portafolio": "—" if pd.isna(v) else f"{v:{fmt}}",
                     bench: "", "Diferencia": ""})
    if ann_est_port:
        rows.append({"Métrica": f"* Proyección basada en {n_days_port} días (<1 año)",
                     "Portafolio": "", bench: "", "Diferencia": ""})

    st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch")

    # ── Retornos mensuales (heatmap) ──────────────────────────
    section("HEATMAP DE RETORNOS MENSUALES")
    monthly = (port_returns + 1).resample("ME").prod() - 1
    monthly_df = pd.DataFrame({
        "Year":  monthly.index.year,
        "Month": monthly.index.month,
        "Ret":   monthly.values,
    })
    if not monthly_df.empty:
        pivot = monthly_df.pivot(index="Year", columns="Month", values="Ret")
        month_names = ["Ene","Feb","Mar","Abr","May","Jun","Jul","Ago","Sep","Oct","Nov","Dic"]
        pivot.columns = [month_names[m-1] for m in pivot.columns]

        fig_heat = px.imshow(
            pivot,
            text_auto=".1%",
            color_continuous_scale="RdYlGn",
            zmin=-0.1, zmax=0.1,
            aspect="auto",
        )
        fig_heat.update_layout(
            **PLOTLY_LAYOUT,
            height=max(200, len(pivot) * 45 + 80),
            coloraxis_showscale=False,
        )
        st.plotly_chart(fig_heat, width="stretch", config=PLOTLY_CONFIG)


# ─────────────────────────────────────────────────────────────
# TAB 5: ANÁLISIS POR ACTIVO
# ─────────────────────────────────────────────────────────────

def tab_analytics() -> None:
    hdf = holdings_df()
    if hdf.empty:
        st.info("📂  Agrega posiciones en **Portfolio Editor** primero.")
        return

    bench   = st.session_state.get("benchmark", "SPY")
    tickers = hdf["Ticker"].unique().tolist()

    col_c, _ = st.columns([1, 3])
    with col_c:
        n_years = st.selectbox("Período:", [1, 2, 3, 5],
                               format_func=lambda y: f"{y} año{'s' if y > 1 else ''}",
                               key="analytics_years")

    end_dt   = _today_dt()
    start_dt = end_dt - timedelta(days=365 * n_years)

    with st.spinner("Descargando histórico..."):
        prices_df = fetch_history(
            tickers + [bench],
            start_dt.strftime("%Y-%m-%d"),
            end_dt.strftime("%Y-%m-%d"),
        )

    if prices_df.empty:
        st.error("Sin datos.")
        return

    returns_df = prices_df.pct_change().dropna(how="all")

    # ── Métricas por activo ───────────────────────────────────
    section("MÉTRICAS POR ACTIVO")
    rows = []
    for t in tickers:
        if t not in returns_df.columns:
            continue
        m = compute_performance_metrics(returns_df[t].dropna(), st.session_state.get("rf_rate", 0.045))
        if not m:
            continue

        # Beta vs benchmark
        beta = np.nan
        if bench in returns_df.columns:
            aligned = returns_df[[t, bench]].dropna()
            if len(aligned) > 30:
                cov_mat = aligned.cov()
                var_b   = aligned[bench].var()
                beta    = cov_mat.loc[t, bench] / var_b if var_b > 0 else np.nan

        rows.append({
            "Ticker":        t,
            "Ret. Anual":    m.get("Retorno Anualizado", 0) * 100,
            "Volatilidad":   m.get("Volatilidad Anual", 0) * 100,
            "Sharpe":        m.get("Sharpe Ratio", 0),
            "Max DD":        m.get("Max Drawdown", 0) * 100,
            "Beta":          beta,
            "Win Rate":      m.get("Win Rate", 0) * 100,
        })

    if rows:
        df_a = pd.DataFrame(rows)
        st.dataframe(
            df_a,
            column_config={
                "Ticker":      st.column_config.TextColumn("Ticker", width="small"),
                "Ret. Anual":  st.column_config.NumberColumn("Ret. Anual", format="%.1f%%"),
                "Volatilidad": st.column_config.NumberColumn("Volatilidad", format="%.1f%%"),
                "Sharpe":      st.column_config.NumberColumn("Sharpe", format="%.2f"),
                "Max DD":      st.column_config.NumberColumn("Max DD", format="%.1f%%"),
                "Beta":        st.column_config.NumberColumn("Beta", format="%.2f"),
                "Win Rate":    st.column_config.NumberColumn("Win Rate", format="%.1f%%"),
            },
            hide_index=True,
            width="stretch",
        )

    # ── Rolling Sharpe del portafolio ────────────────────────
    section("ROLLING SHARPE — PORTAFOLIO")
    _rf_daily = st.session_state.get("rf_rate", 0.09) / 252
    _prices_live_an = fetch_live_prices(tickers)
    _nav_an = sum(
        hdf.loc[hdf["Ticker"] == t, "Shares"].sum()
        * _prices_live_an.get(t, {}).get("price", 0)
        for t in tickers if t in returns_df.columns
    )
    _port_r = pd.Series(dtype=float)  # default vacío
    if _nav_an > 0:
        _w_an = {
            t: hdf.loc[hdf["Ticker"] == t, "Shares"].sum()
               * _prices_live_an.get(t, {}).get("price", 0) / _nav_an
            for t in tickers if t in returns_df.columns
        }
        _port_r = sum(returns_df[t].fillna(0) * w for t, w in _w_an.items())
        _sharpe_fig = go.Figure()
        _sharpe_colors  = {"30D": "#6f9bd8", "60D": "#3fbf8f", "90D": "#e3b23c"}
        _sharpe_windows = {"30D": 30, "60D": 60, "90D": 90}
        _all_sharpe_vals = []
        for _lbl, _win in _sharpe_windows.items():
            if len(_port_r) < _win + 5:
                continue
            _rs = _port_r.rolling(_win).apply(
                lambda x: (x.mean() - _rf_daily) / (x.std() + 1e-9) * np.sqrt(252),
                raw=True,
            ).dropna()
            _all_sharpe_vals.extend(_rs.values.tolist())
            _sharpe_fig.add_trace(go.Scatter(
                x=_rs.index, y=_rs.values, name=_lbl,
                line=dict(color=_sharpe_colors[_lbl], width=1.8),
                hovertemplate=f"<b>{_lbl}</b>: %{{y:.2f}}<extra></extra>",
            ))

        # Rango Y basado en datos reales + padding generoso
        if _all_sharpe_vals:
            _sh_min = min(_all_sharpe_vals)
            _sh_max = max(_all_sharpe_vals)
            _sh_pad = max((_sh_max - _sh_min) * 0.20, 0.5)
            _sh_lo  = _sh_min - _sh_pad
            _sh_hi  = _sh_max + _sh_pad
            # Asegurar que 0 y 1 siempre queden visibles
            _sh_lo  = min(_sh_lo, -0.5)
            _sh_hi  = max(_sh_hi,  1.5)
        else:
            _sh_lo, _sh_hi = -1, 2

        # Zonas con add_shape (respeta el rango del eje, no lo fuerza)
        _sharpe_fig.add_shape(type="rect", x0=0, x1=1, y0=0, y1=_sh_hi,
            xref="paper", yref="y",
            fillcolor="rgba(63,191,143,0.04)", line_width=0)
        _sharpe_fig.add_shape(type="rect", x0=0, x1=1, y0=_sh_lo, y1=0,
            xref="paper", yref="y",
            fillcolor="rgba(226,103,74,0.04)", line_width=0)

        _sharpe_fig.add_hline(y=0, line_color="rgba(236,232,223,0.15)", line_dash="dash")
        _sharpe_fig.add_hline(y=1, line_color="rgba(63,191,143,0.35)", line_dash="dot",
                              annotation_text="Sharpe = 1",
                              annotation_font=dict(size=9, color="#3fbf8f", family="IBM Plex Mono"),
                              annotation_position="bottom right")

        _sharpe_fig.update_layout(**_pl(), height=300,
                                  paper_bgcolor="#0c0e0d", plot_bgcolor="#0c0e0d")
        _sharpe_fig.update_yaxes(title_text="Sharpe (rolling)", range=[_sh_lo, _sh_hi],
                                 showgrid=True, gridcolor="rgba(236,232,223,0.05)",
                                 tickfont=dict(size=9, color="#6b6861", family="IBM Plex Mono"))
        _sharpe_fig.update_xaxes(showgrid=False,
                                 tickfont=dict(size=9, color="#6b6861", family="IBM Plex Mono"))
        st.plotly_chart(_sharpe_fig, width="stretch", config=PLOTLY_CONFIG)
    else:
        st.info("Sin precios live para calcular rolling Sharpe.")

    # ── RSI + Bandas de Bollinger por acción ──────────────────
    section("RSI + BANDAS DE BOLLINGER")
    _bb_tickers = [t for t in tickers if t in prices_df.columns]
    if _bb_tickers:
        from plotly.subplots import make_subplots as _make_subplots
        _col_bb, _ = st.columns([1, 3])
        with _col_bb:
            if st.session_state.get("bb_ticker_sel") not in _bb_tickers:
                st.session_state.pop("bb_ticker_sel", None)
            _sel = st.selectbox("Acción:", _bb_tickers, key="bb_ticker_sel")
        _ps = prices_df[_sel].dropna()
        if len(_ps) >= 20:
            _sma20 = _ps.rolling(20).mean()
            _std20 = _ps.rolling(20).std()
            _bb_up = _sma20 + 2 * _std20
            _bb_lo = _sma20 - 2 * _std20
            _delta = _ps.diff()
            _gain  = _delta.clip(lower=0).rolling(14).mean()
            _loss  = (-_delta.clip(upper=0)).rolling(14).mean()
            _rsi14 = 100 - 100 / (1 + _gain / (_loss + 1e-9))

            _fig_bb = _make_subplots(rows=2, cols=1, row_heights=[0.68, 0.32],
                                     shared_xaxes=True, vertical_spacing=0.04)
            # Bollinger fill
            _fig_bb.add_trace(go.Scatter(
                x=_bb_up.index, y=_bb_up.values, name="Banda Sup.",
                line=dict(color="rgba(111,155,216,0.35)", width=1, dash="dot"),
                showlegend=False), row=1, col=1)
            _fig_bb.add_trace(go.Scatter(
                x=_bb_lo.index, y=_bb_lo.values, name="Banda Inf.",
                fill="tonexty", fillcolor="rgba(111,155,216,0.07)",
                line=dict(color="rgba(111,155,216,0.35)", width=1, dash="dot"),
                showlegend=False), row=1, col=1)
            _fig_bb.add_trace(go.Scatter(
                x=_sma20.index, y=_sma20.values, name="SMA 20",
                line=dict(color="rgba(227,178,60,0.7)", width=1.5, dash="dash")),
                row=1, col=1)
            _fig_bb.add_trace(go.Scatter(
                x=_ps.index, y=_ps.values, name=_sel,
                line=dict(color="#6f9bd8", width=2),
                hovertemplate=f"<b>{_sel}</b> $%{{y:,.2f}}<extra></extra>"),
                row=1, col=1)
            # RSI — usar add_shape con yref="y2" (más fiable en subplots que add_hline)
            for _rlvl, _rclr, _rtxt, _ranch in [
                (70, "#e2674a", "Sobrecompra", "bottom"),
                (30, "#3fbf8f", "Sobreventa",  "top"),
            ]:
                _fig_bb.add_shape(
                    type="line", x0=0, x1=1, y0=_rlvl, y1=_rlvl,
                    xref="paper", yref="y2",
                    line=dict(color=_rclr, width=1.2, dash="dot"),
                )
                _fig_bb.add_annotation(
                    x=0.01, y=_rlvl, xref="paper", yref="y2",
                    text=_rtxt, showarrow=False,
                    font=dict(size=9, color=_rclr, family="IBM Plex Mono"),
                    xanchor="left", yanchor=_ranch,
                )
            # Zonas de fondo para RSI
            _fig_bb.add_shape(type="rect", x0=0, x1=1, y0=70, y1=100,
                xref="paper", yref="y2",
                fillcolor="rgba(226,103,74,0.07)", line_width=0)
            _fig_bb.add_shape(type="rect", x0=0, x1=1, y0=0, y1=30,
                xref="paper", yref="y2",
                fillcolor="rgba(63,191,143,0.07)", line_width=0)
            _fig_bb.add_trace(go.Scatter(
                x=_rsi14.index, y=_rsi14.values, name="RSI 14",
                line=dict(color="#b59cf0", width=1.8),
                hovertemplate="RSI: %{y:.1f}<extra></extra>"),
                row=2, col=1)
            _fig_bb.update_layout(**PLOTLY_LAYOUT, height=520)
            _fig_bb.update_layout(legend=dict(orientation="h", y=1.04, x=0,
                                              font=dict(size=10, color="#8f8b82"),
                                              bgcolor="rgba(0,0,0,0)"))
            _fig_bb.update_yaxes(title_text=f"Precio {_sel}", row=1, col=1,
                                  showgrid=True, gridcolor="rgba(236,232,223,0.04)")
            _fig_bb.update_yaxes(title_text="RSI", row=2, col=1,
                                  range=[0,100], showgrid=False)
            _fig_bb.update_xaxes(showgrid=False)
            st.plotly_chart(_fig_bb, width="stretch", config=PLOTLY_CONFIG)

            # RSI actual
            _rsi_now = float(_rsi14.dropna().iloc[-1]) if not _rsi14.dropna().empty else None
            if _rsi_now is not None:
                _rc = "#e2674a" if _rsi_now>70 else ("#3fbf8f" if _rsi_now<30 else "#b4b0a6")
                _rl = "Sobrecompra ↑" if _rsi_now>70 else ("Sobreventa ↓" if _rsi_now<30 else "Neutral")
                st.markdown(
                    f"<div style='font-family:IBM Plex Mono,monospace;font-size:0.82rem;"
                    f"color:#8f8b82;margin-top:-8px;margin-bottom:12px;'>"
                    f"RSI actual <b style='color:{_rc};'>{_rsi_now:.1f}</b>"
                    f" — <span style='color:{_rc};'>{_rl}</span></div>",
                    unsafe_allow_html=True)

    # ── Correlaciones ─────────────────────────────────────────
    section("MATRIZ DE CORRELACIÓN")
    corr_cols = [t for t in tickers if t in returns_df.columns]
    if len(corr_cols) >= 2:
        corr = returns_df[corr_cols].corr()
        _n = len(corr_cols)
        _z = corr.values.tolist()
        _txt = [[f"{corr.iloc[i,j]:.2f}" for j in range(_n)] for i in range(_n)]
        _tclr = [["#f2efe8" if abs(corr.iloc[i,j]) > 0.3 else "#b4b0a6"
                  for j in range(_n)] for i in range(_n)]
        fig_corr = go.Figure(go.Heatmap(
            z=_z,
            x=corr_cols,
            y=corr_cols,
            text=_txt,
            texttemplate="%{text}",
            textfont=dict(size=11, family="IBM Plex Mono"),
            colorscale=[
                [0.00, "#dc2626"],
                [0.20, "#b91c1c"],
                [0.40, "#7f1d1d"],
                [0.50, "#1c201e"],
                [0.60, "#14532d"],
                [0.80, "#15803d"],
                [1.00, "#6fd0a8"],
            ],
            zmin=-1, zmax=1,
            hovertemplate="<b>%{x} — %{y}</b><br>Correlación: %{z:.3f}<extra></extra>",
            showscale=True,
            colorbar=dict(
                title=dict(text="Correlación", font=dict(size=10, color="#8f8b82"),
                           side="right"),
                tickvals=[-1, -0.5, 0, 0.5, 1],
                ticktext=["-1.0", "-0.5", "0", "+0.5", "+1.0"],
                tickfont=dict(size=9, color="#8f8b82", family="IBM Plex Mono"),
                thickness=12,
                len=0.9,
                bgcolor="rgba(0,0,0,0)",
                borderwidth=0,
            ),
        ))
        fig_corr.update_layout(**PLOTLY_LAYOUT, height=max(340, _n * 56 + 100))
        fig_corr.update_xaxes(tickfont=dict(size=11, color="#b4b0a6", family="IBM Plex Mono"),
                              side="bottom", showgrid=False)
        fig_corr.update_yaxes(tickfont=dict(size=11, color="#b4b0a6", family="IBM Plex Mono"),
                              showgrid=False, autorange="reversed")
        st.plotly_chart(fig_corr, width="stretch", config=PLOTLY_CONFIG)

        # Auto-insight: par más/menos correlacionado
        _pairs = [(corr_cols[i], corr_cols[j], float(corr.iloc[i,j]))
                  for i in range(_n) for j in range(i+1, _n)]
        if _pairs:
            _top  = max(_pairs, key=lambda x: abs(x[2]))
            _div  = min(_pairs, key=lambda x: x[2])
            st.markdown(
                f"<div style='font-size:0.76rem;color:#8f8b82;font-family:IBM Plex Mono,"
                f"monospace;margin-top:-10px;margin-bottom:16px;line-height:1.7;'>"
                f"Par más correlacionado: "
                f"<span style='color:#6f9bd8;font-weight:700;'>{_top[0]} / {_top[1]}</span>"
                f" ({_top[2]:+.2f})&nbsp;&nbsp;·&nbsp;&nbsp;"
                f"Mayor diversificador: "
                f"<span style='color:#3fbf8f;font-weight:700;'>{_div[0]} / {_div[1]}</span>"
                f" ({_div[2]:+.2f})"
                f"</div>",
                unsafe_allow_html=True
            )

    # ── Retornos normalizados ─────────────────────────────────
    section("RENDIMIENTO COMPARADO (BASE 100)")
    fig_norm = go.Figure()
    colors_list = px.colors.qualitative.Pastel + px.colors.qualitative.Bold
    for i, t in enumerate(corr_cols):
        s = prices_df[t].dropna()
        if s.empty:
            continue
        norm = s / s.iloc[0] * 100
        fig_norm.add_trace(go.Scatter(
            x=norm.index, y=norm.values,
            name=t,
            line=dict(color=colors_list[i % len(colors_list)], width=2),
            hovertemplate=f"<b>{t}</b>: %{{y:.1f}}<extra></extra>",
        ))
    fig_norm.update_layout(**PLOTLY_LAYOUT, yaxis_title="Base 100", height=400)
    st.plotly_chart(fig_norm, width="stretch", config=PLOTLY_CONFIG)

    # ── Contribución al riesgo ────────────────────────────────
    section("CONTRIBUCIÓN AL RIESGO DEL PORTAFOLIO")
    # Excluir tickers con historial insuficiente (ej. IPOs recientes)
    tickers_with_data = [
        t for t in tickers
        if t in returns_df.columns and returns_df[t].dropna().shape[0] >= 20
    ]
    excluded_rc = [t for t in tickers if t not in tickers_with_data and t in returns_df.columns]
    if excluded_rc:
        st.caption(f"Excluidos por historial insuficiente (<20 días): {', '.join(excluded_rc)}")
    if len(tickers_with_data) >= 2:
        prices_live = fetch_live_prices(tickers_with_data)
        nav = sum(
            hdf.loc[hdf["Ticker"] == t, "Shares"].sum() * prices_live.get(t, {}).get("price", 0)
            for t in tickers_with_data
        )
        weights_arr = np.array([
            hdf.loc[hdf["Ticker"] == t, "Shares"].sum() * prices_live.get(t, {}).get("price", 0) / nav
            if nav > 0 else 1 / len(tickers_with_data)
            for t in tickers_with_data
        ])

        cov = returns_df[tickers_with_data].cov().values * TRADING_DAYS
        port_vol = np.sqrt(weights_arr @ cov @ weights_arr)
        if port_vol > 0:
            marginal_rc = (cov @ weights_arr) / port_vol
            risk_contrib = weights_arr * marginal_rc / port_vol  # % del riesgo total

            df_rc = pd.DataFrame({
                "Ticker":          tickers_with_data,
                "Peso":            weights_arr * 100,
                "Contribución %":  risk_contrib * 100,
            }).sort_values("Contribución %", ascending=False)

            fig_rc = go.Figure()
            fig_rc.add_trace(go.Bar(
                x=df_rc["Ticker"], y=df_rc["Peso"],
                name="Peso Actual", marker_color="#6f9bd8",
            ))
            fig_rc.add_trace(go.Bar(
                x=df_rc["Ticker"], y=df_rc["Contribución %"],
                name="Aporte al Riesgo", marker_color="#e2674a",
            ))
            fig_rc.update_layout(
                **PLOTLY_LAYOUT,
                barmode="group",
                yaxis_title="% del Total",
                height=340,
                title=f"Volatilidad del portafolio: {port_vol*100:.1f}% anual",
            )
            st.plotly_chart(fig_rc, width="stretch", config=PLOTLY_CONFIG)

    # ── DCA Calculator ────────────────────────────────────────
    section("DCA CALCULATOR — APORTACIÓN PERIÓDICA")
    st.caption("Simula el efecto de agregar capital fijo de forma periódica a tu portafolio actual.")
    _dca_c1, _dca_c2, _dca_c3 = st.columns(3)
    with _dca_c1:
        _dca_amt = st.number_input("Aportación por período ($)", min_value=0.0,
                                   value=500.0, step=100.0, key="dca_amount")
    with _dca_c2:
        _dca_freq = st.selectbox("Frecuencia", ["Mensual","Quincenal","Semanal"],
                                 key="dca_freq")
    with _dca_c3:
        _dca_years = st.slider("Horizonte (años)", 1, 20, 5, key="dca_years")

    if _dca_amt > 0:
        _freq_map = {"Mensual": 12, "Quincenal": 26, "Semanal": 52}
        _periods_per_year = _freq_map[_dca_freq]
        _total_periods = _dca_years * _periods_per_year

        # Usar retorno anualizado histórico del portafolio si está disponible
        if not _port_r.empty and len(_port_r) > 20:
            _port_ann_ret = float((1 + _port_r.mean()) ** 252 - 1)
            _port_vol_ann = float(_port_r.std() * np.sqrt(252))
        else:
            _port_ann_ret = 0.08
            _port_vol_ann = 0.15
        _r_per_period = _port_ann_ret / _periods_per_year
        _vol_per_period = _port_vol_ann / np.sqrt(_periods_per_year)

        # Simulación Monte Carlo (200 paths)
        np.random.seed(42)
        _nav_now = sum(
            hdf.loc[hdf["Ticker"] == t, "Shares"].sum()
            * _prices_live_an.get(t, {}).get("price", 0)
            for t in tickers
        ) if _nav_an > 0 else 0

        _n_paths = 200
        _paths = np.zeros((_n_paths, _total_periods + 1))
        _paths[:, 0] = _nav_now
        for _i in range(1, _total_periods + 1):
            _shocks = np.random.normal(_r_per_period, _vol_per_period, _n_paths)
            _paths[:, _i] = _paths[:, _i-1] * (1 + _shocks) + _dca_amt

        _invested = _nav_now + _dca_amt * np.arange(_total_periods + 1)
        _p10  = np.percentile(_paths, 10, axis=0)
        _p50  = np.percentile(_paths, 50, axis=0)
        _p90  = np.percentile(_paths, 90, axis=0)
        _t_ax = np.arange(_total_periods + 1) / _periods_per_year

        _fig_dca = go.Figure()
        _fig_dca.add_trace(go.Scatter(
            x=_t_ax, y=_p90, name="Optimista (P90)",
            line=dict(color="rgba(63,191,143,0.4)", width=1, dash="dot"),
            showlegend=True))
        _fig_dca.add_trace(go.Scatter(
            x=_t_ax, y=_p10, name="Pesimista (P10)",
            fill="tonexty", fillcolor="rgba(111,155,216,0.07)",
            line=dict(color="rgba(226,103,74,0.4)", width=1, dash="dot"),
            showlegend=True))
        _fig_dca.add_trace(go.Scatter(
            x=_t_ax, y=_p50, name="Mediana (P50)",
            line=dict(color="#6f9bd8", width=2.5)))
        _fig_dca.add_trace(go.Scatter(
            x=_t_ax, y=_invested, name="Capital aportado",
            line=dict(color="#8f8b82", width=1.5, dash="dash")))
        _fig_dca.update_layout(
            **PLOTLY_LAYOUT, height=360,
            xaxis_title="Años", yaxis_title="Valor portafolio ($)",
            yaxis_tickprefix="$",
        )
        st.plotly_chart(_fig_dca, width="stretch", config=PLOTLY_CONFIG)

        _v50_f = _p50[-1]
        _v10_f = _p10[-1]
        _v90_f = _p90[-1]
        _tot_in = _nav_now + _dca_amt * _total_periods
        st.markdown(
            f"<div style='display:flex;gap:28px;font-family:IBM Plex Mono,monospace;"
            f"font-size:0.82rem;color:#8f8b82;margin-top:-8px;'>"
            f"<span>Capital total aportado: <b style='color:#f2efe8;'>${_tot_in:,.0f}</b></span>"
            f"<span>Mediana a {_dca_years}A: <b style='color:#6f9bd8;'>${_v50_f:,.0f}</b></span>"
            f"<span>Rango P10–P90: <b style='color:#3fbf8f;'>${_v10_f:,.0f} – ${_v90_f:,.0f}</b></span>"
            f"</div>", unsafe_allow_html=True)

    # ── Noticias por ticker ───────────────────────────────────
    section("NOTICIAS RECIENTES")
    st.caption("Headlines de Yahoo Finance para tus posiciones actuales.")

    @st.cache_data(ttl=1800, show_spinner=False)
    def _fetch_news(ticker_list: tuple) -> dict:
        news_map = {}
        for _nt in ticker_list:
            try:
                _tk = yf.Ticker(_nt)
                _nws = _tk.news or []
                news_map[_nt] = _nws[:4]
            except Exception:
                news_map[_nt] = []
        return news_map

    _news_data = _fetch_news(tuple(tickers))
    _news_cols = st.columns(min(3, len(tickers)))
    for _ni, _nt in enumerate(tickers):
        with _news_cols[_ni % len(_news_cols)]:
            st.markdown(
                f"<div style='font-family:IBM Plex Mono,monospace;font-weight:800;"
                f"font-size:0.82rem;color:#6f9bd8;margin-bottom:8px;"
                f"padding:4px 10px;background:rgba(111,155,216,.08);"
                f"border-radius:6px;display:inline-block;'>{_nt}</div>",
                unsafe_allow_html=True)
            _arts = _news_data.get(_nt, [])
            if _arts:
                for _art in _arts:
                    # yfinance >=0.2.50 anida los datos en "content"
                    _c = _art.get("content", _art)
                    _title = (_c.get("title") or _art.get("title") or "Sin título")[:80]
                    _link  = (_c.get("canonicalUrl", {}).get("url")
                              or _art.get("link") or "#")
                    _pub   = (_c.get("provider", {}).get("displayName")
                              or _art.get("publisher") or "")
                    _ts    = _art.get("providerPublishTime", 0)
                    _pd_raw = _c.get("pubDate", "")
                    try:
                        if _pd_raw:
                            _fecha = _pd_raw[:10]
                        elif _ts:
                            _fecha = datetime.fromtimestamp(_ts).strftime("%d %b")
                        else:
                            _fecha = ""
                    except Exception:
                        _fecha = ""
                    st.markdown(
                        f"<div style='margin-bottom:10px;padding:8px 10px;"
                        f"background:rgba(236,232,223,0.025);border-radius:8px;"
                        f"border:1px solid rgba(236,232,223,0.05);'>"
                        f"<a href='{_link}' target='_blank' style='color:#f2efe8;"
                        f"font-size:0.78rem;text-decoration:none;line-height:1.4;"
                        f"display:block;'>{_title}</a>"
                        f"<div style='font-size:0.65rem;color:#6b6861;"
                        f"font-family:IBM Plex Mono,monospace;margin-top:4px;'>"
                        f"{_pub} · {_fecha}</div>"
                        f"</div>",
                        unsafe_allow_html=True)
            else:
                st.caption("Sin noticias disponibles.")

    # ── Stress Test ───────────────────────────────────────────
    section("STRESS TEST — ESCENARIOS DE CAÍDA")
    st.caption("Simula el impacto en tu portafolio ante distintos choques de mercado.")

    _stress_presets = {
        "Corrección leve  –10%": -0.10,
        "Corrección media –20%": -0.20,
        "Bear market      –40%": -0.40,
        "Crash severo     –60%": -0.60,
    }
    _sc1, _sc2, _sc3 = st.columns([3, 1, 1])
    with _sc1:
        _st_preset = st.select_slider(
            "Escenario:", options=list(_stress_presets.keys()),
            value="Corrección media –20%", key="stress_preset",
        )
    with _sc2:
        _st_custom = st.number_input(
            "% personalizado:", min_value=-95, max_value=-1,
            value=-20, step=5, key="stress_custom_pct",
        )
    with _sc3:
        st.markdown("<div style='height:28px'></div>", unsafe_allow_html=True)
        _use_custom_st = st.toggle("Usar %", key="stress_use_custom")

    _shock_pct = (_st_custom / 100) if _use_custom_st else _stress_presets[_st_preset]
    _beta_adj  = st.toggle("Ajustar por Beta (más realista)", key="stress_beta_adj", value=True)

    # Obtener precios actuales y calcular impacto
    _st_prices = fetch_live_prices(tuple(sorted(tickers)))
    _st_rows = []
    _st_curr_total = 0.0
    _st_stress_total = 0.0

    # Betas desde el caché de eventos (antes: una consulta a Yahoo por acción en cada clic)
    _st_events = fetch_events_data(tuple(sorted(tickers))) if _beta_adj else {}
    for _, _row in hdf.iterrows():
        _tk = _row["Ticker"]
        _sh = float(_row.get("Shares", 0))
        _px = _st_prices.get(_tk, {}).get("price", 0)
        if _px <= 0 or _sh <= 0:
            continue
        _curr_val = _sh * _px
        _beta = 1.0
        if _beta_adj:
            try:
                _beta = float(_st_events.get(_tk, {}).get("beta") or 1.0)
                _beta = max(0.1, min(_beta, 3.0))  # clamp
            except Exception:
                _beta = 1.0
        _adj_shock = _shock_pct * _beta
        _stress_val = _curr_val * (1 + _adj_shock)
        _loss       = _stress_val - _curr_val
        _st_curr_total   += _curr_val
        _st_stress_total += _stress_val
        _st_rows.append({
            "Ticker": _tk,
            "Valor actual": _curr_val,
            "Beta": round(_beta, 2),
            "Choque adj.": f"{_adj_shock:.1%}",
            "Valor estresado": _stress_val,
            "Impacto ($)": _loss,
            "Impacto (%)": _adj_shock,
        })

    if _st_rows:
        _st_total_loss = _st_stress_total - _st_curr_total
        _st_pct_loss   = _st_total_loss / _st_curr_total if _st_curr_total else 0

        # KPIs principales
        _sk1, _sk2, _sk3 = st.columns(3)
        with _sk1:
            kpi_card("Valor actual", f"${_st_curr_total:,.2f}")
        with _sk2:
            kpi_card("Valor estresado", f"${_st_stress_total:,.2f}", accent="#e2674a")
        with _sk3:
            kpi_card("Pérdida estimada", f"${_st_total_loss:,.2f}",
                     f"{_st_pct_loss:.1%}", accent="#e2674a")

        # Tabla por posición
        _st_df = pd.DataFrame(_st_rows).sort_values("Impacto ($)")
        _st_html_rows = ""
        for _, _r in _st_df.iterrows():
            _imp_clr = "#e2674a" if _r["Impacto ($)"] < 0 else "#3fbf8f"
            _st_html_rows += (
                f"<tr style='border-bottom:1px solid rgba(236,232,223,0.04);'>"
                f"<td style='padding:7px 10px;font-family:IBM Plex Mono,monospace;font-size:0.8rem;"
                f"color:#f2efe8;font-weight:600;'>{_r['Ticker']}</td>"
                f"<td style='padding:7px 10px;text-align:right;font-family:IBM Plex Mono,monospace;"
                f"font-size:0.78rem;color:#b4b0a6;'>${_r['Valor actual']:,.2f}</td>"
                f"<td style='padding:7px 10px;text-align:center;font-family:IBM Plex Mono,monospace;"
                f"font-size:0.78rem;color:#8f8b82;'>{_r['Beta']}</td>"
                f"<td style='padding:7px 10px;text-align:right;font-family:IBM Plex Mono,monospace;"
                f"font-size:0.78rem;color:{_imp_clr};font-weight:600;'>{_r['Impacto ($)']:+,.2f}</td>"
                f"<td style='padding:7px 10px;text-align:right;font-family:IBM Plex Mono,monospace;"
                f"font-size:0.78rem;color:{_imp_clr};'>{_r['Impacto (%)']:.1%}</td>"
                f"</tr>"
            )
        st.markdown(
            f"<table style='width:100%;border-collapse:collapse;'>"
            f"<thead><tr style='border-bottom:1px solid rgba(236,232,223,0.1);'>"
            f"<th style='padding:6px 10px;text-align:left;font-size:0.65rem;color:#6b6861;"
            f"text-transform:uppercase;font-family:IBM Plex Mono,monospace;'>Ticker</th>"
            f"<th style='padding:6px 10px;text-align:right;font-size:0.65rem;color:#6b6861;"
            f"text-transform:uppercase;font-family:IBM Plex Mono,monospace;'>Valor</th>"
            f"<th style='padding:6px 10px;text-align:center;font-size:0.65rem;color:#6b6861;"
            f"text-transform:uppercase;font-family:IBM Plex Mono,monospace;'>Beta</th>"
            f"<th style='padding:6px 10px;text-align:right;font-size:0.65rem;color:#6b6861;"
            f"text-transform:uppercase;font-family:IBM Plex Mono,monospace;'>Impacto $</th>"
            f"<th style='padding:6px 10px;text-align:right;font-size:0.65rem;color:#6b6861;"
            f"text-transform:uppercase;font-family:IBM Plex Mono,monospace;'>Impacto %</th>"
            f"</tr></thead><tbody>{_st_html_rows}</tbody></table>",
            unsafe_allow_html=True,
        )
    else:
        st.info("Sin posiciones para calcular el stress test.")


# ─────────────────────────────────────────────────────────────
# SIDEBAR
# ─────────────────────────────────────────────────────────────

# ─────────────────────────────────────────────────────────────
# HELPERS: Fetch rich per-stock data
# ─────────────────────────────────────────────────────────────

@st.cache_data(ttl=1800, show_spinner=False)
def fetch_stock_full(ticker: str) -> dict:
    """
    Descarga todos los datos disponibles de un ticker:
    precios 1Y, indicadores técnicos, fundamentales,
    analistas, calendario de eventos, noticias.
    """
    out = {"ticker": ticker, "ok": False}
    try:
        tk   = yf.Ticker(ticker)
        info = tk.info or {}

        # ── Identidad ────────────────────────────────────────
        out["name"]      = info.get("longName") or ticker
        out["sector"]    = info.get("sector",    "—")
        out["industry"]  = info.get("industry",  "—")
        out["country"]   = info.get("country",   "—")
        out["mktcap"]    = info.get("marketCap")
        out["employees"] = info.get("fullTimeEmployees")
        out["description"] = info.get("longBusinessSummary", "")

        # ── Precio ───────────────────────────────────────────
        out["price"]      = float(info.get("currentPrice") or info.get("regularMarketPrice") or 0)
        out["prev_close"] = float(info.get("regularMarketPreviousClose") or info.get("previousClose") or 0)
        out["open"]       = float(info.get("regularMarketOpen") or info.get("open") or 0)
        out["day_high"]   = float(info.get("dayHigh") or info.get("regularMarketDayHigh") or 0)
        out["day_low"]    = float(info.get("dayLow")  or info.get("regularMarketDayLow")  or 0)
        out["wk52_high"]  = float(info.get("fiftyTwoWeekHigh") or 0)
        out["wk52_low"]   = float(info.get("fiftyTwoWeekLow")  or 0)

        # Si Yahoo devolvió info vacío (tasa limitada, error temporal), forzar re-intento
        if out["price"] == 0 and info.get("quoteType") in ("EQUITY", "ETF", None, ""):
            raise ValueError(f"Yahoo Finance devolvió precio 0 para {ticker} — reintentando")
        out["volume"]     = info.get("regularMarketVolume") or info.get("volume") or 0
        out["avg_volume"] = info.get("averageVolume") or 1
        out["beta"]       = info.get("beta")
        out["change_1d"]  = (out["price"] - out["prev_close"]) / out["prev_close"] \
                            if out["prev_close"] > 0 else 0.0

        # ── Fundamentales ─────────────────────────────────────
        def _f(k): return round(float(v), 4) if (v := info.get(k)) is not None else None
        out["pe"]             = _f("trailingPE")
        out["forward_pe"]     = _f("forwardPE")
        out["peg"]            = _f("pegRatio")
        out["ev_ebitda"]      = _f("enterpriseToEbitda")
        out["pb"]             = _f("priceToBook")
        out["ps"]             = _f("priceToSalesTrailing12Months")
        out["roe"]            = _f("returnOnEquity")
        out["roa"]            = _f("returnOnAssets")
        out["profit_margin"]  = _f("profitMargins")
        out["op_margin"]      = _f("operatingMargins")
        out["gross_margin"]   = _f("grossMargins")
        out["rev_growth"]     = _f("revenueGrowth")
        out["earn_growth"]    = _f("earningsGrowth")
        out["earn_qgrowth"]   = _f("earningsQuarterlyGrowth")
        out["debt_equity"]    = _f("debtToEquity")
        out["current_ratio"]  = _f("currentRatio")
        out["quick_ratio"]    = _f("quickRatio")
        _dy, _ = _dividend_info(info)
        out["dividend_yield"] = round(_dy, 4) if _dy > 0 else None
        out["payout_ratio"]   = _f("payoutRatio")
        out["ebitda"]         = info.get("ebitda")
        out["revenue"]        = info.get("totalRevenue")
        out["fcf"]            = info.get("freeCashflow")
        out["cash"]           = info.get("totalCash")
        out["total_debt"]     = info.get("totalDebt")
        out["eps_trailing"]   = _f("trailingEps")
        out["eps_forward"]    = _f("forwardEps")
        out["next_earn_date"] = None
        out["ex_div_date"]    = None

        # ── Calendario ─────────────────────────────────────────
        try:
            cal = tk.calendar
            if isinstance(cal, dict):
                ed = cal.get("Earnings Date")
                if ed:
                    out["next_earn_date"] = str(ed[0] if isinstance(ed, list) else ed)
                dd = cal.get("Ex-Dividend Date")
                if dd:
                    out["ex_div_date"] = str(dd)
            elif isinstance(cal, pd.DataFrame) and not cal.empty:
                for row_lbl in ["Earnings Date", "Earnings High", "Earnings Low"]:
                    if row_lbl in cal.index:
                        out["next_earn_date"] = str(cal.loc[row_lbl].iloc[0])
                        break
        except Exception:
            pass

        # ── Analistas ────────────────────────────────────────
        out["analyst_key"]  = info.get("recommendationKey", "—")
        out["n_analysts"]   = int(info.get("numberOfAnalystOpinions") or 0)
        out["target_mean"]  = _f("targetMeanPrice")
        out["target_high"]  = _f("targetHighPrice")
        out["target_low"]   = _f("targetLowPrice")
        out["upside"]       = (out["target_mean"] - out["price"]) / out["price"] \
                              if out["target_mean"] and out["price"] > 0 else None
        out["buy"]  = 0
        out["hold"] = 0
        out["sell"] = 0
        try:
            rec = tk.recommendations
            if rec is not None and not rec.empty:
                last = rec.tail(3)
                for col in last.columns:
                    cl = col.lower()
                    if   "strong buy" in cl or "strongbuy" in cl: out["buy"]  += int(last[col].sum())
                    elif "buy"        in cl:                       out["buy"]  += int(last[col].sum())
                    elif "hold" in cl or "neutral" in cl:          out["hold"] += int(last[col].sum())
                    elif "sell" in cl or "underperform" in cl:     out["sell"] += int(last[col].sum())
        except Exception:
            pass

        # ── Noticias ──────────────────────────────────────────
        try:
            out["news"] = _parse_news(tk.news or [], 8)
        except Exception:
            out["news"] = []

        # ── Historial 1 año + indicadores técnicos ────────────
        hist = tk.history(period="1y", auto_adjust=True)
        out["hist"] = hist
        out["hist_ok"] = not hist.empty
        _add_technicals(out, hist)

        out["ok"] = True
    except Exception as e:
        out["error"] = str(e)
        # Re-raise para que @st.cache_data NO guarde el fallo en caché —
        # así el próximo intento del usuario vuelve a llamar a Yahoo Finance
        raise RuntimeError(str(e)) from e

    return out


def _parse_news(news_raw: list, limit: int) -> list[dict]:
    """Noticias de yfinance en formato nuevo ({"content": {...}}) o el anterior."""
    out = []
    for n in news_raw:
        c = n.get("content") or n
        title = c.get("title", "")
        if not title:
            continue
        provider = (c.get("provider") or {}).get("displayName", "") or c.get("publisher", "")
        url      = (c.get("canonicalUrl") or {}).get("url", "") or c.get("link", "")
        ts       = n.get("providerPublishTime", 0)
        if c.get("pubDate"):
            try:
                ts = int(pd.Timestamp(c["pubDate"]).timestamp())
            except Exception:
                pass
        out.append({"title": title, "publisher": provider, "link": url, "age": _news_age(ts)})
        if len(out) >= limit:
            break
    return out


def _add_technicals(out: dict, hist: pd.DataFrame) -> None:
    """SMA, RSI, MACD, Bollinger, volumen relativo, retornos y drawdown (desde el histórico)."""
    if hist.empty or len(hist) < 20:
        return
    close = hist["Close"]
    vol_s = hist["Volume"]

    out["sma20"]  = close.rolling(20).mean().iloc[-1]
    out["sma50"]  = close.rolling(50).mean().iloc[-1] if len(close) >= 50 else None
    out["sma200"] = close.rolling(200).mean().iloc[-1] if len(close) >= 200 else None

    delta = close.diff()
    gain  = delta.clip(lower=0).rolling(14).mean()
    loss  = (-delta.clip(upper=0)).rolling(14).mean()
    rs    = gain / loss.replace(0, np.nan)
    out["rsi"] = float((100 - 100/(1+rs)).iloc[-1])

    ema12 = close.ewm(span=12).mean()
    ema26 = close.ewm(span=26).mean()
    macd_line   = ema12 - ema26
    signal_line = macd_line.ewm(span=9).mean()
    out["macd"]        = float(macd_line.iloc[-1])
    out["macd_signal"] = float(signal_line.iloc[-1])
    out["macd_hist"]   = float((macd_line - signal_line).iloc[-1])

    sma20_s = close.rolling(20).mean()
    std20   = close.rolling(20).std()
    out["bb_upper"] = float((sma20_s + 2*std20).iloc[-1])
    out["bb_lower"] = float((sma20_s - 2*std20).iloc[-1])
    out["bb_pct"]   = float(
        (close.iloc[-1] - (sma20_s - 2*std20).iloc[-1]) / (4*std20.iloc[-1])
    ) if std20.iloc[-1] > 0 else 0.5

    vmean = vol_s.rolling(20).mean().iloc[-1]
    out["vol_ratio"] = float(vol_s.iloc[-1] / vmean) if vmean > 0 else 1.0

    p = close
    out["ret_1w"]  = float(p.iloc[-1]/p.iloc[-5]-1)   if len(p)>=5   else None
    out["ret_1m"]  = float(p.iloc[-1]/p.iloc[-21]-1)  if len(p)>=21  else None
    out["ret_3m"]  = float(p.iloc[-1]/p.iloc[-63]-1)  if len(p)>=63  else None
    out["ret_6m"]  = float(p.iloc[-1]/p.iloc[-126]-1) if len(p)>=126 else None
    out["ret_1y"]  = float(p.iloc[-1]/p.iloc[0]-1)

    cum_max = p.cummax()
    out["max_dd"] = float(((p - cum_max) / cum_max).min())

    wh, wl = out.get("wk52_high") or 0, out.get("wk52_low") or 0
    out["from_ath"] = float(p.iloc[-1]/wh - 1) if wh > 0 else 0
    out["from_atl"] = float(p.iloc[-1]/wl - 1) if wl > 0 else 0


_STOCK_TEXT_FIELDS = ("sector", "industry", "country", "description", "analyst_key")
_STOCK_NUM_FIELDS = (
    "mktcap", "employees", "beta", "pe", "forward_pe", "peg", "ev_ebitda", "pb", "ps",
    "roe", "roa", "profit_margin", "op_margin", "gross_margin", "rev_growth", "earn_growth",
    "earn_qgrowth", "debt_equity", "current_ratio", "quick_ratio", "dividend_yield",
    "ebitda", "revenue", "fcf", "cash", "total_debt", "eps_trailing", "eps_forward",
    "next_earn_date", "ex_div_date", "target_mean", "target_high", "target_low", "upside",
)


@st.cache_data(ttl=120, show_spinner=False)
def fetch_stock_basic(ticker: str) -> dict:
    """
    Respaldo cuando Yahoo no entrega `info` (límite de peticiones): precio, 52 semanas
    y técnicos salen del histórico, que casi siempre sí responde. Sin fundamentales.
    """
    tk   = yf.Ticker(ticker)
    hist = tk.history(period="1y", auto_adjust=True)
    if hist.empty:
        raise RuntimeError(f"Yahoo Finance no devolvió historial para {ticker}")
    out = {"ticker": ticker, "name": ticker, "degraded": True,
           **{k: "—" for k in _STOCK_TEXT_FIELDS},
           **{k: None for k in _STOCK_NUM_FIELDS},
           "n_analysts": 0, "buy": 0, "hold": 0, "sell": 0, "news": []}
    close = hist["Close"]
    out["price"]      = float(close.iloc[-1])
    out["prev_close"] = float(close.iloc[-2]) if len(close) > 1 else out["price"]
    out["change_1d"]  = out["price"] / out["prev_close"] - 1 if out["prev_close"] > 0 else 0.0
    out["open"]       = float(hist["Open"].iloc[-1])
    out["day_high"]   = float(hist["High"].iloc[-1])
    out["day_low"]    = float(hist["Low"].iloc[-1])
    out["wk52_high"]  = float(hist["High"].max())
    out["wk52_low"]   = float(hist["Low"].min())
    out["volume"]     = float(hist["Volume"].iloc[-1])
    out["avg_volume"] = float(hist["Volume"].tail(60).mean() or 1)
    try:
        out["news"] = _parse_news(tk.news or [], 8)
    except Exception:
        pass
    out["hist"], out["hist_ok"] = hist, True
    _add_technicals(out, hist)
    out["ok"] = True
    return out


def _tech_label(rsi, sma50, sma200, macd_hist, bb_pct):
    """Genera un resumen textual de la situación técnica."""
    signals = []
    if rsi is not None:
        if   rsi < 30: signals.append("RSI en sobreventa (oportunidad potencial)")
        elif rsi > 70: signals.append("RSI en sobrecompra (precaución)")
        elif rsi > 55: signals.append("RSI con momentum positivo")
        else:          signals.append("RSI en territorio neutral/bajista")

    price = 0  # placeholder; real comparison done in main
    if sma50 is not None:
        signals.append("cotiza por encima de SMA50 (tendencia alcista corto plazo)" if True
                       else "cotiza bajo SMA50 (tendencia bajista corto plazo)")

    if sma200 is not None:
        signals.append("sobre SMA200 (tendencia alcista largo plazo)")

    if macd_hist is not None:
        if   macd_hist > 0: signals.append("MACD positivo (impulso alcista)")
        else:                signals.append("MACD negativo (impulso bajista)")

    if bb_pct is not None:
        if   bb_pct > 0.8: signals.append("cerca del techo de Bandas de Bollinger")
        elif bb_pct < 0.2: signals.append("cerca del suelo de Bandas de Bollinger")

    return signals


def _build_ai_prompt(d: dict, avg_cost: float, shares: float) -> str:
    """Construye el prompt para el análisis narrativo de IA."""
    pos_val  = d["price"] * shares
    pl_pct   = (d["price"] - avg_cost) / avg_cost if avg_cost > 0 else 0
    pl_usd   = (d["price"] - avg_cost) * shares

    def pct(v): return f"{v:.1%}" if v is not None else "N/D"
    def num(v, fmt=".1f"): return f"{v:{fmt}}" if v is not None else "N/D"
    def big(v):
        if v is None: return "N/D"
        if abs(v)>=1e12: return f"${v/1e12:.1f}T"
        if abs(v)>=1e9:  return f"${v/1e9:.1f}B"
        if abs(v)>=1e6:  return f"${v/1e6:.1f}M"
        return f"${v:,.0f}"

    total_an = d["buy"] + d["hold"] + d["sell"]
    an_str   = f"{d['buy']} compra / {d['hold']} mantener / {d['sell']} vender" \
               if total_an > 0 else "sin datos"

    news_titles = "\n".join(f"- {n['title']} ({n['publisher']}, {n['age']})"
                            for n in d.get("news", [])[:5])

    return f"""Eres un analista financiero experto. Analiza la siguiente acción de forma EXTENSA y ÚTIL para un inversor individual en México. Responde EN ESPAÑOL en 4 secciones bien definidas:

## 1. SITUACIÓN TÉCNICA
## 2. SALUD FUNDAMENTAL DEL NEGOCIO
## 3. CATALIZADORES Y RIESGOS CLAVE
## 4. CONTEXTO PARA LA DECISIÓN DE INVERSIÓN

Sé específico, usa los datos proporcionados y da perspectivas accionables. NO repitas los datos crudos, interprétalos.

=== DATOS DE LA POSICIÓN ===
Empresa: {d['name']} ({d['ticker']})
Sector: {d['sector']} | Industria: {d['industry']}
Descripción: {d.get('description','')[:400]}

=== POSICIÓN DEL INVERSOR ===
Acciones: {shares:.4f} | Costo promedio: ${avg_cost:.2f}
Precio actual: ${d['price']:.2f} | P&L: ${pl_usd:+.2f} ({pl_pct:+.1%})
Valor de posición: ${pos_val:,.2f}

=== TÉCNICO ===
Precio: ${d['price']:.2f} | Cambio hoy: {pct(d['change_1d'])}
SMA 20: ${num(d.get('sma20'))} | SMA 50: ${num(d.get('sma50'))} | SMA 200: ${num(d.get('sma200'))}
RSI(14): {num(d.get('rsi'))} | MACD hist: {num(d.get('macd_hist'),'.3f')}
Bollinger %B: {num(d.get('bb_pct'),'.2f')} | Vol relativo: {num(d.get('vol_ratio'),'.2f')}x
Retornos: 1S={pct(d.get('ret_1w'))} | 1M={pct(d.get('ret_1m'))} | 3M={pct(d.get('ret_3m'))} | 6M={pct(d.get('ret_6m'))} | 1A={pct(d.get('ret_1y'))}
Max Drawdown 1A: {pct(d.get('max_dd'))} | Desde máx 52S: {pct(d.get('from_ath'))}
Beta: {num(d.get('beta'),'.2f')}

=== FUNDAMENTAL ===
Market Cap: {big(d.get('mktcap'))} | EBITDA: {big(d.get('ebitda'))} | Revenue: {big(d.get('revenue'))} | FCF: {big(d.get('fcf'))}
P/E trailing: {num(d.get('pe'))} | P/E forward: {num(d.get('forward_pe'))} | PEG: {num(d.get('peg'))} | EV/EBITDA: {num(d.get('ev_ebitda'))}
ROE: {pct(d.get('roe'))} | ROA: {pct(d.get('roa'))} | Margen neto: {pct(d.get('profit_margin'))} | Margen op: {pct(d.get('op_margin'))}
Crec. ingresos: {pct(d.get('rev_growth'))} | Crec. ganancias: {pct(d.get('earn_growth'))} | Crec. ganancias QoQ: {pct(d.get('earn_qgrowth'))}
Deuda/Capital: {num(d.get('debt_equity'))} | Current Ratio: {num(d.get('current_ratio'))} | EPS trailing: ${num(d.get('eps_trailing'))} | EPS forward: ${num(d.get('eps_forward'))}
Dividendo: {pct(d.get('dividend_yield'))} | Deuda total: {big(d.get('total_debt'))} | Cash: {big(d.get('cash'))}

=== CONSENSO ANALISTAS ===
Recomendación: {d.get('analyst_key','—').upper()} | {d['n_analysts']} analistas
Distribución: {an_str}
Precio objetivo: media=${num(d.get('target_mean'))} | alto=${num(d.get('target_high'))} | bajo=${num(d.get('target_low'))}
Upside vs precio actual: {pct(d.get('upside'))}
Próximo reporte de earnings: {d.get('next_earn_date','No disponible')}

=== NOTICIAS RECIENTES ===
{news_titles if news_titles else "Sin noticias disponibles"}
"""


def _call_claude(prompt: str, max_tokens: int = 4000, system: str = "") -> str:
    """
    Llama al API de Claude con la key configurada en sidebar.
    Retorna el texto de la respuesta o un mensaje de error claro.
    """
    # Siempre leer Secrets primero (fuente más fresca y segura),
    # con fallback a session_state (entrada del sidebar en local)
    api_key = (_load_anthropic_key() or st.session_state.get("anthropic_api_key", "")).strip()

    if not api_key:
        return (
            "⚠️ **Sin API Key configurada.**\n\n"
            "Para usar el análisis con IA, pega tu Anthropic API Key "
            "en el campo del sidebar (empieza con `sk-ant-...`).\n"
            "Puedes obtenerla gratis en **console.anthropic.com**."
        )

    headers = {
        "Content-Type":    "application/json",
        "x-api-key":       api_key,
        "anthropic-version": "2023-06-01",
    }
    body = {
        "model":      "claude-sonnet-4-6",
        "max_tokens": max_tokens,
        "messages":   [{"role": "user", "content": prompt}],
    }
    if system:
        body["system"] = system

    try:
        resp = __import__("requests").post(
            "https://api.anthropic.com/v1/messages",
            headers=headers, json=body, timeout=300,
        )
        if resp.status_code != 200:
            err = resp.json().get("error", {})
            return (f"❌ Error de API ({resp.status_code}): "
                    f"{err.get('message', resp.text[:300])}")
        data  = resp.json()
        texts = [b["text"] for b in data.get("content", []) if b.get("type") == "text"]
        out = "\n\n".join(texts) if texts else "Sin respuesta del modelo."
        if data.get("stop_reason") == "max_tokens":
            # Nunca cortar en silencio: avisar que la respuesta llegó al límite
            out += ("\n\n---\n⚠️ *La respuesta alcanzó el límite de longitud y quedó "
                    "incompleta. Presiona Regenerar para intentarlo de nuevo.*")
        return out
    except Exception as e:
        return f"❌ Error de conexión: {e}"


def _get_ai_analysis(prompt: str, ticker: str) -> str:
    """Análisis narrativo de acción individual."""
    # 2,000 tokens cortaban el análisis a la mitad (el prompt pide 4 secciones extensas)
    return _call_claude(prompt, max_tokens=12000)


# ─────────────────────────────────────────────────────────────
# TAB: Análisis por Acción
# ─────────────────────────────────────────────────────────────

def tab_stock_deep_dive() -> None:
    hdf = holdings_df()
    if hdf.empty:
        st.info("📂  Agrega posiciones en **Portfolio Editor** primero.")
        return

    tickers = hdf["Ticker"].unique().tolist()

    # ── Selector ──────────────────────────────────────────────
    section("ANÁLISIS PROFUNDO POR ACCIÓN")
    col_sel, col_run, col_clr = st.columns([2, 1, 1])
    with col_sel:
        if st.session_state.get("deepdive_ticker") not in tickers:
            st.session_state.pop("deepdive_ticker", None)
        selected = st.selectbox(
            "Selecciona la acción a analizar:",
            tickers,
            key="deepdive_ticker",
        )
    with col_run:
        st.markdown("<br>", unsafe_allow_html=True)
        run_btn = st.button("🔬 Analizar", type="primary",
                            width="stretch", key="deepdive_run")
    with col_clr:
        st.markdown("<br>", unsafe_allow_html=True)
        clear_btn = st.button("↻ Refrescar", width="stretch", key="deepdive_clear",
                              help="Limpia el caché y descarga datos frescos de Yahoo Finance")

    st.divider()

    # ── Cargar datos ──────────────────────────────────────────
    cache_key = f"deepdive_{selected}"
    if clear_btn:
        # Limpiar caché completo de fetch_stock_full y session_state de este ticker
        fetch_stock_full.clear()
        st.session_state.pop(cache_key, None)
        st.rerun()

    if run_btn or cache_key not in st.session_state:
        if run_btn:
            # Al hacer clic en Analizar, forzar datos frescos borrando el caché
            fetch_stock_full.clear()
            st.session_state.pop(cache_key, None)
        with st.spinner(f"Recopilando todos los datos de {selected}…"):
            try:
                d = fetch_stock_full(selected)
                st.session_state[cache_key] = d
            except Exception as e:
                # Yahoo no dio fundamentales: mostrar al menos precio y técnicos
                # (sin guardarlo en session_state, para reintentar los completos)
                try:
                    d = fetch_stock_basic(selected)
                except Exception as e2:
                    st.error(f"No se pudieron obtener datos de {selected}: {e2}. "
                             f"Espera unos minutos y presiona **🔬 Analizar** de nuevo.")
                    return
    else:
        d = st.session_state[cache_key]

    if d.get("degraded"):
        st.warning(
            f"⚠️ Yahoo Finance no entregó los fundamentales ni la opinión de analistas de "
            f"**{selected}** en este momento (suele pasar cuando limita las peticiones). "
            f"Se muestran precio y técnicos calculados del historial. "
            f"Presiona **🔬 Analizar** en unos minutos para reintentar."
        )

    if not d or not d.get("ok"):
        st.error(f"No se pudieron obtener datos: {d.get('error','desconocido') if d else 'sin datos'}")
        return

    # Datos de la posición del usuario
    pos_row  = hdf[hdf["Ticker"] == selected]
    shares   = float(pos_row["Shares"].iloc[0])  if not pos_row.empty else 0.0
    avg_cost = float(pos_row["AvgCost"].iloc[0]) if not pos_row.empty else 0.0
    pl_usd   = (d["price"] - avg_cost) * shares
    pl_pct   = (d["price"] - avg_cost) / avg_cost if avg_cost > 0 else 0.0
    pos_val  = d["price"] * shares
    chg_color = "#3fbf8f" if d["change_1d"] >= 0 else "#e2674a"
    pl_color  = "#3fbf8f" if pl_pct >= 0 else "#e2674a"

    # ══════════════════════════════════════════════════════════
    # HEADER: nombre, precio, posición
    # ══════════════════════════════════════════════════════════
    st.markdown(f"""
    <div style="background:linear-gradient(135deg,rgba(111,155,216,0.08),rgba(63,191,143,0.06));
                border:1px solid rgba(236,232,223,0.08); border-radius:20px;
                padding:24px 28px; margin-bottom:20px;">
      <div style="display:flex; justify-content:space-between; align-items:flex-start; flex-wrap:wrap; gap:16px;">
        <div>
          <div style="font-size:2.2rem; font-weight:800; color:#f2efe8;
                      font-family:'IBM Plex Mono',monospace; letter-spacing:-1px;">
            {selected}
          </div>
          <div style="font-size:1rem; color:#b4b0a6; margin-top:2px;">{d['name']}</div>
          <div style="font-size:0.8rem; color:#8f8b82; margin-top:4px;">
            {d['sector']} · {d['industry']} · {d.get('country','—')}
          </div>
        </div>
        <div style="text-align:right;">
          <div style="font-size:2.5rem; font-weight:800; color:#f2efe8;
                      font-family:'IBM Plex Mono',monospace;">${d['price']:,.2f}</div>
          <div style="font-size:1rem; color:{chg_color}; font-family:'IBM Plex Mono',monospace;">
            {'▲' if d['change_1d']>=0 else '▼'} {abs(d['change_1d']):.2%} {price_day_label().lower()}
          </div>
        </div>
      </div>
    </div>
    """, unsafe_allow_html=True)

    # ── KPIs de posición ──────────────────────────────────────
    section("TU POSICIÓN")
    pc1, pc2, pc3, pc4, pc5, pc6 = st.columns(6)
    with pc1: kpi_card("Acciones",    f"{shares:.4f}")
    with pc2: kpi_card("Costo Prom.", f"${avg_cost:.2f}")
    with pc3: kpi_card("Valor",       f"${pos_val:,.2f}")
    with pc4: kpi_card("P&L ($)",     f"${pl_usd:+,.2f}", accent=pl_color)
    with pc5: kpi_card("P&L (%)",     f"{pl_pct:+.2%}",   accent=pl_color)
    with pc6:
        up = d.get("upside")
        kpi_card("Upside Analistas",
                 f"{up:+.1%}" if up is not None else "—",
                 accent="#3fbf8f" if up and up>0 else "#e2674a")

    st.markdown("<br>", unsafe_allow_html=True)

    # ══════════════════════════════════════════════════════════
    # GRÁFICA TÉCNICA COMPLETA (candlestick + vol + SMA + BB)
    # ══════════════════════════════════════════════════════════
    section("GRÁFICA TÉCNICA (1 AÑO)")
    if d.get("hist_ok"):
        hist = d["hist"]
        close = hist["Close"]
        period_btn = st.radio("Período:", ["1M","3M","6M","1A"],
                              horizontal=True, key="dd_period")
        period_map = {"1M":21,"3M":63,"6M":126,"1A":len(hist)}
        n_bars = min(period_map[period_btn], len(hist))
        h = hist.iloc[-n_bars:].copy()
        cl = close.iloc[-n_bars:]

        # Indicadores
        sma20  = cl.rolling(20).mean()
        sma50  = cl.rolling(50).mean()
        bb_mid = cl.rolling(20).mean()
        bb_std = cl.rolling(20).std()
        bb_up  = bb_mid + 2*bb_std
        bb_lo  = bb_mid - 2*bb_std

        from plotly.subplots import make_subplots
        fig = make_subplots(
            rows=3, cols=1,
            shared_xaxes=True,
            row_heights=[0.55, 0.22, 0.23],
            vertical_spacing=0.03,
        )

        # Candlestick
        fig.add_trace(go.Candlestick(
            x=h.index, open=h["Open"], high=h["High"],
            low=h["Low"], close=h["Close"],
            name="Precio",
            increasing_line_color="#3fbf8f",
            decreasing_line_color="#e2674a",
            increasing_fillcolor="rgba(63,191,143,0.6)",
            decreasing_fillcolor="rgba(226,103,74,0.6)",
        ), row=1, col=1)

        # Bollinger Bands
        fig.add_trace(go.Scatter(x=h.index, y=bb_up.reindex(h.index),
                                  line=dict(color="rgba(227,178,60,0.4)", width=1, dash="dot"),
                                  name="BB Upper", showlegend=False), row=1, col=1)
        fig.add_trace(go.Scatter(x=h.index, y=bb_lo.reindex(h.index),
                                  fill="tonexty", fillcolor="rgba(227,178,60,0.04)",
                                  line=dict(color="rgba(227,178,60,0.4)", width=1, dash="dot"),
                                  name="Bollinger Bands"), row=1, col=1)

        # SMA lines
        if len(cl) >= 20:
            fig.add_trace(go.Scatter(x=h.index, y=sma20.reindex(h.index),
                                      line=dict(color="#6f9bd8", width=1.5),
                                      name="SMA 20"), row=1, col=1)
        if len(cl) >= 50:
            fig.add_trace(go.Scatter(x=h.index, y=sma50.reindex(h.index),
                                      line=dict(color="#b59cf0", width=1.5),
                                      name="SMA 50"), row=1, col=1)

        # Costo promedio: la línea solo si cae cerca del rango visible; si no,
        # aplastaría las velas contra un extremo de la gráfica
        if avg_cost > 0:
            _lo, _hi = float(h["Low"].min()), float(h["High"].max())
            if _lo * 0.85 <= avg_cost <= _hi * 1.15:
                fig.add_hline(y=avg_cost, line_dash="dash",
                              line_color="rgba(227,178,60,0.8)",
                              annotation_text=f"Tu costo ${avg_cost:.2f}",
                              annotation_position="top left", row=1, col=1)
            else:
                fig.add_annotation(
                    x=0.01, y=0.98, xref="x domain", yref="y domain", showarrow=False,
                    xanchor="left", yanchor="top",
                    text=f"Tu costo ${avg_cost:.2f} ({'abajo' if avg_cost < _lo else 'arriba'} del rango)",
                    font=dict(size=10, color="#e3b23c", family="IBM Plex Mono"),
                    bgcolor="rgba(0,0,0,0.6)", row=1, col=1)

        # RSI
        delta_r = cl.diff()
        gain_r  = delta_r.clip(lower=0).rolling(14).mean()
        loss_r  = (-delta_r.clip(upper=0)).rolling(14).mean()
        rsi_s   = 100 - 100/(1 + gain_r/loss_r.replace(0,np.nan))

        fig.add_trace(go.Scatter(x=h.index, y=rsi_s.reindex(h.index),
                                  line=dict(color="#e8964a", width=2),
                                  name="RSI(14)"), row=2, col=1)
        fig.add_hline(y=70, line_color="rgba(226,103,74,0.4)",
                      line_dash="dot", row=2, col=1)
        fig.add_hline(y=30, line_color="rgba(63,191,143,0.4)",
                      line_dash="dot", row=2, col=1)

        # MACD
        ema12_s  = cl.ewm(span=12).mean()
        ema26_s  = cl.ewm(span=26).mean()
        macd_s   = ema12_s - ema26_s
        signal_s = macd_s.ewm(span=9).mean()
        hist_s   = macd_s - signal_s

        colors_macd = ["#3fbf8f" if v >= 0 else "#e2674a"
                       for v in hist_s.reindex(h.index).fillna(0)]
        fig.add_trace(go.Bar(x=h.index, y=hist_s.reindex(h.index),
                             marker_color=colors_macd, name="MACD Hist",
                             showlegend=False), row=3, col=1)
        fig.add_trace(go.Scatter(x=h.index, y=macd_s.reindex(h.index),
                                  line=dict(color="#6f9bd8", width=1.5),
                                  name="MACD"), row=3, col=1)
        fig.add_trace(go.Scatter(x=h.index, y=signal_s.reindex(h.index),
                                  line=dict(color="#e2674a", width=1.5),
                                  name="Signal"), row=3, col=1)

        # Build layout without any keys we override, then merge overrides
        _base = {k: v for k, v in PLOTLY_LAYOUT.items()
                 if k not in ("xaxis", "yaxis", "legend")}
        fig.update_layout(
            **_base,
            height=620,
            xaxis_rangeslider_visible=False,
            yaxis=dict(gridcolor="rgba(236,232,223,0.04)", side="right"),
            yaxis2=dict(title="RSI",  gridcolor="rgba(236,232,223,0.04)",
                        range=[0, 100], side="right"),
            yaxis3=dict(title="MACD", gridcolor="rgba(236,232,223,0.04)", side="right"),
            legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="left", x=0),
        )
        st.plotly_chart(fig, width="stretch", config=PLOTLY_CONFIG)

    st.markdown("<br>", unsafe_allow_html=True)

    # ══════════════════════════════════════════════════════════
    # MÉTRICAS TÉCNICAS + FUNDAMENTALES + ANALISTAS
    # ══════════════════════════════════════════════════════════
    col_tech, col_fund, col_an = st.columns(3)

    with col_tech:
        section("TÉCNICO")
        price = d["price"]
        def _bar(label, val, lo, hi, fmt=".1f", good_high=True):
            if val is None: return
            norm = (val - lo) / (hi - lo) if hi != lo else 0.5
            norm = max(0, min(1, norm))
            c = "#3fbf8f" if (norm > 0.6) == good_high else "#e2674a"
            if 0.4 <= norm <= 0.6: c = "#e3b23c"
            st.markdown(
                f"<div style='margin-bottom:10px;'>"
                f"<div style='display:flex; justify-content:space-between; font-size:0.78rem;'>"
                f"<span style='color:#b4b0a6'>{label}</span>"
                f"<span style='color:#f2efe8; font-family:var(--mono)'>{val:{fmt}}</span></div>"
                f"<div style='background:rgba(236,232,223,0.05); border-radius:4px; height:6px; margin-top:3px;'>"
                f"<div style='width:{norm*100:.0f}%; background:{c}; height:6px; border-radius:4px;'></div></div>"
                f"</div>", unsafe_allow_html=True)

        _bar("RSI (14)",  d.get("rsi"), 0, 100, ".1f",  good_high=False)
        _bar("Vol relativo", d.get("vol_ratio"), 0, 3, ".2f", good_high=True)
        _bar("BB %B",     d.get("bb_pct"), 0, 1, ".2f", good_high=False)

        st.markdown(f"""
        <div style='font-family:var(--mono); font-size:0.82rem; line-height:2.0;'>
        <span style='color:#8f8b82'>SMA 20</span>&emsp;
        <span style='color:{"#3fbf8f" if d.get("sma20") and price>d.get("sma20",0) else "#e2674a"}'>
        ${d.get("sma20",0):.2f} {"▲" if d.get("sma20") and price>d.get("sma20",0) else "▼"}</span><br>
        <span style='color:#8f8b82'>SMA 50</span>&emsp;
        <span style='color:{"#3fbf8f" if d.get("sma50") and price>d.get("sma50",0) else "#e2674a"}'>
        ${d.get("sma50",0) or 0:.2f} {"▲" if d.get("sma50") and price>d.get("sma50",0) else "▼"}</span><br>
        <span style='color:#8f8b82'>SMA 200</span>&emsp;
        <span style='color:{"#3fbf8f" if d.get("sma200") and price>d.get("sma200",0) else "#e2674a"}'>
        ${d.get("sma200",0) or 0:.2f} {"▲" if d.get("sma200") and price>d.get("sma200",0) else "▼"}</span><br>
        <span style='color:#8f8b82'>MACD hist</span>&emsp;
        <span style='color:{"#3fbf8f" if (d.get("macd_hist") or 0)>0 else "#e2674a"}'>
        {d.get("macd_hist",0) or 0:+.3f}</span><br>
        <span style='color:#8f8b82'>52S Máx</span>&emsp;
        <span style='color:#f2efe8'>${d.get("wk52_high",0):.2f}
        ({d.get("from_ath",0)*100:+.1f}%)</span><br>
        <span style='color:#8f8b82'>52S Mín</span>&emsp;
        <span style='color:#f2efe8'>${d.get("wk52_low",0):.2f}
        ({d.get("from_atl",0)*100:+.1f}%)</span><br>
        <span style='color:#8f8b82'>Beta</span>&emsp;
        <span style='color:#f2efe8'>{d.get("beta") or "N/D"}</span>
        </div>
        """, unsafe_allow_html=True)

        st.markdown("<br><b style='color:#b4b0a6; font-size:0.78rem;'>RETORNOS</b>", unsafe_allow_html=True)
        for label, key in [("1 Semana","ret_1w"),("1 Mes","ret_1m"),
                            ("3 Meses","ret_3m"),("6 Meses","ret_6m"),("1 Año","ret_1y")]:
            v = d.get(key)
            if v is not None:
                c = "#3fbf8f" if v >= 0 else "#e2674a"
                st.markdown(
                    f"<span style='font-family:var(--mono);font-size:0.82rem;"
                    f"color:#8f8b82'>{label}</span>&emsp;"
                    f"<span style='color:{c};font-weight:700;font-family:var(--mono)'>"
                    f"{v:+.2%}</span><br>", unsafe_allow_html=True)

    with col_fund:
        section("FUNDAMENTAL")
        def _row(label, val, fmt=".2f", is_pct=False, good_high=True):
            if val is None: return
            c = "#b4b0a6"
            try:
                if is_pct:
                    c = "#3fbf8f" if (val > 0) == good_high else "#e2674a"
                    disp = f"{val:.1%}"
                else:
                    disp = f"{val:{fmt}}"
            except Exception:
                disp = str(val)
            st.markdown(
                f"<div style='display:flex;justify-content:space-between;"
                f"font-size:0.82rem;margin-bottom:6px;border-bottom:1px solid "
                f"rgba(236,232,223,0.04);padding-bottom:6px;'>"
                f"<span style='color:#8f8b82'>{label}</span>"
                f"<span style='color:{c};font-family:var(--mono);font-weight:600'>{disp}</span>"
                f"</div>", unsafe_allow_html=True)

        def _big_row(label, val):
            disp = _fmt_big(val) if val else "—"
            _row(label, 1, fmt="", is_pct=False)  # dummy to trigger
            st.markdown(
                f"<div style='display:flex;justify-content:space-between;"
                f"font-size:0.82rem;margin-bottom:6px;border-bottom:1px solid "
                f"rgba(236,232,223,0.04);padding-bottom:6px;'>"
                f"<span style='color:#8f8b82'>{label}</span>"
                f"<span style='color:#f2efe8;font-family:var(--mono)'>{disp}</span>"
                f"</div>", unsafe_allow_html=True)

        st.markdown("<span style='color:#8f8b82;font-size:0.72rem;'>VALUACIÓN</span>", unsafe_allow_html=True)
        _row("P/E trailing",  d.get("pe"),         ".1f")
        _row("P/E forward",   d.get("forward_pe"), ".1f")
        _row("PEG",           d.get("peg"),         ".2f")
        _row("EV/EBITDA",     d.get("ev_ebitda"),  ".1f")
        _row("P/Book",        d.get("pb"),          ".2f")
        _row("P/Sales",       d.get("ps"),          ".2f")
        st.markdown("<br><span style='color:#8f8b82;font-size:0.72rem;'>RENTABILIDAD</span>", unsafe_allow_html=True)
        _row("ROE",           d.get("roe"),          ".1%", True, True)
        _row("ROA",           d.get("roa"),          ".1%", True, True)
        _row("Margen Bruto",  d.get("gross_margin"), ".1%", True, True)
        _row("Margen Neto",   d.get("profit_margin"),".1%", True, True)
        _row("Margen Op.",    d.get("op_margin"),    ".1%", True, True)
        st.markdown("<br><span style='color:#8f8b82;font-size:0.72rem;'>CRECIMIENTO</span>", unsafe_allow_html=True)
        _row("Crec. Ingresos",  d.get("rev_growth"),   ".1%", True, True)
        _row("Crec. Ganancias", d.get("earn_growth"),  ".1%", True, True)
        _row("Crec. Gan. QoQ",  d.get("earn_qgrowth"), ".1%", True, True)
        st.markdown("<br><span style='color:#8f8b82;font-size:0.72rem;'>SALUD FINANCIERA</span>", unsafe_allow_html=True)
        _row("Deuda/Capital",   d.get("debt_equity"),   ".1f")
        _row("Current Ratio",   d.get("current_ratio"), ".2f")
        _row("Quick Ratio",     d.get("quick_ratio"),   ".2f")
        _row("Dividendo",       d.get("dividend_yield"),".2%", True, True)
        st.markdown("<br><span style='color:#8f8b82;font-size:0.72rem;'>TAMAÑO</span>", unsafe_allow_html=True)
        for lbl, v in [("Market Cap",d.get("mktcap")),("EBITDA",d.get("ebitda")),
                       ("Revenue",d.get("revenue")),("FCF",d.get("fcf")),
                       ("Cash",d.get("cash")),("Deuda Total",d.get("total_debt"))]:
            if v:
                st.markdown(
                    f"<div style='display:flex;justify-content:space-between;"
                    f"font-size:0.82rem;margin-bottom:6px;border-bottom:1px solid "
                    f"rgba(236,232,223,0.04);padding-bottom:6px;'>"
                    f"<span style='color:#8f8b82'>{lbl}</span>"
                    f"<span style='color:#f2efe8;font-family:var(--mono)'>{_fmt_big(v)}</span>"
                    f"</div>", unsafe_allow_html=True)

    with col_an:
        section("ANALISTAS & EVENTOS")
        emoji_k, label_k, color_k = _analyst_badge(d.get("analyst_key",""))
        st.markdown(f"""
        <div style='background:rgba(236,232,223,0.04); border-radius:10px;
                    padding:16px; margin-bottom:16px; text-align:center;'>
          <div style='font-size:2rem;'>{emoji_k}</div>
          <div style='font-size:1.2rem; font-weight:700; color:{color_k};
                      font-family:var(--mono); margin-top:6px;'>{label_k}</div>
          <div style='font-size:0.8rem; color:#8f8b82; margin-top:4px;'>
            {d['n_analysts']} analistas</div>
        </div>
        """, unsafe_allow_html=True)

        # Price target vs actual
        if d.get("target_mean"):
            tm, tl, th = d["target_mean"], d.get("target_low",0), d.get("target_high",0)
            up = d.get("upside", 0) or 0
            c_up = "#3fbf8f" if up > 0 else "#e2674a"
            st.markdown(f"""
            <div style='font-family:var(--mono); font-size:0.83rem; line-height:2.0;'>
            <span style='color:#8f8b82'>Precio obj. medio</span>&emsp;
            <b style='color:#f2efe8'>${tm:.2f}</b>
            <span style='color:{c_up}; font-size:0.78rem;'> ({up:+.1%})</span><br>
            <span style='color:#8f8b82'>Rango objetivo</span>&emsp;
            <span style='color:#f2efe8'>${tl:.2f} – ${th:.2f}</span>
            </div>
            """, unsafe_allow_html=True)

        # Buy/Hold/Sell bar
        total_an = d["buy"] + d["hold"] + d["sell"]
        if total_an > 0:
            bpct = d["buy"]/total_an; hpct = d["hold"]/total_an; spct = d["sell"]/total_an
            st.markdown(
                f'<div style="display:flex; height:12px; border-radius:6px; overflow:hidden; margin:12px 0;">'
                f'<div style="width:{bpct*100:.0f}%; background:#3fbf8f;"></div>'
                f'<div style="width:{hpct*100:.0f}%; background:#e3b23c;"></div>'
                f'<div style="width:{spct*100:.0f}%; background:#e2674a;"></div></div>'
                f'<div style="font-size:0.72rem; color:#8f8b82; font-family:var(--mono);">'
                f'🟢 {d["buy"]} &nbsp; 🟡 {d["hold"]} &nbsp; 🔴 {d["sell"]}</div>',
                unsafe_allow_html=True
            )

        st.markdown("<br>", unsafe_allow_html=True)
        # Eventos
        st.markdown("<span style='color:#8f8b82;font-size:0.72rem;font-weight:600;'>PRÓXIMOS EVENTOS</span>", unsafe_allow_html=True)
        earn_d = d.get("next_earn_date")
        div_d  = d.get("ex_div_date")
        if earn_d:
            st.markdown(f"📅 **Earnings:** `{earn_d}`")
        else:
            st.markdown("📅 **Earnings:** fecha no disponible")
        if div_d:
            st.markdown(f"💰 **Ex-Dividendo:** `{div_d}`")

        st.markdown("<br>", unsafe_allow_html=True)
        # Noticias
        st.markdown("<span style='color:#8f8b82;font-size:0.72rem;font-weight:600;'>NOTICIAS RECIENTES</span>", unsafe_allow_html=True)
        for n in d.get("news", [])[:6]:
            if n["title"]:
                age_s = f" *{n['age']}*" if n.get("age") else ""
                pub_s = f" — {n['publisher']}" if n.get("publisher") else ""
                link  = n.get("link","")
                txt   = n['title'][:65] + ("…" if len(n['title'])>65 else "")
                if link:
                    st.markdown(f"• [{txt}]({link}){pub_s}{age_s}")
                else:
                    st.markdown(f"• {txt}{pub_s}{age_s}")

    st.markdown("<br>", unsafe_allow_html=True)

    # ══════════════════════════════════════════════════════════
    # ANÁLISIS NARRATIVO (IA)
    # ══════════════════════════════════════════════════════════
    section("🤖 ANÁLISIS NARRATIVO (IA)")
    st.caption(
        "Claude analiza todos los datos anteriores y genera un diagnóstico "
        "en lenguaje claro sobre qué está pasando con esta acción."
    )

    ai_key   = f"ai_analysis_{selected}"
    gen_btn  = st.button("✨ Generar Análisis con IA", type="primary",
                          key=f"gen_ai_{selected}")

    if gen_btn or ai_key in st.session_state:
        if gen_btn or ai_key not in st.session_state:
            with st.spinner("Claude está analizando la acción… (15–30 segundos)"):
                prompt = _build_ai_prompt(d, avg_cost, shares)
                analysis_text = _get_ai_analysis(prompt, selected)
            st.session_state[ai_key] = analysis_text

        analysis = st.session_state[ai_key]
        # Markdown nativo (envuelto en un <div> los títulos ## salían como texto) y
        # "$" escapado: dos montos en la misma línea se interpretaban como fórmula LaTeX
        with st.container(border=True):
            st.markdown(analysis.replace("$", "\\$"))

        if st.button("🔄 Regenerar análisis", key=f"regen_{selected}", type="secondary"):
            if ai_key in st.session_state:
                del st.session_state[ai_key]
            st.rerun()
    else:
        st.info("Presiona **Generar Análisis con IA** para obtener el diagnóstico narrativo de esta acción.")


# ─────────────────────────────────────────────────────────────
# ANIMACIONES DE CARGA
# ─────────────────────────────────────────────────────────────

def loading_animation(msg: str = "Cargando…") -> None:
    """Barra de progreso animada con mensaje personalizado."""
    import time
    bar = st.progress(0, text=f"⏳ {msg}")
    for i in range(0, 101, 5):
        bar.progress(i, text=f"⏳ {msg} ({i}%)")
        time.sleep(0.02)
    bar.empty()


# ─────────────────────────────────────────────────────────────
# ONBOARDING — pantalla de bienvenida
# ─────────────────────────────────────────────────────────────

def show_onboarding() -> None:
    """Pantalla de bienvenida cuando no hay posiciones cargadas."""
    st.markdown("""
<style>
@keyframes _ob_fade {
  from { opacity:0; transform:translateY(20px); }
  to   { opacity:1; transform:translateY(0);    }
}
.ob-wrap { animation: _ob_fade .6s ease-out both; }
.ob-step {
    background: rgba(20,23,22,0.8);
    border: 1px solid rgba(236,232,223,0.07);
    border-radius:12px;
    padding: 22px 24px;
    text-align: center;
    transition: border-color .2s;
}
.ob-step:hover { border-color: rgba(111,155,216,0.4); }
.ob-num {
    width: 40px; height: 40px; border-radius: 50%;
    background: rgba(111,155,216,0.15);
    border: 1.5px solid rgba(111,155,216,0.4);
    display: flex; align-items: center; justify-content: center;
    font-family: IBM Plex Mono, monospace; font-weight: 700;
    color: #6f9bd8; font-size: 1rem; margin: 0 auto 14px;
}
</style>

<div class="ob-wrap">
  <div style="text-align:center; padding: 40px 0 30px;">
    <div style="font-size:3.5rem; margin-bottom:12px;">📊</div>
    <div style="font-size:2rem; font-weight:800; color:#f2efe8;
                font-family:IBM Plex Mono,monospace; letter-spacing:-1px;">
      Portfolio Manager
    </div>
    <div style="font-size:1rem; color:#8f8b82; margin-top:8px;">
      Gestión inteligente de portafolios · Análisis técnico y fundamental · Rebalanceo óptimo
    </div>
  </div>
</div>
""", unsafe_allow_html=True)

    c1, c2, c3 = st.columns(3)
    steps = [
        ("1", "📂 Carga tu portafolio",
         "Ve a **Portfolio Editor**, sube un CSV de transacciones o agrégalas manualmente una a una.",
         "💼 Portfolio Editor"),
        ("2", "🎯 Define tus objetivos",
         "Configura los pesos objetivo de cada acción y tu benchmark de referencia.",
         "⚖️ Rebalanceo"),
        ("3", "📈 Analiza y decide",
         "Revisa el dashboard en tiempo real, analiza cada posición con IA y detecta oportunidades.",
         "🧬 Análisis por Acción"),
    ]
    for col, (num, title, desc, _) in zip([c1, c2, c3], steps):
        with col:
            st.markdown(f"""
<div class="ob-step">
  <div class="ob-num">{num}</div>
  <div style="font-weight:700;color:#f2efe8;margin-bottom:8px;">{title}</div>
  <div style="font-size:0.82rem;color:#8f8b82;line-height:1.6;">{desc}</div>
</div>""", unsafe_allow_html=True)

    st.markdown("<br>", unsafe_allow_html=True)

    # Quick-start: demo data
    st.markdown("""
<div style="background:rgba(111,155,216,0.06);border:1px solid rgba(111,155,216,0.2);
            border-radius:10px;padding:16px 20px;text-align:center;">
  <span style="font-size:0.85rem;color:#b4b0a6;">
  ✨ <b style="color:#f2efe8;">Tip:</b> Puedes importar directamente desde un CSV de GBM, 
  IBKR o cualquier broker usando el importador de la pestaña <b>Portfolio Editor</b>.
  </span>
</div>""", unsafe_allow_html=True)


# ─────────────────────────────────────────────────────────────
# SISTEMA DE ALERTAS
# ─────────────────────────────────────────────────────────────

ALERT_TYPES = {
    "price_above":  "Precio supera",
    "price_below":  "Precio cae bajo",
    "rsi_overbought": "RSI > 70 (sobrecompra)",
    "rsi_oversold":   "RSI < 30 (sobreventa)",
    "drawdown":     "Drawdown supera",
    "earnings_near": "Earnings en menos de X días",
}

def fetch_earnings_calendar(tickers) -> dict:
    """
    Fechas de earnings (reutiliza el caché de fetch_events_data). Los días
    restantes se calculan aquí, con la fecha de CDMX, para que no queden
    congelados dentro del caché ni desfasados por la hora UTC del servidor.
    """
    out = {}
    today = _today_mx()
    for t, ev in fetch_events_data(tuple(sorted(tickers))).items():
        ne = ev.get("next_earnings")
        if ne is None or pd.isna(ne):
            continue
        d = pd.Timestamp(ne).date()
        out[t] = {"date": d.strftime("%Y-%m-%d"), "days_away": (d - today).days}
    return out


def check_alerts(holdings: pd.DataFrame, prices: dict,
                 pulse: dict | None = None) -> list[dict]:
    """
    Evalúa todas las alertas activas contra precios y datos actuales.
    Retorna lista de alertas disparadas: {ticker, type, message, severity}
    """
    alerts_config = st.session_state.get("alerts", [])
    tickers       = holdings["Ticker"].tolist() if not holdings.empty else []
    triggered     = []

    # Earnings próximos: 7 días por defecto, o lo que configure una alerta del usuario
    if tickers:
        earn_window = {t: 7 for t in tickers}
        for a in alerts_config:
            if a.get("active", True) and a.get("type") == "earnings_near" and a.get("ticker") in earn_window:
                earn_window[a["ticker"]] = int(float(a.get("threshold", 7)))
        earnings = fetch_earnings_calendar(tuple(tickers))
        for t, e in earnings.items():
            da = e["days_away"]
            if 0 <= da <= earn_window.get(t, 7):
                when = "hoy" if da == 0 else "mañana" if da == 1 else f"en {da} días"
                triggered.append({
                    "ticker": t, "type": "earnings_near",
                    "message": f"📅 **{t}** reporta earnings {when} ({_fmt_dia(pd.Timestamp(e['date']).date())})",
                    "severity": "warning" if da <= 3 else "info",
                })

    # Tesis: precio objetivo alcanzado / stop loss roto (sin configurar nada extra)
    for t, th in (st.session_state.get("thesis", {}) or {}).items():
        price = float(prices.get(t, {}).get("price", 0) or 0)
        if price <= 0 or t not in tickers:
            continue
        tgt, stop = float(th.get("target_price", 0) or 0), float(th.get("stop_loss", 0) or 0)
        if tgt > 0 and price >= tgt:
            triggered.append({"ticker": t, "type": "thesis_target", "severity": "success",
                              "message": f"🎯 **{t}** alcanzó tu precio objetivo ${tgt:,.2f} "
                                         f"(cotiza ${price:,.2f}) — revisa tu tesis"})
        if stop > 0 and price <= stop:
            triggered.append({"ticker": t, "type": "thesis_stop", "severity": "error",
                              "message": f"🛑 **{t}** rompió tu stop loss ${stop:,.2f} "
                                         f"(cotiza ${price:,.2f})"})

    for alert in alerts_config:
        if not alert.get("active", True):
            continue
        t         = alert.get("ticker", "")
        atype     = alert.get("type", "")
        threshold = float(alert.get("threshold", 0))

        info  = prices.get(t, {})
        price = float(info.get("price", 0))

        if atype == "price_above" and price > 0 and price > threshold:
            triggered.append({
                "ticker": t, "type": atype,
                "message": f"📈 **{t}** superó ${threshold:.2f} → cotiza ${price:.2f}",
                "severity": "success",
            })
        elif atype == "price_below" and price > 0 and price < threshold:
            triggered.append({
                "ticker": t, "type": atype,
                "message": f"📉 **{t}** cayó bajo ${threshold:.2f} → cotiza ${price:.2f}",
                "severity": "error",
            })
        elif atype == "rsi_overbought" and pulse:
            rsi = pulse.get(t, {}).get("rsi14")
            if rsi and rsi > 70:
                triggered.append({
                    "ticker": t, "type": atype,
                    "message": f"⚠️ **{t}** RSI en sobrecompra: {rsi:.0f}",
                    "severity": "warning",
                })
        elif atype == "rsi_oversold" and pulse:
            rsi = pulse.get(t, {}).get("rsi14")
            if rsi and rsi < 30:
                triggered.append({
                    "ticker": t, "type": atype,
                    "message": f"🟢 **{t}** RSI en sobreventa: {rsi:.0f} (posible oportunidad)",
                    "severity": "info",
                })
        elif atype == "drawdown":
            # Calcular drawdown desde costo promedio
            pos = holdings[holdings["Ticker"] == t]
            if not pos.empty:
                avg_cost = float(pos["AvgCost"].iloc[0])
                if avg_cost > 0 and price > 0:
                    dd = (price - avg_cost) / avg_cost
                    if dd < -threshold / 100:
                        triggered.append({
                            "ticker": t, "type": atype,
                            "message": (f"🔴 **{t}** en drawdown de "
                                       f"{dd:.1%} (umbral: -{threshold:.0f}%)"),
                            "severity": "error",
                        })

    return triggered


def render_alerts_banner(triggered: list[dict]) -> None:
    """Alertas disparadas como chips compactos (antes: una franja grande por alerta)."""
    if not triggered:
        return
    import re, html as _html
    sev_rgb = {"error": "226,103,74", "warning": "227,178,60",
               "success": "63,191,143", "info": "111,155,216"}
    chips = ""
    for a in triggered:
        rgb = sev_rgb.get(a.get("severity", "info"), sev_rgb["info"])
        msg = re.sub(r"\*\*(.+?)\*\*", r"<b style='color:#f2efe8;'>\1</b>", _html.escape(a["message"]))
        msg = msg.replace("$", "&#36;")   # dos "$" en una línea se interpretarían como LaTeX
        chips += (f"<span style='display:inline-block;background:rgba({rgb},0.09);"
                  f"border:1px solid rgba({rgb},0.3);border-left:3px solid rgb({rgb});"
                  f"border-radius:8px;padding:5px 11px;margin:0 6px 6px 0;font-size:0.78rem;"
                  f"color:#d6d2c8;'>{msg}</span>")
    st.markdown(f"<div style='margin-bottom:8px;'>{chips}</div>", unsafe_allow_html=True)
    notify_alerts(triggered)


# ── Notificaciones por Telegram ──────────────────────────────
_TG_FILE   = os.path.join(PORTFOLIO_DIR, ".telegram")
_SENT_FILE = os.path.join(PORTFOLIO_DIR, ".alerts_sent.json")


def _telegram_config() -> tuple[str, str]:
    try:
        tok, chat = st.secrets.get("TELEGRAM_BOT_TOKEN", ""), st.secrets.get("TELEGRAM_CHAT_ID", "")
        if tok and chat:
            return str(tok), str(chat)
    except Exception:
        pass
    raw = _read_credential(_TG_FILE)
    if "|" in raw:
        tok, chat = raw.split("|", 1)
        return tok.strip(), chat.strip()
    return "", ""


def send_telegram(text: str) -> bool:
    tok, chat = _telegram_config()
    if not tok or not chat:
        return False
    try:
        r = requests.post(f"https://api.telegram.org/bot{tok}/sendMessage",
                          json={"chat_id": chat, "text": text, "parse_mode": "Markdown"},
                          timeout=10)
        return r.status_code == 200
    except Exception:
        return False


def notify_alerts(triggered: list[dict]) -> None:
    """Envía por Telegram cada alerta nueva una sola vez por día (si está configurado)."""
    if not triggered or not all(_telegram_config()):
        return
    today = str(_today_mx())
    try:
        sent = json.load(open(_SENT_FILE, encoding="utf-8")) if os.path.exists(_SENT_FILE) else {}
    except Exception:
        sent = {}
    sent = {k: v for k, v in sent.items() if v == today}      # olvidar días anteriores
    changed = False
    for a in triggered:
        key = f"{a.get('ticker')}|{a.get('type')}"
        if key in sent:
            continue
        if send_telegram("📊 Portfolio Manager\n" + a["message"]):
            sent[key] = today
            changed = True
    if changed:
        try:
            json.dump(sent, open(_SENT_FILE, "w", encoding="utf-8"))
        except Exception:
            pass


# ─────────────────────────────────────────────────────────────
# DIARIO DE TESIS
# ─────────────────────────────────────────────────────────────

def tab_thesis() -> None:
    """Tab del diario de tesis de inversión por posición."""
    hdf = holdings_df()

    section("DIARIO DE TESIS DE INVERSIÓN")
    st.caption(
        "Documenta por qué compraste cada posición, tu precio objetivo, "
        "el catalizador esperado y cuándo planeas revisar la tesis."
    )

    if hdf.empty:
        st.info("Agrega posiciones en Portfolio Editor para gestionar tus tesis.")
        return

    tickers  = hdf["Ticker"].unique().tolist()
    thesis   = st.session_state.get("thesis", {})
    prices   = fetch_live_prices(tickers)

    # ── Indicador de cobertura ──────────────────────────────
    covered  = sum(1 for t in tickers if thesis.get(t, {}).get("thesis","").strip())
    st.markdown(f"""
<div style="background:rgba(111,155,216,0.07);border:1px solid rgba(111,155,216,0.2);
            border-radius:12px;padding:12px 18px;margin-bottom:16px;
            font-family:IBM Plex Mono,monospace;font-size:0.82rem;color:#b4b0a6;">
  📝 Tesis documentadas:
  <b style="color:{'#3fbf8f' if covered==len(tickers) else '#e3b23c'}">
    {covered}/{len(tickers)}</b> posiciones
  {'✓ Todas documentadas' if covered==len(tickers) else '— documenta las restantes para mejor seguimiento'}
</div>""", unsafe_allow_html=True)

    # ── Una tarjeta por posición ────────────────────────────
    for t in tickers:
        info     = prices.get(t, {})
        price    = info.get("price", 0.0)
        prev     = info.get("prev_close", 0.0)
        chg      = (price - prev) / prev if prev > 0 else 0.0
        pos_row  = hdf[hdf["Ticker"] == t]
        avg_cost = float(pos_row["AvgCost"].iloc[0]) if not pos_row.empty else 0.0
        pl_pct   = (price - avg_cost) / avg_cost if avg_cost > 0 else 0.0

        th = thesis.get(t, {})
        has_thesis = bool(th.get("thesis","").strip())

        clr_pl = "#3fbf8f" if pl_pct >= 0 else "#e2674a"
        clr_chg = "#3fbf8f" if chg >= 0 else "#e2674a"
        border = "rgba(63,191,143,0.2)" if has_thesis else "rgba(236,232,223,0.06)"

        with st.expander(
            f"{'✅' if has_thesis else '📝'} **{t}** — "
            f"${price:,.2f}  "
            f"({chg:+.2%} {price_day_label().lower()})  ·  P&L: {pl_pct:+.1%}",
            expanded=not has_thesis,
        ):
            col_form, col_meta = st.columns([3, 1])

            with col_form:
                new_thesis = st.text_area(
                    "📌 Tesis de inversión (por qué la compraste):",
                    value=th.get("thesis", ""),
                    height=110,
                    key=f"th_text_{t}",
                    placeholder=(
                        f"Ej: Compré {t} porque... "
                        "El catalizador principal es... "
                        "La salida planificada es cuando..."
                    ),
                )
                new_catalyst = st.text_input(
                    "⚡ Catalizador esperado:",
                    value=th.get("catalyst", ""),
                    key=f"th_cat_{t}",
                    placeholder="Ej: Lanzamiento GTA 6, Q3 earnings, aprobación FDA…",
                )
                tc1, tc2, tc3 = st.columns(3)
                with tc1:
                    new_target = st.number_input(
                        "🎯 Precio objetivo ($):",
                        min_value=0.0, value=float(th.get("target_price", 0)),
                        step=1.0, key=f"th_tgt_{t}", format="%.2f",
                    )
                with tc2:
                    new_stop = st.number_input(
                        "🛑 Stop loss ($):",
                        min_value=0.0, value=float(th.get("stop_loss", 0)),
                        step=1.0, key=f"th_stop_{t}", format="%.2f",
                    )
                with tc3:
                    raw_rev = th.get("review_date", "")
                    try:
                        rev_default = pd.to_datetime(raw_rev).date() if raw_rev else _today_mx() + timedelta(days=90)
                    except Exception:
                        rev_default = _today_mx() + timedelta(days=90)
                    new_review = st.date_input(
                        "📅 Fecha de revisión:",
                        value=rev_default, key=f"th_rev_{t}",
                    )

                new_notes = st.text_input(
                    "💬 Notas adicionales:",
                    value=th.get("notes", ""),
                    key=f"th_notes_{t}",
                )

                if st.button(f"💾 Guardar tesis de {t}", key=f"th_save_{t}",
                             type="primary", width="stretch"):
                    thesis[t] = {
                        "thesis":       new_thesis,
                        "catalyst":     new_catalyst,
                        "target_price": new_target,
                        "stop_loss":    new_stop,
                        "review_date":  str(new_review),
                        "notes":        new_notes,
                        "added_date":   th.get("added_date", str(_today_mx())),
                        "updated_date": str(_today_mx()),
                    }
                    st.session_state["thesis"] = thesis
                    st.success(f"Tesis de {t} guardada.")
                    st.rerun()

            with col_meta:
                # Métricas de la posición
                if new_target > 0:
                    upside = (new_target - price) / price if price > 0 else 0
                    up_c   = "#3fbf8f" if upside > 0 else "#e2674a"
                    kpi_card("Upside a objetivo", f"{upside:+.1%}", accent=up_c)
                if new_stop > 0 and avg_cost > 0:
                    risk = (new_stop - avg_cost) / avg_cost
                    kpi_card("Riesgo (stop)", f"{risk:.1%}", accent="#e2674a")
                kpi_card("P&L actual", f"{pl_pct:+.1%}", accent=clr_pl)

                # Estado de la tesis
                if th.get("review_date"):
                    try:
                        rev = pd.to_datetime(th["review_date"]).date()
                        days_to_rev = (rev - _today_mx()).days
                        if days_to_rev < 0:
                            st.warning(f"⏰ Revisión vencida hace {abs(days_to_rev)}d")
                        elif days_to_rev <= 7:
                            st.warning(f"⏰ Revisión en {days_to_rev}d")
                        else:
                            st.info(f"📅 Revisión en {days_to_rev}d")
                    except Exception:
                        pass

                # Borrar tesis
                if has_thesis:
                    if st.button(f"🗑️ Borrar tesis", key=f"th_del_{t}",
                                 type="secondary", width="stretch"):
                        thesis.pop(t, None)
                        st.session_state["thesis"] = thesis
                        st.rerun()


# ─────────────────────────────────────────────────────────────
# ALERTAS — configuración
# ─────────────────────────────────────────────────────────────

def tab_alerts() -> None:
    """Tab de configuración y monitoreo de alertas."""
    hdf      = holdings_df()
    tickers  = hdf["Ticker"].unique().tolist() if not hdf.empty else []
    alerts   = st.session_state.get("alerts", [])

    section("CONFIGURAR ALERTAS")
    st.caption(
        "Las alertas se evalúan automáticamente cada vez que abres el Dashboard. "
        "También puedes activar Refresh para verificarlas ahora."
    )

    # ── Nueva alerta ────────────────────────────────────────
    col_f, col_act = st.columns([2, 1], gap="large")
    with col_f:
        st.markdown("**➕ Nueva alerta:**")
        al_ticker = st.selectbox("Activo:", tickers if tickers else UNIVERSE[:20], key="al_t")
        al_type   = st.selectbox(
            "Condición:", list(ALERT_TYPES.keys()),
            format_func=lambda k: ALERT_TYPES[k], key="al_type",
        )
        al_threshold = 0.0
        if al_type in ("price_above", "price_below"):
            info    = fetch_live_prices([al_ticker]).get(al_ticker, {})
            current = info.get("price", 0)
            al_threshold = st.number_input(
                f"Precio umbral ($) — actual: ${current:.2f}",
                min_value=0.0, value=float(f"{current:.2f}"),
                step=1.0, key="al_thresh",
            )
        elif al_type == "drawdown":
            al_threshold = st.number_input(
                "Drawdown máximo desde costo promedio (%):",
                min_value=1.0, max_value=100.0, value=15.0, step=1.0, key="al_dd",
            )
        elif al_type == "earnings_near":
            al_threshold = st.number_input(
                "Avisar cuando falten X días:",
                min_value=1.0, max_value=30.0, value=7.0, step=1.0, key="al_earn",
            )

        if st.button("➕ Agregar alerta", type="primary", width="stretch", key="al_add"):
            alerts.append({
                "ticker":    al_ticker,
                "type":      al_type,
                "label":     ALERT_TYPES[al_type],
                "threshold": al_threshold,
                "active":    True,
                "created":   str(_today_mx()),
            })
            st.session_state["alerts"] = alerts
            st.success("Alerta agregada.")
            st.rerun()

    with col_act:
        st.markdown("**📋 Alertas activas:**")
        if not alerts:
            st.info("Sin alertas configuradas.")
        else:
            for i, al in enumerate(alerts):
                active = al.get("active", True)
                st.markdown(
                    f"<div style='font-family:IBM Plex Mono,monospace;font-size:0.78rem;"
                    f"color:{'#f2efe8' if active else '#8f8b82'};padding:4px 0;'>"
                    f"{'✅' if active else '⏸️'} <b>{al['ticker']}</b> — "
                    f"{al['label']}"
                    f"{(' @ $'+str(al['threshold'])) if al['type'] in ('price_above','price_below') else ''}"
                    f"</div>",
                    unsafe_allow_html=True,
                )
                c1, c2 = st.columns(2)
                with c1:
                    tog_label = "Pausar" if active else "Activar"
                    if st.button(tog_label, key=f"al_tog_{i}", width="stretch"):
                        alerts[i]["active"] = not active
                        st.session_state["alerts"] = alerts
                        st.rerun()
                with c2:
                    if st.button("🗑️", key=f"al_del_{i}", width="stretch"):
                        alerts.pop(i)
                        st.session_state["alerts"] = alerts
                        st.rerun()

    # ── Earnings calendar ───────────────────────────────────
    if tickers:
        st.markdown("<br>", unsafe_allow_html=True)
        section("📅 PRÓXIMOS EARNINGS")
        with st.spinner("Consultando calendario de earnings…"):
            earnings = fetch_earnings_calendar(tuple(tickers))

        if earnings:
            earn_rows = sorted(
                [{"Ticker": t, "Fecha": e["date"], "En días": e["days_away"]}
                 for t, e in earnings.items() if e["days_away"] >= -5],
                key=lambda x: x["En días"],
            )
            if earn_rows:
                df_earn = pd.DataFrame(earn_rows)
                def _earn_color(days):
                    if days <= 3:  return "🔴"
                    if days <= 7:  return "🟡"
                    if days <= 30: return "🟢"
                    return "⚪"
                df_earn["Alerta"] = df_earn["En días"].apply(_earn_color)
                st.dataframe(
                    df_earn[["Alerta","Ticker","Fecha","En días"]],
                    column_config={
                        "Alerta":  st.column_config.TextColumn("", width="small"),
                        "Ticker":  st.column_config.TextColumn("Ticker", width="small"),
                        "Fecha":   st.column_config.TextColumn("Fecha"),
                        "En días": st.column_config.NumberColumn("En días", format="%d"),
                    },
                    hide_index=True, width="stretch",
                )
            else:
                st.info("Sin earnings próximos en el horizonte.")
        else:
            st.info("No se encontraron fechas de earnings disponibles.")


def _compute_rf_rate() -> None:
    """Tasa libre de riesgo única para TODA la app (se calcula aunque el panel esté oculto)."""
    tok = _load_banxico_token() or st.session_state.get("banxico_token", "")
    cetes = fetch_cetes_rate(tok)[0] if tok else 0.09
    tbill = fetch_tbill_rate()[0]
    use_tbill = str(st.session_state.get("rf_source", "T-Bill")).startswith("T-Bill")
    st.session_state["rf_rate"] = tbill if use_tbill else cetes


def _sidebar_settings() -> None:
    # ── API Key de Anthropic ──────────────────────────────────
    st.sidebar.markdown("#### 🤖 Claude AI")
    _ak_from_secrets = bool(_load_anthropic_key())

    if _ak_from_secrets:
        # Viene de Streamlit Secrets — solo mostrar estado
        st.sidebar.markdown(
            "<div style='background:rgba(63,191,143,0.07);border:1px solid rgba(63,191,143,0.2);"
            "border-radius:10px;padding:8px 12px;font-size:0.78rem;color:#3fbf8f;"
            "font-family:IBM Plex Mono,monospace;'>✓ API Key configurada via Secrets</div>",
            unsafe_allow_html=True,
        )
    else:
        # Sin Secrets — mostrar input (útil en local)
        api_key_input = st.sidebar.text_input(
            "Anthropic API Key:",
            value=st.session_state.get("anthropic_api_key", ""),
            type="password",
            placeholder="sk-ant-api03-...",
            help="Solo necesario si corres la app localmente.",
            key="_api_key_raw",
        )
        if st.sidebar.button("💾 Guardar API Key", width="stretch", key="_save_key"):
            cleaned = api_key_input.strip().strip('"').strip("'")
            if cleaned.startswith("sk-ant"):
                st.session_state["anthropic_api_key"] = cleaned
                _write_credential(_ANTHROPIC_KEY_FILE, cleaned)
                st.sidebar.success("✓ Key guardada")
            elif cleaned:
                st.sidebar.error("Debe empezar con 'sk-ant-...'")
            else:
                st.session_state["anthropic_api_key"] = ""
                _write_credential(_ANTHROPIC_KEY_FILE, "")
                st.sidebar.warning("Key borrada")
        st.sidebar.caption("En producción usa Streamlit Secrets.")

    st.sidebar.divider()

    # ── GitHub Gist — Persistencia en la nube ────────────────
    st.sidebar.markdown("#### ☁️ GitHub · Nube")
    _gh_token = _load_github_token()
    _gh_gist_id = _load_gist_id()

    if _gh_token and _gh_gist_id:
        # Contar portafolios en el Gist
        _gist_files = _gist_get_files()
        _pf_count = sum(1 for f in _gist_files if f.startswith(_GIST_PF_PREFIX))
        _gist_id_short = _gh_gist_id[:8] + "…"
        # Verificar si ya está guardado en Secrets (no necesita recordatorio)
        _gist_id_in_secrets = False
        try:
            _gist_id_in_secrets = bool(st.secrets.get("GITHUB_GIST_ID", ""))
        except Exception:
            pass
        _token_in_secrets = False
        try:
            _token_in_secrets = bool(st.secrets.get("GITHUB_TOKEN", ""))
        except Exception:
            pass
        _needs_secrets_tip = not (_gist_id_in_secrets and _token_in_secrets)
        st.sidebar.markdown(
            f"<div style='background:rgba(63,191,143,0.07);border:1px solid "
            f"rgba(63,191,143,0.2);border-radius:10px;padding:10px 12px;'>"
            f"<div style='font-size:0.6rem;color:#8f8b82;font-family:IBM Plex Mono,monospace;"
            f"text-transform:uppercase;letter-spacing:.8px;'>GITHUB GIST · CONECTADO</div>"
            f"<div style='font-size:1rem;font-weight:700;color:#3fbf8f;"
            f"font-family:IBM Plex Mono,monospace;margin-top:3px;'>"
            f"✓ {_pf_count} portafolio{'s' if _pf_count != 1 else ''}</div>"
            f"<div style='font-size:0.68rem;color:#6b6861;font-family:IBM Plex Mono,monospace;"
            f"margin-top:2px;'>ID: {_gist_id_short}</div>"
            f"</div>",
            unsafe_allow_html=True,
        )
        if _needs_secrets_tip:
            st.sidebar.markdown(
                "<div style='background:rgba(227,178,60,0.06);border:1px solid rgba(227,178,60,0.18);"
                "border-radius:8px;padding:8px 10px;margin-top:6px;font-size:0.68rem;"
                "color:#e3b23c;font-family:IBM Plex Mono,monospace;'>"
                "⚠️ <b>Para no volver a perder datos:</b><br>"
                "Agrega en Streamlit Secrets:<br>"
                "<code style='color:#b4b0a6;font-size:0.65rem;'>GITHUB_TOKEN = \"ghp_...\"</code><br>"
                f"<code style='color:#b4b0a6;font-size:0.65rem;'>GITHUB_GIST_ID = \"{_gh_gist_id}\"</code>"
                "</div>",
                unsafe_allow_html=True,
            )
        _sync_n = st.session_state.pop("_gist_sync_count", 0)
        if _sync_n:
            st.sidebar.success(f"☁️ {_sync_n} portafolio(s) restaurado(s) desde GitHub")
        if st.sidebar.button("🗑 Cambiar token GitHub", key="_del_gh",
                             width="stretch"):
            _write_credential(_GITHUB_TOKEN_FILE, "")
            _write_credential(_GITHUB_GIST_ID_FILE, "")
            st.session_state.pop("_gist_synced", None)
            st.rerun()
    elif _gh_token and not _gh_gist_id:
        # Token OK pero sin Gist ID — buscar uno existente primero antes de crear
        with st.sidebar:
            with st.spinner("Buscando Gist existente..."):
                _found_id = _gist_find_existing()
            if _found_id:
                st.session_state.pop("_gist_synced", None)
                st.rerun()
            else:
                with st.spinner("Creando Gist nuevo..."):
                    _new_id = _gist_create()
                if _new_id:
                    st.session_state.pop("_gist_synced", None)
                    st.rerun()
                else:
                    st.error("No se pudo crear el Gist. Verifica el token.")
    else:
        st.sidebar.markdown(
            "<div style='background:rgba(227,178,60,0.06);border:1px solid rgba(227,178,60,0.18);"
            "border-radius:10px;padding:10px 12px;font-size:0.78rem;color:#e3b23c;"
            "font-family:IBM Plex Mono,monospace;'>"
            "Sin GitHub — los datos se pierden al reiniciar.<br>"
            "<span style='color:#8f8b82;font-size:0.7rem;'>Agrega tu token para persistencia automática.</span>"
            "</div>",
            unsafe_allow_html=True,
        )
        with st.sidebar.expander("⚙️ Configurar GitHub", expanded=False):
            _gh_input = st.text_input(
                "Personal Access Token:",
                placeholder="ghp_xxxxxxxxxxxx",
                type="password",
                key="_gh_tok_in",
                help="Necesita scope: gist",
            )
            if st.button("💾 Guardar y conectar", key="_save_gh",
                         width="stretch"):
                _t = _gh_input.strip()
                if _t.startswith("ghp_") or _t.startswith("github_pat_"):
                    _write_credential(_GITHUB_TOKEN_FILE, _t)
                    st.session_state.pop("_gist_synced", None)
                    st.success("✓ Token guardado — creando Gist...")
                    st.rerun()
                else:
                    st.error("El token debe empezar con ghp_ o github_pat_")
            st.caption("👉 github.com → Settings → Developer settings → Personal access tokens → scope: **gist**")

    st.sidebar.divider()

    # ── Tasa libre de riesgo — CETES 28D (Banxico) ───────────
    st.sidebar.markdown("#### 🏦 Banxico · CETES 28D")
    _bnx_token = _load_banxico_token() or st.session_state.get("banxico_token", "")
    _bnx_from_secrets = bool(_load_banxico_token())

    if _bnx_token:
        _cetes_rate, _cetes_fecha = fetch_cetes_rate(_bnx_token)
        st.session_state["rf_rate"] = _cetes_rate
        _rate_ok = _cetes_fecha != "fallback"
        if _rate_ok:
            st.sidebar.markdown(
                f"<div style='background:rgba(63,191,143,0.07);border:1px solid "
                f"rgba(63,191,143,0.2);border-radius:10px;padding:10px 12px;'>"
                f"<div style='font-size:0.6rem;color:#8f8b82;font-family:IBM Plex Mono,monospace;"
                f"text-transform:uppercase;letter-spacing:.8px;'>CETES 28D · {_cetes_fecha}</div>"
                f"<div style='font-size:1.4rem;font-weight:800;color:#3fbf8f;"
                f"font-family:IBM Plex Mono,monospace;letter-spacing:-1px;'>{_cetes_rate*100:.2f}%</div>"
                f"<div style='font-size:0.68rem;color:#8f8b82;font-family:IBM Plex Mono,monospace;"
                f"margin-top:2px;'>{'via Secrets' if _bnx_from_secrets else 'Tasa libre de riesgo'} · Banxico SIE</div>"
                f"</div>",
                unsafe_allow_html=True,
            )
        else:
            st.sidebar.warning(f"Banxico no respondió — usando {_cetes_rate*100:.1f}% por defecto.")
        # Solo mostrar botón de cambio si NO viene de Secrets
        if not _bnx_from_secrets:
            if st.sidebar.button("🗑 Cambiar token Banxico", key="_del_bnx",
                                 width="stretch"):
                st.session_state["banxico_token"] = ""
                _write_credential(_BANXICO_TOKEN_FILE, "")
                st.rerun()
    else:
        st.session_state["rf_rate"] = 0.09
        st.sidebar.markdown(
            "<div style='background:rgba(227,178,60,0.06);border:1px solid rgba(227,178,60,0.18);"
            "border-radius:10px;padding:10px 12px;font-size:0.78rem;color:#e3b23c;"
            "font-family:IBM Plex Mono,monospace;'>"
            "Sin token Banxico — usando 9.0% por defecto.<br>"
            "<span style='color:#8f8b82;font-size:0.7rem;'>Agrega BANXICO_TOKEN en Streamlit Secrets.</span>"
            "</div>",
            unsafe_allow_html=True,
        )
        # Input solo para uso local
        with st.sidebar.expander("⚙️ Configurar token (local)", expanded=False):
            _bnx_input = st.text_input(
                "Token Banxico SIE:",
                placeholder="Pega tu token aquí…",
                type="password",
                key="_bnx_raw",
            )
            if st.button("💾 Guardar", key="_save_bnx", width="stretch"):
                _tok = _bnx_input.strip()
                if len(_tok) > 10:
                    st.session_state["banxico_token"] = _tok
                    _write_credential(_BANXICO_TOKEN_FILE, _tok)
                    fetch_cetes_rate.clear()
                    st.success("✓ Token guardado")
                    st.rerun()
                else:
                    st.error("Token demasiado corto.")
            st.caption("👉 banxico.org.mx/SieAPIRest → Obtener token (gratis)")

    # ── Tasa libre de riesgo única para TODA la app ──────────
    _cetes_val = float(st.session_state.get("rf_rate", 0.09))   # calculada arriba
    _tb_val, _tb_date = fetch_tbill_rate()
    _rf_src = st.sidebar.radio(
        "Tasa libre de riesgo (Sharpe, Sortino):",
        ["T-Bill EE.UU. (USD)", "CETES 28D (MXN)"],
        key="rf_source",
        help="Tu portafolio está en dólares: la referencia correcta es el T-Bill. "
             "CETES sirve si quieres comparar contra lo que ganarías en pesos sin riesgo.",
    )
    st.session_state["rf_rate"] = _tb_val if _rf_src.startswith("T-Bill") else _cetes_val
    st.sidebar.caption(
        f"Usando **{st.session_state['rf_rate']*100:.2f}%** anual"
        + (f" · T-Bill {_tb_date}" if _rf_src.startswith("T-Bill") and _tb_date != "fallback" else "")
    )



    # ── Telegram ─────────────────────────────────────────────
    st.sidebar.divider()
    st.sidebar.markdown("#### 📲 Telegram · Alertas")
    _tg_tok, _tg_chat = _telegram_config()
    if _tg_tok and _tg_chat:
        st.sidebar.caption("✓ Conectado. Las alertas nuevas se envían una vez al día "
                           "cuando abres la app.")
        _tg1, _tg2 = st.sidebar.columns(2)
        with _tg1:
            if st.button("Probar", key="_tg_test", width="stretch"):
                ok = send_telegram("✅ Portfolio Manager conectado.")
                st.toast("Mensaje enviado" if ok else "No se pudo enviar — revisa token y chat ID")
        with _tg2:
            if st.button("Desconectar", key="_tg_del", width="stretch"):
                _write_credential(_TG_FILE, "")
                st.rerun()
    else:
        _tg_t = st.sidebar.text_input("Bot token:", type="password", key="_tg_tok_in",
                                      placeholder="123456:ABC…")
        _tg_c = st.sidebar.text_input("Chat ID:", key="_tg_chat_in", placeholder="123456789")
        if st.sidebar.button("💾 Guardar Telegram", key="_tg_save", width="stretch"):
            if ":" in _tg_t and _tg_c.strip().lstrip("-").isdigit():
                _write_credential(_TG_FILE, f"{_tg_t.strip()}|{_tg_c.strip()}")
                st.rerun()
            else:
                st.sidebar.error("Token o chat ID inválidos.")
        st.sidebar.caption("Crea un bot con @BotFather y obtén tu chat ID con @userinfobot. "
                           "En la nube usa Secrets: TELEGRAM_BOT_TOKEN y TELEGRAM_CHAT_ID.")


def sidebar() -> None:
    _compute_rf_rate()
    fx    = get_usd_mxn()
    pname = st.session_state.get("portfolio_name", "")
    n_pos = len(holdings_df())
    bench = st.session_state.get("benchmark", "SPY")

    if pname:
        _saved_at = st.session_state.get("_last_saved_at")
        _save_txt = (f"☁️ guardado {_saved_at}" if _saved_at else "☁️ guardado automático")
        st.sidebar.markdown(f"""
<div style="background:rgba(236,232,223,0.03);border:1px solid rgba(236,232,223,0.07);
            border-radius:12px;padding:12px 14px;margin-top:4px;">
  <div style="font-size:0.58rem;font-weight:700;letter-spacing:1.5px;color:#6b6861;
              text-transform:uppercase;font-family:IBM Plex Mono,monospace;margin-bottom:8px;">
    PORTAFOLIO ACTIVO</div>
  <div style="font-family:IBM Plex Mono,monospace;font-weight:800;font-size:0.95rem;
              color:#f2efe8;margin-bottom:6px;">📁 {pname}</div>
  <div style="display:flex;justify-content:space-between;margin-top:2px;">
    <span style="font-size:0.75rem;color:#8f8b82;font-family:IBM Plex Mono,monospace;">
      {n_pos} posiciones · vs {bench}</span>
  </div>
  <div style="font-size:0.66rem;color:#3fbf8f;font-family:IBM Plex Mono,monospace;margin-top:6px;">
    {_save_txt}</div>
</div>
        """, unsafe_allow_html=True)
    else:
        st.sidebar.markdown("""
<div style="background:rgba(227,178,60,0.06);border:1px solid rgba(227,178,60,0.2);
            border-radius:10px;padding:10px 12px;font-size:0.8rem;color:#e3b23c;
            font-family:IBM Plex Mono,monospace;">
  Sin portafolio guardado.<br>
  <span style="color:#8f8b82;font-size:0.72rem;">
    Ve a <b style="color:#b4b0a6;">💼 Portfolio</b>, ponle nombre y guarda.</span>
</div>
        """, unsafe_allow_html=True)
    if st.session_state.get("_autosave_error"):
        st.sidebar.error(f"No se pudo guardar: {st.session_state.pop('_autosave_error')}")

    rf = st.session_state.get("rf_rate", 0.04)
    rf_src = "T-Bill" if str(st.session_state.get("rf_source", "T-Bill")).startswith("T-Bill") else "CETES"
    st.sidebar.caption(f"USD/MXN **${fx:,.2f}** · Libre de riesgo **{rf*100:.2f}%** ({rf_src})")

    if st.sidebar.toggle("⚙️ Configuración (IA, GitHub, tasas)", key="show_settings",
                         help="Claves de API, respaldo en GitHub y tasa libre de riesgo"):
        st.sidebar.divider()
        _sidebar_settings()
        _compute_rf_rate()

    st.sidebar.markdown(
        "<div style='font-size:0.65rem;color:#4a4844;font-family:IBM Plex Mono,monospace;"
        "text-align:center;margin-top:18px;'>Portfolio Manager · v3.0</div>",
        unsafe_allow_html=True,
    )


# ─────────────────────────────────────────────────────────────
# MAIN
# ─────────────────────────────────────────────────────────────
# ─────────────────────────────────────────────────────────────
# MARKET OVERVIEW TAB
# ─────────────────────────────────────────────────────────────

@st.cache_data(ttl=300, show_spinner=False)
def fetch_futures_quotes() -> dict:
    """Futuros del S&P 500 y Nasdaq: indican cómo abriría el mercado."""
    out = {}
    for sym, name in (("ES=F", "S&P fut"), ("NQ=F", "Nasdaq fut")):
        try:
            fi = yf.Ticker(sym).fast_info
            lp, pc = float(fi.last_price or 0), float(fi.previous_close or 0)
            if lp > 0 and pc > 0:
                out[name] = lp / pc - 1
        except Exception:
            pass
    return out


def _fmt_duration(td: pd.Timedelta) -> str:
    mins = max(0, int(td.total_seconds() // 60))
    d, rem = divmod(mins, 1440)
    h, m = divmod(rem, 60)
    if d:
        return f"{d} d {h} h"
    if h:
        return f"{h} h {m:02d} min"
    return f"{m} min"


def _fmt_hour_both(ts_et: pd.Timestamp) -> str:
    """'8:30 CDMX (9:30 NY)'."""
    mx = ts_et.tz_convert(_MX_TZ)
    return f"{mx.hour}:{mx.minute:02d} CDMX ({ts_et.hour}:{ts_et.minute:02d} NY)"


@st.fragment(run_every=60)
def render_market_bar() -> None:
    m = _get_market_status()
    now = m["now_et"]
    st_map = {
        "open":    ("ABIERTO",      "#3fbf8f", "63,191,143"),
        "pre":     ("PRE-MARKET",   "#e3b23c", "227,178,60"),
        "post":    ("AFTER-HOURS",  "#e8964a", "232,150,74"),
        "closed":  ("CERRADO",      "#8f8b82", "143,139,130"),
        "weekend": ("FIN DE SEMANA", "#8f8b82", "143,139,130"),
        "holiday": ("FERIADO",      "#e2674a", "226,103,74"),
    }
    label, clr, rgb = st_map[m["status"]]
    nxt = m["next_open_dt"]

    if m["status"] == "open":
        main = (f"Cierra en <b>{_fmt_duration(m['close_dt'] - now)}</b> · "
                f"{_fmt_hour_both(m['close_dt'])}")
        if m["early_close"]:
            main += f" · <span style='color:#e8964a;'>cierre temprano ({m['early_close']})</span>"
    elif m["status"] == "pre":
        main = f"Abre en <b>{_fmt_duration(nxt - now)}</b> · {_fmt_hour_both(nxt)}"
    else:
        why = ""
        if m["status"] == "holiday":
            why = f"<b style='color:#e2674a;'>{m['holiday_name']}</b> · "
        elif m["status"] == "post":
            why = "Operaciones fuera de horario hasta 20:00 NY · "
        main = (f"{why}Abre <b>{_fmt_dia(nxt.date())}</b> en <b>{_fmt_duration(nxt - now)}</b>"
                f" · {_fmt_hour_both(nxt)}")

    prices_txt = ("Precios en vivo" if m["status"] == "open"
                  else f"Precios al cierre del {_fmt_dia(m['last_session'])}")

    up_h = sorted((d, n) for d, n in _NYSE_HOLIDAYS.items() if d > m["date"])[:1]
    nxt_hol = (f"Próximo feriado: <b>{up_h[0][1]}</b> · {_fmt_dia(up_h[0][0])}" if up_h else "")
    up_fomc = [d for d in _FOMC_DATES if d >= m["date"]][:1]
    fomc_txt = f"Fed (FOMC): <b>{_fmt_dia(up_fomc[0])}</b>" if up_fomc else ""

    fut_txt = ""
    if m["status"] != "open":
        fut = fetch_futures_quotes()
        fut_txt = " ".join(
            f"{k} <b style='color:{'#3fbf8f' if v >= 0 else '#e2674a'};'>"
            f"{'▲' if v >= 0 else '▼'}{abs(v):.2%}</b>" for k, v in fut.items())

    now_mx = now.tz_convert(_MX_TZ)
    seg = "<span style='color:#3a3835;margin:0 10px;'>|</span>"
    # Cada segmento en su <span>: dentro de un flex, el texto suelto pierde los espacios
    parts = [f"<span>{p}</span>" for p in (main, prices_txt, fut_txt, nxt_hol, fomc_txt) if p]
    st.markdown(
        f"<div style='display:flex;align-items:center;flex-wrap:wrap;gap:6px 0;"
        f"background:rgba({rgb},0.06);border:1px solid rgba({rgb},0.25);border-radius:12px;"
        f"padding:9px 14px;margin:-6px 0 14px;font-family:IBM Plex Mono,monospace;font-size:0.74rem;"
        f"color:#b4b0a6;'>"
        f"<span style='display:inline-flex;align-items:center;gap:7px;color:{clr};font-weight:800;"
        f"letter-spacing:1px;margin-right:12px;'>"
        f"<span style='width:8px;height:8px;border-radius:50%;background:{clr};"
        f"box-shadow:0 0 8px {clr};display:inline-block;'></span>{label}</span>"
        + seg.join(parts)
        + f"<span style='margin-left:auto;color:#6b6861;'>{now_mx.hour}:{now_mx.minute:02d} CDMX</span>"
        f"</div>",
        unsafe_allow_html=True,
    )


def _market_calendar_rows(today: date, n: int = 10) -> list[tuple[date, str, str]]:
    ev = [(d, "Feriado (cerrado)", nm) for d, nm in _NYSE_HOLIDAYS.items() if d >= today]
    ev += [(d, "Cierre 13:00 NY", nm) for d, nm in _NYSE_EARLY_CLOSES.items() if d >= today]
    ev += [(d, "Fed (FOMC)", "Decisión de tasas 14:00 NY") for d in _FOMC_DATES if d >= today]
    return sorted(ev)[:n]


def tab_market_overview() -> None:
    """Vista rápida: índices + sector ETFs — estilo Market Pulse cards."""

    def _mkt_spark(spark: list, chg: float) -> str:
        if len(spark) < 4:
            return ""
        w, h = 180, 48
        lo, hi = min(spark), max(spark)
        rng = (hi - lo) if hi != lo else 1.0
        pts = " ".join(
            f"{i*(w/(len(spark)-1)):.1f},{h-(v-lo)/rng*(h-4):.1f}"
            for i, v in enumerate(spark)
        )
        clr = "#3fbf8f" if chg >= 0 else "#e2674a"
        fid = f"mf{abs(hash(str(round(spark[0],2))))%9999}"
        last_y = f"{h-(spark[-1]-lo)/rng*(h-4):.1f}"
        return (
            f'<svg width="100%" height="{h}" viewBox="0 0 {w} {h}" '
            f'preserveAspectRatio="none" style="display:block;margin:8px 0 4px;">'
            f'<defs><linearGradient id="{fid}" x1="0" y1="0" x2="0" y2="1">'
            f'<stop offset="0%" stop-color="{clr}" stop-opacity=".20"/>'
            f'<stop offset="100%" stop-color="{clr}" stop-opacity="0"/>'
            f'</linearGradient></defs>'
            f'<polyline points="0,{h} {pts} {w},{h}" fill="url(#{fid})" stroke="none"/>'
            f'<polyline points="{pts}" fill="none" stroke="{clr}" '
            f'stroke-width="1.8" stroke-linejoin="round" stroke-linecap="round"/>'
            f'<circle cx="{w}" cy="{last_y}" r="3" fill="{clr}" opacity=".9"/>'
            f'</svg>'
        )

    # Nombre y formato de precio para símbolos que no son acciones
    _MKT_NAMES = {"^VIX": "VIX · miedo", "^TNX": "Bono EE.UU. 10A", "DX-Y.NYB": "Dólar (DXY)",
                  "USDMXN=X": "USD/MXN", "BTC-USD": "Bitcoin"}
    _MKT_FMT = {"^VIX": "{:,.2f}", "^TNX": "{:,.2f}%", "DX-Y.NYB": "{:,.2f}",
                "USDMXN=X": "${:,.4f}", "BTC-USD": "${:,.0f}"}

    def _mkt_card(t: str, pd_: dict, spark_override: list | None = None,
                  range_chg: float | None = None, range_label: str = "") -> str:
        price = pd_.get("price", 0.0)
        price_txt = _MKT_FMT.get(t, "${:,.2f}").format(price)
        t_label = _MKT_NAMES.get(t, t)
        pv    = pd_.get("prev_close", 0.0)
        chg_p = (price - pv) / pv if pv > 0 else 0.0
        chg_o = pd_.get("change_vs_open", 0.0) or 0.0
        has_o = pd_.get("day_open", 0) > 0
        chg   = chg_p   # color = mismo cambio que el número grande
        rsi   = pd_.get("rsi14")
        sma   = pd_.get("above_sma20")
        vr    = pd_.get("vol_ratio")
        chg1w = pd_.get("change_1w")
        # spark_override: lista de precios del período seleccionado
        spark = spark_override if spark_override is not None else pd_.get("spark_prices", [])
        # Para sparkline de período usar el cambio del rango, no intraday
        spark_chg = range_chg if range_chg is not None else chg

        clr = "#3fbf8f" if chg >= 0 else "#e2674a"
        bg  = "rgba(63,191,143,0.04)" if chg >= 0 else "rgba(226,103,74,0.04)"
        brd = "rgba(63,191,143,0.15)" if chg >= 0 else "rgba(226,103,74,0.15)"
        pc  = "#3fbf8f" if chg_p >= 0 else "#e2674a"
        pa  = "▲" if chg_p >= 0 else "▼"

        spark_svg = _mkt_spark(spark, spark_chg)

        rsi_b = ""
        if rsi is not None:
            rc = "#e2674a" if rsi>=70 else "#3fbf8f" if rsi<=30 else "#8f8b82"
            rt = f"RSI {rsi:.0f} {'↑ OC' if rsi>=70 else '↓ OS' if rsi<=30 else ''}"
            rsi_b = (f"<span style='background:rgba(143,139,130,.1);color:{rc};"
                     f"border:1px solid {rc}22;border-radius:5px;"
                     f"padding:1px 7px;font-size:0.65rem;font-family:IBM Plex Mono,monospace;"
                     f"font-weight:700;'>{rt}</span>")

        sma_t = ("<span style='color:#8fd9bb;font-size:0.65rem;'>↑ SMA20</span>" if sma is True
                 else "<span style='color:#e2674a;font-size:0.65rem;'>↓ SMA20</span>" if sma is False
                 else "")

        w1_t = ""
        if chg1w is not None:
            wc = "#3fbf8f" if chg1w >= 0 else "#e2674a"
            w1_t = (f"<span style='color:{wc};font-size:0.65rem;"
                    f"font-family:IBM Plex Mono,monospace;'>1S: {chg1w:+.1%}</span>")

        vol_t = ""
        if vr is not None and (vr >= 1.5 or vr <= 0.5):
            vc = "#e3b23c" if vr >= 1.5 else "#8f8b82"
            vol_t = (f"<span style='color:{vc};font-size:0.65rem;font-family:IBM Plex Mono,monospace;"
                     f"background:rgba(236,232,223,0.04);border-radius:5px;"
                     f"padding:1px 6px;'>Vol ×{vr:.1f}</span>")

        open_r = ""
        if has_o:
            oc = "#3fbf8f" if chg_o >= 0 else "#e2674a"
            oa = "▲" if chg_o >= 0 else "▼"
            open_r = (f"<div style='font-size:0.62rem;color:{oc};font-family:IBM Plex Mono,monospace;"
                      f"margin-top:1px;opacity:.8;'>{oa} {abs(chg_o):.2%} "
                      f"<span style='color:#6b6861;font-size:.58rem;'>apertura</span></div>")

        # Cambio de período en esquina superior derecha si hay rango seleccionado
        if range_chg is not None and range_label:
            rc2 = "#3fbf8f" if range_chg >= 0 else "#e2674a"
            ra2 = "▲" if range_chg >= 0 else "▼"
            range_badge = (
                f'<div style="font-family:IBM Plex Mono,monospace;font-size:1.3rem;font-weight:700;'
                f'color:{rc2};line-height:1;">{ra2} {abs(range_chg):.2%}</div>'
                f'<div style="font-size:0.6rem;color:#6b6861;margin-top:1px;">{range_label}</div>'
            )
        else:
            range_badge = (
                f'<div style="font-family:IBM Plex Mono,monospace;font-size:1.3rem;font-weight:700;'
                f'color:{pc};line-height:1;">{pa} {abs(chg_p):.2%}</div>'
                f'<div style="font-size:0.6rem;color:#6b6861;margin-top:1px;">vs cierre anterior</div>'
                f'{open_r}'
            )
        return (
            f'<div class="mp-card" style="background:{bg};border:1px solid {brd};'
            f'border-radius:12px;padding:16px 18px 14px;display:flex;flex-direction:column;">'
            f'<div style="display:flex;justify-content:space-between;align-items:flex-start;">'
            f'<div>'
            f'<div style="font-family:IBM Plex Mono,monospace;font-weight:900;font-size:0.95rem;'
            f'color:#f2efe8;line-height:1;">{t_label}</div>'
            f'<div style="font-family:IBM Plex Mono,monospace;font-size:1.5rem;font-weight:700;'
            f'color:#f2efe8;line-height:1.1;margin-top:3px;letter-spacing:-1px;">{price_txt}</div>'
            f'</div>'
            f'<div style="text-align:right;">{range_badge}</div></div>'
            f'{spark_svg}'
            f'<div style="height:1px;background:rgba(236,232,223,0.05);margin:4px 0;"></div>'
            f'<div style="display:flex;gap:6px;flex-wrap:wrap;align-items:center;margin-top:4px;">'
            f'{rsi_b}{w1_t}{sma_t}{vol_t}</div></div>'
        )

    MARKET_GROUPS = {
        "Índices":     ["SPY", "QQQ", "IWM", "DIA"],
        "Macro":       ["^VIX", "^TNX", "DX-Y.NYB", "USDMXN=X", "BTC-USD"],
        "Renta Fija":  ["TLT", "AGG", "HYG"],
        "Commodities": ["GLD", "SLV", "USO"],
    }
    SECTOR_TICKERS = ["XLK","XLF","XLV","XLY","XLP","XLC","XLI","XLE","XLU","XLRE","XLB"]
    SECTOR_LABELS  = {
        "XLK":"Tech","XLF":"Finanzas","XLV":"Salud","XLY":"Consumo discrecional",
        "XLP":"Consumo básico","XLC":"Comunicación",
        "XLI":"Industrial","XLE":"Energía","XLU":"Utilities",
        "XLRE":"Real Estate","XLB":"Materiales",
    }
    _all_mkt = tuple(sorted(
        {t for g in MARKET_GROUPS.values() for t in g} | set(SECTOR_TICKERS)
    ))

    # ── Selector de rango ─────────────────────────────────────
    _RANGE_OPTS  = ["1D", "1M", "6M", "YTD", "1A"]
    _RANGE_LABEL = {"1D": "hoy", "1M": "1 mes", "6M": "6 meses", "YTD": "año actual", "1A": "1 año"}
    _range_sel = st.session_state.get("mkt_range", "1D")
    _rc1, _rc2, _rc3, _rc4, _rc5, _ = st.columns([1, 1, 1, 1, 1, 5])
    for _rcol, _ropt in zip([_rc1, _rc2, _rc3, _rc4, _rc5], _RANGE_OPTS):
        with _rcol:
            _is_active = (_range_sel == _ropt)
            _btn_style = (
                "background:#6f9bd8;color:#f2efe8;border:none;border-radius:20px;"
                "padding:4px 14px;font-family:IBM Plex Mono,monospace;font-size:0.75rem;"
                "font-weight:700;cursor:pointer;width:100%;"
            ) if _is_active else (
                "background:rgba(236,232,223,0.06);color:#8f8b82;border:1px solid rgba(236,232,223,0.1);"
                "border-radius:20px;padding:4px 14px;font-family:IBM Plex Mono,monospace;"
                "font-size:0.75rem;cursor:pointer;width:100%;"
            )
            if st.button(_ropt, key=f"_mkt_range_{_ropt}",
                         width="stretch",
                         type="primary" if _is_active else "secondary"):
                st.session_state["mkt_range"] = _ropt
                st.rerun()

    st.markdown("<div style='margin-bottom:8px;'></div>", unsafe_allow_html=True)

    with st.spinner("Cargando mercados…"):
        mkt_pulse = fetch_pulse_data(_all_mkt)

    # Datos históricos del rango si no es 1D
    _range_df    = pd.DataFrame()
    _spark_cache: dict[str, list] = {}
    _range_ret:   dict[str, float] = {}
    _rlabel = _RANGE_LABEL.get(_range_sel, "")
    if _range_sel != "1D":
        with st.spinner(f"Cargando histórico {_rlabel}…"):
            _range_df = fetch_range_data(_all_mkt, _range_sel)
        if not _range_df.empty:
            for _t in _all_mkt:
                if _t in _range_df.columns:
                    _ser = _range_df[_t].dropna()
                    if len(_ser) >= 2:
                        _spark_cache[_t] = _ser.tolist()
                        _range_ret[_t]   = float((_ser.iloc[-1] - _ser.iloc[0]) / _ser.iloc[0])

    section(f"MERCADO · {price_day_label().upper()}" if _range_sel == "1D" else f"MERCADO · {_range_sel}")
    for gname, gtickers in MARKET_GROUPS.items():
        st.markdown(
            f"<div style='font-size:0.62rem;font-weight:700;letter-spacing:2px;"
            f"color:#6b6861;text-transform:uppercase;font-family:IBM Plex Mono,monospace;"
            f"margin:14px 0 8px;'>{gname}</div>",
            unsafe_allow_html=True,
        )
        # Cuadrícula que se acomoda al ancho (columnas fijas encimaban precio y %)
        _cards = "".join(
            _mkt_card(_gt, mkt_pulse.get(_gt, {}),
                      spark_override=_spark_cache.get(_gt) if _range_sel != "1D" else None,
                      range_chg=_range_ret.get(_gt) if _range_sel != "1D" else None,
                      range_label=_rlabel)
            for _gt in gtickers)
        st.markdown(
            f"<div style='display:grid;grid-template-columns:repeat(auto-fill,minmax(230px,1fr));"
            f"gap:12px;'>{_cards}</div>",
            unsafe_allow_html=True,
        )

    # ── Gráfica comparativa de rendimiento por período ─────────
    if _range_sel != "1D" and not _range_df.empty:
        st.markdown("<br>", unsafe_allow_html=True)
        section(f"RENDIMIENTO COMPARADO · {_range_sel}")

        # Colores por ticker (palette Apple)
        _COLORS = ["#6f9bd8","#3fbf8f","#b59cf0","#e3b23c","#e2674a",
                   "#e8964a","#7cc4d8","#d9577a","#3fbf8f","#8a86d8"]

        # Selector de grupo a mostrar en la gráfica
        _chart_groups = {g: ts for g, ts in MARKET_GROUPS.items()}
        _chart_groups["Sectores"] = SECTOR_TICKERS
        _grp_opts = list(_chart_groups.keys())
        _grp_sel  = st.session_state.get("mkt_chart_group", "Índices")
        if _grp_sel not in _grp_opts:
            _grp_sel = _grp_opts[0]

        _gc1, _gc2, _gc3, _gc4, _gc5, _ = st.columns([1.2, 1.2, 1.2, 1.2, 1.2, 3])
        for _gcol2, _gopt in zip([_gc1, _gc2, _gc3, _gc4, _gc5], _grp_opts):
            with _gcol2:
                if st.button(_gopt, key=f"_mkt_grp_{_gopt}", width="stretch",
                             type="primary" if _grp_sel == _gopt else "secondary"):
                    st.session_state["mkt_chart_group"] = _gopt
                    st.rerun()

        _chart_tickers = _chart_groups.get(_grp_sel, [])
        _fig_rng = go.Figure()
        _ci = 0
        for _ct in _chart_tickers:
            if _ct not in _range_df.columns:
                continue
            _ser = _range_df[_ct].dropna()
            if len(_ser) < 2:
                continue
            _norm = (_ser / _ser.iloc[0] - 1) * 100  # % vs primer día
            _clr  = _COLORS[_ci % len(_COLORS)]
            _ci  += 1
            _fig_rng.add_trace(go.Scatter(
                x=_norm.index, y=_norm.values,
                name=_ct, mode="lines",
                line=dict(color=_clr, width=2),
                hovertemplate=f"<b>{_ct}</b>: %{{y:+.2f}}%<extra></extra>",
            ))
        # Línea de cero
        _fig_rng.add_hline(y=0, line_color="rgba(236,232,223,0.15)", line_width=1)
        _fig_rng.update_layout(
            **_pl("xaxis", "yaxis"),
            height=340,
            paper_bgcolor="#0c0e0d",
            plot_bgcolor="#0c0e0d",
            xaxis=dict(
                gridcolor="rgba(236,232,223,0.05)", showgrid=True,
                zerolinecolor="rgba(236,232,223,0.08)",
                tickformat="%b %d" if _range_sel in ("1M",) else "%b '%y",
            ),
            yaxis=dict(
                gridcolor="rgba(236,232,223,0.05)", showgrid=True,
                zerolinecolor="rgba(236,232,223,0.08)",
                ticksuffix="%",
            ),
            legend=dict(
                bgcolor="rgba(20,23,22,0.85)", bordercolor="rgba(236,232,223,0.08)",
                borderwidth=1, font=dict(color="#b4b0a6", size=11),
                orientation="h", y=-0.18,
            ),
        )
        st.plotly_chart(_fig_rng, width="stretch", config={"displayModeBar": False})

    st.markdown("<br>", unsafe_allow_html=True)
    section("SECTORES S&P 500")
    _seccols = st.columns(3, gap="small")
    for _si, _stk in enumerate(SECTOR_TICKERS):
        _sd  = mkt_pulse.get(_stk, {})
        _sp  = _sd.get("price", 0.0)
        _spv = _sd.get("prev_close", 0.0)
        # Usar retorno del período si hay rango activo
        if _range_sel != "1D" and _stk in _range_ret:
            _sch = _range_ret[_stk]
            _sec_sub = f"<span style='color:#4a4844;font-size:0.62rem;'> {_range_sel}</span>"
        else:
            _sch = (_sp - _spv) / _spv if _spv > 0 else 0.0
            _sec_sub = ""
        _rgb = "63,191,143" if _sch >= 0 else "226,103,74"
        _sc  = "#3fbf8f" if _sch >= 0 else "#e2674a"
        _sar = "▲" if _sch >= 0 else "▼"
        with _seccols[_si % 3]:
            st.markdown(
                f"<div style='background:rgba({_rgb},0.05);border:1px solid rgba({_rgb},0.18);"
                f"border-radius:10px;padding:10px 14px;margin-bottom:8px;"
                f"display:flex;justify-content:space-between;align-items:center;'>"
                f"<span style='font-size:0.8rem;color:#b4b0a6;'>{SECTOR_LABELS[_stk]}"
                f"<span style='color:#4a4844;font-size:0.7rem;'> {_stk}</span></span>"
                f"<span style='font-family:IBM Plex Mono,monospace;font-weight:700;color:{_sc};'>"
                f"{_sar} {abs(_sch):.2%}{_sec_sub}</span></div>",
                unsafe_allow_html=True,
            )

    # ── Calendario: feriados, cierres tempranos, Fed y earnings propios ──
    st.markdown("<br>", unsafe_allow_html=True)
    section("CALENDARIO DEL MERCADO")
    _today_c = _today_mx()
    _cal = _market_calendar_rows(_today_c, n=12)
    _held_c = holdings_df()["Ticker"].tolist()
    if _held_c:
        for _t, _e in fetch_earnings_calendar(tuple(_held_c)).items():
            if 0 <= _e["days_away"] <= 60:
                _cal.append((pd.Timestamp(_e["date"]).date(), "Earnings", _t))
    _cal = sorted(_cal)[:14]
    _cal_clr = {"Feriado (cerrado)": "#e2674a", "Cierre 13:00 NY": "#e8964a",
                "Fed (FOMC)": "#b59cf0", "Earnings": "#6f9bd8"}
    _cal_rows = "".join(
        f"<tr style='border-bottom:1px solid rgba(236,232,223,0.04);'>"
        f"<td style='padding:7px 14px 7px 0;color:#f2efe8;white-space:nowrap;'>{_fmt_dia(d)} {d.year}</td>"
        f"<td style='padding:7px 14px;white-space:nowrap;'><span style='color:{_cal_clr.get(k, '#b4b0a6')};"
        f"font-weight:700;'>{k}</span></td>"
        f"<td style='padding:7px 0;color:#b4b0a6;'>{n} · en {(d - _today_c).days} d</td></tr>"
        for d, k, n in _cal
    )
    st.markdown(
        f"<div style='overflow-x:auto;'><table style='border-collapse:collapse;font-family:IBM Plex Mono,"
        f"monospace;font-size:0.78rem;width:100%;'>{_cal_rows}</table></div>"
        f"<div style='font-size:0.66rem;color:#6b6861;margin-top:6px;'>Horarios NYSE: 9:30–16:00 NY "
        f"(7:30–14:00 CDMX en horario de verano de EE.UU., 8:30–15:00 en invierno). "
        f"Fechas de la Fed según su calendario publicado.</div>",
        unsafe_allow_html=True,
    )

    # ── Watchlist ──────────────────────────────────────────────
    st.markdown("<br>", unsafe_allow_html=True)
    section("WATCHLIST")

    # Input para agregar tickers
    _wl_c1, _wl_c2 = st.columns([3, 1])
    with _wl_c1:
        _wl_new = st.text_input("Agregar ticker:", placeholder="AAPL, MSFT, GOOGL…",
                                 key="_wl_add_input", label_visibility="collapsed")
    with _wl_c2:
        if st.button("➕ Agregar", key="_wl_add_btn", width="stretch"):
            _wl_items = [t.strip().upper() for t in _wl_new.replace(",", " ").split() if t.strip()]
            _wl_curr  = st.session_state.get("watchlist", [])
            _added = 0
            for _wt in _wl_items:
                if _wt and _wt not in _wl_curr:
                    _wl_curr.append(_wt)
                    _added += 1
            st.session_state["watchlist"] = _wl_curr
            if _added:
                # Persistir en portafolio actual
                _wl_pname = st.session_state.get("portfolio_name", "")
                if _wl_pname:
                    save_portfolio(_wl_pname,
                                   st.session_state.get("transactions", []),
                                   st.session_state.get("target_weights", {}),
                                   st.session_state.get("benchmark", "SPY"))
                st.rerun()

    _watchlist = st.session_state.get("watchlist", [])

    if _watchlist:
        with st.spinner("Cargando watchlist…"):
            _wl_prices = fetch_live_prices(tuple(sorted(_watchlist)))

        _wl_cols = st.columns(min(len(_watchlist), 4))
        _to_remove = []
        for _wi, _wt in enumerate(_watchlist):
            _winf  = _wl_prices.get(_wt, {})
            _wpx   = _winf.get("price",      0.0)
            _wpv   = _winf.get("prev_close", 0.0)
            _wchg  = (_wpx - _wpv) / _wpv if _wpv > 0 else 0.0
            _wclr  = "#3fbf8f" if _wchg >= 0 else "#e2674a"
            _warr  = "▲" if _wchg >= 0 else "▼"
            with _wl_cols[_wi % 4]:
                st.markdown(
                    f"<div style='background:#0c0e0d;border:1px solid rgba(236,232,223,0.08);"
                    f"border-radius:10px;padding:14px;margin-bottom:8px;'>"
                    f"<div style='font-family:IBM Plex Mono,monospace;font-weight:700;"
                    f"font-size:0.88rem;color:#f2efe8;margin-bottom:4px;'>{_wt}</div>"
                    f"<div style='font-family:IBM Plex Mono,monospace;font-size:1.3rem;"
                    f"font-weight:700;color:#f2efe8;'>${_wpx:,.2f}</div>"
                    f"<div style='font-family:IBM Plex Mono,monospace;font-size:0.8rem;"
                    f"color:{_wclr};margin-top:2px;'>{_warr} {abs(_wchg):.2%}</div>"
                    f"</div>",
                    unsafe_allow_html=True,
                )
                if st.button("✕", key=f"_wl_rm_{_wt}", width="stretch"):
                    _to_remove.append(_wt)

        if _to_remove:
            st.session_state["watchlist"] = [t for t in _watchlist if t not in _to_remove]
            _wl_pname = st.session_state.get("portfolio_name", "")
            if _wl_pname:
                save_portfolio(_wl_pname,
                               st.session_state.get("transactions", []),
                               st.session_state.get("target_weights", {}),
                               st.session_state.get("benchmark", "SPY"))
            st.rerun()
    else:
        st.markdown(
            "<div style='background:rgba(236,232,223,0.02);border:1px solid rgba(236,232,223,0.06);"
            "border-radius:12px;padding:16px;text-align:center;color:#4a4844;"
            "font-size:0.82rem;font-family:IBM Plex Mono,monospace;'>"
            "Tu watchlist está vacía. Agrega tickers arriba para monitorearlos.</div>",
            unsafe_allow_html=True,
        )


# ─────────────────────────────────────────────────────────────
# MAIN
# ─────────────────────────────────────────────────────────────

def main() -> None:
    init_state()
    autoload_last_portfolio()
    # Un cambio seguido de st.rerun() no llega al final de main: se guarda aquí
    autosave_portfolio()
    _flash = st.session_state.pop("_flash", None)
    if _flash:
        st.toast(_flash)
    try:
        _main_body()
    finally:
        autosave_portfolio()


def _main_body() -> None:
    sidebar()
    _keep_widget_state()

    if holdings_df().empty:
        nav = st.navigation([st.Page(_page_onboarding, title="Inicio", icon="👋",
                                     url_path="inicio", default=True)],
                           position="hidden")
        nav.run()
        return

    sections: dict[str, list] = {}
    for i, (section_name, title, icon, fn, path) in enumerate(APP_PAGES):
        sections.setdefault(section_name, []).append(
            st.Page(fn, title=title, icon=icon, url_path=path, default=(i == 0)))
    nav = st.navigation(sections, position="sidebar")
    _render_masthead(nav.title)
    render_market_bar()
    nav.run()


_MESES_LARGO = ["enero", "febrero", "marzo", "abril", "mayo", "junio", "julio", "agosto",
                "septiembre", "octubre", "noviembre", "diciembre"]
_DIAS_LARGO = ["lunes", "martes", "miércoles", "jueves", "viernes", "sábado", "domingo"]


def _render_masthead(title: str) -> None:
    """Cabecera tipo periódico: sección, título de la página, fecha y portafolio."""
    group = next((g for g, t, *_ in APP_PAGES if t == title), "")
    now = _now_mx()
    pname = st.session_state.get("portfolio_name", "") or "sin guardar"
    st.markdown(
        f"<div class='pm-masthead'><div><div class='pm-kicker'>{group}</div>"
        f"<div class='pm-title'>{title}</div></div>"
        f"<div class='pm-date'>{_DIAS_LARGO[now.weekday()]} {now.day} de "
        f"{_MESES_LARGO[now.month - 1]} de {now.year}<br><b>{pname}</b></div></div>",
        unsafe_allow_html=True)


def _page_onboarding() -> None:
    show_onboarding()
    st.markdown("<br>", unsafe_allow_html=True)
    st.markdown(
        "<div style='font-size:0.62rem;font-weight:700;letter-spacing:2px;"
        "color:#6b6861;text-transform:uppercase;font-family:IBM Plex Mono,monospace;"
        "margin-bottom:12px;'>EMPEZAR — AÑADE TU PRIMERA POSICIÓN</div>",
        unsafe_allow_html=True)
    tab_editor()


# Solo se ejecuta la página abierta (antes st.tabs corría las 9 en cada clic).
APP_PAGES = [
    ("Monitor",  "Dashboard",   ":material/space_dashboard:", tab_dashboard,       "dashboard"),
    ("Monitor",  "Mercado",     ":material/public:", tab_market_overview, "mercado"),
    ("Análisis", "Por Acción",  ":material/query_stats:", tab_stock_deep_dive, "accion"),
    ("Análisis", "Performance", ":material/trending_up:", tab_performance,     "performance"),
    ("Análisis", "Técnico",     ":material/candlestick_chart:", tab_analytics,       "tecnico"),
    ("Gestión",  "Portfolio",   ":material/work:", tab_editor,          "portfolio"),
    ("Gestión",  "Rebalanceo",  ":material/balance:", tab_rebalance,       "rebalanceo"),
    ("Gestión",  "Tesis",       ":material/edit_note:", tab_thesis,          "tesis"),
    ("Gestión",  "Alertas",     ":material/notifications:", tab_alerts,          "alertas"),
]

# Ajustes que se conservan al cambiar de página (Streamlit borra el estado de
# los controles que no se dibujan). Valor = default inicial (None = sin default).
_KEEP_WIDGETS = {
    "rf_source": "T-Bill EE.UU. (USD)",
    "pulse_table_mode": False,
    "deepdive_ticker": None, "dd_period": "1A",
    "extra_bench_input": "",
    "analytics_years": 2, "bb_ticker_sel": None,
    "reb_view": "Rebalancear", "reb_source": "Mis pesos objetivo",
    "reb_idea": "Sugerencias de swaps",
    "reb_mode": "Comprar y vender", "reb_cap": 0.0, "reb_comm": 0.0,
    "reb_min": 10.0, "reb_drift": 0,
    "opt_strategy": "SmartCluster", "opt_maxw": 25, "opt_extra": "", "opt_locked": [],
    "opt_keep_all": True, "opt_limit_n": False, "opt_stability": "Moderado",
}


def _keep_widget_state() -> None:
    for k, default in _KEEP_WIDGETS.items():
        if k in st.session_state:
            st.session_state[k] = st.session_state[k]
        elif default is not None:
            st.session_state[k] = default


if __name__ == "__main__":
    main()
