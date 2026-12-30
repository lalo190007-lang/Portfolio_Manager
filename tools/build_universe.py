"""Genera las listas del universo amplio que usa la página Construir.

SE EJECUTA A MANO, de vez en cuando (p. ej. cada trimestre), NO al construir un portafolio:

    python tools/build_universe.py

Descarga membresías (Wikipedia, API pública de Nasdaq y listas curadas de ETFs/ADRs/FIBRAs), pide a Yahoo el
perfil y los datos de mercado de cada ticker (sector, industria, capitalización, liquidez, dividendo) y escribe
dos archivos en pmgr/universe_data/ con su fecha:

    lists.json  → qué tickers pertenece a cada lista (+ los que fallaron al generarla)
    meta.json   → clasificación y datos de mercado de cada ticker (foto de esa fecha)

La app solo lee esos archivos: la construcción nunca depende de una página externa para saber qué hay en el universo.
"""

from __future__ import annotations

import json
import os
import sys
import time
import warnings
from concurrent.futures import ThreadPoolExecutor
from datetime import date
from io import StringIO

import numpy as np
import pandas as pd
import requests
import yfinance as yf

warnings.filterwarnings("ignore")
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
OUT = os.path.join(ROOT, "pmgr", "universe_data")
H = {"User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64)", "Accept": "application/json, text/html"}
GICS_TO_YAHOO = {"Information Technology": "Technology", "Health Care": "Healthcare", "Financials": "Financial Services",
                 "Consumer Discretionary": "Consumer Cyclical", "Consumer Staples": "Consumer Defensive",
                 "Materials": "Basic Materials"}

# ─────────────────────────────────────────────────────────────
# LISTAS CURADAS (grupo → tickers). Lo que Yahoo no tenga se descarta y se reporta.
# ─────────────────────────────────────────────────────────────
ETF_GROUPS: dict[str, list[str]] = {
    "Índice EE. UU.": ("SPY VOO IVV SPLG VTI ITOT SCHB IWB SCHX OEF QQQ QQQM DIA IWM IJR VB SCHA MDY IJH VO IWR RSP "
                       "VUG VTV IWF IWD SCHG SCHV MGK IWP IWS IJK IJJ IJT IJS VV").split(),
    "Dividendos y factores": ("SCHD VIG VYM DGRO NOBL DVY SDY HDV SPYD SPHD QUAL MTUM USMV VLUE JEPI JEPQ").split(),
    "Sector": ("XLK XLF XLV XLE XLY XLP XLI XLB XLU XLC VGT VHT VFH VDE VOX VCR VDC VIS VAW VPU SMH SOXX IBB XBI KRE KBE "
               "XOP OIH ITB XHB XRT JETS ITA ARKK IGV SKYY HACK CIBR ICLN TAN LIT URA PAVE MOO XME GDX GDXJ SIL COPX").split(),
    "Bonos": ("AGG BND TLT IEF SHY IEI TIP SCHP LQD HYG JNK MUB BNDX EMB VCSH VCIT VGSH VGIT VGLT SHV BIL GOVT MBB BSV BIV "
              "FLOT USHY SPTL STIP VTIP EDV ZROZ").split(),
    "Oro y materias primas": "GLD IAU SLV GLDM PPLT PALL USO UNG DBC GSG DBA PDBC CPER BCI".split(),
    "Internacional": ("EFA VEA IEFA VWO EEM IEMG VXUS IXUS ACWI VT EWJ EWZ EWW EWY EWT EWG EWU EWC EWA EWH EWS EWQ EWI EWP "
                      "FXI MCHI KWEB INDA EPI VGK IEUR VPL AAXJ ILF ECH EPU ARGT EZA TUR EIDO THD VNM FLMX NORW EWD EWL").split(),
    "Cripto": "IBIT FBTC ETHA BITO GBTC ARKB BITB ETHE FETH".split(),
    "Bienes raíces": "VNQ IYR SCHH XLRE VNQI REM MORT RWR".split(),
    "México": "NAFTRAC.MX".split(),
}
ADRS = ("TSM BABA NVO ASML SAP TM SONY SHEL BP AZN NVS UL DEO HSBC TTE SNY GSK BHP RIO VALE PBR ITUB BBD ABEV SE JD PDD BIDU "
        "NIO LI XPEV NTES TCOM YUMC INFY WIT HDB IBN MUFG SMFG MFG TD RY BNS BMO CM ENB TRP CNQ SU CP CNI NTR WCN BAM MFC SLF "
        "TEVA CHKP NICE WIX CYBR MNDY ARM SPOT STLA RACE NXPI LYG BCS DB UBS ING SAN BBVA PHG E EQNR NOK ERIC VOD BTI RELX "
        "AMX TV KOF FMX CX PAC ASR OMAB BSMX BBAR GGAL YPF PAM CIB EC SQM BAP BVN CCU ENIC TX GGB SBS CIG ELP BRFS ERJ VIV "
        "TIMB STNE PAGS NU DLO MELI GLOB CPNG VTEX SHOP BNTX AMS ABB").split()
BMV_EXTRA = ("AC ALSEA ASURB BBAJIOO BIMBOA CEMEXCPO CUERVO GAPB GCARSOA1 GCC GFINBURO GFNORTEO GMEXICOB GRUMAB KIMBERA KOFUBL "
             "LABB LIVEPOL1 MEGACPO OMAB ORBIA PE&OLES PINFRA Q RA TLEVISACPO WALMEX AMXB BOLSAA CHDRAUIB FEMSAUBD GENTERA "
             "VESTA VOLARA ELEKTRA ARA AGUA CMOCTEZ LAMOSA MFRISCOA1 NEMAKA GISSAA SITES1A1 BBAJIO GAPB").split()
FIBRAS = ("FUNO11 FIBRAMQ12 FIBRAPL14 DANHOS13 FSHOP13 FMTY14 FNOVA17 FIBRAHD15 FIHO12 FINN13 FPLUS16 FSITES20 FHIPO14 EDUCA18 "
          "FIBRAEC15 TERRA13 FIBRAUP18 FCFE18 FIBRAEC FNCOT20 FSITES FIBRATC14 STORAGE18 FIBRAPL").split()


def _wiki(url: str, **kw) -> list[pd.DataFrame]:
    r = requests.get(url, headers=H, timeout=30)
    r.raise_for_status()
    return pd.read_html(StringIO(r.text), **kw)


def get_sp(url: str) -> dict[str, dict]:
    df = _wiki(url)[0]
    return {str(r["Symbol"]).replace(".", "-"): {"n": r["Security"], "s": GICS_TO_YAHOO.get(r["GICS Sector"], r["GICS Sector"]),
                                                  "i": r["GICS Sub-Industry"]} for _, r in df.iterrows()}


def get_nasdaq100() -> dict[str, dict]:
    r = requests.get("https://api.nasdaq.com/api/quote/list-type/nasdaq100", headers=H, timeout=30)
    r.raise_for_status()
    return {x["symbol"].replace(".", "-"): {"n": x["companyName"]} for x in r.json()["data"]["data"]["rows"]}


def get_ipc() -> dict[str, dict]:
    df = _wiki("https://en.wikipedia.org/wiki/Indice_de_Precios_y_Cotizaciones")[0]
    out = {}
    for _, r in df.iterrows():
        sym = str(r["Symbol"]).strip().replace(" ", "")
        if sym and sym != "nan":
            out[sym + ".MX"] = {"n": str(r["Name"])}
    return out


def _info(t: str) -> dict | None:
    for k in range(3):
        try:
            i = yf.Ticker(t).info
            if i and (i.get("quoteType") or i.get("longName") or i.get("shortName")):
                return i
        except Exception:
            time.sleep(1.5 * (k + 1))
    return None


# Campos de clasificación que NO deben perderse si Yahoo falla al regenerar (sector, industria, país, capitalización).
KEEP_FIELDS = ("s", "i", "c", "mc")


def carry_previous(meta: dict, prev: dict) -> list[str]:
    """Si en esta corrida Yahoo no dio un campo (límite de peticiones) pero el catálogo anterior sí lo tenía, se conserva el anterior.
    Solo rellena huecos: nunca pisa un dato nuevo. Devuelve los tickers que recuperaron algo."""
    kept = []
    for t, v in meta.items():
        old = prev.get(t)
        if not old:
            continue
        got = False
        for k in KEEP_FIELDS:
            if not v.get(k) and old.get(k):
                v[k] = old[k]
                got = True
        if got:
            kept.append(t)
    return kept


def fill_from_info(entry: dict, info: dict | None, fx: float, mx: bool) -> bool:
    """Completa SOLO lo que falta de una acción con el perfil de Yahoo (país de la sede, sector, industria, capitalización).
    El país es el que dice Yahoo, no se deduce de la lista (p. ej. STX es Singapur y ACN Irlanda, aunque estén en el S&P 500)."""
    if not info:
        return False
    changed = False
    for k, yk in (("s", "sector"), ("i", "industry"), ("c", "country")):
        if not entry.get(k) and info.get(yk):
            entry[k] = info[yk]
            changed = True
    if not entry.get("mc") and info.get("marketCap"):
        entry["mc"] = float(info["marketCap"]) / (fx if mx else 1.0)
        changed = True
    return changed


def fill_gaps(meta: dict, fx: float, pause: float = 1.0, rounds: int = 3) -> list[str]:
    """Reintenta, con pausas, el perfil de las acciones a las que les falta sector, país o capitalización (Yahoo limita las ráfagas, así
    que el primer intento masivo deja huecos). Devuelve los tickers que siguen incompletos."""
    def missing(t):
        v = meta[t]
        return v["t"] == "EQUITY" and (not v.get("s") or not v.get("c") or not v.get("mc"))
    for r in range(rounds):
        todo = [t for t in meta if missing(t)]
        if not todo:
            break
        print(f"  completando perfiles (ronda {r + 1}): {len(todo)}")
        for t in todo:
            time.sleep(pause)
            fill_from_info(meta[t], _info(t), fx, t.endswith(".MX"))
        pause *= 2
    return [t for t in meta if missing(t)]


def main() -> None:
    today = str(date.today())
    from pmgr.universe import UNIVERSE as BASE
    lists: dict[str, dict] = {}
    names: dict[str, str] = {}
    gics: dict[str, dict] = {}
    failed_src: dict[str, str] = {}

    def add(key, label, source, d):
        lists[key] = {"label": label, "source": source, "tickers": sorted(d)}
        for t, v in d.items():
            names.setdefault(t, v.get("n", ""))

    for key, label, fn, src in [
        ("sp500", "S&P 500", lambda: get_sp("https://en.wikipedia.org/wiki/List_of_S%26P_500_companies"), "Wikipedia"),
        ("sp400", "S&P 400 (medianas)", lambda: get_sp("https://en.wikipedia.org/wiki/List_of_S%26P_400_companies"), "Wikipedia"),
        ("nasdaq100", "Nasdaq 100", get_nasdaq100, "API pública de Nasdaq"),
        ("ipc", "BMV · S&P/BMV IPC", get_ipc, "Wikipedia"),
    ]:
        try:
            d = fn()
            if key in ("sp500", "sp400"):
                gics.update(d)
            add(key, label, src, d)
            print(f"{key}: {len(d)}")
        except Exception as e:
            failed_src[key] = str(e)[:120]
            print(f"{key}: FALLÓ {e}")
    # curadas
    etf_grp = {}
    for g, tl in ETF_GROUPS.items():
        for t in tl:
            etf_grp.setdefault(t, g)
    add("etfs", "ETFs principales (índices, sectores, bonos, oro, internacionales, cripto)", "Curada", {t: {} for t in etf_grp})
    add("adrs", "ADRs y empresas extranjeras listadas en EE. UU.", "Curada", {t: {} for t in dict.fromkeys(ADRS)})
    bmv = {t + ".MX": {} for t in dict.fromkeys(BMV_EXTRA)}
    bmv.update({t: {} for t in lists.get("ipc", {}).get("tickers", [])})
    add("bmv", "BMV · emisoras líquidas", "IPC (Wikipedia) + curada", bmv)
    add("fibras", "FIBRAs", "Curada", {t + ".MX": {} for t in dict.fromkeys(FIBRAS)})
    base = {t: {} for m in BASE.values() for t in m}
    add("base", "Universo base original (Bueno)", "Archivo original de la app", base)

    allt = sorted({t for L in lists.values() for t in L["tickers"]})
    print("tickers únicos:", len(allt))

    # 1) historial de 1 año con dividendos: liquidez y dividendo, y quién no tiene datos
    adv, dy, last, nrows = {}, {}, {}, {}
    fx = 19.5
    try:
        f = yf.download("USDMXN=X", period="5d", progress=False, auto_adjust=False)["Close"].dropna()
        fx = float(np.asarray(f).ravel()[-1])
    except Exception:
        pass
    print("USDMXN", round(fx, 4))
    for k in range(0, len(allt), 100):
        chunk = allt[k:k + 100]
        try:
            d = yf.download(chunk, period="1y", auto_adjust=False, actions=True, progress=False, threads=True, group_by="ticker")
        except Exception as e:
            print("lote falló", k, e)
            continue
        for t in chunk:
            try:
                x = d[t] if len(chunk) > 1 else d
                x = x.dropna(subset=["Close"])
            except Exception:
                continue
            nrows[t] = len(x)
            if len(x) < 20:
                continue
            c = float(x["Close"].iloc[-1])
            conv = 1.0 / fx if t.endswith(".MX") else 1.0
            adv[t] = float((x["Close"] * x["Volume"]).tail(63).mean()) * conv
            dy[t] = float(x["Dividends"].tail(252).sum() / c) if c > 0 else 0.0
            last[t] = c
        print(f"  historial {min(k + 100, len(allt))}/{len(allt)}")
    ok = [t for t in allt if t in last and nrows.get(t, 0) >= 120]
    no_data = [t for t in allt if t not in ok]
    print("con datos:", len(ok), "| sin datos suficientes:", len(no_data))

    # 2) perfil de Yahoo (sector, industria, país, tipo, capitalización)
    infos: dict[str, dict | None] = {}
    with ThreadPoolExecutor(max_workers=8) as ex:
        for n, (t, i) in enumerate(zip(ok, ex.map(_info, ok)), 1):
            infos[t] = i
            if n % 200 == 0:
                print(f"  perfiles {n}/{len(ok)}")

    meta: dict[str, dict] = {}
    for t in ok:
        i = infos.get(t) or {}
        qt = str(i.get("quoteType") or "").upper()
        is_etf = qt in ("ETF", "MUTUALFUND") or t in etf_grp
        mx = t.endswith(".MX")
        g = gics.get(t, {})
        sector = None if is_etf else (i.get("sector") or g.get("s"))
        industry = None if is_etf else (i.get("industry") or g.get("i"))
        mc = i.get("marketCap") or i.get("totalAssets")
        if mc and mx:
            mc = float(mc) / fx
        if t in etf_grp:
            cat_g = etf_grp[t]
        elif is_etf:
            cat_g = "Otros ETFs"
        else:
            cat_g = None
        if mx:
            market = "Fibras" if (t in set(lists["fibras"]["tickers"]) or (sector == "Real Estate" and "FIBRA" in t) or t.startswith(("FUNO", "FIBRA", "DANHOS", "FSHOP", "FMTY", "FNOVA", "FIHO", "FINN", "FPLUS", "FSITES", "FHIPO", "EDUCA", "FCFE", "TERRA", "STORAGE"))) else "Mexico"
        elif cat_g == "Bonos":
            market = "RentaFija"
        elif cat_g == "Cripto":
            market = "Criptos"
        elif cat_g == "Bienes raíces" or sector == "Real Estate":
            market = "Fibras"
        else:
            market = "USA"
        meta[t] = {"n": (i.get("longName") or i.get("shortName") or names.get(t) or t)[:60], "s": sector, "i": industry,
                   "c": i.get("country") or ("Mexico" if mx else None), "t": "ETF" if is_etf else "EQUITY",
                   "cat": (i.get("category") if is_etf else None), "g": cat_g, "m": market,
                   "mc": float(mc) if mc else None, "adv": round(adv[t]), "dy": round(dy[t], 5)}
    # Yahoo limita las ráfagas: lo que no respondió se recupera del catálogo anterior y luego se reintenta con pausas.
    path_meta = os.path.join(OUT, "meta.json")
    try:
        with open(path_meta, encoding="utf-8") as f:
            prev = json.load(f).get("tickers", {})
    except Exception:
        prev = {}
    kept = carry_previous(meta, prev)
    if kept:
        print("conservados del catálogo anterior (Yahoo no respondió):", len(kept))
    fill_gaps(meta, fx)
    no_sector = [t for t, v in meta.items() if v["t"] == "EQUITY" and not v["s"]]
    no_country = sorted(t for t, v in meta.items() if v["t"] == "EQUITY" and not v["c"])

    for L in lists.values():
        L["tickers"] = [t for t in L["tickers"] if t in meta]
    os.makedirs(OUT, exist_ok=True)
    with open(os.path.join(OUT, "lists.json"), "w", encoding="utf-8") as f:
        json.dump({"date": today, "failed_sources": failed_src, "no_data": sorted(no_data), "lists": lists}, f,
                  ensure_ascii=False, indent=1)
    with open(os.path.join(OUT, "meta.json"), "w", encoding="utf-8") as f:
        json.dump({"date": today, "fx_usdmxn": round(fx, 4), "tickers": dict(sorted(meta.items()))}, f, ensure_ascii=False,
                  separators=(",", ":"))
    print("\nListo.", {k: len(v["tickers"]) for k, v in lists.items()})
    print("Sin datos en Yahoo (descartados):", sorted(no_data))
    print("Acciones sin sector:", no_sector)
    print("Acciones sin país (saldrán como «Sin clasificar»):", no_country)


def repair() -> None:
    """Completa, con pausas, lo que falte del perfil de las acciones (sector, país, capitalización) sin tocar lo que ya está."""
    path = os.path.join(OUT, "meta.json")
    with open(path, encoding="utf-8") as f:
        data = json.load(f)
    meta = data["tickers"]
    before = {k: sum(1 for v in meta.values() if v["t"] == "EQUITY" and not v.get(k)) for k in ("s", "c", "mc")}
    left = fill_gaps(meta, data["fx_usdmxn"])
    with open(path, "w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, separators=(",", ":"))
    after = {k: sum(1 for v in meta.values() if v["t"] == "EQUITY" and not v.get(k)) for k in ("s", "c", "mc")}
    print("acciones sin sector/país/capitalización antes:", before, "| después:", after)
    print("siguen incompletas:", left)


if __name__ == "__main__":
    repair() if "--repair" in sys.argv else main()
