"""Genera la foto de valuación por sector que usa «Rendimiento esperado por análisis» (página Construir).

SE EJECUTA A MANO, de vez en cuando (p. ej. cada trimestre), junto con build_universe.py:

    python tools/build_sector_valuation.py            # pide a Yahoo el P/E adelantado de cada acción del catálogo
    python tools/build_sector_valuation.py info.pkl   # o lo calcula desde un archivo ya descargado {ticker: info}

Escribe pmgr/universe_data/sector_valuation.json: mediana del P/E adelantado por (región, sector) y por región, con su fecha.
Se pide con pocos hilos y pausas porque Yahoo bloquea (429) si se piden cientos de fichas seguidas."""

from __future__ import annotations

import json
import os
import pickle
import sys
import time
import warnings
from concurrent.futures import ThreadPoolExecutor
from datetime import date

warnings.filterwarnings("ignore")
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from pmgr import estimates  # noqa: E402

OUT = os.path.join(ROOT, "pmgr", "universe_data")


def _fetch(t: str):
    import yfinance as yf
    time.sleep(0.25)
    for k in range(4):
        try:
            i = yf.Ticker(t).info or {}
            if len(i) > 5:
                return t, i
        except Exception:
            pass
        time.sleep(3 + 4 * k)
    return t, None


def main() -> None:
    with open(os.path.join(OUT, "meta.json"), encoding="utf-8") as f:
        meta = json.load(f)["tickers"]
    if len(sys.argv) > 1:
        with open(sys.argv[1], "rb") as f:
            infos = pickle.load(f)
    else:
        infos = {}
        with ThreadPoolExecutor(max_workers=3) as ex:
            for n, (t, i) in enumerate(ex.map(_fetch, [t for t, v in meta.items() if v.get("t") == "EQUITY"]), 1):
                infos[t] = i
                if n % 100 == 0:
                    print(n, flush=True)
    rows = [{"ticker": t, "type": meta[t].get("t"), "sector": (i or {}).get("sector") or meta[t].get("s"),
             "fwd_pe": (i or {}).get("forwardPE")} for t, i in infos.items() if t in meta]
    med = estimates.compute_sector_valuation(rows)
    with open(os.path.join(OUT, "sector_valuation.json"), "w", encoding="utf-8") as f:
        json.dump({"date": str(date.today()), "source": "Yahoo Finance (forwardPE), mediana por región y sector; "
                   f"solo P/E entre {estimates.PE_MIN:g} y {estimates.PE_MAX:g}", "medians": med}, f, indent=1, ensure_ascii=False)
    print(f"{len(med)} grupos → sector_valuation.json")


if __name__ == "__main__":
    main()
