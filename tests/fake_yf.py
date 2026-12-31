"""yfinance falso y determinista para las pruebas de páginas completas, sin depender de la red ni del reloj.
Los tickers .MX cotizan en MXN (escala ~10x), USDMXN=X es una caminata aleatoria alrededor de 19.5."""
import hashlib, re, os
import numpy as np
import pandas as pd
import yfinance as yf

TODAY = pd.Timestamp("2026-12-29")          # martes
_CACHE = {}


def _seed(t):
    return int(hashlib.md5(t.encode()).hexdigest()[:8], 16)


def _series(t, n=1600):
    if t in _CACHE:
        return _CACHE[t]
    s = _seed(t)
    rng = np.random.default_rng(s)
    idx = pd.bdate_range(end=TODAY, periods=n)
    if t == "USDMXN=X":
        base, vol, drift = 19.5, 0.005, 0.0
    else:
        base = 20 + (s % 400)
        if t.upper().endswith(".MX"):
            base *= 10
        vol, drift = 0.008 + (s % 7) * 0.003, 0.0003
        if t.upper().startswith("GBM"):
            vol, drift = 0.0004, 0.00028
    r = rng.normal(drift, vol, n)
    close = base * np.exp(np.cumsum(r) - np.cumsum(r)[-1] * 0)  # ~ base escala
    close = close / close[-1] * base
    df = pd.DataFrame({
        "Open": close * (1 + rng.normal(0, 0.002, n)), "High": close * 1.01, "Low": close * 0.99,
        "Close": close, "Volume": rng.integers(1_000_000, 9_000_000, n).astype(float)}, index=idx)
    _CACHE[t] = df
    return df


def _slice(df, period=None, start=None, end=None):
    if start is not None:
        df = df[df.index >= pd.Timestamp(start)]
    if end is not None:
        df = df[df.index < pd.Timestamp(end)]
    if period:
        m = re.match(r"(\d+)(d|mo|y)$", period)
        if period == "ytd":
            df = df[df.index >= pd.Timestamp(TODAY.year, 1, 1)]
        elif period == "max":
            pass
        elif m:
            n, u = int(m.group(1)), m.group(2)
            days = {"d": 1, "mo": 21, "y": 252}[u] * n
            df = df.tail(days)
    return df


def _intraday(t):
    base = float(_series(t)["Close"].iloc[-1])
    rng = np.random.default_rng(_seed(t) + 1)
    idx = pd.date_range(TODAY + pd.Timedelta(hours=9, minutes=30), periods=240, freq="1min", tz="America/New_York")
    c = base * np.exp(np.cumsum(rng.normal(0, 0.0004, 240)))
    return pd.DataFrame({"Open": c, "High": c, "Low": c, "Close": c, "Volume": 1000.0}, index=idx)


def fake_download(tickers, period=None, interval="1d", start=None, end=None, auto_adjust=True,
                  prepost=False, progress=False, threads=True, group_by="column", **kw):
    tl = [tickers] if isinstance(tickers, str) else list(tickers)
    if isinstance(tickers, str) and " " in tickers:
        tl = tickers.split()
    frames = {}
    for t in tl:
        if t.startswith("NOPE") or t in os.environ.get("FAKE_MISSING", "").split(","):
            continue
        d = _intraday(t) if interval != "1d" else _slice(_series(t), period, start, end)
        if d.empty:
            continue
        frames[t] = d
    if not frames:
        return pd.DataFrame()
    out = pd.concat(frames, axis=1)          # (ticker, field)
    out = out.swaplevel(0, 1, axis=1).sort_index(axis=1)
    out.columns.names = ["Price", "Ticker"]
    return out


class _FI:
    def __init__(self, t):
        d = _series(t)["Close"]
        self.last_price = float(d.iloc[-1]) * 1.004
        self.previous_close = float(d.iloc[-1])
        self.currency = "MXN" if t.upper().endswith(".MX") else "USD"
        self.year_high = float(d.max()); self.year_low = float(d.min())

    def __getitem__(self, k):
        return getattr(self, k)


class FakeTicker:
    def __init__(self, t):
        self.ticker = t
        d = _series(t)["Close"]
        mx = t.upper().endswith(".MX")
        px = float(d.iloc[-1]) * 1.004
        self.fast_info = _FI(t)
        self.info = {
            "longName": f"{t} Inc", "sector": "Technology", "industry": "Software", "country": "United States",
            "currentPrice": px, "regularMarketPrice": px, "previousClose": float(d.iloc[-1]),
            "regularMarketPreviousClose": float(d.iloc[-1]), "open": px, "dayHigh": px * 1.01, "dayLow": px * 0.99,
            "fiftyTwoWeekHigh": float(d.tail(252).max()), "fiftyTwoWeekLow": float(d.tail(252).min()),
            "marketCap": 5e10, "trailingPE": 20.0, "forwardPE": 18.0, "beta": 1.1, "quoteType": "EQUITY",
            "currency": "MXN" if mx else "USD", "financialCurrency": "MXN" if mx else "USD",
            "targetMeanPrice": px * 1.15, "targetHighPrice": px * 1.4, "targetLowPrice": px * 0.8,
            "numberOfAnalystOpinions": 12, "recommendationKey": "buy", "dividendRate": px * 0.02,
            "ebitda": 1e9, "totalRevenue": 5e9, "freeCashflow": 4e8, "totalCash": 2e8, "totalDebt": 3e8,
            "trailingEps": 3.2, "forwardEps": 3.6, "returnOnEquity": 0.18, "profitMargins": 0.12,
        }
        self.splits = pd.Series(dtype=float, index=pd.DatetimeIndex([], tz="America/New_York"))
        self.dividends = pd.Series(dtype=float, index=pd.DatetimeIndex([], tz="America/New_York"))
        self.calendar = {}
        self.news = []
        self.recommendations = None
        self.actions = pd.DataFrame()

    def history(self, period=None, start=None, end=None, interval="1d", auto_adjust=True, **kw):
        if self.ticker.startswith("NOPE") or self.ticker in os.environ.get("FAKE_MISSING", "").split(","):
            return pd.DataFrame()
        d = _slice(_series(self.ticker), period, start, end).copy()
        d["Dividends"] = 0.0; d["Stock Splits"] = 0.0
        d.index = d.index.tz_localize("America/Mexico_City")
        return d


def install():
    yf.download = fake_download
    yf.Ticker = FakeTicker
