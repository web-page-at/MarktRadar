"""marketRadar server: Yahoo Finance data, background refresh, forecasts and live track record.

Python standard library only. Run `python server.py` (add `--open` to open the browser).
"""
from __future__ import annotations

import json
import math
import os
import re
import sqlite3
import sys
import threading
import time
import traceback
import webbrowser
import xml.etree.ElementTree as ET
from bisect import bisect_right
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timedelta, timezone
from email.utils import parsedate_to_datetime
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, quote, urlparse
from urllib.request import Request, urlopen

import ai
import model

ROOT = Path(__file__).resolve().parent
os.chdir(ROOT)
DB = ROOT / "marktradar.sqlite3"
REFRESH_SECONDS = 300
FULL_HISTORY_SECONDS = 6 * 3600
USER_AGENT = "Mozilla/5.0 (Windows NT 10.0; Win64; x64) marketRadar/2.1"

# cat: us | eu | index | commodity | crypto ;  unit is shown after the price (e.g. per ounce)
def _sym(name, exchange, color, mark, cat, cur="USD", unit=""):
    return {"name": name, "exchange": exchange, "color": color, "mark": mark, "cat": cat, "currency": cur, "unit": unit}


SYMBOLS = {
    # US stocks
    "NVDA": _sym("NVIDIA", "NASDAQ", "#76b900", "N", "us"),
    "MSFT": _sym("Microsoft", "NASDAQ", "#2478c3", "M", "us"),
    "AAPL": _sym("Apple", "NASDAQ", "#556068", "A", "us"),
    "AMZN": _sym("Amazon", "NASDAQ", "#f19a38", "a", "us"),
    "GOOGL": _sym("Alphabet (Google)", "NASDAQ", "#4285f4", "G", "us"),
    "META": _sym("Meta (Facebook)", "NASDAQ", "#0866ff", "M", "us"),
    "TSLA": _sym("Tesla", "NASDAQ", "#e82127", "T", "us"),
    "AVGO": _sym("Broadcom", "NASDAQ", "#c8323e", "B", "us"),
    "AMD": _sym("AMD", "NASDAQ", "#2c8a6e", "AMD", "us"),
    "NFLX": _sym("Netflix", "NASDAQ", "#b20710", "N", "us"),
    "PLTR": _sym("Palantir", "NASDAQ", "#3a3f44", "P", "us"),
    "COST": _sym("Costco", "NASDAQ", "#005daa", "C", "us"),
    "BRK-B": _sym("Berkshire Hathaway", "NYSE", "#2f5a48", "B", "us"),
    "JPM": _sym("JPMorgan Chase", "NYSE", "#6b4f34", "J", "us"),
    "V": _sym("Visa", "NYSE", "#1a1f71", "V", "us"),
    "LLY": _sym("Eli Lilly", "NYSE", "#d52b1e", "L", "us"),
    "WMT": _sym("Walmart", "NYSE", "#0071ce", "W", "us"),
    "KO": _sym("Coca-Cola", "NYSE", "#e41e2b", "KO", "us"),
    "XOM": _sym("ExxonMobil", "NYSE", "#ed1b2d", "X", "us"),
    "DIS": _sym("Disney", "NYSE", "#113ccf", "D", "us"),
    # Europe & Austria
    "SAP.DE": _sym("SAP", "XETRA", "#0a6ed1", "SAP", "eu", "EUR"),
    "SIE.DE": _sym("Siemens", "XETRA", "#009999", "S", "eu", "EUR"),
    "ALV.DE": _sym("Allianz", "XETRA", "#003781", "A", "eu", "EUR"),
    "MBG.DE": _sym("Mercedes-Benz", "XETRA", "#5f6b73", "M", "eu", "EUR"),
    "ASML.AS": _sym("ASML", "Amsterdam", "#10069f", "AS", "eu", "EUR"),
    "MC.PA": _sym("LVMH", "Paris", "#8a6d3b", "LV", "eu", "EUR"),
    "OMV.VI": _sym("OMV", "Wien", "#0b3d91", "O", "eu", "EUR"),
    "EBS.VI": _sym("Erste Group", "Wien", "#2870ed", "E", "eu", "EUR"),
    "VOE.VI": _sym("voestalpine", "Wien", "#00508c", "V", "eu", "EUR"),
    # Indices
    "^GSPC": _sym("S&P 500", "USA", "#3d4b57", "500", "index", "USD", "Punkte"),
    "^NDX": _sym("Nasdaq 100", "USA", "#3d4b57", "100", "index", "USD", "Punkte"),
    "^GDAXI": _sym("DAX", "Deutschland", "#3d4b57", "DAX", "index", "EUR", "Punkte"),
    "^ATX": _sym("ATX", "Österreich", "#3d4b57", "ATX", "index", "EUR", "Punkte"),
    "^STOXX50E": _sym("Euro Stoxx 50", "Eurozone", "#3d4b57", "50", "index", "EUR", "Punkte"),
    # Commodities (front-month futures)
    "GC=F": _sym("Gold", "Rohstoff", "#c9a227", "Au", "commodity", "USD", "je Unze"),
    "SI=F": _sym("Silber", "Rohstoff", "#9aa4ad", "Ag", "commodity", "USD", "je Unze"),
    "BZ=F": _sym("Öl (Brent)", "Rohstoff", "#3b3b3b", "Öl", "commodity", "USD", "je Barrel"),
    "CL=F": _sym("Öl (WTI)", "Rohstoff", "#4a4a4a", "WTI", "commodity", "USD", "je Barrel"),
    "NG=F": _sym("Erdgas", "Rohstoff", "#3f7fbf", "Gas", "commodity", "USD", "je MMBtu"),
    "HG=F": _sym("Kupfer", "Rohstoff", "#b87333", "Cu", "commodity", "USD", "je Pfund"),
    # Crypto & currencies
    "BTC-USD": _sym("Bitcoin", "Krypto", "#f7931a", "₿", "crypto"),
    "ETH-USD": _sym("Ethereum", "Krypto", "#627eea", "Ξ", "crypto"),
    "SOL-USD": _sym("Solana", "Krypto", "#9945ff", "◎", "crypto"),
    "EURUSD=X": _sym("Euro in Dollar", "Devisen", "#1f4e9c", "€$", "crypto", "USD", "pro Euro"),
}
MARKET = ["SPY", "^VIX", "^VIX3M"]

# ------------------------------------------------------------------ news sentiment
# Weighted lexicon with phrases and simple negation. Still crude, but far less
# noisy than counting single words ("cut" in "price cut" vs "job cuts" etc.).
_POS = {
    "beat": 2, "beats": 2, "tops": 2, "surpass": 2, "surpasses": 2, "record": 1.5, "upgrade": 2, "upgraded": 2,
    "outperform": 2, "raises": 1.5, "raised": 1.5, "boost": 1, "boosts": 1, "surge": 2, "surges": 2, "soar": 2,
    "soars": 2, "jump": 1.5, "jumps": 1.5, "rally": 1.5, "rallies": 1.5, "gain": 1, "gains": 1, "growth": 1,
    "strong": 1, "stronger": 1, "profit": 1, "profitable": 1, "wins": 1.5, "win": 1, "approval": 1.5,
    "approved": 1.5, "launch": 0.5, "launches": 0.5, "partnership": 1, "deal": 0.5, "demand": 0.5,
    "bullish": 2, "buy": 1, "optimistic": 1.5, "rebound": 1.5, "rebounds": 1.5, "expands": 1, "accelerates": 1,
    "steigt": 1.5, "gewinn": 1, "wachstum": 1, "rekord": 1.5, "stark": 1, "erhöht": 1, "übertrifft": 2,
}
_NEG = {
    "miss": 2, "misses": 2, "missed": 2, "downgrade": 2, "downgraded": 2, "underperform": 2, "cut": 1, "cuts": 1,
    "slash": 1.5, "slashes": 1.5, "fall": 1, "falls": 1.5, "drop": 1, "drops": 1.5, "plunge": 2.5, "plunges": 2.5,
    "tumble": 2, "tumbles": 2, "sink": 1.5, "sinks": 1.5, "slide": 1, "slides": 1, "loss": 1.5, "losses": 1.5,
    "lawsuit": 1.5, "sued": 1.5, "probe": 1.5, "investigation": 1.5, "antitrust": 1, "fine": 1, "fined": 1.5,
    "weak": 1.5, "weaker": 1.5, "warn": 1.5, "warns": 1.5, "warning": 1.5, "risk": 0.5, "risks": 0.5,
    "decline": 1, "declines": 1.5, "sell": 1, "selloff": 2, "sell-off": 2, "ban": 1.5, "bearish": 2,
    "recall": 1.5, "recalls": 1.5, "layoffs": 1, "bubble": 1, "fears": 1, "concern": 1, "concerns": 1,
    "delay": 1, "delays": 1, "halt": 1.5, "crash": 2.5, "slump": 2, "slumps": 2,
    "fällt": 1.5, "verlust": 1.5, "sinkt": 1.5, "senkt": 1, "schwach": 1.5, "klage": 1.5, "rückgang": 1,
}
_PHRASES = {
    "price target raised": 2, "raises guidance": 2.5, "raises outlook": 2.5, "record high": 2, "all-time high": 2,
    "better than expected": 2, "strong demand": 1.5, "buy rating": 1.5, "share buyback": 1.5, "stock split": 1,
    "price target cut": -2, "price target lowered": -2, "cuts guidance": -2.5, "lowers guidance": -2.5,
    "worse than expected": -2, "job cuts": -1, "sell rating": -1.5, "52-week low": -1.5, "under pressure": -1.5,
    "price cut": -0.5, "rate cut": 0.5,
}
_NEGATORS = {"not", "no", "never", "without", "fails", "failed", "despite", "nicht", "kein", "keine"}


# Important news: topics that typically move a price strongly (checked in this order).
_IMPORTANT = [
    ("Quartalszahlen", ("earnings", "quarterly results", "results beat", "results miss", "eps ", "revenue miss", "revenue beat",
                        "guidance", "raises outlook", "cuts outlook", "lowers outlook", "quartalszahlen")),
    ("Technik", ("quantum", "post-quantum", "network upgrade", "hard fork", "mainnet", "firedancer", "alpenglow",
                         "protocol upgrade", "upgrade goes live", "testnet", "staking")),
    ("Zulassung", ("fda", "etf", "approval", "approved", "approves", "clearance", "zulassung")),
    ("Übernahme", ("acquire", "acquisition", "merger", "takeover", "buyout", "to buy ", "übernahme", "fusion")),
    ("Recht/Behörden", ("sec ", "lawsuit", "sued", "probe", "investigation", "antitrust", "fined", "settlement", "sanction",
                        "regulator", "regulation", "ban ", "klage", "behörde")),
    ("Sicherheit/Ausfall", ("hack", "exploit", "breach", "outage", "halted", "attack", "stolen", "recall", "ausfall")),
    ("Notenbank/Wirtschaft", ("fed ", "federal reserve", "ecb", "rate cut", "rate hike", "interest rate", "inflation", "cpi ",
                              "tariff", "recession", "jobs report", "ezb", "zins")),
    ("Analysten", ("upgrade", "downgrade", "price target", "initiates coverage", "outperform", "underperform", "kursziel")),
    ("Management", ("ceo ", "resigns", "steps down", "appoints", "chief executive")),
    ("Insolvenz", ("bankruptcy", "chapter 11", "default", "insolvenz")),
]


def importance(title: str) -> str | None:
    text = f" {title.lower()} "
    if "price prediction" in text or "prediction:" in text:
        return None
    return next((name for name, words in _IMPORTANT if any(w in text for w in words)), None)


def sentiment(title: str) -> tuple[str, float]:
    text = title.lower()
    score = 0.0
    for phrase, w in _PHRASES.items():
        if phrase in text:
            score += w
            text = text.replace(phrase, " ")
    words = [w.strip(".,:;!?()[]\"'’‘“”") for w in text.split()]
    for i, w in enumerate(words):
        weight = _POS.get(w, 0) - _NEG.get(w, 0)
        if weight and any(p in _NEGATORS for p in words[max(0, i - 2):i]):
            weight = -0.6 * weight
        score += weight
    score = max(-1.0, min(1.0, score / 3))
    label = "Positive" if score >= 0.2 else "Negative" if score <= -0.2 else "Neutral"
    return label, round(score, 2)


# ------------------------------------------------------------------ database

def db() -> sqlite3.Connection:
    con = sqlite3.connect(DB, timeout=15)
    con.row_factory = sqlite3.Row
    return con


def init_db() -> None:
    with db() as con:
        con.execute("CREATE TABLE IF NOT EXISTS news (ticker TEXT, title TEXT, link TEXT, published TEXT, sentiment TEXT, captured TEXT, PRIMARY KEY(ticker,link))")
        cols = {r[1] for r in con.execute("PRAGMA table_info(news)")}
        if "score" not in cols:
            con.execute("ALTER TABLE news ADD COLUMN score REAL")
        con.execute("DROP TABLE IF EXISTS evaluations")  # never populated by v1; replaced by forecasts
        con.execute("""CREATE TABLE IF NOT EXISTS forecasts (
            ticker TEXT, asof TEXT, price REAL, p_up REAL, low REAL, high REAL, horizon INTEGER, version TEXT,
            created TEXT, target_day TEXT, actual REAL, up INTEGER, in_range INTEGER, evaluated TEXT,
            PRIMARY KEY(ticker, asof))""")
        con.execute("CREATE TABLE IF NOT EXISTS kv (key TEXT PRIMARY KEY, value TEXT, updated TEXT)")
        cols = {r[1] for r in con.execute("PRAGMA table_info(forecasts)")}
        if "news_tone" not in cols:
            con.execute("ALTER TABLE forecasts ADD COLUMN news_tone REAL")
        if "news_important" not in cols:
            con.execute("ALTER TABLE forecasts ADD COLUMN news_important INTEGER")


def kv_get(key: str):
    with db() as con:
        row = con.execute("SELECT value FROM kv WHERE key=?", (key,)).fetchone()
    return json.loads(row["value"]) if row else None


def kv_set(key: str, value) -> None:
    with db() as con:
        con.execute("INSERT OR REPLACE INTO kv VALUES(?,?,?)", (key, json.dumps(value), now_iso()))


def now_iso() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


# ------------------------------------------------------------------ Yahoo Finance

def http_get(url: str, timeout: int = 20, tries: int = 3) -> bytes:
    last: Exception | None = None
    for attempt in range(tries):
        try:
            req = Request(url, headers={"User-Agent": USER_AGENT, "Accept": "*/*"})
            with urlopen(req, timeout=timeout) as resp:
                return resp.read()
        except Exception as exc:  # network hiccups and Yahoo rate limits
            last = exc
            time.sleep(0.8 * (attempt + 1))
    raise RuntimeError(f"{url.split('?')[0]}: {last}")


def yahoo_chart(ticker: str, period: str, interval: str) -> tuple[dict, dict]:
    """Return (series, meta). series: lists day/t/o/h/l/c/rc/v, adjusted for splits and dividends."""
    url = (f"https://query1.finance.yahoo.com/v8/finance/chart/{quote(ticker, safe='-^')}"
           f"?range={period}&interval={interval}&events=div%2Csplits&includePrePost=false")
    payload = json.loads(http_get(url).decode("utf-8"))
    chart = payload.get("chart", {})
    if chart.get("error") or not chart.get("result"):
        raise RuntimeError(f"Yahoo returned no data for {ticker}.")
    result = chart["result"][0]
    meta = result.get("meta", {})
    stamps = result.get("timestamp") or []
    q = (result.get("indicators", {}).get("quote") or [{}])[0]
    adj = ((result.get("indicators", {}).get("adjclose") or [{}])[0] or {}).get("adjclose") or []

    def get(key: str, i: int):
        arr = q.get(key) or []
        return arr[i] if i < len(arr) else None

    s = {k: [] for k in ("day", "t", "o", "h", "l", "c", "rc", "v")}
    offset = int(meta.get("gmtoffset") or 0)
    for i, stamp in enumerate(stamps):
        close = get("close", i)
        if not close:
            continue
        a = adj[i] if i < len(adj) and adj[i] else close
        f = a / close
        s["day"].append((stamp + offset) // 86400)  # exchange-local calendar day
        s["t"].append(stamp)
        s["o"].append((get("open", i) or close) * f)
        s["h"].append((get("high", i) or close) * f)
        s["l"].append((get("low", i) or close) * f)
        s["c"].append(a)
        s["rc"].append(close)
        s["v"].append(float(get("volume", i) or 0))
    return s, meta


def merge_series(full: dict, recent: dict) -> dict:
    """Overlay recent daily bars onto the cached long history (by exchange day)."""
    if not recent["day"]:
        return full
    first = recent["day"][0]
    keep = [i for i, d in enumerate(full["day"]) if d < first]
    return {k: [full[k][i] for i in keep] + recent[k] for k in full}


def fetch_news(ticker: str) -> list[dict]:
    url = f"https://feeds.finance.yahoo.com/rss/2.0/headline?s={quote(ticker)}&region=US&lang=en-US"
    try:
        root = ET.fromstring(http_get(url, timeout=10, tries=2).decode("utf-8", "replace"))
    except Exception:
        return []
    out, seen = [], set()
    for item in root.findall(".//item"):
        title = re.sub(r"\s+", " ", (item.findtext("title") or "")).strip()
        link = (item.findtext("link") or "").strip()
        if not title or title.lower() in seen:
            continue
        seen.add(title.lower())
        try:
            when = parsedate_to_datetime((item.findtext("pubDate") or "").strip()).astimezone(timezone.utc).isoformat()
        except Exception:
            when = ""
        label, score = sentiment(title)
        out.append({"title": title, "link": link, "time": when, "source": "Yahoo Finance", "sentiment": label, "score": score,
                    "topic": importance(title)})
    out.sort(key=lambda n: n["time"], reverse=True)
    out = out[:8]
    with db() as con:
        con.executemany("INSERT OR IGNORE INTO news(ticker,title,link,published,sentiment,captured,score) VALUES(?,?,?,?,?,?,?)",
                        [(ticker, n["title"], n["link"], n["time"], n["sentiment"], now_iso(), n["score"]) for n in out if n["link"]])
    return out


# ------------------------------------------------------------------ state

_daily: dict[str, dict] = {}          # ticker -> {"series":..., "full_at": epoch}
_status = {"phase": "starting", "message": "Starting…", "error": None, "refreshing": False, "last_attempt": None}
_snapshot: dict | None = None
_model_state: dict | None = None
_universe: dict[str, dict] = {}    # latest daily series per ticker (for /api/history)
_live: dict[str, list] = {}         # every recalculated forecast of the last 48 h: [time, price, p_up, low, mid, high]
LIVE_KEEP_SECONDS = 48 * 3600
_live_rid: dict[str, str] = {}      # refresh in which each ticker's last live entry was written
_last_stocks: dict[str, dict] = {}  # last good entry per asset: shown (marked stale) if Yahoo fails for it once
_market_backup: dict[str, dict] = {}  # last good SPY / VIX / VIX3M closes: forecasts keep working if one fails


def attach_live(stocks: list[dict]) -> None:
    """Remember this recalculation and attach the previous one, so the page can show what changed."""
    now = int(time.time())
    for s in stocks:
        fc = s.get("forecast")
        if not fc:
            continue
        hist = [e for e in _live.get(s["ticker"], []) if now - e[0] <= LIVE_KEEP_SECONDS]
        entry = [now, s["price"], fc["p_up"], fc["low"], fc["mid"], fc["high"]]
        if hist and _live_rid.get(s["ticker"]) == _status["last_attempt"]:
            hist[-1] = entry  # same refresh published twice (old model first, then the new one)
        else:
            hist.append(entry)
        _live[s["ticker"]] = hist
        _live_rid[s["ticker"]] = _status["last_attempt"]
        prev = hist[-2] if len(hist) > 1 else None
        s["fcPrev"] = dict(zip(("t", "price", "p_up", "low", "mid", "high"), prev)) if prev else None
        s["fcCount"] = len(hist)
        s["fcAt"] = now


def live_payload(ticker: str) -> dict | None:
    rows = _live.get(ticker)
    return {"ticker": ticker, "cols": ["t", "price", "p_up", "low", "mid", "high"], "rows": rows} if rows else None
_wake = threading.Event()
_train_lock = threading.Lock()


def set_status(**kw) -> None:
    _status.update(kw)


def load_daily(ticker: str) -> dict:
    entry = _daily.get(ticker)
    try:
        if entry and time.time() - entry["full_at"] < FULL_HISTORY_SECONDS:
            recent, _ = yahoo_chart(ticker, "1mo", "1d")
            entry["series"] = merge_series(entry["series"], recent)
            return entry["series"]
        series, _ = yahoo_chart(ticker, "10y", "1d")
    except Exception:
        if entry:  # Yahoo hiccup: keep using the series from the last refresh
            return entry["series"]
        raise
    if len(series["c"]) < 300:
        raise RuntimeError(f"{ticker}: only {len(series['c'])} daily bars")
    _daily[ticker] = {"series": series, "full_at": time.time()}
    return series


def market_session(meta: dict) -> dict:
    period = (meta.get("currentTradingPeriod") or {}).get("regular") or {}
    start, end, now = period.get("start"), period.get("end"), time.time()
    is_open = bool(start and end and start <= now < end)
    return {"open": is_open, "start": start, "end": end}


def model_key(universe: dict) -> str:
    last = max(s["day"][-1] for s in universe.values())
    return f"{model.MODEL_VERSION}:{last}"


def ensure_model(universe: dict, spy: dict, vix: dict, vix3m: dict | None = None) -> dict | None:
    """Return a trained model for today's data; retrain once per trading day."""
    global _model_state
    key = model_key(universe)
    if _model_state and _model_state.get("key") == key:
        return _model_state
    stored = kv_get("model")
    if stored and stored.get("key") == key:
        _model_state = stored
        return stored
    with _train_lock:
        set_status(phase="training", message="Training forecast model…")
        t0 = time.time()
        state = model.train(universe, spy, vix, progress=lambda m: set_status(message=m), vix3m=vix3m,
                            cats={k: v["cat"] for k, v in SYMBOLS.items()})
        state["key"] = key
        state["trained_at"] = now_iso()
        state["train_seconds"] = round(time.time() - t0, 1)
        kv_set("model", state)
        _model_state = state
        print(f"Model trained in {state['train_seconds']}s · range coverage {state['metrics']['range']['coverage']:.1%} · "
              f"direction AUC {state['metrics']['direction']['auc']:.3f} · edge={state['edge']}")
        return state


def day_str(day: int) -> str:
    return (datetime(1970, 1, 1) + timedelta(days=day)).strftime("%Y-%m-%d")


def record_forecasts(stocks: list[dict], universe: dict, open_by_ticker: dict[str, bool]) -> None:
    """Store today's forecast per stock and score older ones whose horizon has passed.

    A forecast made on day D is scored against the close `horizon` trading days later.
    Each asset uses its own trading session: a bar that is still trading (crypto every day,
    Europe in the morning, futures overnight) is never used for scoring. A forecast dated on a
    day that later disappeared from the data (holiday or weekend bar) counts from the next bar.
    """
    with db() as con:
        for s in stocks:
            fc, series = s.get("forecast"), universe.get(s["ticker"])
            if not fc or not series:
                continue
            asof = day_str(series["day"][-1])
            con.execute("""INSERT INTO forecasts(ticker,asof,price,p_up,low,high,horizon,version,created,news_tone,news_important) VALUES(?,?,?,?,?,?,?,?,?,?,?)
                           ON CONFLICT(ticker,asof) DO UPDATE SET price=excluded.price,p_up=excluded.p_up,low=excluded.low,
                           high=excluded.high,created=excluded.created,version=excluded.version,news_tone=excluded.news_tone,
                           news_important=max(coalesce(forecasts.news_important,0),excluded.news_important)
                           WHERE forecasts.evaluated IS NULL""",
                        (s["ticker"], asof, s["price"], fc["p_up"], fc["low"], fc["high"], fc["horizon"], model.MODEL_VERSION, now_iso(),
                         s.get("newsTone"), len(s.get("newsImportant") or [])))
        # Every run checks all saved forecasts against the final closes, so a score is corrected
        # when Yahoo revises a close, and a forecast scored too early is opened again.
        days_by: dict[str, list[str]] = {}
        for row in con.execute("SELECT * FROM forecasts").fetchall():
            t = row["ticker"]
            series = universe.get(t)
            if not series:
                continue
            days = days_by.setdefault(t, [day_str(d) for d in series["day"]])
            target = bisect_right(days, row["asof"]) - 1 + row["horizon"]
            complete = len(days) - (1 if open_by_ticker.get(t, True) else 0)
            key = (t, row["asof"])
            if row["evaluated"] and target < complete - 10:
                continue  # settled; a later split would otherwise distort old scores
            if target >= complete or target < 1:
                if row["evaluated"] and target >= complete:
                    con.execute("UPDATE forecasts SET target_day=NULL, actual=NULL, up=NULL, in_range=NULL, evaluated=NULL WHERE ticker=? AND asof=?", key)
                continue
            actual = series["rc"][target]
            if not (0.5 < actual / row["price"] < 2):  # split or bad data: never scored
                if not row["evaluated"]:
                    con.execute("UPDATE forecasts SET evaluated=?, target_day=? WHERE ticker=? AND asof=?", (now_iso(), days[target], *key))
                continue
            if row["evaluated"] and row["target_day"] == days[target] and row["actual"] is not None and abs(row["actual"] - actual) <= 1e-9 * actual:
                continue
            con.execute("UPDATE forecasts SET target_day=?, actual=?, up=?, in_range=?, evaluated=? WHERE ticker=? AND asof=?",
                        (days[target], actual, int(actual > row["price"]), int(row["low"] <= actual <= row["high"]),
                         row["evaluated"] or now_iso(), *key))


def track_record() -> dict:
    with db() as con:
        rows = con.execute("SELECT * FROM forecasts WHERE actual IS NOT NULL ORDER BY asof DESC").fetchall()
        open_count = con.execute("SELECT COUNT(*) FROM forecasts WHERE evaluated IS NULL").fetchone()[0]

    def summarise(items):
        n = len(items)
        if not n:
            return {"n": 0}
        brier = sum((r["p_up"] - r["up"]) ** 2 for r in items) / n
        dir_hits = sum((r["p_up"] > 0.5) == bool(r["up"]) for r in items)
        return {"n": n, "range_hits": sum(r["in_range"] for r in items), "range_rate": round(sum(r["in_range"] for r in items) / n, 3),
                "dir_hits": dir_hits, "dir_rate": round(dir_hits / n, 3),
                "up_rate": round(sum(r["up"] for r in items) / n, 3), "brier": round(brier, 4)}

    by = {}
    for r in rows:
        by.setdefault(r["ticker"], []).append(r)
    # Forward test of the news mood: did assets with positive headlines rise more often than those with negative ones?
    keys = rows[0].keys() if rows else []
    toned = [r for r in rows if "news_tone" in keys and r["news_tone"] is not None]
    # The tone is the average of up to 8 headline scores, so it rarely gets far from 0: split by sign.
    pos = [r["up"] for r in toned if r["news_tone"] >= 0.05]
    neg = [r["up"] for r in toned if r["news_tone"] <= -0.05]
    news = {"n_pos": len(pos), "n_neg": len(neg), "n_neutral": len(toned) - len(pos) - len(neg),
            "up_after_pos": round(sum(pos) / len(pos), 3) if pos else None,
            "up_after_neg": round(sum(neg) / len(neg), 3) if neg else None}
    imp = [r for r in rows if "news_important" in keys and r["news_important"] is not None]
    news["important"] = {"n_with": sum(1 for r in imp if r["news_important"] > 0), "n_without": sum(1 for r in imp if r["news_important"] == 0),
                         "range_with": round(sum(r["in_range"] for r in imp if r["news_important"] > 0) / max(1, sum(1 for r in imp if r["news_important"] > 0)), 3),
                         "range_without": round(sum(r["in_range"] for r in imp if r["news_important"] == 0) / max(1, sum(1 for r in imp if r["news_important"] == 0)), 3)}
    return {"overall": summarise(rows), "pending": open_count, "news": news,
            "by_ticker": {t: summarise(v) for t, v in by.items()}}


def chart_series(daily: dict, intraday: dict | None) -> dict:
    """Small chart data for the overview: last month (sparklines) and intraday (1T/1W).
    Longer daily views load the full history per asset on demand (/api/history)."""
    pts = lambda s, idx: [[s["t"][i], float(f"{s['c'][i]:.5g}")] for i in idx]
    n = len(daily["c"])
    out = {"1M": pts(daily, range(max(0, n - 22), n))}
    if intraday and intraday["c"]:
        m, last_day = len(intraday["c"]), intraday["day"][-1]
        out["1T"] = pts(intraday, [i for i, d in enumerate(intraday["day"]) if d == last_day])
        step = max(1, math.ceil(m / 130))  # 24-hour markets have 4x more bars: keep ~130 points
        out["1W"] = pts(intraday, sorted(set(range(0, m, step)) | {m - 1}))
    else:
        out["1T"], out["1W"] = [], pts(daily, range(max(0, n - 5), n))
    return out


def _ema(a: list[float], n: int) -> list[float]:
    k, e, out = 2 / (n + 1), a[0], []
    for v in a:
        e = v * k + e * (1 - k)
        out.append(e)
    return out


def _sd(a: list[float]) -> float:
    m = sum(a) / len(a)
    return math.sqrt(sum((x - m) ** 2 for x in a) / max(1, len(a) - 1))


def price_levels(daily: dict, price: float, k: int = 5, look: int = 252, per_side: int = 3) -> list[dict]:
    """Support and resistance levels from the last 12 months of daily highs and lows.

    A pivot is a daily high (low) that is the highest (lowest) of the k bars before and after it.
    Pivots that lie close together (within about half a day's typical move) form one level; the
    number of pivots in it is its strength ("touches"). A former resistance that was broken counts
    as support and vice versa, so highs and lows are clustered together. The 52-week high and low
    are always levels. Prices are unadjusted, like the price on the page.
    """
    c, rc, t = daily["c"], daily["rc"], daily["t"]
    n = len(c)
    if n < 60 or not price:
        return []
    f = [rc[i] / c[i] if c[i] else 1.0 for i in range(n)]
    hi = [daily["h"][i] * f[i] for i in range(n)]
    lo = [daily["l"][i] * f[i] for i in range(n)]
    start = max(k, n - look)
    pts = []
    for j in range(start, n - k):
        if hi[j] == max(hi[j - k:j + k + 1]):
            pts.append((hi[j], j, None))
        if lo[j] == min(lo[j - k:j + k + 1]):
            pts.append((lo[j], j, None))
    yh = max(range(n - look if n > look else 0, n), key=lambda i: hi[i])
    yl = min(range(n - look if n > look else 0, n), key=lambda i: lo[i])
    pts += [(hi[yh], yh, "52w-high"), (lo[yl], yl, "52w-low")]
    # the last days are not confirmed pivots yet: their high and low are the short-term levels
    rh = max(range(n - 10, n), key=lambda i: hi[i])
    rl = min(range(n - 10, n), key=lambda i: lo[i])
    pts += [(hi[rh], rh, "10d-high"), (lo[rl], rl, "10d-low")]
    lr = [math.log(rc[i] / rc[i - 1]) for i in range(max(1, n - 60), n) if rc[i] > 0 and rc[i - 1] > 0]
    tol = min(0.03, max(0.006, 0.6 * _sd(lr))) if len(lr) > 5 else 0.01
    pts.sort(key=lambda p: p[0])
    clusters: list[list] = []
    for p in pts:
        if clusters and p[0] / clusters[-1][0][0] - 1 <= tol:
            clusters[-1].append(p)
        else:
            clusters.append([p])
    levels = []
    for cl in clusters:
        tags = {p[2] for p in cl if p[2]}
        tag = next((x for x in ("52w-high", "52w-low", "10d-high", "10d-low") if x in tags), None)
        level = hi[yh] if tag == "52w-high" else lo[yl] if tag == "52w-low" else sum(p[0] for p in cl) / len(cl)
        touches = len({p[1] for p in cl})
        side = "R" if level > price else "S"
        levels.append({"p": float(f"{level:.6g}"), "side": side, "touches": touches, "tag": tag,
                       "last": t[max(p[1] for p in cl)], "dist_pct": round((level / price - 1) * 100, 2)})
    above = sorted([l for l in levels if l["side"] == "R"], key=lambda l: l["p"])
    below = sorted([l for l in levels if l["side"] == "S"], key=lambda l: -l["p"])
    keep = lambda side: [l for i, l in enumerate(side) if i == 0 or l["touches"] >= 2 or l["tag"]][:per_side]
    return keep(above) + keep(below)


def level_chance(fc: dict | None, level: float, above: bool) -> float | None:
    """Chance that the price closes beyond `level` in 5 trading days, read from the forecast's
    calibrated quantiles (10/25/50/75/90 %); normal tails beyond the 80 % range."""
    if not fc or not level:
        return None
    qs = [(math.log(fc["low"]), 0.10), (math.log(fc["low50"]), 0.25), (math.log(fc["mid"]), 0.50),
          (math.log(fc["high50"]), 0.75), (math.log(fc["high"]), 0.90)]
    x = math.log(level)
    s = (qs[4][0] - qs[0][0]) / 2.5631 or 1e-9
    phi = lambda v: 0.5 * (1 + math.erf(v / math.sqrt(2)))
    if x <= qs[0][0]:
        cdf = 0.10 * phi((x - qs[2][0]) / s) / phi((qs[0][0] - qs[2][0]) / s)
    elif x >= qs[4][0]:
        cdf = 1 - 0.10 * (1 - phi((x - qs[2][0]) / s)) / (1 - phi((qs[4][0] - qs[2][0]) / s))
    else:
        for (x0, p0), (x1, p1) in zip(qs, qs[1:]):
            if x0 <= x <= x1:
                cdf = p0 + (p1 - p0) * ((x - x0) / (x1 - x0) if x1 > x0 else 0)
                break
    return round(1 - cdf if above else cdf, 3)


def analytics(daily: dict, price: float, change: float, ref: dict | None, seven: bool) -> dict | None:
    """Key figures from the full daily history (adjusted closes) and the live price.

    Returns over calendar periods (1 week … 5 years) use the last close on or before the
    start date, so they are exact for every asset (crypto trades 7 days, stocks 5).
    Indicators (RSI, MACD, averages, Bollinger) use the last 12 months of daily closes.
    """
    t, c = daily["t"], daily["c"]
    if len(c) < 30:
        return None
    P, now = price or c[-1], t[-1]

    def back(days: float):
        i = bisect_right(t, now - days * 86400) - 1
        return (P / c[i] - 1) * 100 if i >= 0 and c[i] > 0 and now - t[0] >= days * 86400 * 0.98 else None

    year_start = datetime(datetime.fromtimestamp(now, timezone.utc).year, 1, 1, tzinfo=timezone.utc).timestamp()
    iy = bisect_right(t, year_start - 1) - 1
    i0 = bisect_right(t, now - 365.25 * 86400)
    pairs = [(day, v) for day, v in zip(daily["day"][i0:], c[i0:]) if v > 0]
    d = [v for _, v in pairs]
    if len(d) < 30:
        return None
    n = len(d)
    lr = [math.log(d[i] / d[i - 1]) for i in range(1, n)]
    vd = _sd(lr[-20:])
    ann = math.sqrt(365 if seven else 252)
    peak, mdd = d[0], 0.0
    for v in d:
        peak = max(peak, v)
        mdd = min(mdd, v / peak - 1)
    ch = [d[i] - d[i - 1] for i in range(1, n)]
    g = sum(max(x, 0) for x in ch[:14]) / 14
    l = sum(max(-x, 0) for x in ch[:14]) / 14
    for x in ch[14:]:
        g, l = (g * 13 + max(x, 0)) / 14, (l * 13 + max(-x, 0)) / 14
    rsi = 100.0 if l == 0 else 100 - 100 / (1 + g / l)
    e12, e26 = _ema(d, 12), _ema(d, 26)
    macd = [a - b for a, b in zip(e12, e26)]
    sig = _ema(macd, 9)
    sma = lambda k: sum(d[-k:]) / k if n >= k else None
    s20, s50, s200, sd20 = sma(20), sma(50), sma(200), _sd(d[-20:])
    bbU, bbL = s20 + 2 * sd20, s20 - 2 * sd20
    hi, lo = max(max(d), P), min(min(d), P)
    beta = corr = None
    if ref:
        rm = dict(zip(ref["day"], ref["c"]))
        a, b, prev = [], [], None
        for day, v in pairs:
            r = rm.get(day)
            if r is None or r <= 0:
                continue
            if prev:
                a.append(math.log(v / prev[0]))
                b.append(math.log(r / prev[1]))
            prev = (v, r)
        if len(a) > 40:
            ma, mb = sum(a) / len(a), sum(b) / len(b)
            cv = sum((x - ma) * (y - mb) for x, y in zip(a, b))
            va, vb = sum((x - ma) ** 2 for x in a), sum((y - mb) ** 2 for y in b)
            if va > 0 and vb > 0:
                beta, corr = cv / vb, cv / math.sqrt(va * vb)
    # Average true range (Wilder, 14 days) on unadjusted prices, like the price shown
    rc, hh, ll = daily["rc"], daily["h"], daily["l"]
    fac = [rc[i] / c[i] if c[i] else 1.0 for i in range(len(c))]
    trs = [max(hh[i] * fac[i] - ll[i] * fac[i], abs(hh[i] * fac[i] - rc[i - 1]), abs(ll[i] * fac[i] - rc[i - 1]))
           for i in range(max(1, len(c) - 260), len(c))]
    atr = sum(trs[:14]) / 14 if len(trs) >= 14 else None
    for x in trs[14:]:
        atr = (atr * 13 + x) / 14
    out = {"P": P, "atr": atr, "atrPct": atr / P * 100 if atr and P else None, "w1": back(7), "m1": back(30.44), "m3": back(91.3), "ytd": (P / c[iy] - 1) * 100 if iy >= 0 else None,
           "y1": back(365.25), "y3": back(3 * 365.25), "y5": back(5 * 365.25),
           "volDay": vd * 100, "volA": vd * ann * 100, "mdd": mdd * 100, "rsi": rsi, "macd": macd[-1], "macdSig": sig[-1],
           "hist": macd[-1] - sig[-1], "s20": s20, "s50": s50, "s200": s200, "bbU": bbU, "bbL": bbL,
           "pb": (P - bbL) / ((bbU - bbL) or 1), "hi": hi, "lo": lo, "pos52": (P - lo) / ((hi - lo) or 1),
           "beta": beta, "corr": corr, "dist200": (P / s200 - 1) * 100 if s200 else None,
           "dist50": (P / s50 - 1) * 100 if s50 else None, "todayX": abs(change) / (vd * 100) if vd > 0 else None}
    return {k: (float(f"{v:.6g}") if isinstance(v, float) else v) for k, v in out.items()}


def safe_name(ticker: str) -> str:
    return re.sub(r"[^A-Za-z0-9]", "_", ticker)


def history_payload(ticker: str) -> dict | None:
    """Full daily history (timestamps + closes) so the chart can be moved back in time."""
    s = _universe.get(ticker)
    if not s:
        return None
    return {"ticker": ticker, "t": s["t"], "c": [float(f"{x:.5g}") for x in s["c"]]}


def build_stock(ticker: str, daily: dict, intraday: tuple[dict, dict] | None, news: list[dict], state: dict | None,
                spy: dict, vix: dict, vix3m: dict | None = None, ref: dict | None = None) -> dict:
    meta_info = SYMBOLS[ticker]
    iseries, imeta = intraday if intraday else (None, {})
    price = float(imeta.get("regularMarketPrice") or daily["rc"][-1])
    if not 0.6 < price / daily["rc"][-1] < 1.6:  # a broken quote must not reach the forecast
        print(f"{ticker}: implausible live price {price} vs. close {daily['rc'][-1]}; using the close")
        price = float(daily["rc"][-1])
    prev = imeta.get("previousClose")
    if not prev:
        prev = daily["rc"][-2] if len(daily["rc"]) > 1 else price
    change = (price / prev - 1) * 100 if prev else 0.0
    fc = model.forecast(state, ticker, daily, spy, vix, price, vix3m, meta_info["cat"]) if state else None
    rated = [n["score"] for n in news[:8]]
    now_ts = datetime.now(timezone.utc)
    fresh = [n for n in news if n.get("topic") and n.get("time")
             and (now_ts - datetime.fromisoformat(n["time"])).total_seconds() < 86400]
    year = daily["rc"][-252:]
    session = market_session(imeta) if imeta else {"open": False, "start": None, "end": None}
    levels = price_levels(daily, price)
    for lv in levels:  # chance to close beyond the level in 5 trading days (from the calibrated range)
        lv["chance5"] = level_chance(fc, lv["p"], lv["side"] == "R")
    an = analytics(daily, price, change, ref if ref is not daily else None, meta_info["cat"] == "crypto" and ticker != "EURUSD=X")
    return {
        "ticker": ticker, **meta_info, "at": now_iso(), "price": round(price, 5 if price < 20 else 2), "prevClose": round(float(prev), 5 if price < 20 else 2), "change": round(change, 3), "dayHigh": imeta.get("regularMarketDayHigh"), "dayLow": imeta.get("regularMarketDayLow"),
        "yearHigh": float(f"{max(year):.6g}"), "yearLow": float(f"{min(year):.6g}"), "marketTime": imeta.get("regularMarketTime"),
        "open": session["open"], "sessionStart": session["start"], "sessionEnd": session["end"],
        "forecast": fc, "news": news[:6], "newsTone": round(sum(rated) / len(rated), 2) if rated else None,
        "newsImportant": [{"topic": n["topic"], "title": n["title"], "time": n["time"]} for n in fresh[:3]],
        "an": an, "levels": levels, "chart": chart_series(daily, iseries),
    }


def refresh() -> None:
    global _snapshot
    set_status(refreshing=True, last_attempt=now_iso(), message="Loading Yahoo Finance data…")
    tickers = list(SYMBOLS) + MARKET
    universe, errors = {}, {}
    with ThreadPoolExecutor(max_workers=8) as pool:
        daily_jobs = {t: pool.submit(load_daily, t) for t in tickers}
        intra_jobs = {t: pool.submit(yahoo_chart, t, "5d", "15m") for t in SYMBOLS}
        news_jobs = {t: pool.submit(fetch_news, t) for t in SYMBOLS}
        for t, job in daily_jobs.items():
            try:
                universe[t] = job.result()
            except Exception as exc:
                errors[t] = str(exc)
        intraday = {}
        for t, job in intra_jobs.items():
            try:
                intraday[t] = job.result()
            except Exception as exc:
                errors.setdefault(t, f"intraday: {exc}")
        news = {t: (job.result() if not job.exception() else []) for t, job in news_jobs.items()}
    for t, e in errors.items():
        print(f"{t}: {e}")
    stocks_data = {t: universe[t] for t in SYMBOLS if t in universe}
    global _universe
    _universe = stocks_data
    if not stocks_data:
        raise RuntimeError("Yahoo Finance is unavailable or returned no price data.")
    for t in MARKET:
        if t in universe:
            _market_backup[t] = {"day": universe[t]["day"], "c": universe[t]["c"]}
        elif t in _market_backup:
            print(f"{t}: using the saved series")
            universe[t] = _market_backup[t]
    spy = dict(zip(universe["SPY"]["day"], universe["SPY"]["c"])) if "SPY" in universe else {}
    vix = dict(zip(universe["^VIX"]["day"], universe["^VIX"]["c"])) if "^VIX" in universe else {}
    vix3m = dict(zip(universe["^VIX3M"]["day"], universe["^VIX3M"]["c"])) if "^VIX3M" in universe else {}
    session = market_session(next(iter(intraday.values()))[1]) if intraday else {"open": False}

    def publish(state):
        global _snapshot
        stocks = []
        for t in SYMBOLS:
            if t not in stocks_data:
                continue
            try:
                stocks.append(build_stock(t, stocks_data[t], intraday.get(t), news.get(t, []), state, spy, vix, vix3m,
                                          stocks_data.get("^GSPC")))
            except Exception as exc:
                print(f"{t}: build failed: {exc}")
        if state:
            attach_live(stocks)
            record_forecasts(stocks, stocks_data, {x["ticker"]: x["open"] for x in stocks})
        for x in stocks:
            _last_stocks[x["ticker"]] = x
        have = {x["ticker"] for x in stocks}
        for t in SYMBOLS:  # keep the list complete: last good data, clearly marked as not current
            if t not in have and t in _last_stocks:
                stocks.append({**_last_stocks[t], "stale": True, "open": False})
        order = list(SYMBOLS)
        stocks.sort(key=lambda x: order.index(x["ticker"]))
        metrics = state["metrics"] if state else None
        _snapshot = {
            "mode": "live", "provider": "Yahoo Finance", "updated_at": now_iso(), "market": session,
            "stocks": stocks, "missing": sorted(set(SYMBOLS) - {x["ticker"] for x in stocks if not x.get("stale")}),
            "model": {"ready": bool(state), "version": model.MODEL_VERSION, "horizon": model.HORIZON, "month": model.MONTH,
                      "trained_at": state.get("trained_at") if state else None, "samples": state.get("trained_on") if state else None,
                      "metrics": {k: v for k, v in metrics.items() if k != "per_stock"} if metrics else None,
                      "features": model.FEATURE_NAMES},
            "track": track_record(),
            "disclaimer": "Quotes may be delayed. Experimental model; not investment advice.",
        }
        kv_set("snapshot", _snapshot)
        kv_set("live", _live)  # local server: the 48-hour forecast history survives a restart

    state = _model_state if _model_state and spy and vix else None
    if spy and vix:
        stored = _model_state or kv_get("model")
        if stored and stored.get("version") != model.MODEL_VERSION:
            stored = None
        if stored and stored.get("key") != model_key(stocks_data):
            publish(stored)  # show fresh prices with yesterday's model while retraining
        try:
            state = ensure_model(stocks_data, spy, vix, vix3m)
        except Exception as exc:
            traceback.print_exc()
            state = stored
            set_status(error=f"Model training failed: {exc}")
    publish(state)
    set_status(phase="ready", message="Up to date", error=None, refreshing=False)


def refresh_loop() -> None:
    while True:
        try:
            refresh()
        except Exception as exc:
            traceback.print_exc()
            set_status(phase="error" if not _snapshot else "ready", error=str(exc), refreshing=False,
                       message="Data refresh failed; showing last saved data" if _snapshot else "Data refresh failed")
        _wake.wait(REFRESH_SECONDS)
        _wake.clear()


# ------------------------------------------------------------------ HTTP

class Handler(SimpleHTTPRequestHandler):
    extensions_map = {**SimpleHTTPRequestHandler.extensions_map, ".webmanifest": "application/manifest+json", ".svg": "image/svg+xml", ".js": "text/javascript"}
    _last_force = 0.0

    def log_message(self, fmt, *args):
        first, second = (str(args[0]) if args else ""), (str(args[1]) if len(args) > 1 else "")
        if "/api/" in first or second.startswith(("4", "5")) or first.startswith(("4", "5")):
            sys.stderr.write("%s - %s\n" % (self.log_date_time_string(), fmt % args))

    def send_json(self, payload: dict, code: int = 200) -> None:
        body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        self.send_response(code)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Cache-Control", "no-store")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def end_headers(self):
        path = urlparse(self.path).path
        if not path.startswith("/api/"):
            self.send_header("Cache-Control", "no-cache")
            self.send_header("X-Content-Type-Options", "nosniff")
        super().end_headers()

    def do_GET(self):
        url = urlparse(self.path)
        if url.path == "/api/overview":
            if parse_qs(url.query).get("force") and time.time() - Handler._last_force > 30 and not _status["refreshing"]:
                Handler._last_force = time.time()
                _wake.set()
            status = {k: _status[k] for k in ("phase", "message", "error", "refreshing", "last_attempt")}
            if _snapshot:
                age = (datetime.now(timezone.utc) - datetime.fromisoformat(_snapshot["updated_at"])).total_seconds()
                return self.send_json({**_snapshot, "status": status, "age_seconds": round(age), "stale": age > REFRESH_SECONDS * 3})
            return self.send_json({"mode": "loading" if _status["phase"] != "error" else "unavailable", "status": status}, 503)
        if url.path in ("/api/stamp", "/api/stamp.json"):
            status = {k: _status[k] for k in ("phase", "refreshing")}
            return self.send_json({"updated_at": (_snapshot or {}).get("updated_at"), "status": status})
        if url.path == "/api/model":
            st = _model_state or kv_get("model")
            if not st:
                return self.send_json({"ready": False}, 503)
            return self.send_json({k: st[k] for k in ("version", "trained_at", "trained_on", "metrics", "alpha", "edge", "train_seconds") if k in st})
        if url.path.startswith("/api/live/"):
            name = url.path.rsplit("/", 1)[-1].removesuffix(".json")
            ticker = next((t for t in _live if safe_name(t) == name), None)
            payload = live_payload(ticker) if ticker else None
            return self.send_json(payload) if payload else self.send_json({"error": "unknown"}, 404)
        if url.path.startswith("/api/history/"):
            name = url.path.rsplit("/", 1)[-1].removesuffix(".json")
            ticker = next((t for t in _universe if safe_name(t) == name), None)
            payload = history_payload(ticker) if ticker else None
            return self.send_json(payload) if payload else self.send_json({"error": "unknown"}, 404)
        if url.path == "/api/health":
            return self.send_json({"ok": True, "status": _status})
        if url.path.endswith((".py", ".sqlite3", ".bat")) or "/." in url.path or url.path.startswith(("/__pycache__", "/.venv")):
            return self.send_error(404)
        return super().do_GET()


def main() -> None:
    global _snapshot, _model_state
    init_db()
    _snapshot = kv_get("snapshot")  # last saved data: the page is usable instantly after a restart
    _model_state = kv_get("model")
    _live.update(kv_get("live") or {})
    _last_stocks.update({x["ticker"]: x for x in (_snapshot or {}).get("stocks", []) if not x.get("stale")})
    if _model_state and _model_state.get("version") != model.MODEL_VERSION:
        _model_state = None
    if _snapshot and (_snapshot.get("model") or {}).get("version") != model.MODEL_VERSION:
        _snapshot = None
    threading.Thread(target=refresh_loop, daemon=True, name="refresh").start()
    host = os.environ.get("HOST", "127.0.0.1")
    port = int(os.environ.get("PORT", "8000"))
    server = ThreadingHTTPServer((host, port), Handler)
    url = f"http://localhost:{port}"
    print(f"marketRadar is running at {url}" + (f" (listening on {host})" if host != "127.0.0.1" else ""))
    print("Data refreshes every 5 minutes in the background. Press Ctrl+C to stop.")
    if "--open" in sys.argv:
        threading.Timer(0.8, lambda: webbrowser.open(url)).start()
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nStopped.")


STATIC_FILES = ["index.html", "sw.js", "manifest.webmanifest", "icon.svg"]
STATIC_REFRESH_SECONDS = 300  # self-renewing GitHub Actions chain during market hours


def build_static(out_dir: Path, state_dir: Path) -> None:
    """One refresh without a web server, written as a static site (GitHub Pages).

    State (trained model + saved forecasts) lives as small JSON files in `state_dir`
    so the track record survives between runs.
    """
    global DB, _snapshot, _model_state
    import shutil
    state_dir.mkdir(parents=True, exist_ok=True)
    DB = state_dir / "_build.sqlite3"
    DB.unlink(missing_ok=True)
    init_db()
    model_file, forecast_file = state_dir / "model.json", state_dir / "forecasts.json"
    if model_file.exists():
        stored = json.loads(model_file.read_text(encoding="utf-8"))
        if stored.get("version") == model.MODEL_VERSION:
            kv_set("model", stored)
            _model_state = stored
    live_file = state_dir / "live.json"
    if live_file.exists():
        try:
            _live.update(json.loads(live_file.read_text(encoding="utf-8")))
        except ValueError:
            pass
    backup_file = state_dir / "backup.json"
    if backup_file.exists():
        try:
            b = json.loads(backup_file.read_text(encoding="utf-8"))
            _market_backup.update(b.get("market", {}))
            _last_stocks.update(b.get("stocks", {}))
        except ValueError:
            pass
    if forecast_file.exists():
        rows = json.loads(forecast_file.read_text(encoding="utf-8"))
        with db() as con:
            for r in rows:
                con.execute(f"INSERT OR REPLACE INTO forecasts({','.join(r)}) VALUES({','.join('?' * len(r))})", list(r.values()))
    refresh()
    if not _snapshot:
        raise RuntimeError("No data could be loaded.")
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "api").mkdir(exist_ok=True)
    for name in STATIC_FILES:
        shutil.copy2(ROOT / name, out_dir / name)
    # background AI analysis (GitHub Models): a few assets per run, each about once a day
    ai_file = state_dir / "ai.json"
    try:
        ai_store = json.loads(ai_file.read_text(encoding="utf-8")) if ai_file.exists() else {}
    except ValueError:
        ai_store = {}
    try:
        ai.run(_snapshot["stocks"], ai_store, ai.token_from_env())
    except Exception as e:  # the site must never fail because of the AI part
        print(f"AI analysis failed: {e}")
    closes = {t: (d["day"], d["c"]) for t, d in _universe.items() if d and d.get("c")}
    for st_ in _snapshot["stocks"]:
        a_ = ai_store.get("by", {}).get(st_["ticker"])
        st_["ai"] = ai.summary(a_) if a_ else None
    _snapshot["aiTrack"] = ai.score(ai_store, closes)
    snap = {**_snapshot, "static": True, "refresh_seconds": STATIC_REFRESH_SECONDS,
            "status": {"phase": "ready", "message": "Up to date", "error": None, "refreshing": False, "last_attempt": now_iso()}}
    (out_dir / "api" / "overview").write_text(json.dumps(snap, ensure_ascii=False, separators=(",", ":")), encoding="utf-8")
    # The page polls this tiny file and downloads the overview only when something changed.
    (out_dir / "api" / "stamp.json").write_text(json.dumps({"updated_at": snap["updated_at"]}), encoding="utf-8")
    st = _model_state or {}
    (out_dir / "api" / "model").write_text(json.dumps({k: st[k] for k in ("version", "trained_at", "trained_on", "metrics", "alpha", "edge", "train_seconds") if k in st}), encoding="utf-8")
    (out_dir / "api" / "history").mkdir(exist_ok=True)
    for t in _universe:
        (out_dir / "api" / "history" / f"{safe_name(t)}.json").write_text(json.dumps(history_payload(t), separators=(",", ":")), encoding="utf-8")
    (out_dir / "api" / "ai").mkdir(exist_ok=True)
    for t, a_ in ai_store.get("by", {}).items():
        (out_dir / "api" / "ai" / f"{safe_name(t)}.json").write_text(json.dumps(a_, ensure_ascii=False, separators=(",", ":")), encoding="utf-8")
    ai_file.write_text(json.dumps(ai_store, ensure_ascii=False, separators=(",", ":")), encoding="utf-8")
    (out_dir / ".nojekyll").write_text("")
    if _model_state:
        model_file.write_text(json.dumps(_model_state), encoding="utf-8")
    with db() as con:
        rows = [dict(r) for r in con.execute("SELECT * FROM forecasts ORDER BY asof, ticker")]
    forecast_file.write_text(json.dumps(rows, indent=0), encoding="utf-8")
    live_file.write_text(json.dumps(_live, separators=(",", ":")), encoding="utf-8")
    backup_file.write_text(json.dumps({"market": _market_backup, "stocks": _last_stocks}, ensure_ascii=False, separators=(",", ":")), encoding="utf-8")
    (out_dir / "api" / "live").mkdir(exist_ok=True)
    for t in _live:
        payload = live_payload(t)
        if payload:
            (out_dir / "api" / "live" / f"{safe_name(t)}.json").write_text(json.dumps(payload, separators=(",", ":")), encoding="utf-8")
    try:
        DB.unlink(missing_ok=True)
    except OSError:
        pass
    print(f"Static site written to {out_dir} · {len(snap['stocks'])} stocks · {len(rows)} saved forecasts")


if __name__ == "__main__":
    if "--build" in sys.argv:
        args = sys.argv[1:]
        out = Path(args[args.index("--build") + 1]).resolve()
        state = Path(args[args.index("--state") + 1]).resolve() if "--state" in args else out.parent / "state"
        build_static(out, state)
    else:
        main()
