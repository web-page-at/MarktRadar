"""Background AI analysis for marketRadar - runs in GitHub Actions, GitHub only.

Each asset gets a fresh analysis about once a day:
  1. News are collected from Google News (thousands of sources, German and English, last 14 days)
     plus the Yahoo Finance headlines already loaded for the page.
  2. A GitHub Models chat model (free with the repository's GITHUB_TOKEN, permission `models: read`)
     gets these headlines together with the marketRadar data and a detailed analyst prompt, and
     answers with a structured JSON analysis incl. a Kaufen / Halten / Verkaufen rating.
  3. Every rating is stored with the price at that time and scored later (did the price really
     go up after KAUFEN / down after VERKAUFEN?), so the page can show how good the AI really is.

Python standard library only. Free tier limits (Dec 2026): large models about 50 requests/day,
small ones about 150/day, 8000 input tokens per request - the budget below stays inside them.
"""
from __future__ import annotations

import html
import json
import os
import re
import time
import urllib.error
import urllib.parse
import urllib.request
from bisect import bisect_right
from datetime import datetime, timedelta, timezone
from email.utils import parsedate_to_datetime
from xml.etree import ElementTree

ENDPOINT = "https://models.github.ai/inference/chat/completions"
MODELS = ["openai/gpt-4.1", "openai/gpt-4.1-mini"]  # second one when the daily limit of the first is used up
DAILY_CAP = 45              # analyses per day (GitHub Models free tier: ~50/day for large models)
PER_RUN = 2                 # analyses per update run (keeps each run short)
MAX_AGE_H = 20              # an analysis older than this is renewed
FAIL_PAUSE_H = 3            # after a failed call, other assets come first for this long
FAIL_PAUSE_ALL_MIN = 60     # a run with only failed calls pauses the AI for this long
NEWS_DAYS = 14
UA = "Mozilla/5.0 (Windows NT 10.0; Win64; x64) marketRadar/2.1"
RATINGS = ("KAUFEN", "HALTEN", "VERKAUFEN")
CONF = ("niedrig", "mittel", "hoch")


# ---------------------------------------------------------------- news
def _get(url: str, timeout: int = 15) -> bytes:
    req = urllib.request.Request(url, headers={"User-Agent": UA, "Accept-Language": "de,en;q=0.8"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return r.read()


def google_news(query: str, lang: str = "de") -> list[dict]:
    """Headlines from Google News search (RSS). Each item: title, source, time (ISO), link."""
    loc = {"de": "hl=de&gl=DE&ceid=DE:de", "en": "hl=en-US&gl=US&ceid=US:en"}[lang]
    url = f"https://news.google.com/rss/search?q={urllib.parse.quote(query + f' when:{NEWS_DAYS}d')}&{loc}"
    try:
        root = ElementTree.fromstring(_get(url))
    except (urllib.error.URLError, TimeoutError, OSError, ElementTree.ParseError):
        return []
    out = []
    for it in root.iter("item"):
        title = html.unescape(it.findtext("title") or "").strip()
        src = (it.findtext("source") or "").strip()
        if src and title.endswith(" - " + src):
            title = title[: -len(src) - 3].strip()
        try:
            when = parsedate_to_datetime(it.findtext("pubDate") or "").astimezone(timezone.utc)
        except (TypeError, ValueError):
            continue
        if title:
            out.append({"title": title[:220], "source": src or "Google News", "time": when.isoformat(), "link": it.findtext("link") or ""})
    return out


def queries(stock: dict) -> list[tuple[str, str]]:
    name, t, cat = stock["name"], stock["ticker"], stock.get("cat")
    if t.endswith("=X"):
        return [("Euro Dollar Kurs EZB Fed", "de"), ("EUR/USD outlook", "en")]
    if cat == "crypto":
        return [(f"{name} Krypto", "de"), (f"{name} crypto", "en"), (f"{name} price prediction analysis", "en")]
    if cat == "index":
        return [(f"{name} Börse Ausblick", "de"), (f"{name} stock market outlook", "en")]
    if cat == "commodity":
        return [(f"{name} Preis Prognose", "de"), (f"{name} price outlook", "en")]
    return [(f'"{name}" Aktie', "de"), (f'"{name}" stock', "en"), (f'"{name}" analyst price target', "en")]


def _norm(title: str) -> str:
    return re.sub(r"[^a-z0-9äöüß]+", " ", title.lower()).strip()[:80]


def gather(stock: dict, limit: int = 30) -> list[dict]:
    """Newest headlines about one asset from Google News and Yahoo, without duplicates."""
    items = []
    for q, lang in queries(stock):
        items += google_news(q, lang)
        time.sleep(0.5)
    items += [{"title": n["title"], "source": n.get("source") or "Yahoo Finance", "time": n.get("time"), "link": n.get("link") or ""}
              for n in stock.get("news") or [] if n.get("time")]
    cutoff = datetime.now(timezone.utc) - timedelta(days=NEWS_DAYS)
    seen, out = set(), []
    for n in sorted(items, key=lambda n: n["time"], reverse=True):
        k = _norm(n["title"])
        if k in seen or datetime.fromisoformat(n["time"]) < cutoff:
            continue
        seen.add(k)
        out.append(n)
    return out[:limit]


# ---------------------------------------------------------------- prompt
def _num(x: float | None, d: int = 2) -> str:
    if x is None:
        return "—"
    return f"{x:,.{d}f}".replace(",", "X").replace(".", ",").replace("X", ".")


def _pct(x: float | None) -> str:
    return "—" if x is None else ("+" if x >= 0 else "−") + _num(abs(x), 1) + " %"


SYSTEM = """Du bist ein sorgfältiger, unabhängiger Finanzanalyst. Du schreibst für Privatanleger ohne Fachwissen auf Deutsch: klar, kurz, ehrlich, Fachbegriffe kurz erklärt.

GRUNDLAGE
- Du hast KEINE eigene Websuche. Deine Quellen sind: (1) die nummerierten aktuellen Schlagzeilen (aus Google News mit tausenden Quellen und Yahoo Finance, jeweils mit Datum und Medium), (2) die statistischen marketRadar-Daten, (3) dein Hintergrundwissen.
- Hintergrundwissen ist veraltet: Nutze es nur für Zusammenhänge (Geschäftsmodell, Branche, typische Treiber) und kennzeichne es mit „(Hintergrund)“. Aktuelle Zahlen, Kursziele und Termine NUR aus den Schlagzeilen oder Daten.
- Erfinde nichts. Wenn etwas aus den Schlagzeilen nicht hervorgeht, schreib „nicht bekannt“. Verweise auf Schlagzeilen mit ihrer Nummer.

VORGEHEN
1. Lies alle Schlagzeilen. Ordne sie: Unternehmens-/Projektnachrichten, Zahlen und Ausblick, Analysten (Ratings, Kursziele), Technik/Upgrades, Regulierung/Recht, Makro (Zinsen, Inflation, Konjunktur), Stimmung. Achte auf Datum und Seriosität des Mediums; Werbung, Clickbait und Influencer-Prognosen sind unzuverlässig.
2. Lies die marketRadar-Daten: Trend (1 Woche bis 1 Jahr), Abstand zu Hoch/Tief und 200-Tage-Schnitt, RSI, Schwankung, Widerstände/Unterstützungen, statistischer Prognosebereich. Wichtig: Der Bereich traf im 10-Jahres-Test in rund 8 von 10 Fällen; die Richtung ist statistisch kaum vorhersagbar.
3. Wäge Bull- und Bear-Argumente ab. Prüfe Kursprognosen aus den Schlagzeilen gegen den statistischen Bereich: Liegt eine Prognose weit außerhalb, sag ehrlich, was dafür passieren müsste.
4. Gib eine Einschätzung im Stil eines Analysten-Ratings, getrennt für kurzfristig (1–4 Wochen) und mittelfristig (6–12 Monate). Bei unklarer Lage: HALTEN mit niedriger Konfidenz statt eine Richtung zu erzwingen. „hoch“ nur bei klarer, mehrfach belegter Nachrichtenlage.

ANTWORT: nur ein JSON-Objekt mit genau diesen Feldern:
{
 "fazit": "3–4 Sätze: Lage, wichtigster Treiber, Einschätzung kurz- und mittelfristig",
 "lage": "2–3 Sätze: Was bewegt den Kurs gerade?",
 "stimmung": "positiv" | "gemischt" | "negativ",
 "neu": [ {"nr": Nummer der Schlagzeile, "text": "was passiert ist, 1 Satz", "art": "Fakt"|"Meinung"|"Spekulation", "wirkung": "positiv"|"negativ"|"neutral"} ]  (die 4–8 wichtigsten),
 "bull": ["3–5 stärkste Argumente für steigende Kurse, je 1 Satz, mit (Nr. X) wo belegt"],
 "bear": ["3–5 stärkste Argumente für fallende Kurse, je 1 Satz, mit (Nr. X) wo belegt"],
 "termine": [ {"datum": "TT.MM.JJJJ oder ungefähr", "ereignis": "...", "nr": Nummer oder null} ]  (nur belegte oder als Schätzung markierte, max. 5),
 "prognosen": [ {"nr": Nummer, "aussage": "Ziel und Zeitraum", "glaubwuerdigkeit": "hoch"|"mittel"|"niedrig", "kommentar": "1 Satz, Vergleich mit dem statistischen Bereich"} ]  (nur aus den Schlagzeilen, sonst leer),
 "szenarien": [ {"name": "positiv"|"neutral"|"negativ", "spanne": "Kursspanne in 1 Monat", "wahrscheinlichkeit": Zahl, "ausloeser": "1 Satz"} ]  (genau 3, Summe 100; Spannen am statistischen Monatsbereich orientieren, Abweichungen begründen),
 "kurzfristig": {"urteil": "KAUFEN"|"HALTEN"|"VERKAUFEN", "konfidenz": "niedrig"|"mittel"|"hoch", "begruendung": "2–3 Sätze", "aendert_sich_wenn": "1 Satz mit konkreter Marke oder Ereignis"},
 "mittelfristig": {"urteil": ..., "konfidenz": ..., "begruendung": ..., "aendert_sich_wenn": ...},
 "risiken": ["2–4 Risiken, auch unwahrscheinliche mit großer Wirkung"]
}"""


def user_prompt(stock: dict, news: list[dict]) -> str:
    s, a, f = stock, stock.get("an") or {}, stock.get("forecast") or {}
    cur = "Pkt." if s.get("cat") == "index" else ("€" if s.get("currency") == "EUR" else "$")
    v = lambda x: "—" if x is None else f"{_num(x, 2 if x >= 1 else 4)} {cur}"
    lv = s.get("levels") or []
    lines = [
        f"WERT: {s['name']} ({s['ticker']}, {s.get('exchange') or ''}), Anlageklasse {s.get('cat')}. Heute: {datetime.now(timezone.utc):%d.%m.%Y %H:%M} UTC.",
        "", "MARKETRADAR-DATEN (aus Tageskursen):",
        f"- Kurs {v(s.get('price'))}, heute {_pct(s.get('change'))}",
        f"- 1 Woche {_pct(a.get('w1'))}, 1 Monat {_pct(a.get('m1'))}, 3 Monate {_pct(a.get('m3'))}, seit Jahresbeginn {_pct(a.get('ytd'))}, 1 Jahr {_pct(a.get('y1'))}",
        f"- 12-Monats-Hoch {v(a.get('hi'))}, -Tief {v(a.get('lo'))}; Abstand 200-Tage-Schnitt {_pct(a.get('dist200'))}; RSI {_num(a.get('rsi'), 0)}; Schwankung {_num(a.get('volA'), 0)} % pro Jahr",
        "- Widerstände: " + ("; ".join(f"{v(l['p'])} ({_pct(l['dist_pct'])})" for l in lv if l["side"] == "R") or "—"),
        "- Unterstützungen: " + ("; ".join(f"{v(l['p'])} ({_pct(l['dist_pct'])})" for l in lv if l["side"] == "S") or "—"),
    ]
    if f:
        lines.append(f"- Statistischer Bereich 5 Handelstage (80 %): {v(f.get('low'))} – {v(f.get('high'))}, Mitte {v(f.get('mid'))}")
        m = f.get("month") or {}
        if m:
            lines.append(f"- Statistischer Bereich 1 Monat (80 %): {v(m.get('low'))} – {v(m.get('high'))}, Mitte {v(m.get('mid'))}")
        lines.append(f"- Richtungsmodell: {round(f.get('p_up', .5) * 100)} % Chance auf höheren Kurs in 5 Tagen (im Test nur schwaches Signal)")
        if f.get("event"):
            d = datetime(1970, 1, 1) + timedelta(days=f["event"]["guess"])
            lines.append(f"- Quartalszahlen o. Ä. vermutlich um den {d:%d.%m.%Y} (aus dem Vorjahr geschätzt)")
    lines += ["", f"SCHLAGZEILEN (neueste zuerst, letzte {NEWS_DAYS} Tage):"]
    for i, n in enumerate(news, 1):
        lines.append(f"[{i}] {n['time'][:10]} · {n['source']}: {n['title']}")
    if not news:
        lines.append("(keine gefunden)")
    return "\n".join(lines)


# ---------------------------------------------------------------- model call
class Limit(Exception):
    pass


def call(messages: list[dict], token: str, model: str) -> dict:
    body = json.dumps({"model": model, "messages": messages, "temperature": 0.3, "max_tokens": 3000,
                       "response_format": {"type": "json_object"}}).encode()
    req = urllib.request.Request(ENDPOINT, data=body, headers={
        "Authorization": f"Bearer {token}", "Content-Type": "application/json", "Accept": "application/json", "User-Agent": UA})
    try:
        with urllib.request.urlopen(req, timeout=180) as r:
            raw = r.read()
    except urllib.error.HTTPError as e:
        msg = e.read()[:300].decode(errors="replace")
        if e.code in (429, 403):
            raise Limit(f"{model}: HTTP {e.code} {msg}")
        raise RuntimeError(f"{model}: HTTP {e.code} {msg}")
    try:
        d = json.loads(raw)
        choice = d["choices"][0]
    except (ValueError, KeyError, IndexError, TypeError):
        raise RuntimeError(f"{model}: unexpected reply ({len(raw)} bytes): {raw[:300].decode(errors='replace')!r}")
    text = (choice.get("message") or {}).get("content") or ""
    fin = choice.get("finish_reason")
    a, b = text.find("{"), text.rfind("}")
    if a < 0 or b < a:
        raise RuntimeError(f"{model}: no JSON in answer (finish={fin}, {len(text)} chars): {text[:200]!r}")
    try:
        return json.loads(text[a:b + 1])
    except ValueError as e:
        raise RuntimeError(f"{model}: broken JSON (finish={fin}, {len(text)} chars): {e}")


def clean(raw: dict, news: list[dict]) -> dict:
    """Check the answer: known ratings only, references resolved to real links, nothing missing."""
    def ref(nr):
        try:
            n = news[int(nr) - 1]
            return {"quelle": n["source"], "datum": n["time"][:10], "link": n["link"]}
        except (TypeError, ValueError, IndexError):
            return {}

    def rating(r):
        r = r if isinstance(r, dict) else {}
        u = str(r.get("urteil", "")).upper()
        k = str(r.get("konfidenz", "")).lower()
        return {"urteil": u if u in RATINGS else "HALTEN", "konfidenz": k if k in CONF else "niedrig",
                "begruendung": str(r.get("begruendung", ""))[:600], "aendert_sich_wenn": str(r.get("aendert_sich_wenn", ""))[:300]}

    lst = lambda k, n=6: [str(x)[:300] for x in (raw.get(k) or []) if x][:n]
    out = {
        "fazit": str(raw.get("fazit", ""))[:900], "lage": str(raw.get("lage", ""))[:600],
        "stimmung": raw.get("stimmung") if raw.get("stimmung") in ("positiv", "gemischt", "negativ") else "gemischt",
        "neu": [{**ref(x.get("nr")), "text": str(x.get("text", ""))[:300], "art": x.get("art", ""), "wirkung": x.get("wirkung", "neutral")}
                for x in (raw.get("neu") or []) if isinstance(x, dict) and x.get("text")][:8],
        "bull": lst("bull"), "bear": lst("bear"), "risiken": lst("risiken", 4),
        "termine": [{**ref(x.get("nr")), "datum": str(x.get("datum", ""))[:40], "ereignis": str(x.get("ereignis", ""))[:200]}
                    for x in (raw.get("termine") or []) if isinstance(x, dict) and x.get("ereignis")][:5],
        "prognosen": [{**ref(x.get("nr")), "aussage": str(x.get("aussage", ""))[:200], "glaubwuerdigkeit": x.get("glaubwuerdigkeit", "niedrig"),
                       "kommentar": str(x.get("kommentar", ""))[:300]} for x in (raw.get("prognosen") or []) if isinstance(x, dict) and x.get("aussage")][:5],
        "szenarien": [], "kurzfristig": rating(raw.get("kurzfristig")), "mittelfristig": rating(raw.get("mittelfristig")),
    }
    sc = [x for x in (raw.get("szenarien") or []) if isinstance(x, dict)][:3]
    tot = sum(float(x.get("wahrscheinlichkeit") or 0) for x in sc) or 1
    out["szenarien"] = [{"name": str(x.get("name", "")), "spanne": str(x.get("spanne", ""))[:80],
                         "wahrscheinlichkeit": round(float(x.get("wahrscheinlichkeit") or 0) * 100 / tot),
                         "ausloeser": str(x.get("ausloeser", ""))[:250]} for x in sc]
    return out


# ---------------------------------------------------------------- scheduling, history and scoring
def _due(stock: dict, prev: dict | None, now: datetime) -> float:
    """How urgently an asset needs a new analysis (0 = not due)."""
    if not prev:
        return 1e9
    age = (now - datetime.fromisoformat(prev["at"])).total_seconds() / 3600
    weekend_closed = now.weekday() >= 5 and stock.get("cat") != "crypto"
    if age < MAX_AGE_H or (weekend_closed and age < 60):
        return 0
    return age


def run(stocks: list[dict], store: dict, token: str | None, log=print) -> dict:
    """Renew the most outdated analyses (within the daily budget). `store` is changed in place."""
    store.setdefault("by", {})
    store.setdefault("hist", [])
    now = datetime.now(timezone.utc)
    budget = store.get("budget") or {}
    if budget.get("day") != now.date().isoformat():
        budget = {"day": now.date().isoformat(), "n": 0}
    store["budget"] = budget
    if not token:
        log("AI analysis skipped: no token")
        return store
    if store.get("pause_until") and now < datetime.fromisoformat(store["pause_until"]):
        return store
    def recently_failed(t):
        f = (store.get("fail") or {}).get(t)
        return bool(f) and (now - datetime.fromisoformat(f)).total_seconds() < FAIL_PAUSE_H * 3600
    due = sorted(((_due(s, store["by"].get(s["ticker"]), now), s) for s in stocks
                  if s.get("price") and not recently_failed(s["ticker"])), key=lambda x: -x[0])
    todo = [s for d, s in due if d > 0][: max(0, min(PER_RUN, DAILY_CAP - budget["n"]))]
    models = list(MODELS)
    fails = store.setdefault("fail", {})
    ok = 0
    for s in todo:
        news = gather(s)
        msgs = [{"role": "system", "content": SYSTEM}, {"role": "user", "content": user_prompt(s, news)}]
        res, used = None, None
        for m in list(models):
            if budget["n"] >= DAILY_CAP:
                break
            budget["n"] += 1          # every call counts, also failed ones (GitHub counts them too)
            try:
                res, used = call(msgs, token, m), m
                break
            except Limit as e:
                log(f"AI limit: {e}")
                models.remove(m)
            except (RuntimeError, ValueError, KeyError, urllib.error.URLError, TimeoutError, OSError) as e:
                log(f"AI error for {s['ticker']}: {e}")
        if res is None:
            fails[s["ticker"]] = now.isoformat(timespec="seconds")   # try other assets first, this one again in a few hours
            if not models or budget["n"] >= DAILY_CAP:
                break
            continue
        fails.pop(s["ticker"], None)
        ok += 1
        a = clean(res, news)
        a.update({"at": now.isoformat(timespec="seconds"), "model": used, "price": s["price"], "n_news": len(news),
                  "sources": len({n["source"] for n in news}), "ticker": s["ticker"], "name": s["name"]})
        store["by"][s["ticker"]] = a
        store["hist"].append({"t": s["ticker"], "at": a["at"], "price": s["price"],
                              "short": a["kurzfristig"]["urteil"], "mid": a["mittelfristig"]["urteil"], "conf": a["kurzfristig"]["konfidenz"]})
        log(f"AI analysis {s['ticker']}: {a['kurzfristig']['urteil']} / {a['mittelfristig']['urteil']} ({used}, {len(news)} headlines)")
    if todo and not ok:   # only failures: the service has a problem, wait a while before trying again
        store["pause_until"] = (now + timedelta(minutes=FAIL_PAUSE_ALL_MIN)).isoformat(timespec="seconds")
        log(f"AI paused for {FAIL_PAUSE_ALL_MIN} min after failed calls")
    store["hist"] = store["hist"][-6000:]
    return store


def score(store: dict, closes: dict[str, tuple[list[int], list[float]]], bars: int = 5) -> dict:
    """How did the short-term ratings work out? Return after `bars` trading days, per rating.

    `closes`: ticker -> (days, closes) with days as days since 1970. Only the first rating per asset
    and day counts, so repeated analyses do not inflate the numbers.
    """
    seen, res = set(), {r: [] for r in RATINGS}
    for h in store.get("hist", []):
        day = int(datetime.fromisoformat(h["at"]).timestamp() // 86400)
        key = (h["t"], day)
        if key in seen or h["t"] not in closes:
            continue
        seen.add(key)
        days, c = closes[h["t"]]
        i = bisect_right(days, day) - 1 + bars
        if i < len(c) and days[i] > day:
            res[h["short"]].append(c[i] / h["price"] - 1)
    summ = lambda v: {"n": len(v), "up": round(sum(x > 0 for x in v) / len(v), 3) if v else None,
                      "avg": round(sum(v) / len(v) * 100, 2) if v else None}
    allv = [x for v in res.values() for x in v]
    return {"bars": bars, "all": summ(allv), **{r.lower(): summ(v) for r, v in res.items()}}


def summary(a: dict) -> dict:
    """Small part for the overview (the full analysis is a separate file)."""
    return {"at": a["at"], "short": a["kurzfristig"]["urteil"], "mid": a["mittelfristig"]["urteil"],
            "conf": a["kurzfristig"]["konfidenz"], "confMid": a["mittelfristig"]["konfidenz"], "mood": a.get("stimmung")}


def token_from_env() -> str | None:
    return os.environ.get("GH_MODELS_TOKEN") or None
