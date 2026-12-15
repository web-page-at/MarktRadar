"""Background AI analysis for marketRadar - runs in GitHub Actions, GitHub only, no account or key.

Each asset gets a fresh analysis about every 12 hours:
  1. News are collected from Google News (thousands of sources, German and English, last 14 days)
     plus the Yahoo Finance headlines already loaded for the page.
  2. An open AI model runs on the GitHub Actions runner itself (llama.cpp, CPU; workflow ai.yml).
     It gets these headlines together with the marketRadar data and a detailed analyst prompt and
     answers in a fixed JSON format (enforced by a schema) incl. a Kaufen / Halten / Verkaufen rating.
     (GitHub Models, used before, was retired by GitHub on 30 July 2026.)
  3. Every rating is stored with the price at that time and scored later (did the price really
     go up after KAUFEN / down after VERKAUFEN?), so the page can show how good the AI really is.

Any OpenAI-compatible chat endpoint works: AI_URL, AI_MODEL, AI_KEY (optional), AI_LABEL (shown on the page).
Python standard library only.

    python ai.py --overview https://<user>.github.io/<repo>/api/overview --store ai_state/ai.json --minutes 50
"""
from __future__ import annotations

import argparse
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
from pathlib import Path
from xml.etree import ElementTree

AI_URL = os.environ.get("AI_URL") or "http://127.0.0.1:8080/v1/chat/completions"
AI_MODEL = os.environ.get("AI_MODEL") or "local"
AI_KEY = os.environ.get("AI_KEY") or None
AI_LABEL = os.environ.get("AI_LABEL") or AI_MODEL
MAX_AGE_H = 12              # an analysis older than this is renewed (about twice a day)
FAIL_PAUSE_H = 3            # after a failed call, other assets come first for this long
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
5. Erstelle einen Handelsplan mit konkreten Kursmarken – NUR aus den marketRadar-Daten (Unterstützungen, Widerstände, Ränder des 5-Tage- und Monatsbereichs) oder Werten dazwischen, keine erfundenen Kursziele:
   - Kaufzone (von–bis): an einer Unterstützung oder am unteren Rand des Bereichs, unter dem aktuellen Kurs. Nur bei KAUFEN darf sie bis an den aktuellen Kurs reichen.
   - Ziel 1: nächster Widerstand oder oberer Rand des 5-Tage-Bereichs. Ziel 2: der Widerstand dahinter oder oberer Rand des Monatsbereichs (oder null).
   - Stopp (Absicherung): knapp unter der nächsten Unterstützung unterhalb der Kaufzone bzw. unter dem unteren Rand des Monatsbereichs.
   - Zeitpunkt: wann kaufen bzw. verkaufen (z. B. „bei Rücksetzer in die Kaufzone in den nächsten 1–3 Wochen“, „nach den Quartalszahlen am …“, „bei Anstieg auf Ziel 1 Gewinne mitnehmen“). Gültigkeit 5–30 Tage.
   - Bei VERKAUFEN: Kaufzone ist eine deutlich tiefere Wiedereinstiegs-Zone; „verkauf_wann“ sagt, ob jetzt oder bei einer Erholung verkauft werden sollte.

ANTWORT: nur ein JSON-Objekt, Felder in genau dieser Reihenfolge (erst Fakten sammeln, dann abwägen, zuletzt urteilen). Jeder Text kurz und konkret, keine Wiederholungen:
{
 "neu": [ {"nr": Nummer der Schlagzeile, "text": "was passiert ist, 1 Satz", "art": "Fakt"|"Meinung"|"Spekulation", "wirkung": "positiv"|"negativ"|"neutral"} ]  (die 4–8 wichtigsten; leer, wenn es keine Schlagzeilen gibt),
 "lage": "2–3 Sätze: Was bewegt den Kurs gerade?",
 "bull": ["3–5 stärkste Argumente für steigende Kurse, je 1 Satz, mit (Nr. X) wo belegt"],
 "bear": ["3–5 stärkste Argumente für fallende Kurse, je 1 Satz, mit (Nr. X) wo belegt"],
 "termine": [ {"datum": "TT.MM.JJJJ oder ungefähr", "ereignis": "...", "nr": Nummer oder null} ]  (nur belegte oder als Schätzung markierte, max. 5),
 "prognosen": [ {"nr": Nummer, "aussage": "Ziel und Zeitraum", "glaubwuerdigkeit": "hoch"|"mittel"|"niedrig", "kommentar": "1 Satz, Vergleich mit dem statistischen Bereich"} ]  (nur Kursprognosen aus den Schlagzeilen, sonst leer),
 "risiken": ["2–4 Risiken, auch unwahrscheinliche mit großer Wirkung"],
 "szenarien": [ {"name": "positiv"|"neutral"|"negativ", "spanne": "Kursspanne in 1 Monat", "wahrscheinlichkeit": Zahl, "ausloeser": "1 Satz"} ]  (genau 3, Summe 100; Spannen am statistischen Monatsbereich orientieren, Abweichungen begründen),
 "kurzfristig": {"urteil": "KAUFEN"|"HALTEN"|"VERKAUFEN", "konfidenz": "niedrig"|"mittel"|"hoch", "begruendung": "2–3 Sätze", "aendert_sich_wenn": "1 Satz mit konkreter Marke oder Ereignis"},
 "mittelfristig": {"urteil": ..., "konfidenz": ..., "begruendung": ..., "aendert_sich_wenn": ...},
 "handelsplan": {"kaufzone_von": Kurs, "kaufzone_bis": Kurs, "kauf_wann": "1 Satz", "ziel_1": Kurs, "ziel_2": Kurs oder null, "verkauf_wann": "1 Satz", "stopp": Kurs, "gueltig_tage": Zahl 5–30, "begruendung": "1–2 Sätze: woher die Marken kommen"},
 "stimmung": "positiv" | "gemischt" | "negativ" (Ton der Schlagzeilen),
 "fazit": "3–4 Sätze: Lage, wichtigster Treiber, Einschätzung kurz- und mittelfristig"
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
        f"- 12-Monats-Hoch {v(a.get('hi'))}, -Tief {v(a.get('lo'))}; 50-Tage-Schnitt {v(a.get('s50'))}, 200-Tage-Schnitt {v(a.get('s200'))} (Abstand {_pct(a.get('dist200'))}); RSI {_num(a.get('rsi'), 0)}; Schwankung {_num(a.get('volA'), 0)} % pro Jahr",
        "- Widerstände: " + ("; ".join(f"{v(l['p'])} ({_pct(l['dist_pct'])})" for l in lv if l["side"] == "R") or "—"),
        "- Unterstützungen: " + ("; ".join(f"{v(l['p'])} ({_pct(l['dist_pct'])})" for l in lv if l["side"] == "S") or "—"),
    ]
    if f:
        lines.append(f"- Statistischer Bereich 5 Handelstage (80 %): {v(f.get('low'))} – {v(f.get('high'))}, wahrscheinlich (50 %): {v(f.get('low50'))} – {v(f.get('high50'))}, Mitte {v(f.get('mid'))}")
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
_STR = {"type": "string"}
_ENUM = lambda *v: {"type": "string", "enum": list(v)}
_obj = lambda props: {"type": "object", "properties": props, "required": list(props), "additionalProperties": False}
_arr = lambda item, lo, hi: {"type": "array", "items": item, "minItems": lo, "maxItems": hi}
_RATING = _obj({"urteil": _ENUM(*RATINGS), "konfidenz": _ENUM(*CONF), "begruendung": _STR, "aendert_sich_wenn": _STR})
# Order matters: the model writes facts and arguments first and the verdict last.
SCHEMA = _obj({
    "neu": _arr(_obj({"nr": {"type": "integer"}, "text": _STR, "art": _ENUM("Fakt", "Meinung", "Spekulation"),
                      "wirkung": _ENUM("positiv", "negativ", "neutral")}), 0, 8),
    "lage": _STR,
    "bull": _arr(_STR, 1, 5),
    "bear": _arr(_STR, 1, 5),
    "termine": _arr(_obj({"datum": _STR, "ereignis": _STR, "nr": {"type": ["integer", "null"]}}), 0, 5),
    "prognosen": _arr(_obj({"nr": {"type": "integer"}, "aussage": _STR, "glaubwuerdigkeit": _ENUM(*CONF), "kommentar": _STR}), 0, 5),
    "risiken": _arr(_STR, 1, 4),
    "szenarien": _arr(_obj({"name": _ENUM("positiv", "neutral", "negativ"), "spanne": _STR,
                            "wahrscheinlichkeit": {"type": "integer"}, "ausloeser": _STR}), 3, 3),
    "kurzfristig": _RATING,
    "mittelfristig": _RATING,
    "handelsplan": _obj({"kaufzone_von": {"type": "number"}, "kaufzone_bis": {"type": "number"}, "kauf_wann": _STR,
                         "ziel_1": {"type": "number"}, "ziel_2": {"type": ["number", "null"]}, "verkauf_wann": _STR,
                         "stopp": {"type": "number"}, "gueltig_tage": {"type": "integer"}, "begruendung": _STR}),
    "stimmung": _ENUM("positiv", "gemischt", "negativ"),
    "fazit": _STR,
})


def call(messages: list[dict]) -> tuple[dict, dict]:
    """One chat request. Returns (answer, info about model and speed)."""
    body = {"model": AI_MODEL, "messages": messages, "temperature": 0.3, "max_tokens": 3000,
            "response_format": {"type": "json_schema", "json_schema": {"name": "analyse", "strict": True, "schema": SCHEMA}}}
    local = urllib.parse.urlparse(AI_URL).hostname in ("127.0.0.1", "localhost")
    if local:
        body["chat_template_kwargs"] = {"enable_thinking": False}   # llama.cpp: answer directly, no hidden reasoning
    headers = {"Content-Type": "application/json", "Accept": "application/json", "User-Agent": UA}
    if AI_KEY:
        headers["Authorization"] = f"Bearer {AI_KEY}"
    req = urllib.request.Request(AI_URL, data=json.dumps(body).encode(), headers=headers)
    try:
        with urllib.request.urlopen(req, timeout=1800) as r:
            raw = r.read()
    except urllib.error.HTTPError as e:
        raise RuntimeError(f"HTTP {e.code} {e.read()[:300].decode(errors='replace')}")
    try:
        d = json.loads(raw)
        choice = d["choices"][0]
    except (ValueError, KeyError, IndexError, TypeError):
        raise RuntimeError(f"unexpected reply ({len(raw)} bytes): {raw[:300].decode(errors='replace')!r}")
    text = (choice.get("message") or {}).get("content") or ""
    fin = choice.get("finish_reason")
    a, b = text.find("{"), text.rfind("}")
    if a < 0 or b < a:
        raise RuntimeError(f"no JSON in answer (finish={fin}, {len(text)} chars): {text[:200]!r}")
    try:
        ans = json.loads(text[a:b + 1])
    except ValueError as e:
        raise RuntimeError(f"broken JSON (finish={fin}, {len(text)} chars): {e}")
    t = d.get("timings") or {}
    info = {"model": d.get("model") or AI_MODEL, "prompt_tokens": t.get("prompt_n"), "answer_tokens": t.get("predicted_n"),
            "tok_s": round(t["predicted_per_second"], 1) if t.get("predicted_per_second") else None}
    return ans, info


def plan(raw: dict, price: float | None) -> dict | None:
    """The trading plan, only if its levels make sense: buy zone below (or at) the price, targets above,
    stop below the buy zone, everything within a plausible distance. Otherwise no plan is shown."""
    p = raw.get("handelsplan")
    if not isinstance(p, dict) or not price:
        return None
    def f(k):
        v = p.get(k)
        return float(v) if isinstance(v, (int, float)) and not isinstance(v, bool) and v > 0 else None
    lo, hi, t1, t2, st = f("kaufzone_von"), f("kaufzone_bis"), f("ziel_1"), f("ziel_2"), f("stopp")
    if lo and hi and lo > hi:
        lo, hi = hi, lo
    if not (lo and hi and t1 and st):
        return None
    if not (0.6 * price <= lo and hi <= 1.03 * price and max(hi, price) * 1.002 < t1 <= 1.8 * price and 0.4 * price <= st < lo):
        return None
    if t2 and not (t1 < t2 <= 2.2 * price):
        t2 = None
    try:
        days = int(p.get("gueltig_tage") or 21)
    except (TypeError, ValueError):
        days = 21
    r = lambda x: None if x is None else float(f"{x:.6g}")
    return {"kauf_von": r(lo), "kauf_bis": r(hi), "kauf_wann": str(p.get("kauf_wann", ""))[:220], "ziel_1": r(t1), "ziel_2": r(t2),
            "verkauf_wann": str(p.get("verkauf_wann", ""))[:220], "stopp": r(st), "tage": min(30, max(5, days)),
            "begruendung": str(p.get("begruendung", ""))[:300]}


# ---------------------------------------------------------------- fact check
_NUM = re.compile(r"(?<![\w.,])([-+−]?\d[\d.,]*\d|[-+−]?\d)(\s?(?:%|\$|€|Euro|EUR|Dollar|USD|Pkt\.?|Punkte))?", re.I)
_DATE = re.compile(r"\b\d{1,2}\.\d{1,2}\.(?:\d{2,4})?|\b(?:19|20)\d{2}-\d{2}-\d{2}\b")
# not prices: dates, source numbers "(Nr. 6, 7)", indicator values "RSI 32", time spans "30 Tage", quarters "Q3"
_SKIP = re.compile(r"\b\d{1,2}\.\d{1,2}\.(?:\d{2,4})?|\b(?:19|20)\d{2}-\d{2}-\d{2}\b|Nr\.?\s*\d+(?:\s*(?:,|und|&|/)\s*\d+)*"
                   r"|\b(?:RSI|MACD|KGV|Q)\s*(?:von\s*|bei\s*)?\d+(?:[.,]\d+)?"
                   r"|\d+(?:[–-]\d+)?\s*(?:Handels)?(?:Tage|Tagen|Wochen|Monate|Monaten|Jahre|Jahren|Stunden|Minuten|Mal\b|x\b)", re.I)


def _vals(tok: str) -> tuple[set[float], int]:
    """Possible values of a written number (German "1.234,5" or English "1,234.5") and its decimals."""
    t = tok.replace("−", "-").lstrip("+")
    body = t.lstrip("-")
    out = set()
    for th, dec in ((".", ","), (",", ".")):
        if body.count(dec) > 1:
            continue
        if th in body and not re.fullmatch(r"\d{1,3}(?:\%s\d{3})+(?:\%s\d+)?" % (th, dec), body):
            continue
        try:
            out.add(float(t.replace(th, "").replace(dec, ".")))
        except ValueError:
            pass
    last = re.split(r"[.,]", body)[-1] if re.search(r"[.,]", body) else ""
    return out, (len(last) if last and len(last) != 3 else 0)


def factcheck(texts: list[str], source: str, price: float | None) -> dict:
    """Which prices and percentages in the AI's text appear in its input (data block and headlines)?
    Percentages may also be the distance between the price and a value from the input."""
    vals, pcts = set(), set()
    for m in _NUM.finditer(_SKIP.sub(" ", source)):
        v, _ = _vals(m.group(1))
        (pcts if (m.group(2) or "").strip() == "%" else vals).update(v)
    if price:
        pcts |= {(x / price - 1) * 100 for x in vals if 0.2 * price <= x <= 5 * price}
    pcts |= {abs(x) for x in pcts}
    n, bad = 0, []
    for text in texts:
        for m in _NUM.finditer(_SKIP.sub(" ", text or "")):
            cand, dec = _vals(m.group(1))
            unit = (m.group(2) or "").strip()
            if not cand:
                continue
            if unit == "%":
                pool = pcts
                if all(abs(x) <= 1 for x in cand) and dec == 0:
                    continue
            else:
                money = bool(unit) or (price and any(0.2 * price <= x <= 5 * price for x in cand))
                if not money or (not unit and dec == 0 and all(1990 <= x <= 2035 for x in cand)):
                    continue
                pool = vals
            n += 1
            if not any(abs(abs(x) - abs(b)) <= max(0.004 * abs(b), 0.51 * 10 ** -dec) for x in cand for b in pool):
                bad.append(m.group(0).strip())
    return {"n": n, "ok": n - len(bad), "unbelegt": list(dict.fromkeys(bad))[:8]}


def plan_sources(pl: dict, stock: dict) -> dict:
    """Where each level of the trading plan comes from (data value it matches), or None if chosen freely."""
    f, a = stock.get("forecast") or {}, stock.get("an") or {}
    m = f.get("month") or {}
    refs = [(l["p"], ("Widerstand" if l["side"] == "R" else "Unterstützung") + f" ({l.get('touches', 1)}× berührt)")
            for l in stock.get("levels") or [] if l.get("p")]
    refs += [(f.get(k), t) for k, t in (("low", "unterer Rand 5-Tage-Bereich"), ("low50", "unterer Rand wahrscheinlicher 5-Tage-Bereich"),
                                         ("high50", "oberer Rand wahrscheinlicher 5-Tage-Bereich"), ("high", "oberer Rand 5-Tage-Bereich"))]
    refs += [(m.get(k), t) for k, t in (("low", "unterer Rand Monatsbereich"), ("low50", "unterer Rand wahrscheinlicher Monatsbereich"),
                                         ("high50", "oberer Rand wahrscheinlicher Monatsbereich"), ("high", "oberer Rand Monatsbereich"))]
    refs += [(a.get("s50"), "50-Tage-Schnitt"), (a.get("s200"), "200-Tage-Schnitt"), (a.get("hi"), "12-Monats-Hoch"), (a.get("lo"), "12-Monats-Tief")]
    refs = [(r, t) for r, t in refs if isinstance(r, (int, float)) and r > 0]
    out = {}
    for k in ("kauf_von", "kauf_bis", "ziel_1", "ziel_2", "stopp"):
        v = pl.get(k)
        if not v or not refs:
            continue
        d, r, t = min((abs(v / r - 1), r, t) for r, t in refs)
        if d <= 0.012:
            out[k] = t
        elif k == "stopp":          # a stop is set a little below a support or range edge
            below = [(r / v - 1, t) for r, t in refs if 0 < r / v - 1 <= 0.05]
            out[k] = f"knapp unter {min(below)[1]}" if below else None
        else:
            out[k] = None
    return out


def clean(raw: dict, news: list[dict], price: float | None = None) -> dict:
    """Check the answer: known ratings only, references resolved to real links, nothing missing."""
    def ref(nr):
        try:
            n = news[int(nr) - 1]
            return {"quelle": n["source"], "datum": n["time"][:10], "link": n["link"], "titel": n["title"]}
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
        "plan": plan(raw, price),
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


def run(stocks: list[dict], store: dict, minutes: float = 50, log=print, only: list[str] | None = None) -> dict:
    """Renew the most outdated analyses until `minutes` are used up. `store` is changed in place.
    Returns counts: done, failed, left (still due afterwards; 0 after repeated failures, so the
    workflow waits instead of starting again at once)."""
    store.setdefault("by", {})
    store.setdefault("hist", [])
    fails = store.setdefault("fail", {})
    for k in ("budget", "pause_until"):      # left over from the GitHub Models version
        store.pop(k, None)
    t0, now = time.time(), datetime.now(timezone.utc)

    def recently_failed(t):
        f = fails.get(t)
        return bool(f) and (now - datetime.fromisoformat(f)).total_seconds() < FAIL_PAUSE_H * 3600
    if only:
        todo = [s for s in stocks if s["ticker"] in only]
    else:
        due = sorted(((_due(s, store["by"].get(s["ticker"]), now), s) for s in stocks
                      if s.get("price") and not recently_failed(s["ticker"])), key=lambda x: -x[0])
        todo = [s for d, s in due if d > 0]
    durations, streak, handled, done, failed, broken = [], 0, 0, 0, 0, False
    for s in todo:
        avg = sum(durations) / len(durations) if durations else 300
        if time.time() - t0 + 1.15 * avg > minutes * 60:
            break
        handled += 1
        news = gather(s)
        msgs = [{"role": "system", "content": SYSTEM}, {"role": "user", "content": user_prompt(s, news)}]
        t1 = time.time()
        try:
            res, info = call(msgs)
        except (RuntimeError, ValueError, KeyError, urllib.error.URLError, TimeoutError, OSError) as e:
            log(f"AI error for {s['ticker']}: {e}")
            fails[s["ticker"]] = datetime.now(timezone.utc).isoformat(timespec="seconds")
            streak += 1
            failed += 1
            if streak >= 3:
                log("AI stopped: 3 failures in a row")
                broken = True
                break
            continue
        streak = 0
        done += 1
        durations.append(time.time() - t1)
        fails.pop(s["ticker"], None)
        at = datetime.now(timezone.utc).isoformat(timespec="seconds")
        a = clean(res, news, s["price"])
        txt = [a["fazit"], a["lage"], *a["bull"], *a["bear"], *a["risiken"], *(x["text"] for x in a["neu"]),
               *(x["ereignis"] for x in a["termine"]), *(x["aussage"] + " " + x["kommentar"] for x in a["prognosen"])]
        for r_ in (a["kurzfristig"], a["mittelfristig"]):
            txt += [r_["begruendung"], r_["aendert_sich_wenn"]]
        if a["plan"]:
            txt += [a["plan"]["kauf_wann"], a["plan"]["verkauf_wann"], a["plan"]["begruendung"]]
            a["plan"]["quelle"] = plan_sources(a["plan"], s)
        a["check"] = factcheck(txt, msgs[1]["content"], s["price"])
        a.update({"at": at, "model": AI_LABEL, "price": s["price"], "n_news": len(news),
                  "sources": len({n["source"] for n in news}), "ticker": s["ticker"], "name": s["name"]})
        store["by"][s["ticker"]] = a
        h = {"t": s["ticker"], "at": at, "price": s["price"],
             "short": a["kurzfristig"]["urteil"], "mid": a["mittelfristig"]["urteil"], "conf": a["kurzfristig"]["konfidenz"]}
        if a["plan"]:
            pl = a["plan"]
            h["plan"] = [pl["kauf_von"], pl["kauf_bis"], pl["ziel_1"], pl["stopp"], pl["tage"]]
        store["hist"].append(h)
        log(f"AI analysis {s['ticker']}: {a['kurzfristig']['urteil']} / {a['mittelfristig']['urteil']} "
            f"(plan {'ok' if a['plan'] else 'none'}, numbers {a['check']['ok']}/{a['check']['n']} found, {len(news)} headlines, {durations[-1]:.0f} s, {info['prompt_tokens']} in / {info['answer_tokens']} out tokens, {info['tok_s']} tok/s)")
    store["hist"] = store["hist"][-6000:]
    left = 0 if (only or broken) else max(0, len(todo) - handled)
    return {"done": done, "failed": failed, "left": left}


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
    return {"bars": bars, "all": summ(allv), **{r.lower(): summ(v) for r, v in res.items()}, "plan": score_plans(store, closes)}


def score_plans(store: dict, closes: dict[str, tuple[list[int], list[float]]]) -> dict:
    """Trading plans, checked with daily closes: was the buy zone reached within the validity, and
    after buying there - did the price reach target 1 or the stop first? Open plans do not count yet."""
    seen, n, entered, target, stop, rets = set(), 0, 0, 0, 0, []
    for h in store.get("hist", []):
        pl = h.get("plan")
        day = int(datetime.fromisoformat(h["at"]).timestamp() // 86400)
        if not pl or (h["t"], day) in seen or h["t"] not in closes:
            continue
        seen.add((h["t"], day))
        lo, hi, t1, st, dur = pl
        days, c = closes[h["t"]]
        end = day + dur
        i0 = bisect_right(days, day)
        window = [(d, x) for d, x in zip(days[i0:], c[i0:]) if d <= end]
        k = next((j for j, (_, x) in enumerate(window) if x <= hi), None)
        if k is None:
            if days and days[-1] >= end:
                n += 1                       # validity over, buy zone never reached
            continue
        entry = window[k][1]
        out = None
        for d, x in window[k + 1:]:
            if x <= st:
                out = ("stop", x)
                break
            if x >= t1:
                out = ("target", x)
                break
        if out is None and days[-1] < end:
            continue                         # still running
        n += 1
        entered += 1
        if out and out[0] == "target":
            target += 1
        elif out:
            stop += 1
        last = out[1] if out else window[-1][1]
        rets.append(last / entry - 1)
    pc = lambda a, b: round(a / b, 3) if b else None
    return {"n": n, "entered": pc(entered, n), "target": pc(target, entered), "stop": pc(stop, entered),
            "avg": round(sum(rets) / len(rets) * 100, 2) if rets else None, "n_entered": entered}


def summary(a: dict) -> dict:
    """Small part for the overview (the full analysis is a separate file)."""
    out = {"at": a["at"], "short": a["kurzfristig"]["urteil"], "mid": a["mittelfristig"]["urteil"],
           "conf": a["kurzfristig"]["konfidenz"], "confMid": a["mittelfristig"]["konfidenz"], "mood": a.get("stimmung")}
    pl = a.get("plan")
    if pl:
        until = datetime.fromisoformat(a["at"]) + timedelta(days=pl["tage"])
        if until > datetime.now(timezone.utc):           # expired plans are not drawn any more
            out["plan"] = {"buy": [pl["kauf_von"], pl["kauf_bis"]], "t1": pl["ziel_1"], "t2": pl.get("ziel_2"),
                           "stop": pl["stopp"], "until": until.date().isoformat()}
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description="marketRadar background AI analysis")
    ap.add_argument("--overview", required=True, help="URL or file of api/overview")
    ap.add_argument("--store", required=True, help="JSON file with all analyses (read and written)")
    ap.add_argument("--minutes", type=float, default=50, help="time budget")
    ap.add_argument("--only", default="", help="comma-separated tickers (test: analyse these now)")
    ap.add_argument("--print", action="store_true", help="print the analyses of --only")
    args = ap.parse_args()
    src = args.overview
    ov = json.loads(_get(src, 60) if src.startswith("http") else Path(src).read_text(encoding="utf-8"))
    store_file = Path(args.store)
    try:
        store = json.loads(store_file.read_text(encoding="utf-8")) if store_file.exists() else {}
    except ValueError:
        store = {}
    only = [t.strip() for t in args.only.split(",") if t.strip()] or None
    res = run(ov["stocks"], store, minutes=args.minutes, only=only)
    store_file.parent.mkdir(parents=True, exist_ok=True)
    store_file.write_text(json.dumps(store, ensure_ascii=False, separators=(",", ":")), encoding="utf-8")
    print(f"AI run: {res['done']} analysed, {res['failed']} failed, {res['left']} still due")
    if os.environ.get("GITHUB_OUTPUT"):
        with open(os.environ["GITHUB_OUTPUT"], "a", encoding="utf-8") as f:
            f.write(f"due={res['left']}\n")
    if args.print and only:
        for t in only:
            if t in store["by"]:
                print(json.dumps(store["by"][t], ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
