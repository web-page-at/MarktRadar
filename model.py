"""Forecast models for marketRadar — Python standard library only.

Two separate questions are answered, because they behave very differently:

1. Direction ("will the price be higher in 5 trading days?")
   A pooled, strongly regularised logistic regression is trained on all stocks
   together (≈25 000 samples instead of ≈2 500 per stock) with trend,
   relative-strength, volatility and market-regime features (S&P 500, VIX).
   It is evaluated walk-forward (train only on the past, test the next half
   year, repeat). The model's probability is then blended with the stock's
   historical up-rate; the blend weight is whatever minimised the Brier score
   out-of-sample. If the model has no measurable edge, the weight is 0 and the
   probability is the honest base rate instead of a confident-looking guess.

2. Range ("how far can it move?")
   Volatility clusters, so this part is genuinely predictable. A HAR model
   (Corsi 2009) forecasts volatility from 1-, 5- and 22-day Parkinson range
   volatility, 60-day close volatility, an EWMA and the VIX.
   v3: a separate model is fitted for every horizon (1, 2, 3, 4, 5 trading days
   and one month = 21 days) instead of scaling the 5-day range by sqrt(time).
   Per-asset quantiles (10/25/50/75/90 %) of past scaled returns give both the
   80% and the 50% range for each day; coverage is checked walk-forward per
   horizon. Tested and rejected (no out-of-sample gain): Nasdaq/gold/oil
   implied-volatility indices and the VIX term structure.
"""
from __future__ import annotations

import math
from math import exp, log, sqrt, sumprod

HORIZON = 5                       # main forecast: one trading week
MONTH = 21                        # about one calendar month of trading days
YEAR = 252                        # about one year of trading days
HORIZONS = [1, 2, 3, 4, 5, MONTH, YEAR]  # every one gets its own fitted and tested range model
SHORT = [h for h in HORIZONS if h <= MONTH]  # company-news weeks only matter up to one month
QUANTILES = [0.10, 0.25, 0.50, 0.75, 0.90]  # 80% range, 50% range, middle
MODEL_VERSION = "3.4"
EVENT_CATS = ("us", "eu")  # stocks: quarterly results
EQUITY_CATS = ("us", "eu", "index")
EQUITY_DRIFT = log(1.06)  # 1-year middle for stocks and indices: +6 % a year (long-run price return), others ±0
EVENT_CAL = {1: 3, 2: 4, 3: 6, 4: 7, 5: 8, 21: 31}  # calendar days covered by h trading days
TEND_LAMBDA = 10000.0  # strong shrinkage: the tendency signal is small and must not overfit
FEATURE_NAMES = [
    "ret_1d", "ret_5d", "ret_20d", "ret_60d", "ret_120d", "ret_252d",
    "rel_spy_5d", "rel_spy_20d", "vol_ratio", "vol_level",
    "rsi14", "dist_sma50", "dist_sma200", "stoch20", "drawdown_252d",
    "volume_z", "atr_ratio", "gap", "vix_level", "vix_change_5d",
    "spy_ret_20d", "spy_dist_sma200",
]
WARMUP = 252


def _ffill(days: list[int], source: dict[int, float]) -> list[float | None]:
    """Value of `source` on each day, carrying the last known value forward."""
    keys = sorted(source)
    out, k, last = [], 0, None
    for d in days:
        while k < len(keys) and keys[k] <= d:
            last = source[keys[k]]
            k += 1
        out.append(last)
    return out


def _clean(x: float) -> float:
    return x if math.isfinite(x) else 0.0


def positive(s: dict) -> dict:
    """Copy of a price series where non-positive prices (e.g. WTI oil at -37 $ in April 2020)
    are replaced by the last positive close, so log returns stay defined."""
    out = {k: list(v) for k, v in s.items()}
    last = next((x for x in s["c"] if x and x > 0), 1.0)
    for i in range(len(out["c"])):
        if not out["c"][i] or out["c"][i] <= 0:
            out["c"][i] = last
        last = out["c"][i]
        for k in ("o", "h", "l"):
            if k in out and (not out[k][i] or out[k][i] <= 0):
                out[k][i] = out["c"][i]
    return out


def direction_features(s: dict, spy: dict[int, float], vix: dict[int, float]) -> list[list[float] | None]:
    """Feature vector for every bar (None during warm-up). `s` holds lists day/o/h/l/c/v."""
    s = positive(s)
    days, c, hi, lo, op, vol = s["day"], s["c"], s["h"], s["l"], s["o"], s["v"]
    sc, vx = _ffill(days, spy), _ffill(days, vix)
    n = len(c)
    lr = [0.0] + [log(c[i] / c[i - 1]) if c[i] > 0 and c[i - 1] > 0 else 0.0 for i in range(1, n)]
    out: list[list[float] | None] = []
    for i in range(n):
        if i < WARMUP or sc[i] is None or sc[i - 252] is None or not vx[i] or not vx[i - 5]:
            out.append(None)
            continue
        w = lr[i - 59:i + 1]
        vol20 = sqrt(sumprod(w[-20:], w[-20:]) / 20) or 1e-4
        vol60 = sqrt(sumprod(w, w) / 60) or 1e-4
        r = lambda k: log(c[i] / c[i - k])
        sr = lambda k: log(sc[i] / sc[i - k])
        up = sum(x for x in w[-14:] if x > 0)
        down = -sum(x for x in w[-14:] if x < 0)
        sma50 = sum(c[i - 49:i + 1]) / 50
        sma200 = sum(c[i - 199:i + 1]) / 200
        hi20, lo20 = max(hi[i - 19:i + 1]), min(lo[i - 19:i + 1])
        lv = [log(max(x, 1.0)) for x in vol[i - 19:i + 1]]
        mlv = sum(lv) / 20
        slv = sqrt(sum((x - mlv) ** 2 for x in lv) / 19) or 1.0
        atr = sum((hi[j] - lo[j]) / c[j] for j in range(i - 13, i + 1)) / 14
        spy_sma200 = sum(x for x in sc[i - 199:i + 1] if x) / 200
        f = [
            r(1) / vol20, r(5) / (vol20 * sqrt(5)), r(20) / (vol20 * sqrt(20)),
            r(60) / (vol60 * sqrt(60)), r(120) / (vol60 * sqrt(120)), r(252) / (vol60 * sqrt(252)),
            (r(5) - sr(5)) / (vol20 * sqrt(5)), (r(20) - sr(20)) / (vol20 * sqrt(20)),
            log(vol20 / vol60), log(vol20 * sqrt(252)),
            up / (up + down) - 0.5 if up + down else 0.0,
            log(c[i] / sma50) / vol20, log(c[i] / sma200) / vol60,
            (c[i] - lo20) / (hi20 - lo20) - 0.5 if hi20 > lo20 else 0.0,
            c[i] / max(c[i - 251:i + 1]) - 1,
            (lv[-1] - mlv) / slv, atr / vol20,
            log(op[i] / c[i - 1]) / vol20 if op[i] > 0 else 0.0,
            log(vx[i]), log(vx[i] / vx[i - 5]), sr(20), log(sc[i] / spy_sma200) if spy_sma200 else 0.0,
        ]
        out.append([_clean(x) for x in f])
    return out


def vol_features(s: dict, vix: dict[int, float]) -> list[list[float] | None]:
    """HAR-style log-volatility predictors for every bar."""
    s = positive(s)
    days, c, hi, lo = s["day"], s["c"], s["h"], s["l"]
    vx = _ffill(days, vix)
    n = len(c)
    lr = [0.0] + [log(c[i] / c[i - 1]) if c[i] > 0 and c[i - 1] > 0 else 0.0 for i in range(1, n)]
    k4 = 4 * log(2)
    pk = [(log(hi[i] / lo[i]) ** 2) / k4 if hi[i] > 0 and lo[i] > 0 and hi[i] >= lo[i] else lr[i] ** 2 for i in range(n)]
    out: list[list[float] | None] = []
    ew = lr[1] ** 2 if n > 1 else 1e-4
    for i in range(n):
        ew = 0.94 * ew + 0.06 * lr[i] ** 2
        if i < 80 or not vx[i]:
            out.append(None)
            continue
        rv1 = sqrt(pk[i])
        rv5 = sqrt(sum(pk[i - 4:i + 1]) / 5)
        rv22 = sqrt(sum(pk[i - 21:i + 1]) / 22)
        w = lr[i - 59:i + 1]
        cv60 = sqrt(sumprod(w, w) / 60)
        out.append([log(max(rv1, 1e-4)), log(max(rv5, 1e-4)), log(max(rv22, 1e-4)), log(max(cv60, 1e-4)),
                    log(max(sqrt(ew), 1e-4)), log(vx[i] / 100 / sqrt(252))])
    return out


def event_days(s: dict) -> list[int]:
    """Days of company news that moved the stock far more than usual (mostly quarterly results).

    A day counts when its move is at least 2.5 times the 60-day volatility and the largest within
    +-25 trading days. Companies report in about the same week every year, so an event one year ago
    means one is likely now. Tested on 10 years: without this, the 5-day range hit only 75.5 % in such
    weeks (80.2 % otherwise).
    """
    c, days = s["c"], s["day"]
    n = len(c)
    lr = [0.0] + [log(c[i] / c[i - 1]) if c[i] > 0 and c[i - 1] > 0 else 0.0 for i in range(1, n)]
    score = [0.0] * n
    for i in range(61, n):
        w = lr[i - 60:i]
        score[i] = abs(lr[i]) / (sqrt(sumprod(w, w) / 60) or 1e-4)
    return [days[i] for i in range(61, n) if score[i] >= 2.5 and score[i] == max(score[max(0, i - 25):i + 26])]


def expected_event(ev: list[int], day: int, h: int) -> int | None:
    """Day of the event one year ago that makes a report likely within the next h trading days (or None)."""
    lo, hi = day + 1 - 364 - 6, day + EVENT_CAL[h] - 364 + 6
    hits = [d for d in ev if lo <= d <= hi and d <= day - 300]
    if not hits:
        return None
    # already reported this year (a big move in the last days around the expected date) -> nothing pending
    if any(hits[-1] + 364 - 12 <= d <= day for d in ev if d > day - 20):
        return None
    return hits[-1]


# ---------------------------------------------------------------- linear algebra

def _solve(a: list[list[float]], b: list[float]) -> list[float]:
    n = len(b)
    m = [row[:] + [b[i]] for i, row in enumerate(a)]
    for k in range(n):
        p = max(range(k, n), key=lambda r: abs(m[r][k]))
        m[k], m[p] = m[p], m[k]
        piv = m[k][k] or 1e-12
        for r in range(k + 1, n):
            f = m[r][k] / piv
            if f:
                m[r] = [x - f * y for x, y in zip(m[r], m[k])]
    x = [0.0] * n
    for k in range(n - 1, -1, -1):
        x[k] = (m[k][n] - sumprod(m[k][k + 1:n], x[k + 1:])) / (m[k][k] or 1e-12)
    return x


def _standardize(rows: list[list[float]], means=None, sds=None):
    d = len(rows[0])
    if means is None:
        means = [sum(r[j] for r in rows) / len(rows) for j in range(d)]
        sds = [sqrt(sum((r[j] - means[j]) ** 2 for r in rows) / len(rows)) or 1.0 for j in range(d)]
    z = [[max(-4.0, min(4.0, (r[j] - means[j]) / sds[j])) for j in range(d)] for r in rows]
    return z, means, sds


def fit_logit(z: list[list[float]], y: list[int], lam: float = 3000.0, iters: int = 7) -> list[float]:
    """Ridge logistic regression by Newton/IRLS (column-wise sumprod keeps it fast)."""
    x = [[1.0] + r for r in z]
    d = len(x[0])
    cols = [[r[j] for r in x] for j in range(d)]
    w = [0.0] * d
    for _ in range(iters):
        p = [1 / (1 + exp(-max(-30.0, min(30.0, sumprod(w, r))))) for r in x]
        g = [pi - yi for pi, yi in zip(p, y)]
        q = [pi * (1 - pi) for pi in p]
        grad = [sumprod(g, cols[j]) + (lam * w[j] if j else 0.0) for j in range(d)]
        hess = [[0.0] * d for _ in range(d)]
        for j in range(d):
            qc = [a * b for a, b in zip(q, cols[j])]
            for k in range(j, d):
                hess[j][k] = hess[k][j] = sumprod(qc, cols[k])
            if j:
                hess[j][j] += lam
        step = _solve(hess, grad)
        w = [a - b for a, b in zip(w, step)]
    return w


def _logit_prob(w: list[float], z: list[float]) -> float:
    return 1 / (1 + exp(-max(-30.0, min(30.0, w[0] + sumprod(w[1:], z)))))


def fit_ols(x: list[list[float]], y: list[float], ridge: float = 1e-3) -> tuple[list[float], float]:
    xx = [[1.0] + r for r in x]
    d = len(xx[0])
    cols = [[r[j] for r in xx] for j in range(d)]
    a = [[sumprod(cols[i], cols[j]) + (ridge if i == j else 0.0) for j in range(d)] for i in range(d)]
    w = _solve(a, [sumprod(cols[i], y) for i in range(d)])
    resid = [yy - sumprod(w, r) for r, yy in zip(xx, y)]
    return w, sumprod(resid, resid) / max(1, len(resid))


def _quantile(sorted_vals: list[float], q: float) -> float:
    if not sorted_vals:
        return 0.0
    pos = q * (len(sorted_vals) - 1)
    lo = int(pos)
    hi = min(lo + 1, len(sorted_vals) - 1)
    return sorted_vals[lo] + (sorted_vals[hi] - sorted_vals[lo]) * (pos - lo)


# ---------------------------------------------------------------- datasets & training

def tend_features(vx: float | None, v3: float | None) -> list[float]:
    """Market-fear regime: VIX level and VIX vs. 3-month VIX (term structure)."""
    if not vx:
        return [log(20.0), 0.0]
    return [log(vx), log(vx / v3) if v3 else 0.0]


def _datasets(universe: dict[str, dict], spy: dict[int, float], vix: dict[int, float], vix3m: dict[int, float] | None = None,
              cats: dict[str, str] | None = None):
    """Rows: (day, ticker, direction_features, vol_features, {h: (future_log_return, future_realised_vol)}, tendency_features,
    {h: event expected} or None for assets without company events)."""
    rows = []
    for ticker, s in universe.items():
        s = positive(s)
        c = s["c"]
        df, vf = direction_features(s, spy, vix), vol_features(s, vix)
        vx, v3 = _ffill(s["day"], vix), _ffill(s["day"], vix3m or {})
        ev = event_days(s) if (cats or {}).get(ticker) in EVENT_CATS else None
        n = len(c)
        lr = [0.0] + [log(c[i] / c[i - 1]) if c[i] > 0 and c[i - 1] > 0 else 0.0 for i in range(1, n)]
        cum = [0.0]
        for x in lr:
            cum.append(cum[-1] + x * x)     # cum[j] = sum of lr[0..j-1]²
        # The final bar may still be trading, so it is never used as a target.
        for i in range(n - 1 - HORIZONS[0]):
            if df[i] is None or vf[i] is None:
                continue
            tg = {}
            for h in HORIZONS:
                if i + h > n - 2:
                    break
                tg[h] = (log(c[i + h] / c[i]), sqrt(max(0.0, cum[i + h + 1] - cum[i + 1]) / h))
            flags = {h: expected_event(ev, s["day"][i], h) is not None for h in tg if h <= MONTH} if ev is not None else None
            rows.append((s["day"][i], ticker, df[i], vf[i], tg, tend_features(vx[i], v3[i]), flags))
    rows.sort(key=lambda r: (r[0], r[1]))
    return rows


def _fit(rows, lam: float, cats: dict[str, str] | None = None, hs: list[int] | None = None, direction: bool = True) -> dict:
    """Fit the direction model (5 days) and one volatility/range model per horizon."""
    state = {"har": {}, "q": {}, "q_by": {}, "q_event": {}, "drift": {}}
    if direction:
        drows = [r for r in rows if HORIZON in r[4]]
        z, means, sds = _standardize([r[2] for r in drows])
        y = [1 if r[4][HORIZON][0] > 0 else 0 for r in drows]
        state.update({"logit": fit_logit(z, y, lam), "means": means, "sds": sds})
    for h in hs or HORIZONS:
        hr = [r for r in rows if h in r[4]]
        hw, s2 = fit_ols([r[3] for r in hr], [log(max(r[4][h][1], 1e-4)) for r in hr])
        state["har"][str(h)] = [hw, s2]
        scaled_by: dict[str, list[float]] = {}
        ev_z, no_z = [], []
        for r in hr:
            z_ = r[4][h][0] / predicted_vol(state, r[3], h)
            scaled_by.setdefault(r[1], []).append(z_)
            if r[6] is not None and h in r[6]:
                (ev_z if r[6][h] else no_z).append(z_)
        qs = lambda vals: [_quantile(vals, q) for q in QUANTILES]
        pooled_q = qs(sorted(v for vals in scaled_by.values() for v in vals))
        state["q"][str(h)] = pooled_q
        if len(ev_z) > 300 and len(no_z) > 300:
            state["q_event"][str(h)] = [qs(sorted(ev_z)), qs(sorted(no_z))]
        # Per-asset quantiles (fat tails differ between TSLA and BRK-B), shrunk toward the pooled ones.
        # Overlapping windows: a 1-year sample holds far fewer independent years than rows, so the
        # per-asset shape is trusted less there (k grows with the horizon beyond one month).
        k_ = 750 if h <= MONTH else 750 * h / MONTH
        by = {}
        for t, vals in scaled_by.items():
            own, wt = qs(sorted(vals)), len(vals) / (len(vals) + k_)
            by[t] = [wt * a + (1 - wt) * b for a, b in zip(own, pooled_q)]
        state["q_by"][str(h)] = by
        if h > MONTH:
            # Long horizons: the middle is NOT learned from these assets. They were picked in 2026, so they are the
            # winners of the last ten years, and their past rise (NVDA, AMD: +40–60 % a year) would be carried forward.
            # Fixed instead: stocks and indices +6 % a year, commodities, crypto and currencies ±0. Only the width is
            # fitted. Walk-forward, 1 year (Dec 2026): 80 % range hit 79.3 %, 50 % range 50.4 %.
            state["drift"][str(h)] = {t: (EQUITY_DRIFT * h / YEAR if (cats or {}).get(t) in EQUITY_CATS else 0.0)
                                      for t in scaled_by}
    if not direction:
        return state
    pooled = sum(y) / len(y)
    ups: dict[str, list[int]] = {}
    for r, yy in zip(drows, y):
        ups.setdefault(r[1], []).append(yy)
    k = 250  # shrink each asset's up-rate toward the pooled rate
    state["base"] = {t: (sum(v) + k * pooled) / (len(v) + k) for t, v in ups.items()}
    state["base_pooled"] = pooled
    # Tendency: per asset class, how the chance of a rise shifts with the fear regime (VIX).
    # The model only moves each asset's own historical up-rate up or down.
    state["tend"] = {}
    cats = cats or {}
    groups: dict[str, list] = {}
    for r, yy in zip(drows, y):
        groups.setdefault(cats.get(r[1], "all"), []).append((r[5], yy))
    for g, items in groups.items():
        if len(items) < 500:
            continue
        z, mu, sd = _standardize([f for f, _ in items])
        w = fit_logit(z, [yy for _, yy in items], TEND_LAMBDA)
        state["tend"][g] = {"w": w, "mu": mu, "sd": sd, "b0": _logit_prob(w, [0.0] * len(mu))}
    return state


def tendency(state: dict, ticker: str, cat: str | None, tf: list[float]) -> float:
    """Probability of a higher price in HORIZON trading days."""
    base = state["base"].get(ticker, state["base_pooled"])
    m = (state.get("tend") or {}).get(cat or "all")
    if not m:
        return base
    z, _, _ = _standardize([tf], m["mu"], m["sd"])
    return min(0.97, max(0.03, base + _logit_prob(m["w"], z[0]) - m["b0"]))


def predicted_vol(state: dict, vf: list[float], h: int = HORIZON) -> float:
    """Predicted standard deviation of the h-day log return."""
    w, s2 = state["har"][str(h)]
    return exp(w[0] + sumprod(w[1:], vf) + s2 / 2) * sqrt(h)


def _quantiles(state: dict, ticker: str, h: int, event: bool | None = None, pv: float | None = None) -> list[float]:
    """Per-asset quantiles of the scaled h-day return. For stocks the shape is adjusted for weeks
    with (wider) and without (slightly narrower) expected company news. Long horizons: the middle is the fixed
    drift (needs the predicted volatility pv to convert it into scaled units)."""
    q = state["q_by"][str(h)].get(ticker, state["q"][str(h)])
    dr = (state.get("drift") or {}).get(str(h))
    if dr is not None and pv:
        c = dr.get(ticker, 0.0) / pv
        q = [x - q[2] + c for x in q]
    qe = (state.get("q_event") or {}).get(str(h))
    if event is None or not qe:
        return q
    ref, pooled = qe[0] if event else qe[1], state["q"][str(h)]
    return [a + (e - p) if i == 2 else a * (e / p if abs(p) > 1e-9 else 1.0) for i, (a, e, p) in enumerate(zip(q, ref, pooled))]


def _raw_prob(state: dict, df: list[float]) -> float:
    z, _, _ = _standardize([df], state["means"], state["sds"])
    return _logit_prob(state["logit"], z[0])


def train(universe: dict[str, dict], spy: dict[int, float], vix: dict[int, float], lam: float = 3000.0,
          test_days: int = 126, progress=None, vix3m: dict[int, float] | None = None, cats: dict[str, str] | None = None) -> dict:
    rows = _datasets(universe, spy, vix, vix3m, cats)
    if len(rows) < 2000:
        raise RuntimeError("Not enough history to train the model.")
    days = sorted({r[0] for r in rows})
    start = int(len(days) * 0.35)
    preds = []   # direction: (ticker, raw_p, base, y, tendency_p, day)
    ranges = {h: [] for h in HORIZONS}  # (ticker, lo80, lo50, hi50, hi80, actual)
    folds = list(range(start, len(days), test_days))
    for fi, k in enumerate(folds):
        if progress:
            progress(f"Walk-forward test {fi + 1}/{len(folds)}")
        cutoff = days[max(0, k - MONTH)]  # purge: no training target may reach into the test period
        t0, t1 = days[k], days[k + test_days] if k + test_days < len(days) else days[-1] + 1
        train_rows = [r for r in rows if r[0] < cutoff]
        test_rows = [r for r in rows if t0 <= r[0] < t1]
        if not test_rows or len(train_rows) < 1000:
            continue
        st = _fit(train_rows, lam, cats, hs=SHORT)
        # the 1-year range: trained only on years that ended before the test period starts
        long_rows = [r for r in rows if r[0] < days[max(0, k - YEAR)] and YEAR in r[4]]
        st_long = _fit(long_rows, lam, cats, hs=[YEAR], direction=False) if len(long_rows) > 2000 else None
        for r in test_rows:
            if HORIZON in r[4]:
                base = st["base"].get(r[1], st["base_pooled"])
                preds.append((r[1], _raw_prob(st, r[2]), base, 1 if r[4][HORIZON][0] > 0 else 0,
                              tendency(st, r[1], (cats or {}).get(r[1]), r[5]), r[0]))
            for h, (fut, _) in r[4].items():
                m_ = st_long if h == YEAR else st
                if m_ is None:
                    continue
                pv = predicted_vol(m_, r[3], h)
                q = _quantiles(m_, r[1], h, r[6].get(h) if r[6] is not None else None, pv)
                ranges[h].append((r[1], q[0] * pv, q[1] * pv, q[3] * pv, q[4] * pv, fut))
    if progress:
        progress("Training final model")
    state = _fit(rows, lam, cats)
    state["metrics"] = _evaluate(preds, ranges)
    state["alpha"] = state["metrics"]["direction"]["alpha"]
    state["edge"] = state["metrics"]["direction"]["edge"]
    state["version"] = MODEL_VERSION
    state["trained_on"] = len(rows)
    state["first_day"], state["last_day"] = days[0], days[-1]
    return state


def _auc(ps: list[float], ys: list[int]) -> float:
    pairs = sorted(zip(ps, ys))
    pos = sum(ys)
    neg = len(ys) - pos
    if not pos or not neg:
        return 0.5
    rank_sum = sum(k for k, (_, y) in enumerate(pairs, 1) if y)
    return (rank_sum - pos * (pos + 1) / 2) / (pos * neg)


def _range_stats(items) -> dict:
    n = len(items) or 1
    return {"n": len(items),
            "coverage": round(sum(p[1] <= p[5] <= p[4] for p in items) / n, 3),
            "coverage50": round(sum(p[2] <= p[5] <= p[3] for p in items) / n, 3),
            "avg_width_pct": round(sum(exp(p[4]) - exp(p[1]) for p in items) / n * 100, 2)}


def _evaluate(preds, ranges) -> dict:
    n = len(preds)
    ys = [p[3] for p in preds]
    brier_base = sum((p[2] - p[3]) ** 2 for p in preds) / n
    best_alpha, best_brier = 0.0, brier_base
    for alpha in (0.25, 0.5, 0.75, 1.0):
        b = sum((p[2] + alpha * (p[1] - p[2]) - p[3]) ** 2 for p in preds) / n
        if b < best_brier - 1e-6:
            best_alpha, best_brier = alpha, b
    model_brier = sum((p[1] - p[3]) ** 2 for p in preds) / n
    acc_model = sum((p[1] > 0.5) == bool(p[3]) for p in preds) / n
    acc_base = max(sum(ys), n - sum(ys)) / n
    # Edge test: does the blended probability beat the base-rate forecast?
    # z-score of the per-sample Brier improvement (overlapping windows → effective sample size n / HORIZON).
    diffs = [(p[2] - p[3]) ** 2 - (p[2] + best_alpha * (p[1] - p[2]) - p[3]) ** 2 for p in preds]
    md = sum(diffs) / n
    sd = sqrt(sum((d - md) ** 2 for d in diffs) / max(1, n - 1)) or 1e-9
    z = md / (sd / sqrt(n / HORIZON))
    edge = best_alpha > 0 and z > 2.0
    # Tendency: hit rate of the predicted direction, Brier skill vs. base rate, day-clustered t-statistic
    # (assets move together on the same day, so each day counts once; windows overlap → days / HORIZON).
    by_day: dict[int, list[float]] = {}
    for p in preds:
        by_day.setdefault(p[5], []).append((p[2] - p[3]) ** 2 - (p[4] - p[3]) ** 2)
    dm = [sum(v) / len(v) for v in by_day.values()]
    mdm = sum(dm) / len(dm)
    sdm = sqrt(sum((x - mdm) ** 2 for x in dm) / max(1, len(dm) - 1)) or 1e-12
    brier_tend = sum((p[4] - p[3]) ** 2 for p in preds) / n
    tend = {"hit_rate": round(sum((p[4] > 0.5) == bool(p[3]) for p in preds) / n, 3),
            "hit_rate_base": round(sum((p[2] > 0.5) == bool(p[3]) for p in preds) / n, 3),
            "brier_skill": round(1 - brier_tend / brier_base, 5),
            "t": round(mdm / (sdm / sqrt(len(dm) / HORIZON)), 2), "samples": n, "days": len(dm),
            "share_up": round(sum(p[4] > 0.5 for p in preds) / n, 3)}
    tend["significant"] = tend["t"] > 2.0
    per_stock = {}
    main = ranges[HORIZON]
    for t in sorted({p[0] for p in main}):
        sub = [p for p in main if p[0] == t]
        ups = [p[3] for p in preds if p[0] == t]
        tp = [p for p in preds if p[0] == t]
        per_stock[t] = {**_range_stats(sub), "range_coverage": _range_stats(sub)["coverage"],
                        "up_rate": round(sum(ups) / len(ups), 3) if ups else None,
                        "tend_hit": round(sum((p[4] > 0.5) == bool(p[3]) for p in tp) / len(tp), 3) if tp else None,
                        "tend_n": len(tp)}
    return {
        "samples": n,
        "direction": {
            "auc": round(_auc([p[1] for p in preds], ys), 3),
            "accuracy_model": round(acc_model, 3),
            "accuracy_always_majority": round(acc_base, 3),
            "brier_skill_raw_model": round(1 - model_brier / brier_base, 4),
            "brier_skill_blended": round(1 - best_brier / brier_base, 4),
            # Without a proven edge the model is not allowed to move the probability at all.
            "alpha": best_alpha if edge else 0.0, "edge": edge, "z": round(z, 2),
        },
        "tendency": tend,
        "range": {"target": round(QUANTILES[4] - QUANTILES[0], 2), **_range_stats(main)},
        "by_horizon": {str(h): _range_stats(v) for h, v in ranges.items()},
        "per_stock": per_stock,
    }


def forecast(state: dict, ticker: str, s: dict, spy: dict[int, float], vix: dict[int, float], price: float,
             vix3m: dict[int, float] | None = None, cat: str | None = None) -> dict | None:
    """Forecast for the latest bar of one asset: day-by-day ranges for 1–5 trading days and a 1-month range."""
    df = direction_features(s, spy, vix)[-1]
    vf = vol_features(s, vix)[-1]
    if df is None or vf is None or not price:
        return None
    base = state["base"].get(ticker, state["base_pooled"])
    raw = _raw_prob(state, df)
    # Latest fear regime (the live VIX value during trading hours → recalculated with every update).
    vx = _ffill(s["day"], vix)[-1]
    v3 = _ffill(s["day"], vix3m or {})[-1]
    tf = tend_features(vx, v3)
    p_up = tendency(state, ticker, cat, tf)
    dp = 5 if price < 20 else 2
    ev = event_days(positive(s)) if cat in EVENT_CATS else None
    today = s["day"][-1]
    ev_flag = {h: expected_event(ev, today, h) for h in SHORT} if ev is not None else None

    def rng(h):
        flag = (ev_flag[h] is not None) if ev_flag is not None and h in ev_flag else None
        pv = predicted_vol(state, vf, h)
        q = _quantiles(state, ticker, h, flag, pv)
        px = [round(price * exp(x * pv), dp) for x in q]
        return {"k": h, "low": px[0], "low50": px[1], "mid": px[2], "high50": px[3], "high": px[4],
                "low_pct": round((exp(q[0] * pv) - 1) * 100, 2), "high_pct": round((exp(q[4] * pv) - 1) * 100, 2), "pv": pv}

    days = [rng(h) for h in HORIZONS if h <= HORIZON]
    week, month = days[-1], rng(MONTH)
    pv = week.pop("pv")
    for d in days:
        d.pop("pv", None)
    month.pop("pv")
    bh = (state.get("metrics") or {}).get("by_horizon") or {}
    month["coverage"] = (bh.get(str(MONTH)) or {}).get("coverage")
    year = None
    if str(YEAR) in state["har"]:
        year = rng(YEAR)
        year.pop("pv")
        year["coverage"] = (bh.get(str(YEAR)) or {}).get("coverage")
        year["coverage50"] = (bh.get(str(YEAR)) or {}).get("coverage50")
    annual = pv / sqrt(HORIZON) * sqrt(252)
    tm = state["metrics"].get("tendency", {})
    signal = "Leaning higher" if p_up > 0.5 else "Leaning lower"
    stock_metrics = state["metrics"]["per_stock"].get(ticker, {})
    return {
        "horizon": HORIZON,
        "p_up": round(p_up, 3),
        "base_rate": round(base, 3),
        "raw_model_p_up": round(raw, 3),
        "signal": signal,
        "edge": bool(tm.get("significant")),
        "tend_shift": round(p_up - base, 3),
        "vix": round(vx, 2) if vx else None,
        "tend_hit": stock_metrics.get("tend_hit"),
        "tend_hit_all": tm.get("hit_rate"),
        "tend_hit_base": tm.get("hit_rate_base"),
        "lean": round(p_up - 0.5, 3),
        "low": week["low"], "mid": week["mid"], "high": week["high"],
        "low50": week["low50"], "high50": week["high50"],
        "low_pct": week["low_pct"], "high_pct": week["high_pct"],
        "days": days,
        "month": month,
        "year": year,
        # likely date of company news (same week as last year) if it falls into the coming month
        "event": ({"last_year": ev_flag[MONTH], "guess": max(ev_flag[MONTH] + 364, today + 1), "in_week": ev_flag[HORIZON] is not None}
                  if ev_flag and ev_flag[MONTH] is not None else None),
        "vol_5d_pct": round(pv * 100, 2),
        "vol_annual_pct": round(annual * 100, 1),
        "risk": "High" if annual > 0.45 else "Elevated" if annual > 0.30 else "Moderate" if annual > 0.18 else "Low",
        "range_coverage": stock_metrics.get("coverage"),
        "range_coverage50": stock_metrics.get("coverage50"),
        "backtest_samples": stock_metrics.get("n", 0),
    }
