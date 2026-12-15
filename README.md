# marketRadar

Clear market overview in simple German for **44 instruments**: 20 US stocks, 9 European/Austrian stocks (SAP, Siemens, Allianz, Mercedes-Benz, ASML, LVMH, OMV, Erste Group, voestalpine), 5 indices (S&P 500, Nasdaq 100, DAX, ATX, Euro Stoxx 50), 6 commodities (gold, silver, Brent and WTI oil, natural gas, copper), Bitcoin, Ethereum, Solana and EUR/USD. Data comes from Yahoo Finance; a forecast model is retrained every trading day and keeps a live track record of its own forecasts. Only the Python standard library is used.

**Simple mode:** market strip, a “Prognose live” box showing what changed with the latest recalculation (price, middle, tendency, range) and the forecast's path over the last 48 hours, chart with a forecast as long as the period shown (1T → next trading day, 1W → 1 week, 1M → 1 month, 1J/5J/Max → 1 year; likely 50 % and possible 80 % range), a full-screen mode (⛶ Vollbild; native full screen or a full-window layer on iPhone), dragging back through up to 10 years of daily prices, plain-language outlook for one week and one month, mini forecast per asset in the list, live “Kurs-Check” (trend, last month, today's move vs. normal, RSI, position in the 12-month range, current news mood), winners/losers, news, sortable list by category.

**Expert mode:** 50/200-day averages, Bollinger bands, all support/resistance levels, automatic trend lines (rising support line under all closes since its first turning point, falling resistance line over them; marked “gebrochen” once a close is more than 1 % beyond) and Fibonacci retracements in the chart, a table of levels with touches and the chance of closing beyond each within 5 days, average true range (ATR 14), performance 1W–5Y, volatility, max drawdown, beta/correlation to the S&P 500, RSI, MACD, model details (base rate, raw model probability, backtest coverage), forecast table per day and CSV export for Excel.

## Online (phone and PC)

**https://web-page-at.github.io/MarktRadar/** – runs on GitHub, no PC needed. A GitHub Actions job (`.github/workflows/pages.yml`) loads prices and news, retrains the model once per trading day and publishes the result to GitHub Pages. GitHub's own timer turned out to be unreliable (33 instead of several hundred runs in ten days), so every run starts the next one itself: about every **5 minutes** on weekdays 07:00–21:30 UTC (European and US trading hours) and every 20 minutes otherwise. A half-hourly schedule only restarts the chain if it ever breaks, and a failed Pages deployment is retried once. The trained model and the saved forecasts are kept as JSON on the `data` branch. On the iPhone: open the link in Safari → Share → **Add to Home Screen**.

Each run also re-enables the workflow via the API, so GitHub's 60-day inactivity pause cannot stop it.

**When Yahoo fails.** If one asset cannot be loaded, the page keeps its last good data and marks it with the time it is from. If the S&P 500 or VIX series fails, the last saved series is used, so forecasts never disappear. A live quote that is more than 40 % away from the last close is treated as broken and replaced by that close. The fallbacks are kept in `backup.json` on the `data` branch. The page checks a tiny stamp file every minute (not while the tab is in the background) and only then downloads new data.

## Start on Windows

1. Install Python 3.12 or later.
2. Double-click `Start_MarktRadar.bat`. It creates a virtual environment if needed, starts the server and opens the browser.

Or in PowerShell in this folder:

```powershell
.venv\Scripts\python.exe server.py --open
```

The page opens at `http://localhost:8000`. On the very first start the server loads ten years of prices and trains the model (about 30–60 seconds); the page shows the progress. After that, data refreshes every five minutes in the background and the last data is saved, so a restart shows prices immediately.

## What the model does (v3)

**Likely range (the part that works).** Volatility clusters, so how far a price may move is predictable. A HAR volatility model forecasts volatility from 1/5/22-day high-low (Parkinson) volatility, 60-day volatility, an EWMA and the VIX. Since v3 there is a separate fitted and tested model for each of the next 1, 2, 3, 4 and 5 trading days and for one month (21 days); per-asset quantiles of past scaled returns give the 80 % and the 50 % range for each of them.

**Direction / tendency (v3.1, honestly reported).** Every update (≈5 min) shows a tendency per asset – rising or falling with a probability – recalculated from the latest price and the live VIX. It starts from each asset's historical up-rate over 5 trading days and shifts it with the market-fear regime (VIX level and VIX vs. 3-month VIX), fitted separately for US stocks, European stocks, indices, commodities and crypto/FX with strong shrinkage. This was the best of about 800 tested variants (12-month trend following, 1–6-month momentum, 1-day/1-week reversal, 200-day trend, turn-of-month and weekday effects, VIX regime, all combined; pooled or per asset class; 5 and 21 days), checked walk-forward and then once on an untouched final year. Result: hit rate 54.7 % vs. 54.7 % for “always the more frequent direction”, Brier skill +0.04 %, day-clustered t = 1.05 → **not significant**. Momentum and trend following were slightly harmful in 2017–2026. So the tendency is shown with its measured hit rate and labelled as a weak signal; every forecast is stored and the live direction hit rate is reported.

**Validation.** Everything is tested walk-forward: train only on the past, test the next half year, repeat (half-year test blocks, 21-day purge gap). Results on 10 years of data (Nov 2026):

| | v1 (old) | v2 (new) |
|---|---|---|
| Direction, held-out | balanced accuracy 33–36% (3 classes, chance = 33%) | AUC 0.48, accuracy 55.0% vs. 55.1% for “always up” → no edge, so base rate is used |
| 5-day range | ±1.5×vol, coverage not stated (measured 84%, width 13.5%) | 80% target, measured **80.0%**, width **11.8%** (−13%), per stock 77–85% |
| Training time | ~10 s per stock on every refresh | ~20 s for all stocks once per day, in the background |

**v3 vs. v2.1** (same walk-forward test, ≈66 000 held-out forecasts per horizon, Nov 2026):

| Horizon | v2.1: 80 % / 50 % range hit rate | v3: 80 % / 50 % range hit rate | v3 average 80 % width |
|---|---|---|---|
| 1 day | 81.7 % / 54.7 % | 80.2 % / 49.6 % | 4.6 % |
| 3 days | 80.5 % / 53.0 % | 79.9 % / 49.1 % | 8.3 % |
| 5 days | 80.4 % / 52.5 % | 80.0 % / 49.0 % | 10.8 % |
| 1 month (21 days) | 79.0 % / 50.8 % | 80.0 % / 49.3 % | 23.4 % |

**1-year range (v3.4, Dec 2026).** The chart's forecast is as long as the period shown, so the 1J, 5J and Max views need a 1-year range. It has its own volatility and quantile model (252 trading days), tested walk-forward with a 1-year purge gap (57 893 held-out cases, mid-2020 to 2025): 80 % range hit **79.3 %**, 50 % range **50.5 %**, average 80 % width 97 %. Longer horizons are not shown: ten years of data hold too few independent periods to test them. The **middle** of the 1-year range is not learned from these assets, because they were chosen in 2026 and are the winners of the last decade (learned per asset, NVDA and AMD would get +40–60 % a year). It is fixed instead: stocks and indices +6 % a year (long-run price return), commodities, crypto and currencies ±0. Compared walk-forward (pinball loss over all five quantiles, lower is better): learned per asset 0.5063, per asset class 0.5013, no drift at all 0.5353, fixed +6 %/±0 0.5078. The fixed middle is as good as the learned ones for European stocks and indices and better for crypto and commodities; it loses only on US stocks, where the hindsight selection is strongest. The page labels it as an assumption, not as a direction forecast.

v2.1 derived the daily bands from the 5-day range, so the inner “likely” band was too wide (hit 53–55 % instead of 50 %); v3 fits each day directly. Also tested and rejected because they did not improve held-out results: implied-volatility indices for Nasdaq, gold and oil (VXN, GVZ, OVX), the VIX term structure (VIX9D, VIX3M) and cross-sectional reversal/momentum ranks. The direction model still has no edge (AUC 0.49), so the up-probability stays at the historical base rate.

**Live track record.** Every day's forecast is saved in `marktradar.sqlite3` (table `forecasts`) and scored after five trading days: did the price land in the range, did the tendency point the right way, and how good was the up-probability (Brier score)? The “How accurate is the model?” panel shows the result. Each asset uses its own trading session: a day that is still trading (crypto every day, European stocks in the morning, futures overnight) is never used as the final close, and a forecast is opened again if it was scored too early. A forecast dated on a day that later disappears from the data (holiday or weekend bar) counts from the next trading day.

**Can the range be trained better? (tested, Dec 2026).** Nine further variants were compared with the current model on ≈100 000 cases per horizon (walk-forward, pinball loss over all five quantiles, which rewards ranges that are both narrow and correctly calibrated): stronger or weaker per-asset shrinkage (k = 250 / 2000), the leverage effect (falling prices raise future volatility), S&P 500 volatility as an extra input, asset-class intercepts, VIX-regime-dependent quantile shapes, quantiles from the last five years only, and combinations. None was significantly better (all |t| < 2; the best changed the loss by +0.04 % at 5 days and +0.28 % at one month), several were worse, and regime-dependent shapes broke the calibration in calm and turbulent markets. The spread of per-asset hit rates (76–84 % around the 80 % target) matches what pure chance produces with ≈400 independent weeks per asset. So the current model stays: with daily data it is at its limit. A second round (Dec 2026, ≈72 000 cases per horizon) added close-to-close and overnight-gap volatility (opening prices), a separate volatility model per asset class, and both: the 80 % width at 5 days stayed at 11.6 %, the loss changed by −0.02 % to −0.44 % (all |t| < 1.6, not significant). A narrower range would simply be wrong more often, so the page shows the likely 50 % range as the filled cone and the 80 % range as dashed lines.

**Support and resistance (tested, Dec 2026).** Levels come from the last 12 months: daily highs and lows that were turning points (highest/lowest of the 5 days before and after), clustered when they lie within about half a day's typical move (strength = number of touches), plus the 52-week and 10-day high and low. Simple mode shows the nearest resistance and support in every chart; each level also gets the chance of closing beyond it within 5 trading days, read from the calibrated range model. Whether levels make the forecast more accurate was tested on ≈98 000 cases over 10 years: prices did **not** stop at levels more often than volatility alone predicts (closing beyond a resistance within 1 sd: 39.3 % observed vs. 39.3 % expected; t < 1.4 for every distance band), and distance to levels, their strength or “near a level” flags did not improve the 5-day direction (t between −0.7 and +0.3, final year included). So the levels are shown for orientation and do not change the forecast.

**Company news weeks (v3.3, tested).** Quarterly results move a stock far more than a normal day, but their dates are not in the free data. They leave a trace, though: the largest move of each quarter (at least 2.5× the 60-day volatility), and companies report in about the same week every year. If such an event happened 364 ± 6 days before a day in the forecast window, a report is expected. On 10 years of data the old model hit its 5-day range in only 75.5 % of these weeks (80.2 % otherwise; one month: 76.6 % vs. 81.6 %). The model now learns separate range shapes for weeks with and without expected company news: 77.4 % in those weeks, overall accuracy unchanged. The page shows the expected date.

**Important news.** Every headline is checked for topics that typically move prices strongly (quarterly results, network/technology upgrades incl. quantum security, approvals/ETFs, takeovers, legal/regulatory action, hacks/outages, central banks, analyst ratings, management changes, insolvency). Fresh important headlines (24 h) are shown in the outlook and the Kurs-Check. The forecast reacts to them through the market: it is recalculated every 5 minutes, so a price jump or a wider intraday range changes the range and tendency at once. Whether important headlines should widen the range in advance is tested live (every forecast stores whether there was important news; the quality panel compares the hit rates).

**News.** Yahoo Finance RSS headlines are re-read on every run and get a weighted keyword/phrase sentiment with simple negation handling. The mood is shown in the Kurs-Check but is not used by the range model, because there is no free historical news archive to prove that it helps. Instead it is tested live: the mood is stored with every forecast and, after five trading days, the app reports how often prices rose after positive vs. negative headlines. News still reaches the forecast indirectly: when news moves the price or widens today's high–low range, the next run (≈5 min later) widens the range accordingly.

**AI analysis (background, buy / hold / sell with a trading plan).** An open AI model reads the latest news and writes an analysis for every asset. It runs in its own workflow (`.github/workflows/ai.yml`, code in `ai.py`) on the GitHub Actions runner itself: [llama.cpp](https://github.com/ggml-org/llama.cpp) on the CPU with Google's open model **Gemma 4 E4B** (Apache 2.0, 4-bit, ≈4.6 GB, cached between runs). It is free for public repositories and needs no account or key. GitHub Models, the first choice, was retired by GitHub on 30 July 2026.

For each asset the AI collects up to 30 headlines from the last 14 days from Google News (German and English searches, many sources) and Yahoo Finance. It gives them to the model together with the marketRadar figures (price, returns, volatility, 80 % range, tendency and its measured hit rate, support/resistance, expected company news). The model must use only these headlines plus clearly marked background knowledge and cite every news item by number (resolved to the real source link). Its answer has to follow a fixed JSON schema that the model server enforces. The answer covers:
- what is new, the current situation, and arguments for and against
- upcoming dates and a check of circulating price predictions
- risks and three scenarios
- KAUFEN / HALTEN / VERKAUFEN with confidence, for the short term (1–4 weeks) and the medium term (6–12 months)
- a **trading plan**: a buy zone, target 1 and 2 (sell), a stop, when to buy or sell, and how long the plan is valid (5–30 days)

The plan's levels must come from the marketRadar data (support/resistance, range edges). `ai.py` checks them: the buy zone must lie at or below the price, the targets above it, and the stop below the buy zone, all at plausible distances. Otherwise no plan is shown. Model comparison on the runner (4 CPU cores, Dec 2026, same 3 assets): Gemma 4 E4B and Qwen 3.5 4B take ≈5 minutes per analysis and give usable German analyses with correct references; Gemma 4 12B takes over 12 minutes and is too slow for 44 assets. One pass over all assets takes ≈4 hours. Each asset is renewed about every 12 hours (stock analyses are not renewed on weekends). Every run starts the next one, and results are saved on the `ai` branch, which the site update reads. The page shows the rating on the 🤖 button and draws the plan in the chart (green buy zone, blue sell line, red stop; switchable in expert mode). The full analysis opens in a dialog. The dialog also holds a very detailed prompt for your own analysis with live web search (e.g. in Claude).

**Fact check.** Every price and percentage the AI writes is compared with its input (price data block and headlines): prices must match a given value within 0.4 % (or the rounding of the number), percentages may also be distances between given prices. Dates, indicator values (RSI, MACD, P/E) and time spans are skipped. The dialog shows “k of n figures found” and lists the ones that were not found. Each plan level is also matched to the data point it comes from (support/resistance, range edges, averages, 12-month high/low, within 1.2 %); a level without a match is marked as freely chosen. In the benchmark 92–93 % of the figures were found; most of the rest were sums or rounded values.

**The AI is tested like the model.** Every rating and plan is stored with the price at that time (`ai.json` on the `ai` branch). After 5 trading days the page reports how often prices rose after KAUFEN vs. HALTEN vs. VERKAUFEN, and the average return. After a plan's validity ends it reports how often the buy zone was reached and, after buying there, whether target 1 or the stop came first (daily closes), with the average result. A small AI reading headlines has no proven edge over the market. Its ratings and price levels are an opinion summary, not a forecast and not investment advice.

## API

- `GET /api/overview` – prices, trading state per asset, key figures (returns 1W–5Y, RSI, MACD, averages, volatility, drawdown, beta), last month and intraday chart data, forecasts, news, model metrics and track record (`?force=1` triggers a refresh). Key figures are computed on the server from the full daily history; longer charts load `/api/history` on demand.
- `GET /api/stamp.json` – only the time of the last update; the page polls this tiny file every minute and downloads the overview only when it changed
- `GET /api/model` – full walk-forward metrics including per-stock and per-horizon results
- `GET /api/live/<TICKER>.json` – every recalculated forecast of the last 48 hours (time, price, up-probability, 80 % range low/mid/high)
- `GET /api/history/<TICKER>.json` – all daily closes of one asset (non-alphanumeric characters replaced by `_`)
- `GET /api/ai/<TICKER>.json` – the latest AI analysis of one asset (static site only; same file naming)
- `GET /api/health` – refresh status

## iPhone and notifications

The page is installable as a PWA. For the iPhone the server must be reachable on your Wi-Fi: start it with `$env:HOST="0.0.0.0"; .venv\Scripts\python.exe server.py` and open `http://<PC-IP>:8000`. iOS notifications need HTTPS and a home-screen installation. While the page is open and notifications are allowed, it alerts once per day when a favourite (or, without favourites, one of the assets in the top strip) moves ±3 % or more.

## Data and model limits

Prices may be delayed, incomplete or temporarily unavailable. This is an experimental learning project; backtest results do not guarantee future accuracy and nothing here is investment advice.

Prices come from Yahoo Finance's chart endpoint and headlines from Yahoo Finance RSS and Google News RSS; the AI analysis uses the open model Gemma 4 E4B (Apache 2.0) via llama.cpp. Before public or commercial redistribution, review Yahoo's terms and the display and redistribution rights for the market data and news.
