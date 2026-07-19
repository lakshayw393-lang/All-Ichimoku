# ☁️ Ichimoku Strategy Suite — Live Dashboard

A Streamlit dashboard that screens a live equity universe (NYSE · NASDAQ · TSX)
and backtests **nine** Ichimoku-based strategies, long and short, across
multiple timeframes. Data comes from Yahoo Finance via `yfinance`.

Each strategy has two tabs: a **🔎 screener** (where every ticker sits on the
latest closed bar) and a **backtest** (portfolio equity curve, exit breakdown,
monthly P&L, and a downloadable trade log). All sidebar filters — timeframe,
direction, market cap, exchanges, universe size, ADX, date range — apply to
every tab at once.

> ⚠️ **Not financial advice.** This is a research and educational tool. Yahoo
> data can be delayed or wrong; backtests are idealized (no slippage, no
> commissions, fills at bar close/next-open) and past performance says nothing
> about the future. Trade at your own risk.

---

## The nine strategies

| # | Strategy | One-line idea | Exit |
|---|----------|---------------|------|
| 1 | **Chikou v2** | Trend already aligned (TK bullish & rising) + clean Chikou breakout, triggered at/below the cloud top, ADX gate | 50% at 1:1, then Kijun trail |
| 2 | **TK Cross** | A recent TK gold cross **below** the cloud → wait → clean Chikou breakout, Tenkan rising, price above SMA50, ADX gate | 50% at 1:1, then Kijun trail |
| 3 | **Under Kumo** | TK cross + price still **under** the cloud + Chikou breakout + a **higher-timeframe** close above its cloud | 50% at 1:1, then Kijun trail |
| 4 | **Kumo Break** | Candle **closes across** the cloud top (TK bullish, both lines rising); short side **fades** failed breakouts on a bearish engulfing / big-red candle | 10% SL · 30% TP · time stop · reversal flip |
| 5 | **TK Aligned** | Tenkan **> Kijun** and **both sloping up** (fresh alignment only), ADX gate | 50% at 1:1, then Kijun trail |
| 6 | **Kumo Pullback** | 3-phase: arm on a cloud breakout → pull back and retest the Tenkan → trigger when price reclaims the pullback high & Tenkan | 50% at 1:1, then Kijun trail |
| 7 | **Blue Line Bounce** | Break above cloud → shallow pullback taps the **rising Tenkan** and bounces → **blue > red** + **Chikou breakout** hard-gated at the trigger | 50% at 1:1, then Kijun trail |
| 8 | **Chikou Breakout** | The classic video method, **unfiltered**: gold cross below the kumo **arms** the setup → **wait** → enter on a clean **Chikou breakout**; a close back through the cloud disarms | 50% at 1:1, then Kijun trail |
| 9 | **Ichimoku Basic** | Price **tests/breaks** the cloud top + Tenkan > Kijun + both rising | **3-target ladder**: −10% SL · +10% (50%) · +20% (25%) · +25% (25%) |

**Strategies 7–9 are the newest.** Notes:

- **Blue Line Bounce** and **Chikou Breakout** overlap with earlier strategies
  on purpose — they're the *purist* versions so you can A/B them against the
  filtered ones (e.g. Chikou Breakout vs. TK Cross with its SMA50/ADX gates).
- **Chikou Breakout** is **stateful and patient**: once a gold-cross-below-kumo
  arms it, it waits as many candles as it takes for the Chikou to clear —
  there's no fixed bar window. It only gives up if price closes back to the
  wrong side of the cloud with the TK order flipped.
- **Ichimoku Basic** enters on **every** qualifying bar (it's a
  test/breakout scanner, not a fresh-trigger strategy), so it naturally
  produces many overlapping signals — that's faithful to the original script.
  Its 3-target ladder is unique in the suite.

---

## Run it locally

Requires Python 3.11–3.13.

```bash
# 1. clone your repo
git clone https://github.com/<your-username>/<your-repo>.git
cd <your-repo>

# 2. (recommended) a virtual environment
python3 -m venv .venv
source .venv/bin/activate         # Windows: .venv\Scripts\activate

# 3. install dependencies
pip install -r requirements.txt

# 4. launch
python3 -m streamlit run ichimoku_dashboard.py
```

Streamlit opens a browser tab at `http://localhost:8501`. First load builds the
universe and downloads prices, so give it a moment; use the sidebar
**↻ Force refresh** to clear the cache.

---

## Deploy on Streamlit Community Cloud (free)

1. **Push this repo to GitHub** (see the next section if you're starting from
   loose files).

2. Go to **<https://share.streamlit.io>** and sign in with GitHub.

3. Click **Create app → Deploy a public app from GitHub**.

4. Fill in:
   - **Repository**: `<your-username>/<your-repo>`
   - **Branch**: `main`
   - **Main file path**: `ichimoku_dashboard.py`

5. (Optional) **Advanced settings → Python version → 3.12** to match
   `runtime.txt`.

6. Click **Deploy**. The first build installs everything in
   `requirements.txt` (a few minutes). After that you get a public URL like
   `https://<your-app>.streamlit.app`.

Every push to `main` redeploys automatically. If a build fails, open
**Manage app → logs** — it's almost always a dependency version; adjust
`requirements.txt` and push again.

> **Heads-up on Yahoo data in the cloud.** Streamlit Cloud shares outbound IPs
> across many apps, so `yfinance` can get rate-limited or occasionally return
> empty frames. If the app loads but shows no data, wait a minute and hit
> **↻ Force refresh**, or reduce **Universe size** in the sidebar. The built-in
> fallback ticker list keeps the app usable if Yahoo's screener is unavailable.

---

## Push loose files to a new GitHub repo

If you downloaded these files individually, here's the whole flow from scratch:

```bash
# in the folder that contains ichimoku_dashboard.py, requirements.txt, etc.
git init
git add .
git commit -m "Ichimoku Strategy Suite"
git branch -M main

# create an empty repo on github.com first (no README), then:
git remote add origin https://github.com/<your-username>/<your-repo>.git
git push -u origin main
```

Then follow the Streamlit deploy steps above.

---

## Repo layout

```
.
├── ichimoku_dashboard.py     # the whole app (single file)
├── requirements.txt          # pinned dependencies
├── runtime.txt               # pins Python 3.12 for Streamlit Cloud
├── .streamlit/
│   └── config.toml           # dark theme + server settings
├── .gitignore
├── LICENSE
└── README.md
```

## Configuration

Strategy thresholds live as constants near the top of `ichimoku_dashboard.py`
(position size, stop buffers, the Ichimoku Basic ladder percentages, the Blue
Line Bounce / Chikou Breakout tolerances, etc.). Universe, timeframe, direction,
ADX, market-cap floor, and date range are all controlled live from the sidebar.

## Tech

Python · Streamlit · pandas · numpy · plotly · yfinance. Ichimoku, ADX, and all
signal/backtest logic are implemented from scratch (no TA library dependency).
