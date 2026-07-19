"""
Ichimoku Dual-Strategy — LIVE DASHBOARD (long + short)
======================================================
Run from a terminal (NOT a notebook):

    python3 -m streamlit run ichimoku_dashboard.py

STRATEGY 1 — "Chikou v2" (inside/below cloud breakout):
  trend already aligned (TK bullish & rising) + clean Chikou breakout
  + ADX gate, triggered at/below cloud top. Mirrored for shorts.

STRATEGY 2 — "TK Cross" (early-reversal, from the classic TK+Chikou method):
  LONG : a recent Tenkan/Kijun GOLD cross BELOW the kumo (early reversal
         heads-up) -> wait -> enter on a CLEAN Chikou breakout candle,
         Tenkan sloping up, price ABOVE SMA(50), ADX gate.
  SHORT: recent TK DEATH cross ABOVE the kumo -> clean Chikou breakdown,
         Tenkan sloping down, price BELOW SMA(50), ADX gate.
  Signals on the wrong side of SMA(50) are ignored.
  Stop: beyond Kijun or the swing (whichever is wider). Exits: 50% at 1:1,
  runner rides the Kijun trail ("ride the trend as long as Kijun holds").

Both strategies share: screener tab (7-condition matrix on latest bar)
and portfolio backtest tab. Sidebar filters apply to all tabs.
"""

import time
import traceback
from datetime import datetime, timedelta, timezone

import numpy as np
import pandas as pd
import streamlit as st
import plotly.graph_objects as go
import yfinance as yf

# yfinance screener is optional — older versions don't have it
try:
    from yfinance import screen, EquityQuery
    HAS_SCREENER = True
except ImportError:
    HAS_SCREENER = False

# ─── PAGE ─────────────────────────────────────────────────────────────────────
st.set_page_config(page_title="Ichimoku Strategies — Live",
                   page_icon="☁️", layout="wide")
st.markdown("""
<style>
  .block-container {padding-top: 1.2rem;}
  [data-testid="stMetric"] {
      background: rgba(28, 33, 48, 0.55);
      border: 1px solid rgba(120, 140, 190, 0.25);
      border-radius: 10px; padding: 10px 14px;
  }
</style>
""", unsafe_allow_html=True)

# ─── CONSTANTS (bar-based, timeframe-agnostic) ───────────────────────────────
SLOPE_LOOKBACK   = 3
CHIKOU_SHIFT     = 26
SWING_LOOKBACK   = 10
ADX_PERIOD       = 14
SMA_PERIOD       = 50
STOP_BUFFER        = 0.005
KIJUN_TRAIL_BUFFER = 0.005
PARTIAL_RR         = 1.0
PARTIAL_FRACTION   = 0.50
INITIAL_CAPITAL    = 100_000
POSITION_SIZE      = 5_000
MAX_POSITIONS      = 20
MIN_BARS           = 140

# Kumo Breakout strategy (fixed-exit style, from the standalone script)
KUMO_SL_PCT        = 0.10   # 10% stop loss (both sides)
KUMO_TP_PCT        = 0.30   # 30% take profit (longs)
KUMO_TP_SHORT_PCT  = 0.10   # 10% take profit (fade shorts)
KUMO_HOLD_DAYS     = 14     # max holding period in trading days
BIG_RED_MULT       = 1.5    # "big red" = body >= 1.5x avg body of last 10 bars
BARS_PER_DAY       = {"15 min": 26, "1 Hour": 7, "4 Hour": 2, "1 Day": 1}

# TK Aligned strategy (blue>red & both rising) — uses shared scale-out exits
# (no extra constants; reuses SLOPE_LOOKBACK, STOP_BUFFER, PARTIAL_* etc.)

# Kumo Pullback strategy (3-phase armed breakout -> Tenkan retest -> bounce)
TENKAN_TOL       = 0.005   # pullback low may dip TENKAN_TOL below Tenkan
PULLBACK_MAX_AGE = 10      # bars the armed breakout stays valid waiting for pullback
PB_USE_SMA50     = True    # regime gate: require close > SMA50 on the breakout bar
PB_STOP_MODE     = "kijun" # "kijun" | "kumo" | "pullback_low" — hard stop reference

# Blue Line Bounce strategy (user's 4-rule Tenkan-support method)
#   ① price breaks ABOVE the cloud (arm)  ② pullback taps the RISING Tenkan
#   and bounces  ③ Tenkan > Kijun (blue > red) at the trigger  ④ Chikou breakout
#   (close > close[26]). Distinct from Kumo Pullback: TK ordering + Tenkan slope
#   are HARD-gated at the trigger bar. Shorts mirror everything.
BLB_TENKAN_TOL     = 0.005  # pullback extreme may pierce Tenkan by this fraction
BLB_PULLBACK_MAX   = 10     # bars the armed breakout waits for a Tenkan retest
BLB_USE_SMA50      = False  # optional regime gate on the trigger bar
BLB_STOP_MODE      = "tenkan_swing"  # "tenkan_swing" | "kijun" | "pullback_low"

# Chikou Breakout strategy (faithful video method — no SMA/ADX filters)
#   ① prior trend  ② TK gold cross BELOW kumo (long) / death cross ABOVE (short)
#   arms the setup — a heads-up, NOT an entry  ③ wait (as long as it takes)
#   ④ enter on the candle where Chikou (close) breaks past the price 26 bars back
#   — a CLEAN break. Stateful: a close back to the wrong side of the cloud (with
#   TK flipped) disarms. Stop below Kijun or swing (wider); ride the Kijun trail.
CB_CLEAN_MARGIN  = 0.001  # Chikou must clear the past extreme by this fraction

# Ichimoku Basic strategy (from the standalone Cloud-Breakout backtest script)
#   ① price tests cloud top (within 1%) OR closes above it  ② Tenkan > Kijun
#   ③ both lines sloping up. Fixed 3-target ladder exit (longs; shorts mirror):
IB_TOUCH_BUFFER  = 0.01   # 1% tolerance below cloud top counts as a "test"
IB_UPPER_BAND    = 1.02   # ...and up to 2% above still counts as testing/breakout
IB_STOP_PCT      = 0.10   # −10% hard stop from entry
IB_T1_PCT        = 0.10   # +10% → sell 50%
IB_T2_PCT        = 0.20   # +20% → sell 50% of the remainder (25% of original)
IB_T3_PCT        = 0.25   # +25% → close the last 25%

TIMEFRAMES = {
    "15 min": ("15m", 59,   None),
    "1 Hour": ("1h",  729,  None),
    "4 Hour": ("1h",  729,  "4h"),
    "1 Day":  ("1d",  3650, None),
}

# ─── FALLBACK UNIVERSE (used if Yahoo screener is unavailable) ───────────────
FALLBACK_UNIVERSE = [
    ("NVDA","NASDAQ",3400),("MSFT","NASDAQ",3300),("AAPL","NASDAQ",3200),
    ("GOOGL","NASDAQ",2300),("AMZN","NASDAQ",2200),("META","NASDAQ",1500),
    ("AVGO","NASDAQ",1100),("TSLA","NASDAQ",1000),("BRK-B","NYSE",990),
    ("LLY","NYSE",800),("WMT","NYSE",780),("JPM","NYSE",700),("V","NYSE",620),
    ("XOM","NYSE",520),("ORCL","NYSE",510),("MA","NYSE",500),("UNH","NYSE",480),
    ("COST","NASDAQ",420),("PG","NYSE",400),("HD","NYSE",390),("NFLX","NASDAQ",380),
    ("JNJ","NYSE",370),("ABBV","NYSE",340),("BAC","NYSE",330),("CRM","NYSE",290),
    ("KO","NYSE",290),("TMUS","NASDAQ",280),("CVX","NYSE",270),("AMD","NASDAQ",260),
    ("MRK","NYSE",250),("CSCO","NASDAQ",250),("ADBE","NASDAQ",240),("PEP","NASDAQ",230),
    ("ACN","NYSE",230),("LIN","NASDAQ",220),("MCD","NYSE",220),("TMO","NYSE",210),
    ("WFC","NYSE",210),("GE","NYSE",200),("ABT","NYSE",200),("IBM","NYSE",200),
    ("QCOM","NASDAQ",190),("PM","NYSE",190),("AXP","NYSE",190),("CAT","NYSE",180),
    ("INTU","NASDAQ",180),("DIS","NYSE",180),("MS","NYSE",180),("NOW","NYSE",180),
    ("ISRG","NASDAQ",180),("VZ","NYSE",170),("GS","NYSE",170),("TXN","NASDAQ",170),
    ("BKNG","NASDAQ",160),("AMGN","NASDAQ",160),("RTX","NYSE",160),("T","NYSE",160),
    ("PLTR","NASDAQ",150),("SPGI","NYSE",150),("UBER","NYSE",150),("CMCSA","NASDAQ",150),
    ("NEE","NYSE",150),("PFE","NYSE",150),("UNP","NYSE",140),("LOW","NYSE",140),
    ("BLK","NYSE",140),("HON","NASDAQ",140),("PGR","NYSE",140),("AMAT","NASDAQ",140),
    ("ETN","NYSE",130),("TJX","NYSE",130),("BSX","NYSE",130),("SYK","NYSE",130),
    ("COP","NYSE",130),("BX","NYSE",130),("PANW","NASDAQ",130),("DHR","NYSE",130),
    ("ADP","NASDAQ",120),("FI","NYSE",120),("VRTX","NASDAQ",120),("MU","NASDAQ",120),
    ("BMY","NYSE",110),("GILD","NASDAQ",110),("SBUX","NASDAQ",110),("LRCX","NASDAQ",110),
    ("MDT","NYSE",110),("ADI","NASDAQ",110),("MMC","NYSE",110),("PLD","NYSE",100),
    ("INTC","NASDAQ",100),("KLAC","NASDAQ",100),("ANET","NYSE",100),("UPS","NYSE",100),
    ("SO","NYSE",100),("CB","NYSE",100),("ELV","NYSE",95),("DE","NYSE",95),
    ("AMT","NYSE",95),("REGN","NASDAQ",95),("ICE","NYSE",90),("SHW","NYSE",90),
    ("MO","NYSE",90),("APH","NYSE",90),("CI","NYSE",90),("DUK","NYSE",90),
    ("WM","NYSE",85),("SCHW","NYSE",85),("ZTS","NYSE",85),("CME","NASDAQ",85),
    ("AON","NYSE",80),("GEV","NYSE",80),("CL","NYSE",80),("SNPS","NASDAQ",80),
    ("CDNS","NASDAQ",80),("EQIX","NASDAQ",80),("MCK","NYSE",80),("PH","NYSE",80),
    ("CVS","NYSE",80),("ITW","NYSE",75),("TGT","NYSE",75),("MSI","NYSE",75),
    ("CRWD","NASDAQ",75),("CEG","NASDAQ",75),("PNC","NYSE",75),("USB","NYSE",70),
    ("EOG","NYSE",70),("APD","NYSE",70),("FDX","NYSE",70),("CSX","NASDAQ",70),
    ("BDX","NYSE",70),("WELL","NYSE",70),("MMM","NYSE",70),("ORLY","NASDAQ",70),
    ("AJG","NYSE",65),("TDG","NYSE",65),("MAR","NASDAQ",65),("GD","NYSE",65),
    ("EMR","NYSE",65),("NOC","NYSE",65),("ABNB","NASDAQ",65),("COF","NYSE",60),
    ("NSC","NYSE",60),("ECL","NYSE",60),("ROP","NASDAQ",60),("SLB","NYSE",60),
    ("HLT","NYSE",60),("ADSK","NASDAQ",60),("MELI","NASDAQ",60),("PYPL","NASDAQ",60),
    ("AZO","NYSE",60),("WMB","NYSE",60),("TFC","NYSE",55),("PSA","NYSE",55),
    ("CARR","NYSE",55),("SPG","NYSE",55),("OKE","NYSE",55),("SRE","NYSE",55),
    ("DLR","NYSE",55),("AEP","NASDAQ",55),("GM","NYSE",55),("KMI","NYSE",55),
    ("JCI","NYSE",55),("TRV","NYSE",55),("FTNT","NASDAQ",55),("BK","NYSE",55),
    ("URI","NYSE",50),("AFL","NYSE",50),("CPRT","NASDAQ",50),("ALL","NYSE",50),
    ("MET","NYSE",50),("PCAR","NASDAQ",50),("NXPI","NASDAQ",50),("O","NYSE",50),
    ("AMP","NYSE",50),("DASH","NASDAQ",50),("SQ","NYSE",50),("MRVL","NASDAQ",50),
    ("RY.TO","TSX",180),("SHOP.TO","TSX",130),("TD.TO","TSX",110),
    ("ENB.TO","TSX",90),("BN.TO","TSX",80),("BMO.TO","TSX",75),
    ("CP.TO","TSX",75),("CNR.TO","TSX",75),("BNS.TO","TSX",65),
    ("CNQ.TO","TSX",60),("TRI.TO","TSX",60),("CM.TO","TSX",50),
    ("SU.TO","TSX",50),("ATD.TO","TSX",50),("CSU.TO","TSX",50),
    ("TRP.TO","TSX",45),("MFC.TO","TSX",45),("WCN.TO","TSX",45),
    ("NTR.TO","TSX",35),("FNV.TO","TSX",30),("SLF.TO","TSX",30),
    ("T.TO","TSX",30),("AEM.TO","TSX",30),("WPM.TO","TSX",25),
]

# ─── INDICATORS ───────────────────────────────────────────────────────────────
def ichimoku(df):
    hi, lo = df["High"], df["Low"]
    tenkan = (hi.rolling(9).max()  + lo.rolling(9).min())  / 2
    kijun  = (hi.rolling(26).max() + lo.rolling(26).min()) / 2
    senA   = ((tenkan + kijun) / 2).shift(26)
    senB   = ((hi.rolling(52).max() + lo.rolling(52).min()) / 2).shift(26)
    return pd.DataFrame({
        "tenkan": tenkan, "kijun": kijun,
        "cloud_top": np.maximum(senA, senB),
        "cloud_bot": np.minimum(senA, senB),
    }, index=df.index)


def adx(df, period=14):
    hi, lo, cl = df["High"], df["Low"], df["Close"]
    up_move, down_move = hi.diff(), -lo.diff()
    plus_dm  = np.where((up_move > down_move) & (up_move > 0), up_move, 0.0)
    minus_dm = np.where((down_move > up_move) & (down_move > 0), down_move, 0.0)
    prev_cl = cl.shift(1)
    tr = pd.concat([(hi - lo), (hi - prev_cl).abs(), (lo - prev_cl).abs()],
                   axis=1).max(axis=1)
    atr      = tr.ewm(alpha=1/period, adjust=False).mean()
    plus_dm  = pd.Series(plus_dm,  index=df.index).ewm(alpha=1/period, adjust=False).mean()
    minus_dm = pd.Series(minus_dm, index=df.index).ewm(alpha=1/period, adjust=False).mean()
    plus_di  = 100 * (plus_dm  / atr.replace(0, np.nan))
    minus_di = 100 * (minus_dm / atr.replace(0, np.nan))
    dx = 100 * (plus_di - minus_di).abs() / (plus_di + minus_di).replace(0, np.nan)
    return dx.ewm(alpha=1/period, adjust=False).mean()


def _arrays(df, htf_rule="4h"):
    """Common indicator arrays used by all strategies."""
    df = df.sort_index()
    ichi = ichimoku(df)
    A = {
        "df": df, "dates": df.index, "n": len(df),
        "o": df["Open"].values, "h": df["High"].values,
        "l": df["Low"].values,  "c": df["Close"].values,
        "tenkan": ichi["tenkan"].values, "kijun": ichi["kijun"].values,
        "cloud_top": ichi["cloud_top"].values,
        "cloud_bot": ichi["cloud_bot"].values,
        "adx": adx(df, ADX_PERIOD).values,
        "sma": df["Close"].rolling(SMA_PERIOD).mean().values,
        "htf_label": htf_rule,
    }
    # Higher-timeframe cloud position (lagged one HTF bar -> no lookahead)
    try:
        htf = df.resample(htf_rule, label="left", closed="left").agg({
            "Open": "first", "High": "max", "Low": "min", "Close": "last",
        }).dropna(how="any")
        hichi = ichimoku(htf)
        bull = (htf["Close"] > hichi["cloud_top"]).shift(1)
        bear = (htf["Close"] < hichi["cloud_bot"]).shift(1)
        A["htf_bull"] = (bull.reindex(df.index, method="ffill")
                             .fillna(False).values.astype(bool))
        A["htf_bear"] = (bear.reindex(df.index, method="ffill")
                             .fillna(False).values.astype(bool))
    except Exception:
        A["htf_bull"] = np.zeros(len(df), dtype=bool)
        A["htf_bear"] = np.zeros(len(df), dtype=bool)
    return A

# ─── STRATEGY 1: "Chikou v2" (inside/below cloud breakout) ───────────────────
def conds_v2(A, i, adx_min, clean_margin, direction, cross_lookback=None,
             flags=None, hold_bars=None):
    """Return ordered list of (label, bool) for the 7 v2 conditions at bar i."""
    t, k = A["tenkan"][i], A["kijun"][i]
    tp, kp = A["tenkan"][i-SLOPE_LOOKBACK], A["kijun"][i-SLOPE_LOOKBACK]
    o, h, l, c = A["o"][i], A["h"][i], A["l"][i], A["c"][i]
    if direction == "long":
        ref, cref = A["h"][i-CHIKOU_SHIFT], A["cloud_top"][i]
    else:
        ref, cref = A["l"][i-CHIKOU_SHIFT], A["cloud_bot"][i]
    if any(np.isnan(v) for v in [t, k, tp, kp, A["adx"][i], ref, cref]):
        return None
    rng = h - l
    if direction == "long":
        return [
            ("TK > KJ", t > k), ("Tenkan rising", t > tp), ("Kijun rising", k > kp),
            ("Chikou breakout", c > ref),
            ("Clean break", c > ref*(1+clean_margin) and c > o and rng > 0 and c >= (h+l)/2),
            (f"ADX ≥ {adx_min:g}", A["adx"][i] >= adx_min),
            ("In/below cloud", c <= cref),
        ]
    return [
        ("TK < KJ", t < k), ("Tenkan falling", t < tp), ("Kijun falling", k < kp),
        ("Chikou breakdown", c < ref),
        ("Clean break", c < ref*(1-clean_margin) and c < o and rng > 0 and c <= (h+l)/2),
        (f"ADX ≥ {adx_min:g}", A["adx"][i] >= adx_min),
        ("In/above cloud", c >= cref),
    ]


def stop_v2(A, i, direction):
    if direction == "long":
        return np.min(A["l"][i-SWING_LOOKBACK:i+1]) * (1 - STOP_BUFFER)
    return np.max(A["h"][i-SWING_LOOKBACK:i+1]) * (1 + STOP_BUFFER)

# ─── STRATEGY 2: "TK Cross" (video method + SMA50 filter) ────────────────────
def _cross_flags(A, direction, require_cloud_side=True):
    """Bool array of TK crosses. If require_cloud_side: gold cross must be
    below the kumo (long) / death cross above it (short). Otherwise any
    cross location counts."""
    t, k = A["tenkan"], A["kijun"]
    n = A["n"]
    out = np.zeros(n, dtype=bool)
    for j in range(1, n):
        if any(np.isnan(v) for v in [t[j], k[j], t[j-1], k[j-1]]):
            continue
        if direction == "long":
            crossed = t[j] > k[j] and t[j-1] <= k[j-1]
            if not require_cloud_side:
                out[j] = crossed
            else:
                cb = A["cloud_bot"][j]
                out[j] = crossed and not np.isnan(cb) and t[j] < cb
        else:
            crossed = t[j] < k[j] and t[j-1] >= k[j-1]
            if not require_cloud_side:
                out[j] = crossed
            else:
                ct = A["cloud_top"][j]
                out[j] = crossed and not np.isnan(ct) and t[j] > ct
    return out


def conds_v3(A, i, adx_min, clean_margin, direction, cross_lookback=15,
             flags=None, hold_bars=None):
    """Ordered (label, bool) list for the 7 TK-Cross conditions at bar i."""
    t, k = A["tenkan"][i], A["kijun"][i]
    tp = A["tenkan"][i-SLOPE_LOOKBACK]
    o, h, l, c = A["o"][i], A["h"][i], A["l"][i], A["c"][i]
    sma = A["sma"][i]
    ref = A["h"][i-CHIKOU_SHIFT] if direction == "long" else A["l"][i-CHIKOU_SHIFT]
    if any(np.isnan(v) for v in [t, k, tp, A["adx"][i], ref, sma]):
        return None
    if flags is None:
        flags = _cross_flags(A, direction, require_cloud_side=True)
    j0 = max(1, i - cross_lookback)
    recent_cross = bool(flags[j0:i+1].any())
    rng = h - l
    if direction == "long":
        return [
            (f"Gold cross <kumo ({cross_lookback} bars)", recent_cross),
            ("TK > KJ now", t > k),
            ("Tenkan rising", t > tp),
            ("Chikou breakout", c > ref),
            ("Clean break", c > ref*(1+clean_margin) and c > o and rng > 0 and c >= (h+l)/2),
            ("Price > SMA50", c > sma),
            (f"ADX ≥ {adx_min:g}", A["adx"][i] >= adx_min),
        ]
    return [
        (f"Death cross >kumo ({cross_lookback} bars)", recent_cross),
        ("TK < KJ now", t < k),
        ("Tenkan falling", t < tp),
        ("Chikou breakdown", c < ref),
        ("Clean break", c < ref*(1-clean_margin) and c < o and rng > 0 and c <= (h+l)/2),
        ("Price < SMA50", c < sma),
        (f"ADX ≥ {adx_min:g}", A["adx"][i] >= adx_min),
    ]


def stop_v3(A, i, direction):
    """Video rule: stop beyond Kijun or the swing — take the wider (safer)."""
    if direction == "long":
        base = min(A["kijun"][i], np.min(A["l"][i-SWING_LOOKBACK:i+1]))
        return base * (1 - STOP_BUFFER)
    base = max(A["kijun"][i], np.max(A["h"][i-SWING_LOOKBACK:i+1]))
    return base * (1 + STOP_BUFFER)

# ─── STRATEGY 3: "Under Kumo + HTF" ──────────────────────────────────────────
# LONG : TK gold cross (anywhere, within lookback) + price UNDER the cloud
#        + Chikou breakout + higher-timeframe close ABOVE its cloud.
# SHORT: mirror — death cross + price ABOVE cloud + Chikou breakdown
#        + HTF close BELOW its cloud. Enter on the qualifying candle close.
def conds_htf(A, i, adx_min, clean_margin, direction, cross_lookback=15,
              flags=None, hold_bars=None):
    t, k = A["tenkan"][i], A["kijun"][i]
    o, h, l, c = A["o"][i], A["h"][i], A["l"][i], A["c"][i]
    ref = A["h"][i-CHIKOU_SHIFT] if direction == "long" else A["l"][i-CHIKOU_SHIFT]
    cb, ct = A["cloud_bot"][i], A["cloud_top"][i]
    if any(np.isnan(v) for v in [t, k, ref, cb, ct]):
        return None
    if flags is None:
        flags = _cross_flags(A, direction, require_cloud_side=False)
    j0 = max(1, i - cross_lookback)
    recent_cross = bool(flags[j0:i+1].any())
    htf = A["htf_label"]
    if direction == "long":
        return [
            (f"Gold cross ({cross_lookback} bars)", recent_cross),
            ("TK > KJ now", t > k),
            ("Price under kumo", c < cb),
            ("Chikou breakout", c > ref * (1 + clean_margin)),
            (f"HTF({htf}) above kumo", bool(A["htf_bull"][i])),
        ]
    return [
        (f"Death cross ({cross_lookback} bars)", recent_cross),
        ("TK < KJ now", t < k),
        ("Price above kumo", c > ct),
        ("Chikou breakdown", c < ref * (1 - clean_margin)),
        (f"HTF({htf}) below kumo", bool(A["htf_bear"][i])),
    ]


# ─── STRATEGY 4: "Kumo Break" (breakout long / engulfing-fade short) ────────
# LONG : candle CLOSES ACROSS the cloud top (prev close <= cloud, now above)
#        + Tenkan > Kijun + both lines sloping up. Fixed exits:
#        10% SL / 30% TP / 14-trading-day time stop (from the original script).
# SHORT: the FAILED-BREAKOUT FADE — if a bearish engulfing candle forms
#        within 1–3 candles AFTER a valid breakout, short the engulfing close.
#        Mirrored fixed exits (10% SL above, 30% TP below, time stop).
def _kumo_breakout_flags(A, direction=None):
    """Bars where the full long breakout signal fired (direction-agnostic:
    the short fade also keys off bullish breakouts)."""
    n = A["n"]
    out = np.zeros(n, dtype=bool)
    c, ct = A["c"], A["cloud_top"]
    t, k = A["tenkan"], A["kijun"]
    for i in range(SLOPE_LOOKBACK + 1, n):
        vals = [c[i], c[i-1], ct[i], ct[i-1], t[i], k[i],
                t[i-SLOPE_LOOKBACK], k[i-SLOPE_LOOKBACK]]
        if any(np.isnan(v) for v in vals):
            continue
        out[i] = (c[i-1] <= ct[i-1] and c[i] > ct[i]        # closed across kumo
                  and t[i] > k[i]                            # TK bullish
                  and t[i] > t[i-SLOPE_LOOKBACK]             # tenkan rising
                  and k[i] > k[i-SLOPE_LOOKBACK])            # kijun rising
    return out


def _is_reversal(o, c, i, mult=None):
    """Bearish reversal candle: body-engulfing red candle OR a 'big red'
    candle whose body >= BIG_RED_MULT x the average body of the prior 10."""
    if mult is None:
        mult = BIG_RED_MULT
    if i < 11 or any(np.isnan(v) for v in [o[i], c[i], o[i-1], c[i-1]]):
        return False
    if c[i] >= o[i]:                      # must be red
        return False
    # engulfing
    prev_top, prev_bot = max(o[i-1], c[i-1]), min(o[i-1], c[i-1])
    if o[i] >= prev_top and c[i] <= prev_bot:
        return True
    # big red
    bodies = np.abs(c[i-10:i] - o[i-10:i])
    avg = np.nanmean(bodies)
    return bool(avg > 0 and (o[i] - c[i]) >= mult * avg)


def _fade_entry_flags(A, breakout_flags, hold_bars):
    """Short-entry bars: the FIRST reversal candle after each breakout,
    within the long's holding window (the long exits there and flips)."""
    n = A["n"]
    o, c = A["o"], A["c"]
    fade = np.zeros(n, dtype=bool)
    for j in np.where(breakout_flags)[0]:
        end = min(j + hold_bars, n - 1)
        for m in range(j + 1, end + 1):
            if _is_reversal(o, c, m):
                fade[m] = True
                break
    return fade


def conds_kumo(A, i, adx_min, clean_margin, direction, cross_lookback=15,
               flags=None, hold_bars=14):
    if flags is None or not isinstance(flags, dict):
        flags = {"breakout": _kumo_breakout_flags(A)}
    bo = flags["breakout"]
    if direction == "long":
        c, ct = A["c"], A["cloud_top"]
        t, k = A["tenkan"][i], A["kijun"][i]
        vals = [c[i], c[i-1], ct[i], ct[i-1], t, k,
                A["tenkan"][i-SLOPE_LOOKBACK], A["kijun"][i-SLOPE_LOOKBACK]]
        if any(np.isnan(v) for v in vals):
            return None
        return [
            ("Closed across kumo", bool(c[i-1] <= ct[i-1] and c[i] > ct[i])),
            ("TK > KJ", bool(t > k)),
            ("Tenkan rising", bool(t > A["tenkan"][i-SLOPE_LOOKBACK])),
            ("Kijun rising", bool(k > A["kijun"][i-SLOPE_LOOKBACK])),
        ]
    # short: flip on the first reversal candle during the long's life
    if "fade" not in flags:
        flags["fade"] = _fade_entry_flags(A, bo, hold_bars)
    recent_breakout = bool(bo[max(0, i-hold_bars):i].any())
    return [
        (f"Kumo breakout ≤{hold_bars} bars ago", recent_breakout),
        ("Reversal candle (engulf/big red)", bool(flags["fade"][i])),
    ]


def stop_kumo(A, i, direction):
    entry = A["c"][i]
    return entry * (1 - KUMO_SL_PCT) if direction == "long" \
        else entry * (1 + KUMO_SL_PCT)


# ─── STRATEGY 5: "TK Aligned" (blue > red & both sloping up) ─────────────────
# LONG : Tenkan (blue) > Kijun (red) AND both lines sloping up over the last
#        SLOPE_LOOKBACK bars. Fresh-trigger only (the alignment/slope must not
#        already have held on the prior bar) so we enter once per swing, not
#        every bar the trend persists. SHORT mirrors: blue < red & both down.
#        Stop beyond the swing; shared scale-out (50% at 1:1 + Kijun trail).
def conds_tk_aligned(A, i, adx_min, clean_margin, direction, cross_lookback=None,
                     flags=None, hold_bars=None):
    t, k = A["tenkan"][i], A["kijun"][i]
    tp, kp = A["tenkan"][i-SLOPE_LOOKBACK], A["kijun"][i-SLOPE_LOOKBACK]
    # prior-bar values to detect a *fresh* alignment (avoid re-firing every bar)
    t1, k1 = A["tenkan"][i-1], A["kijun"][i-1]
    tp1 = A["tenkan"][i-1-SLOPE_LOOKBACK]
    kp1 = A["kijun"][i-1-SLOPE_LOOKBACK]
    if any(np.isnan(v) for v in [t, k, tp, kp, t1, k1, tp1, kp1, A["adx"][i]]):
        return None
    if direction == "long":
        aligned_now  = t > k and t > tp and k > kp
        aligned_prev = t1 > k1 and t1 > tp1 and k1 > kp1
        return [
            ("Tenkan > Kijun", bool(t > k)),
            ("Tenkan rising",  bool(t > tp)),
            ("Kijun rising",   bool(k > kp)),
            ("Fresh alignment", bool(aligned_now and not aligned_prev)),
            (f"ADX ≥ {adx_min:g}", bool(A["adx"][i] >= adx_min)),
        ]
    aligned_now  = t < k and t < tp and k < kp
    aligned_prev = t1 < k1 and t1 < tp1 and k1 < kp1
    return [
        ("Tenkan < Kijun", bool(t < k)),
        ("Tenkan falling", bool(t < tp)),
        ("Kijun falling",  bool(k < kp)),
        ("Fresh alignment", bool(aligned_now and not aligned_prev)),
        (f"ADX ≥ {adx_min:g}", bool(A["adx"][i] >= adx_min)),
    ]


# ─── STRATEGY 6: "Kumo Pullback" (3-phase armed breakout) ───────────────────
# Phase 1 (arm)    : close crosses ABOVE cloud top (prev close <= top)
#                    + Chikou confirm (close > close[26]) + optional close>SMA50.
# Phase 2 (pullback): within PULLBACK_MAX_AGE bars, price retests Tenkan
#                    (low <= Tenkan*(1+TENKAN_TOL)) while the cloud still holds
#                    (low > cloud top). A close back below cloud top invalidates.
# Phase 3 (trigger) : after a pullback is seen, enter when close > pullback_high
#                    AND close > Tenkan. Fill next bar open (no look-ahead).
# Exit: default Kijun trailing stop; hard stop below Kijun/Kumo/pullback-low
#       (PB_STOP_MODE); invalidation exit if close < cloud top.
# This strategy is STATEFUL across bars, so it has its own signal builder
# (find_signals_pullback) rather than a per-bar conds() function.
def _pullback_stop(A, i, entry_idx, pullback_low, direction):
    """Hard stop reference for a Kumo Pullback long (shorts mirror)."""
    if direction == "long":
        if PB_STOP_MODE == "kumo":
            base = A["cloud_top"][i]
        elif PB_STOP_MODE == "pullback_low":
            base = pullback_low
        else:  # "kijun" (default, matches the suite's convention)
            base = A["kijun"][i]
        if np.isnan(base):
            base = pullback_low
        return min(base, pullback_low) * (1 - STOP_BUFFER)
    if PB_STOP_MODE == "kumo":
        base = A["cloud_bot"][i]
    elif PB_STOP_MODE == "pullback_low":
        base = pullback_low   # = pullback_high for shorts
    else:
        base = A["kijun"][i]
    if np.isnan(base):
        base = pullback_low
    return max(base, pullback_low) * (1 + STOP_BUFFER)


def find_signals_pullback(strat, ticker, df, adx_min, clean_margin, direction,
                          cross_lookback=15, htf_rule="4h", hold_bars=14):
    """Stateful 3-phase scan. Emits standard event dicts (Kijun-trail exits)
    compatible with run_backtest / simulate_trade."""
    if df is None or len(df) < MIN_BARS:
        return []
    A = _arrays(df, htf_rule=htf_rule)
    c, o, h, l = A["c"], A["o"], A["h"], A["l"]
    top, bot = A["cloud_top"], A["cloud_bot"]
    tenkan, kijun, sma = A["tenkan"], A["kijun"], A["sma"]
    n = A["n"]
    start = 52 + CHIKOU_SHIFT + max(SLOPE_LOOKBACK, SWING_LOOKBACK,
                                    ADX_PERIOD, SMA_PERIOD) + 2
    events = []
    armed = False
    armed_expiry = -1
    pullback_seen = False
    pullback_high = np.nan   # for shorts this holds the pullback LOW
    is_long = direction == "long"

    for i in range(start, n):
        cloud_ref = top[i] if is_long else bot[i]
        cloud_ref_p = top[i-1] if is_long else bot[i-1]
        if any(np.isnan(v) for v in [c[i], c[i-1], cloud_ref, cloud_ref_p,
                                     tenkan[i], kijun[i], c[i-CHIKOU_SHIFT]]):
            continue

        # ---- Phase 1: arm the setup on a fresh cloud breakout ----
        if not armed:
            if is_long:
                broke = c[i] > cloud_ref and c[i-1] <= cloud_ref_p
                chikou_ok = c[i] > c[i-CHIKOU_SHIFT]
                regime_ok = (not PB_USE_SMA50) or (not np.isnan(sma[i]) and c[i] > sma[i])
            else:
                broke = c[i] < cloud_ref and c[i-1] >= cloud_ref_p
                chikou_ok = c[i] < c[i-CHIKOU_SHIFT]
                regime_ok = (not PB_USE_SMA50) or (not np.isnan(sma[i]) and c[i] < sma[i])
            if broke and chikou_ok and regime_ok:
                armed = True
                armed_expiry = i + PULLBACK_MAX_AGE
                pullback_seen = False
                pullback_high = np.nan
            continue

        # ---- armed: watch for invalidation, pullback, then trigger ----
        # Invalidation: a close back through the cloud top (regime broken)
        if (is_long and c[i] < cloud_ref) or (not is_long and c[i] > cloud_ref):
            armed = False
            pullback_seen = False
            continue
        if i > armed_expiry:              # setup went stale, disarm
            armed = False
            pullback_seen = False
            continue

        # ---- Phase 2: qualify a pullback that retests Tenkan ----
        if not pullback_seen:
            if is_long:
                touched = l[i] <= tenkan[i] * (1 + TENKAN_TOL)
                cloud_holds = l[i] > cloud_ref     # must NOT dip into the cloud
                if touched and cloud_holds:
                    pullback_seen = True
                    pullback_high = h[i]
            else:
                touched = h[i] >= tenkan[i] * (1 - TENKAN_TOL)
                cloud_holds = h[i] < cloud_ref
                if touched and cloud_holds:
                    pullback_seen = True
                    pullback_high = l[i]           # pullback LOW for shorts
            continue

        # ---- Phase 3: trigger the entry (bounce reclaims) ----
        if is_long:
            trigger = c[i] > pullback_high and c[i] > tenkan[i]
        else:
            trigger = c[i] < pullback_high and c[i] < tenkan[i]
        if not trigger:
            continue

        # fill at NEXT bar open (no look-ahead); fall back to close at series end
        fill_idx = i + 1
        if fill_idx < n and not np.isnan(o[fill_idx]):
            entry = o[fill_idx]
        else:
            fill_idx = i
            entry = c[i]
        stop = _pullback_stop(A, i, i, pullback_high, direction)
        risk = (entry - stop) if is_long else (stop - entry)
        # reset state (one trade per armed breakout) before validity checks
        armed = False
        pullback_seen = False
        if risk <= 0 or np.isnan(entry):
            continue
        tp1 = (entry + PARTIAL_RR*risk) if is_long else (entry - PARTIAL_RR*risk)
        events.append({
            "ticker": ticker, "direction": direction, "strategy": strat,
            "entry_idx": fill_idx, "entry_date": A["dates"][fill_idx],
            "entry_price": entry, "init_stop": stop, "tp1": tp1,
            "risk_per_share": risk, "exit_style": "scale",
            "max_bars": hold_bars,
            "_close": A["c"], "_high": A["h"], "_low": A["l"], "_open": A["o"],
            "_kijun": A["kijun"], "_dates": A["dates"], "_n": A["n"],
        })
    return events


def status_pullback(A, i, direction):
    """Screener view: where does the LATEST bar sit in the 3-phase cycle?
    Replays the state machine up to bar i and returns an ordered
    (label, bool) list plus a human-readable phase string."""
    c, o, h, l = A["c"], A["o"], A["h"], A["l"]
    top, bot = A["cloud_top"], A["cloud_bot"]
    tenkan, sma = A["tenkan"], A["sma"]
    is_long = direction == "long"
    start = 52 + CHIKOU_SHIFT + max(SLOPE_LOOKBACK, SWING_LOOKBACK,
                                    ADX_PERIOD, SMA_PERIOD) + 2
    armed = False; armed_expiry = -1; pullback_seen = False
    pullback_high = np.nan; breakout_bar = -1; triggered_here = False

    for j in range(start, i + 1):
        cloud_ref = top[j] if is_long else bot[j]
        cloud_ref_p = top[j-1] if is_long else bot[j-1]
        if any(np.isnan(v) for v in [c[j], c[j-1], cloud_ref, cloud_ref_p,
                                     tenkan[j], c[j-CHIKOU_SHIFT]]):
            continue
        if not armed:
            if is_long:
                broke = c[j] > cloud_ref and c[j-1] <= cloud_ref_p
                chikou_ok = c[j] > c[j-CHIKOU_SHIFT]
                regime_ok = (not PB_USE_SMA50) or (not np.isnan(sma[j]) and c[j] > sma[j])
            else:
                broke = c[j] < cloud_ref and c[j-1] >= cloud_ref_p
                chikou_ok = c[j] < c[j-CHIKOU_SHIFT]
                regime_ok = (not PB_USE_SMA50) or (not np.isnan(sma[j]) and c[j] < sma[j])
            if broke and chikou_ok and regime_ok:
                armed = True; armed_expiry = j + PULLBACK_MAX_AGE
                pullback_seen = False; breakout_bar = j
            continue
        if (is_long and c[j] < cloud_ref) or (not is_long and c[j] > cloud_ref):
            armed = False; pullback_seen = False; continue
        if j > armed_expiry:
            armed = False; pullback_seen = False; continue
        if not pullback_seen:
            if is_long:
                if l[j] <= tenkan[j]*(1+TENKAN_TOL) and l[j] > cloud_ref:
                    pullback_seen = True; pullback_high = h[j]
            else:
                if h[j] >= tenkan[j]*(1-TENKAN_TOL) and h[j] < cloud_ref:
                    pullback_seen = True; pullback_high = l[j]
            continue
        if is_long:
            trig = c[j] > pullback_high and c[j] > tenkan[j]
        else:
            trig = c[j] < pullback_high and c[j] < tenkan[j]
        if trig:
            if j == i:
                triggered_here = True
            armed = False; pullback_seen = False

    if triggered_here:
        phase = "🔫 TRIGGER (entry)"
    elif armed and pullback_seen:
        phase = "🟡 Pullback seen — awaiting bounce"
    elif armed:
        phase = "🟢 Armed — awaiting Tenkan retest"
    else:
        phase = "— idle"
    return [
        ("Armed (breakout live)", bool(armed)),
        ("Pullback retested Tenkan", bool(pullback_seen)),
        ("Trigger on this bar", bool(triggered_here)),
    ], phase, breakout_bar


# ─── STRATEGY 7: "Blue Line Bounce" (user's 4-rule Tenkan-support method) ────
# The setup, verbatim from the user's rules:
#   1. Price breaks ABOVE the cloud                          → arm
#   2. Pullback takes support on the RISING Tenkan (blue),
#      then bounces off it                                    → qualify + trigger
#   3. Tenkan (blue) > Kijun (red)                            → hard gate @ trigger
#   4. Chikou span above price 26 bars back (close>close[26]) → hard gate @ trigger
# Shorts mirror: break BELOW cloud, tap the FALLING Tenkan from below, blue<red,
# Chikou breakdown. Stateful across bars (like Kumo Pullback) so it ships its own
# signal builder + status replay rather than a per-bar conds() function.
def _blb_stop(A, i, pullback_extreme, direction):
    """Hard stop for a Blue Line Bounce entry. Default 'tenkan_swing' = beyond
    the recent swing OR the pullback extreme, whichever is safer (wider)."""
    is_long = direction == "long"
    if is_long:
        if BLB_STOP_MODE == "kijun":
            base = A["kijun"][i]
        elif BLB_STOP_MODE == "pullback_low":
            base = pullback_extreme
        else:  # tenkan_swing
            base = min(np.min(A["l"][i-SWING_LOOKBACK:i+1]), pullback_extreme)
        if np.isnan(base):
            base = pullback_extreme
        return min(base, pullback_extreme) * (1 - STOP_BUFFER)
    if BLB_STOP_MODE == "kijun":
        base = A["kijun"][i]
    elif BLB_STOP_MODE == "pullback_low":
        base = pullback_extreme       # = pullback HIGH for shorts
    else:
        base = max(np.max(A["h"][i-SWING_LOOKBACK:i+1]), pullback_extreme)
    if np.isnan(base):
        base = pullback_extreme
    return max(base, pullback_extreme) * (1 + STOP_BUFFER)


def find_signals_blb(strat, ticker, df, adx_min, clean_margin, direction,
                     cross_lookback=15, htf_rule="4h", hold_bars=14):
    """Stateful scan for the Blue Line Bounce. Emits standard scale-out event
    dicts (Kijun-trail exits) compatible with run_backtest / simulate_trade."""
    if df is None or len(df) < MIN_BARS:
        return []
    A = _arrays(df, htf_rule=htf_rule)
    c, o, h, l = A["c"], A["o"], A["h"], A["l"]
    top, bot = A["cloud_top"], A["cloud_bot"]
    tenkan, kijun, sma = A["tenkan"], A["kijun"], A["sma"]
    n = A["n"]
    start = 52 + CHIKOU_SHIFT + max(SLOPE_LOOKBACK, SWING_LOOKBACK,
                                    ADX_PERIOD, SMA_PERIOD) + 2
    events = []
    armed = False
    armed_expiry = -1
    pullback_seen = False
    pullback_ext = np.nan     # pullback LOW (long) / pullback HIGH (short)
    is_long = direction == "long"

    for i in range(start, n):
        cloud_ref = top[i] if is_long else bot[i]
        cloud_ref_p = top[i-1] if is_long else bot[i-1]
        if any(np.isnan(v) for v in [c[i], c[i-1], cloud_ref, cloud_ref_p,
                                     tenkan[i], kijun[i],
                                     tenkan[i-SLOPE_LOOKBACK],
                                     c[i-CHIKOU_SHIFT]]):
            continue

        # ── Phase 1: arm on a fresh break through the cloud (rule 1) ──
        if not armed:
            if is_long:
                broke = c[i] > cloud_ref and c[i-1] <= cloud_ref_p
            else:
                broke = c[i] < cloud_ref and c[i-1] >= cloud_ref_p
            if broke:
                armed = True
                armed_expiry = i + BLB_PULLBACK_MAX
                pullback_seen = False
                pullback_ext = np.nan
            continue

        # ── armed: invalidation / staleness ──
        # a close back through the cloud kills the setup (regime broken)
        if (is_long and c[i] < cloud_ref) or (not is_long and c[i] > cloud_ref):
            armed = False
            pullback_seen = False
            continue
        if i > armed_expiry:
            armed = False
            pullback_seen = False
            continue

        # ── Phase 2: pullback taps the RISING Tenkan (rule 2) ──
        if not pullback_seen:
            tk_rising = tenkan[i] > tenkan[i-SLOPE_LOOKBACK]
            tk_falling = tenkan[i] < tenkan[i-SLOPE_LOOKBACK]
            if is_long:
                touched = l[i] <= tenkan[i] * (1 + BLB_TENKAN_TOL)
                holds = l[i] > cloud_ref            # must not fall into cloud
                if touched and holds and tk_rising:
                    pullback_seen = True
                    pullback_ext = l[i]
            else:
                touched = h[i] >= tenkan[i] * (1 - BLB_TENKAN_TOL)
                holds = h[i] < cloud_ref
                if touched and holds and tk_falling:
                    pullback_seen = True
                    pullback_ext = h[i]
            continue

        # ── Phase 3: bounce trigger + rules 2/3/4 hard-gated ──
        if is_long:
            bounced = c[i] > pullback_ext and c[i] > tenkan[i]  # rule 2 bounce
            tk_order = tenkan[i] > kijun[i]                      # rule 3 blue>red
            tk_slope = tenkan[i] > tenkan[i-SLOPE_LOOKBACK]      # rule 2 rising
            chikou = c[i] > c[i-CHIKOU_SHIFT]                    # rule 4
            regime = (not BLB_USE_SMA50) or (not np.isnan(sma[i]) and c[i] > sma[i])
        else:
            bounced = c[i] < pullback_ext and c[i] < tenkan[i]
            tk_order = tenkan[i] < kijun[i]
            tk_slope = tenkan[i] < tenkan[i-SLOPE_LOOKBACK]
            chikou = c[i] < c[i-CHIKOU_SHIFT]
            regime = (not BLB_USE_SMA50) or (not np.isnan(sma[i]) and c[i] < sma[i])

        if not (bounced and tk_order and tk_slope and chikou and regime):
            continue

        # fill at NEXT bar open (no look-ahead); fall back to close at series end
        fill_idx = i + 1
        if fill_idx < n and not np.isnan(o[fill_idx]):
            entry = o[fill_idx]
        else:
            fill_idx = i
            entry = c[i]
        stop = _blb_stop(A, i, pullback_ext, direction)
        risk = (entry - stop) if is_long else (stop - entry)
        armed = False           # one trade per armed breakout
        pullback_seen = False
        if risk <= 0 or np.isnan(entry):
            continue
        tp1 = (entry + PARTIAL_RR*risk) if is_long else (entry - PARTIAL_RR*risk)
        events.append({
            "ticker": ticker, "direction": direction, "strategy": strat,
            "entry_idx": fill_idx, "entry_date": A["dates"][fill_idx],
            "entry_price": entry, "init_stop": stop, "tp1": tp1,
            "risk_per_share": risk, "exit_style": "scale",
            "max_bars": hold_bars,
            "_close": A["c"], "_high": A["h"], "_low": A["l"], "_open": A["o"],
            "_kijun": A["kijun"], "_dates": A["dates"], "_n": A["n"],
        })
    return events


def status_blb(A, i, direction):
    """Screener replay for Blue Line Bounce: replays the state machine up to
    bar i, returns an ordered (label, bool) condition list + a phase string.
    The condition flags describe the LATEST bar so the 7-column matrix and the
    'near-setup' logic in render_screener stay meaningful."""
    c, o, h, l = A["c"], A["o"], A["h"], A["l"]
    top, bot = A["cloud_top"], A["cloud_bot"]
    tenkan, kijun, sma = A["tenkan"], A["kijun"], A["sma"]
    is_long = direction == "long"
    start = 52 + CHIKOU_SHIFT + max(SLOPE_LOOKBACK, SWING_LOOKBACK,
                                    ADX_PERIOD, SMA_PERIOD) + 2
    armed = False; armed_expiry = -1; pullback_seen = False
    pullback_ext = np.nan; breakout_bar = -1; triggered_here = False

    for j in range(start, i + 1):
        cloud_ref = top[j] if is_long else bot[j]
        cloud_ref_p = top[j-1] if is_long else bot[j-1]
        if any(np.isnan(v) for v in [c[j], c[j-1], cloud_ref, cloud_ref_p,
                                     tenkan[j], kijun[j],
                                     tenkan[j-SLOPE_LOOKBACK],
                                     c[j-CHIKOU_SHIFT]]):
            continue
        if not armed:
            broke = (c[j] > cloud_ref and c[j-1] <= cloud_ref_p) if is_long \
                else (c[j] < cloud_ref and c[j-1] >= cloud_ref_p)
            if broke:
                armed = True; armed_expiry = j + BLB_PULLBACK_MAX
                pullback_seen = False; breakout_bar = j; pullback_ext = np.nan
            continue
        if (is_long and c[j] < cloud_ref) or (not is_long and c[j] > cloud_ref):
            armed = False; pullback_seen = False; continue
        if j > armed_expiry:
            armed = False; pullback_seen = False; continue
        if not pullback_seen:
            if is_long:
                if (l[j] <= tenkan[j]*(1+BLB_TENKAN_TOL) and l[j] > cloud_ref
                        and tenkan[j] > tenkan[j-SLOPE_LOOKBACK]):
                    pullback_seen = True; pullback_ext = l[j]
            else:
                if (h[j] >= tenkan[j]*(1-BLB_TENKAN_TOL) and h[j] < cloud_ref
                        and tenkan[j] < tenkan[j-SLOPE_LOOKBACK]):
                    pullback_seen = True; pullback_ext = h[j]
            continue
        if is_long:
            trig = (c[j] > pullback_ext and c[j] > tenkan[j]
                    and tenkan[j] > kijun[j]
                    and tenkan[j] > tenkan[j-SLOPE_LOOKBACK]
                    and c[j] > c[j-CHIKOU_SHIFT])
        else:
            trig = (c[j] < pullback_ext and c[j] < tenkan[j]
                    and tenkan[j] < kijun[j]
                    and tenkan[j] < tenkan[j-SLOPE_LOOKBACK]
                    and c[j] < c[j-CHIKOU_SHIFT])
        if trig:
            if j == i:
                triggered_here = True
            armed = False; pullback_seen = False

    # per-condition flags for the LATEST bar (screener matrix)
    if is_long:
        price_vs_cloud = bool(c[i] > top[i]) if not np.isnan(top[i]) else False
        tk_order = bool(tenkan[i] > kijun[i])
        tk_slope = bool(tenkan[i] > tenkan[i-SLOPE_LOOKBACK])
        chikou = bool(c[i] > c[i-CHIKOU_SHIFT])
        c1_lbl = "Price above cloud"
    else:
        price_vs_cloud = bool(c[i] < bot[i]) if not np.isnan(bot[i]) else False
        tk_order = bool(tenkan[i] < kijun[i])
        tk_slope = bool(tenkan[i] < tenkan[i-SLOPE_LOOKBACK])
        chikou = bool(c[i] < c[i-CHIKOU_SHIFT])
        c1_lbl = "Price below cloud"

    if triggered_here:
        phase = "🔫 TRIGGER (bounce entry)"
    elif armed and pullback_seen:
        phase = "🟡 Bounced off Tenkan — confirming"
    elif armed:
        phase = "🟢 Armed — awaiting Tenkan tap"
    else:
        phase = "— idle"

    cl = [
        (c1_lbl, price_vs_cloud),
        ("Armed (broke cloud)", bool(armed)),
        ("Pullback tapped Tenkan", bool(pullback_seen)),
        ("Blue > Red" if is_long else "Blue < Red", tk_order),
        ("Tenkan rising" if is_long else "Tenkan falling", tk_slope),
        ("Chikou breakout" if is_long else "Chikou breakdown", chikou),
        ("Trigger on this bar", bool(triggered_here)),
    ]
    return cl, phase, breakout_bar


# ─── STRATEGY 8: "Chikou Breakout" (faithful video method) ──────────────────
# The classic 4-step method from the lesson, WITHOUT the extra SMA50/ADX gates
# that TK Cross layers on — so you can compare the pure method side by side:
#   1. Prior trend                                                     (context)
#   2. TK gold cross BELOW the kumo (long) / death cross ABOVE (short) (heads-up)
#      — explicitly NOT an entry
#   3. Wait
#   4. Enter on the candle where the Chikou span (close) breaks past the price
#      26 bars back — a CLEAN break (clears the past extreme by CB_CLEAN_MARGIN,
#      candle closes in the breakout direction, in the top/bottom half of range).
# Stop below Kijun or the swing (whichever is wider/safer). Shared scale-out
# exit rides the Kijun trail ("ride the trend as long as Kijun holds").
def _chikou_clean_break(A, i, direction):
    o, h, l, c = A["o"][i], A["h"][i], A["l"][i], A["c"][i]
    ref = A["h"][i-CHIKOU_SHIFT] if direction == "long" else A["l"][i-CHIKOU_SHIFT]
    if np.isnan(ref):
        return False
    rng = h - l
    m = CB_CLEAN_MARGIN
    if direction == "long":
        return bool(c > ref*(1+m) and c > o and rng > 0 and c >= (h+l)/2)
    return bool(c < ref*(1-m) and c < o and rng > 0 and c <= (h+l)/2)


def find_signals_chikou_breakout(strat, ticker, df, adx_min, clean_margin,
                                 direction, cross_lookback=15, htf_rule="4h",
                                 hold_bars=14):
    """Stateful scan: a TK cross on the correct side of the kumo ARMS the setup;
    we then WAIT (however long it takes) for a clean Chikou breakout to TRIGGER.
    A close back to the wrong side of the cloud (with TK flipped) disarms.
    Emits standard scale-out event dicts (Kijun-trail exits)."""
    if df is None or len(df) < MIN_BARS:
        return []
    A = _arrays(df, htf_rule=htf_rule)
    c = A["c"]
    top, bot = A["cloud_top"], A["cloud_bot"]
    t, k = A["tenkan"], A["kijun"]
    n = A["n"]
    is_long = direction == "long"
    flags = _cross_flags(A, direction, require_cloud_side=True)
    # Chikou Breakout doesn't use SMA50/ADX, so it can begin scanning as soon as
    # the Ichimoku cloud + Chikou shift are valid — this matters because the
    # arming TK cross often happens well before the SMA50-based warmup completes.
    start = 52 + CHIKOU_SHIFT + SLOPE_LOOKBACK + 2
    events = []
    armed = False
    for i in range(start, n):
        if any(np.isnan(v) for v in [t[i], k[i], A["h"][i-CHIKOU_SHIFT]]):
            continue
        if flags[i]:                        # arm on a fresh qualifying cross
            armed = True
        if not armed:
            continue
        # regime invalidation: price decisively back on the wrong side of cloud
        if is_long and not np.isnan(bot[i]) and c[i] < bot[i] and t[i] < k[i]:
            armed = False
            continue
        if (not is_long) and not np.isnan(top[i]) and c[i] > top[i] and t[i] > k[i]:
            armed = False
            continue
        tk_ok = (t[i] > k[i]) if is_long else (t[i] < k[i])
        if not tk_ok:
            continue
        if not _chikou_clean_break(A, i, direction):
            continue
        entry = c[i]
        stop = stop_v3(A, i, direction)
        risk = (entry - stop) if is_long else (stop - entry)
        armed = False                       # one trade per arm
        if risk <= 0 or np.isnan(entry):
            continue
        tp1 = (entry + PARTIAL_RR*risk) if is_long else (entry - PARTIAL_RR*risk)
        events.append({
            "ticker": ticker, "direction": direction, "strategy": strat,
            "entry_idx": i, "entry_date": A["dates"][i],
            "entry_price": entry, "init_stop": stop, "tp1": tp1,
            "risk_per_share": risk, "exit_style": "scale",
            "max_bars": hold_bars,
            "_close": A["c"], "_high": A["h"], "_low": A["l"], "_open": A["o"],
            "_kijun": A["kijun"], "_dates": A["dates"], "_n": A["n"],
        })
    return events


def status_chikou_breakout(A, i, direction):
    """Screener replay: has a qualifying cross armed the setup, and where does the
    latest bar sit (idle / armed-waiting / trigger)?"""
    c = A["c"]; top, bot = A["cloud_top"], A["cloud_bot"]
    t, k = A["tenkan"], A["kijun"]
    is_long = direction == "long"
    flags = _cross_flags(A, direction, require_cloud_side=True)
    start = 52 + CHIKOU_SHIFT + SLOPE_LOOKBACK + 2
    armed = False; triggered_here = False
    for j in range(start, i + 1):
        if any(np.isnan(v) for v in [t[j], k[j], A["h"][j-CHIKOU_SHIFT]]):
            continue
        if flags[j]:
            armed = True
        if not armed:
            continue
        if is_long and not np.isnan(bot[j]) and c[j] < bot[j] and t[j] < k[j]:
            armed = False; continue
        if (not is_long) and not np.isnan(top[j]) and c[j] > top[j] and t[j] > k[j]:
            armed = False; continue
        tk_ok = (t[j] > k[j]) if is_long else (t[j] < k[j])
        if tk_ok and _chikou_clean_break(A, j, direction):
            if j == i:
                triggered_here = True
            armed = False
    ref = A["h"][i-CHIKOU_SHIFT] if is_long else A["l"][i-CHIKOU_SHIFT]
    chikou = (bool(c[i] > ref) if is_long else bool(c[i] < ref)) \
        if not np.isnan(ref) else False
    tk_now = bool(t[i] > k[i]) if is_long else bool(t[i] < k[i])
    clean = _chikou_clean_break(A, i, direction)
    if triggered_here:
        phase = "🌊 TRIGGER — Chikou breakout"
    elif armed:
        phase = "🟢 Armed (cross fired) — waiting for Chikou"
    else:
        phase = "— idle (no qualifying cross)"
    cl = [
        ("Cross fired (armed)", bool(armed or triggered_here)),
        ("TK > KJ now" if is_long else "TK < KJ now", tk_now),
        ("Chikou breakout" if is_long else "Chikou breakdown", chikou),
        ("Clean break candle", bool(clean)),
        ("Trigger on this bar", bool(triggered_here)),
    ]
    return cl, phase, -1


# ─── STRATEGY 9: "Ichimoku Basic" (cloud-test/breakout + 3-target ladder) ───
# Straight port of the standalone Cloud-Breakout backtest:
#   ① price TESTS the cloud top (within IB_TOUCH_BUFFER below, up to IB_UPPER_BAND
#      above) OR closes above it   ② Tenkan > Kijun   ③ both lines sloping up.
# SHORT mirrors around the cloud BOTTOM. Fixed-ladder exit (see simulate_ladder):
#   −10% stop · +10% sell 50% · +20% sell 50% of remainder · +25% close the rest.
def conds_ichimoku_basic(A, i, adx_min, clean_margin, direction,
                         cross_lookback=None, flags=None, hold_bars=None):
    t, k = A["tenkan"][i], A["kijun"][i]
    tp, kp = A["tenkan"][i-SLOPE_LOOKBACK], A["kijun"][i-SLOPE_LOOKBACK]
    c = A["c"][i]
    if direction == "long":
        band = A["cloud_top"][i]
    else:
        band = A["cloud_bot"][i]
    if any(np.isnan(v) for v in [t, k, tp, kp, band]):
        return None
    if direction == "long":
        above = c > band
        testing = band * (1 - IB_TOUCH_BUFFER) <= c <= band * IB_UPPER_BAND
        return [
            ("Tests/breaks cloud top", bool(above or testing)),
            ("Tenkan > Kijun", bool(t > k)),
            ("Tenkan rising", bool(t > tp)),
            ("Kijun rising", bool(k > kp)),
        ]
    below = c < band
    testing = band * (2 - IB_UPPER_BAND) <= c <= band * (1 + IB_TOUCH_BUFFER)
    return [
        ("Tests/breaks cloud bottom", bool(below or testing)),
        ("Tenkan < Kijun", bool(t < k)),
        ("Tenkan falling", bool(t < tp)),
        ("Kijun falling", bool(k < kp)),
    ]


def stop_ichimoku_basic(A, i, direction):
    entry = A["c"][i]
    return entry * (1 - IB_STOP_PCT) if direction == "long" \
        else entry * (1 + IB_STOP_PCT)


STRATEGIES = {
    "Chikou v2":  {"conds": conds_v2,  "stop": stop_v2,   "flags": None},
    "TK Cross":   {"conds": conds_v3,  "stop": stop_v3,
                   "flags": lambda A, d: _cross_flags(A, d, True)},
    "Under Kumo": {"conds": conds_htf, "stop": stop_v2,
                   "flags": lambda A, d: _cross_flags(A, d, False)},
    "Kumo Break": {"conds": conds_kumo, "stop": stop_kumo,
                   "flags": lambda A, d: {"breakout": _kumo_breakout_flags(A)},
                   "exit_style": "pct"},
    "TK Aligned": {"conds": conds_tk_aligned, "stop": stop_v2, "flags": None},
    "Kumo Pullback": {"conds": None, "stop": None, "flags": None,
                      "find": find_signals_pullback,
                      "status": status_pullback, "exit_style": "scale"},
    "Blue Line Bounce": {"conds": None, "stop": None, "flags": None,
                         "find": find_signals_blb,
                         "status": status_blb, "exit_style": "scale"},
    "Chikou Breakout": {"conds": None, "stop": None, "flags": None,
                        "find": find_signals_chikou_breakout,
                        "status": status_chikou_breakout,
                        "exit_style": "scale"},
    "Ichimoku Basic": {"conds": conds_ichimoku_basic,
                       "stop": stop_ichimoku_basic, "flags": None,
                       "exit_style": "ladder"},
}

# ─── SIGNAL SCAN (shared) ─────────────────────────────────────────────────────
def find_signals(strat, ticker, df, adx_min, clean_margin, direction,
                 cross_lookback=15, htf_rule="4h", hold_bars=14):
    S = STRATEGIES[strat]
    # stateful strategies supply their own signal builder
    if S.get("find") is not None:
        return S["find"](strat, ticker, df, adx_min, clean_margin, direction,
                         cross_lookback=cross_lookback, htf_rule=htf_rule,
                         hold_bars=hold_bars)
    if df is None or len(df) < MIN_BARS:
        return []
    A = _arrays(df, htf_rule=htf_rule)
    flags = S["flags"](A, direction) if S["flags"] is not None else None
    events = []
    start = 52 + CHIKOU_SHIFT + max(SLOPE_LOOKBACK, SWING_LOOKBACK,
                                    ADX_PERIOD, SMA_PERIOD) + 2
    for i in range(start, A["n"]):
        cl = S["conds"](A, i, adx_min, clean_margin, direction,
                        cross_lookback=cross_lookback, flags=flags,
                        hold_bars=hold_bars)
        if cl is None or not all(v for _, v in cl):
            continue
        entry = A["c"][i]
        ladder = None
        if S.get("exit_style") == "pct":
            stop = stop_kumo(A, i, direction)
            tp1 = (entry * (1 + KUMO_TP_PCT) if direction == "long"
                   else entry * (1 - KUMO_TP_SHORT_PCT))
            risk = abs(entry - stop)
        elif S.get("exit_style") == "ladder":
            # Ichimoku Basic: fixed −10% stop + 3-target ladder (see simulate_ladder)
            stop = stop_ichimoku_basic(A, i, direction)
            if direction == "long":
                ladder = (entry*(1+IB_T1_PCT), entry*(1+IB_T2_PCT), entry*(1+IB_T3_PCT))
            else:
                ladder = (entry*(1-IB_T1_PCT), entry*(1-IB_T2_PCT), entry*(1-IB_T3_PCT))
            tp1 = ladder[0]                 # first target, for the metrics/RR display
            risk = abs(entry - stop)
        else:
            stop = S["stop"](A, i, direction)
            risk = (entry - stop) if direction == "long" else (stop - entry)
            if risk <= 0:
                continue
            tp1 = (entry + PARTIAL_RR*risk if direction == "long"
                   else entry - PARTIAL_RR*risk)
        ev = {
            "ticker": ticker, "direction": direction, "strategy": strat,
            "entry_idx": i, "entry_date": A["dates"][i],
            "entry_price": entry, "init_stop": stop, "tp1": tp1,
            "risk_per_share": risk,
            "exit_style": S.get("exit_style", "scale"),
            "max_bars": hold_bars,
            "_close": A["c"], "_high": A["h"], "_low": A["l"],
            "_open": A["o"],
            "_kijun": A["kijun"], "_dates": A["dates"], "_n": A["n"],
        }
        if ladder is not None:
            ev["ladder"] = ladder
        events.append(ev)
    return events


def latest_conditions(strat, df, adx_min, clean_margin, direction,
                      cross_lookback=15, htf_rule="4h", hold_bars=14):
    """Condition list on the last closed bar, for the screener."""
    if df is None or len(df) < MIN_BARS:
        return None
    A = _arrays(df, htf_rule=htf_rule)
    i = A["n"] - 1
    if i < 52 + CHIKOU_SHIFT + SMA_PERIOD:
        return None
    S = STRATEGIES[strat]
    # stateful strategies report their phase via a status() replay
    if S.get("status") is not None:
        cl, phase, _ = S["status"](A, i, direction)
        return cl, float(A["c"][i]), float(A["adx"][i]), phase
    flags = S["flags"](A, direction) if S["flags"] is not None else None
    cl = S["conds"](A, i, adx_min, clean_margin, direction,
                    cross_lookback=cross_lookback, flags=flags,
                    hold_bars=hold_bars)
    if cl is None:
        return None
    return cl, float(A["c"][i]), float(A["adx"][i])

# ─── TRADE SIM + PORTFOLIO (shared, direction-aware) ─────────────────────────
def simulate_ladder(e, shares):
    """Ichimoku Basic 3-target ladder (longs; shorts mirror):
      • −10% hard stop (worst-case fill on the bar low / high)
      • +10% → sell 50% of the position
      • +20% → sell 50% of what remains (25% of original)
      • +25% → close the last 25%
    A stop check runs first each bar (matches the standalone backtest). If the
    series ends with shares still open, the remainder is marked to the last close.
    """
    high, low, close, dates = e["_high"], e["_low"], e["_close"], e["_dates"]
    n, i0 = e["_n"], e["entry_idx"]
    sl = e["init_stop"]
    t1, t2, t3 = e["ladder"]
    is_long = e["direction"] == "long"
    remaining = shares
    legs = []
    hit1 = hit2 = False
    for t in range(i0 + 1, n):
        # stop first (worst-case intrabar fill)
        stopped = low[t] <= sl if is_long else high[t] >= sl
        if stopped:
            if remaining > 0:
                legs.append((sl, dates[t], "stop_loss", remaining))
            return {"exit_date": dates[t], "legs": legs}
        # target 1 → sell 50% of current position
        reach1 = high[t] >= t1 if is_long else low[t] <= t1
        if not hit1 and reach1:
            sell = remaining * 0.50
            legs.append((t1, dates[t], "target1", sell))
            remaining -= sell
            hit1 = True
        # target 2 → sell 50% of the remainder
        reach2 = high[t] >= t2 if is_long else low[t] <= t2
        if hit1 and not hit2 and reach2:
            sell = remaining * 0.50
            legs.append((t2, dates[t], "target2", sell))
            remaining -= sell
            hit2 = True
        # target 3 → close the rest
        reach3 = high[t] >= t3 if is_long else low[t] <= t3
        if hit2 and reach3:
            legs.append((t3, dates[t], "target3", remaining))
            remaining = 0.0
            return {"exit_date": dates[t], "legs": legs}
    # ran out of data → mark remaining to last close
    if remaining > 0:
        legs.append((close[n-1], dates[n-1], "open_end", remaining))
    return {"exit_date": dates[n-1], "legs": legs}


def simulate_pct(e, shares):
    """Fixed-exit style (Kumo Break): intrabar 10% SL / TP, else time exit.
    LONGS additionally exit at the close of a reversal candle (bearish
    engulfing or big red) — the bar where the fade short takes over."""
    high, low, close, dates = e["_high"], e["_low"], e["_close"], e["_dates"]
    opn = e.get("_open")
    n, i0 = e["_n"], e["entry_idx"]
    sl, tp = e["init_stop"], e["tp1"]
    is_long = e["direction"] == "long"
    end = min(i0 + e["max_bars"], n - 1)
    for t in range(i0 + 1, end + 1):
        if is_long:
            if low[t] <= sl:
                return {"exit_date": dates[t], "legs": [(sl, dates[t], "stop_loss", shares)]}
            if high[t] >= tp:
                return {"exit_date": dates[t], "legs": [(tp, dates[t], "take_profit", shares)]}
            if opn is not None and _is_reversal(opn, close, t):
                return {"exit_date": dates[t],
                        "legs": [(close[t], dates[t], "reversal_flip", shares)]}
        else:
            if high[t] >= sl:
                return {"exit_date": dates[t], "legs": [(sl, dates[t], "stop_loss", shares)]}
            if low[t] <= tp:
                return {"exit_date": dates[t], "legs": [(tp, dates[t], "take_profit", shares)]}
    t_end = max(i0 + 1, end)
    return {"exit_date": dates[t_end],
            "legs": [(close[t_end], dates[t_end], "time_exit", shares)]}


def simulate_trade(e, shares):
    if e.get("exit_style") == "pct":
        return simulate_pct(e, shares)
    if e.get("exit_style") == "ladder":
        return simulate_ladder(e, shares)
    close, high, low = e["_close"], e["_high"], e["_low"]
    kijun, dates = e["_kijun"], e["_dates"]
    n, i0 = e["_n"], e["entry_idx"]
    tp1, stop = e["tp1"], e["init_stop"]
    is_long = e["direction"] == "long"
    sh1 = int(shares * PARTIAL_FRACTION)
    sh2 = shares - sh1
    hit_11, legs = False, []
    for t in range(i0 + 1, n):
        if not hit_11:
            stopped = close[t] < stop if is_long else close[t] > stop
            if stopped:
                return {"exit_date": dates[t],
                        "legs": [(close[t], dates[t], "stop", shares)]}
            reached = high[t] >= tp1 if is_long else low[t] <= tp1
            if reached:
                hit_11 = True
                legs.append((tp1, dates[t], "tp1_partial", sh1))
                if sh2 <= 0:
                    return {"exit_date": dates[t], "legs": legs}
                continue
        else:
            if np.isnan(kijun[t]):
                continue
            trail_hit = (close[t] < kijun[t] * (1 - KIJUN_TRAIL_BUFFER)
                         if is_long else
                         close[t] > kijun[t] * (1 + KIJUN_TRAIL_BUFFER))
            if trail_hit:
                legs.append((close[t], dates[t], "kijun_trail", sh2))
                return {"exit_date": dates[t], "legs": legs}
    if not hit_11:
        return {"exit_date": dates[n-1],
                "legs": [(close[n-1], dates[n-1], "open_end", shares)]}
    legs.append((close[n-1], dates[n-1], "open_end", sh2))
    return {"exit_date": dates[n-1], "legs": legs}


def run_backtest(all_events):
    all_events.sort(key=lambda x: x["entry_date"])
    cash, open_positions, closed = INITIAL_CAPITAL, [], []
    for e in all_events:
        ed = e["entry_date"]
        still = []
        for p in open_positions:
            if p["exit_date"] <= ed:
                cash += p["_exit_value"]
                closed.append(p)
            else:
                still.append(p)
        open_positions = still
        if len(open_positions) >= MAX_POSITIONS or cash < POSITION_SIZE:
            continue
        shares = int(POSITION_SIZE // e["entry_price"])
        if shares <= 0:
            continue
        cost = shares * e["entry_price"]
        cash -= cost
        sim = simulate_trade(e, shares)
        legs, exit_date = sim["legs"], sim["exit_date"]
        if e["direction"] == "long":
            pnl = sum(px*sh for px, _, _, sh in legs) - cost
        else:
            pnl = sum((e["entry_price"] - px)*sh for px, _, _, sh in legs)
        avg_exit = sum(px*sh for px, _, _, sh in legs) / shares
        hold_hrs = (exit_date - ed).total_seconds() / 3600
        open_positions.append({
            "ticker": e["ticker"], "direction": e["direction"],
            "entry_date": ed,
            "entry_price": round(e["entry_price"], 2), "shares": shares,
            "stop_loss": round(e["init_stop"], 2),
            "tp1_level": round(e["tp1"], 2),
            "exit_date": exit_date, "exit_price": round(avg_exit, 2),
            "exit_reason": "+".join(r for _, _, r, _ in legs),
            "pnl": round(pnl, 2),
            "return_%": round(pnl / cost * 100, 2),
            "hold_hours": round(hold_hrs, 1),
            "_exit_value": cost + pnl,
        })
    closed.extend(open_positions)
    for p in closed:
        p.pop("_exit_value", None)
    return closed

# ─── DATA (cached) ────────────────────────────────────────────────────────────
@st.cache_data(ttl=6 * 3600, show_spinner=False)
def fetch_universe(exchanges, min_cap_b, max_tickers):
    rows, source = [], "Yahoo screener"
    if HAS_SCREENER:
        codes = {"NYSE": ["NYQ"], "NASDAQ": ["NMS", "NGM", "NCM"], "TSX": ["TOR"]}
        for ex in exchanges:
            query = EquityQuery('and', [
                EquityQuery('is-in', ['exchange'] + codes[ex]),
                EquityQuery('gt', ['intradaymarketcap', min_cap_b * 1e9]),
            ])
            offset = 0
            while True:
                try:
                    res = screen(query, offset=offset, size=250,
                                 sortField="intradaymarketcap", sortAsc=False)
                    quotes = res.get("quotes", [])
                    if not quotes:
                        break
                    for q in quotes:
                        if "symbol" in q:
                            rows.append({"ticker": q["symbol"], "exchange": ex,
                                         "mktcap_b": q.get("marketCap", 0) / 1e9})
                    if len(quotes) < 250:
                        break
                    offset += 250
                    time.sleep(0.4)
                except Exception:
                    break
    if not rows:
        source = "built-in fallback list (Yahoo screener unavailable)"
        rows = [{"ticker": t, "exchange": ex, "mktcap_b": cap}
                for t, ex, cap in FALLBACK_UNIVERSE
                if ex in exchanges and cap >= min_cap_b]
    uni = (pd.DataFrame(rows).drop_duplicates("ticker")
             .sort_values("mktcap_b", ascending=False)
             .head(max_tickers).reset_index(drop=True))
    return uni, source


def _normalize(df, resample_rule):
    if df.index.tz is not None:
        df = df.tz_convert("UTC")
    else:
        df = df.tz_localize("UTC")
    df = df.sort_index()
    if resample_rule:
        df = df.resample(resample_rule).agg({
            "Open": "first", "High": "max", "Low": "min", "Close": "last",
        }).dropna(how="any")
    return df


@st.cache_data(ttl=300, show_spinner=False)
def fetch_prices(tickers, interval, days, resample_rule):
    price_map = {}
    batch_size = 25 if interval != "1d" else 50
    batches = [list(tickers)[i:i+batch_size]
               for i in range(0, len(tickers), batch_size)]
    prog = st.progress(0.0, text="Downloading price data ...")
    for bi, batch in enumerate(batches):
        try:
            raw = yf.download(batch, period=f"{days}d", interval=interval,
                              auto_adjust=True, progress=False, threads=True)
            if raw is not None and not raw.empty:
                if isinstance(raw.columns, pd.MultiIndex):
                    lvl = 1 if raw.columns.names[0] in ("Price", None) else 0
                    for tk in raw.columns.get_level_values(lvl).unique():
                        try:
                            sub = raw.xs(tk, axis=1, level=lvl).dropna(how="all")
                            if len(sub):
                                price_map[tk] = _normalize(sub, resample_rule)
                        except Exception:
                            pass
                elif len(batch) == 1:
                    price_map[batch[0]] = _normalize(raw, resample_rule)
        except Exception:
            pass
        prog.progress((bi + 1) / len(batches),
                      text=f"Downloading price data ... batch {bi+1}/{len(batches)}")
        time.sleep(0.2)
    prog.empty()
    return {t: d for t, d in price_map.items()
            if d is not None and len(d) >= MIN_BARS}

# ─── SIDEBAR ──────────────────────────────────────────────────────────────────
st.sidebar.title("☁️ Ichimoku Suite")
st.sidebar.caption("Chikou v2 · TK Cross · Under Kumo · Kumo Break · "
                   "TK Aligned · Kumo Pullback · Blue Line Bounce · "
                   "Chikou Breakout · Ichimoku Basic")

tf_label = st.sidebar.selectbox("Timeframe", list(TIMEFRAMES.keys()), index=1)
interval, max_days, resample_rule = TIMEFRAMES[tf_label]

# higher timeframe used by the "Under Kumo" strategy (resampled, 1-bar lag)
HTF_MAP = {"15 min": "1h", "1 Hour": "4h", "4 Hour": "1D", "1 Day": "1W"}
HTF_RULE = HTF_MAP[tf_label]
KUMO_HOLD_BARS = KUMO_HOLD_DAYS * BARS_PER_DAY[tf_label]
st.sidebar.caption(f"Under Kumo HTF confirm: **{HTF_RULE}** cloud · "
                   f"Kumo Break max hold: **{KUMO_HOLD_BARS}** bars")

dir_choice = st.sidebar.radio("Direction", ["Long", "Short", "Both"],
                              index=0, horizontal=True)
DIRECTIONS = {"Long": ["long"], "Short": ["short"],
              "Both": ["long", "short"]}[dir_choice]

today = datetime.now(timezone.utc).date()
earliest = today - timedelta(days=max_days)
picked = st.sidebar.date_input(
    "Date range", value=(earliest, today),
    min_value=earliest, max_value=today,
    help=f"Yahoo caps {tf_label} history at {max_days} days back.")
if isinstance(picked, tuple) and len(picked) == 2:
    date_from, date_to = picked
else:
    date_from, date_to = earliest, today

min_cap = st.sidebar.slider("Min market cap ($B)", 1, 200, 5)
exchanges = st.sidebar.multiselect("Exchanges", ["NYSE", "NASDAQ", "TSX"],
                                   default=["NYSE", "NASDAQ", "TSX"])
max_tickers = st.sidebar.slider("Universe size (top-N by cap)", 25, 1000, 100,
                                step=25, help="Smaller = faster.")

st.sidebar.divider()
adx_min = st.sidebar.slider("ADX minimum", 10, 40, 20)
clean_margin = st.sidebar.slider("Clean margin (%)", 0.0, 2.0, 0.5, 0.1) / 100
cross_lookback = st.sidebar.slider("TK cross lookback (bars)", 5, 40, 15,
                                   help="TK Cross strategy: how recently the "
                                        "gold/death cross must have happened.")

st.sidebar.divider()
auto_refresh = st.sidebar.toggle("🔴 Live auto-refresh", value=False)
refresh_min = st.sidebar.slider("Refresh every (min)", 1, 30, 5,
                                disabled=not auto_refresh)
if st.sidebar.button("↻ Force refresh (clear cache)", use_container_width=True):
    st.cache_data.clear()
    st.rerun()

if auto_refresh:
    try:
        from streamlit_autorefresh import st_autorefresh
        st_autorefresh(interval=refresh_min * 60 * 1000, key="live_refresh")
    except ImportError:
        st.sidebar.info("For auto-refresh: python3 -m pip install streamlit-autorefresh")

# ─── MAIN ─────────────────────────────────────────────────────────────────────
st.title("Ichimoku Strategy Suite — Live Dashboard")
st.caption(f"**{tf_label}** · **{dir_choice}** · {date_from} → {date_to} · "
           f"cap ≥ ${min_cap}B · ADX ≥ {adx_min} · margin {clean_margin*100:.1f}% · "
           f"updated {datetime.now().strftime('%H:%M:%S')}")

if not exchanges:
    st.info("Select at least one exchange in the sidebar.")
    st.stop()

try:
    with st.spinner("Building universe ..."):
        universe, uni_source = fetch_universe(tuple(sorted(exchanges)),
                                              min_cap, max_tickers)
    if universe.empty:
        st.error("No tickers matched. Lower the market-cap filter or add exchanges.")
        st.stop()
    st.caption(f"Universe: **{len(universe)}** tickers · source: {uni_source}")

    days_needed = min((today - date_from).days + 1, max_days)
    price_map = fetch_prices(tuple(universe["ticker"]), interval,
                             days_needed, resample_rule)
    if not price_map:
        st.error("No price data downloaded — Yahoo may be throttling. "
                 "Press '↻ Force refresh' in a minute, or reduce Universe size.")
        st.stop()
    st.caption(f"Price data loaded for **{len(price_map)}** tickers.")
except Exception:
    st.error("Something failed while fetching data:")
    st.code(traceback.format_exc())
    st.stop()

cap_lookup = universe.set_index("ticker")["mktcap_b"].to_dict()

# ─── TAB RENDERERS ────────────────────────────────────────────────────────────
def render_screener(strat):
    st.subheader(f"{strat} — latest {tf_label} bar · {dir_choice.lower()}")
    if strat == "Kumo Break":
        st.caption("🟢 LONG = candle closes across the kumo (TK bullish, both lines "
                   "rising); exits: 10% SL / 30% TP / time stop / **flips on a "
                   "reversal candle** · 🔴 SHORT = the flip — first bearish "
                   "engulfing or big red candle during the long → short at its "
                   f"close, {KUMO_TP_SHORT_PCT*100:.0f}% profit target, "
                   f"{KUMO_SL_PCT*100:.0f}% SL, time stop")
    if strat == "TK Aligned":
        st.caption("🟢 LONG = Tenkan (blue) **> Kijun (red)** AND **both sloping "
                   "up** over the last "
                   f"{SLOPE_LOOKBACK} bars (fresh alignment only, ADX gate). "
                   "🔴 SHORT mirrors (blue < red, both down). Stop beyond the "
                   "swing; exits: 50% at 1:1 then Kijun trail.")
    if strat == "Kumo Pullback":
        st.caption("Three-phase setup: **① arm** on a close across the cloud top "
                   "(Chikou confirm"
                   f"{' + close>SMA50' if PB_USE_SMA50 else ''}) → **② pullback** "
                   f"retest of Tenkan within {PULLBACK_MAX_AGE} bars (cloud must "
                   "hold) → **③ trigger** when close reclaims the pullback high "
                   "and Tenkan. Fills next bar open; hard stop = "
                   f"**{PB_STOP_MODE}**; Kijun trailing exit; a close back into "
                   "the cloud invalidates. The **Phase** column shows where each "
                   "ticker sits right now.")
    if strat == "Blue Line Bounce":
        st.caption("Your 4-rule Tenkan-support method: **① price breaks above the "
                   "cloud** → **② pullback taps the *rising* Tenkan (blue) and "
                   f"bounces** (within {BLB_PULLBACK_MAX} bars, cloud must hold) → "
                   "hard-gated at trigger by **③ Blue > Red (Tenkan > Kijun)** and "
                   "**④ Chikou breakout (close > close 26 bars back)**. Fills next "
                   f"bar open; stop = **{BLB_STOP_MODE}**; 50% off at 1:1 then Kijun "
                   "trail; a close back into the cloud invalidates. 🔴 SHORT mirrors "
                   "(break below cloud, tap falling Tenkan, blue < red). The "
                   "**Phase** column shows where each ticker sits right now.")
    if strat == "Chikou Breakout":
        st.caption("The classic video method, **unfiltered** (no SMA50/ADX gates) "
                   "so you can compare it against TK Cross: 🟢 LONG = a TK **gold "
                   "cross below the kumo** arms the setup (a heads-up, not an entry) "
                   "→ **wait** (as long as it takes) → enter on the candle where the "
                   "**Chikou breaks above** the price 26 bars back (clean break: "
                   "closes up, upper half of its range). A close back below the "
                   "cloud with TK flipped disarms. 🔴 SHORT mirrors (death cross "
                   "above kumo → Chikou breaks below). Stop below Kijun or the "
                   "swing; 50% off at 1:1 then ride the Kijun trail. The **Phase** "
                   "column shows where each ticker sits right now.")
    if strat == "Ichimoku Basic":
        st.caption("Straight port of the Cloud-Breakout backtest: 🟢 LONG = price "
                   f"**tests the cloud top** (within {IB_TOUCH_BUFFER*100:.0f}% below, "
                   f"up to {(IB_UPPER_BAND-1)*100:.0f}% above) **or closes above it**, "
                   "**Tenkan > Kijun**, and **both lines sloping up**. 🔴 SHORT "
                   "mirrors around the cloud bottom. Fixed-ladder exit: "
                   f"**−{IB_STOP_PCT*100:.0f}% stop** · **+{IB_T1_PCT*100:.0f}%** sell "
                   f"50% · **+{IB_T2_PCT*100:.0f}%** sell 50% of the rest · "
                   f"**+{IB_T3_PCT*100:.0f}%** close the remainder.")
    rows, near_rows = [], []
    total_conds = 7
    for tk, df in price_map.items():
        for d in DIRECTIONS:
            try:
                res = latest_conditions(strat, df, adx_min, clean_margin, d,
                                        cross_lookback=cross_lookback,
                                        htf_rule=HTF_RULE,
                                        hold_bars=KUMO_HOLD_BARS)
            except Exception:
                continue
            if res is None:
                continue
            phase = None
            if len(res) == 4:
                cl, close_px, adx_val, phase = res
            else:
                cl, close_px, adx_val = res
            total_conds = len(cl)
            passed = sum(v for _, v in cl)
            row = {"Ticker": tk, "Dir": "🟢 LONG" if d == "long" else "🔴 SHORT",
                   "Cap $B": round(cap_lookup.get(tk, 0), 1),
                   "Close": round(close_px, 2), "ADX": round(adx_val, 1)}
            if phase is not None:
                row["Phase"] = phase
            row.update({lbl: ("✅" if v else "—") for lbl, v in cl})
            row["Passed"] = f"{passed}/{len(cl)}"
            total = len(cl)
            near_min = total - 2 if total >= 5 else total - 1
            if passed == total:
                rows.append(row)
            elif passed >= near_min:
                near_rows.append(row)

    c1, c2 = st.columns(2)
    c1.metric("🔥 Full signals now", len(rows))
    c2.metric("👀 Near-setups (1–2 conditions missing)", len(near_rows))
    if rows:
        st.success("Entry conditions ALL met on the last closed bar:")
        st.dataframe(pd.DataFrame(rows), use_container_width=True, hide_index=True)
    else:
        st.info("No ticker meets all 7 conditions on the latest bar right now.")
    with st.expander(f"Near-setups — watchlist ({len(near_rows)})"):
        if near_rows:
            st.dataframe(pd.DataFrame(near_rows).sort_values("Passed", ascending=False),
                         use_container_width=True, hide_index=True)
        else:
            st.write("Nothing close right now.")


def render_backtest(strat):
    with st.spinner(f"Backtesting {strat} ..."):
        all_events = []
        for tk, df in price_map.items():
            for d in DIRECTIONS:
                try:
                    all_events.extend(find_signals(strat, tk, df, adx_min,
                                                   clean_margin, d,
                                                   cross_lookback=cross_lookback,
                                                   htf_rule=HTF_RULE,
                                                   hold_bars=KUMO_HOLD_BARS))
                except Exception:
                    continue
        lo = pd.Timestamp(date_from, tz="UTC")
        hi = pd.Timestamp(date_to, tz="UTC") + pd.Timedelta(days=1)
        all_events = [e for e in all_events if lo <= e["entry_date"] < hi]
        trades = run_backtest(all_events)

    if not trades:
        st.warning("No trades in this window with the current filters. "
                   "Try widening the date range or loosening ADX / margin / cross lookback.")
        return

    tdf = pd.DataFrame(trades).sort_values("entry_date").reset_index(drop=True)
    wins = tdf[tdf["pnl"] > 0]
    losses = tdf[tdf["pnl"] <= 0]
    total_pnl = tdf["pnl"].sum()
    pf = (wins["pnl"].sum() / abs(losses["pnl"].sum())
          if losses["pnl"].sum() != 0 else float("inf"))

    eq = tdf.sort_values("exit_date").copy()
    eq["equity"] = INITIAL_CAPITAL + eq["pnl"].cumsum()
    eq["peak"] = eq["equity"].cummax()
    eq["dd_pct"] = (eq["equity"] - eq["peak"]) / eq["peak"] * 100

    m = st.columns(6)
    m[0].metric("Total P&L", f"${total_pnl:,.0f}",
                f"{total_pnl/INITIAL_CAPITAL*100:+.2f}%")
    m[1].metric("Trades", len(tdf))
    m[2].metric("Win rate", f"{len(wins)/len(tdf)*100:.1f}%")
    m[3].metric("Profit factor", f"{pf:.2f}")
    m[4].metric("Expectancy", f"${tdf['pnl'].mean():,.0f}")
    m[5].metric("Max drawdown", f"{eq['dd_pct'].min():.2f}%")

    if dir_choice == "Both" and tdf["direction"].nunique() > 1:
        s = st.columns(2)
        for col, d, icon in [(s[0], "long", "🟢"), (s[1], "short", "🔴")]:
            sub = tdf[tdf["direction"] == d]
            if len(sub):
                wr = (sub["pnl"] > 0).mean() * 100
                col.metric(f"{icon} {d.capitalize()} side",
                           f"${sub['pnl'].sum():,.0f}",
                           f"{len(sub)} trades · {wr:.0f}% win")

    fig = go.Figure()
    fig.add_trace(go.Scatter(x=eq["exit_date"], y=eq["equity"], mode="lines",
                             name="Equity", line=dict(width=2, color="#2dd4a7")))
    fig.add_hline(y=INITIAL_CAPITAL, line_dash="dot", line_color="gray")
    fig.update_layout(height=320, margin=dict(l=10, r=10, t=30, b=10),
                      title="Equity curve (realized, by exit time)",
                      template="plotly_dark")
    st.plotly_chart(fig, use_container_width=True, key=f"eq_{strat}")

    cA, cB = st.columns([1, 2])
    with cA:
        st.markdown("**Exit breakdown**")
        br = (tdf.groupby(["direction", "exit_reason"])["pnl"]
                 .agg(["count", "sum"]).reset_index())
        br.columns = ["Dir", "Exit path", "Trades", "P&L $"]
        st.dataframe(br, use_container_width=True, hide_index=True)
    with cB:
        st.markdown("**P&L by month**")
        monthly = (tdf.assign(month=pd.to_datetime(tdf["entry_date"], utc=True)
                              .dt.to_period("M").astype(str))
                      .groupby("month")["pnl"].sum().reset_index())
        fig2 = go.Figure(go.Bar(x=monthly["month"], y=monthly["pnl"],
                                marker_color=np.where(monthly["pnl"] >= 0,
                                                      "#2dd4a7", "#f26d6d")))
        fig2.update_layout(height=260, margin=dict(l=10, r=10, t=10, b=10),
                           template="plotly_dark")
        st.plotly_chart(fig2, use_container_width=True, key=f"mo_{strat}")

    st.markdown("**All trades**")
    show = tdf.copy()
    show["entry_date"] = pd.to_datetime(show["entry_date"], utc=True).dt.strftime("%Y-%m-%d %H:%M")
    show["exit_date"]  = pd.to_datetime(show["exit_date"],  utc=True).dt.strftime("%Y-%m-%d %H:%M")
    st.dataframe(show, use_container_width=True, hide_index=True, height=420)
    st.download_button("⬇ Download trades CSV",
                       show.to_csv(index=False).encode(),
                       file_name=f"{strat.replace(' ','_').lower()}_{tf_label.replace(' ','')}"
                                 f"_{dir_choice.lower()}_trades.csv",
                       mime="text/csv", key=f"dl_{strat}")

# ─── TABS ─────────────────────────────────────────────────────────────────────
t1, t2, t3, t4, t5, t6, t7, t8, t9, t10, t11, t12, t13, t14, t15, t16, t17, t18 = st.tabs([
    "🔎 Chikou v2", "📊 Chikou v2 BT",
    "🔎 TK Cross",  "📈 TK Cross BT",
    "🔎 Under Kumo", "☁️ Under Kumo BT",
    "🔎 Kumo Break", "🚀 Kumo Break BT",
    "🔎 TK Aligned", "📉 TK Aligned BT",
    "🔎 Kumo Pullback", "🎯 Kumo Pullback BT",
    "🔎 Blue Line Bounce", "🔵 Blue Line Bounce BT",
    "🔎 Chikou Breakout", "🌊 Chikou Breakout BT",
    "🔎 Ichimoku Basic", "🧭 Ichimoku Basic BT",
])
with t1:
    render_screener("Chikou v2")
with t2:
    render_backtest("Chikou v2")
with t3:
    render_screener("TK Cross")
with t4:
    render_backtest("TK Cross")
with t5:
    render_screener("Under Kumo")
with t6:
    render_backtest("Under Kumo")
with t7:
    render_screener("Kumo Break")
with t8:
    render_backtest("Kumo Break")
with t9:
    render_screener("TK Aligned")
with t10:
    render_backtest("TK Aligned")
with t11:
    render_screener("Kumo Pullback")
with t12:
    render_backtest("Kumo Pullback")
with t13:
    render_screener("Blue Line Bounce")
with t14:
    render_backtest("Blue Line Bounce")
with t15:
    render_screener("Chikou Breakout")
with t16:
    render_backtest("Chikou Breakout")
with t17:
    render_screener("Ichimoku Basic")
with t18:
    render_backtest("Ichimoku Basic")
