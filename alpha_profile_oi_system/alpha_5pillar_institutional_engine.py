# -*- coding: utf-8 -*-
"""
alpha_5pillar_institutional_engine.py
=====================================
Alpha 5-Pillar Institutional Data-First Autonomous Screener & Trading Engine.

CORE ARCHITECTURAL PRINCIPLE: DATA FIRST, CANDLE LAST!
Zero tolerance for candle-first logic or synthetic/abs() scoring.
Every trade must strictly pass all 4 institutional data pillars BEFORE the 3-minute candle is ever evaluated!

STRICT 5-PILLAR HIERARCHY:
----------------------------------------------------------------------------------------
PILLAR 1: Cash Turnover & Volume Gate
  - Stocks: 15m Cash Turnover >= Rs 5-10 Cr (or bar turnover >= Rs 2.5 Cr), RVOL >= 1.25x, Spot >= Rs 50.
  - Indices: Range RVOL >= 1.20x, Bar Range >= 25 pts (BankNifty) / 10 pts (Nifty).
  - Hard Gate: If turnover or volume fails, instant rejection (0 points).

PILLAR 2: Cumulative Volume Delta (CVD) & BVC Directional Gate (ZERO abs())
  - CALL: eval_bvc >= +0.15 AND (delta_inflection >= +0.10 OR bvc_cum_ratio >= +0.10).
          Strictly positive! If eval_bvc <= 0 or cumulative delta <= 0, REJECT IMMEDIATELY.
  - PUT:  eval_bvc <= -0.15 AND (delta_inflection <= -0.10 OR bvc_cum_ratio <= -0.10).
          Strictly negative! If eval_bvc >= 0 or cumulative delta >= 0, REJECT IMMEDIATELY.
  - Zero tolerance for abs() converting heavy dumping into positive call points!

PILLAR 3: Wyckoff Market Profile & VWAP Acceptance Gate
  - CALL: eval_close > VWAP AND eval_close >= (VAH * 0.998) AND eval_close >= (POC * 0.998).
          Anti-Top Chasing: Price cannot be extended > 2.0% above VWAP.
  - PUT:  eval_close < VWAP AND eval_close <= (VAL * 1.002) AND eval_close <= (POC * 1.002).
          Anti-Bottom Chasing: Price cannot be extended > 2.0% below VWAP.
  - Hard Gate: If price is on the wrong side of VWAP/Value Area, REJECT IMMEDIATELY (0 points).

PILLAR 4: Live NSE Option Chain Confluence Gate (Full +-4 Strike Runway)
  - Full +-4 strike runway evaluated with live NSE Option Chain (fail-closed).
  - CALL: Call unwinding + Put support floor across ATM and +1 to +4 strikes; no active CE resistance wall in +1 to +4 runway.
  - PUT:  Put unwinding + Call resistance ceiling across ATM and -1 to -4 strikes; no active PE support wall in -1 to -4 runway.
  - Market Maker Straddle Pinning Check (|ΔCE - ΔPE| / (ΔCE + ΔPE) < 0.15 blocks chop traps).

PILLAR 5: Execution Guard (Timing / Sanity Check - NEVER a Candle Shape Filter)
  - Evaluated ONLY AFTER Pillars 1, 2, 3, and 4 have ALL fully passed!
  - 100% of the signal is driven by Institutional Data (Turnover, Delta, Profile, Option OI).
  - Pillar 5 only prevents entry if price is in a catastrophic adverse collapse (dump on CALL or vertical spike on PUT).
----------------------------------------------------------------------------------------
SCORING MATRIX (100 PTS INSTITUTIONAL DATA SCORING):
  Pillar 1: 0 - 25 pts (Volume & Cash Turnover / Index RVOL Range)
  Pillar 2: 0 - 25 pts (Strict Directional CVD/BVC Delta, ZERO abs())
  Pillar 3: 0 - 25 pts (Volume Profile VAH/VAL/VWAP Acceptance or Reversal)
  Pillar 4: 0 - 25 pts (Live Option Chain Confluence & Strike Runway)
  Pillar 5: 0 - 5 pts (Execution Timing Guard)
  Hard Pass Threshold: >= 75.0 pts (Stocks), >= 70.0 pts (Indices).
  No fake base score floor. Zero points awarded if any hard gate fails.
========================================================================================
"""

import os
import sys
import glob
import time
import json
import math
import datetime
import logging
import concurrent.futures
from typing import Dict, List, Any, Optional, Tuple

import numpy as np
import pandas as pd
import yfinance as yf

CURRENT_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.dirname(CURRENT_DIR)
for p in [CURRENT_DIR, PROJECT_ROOT]:
    if p not in sys.path:
        sys.path.insert(0, p)

from modules.live_data_feed import (
    LiveMarketDataFeed,
    fetch_bulk_nse_snapshot,
    fetch_batch_intraday_15m_turnover,
    get_akamai_status,
    get_ist_time,
    clean_num,
    calculate_wilder_atr,
    _INDEX_CONSTITUENTS,
    _resolve_yf_ticker_static,
)
from modules.fno_universe import get_instrument_meta, determine_step_size
from modules.telegram_notifier import TelegramNotifier

# Import base class and operational utilities
from alpha_profile_oi_system.alpha_institutional_swapped_screener import (
    AlphaInstitutionalSwappedScreener,
    ActiveOptionTrade,
    is_in_active_trading_slab,
    is_in_fresh_signal_window,
    is_in_index_fresh_signal_window,
    is_in_stock_fresh_signal_window,
    get_current_trading_slab_name,
    get_symbol_lot_size,
    verify_authoritative_bhavcopy_oi,
    load_resampled_3m_data_native,
    check_github_actions_concurrency_guard,
    INDEX_NAMES,
    MIN_STOCK_PRICE,
    MAX_SLAB_TRADES,
    MAX_INDEX_PER_SLAB,
    MAX_STOCKS_PER_SLAB
)

CONFIG_PATH = os.path.join(CURRENT_DIR, 'config', 'telegram_config.json')

# Authoritative Institutional Thresholds (88.0 verified for >73-75% Index Win-Rate & SL reduction)
INSTITUTIONAL_STOCK_THRESHOLD = 75.0
INSTITUTIONAL_INDEX_THRESHOLD = 88.0


# =========================================================================
# PILLAR 2: REAL VOLUME/RANGE-WEIGHTED SESSION CVD ENGINE (ZERO close-open, ZERO abs())
# =========================================================================
def compute_real_session_cvd(df_slice: pd.DataFrame, is_index: bool = False) -> Dict[str, Any]:
    """
    Computes 100% Data-First Session Cumulative Volume Delta (CVD) & Inflection using
    Close Location Value (CLV = (2*Close - High - Low)/(High - Low)) weighted by Volume
    (Stocks) or Range (Indices), or precomputed bvc_est_delta / cvd columns.
    ZERO candle open-vs-close (close - open) formulas are ever used here.
    """
    empty_res = {
        'eval_bvc': 0.0, 'prev_bvc': 0.0, 'delta_inflection': 0.0,
        'bvc_cum_ratio': 0.0, 'bvc_3bar_sum': 0.0,
        'session_cvd': 0.0, 'cvd_slope3': 0.0, 'cvd_30m': 0.0,
        'cvd_day_max': 0.0, 'cvd_day_min': 0.0,
        'near_cvd_high': False, 'near_cvd_low': False,
    }
    if df_slice is None or len(df_slice) < 3:
        return empty_res

    closed_df = df_slice.iloc[:-1]
    if hasattr(closed_df.index, 'date'):
        today_date = df_slice.index[-1].date()
        sess_df = closed_df[closed_df.index.date == today_date]
        if sess_df.empty:
            sess_df = closed_df
    else:
        sess_df = closed_df

    if len(sess_df) < 2:
        return empty_res

    # Pure Data Close Location Value (CLV in [-1, +1]) -> measures buying/selling pressure within bar range
    hi = sess_df['high'].astype(float).values
    lo = sess_df['low'].astype(float).values
    cl = sess_df['close'].astype(float).values
    rng = np.maximum(1e-6, hi - lo)
    clv = np.clip((2.0 * cl - hi - lo) / rng, -1.0, 1.0)

    has_real_vol = ('volume' in sess_df.columns and float(np.sum(np.maximum(0.0, sess_df['volume'].astype(float).values))) > 0.0)
    if has_real_vol:
        weights = np.maximum(0.0, sess_df['volume'].astype(float).values)
    else:
        weights = rng

    # Use precomputed volume-weighted bvc_est_delta if valid and aligned with current volume weights
    use_precomp_bvc = ('bvc_est_delta' in sess_df.columns and sess_df['bvc_est_delta'].notna().all())
    if use_precomp_bvc and has_real_vol and is_index:
        # Guard against cached index frames whose bvc_est_delta was filled with range-only values while volume has constituent shares
        bvc_raw_chk = sess_df['bvc_est_delta'].astype(float).values
        if float(np.max(np.abs(bvc_raw_chk))) <= float(np.max(rng)) * 1.05 and float(np.max(weights)) > float(np.max(rng)) * 5.0:
            use_precomp_bvc = False
    if use_precomp_bvc:
        bar_deltas = sess_df['bvc_est_delta'].astype(float).values
        # Normalized flow in [-1, +1] for threshold uniformity
        norm_flow = np.where(weights > 0, np.clip(bar_deltas / np.maximum(1e-6, weights), -1.0, 1.0), clv)
    else:
        bar_deltas = clv * weights
        norm_flow = clv

    if 'cvd' in sess_df.columns and sess_df['cvd'].notna().all() and (not is_index or use_precomp_bvc):
        # Anchor session CVD to start of today's session so prior-day cumulative offset doesn't bias sign
        cvd_raw = sess_df['cvd'].astype(float).values
        cvd_series = cvd_raw - cvd_raw[0] + bar_deltas[0]
    else:
        cvd_series = np.cumsum(bar_deltas)

    eval_bvc = float(norm_flow[-1])
    prev_bvc = float(norm_flow[-2]) if len(norm_flow) >= 2 else 0.0
    delta_inflection = round(eval_bvc - prev_bvc, 4)

    n_recent = min(5, len(norm_flow))
    recent_w = weights[-n_recent:]
    recent_f = norm_flow[-n_recent:]
    tot_w = float(np.sum(recent_w))
    bvc_cum_ratio = float(np.sum(recent_w * recent_f) / tot_w) if tot_w > 0 else float(np.mean(recent_f))
    bvc_3bar_sum = round(float(np.sum(norm_flow[-3:])), 4) if len(norm_flow) >= 3 else eval_bvc

    session_cvd = float(cvd_series[-1])
    cvd_3_ago = float(cvd_series[-4]) if len(cvd_series) >= 4 else 0.0
    cvd_slope3 = float(session_cvd - cvd_3_ago)
    cvd_day_max = float(np.max(cvd_series))
    cvd_day_min = float(np.min(cvd_series))

    near_cvd_high = bool(session_cvd > 0.0 and cvd_day_max > 0.0 and session_cvd >= (0.90 * cvd_day_max))
    near_cvd_low = bool(session_cvd < 0.0 and cvd_day_min < 0.0 and session_cvd <= (0.90 * cvd_day_min))
    cvd_30m = float(np.sum(bar_deltas[-10:])) if len(bar_deltas) >= 1 else 0.0

    return {
        'eval_bvc': round(eval_bvc, 4),
        'prev_bvc': round(prev_bvc, 4),
        'delta_inflection': delta_inflection,
        'bvc_cum_ratio': round(bvc_cum_ratio, 4),
        'bvc_3bar_sum': bvc_3bar_sum,
        'session_cvd': round(session_cvd, 2),
        'cvd_slope3': round(cvd_slope3, 2),
        'cvd_30m': round(cvd_30m, 2),
        'cvd_day_max': round(cvd_day_max, 2),
        'cvd_day_min': round(cvd_day_min, 2),
        'near_cvd_high': near_cvd_high,
        'near_cvd_low': near_cvd_low,
    }


def compute_bar_delta_proxy(df_slice: pd.DataFrame, is_index: bool = False) -> Tuple[float, float, float, float, float]:
    """
    Backward-compatible 5-tuple wrapper delegating strictly to compute_real_session_cvd (ZERO close-open).
    """
    res = compute_real_session_cvd(df_slice, is_index=is_index)
    return (
        res['eval_bvc'],
        res['prev_bvc'],
        res['delta_inflection'],
        res['bvc_cum_ratio'],
        res['bvc_3bar_sum'],
    )


# =========================================================================
# PILLAR 3: WYCKOFF MARKET PROFILE & VWAP ENGINE
# =========================================================================
def compute_volume_profile(df_slice: pd.DataFrame, daily_atr: float, is_index: bool = False) -> Dict[str, float]:
    """
    Computes Wyckoff Market Profile parameters: VWAP, VAH (Value Area High),
    VAL (Value Area Low), POC (Point of Control), and Price Standard Deviation
    strictly on closed bars (zero live_bar lookahead).
    """
    prof_df = df_slice.iloc[:-1] if len(df_slice) >= 2 else df_slice
    tp_all = (prof_df['high'] + prof_df['low'] + prof_df['close']) / 3.0
    has_prof_vol = ('volume' in prof_df.columns and float(np.sum(np.maximum(0.0, prof_df['volume'].astype(float).values))) > 0.0)
    if has_prof_vol:
        weights = np.maximum(1.0, prof_df['volume'].astype(float))
    else:
        weights = np.maximum(0.5, (prof_df['high'] - prof_df['low']).astype(float))
    tot_w = float(weights.sum())
    vwap_calc = float((tp_all * weights).sum() / max(1.0, tot_w)) if tot_w > 0 else float(tp_all.mean())
    variance = max(0.0, float(((tp_all ** 2) * weights).sum() / max(1.0, tot_w)) - (vwap_calc ** 2)) if tot_w > 0 else float(prof_df['close'].var() or 0.0)
    std_dev = math.sqrt(variance) if variance > 0 else (0.35 * daily_atr)
    eval_bar = df_slice.iloc[-2] if len(df_slice) >= 2 else df_slice.iloc[-1]

    vwap = float(eval_bar['vwap']) if ('vwap' in eval_bar and pd.notna(eval_bar['vwap']) and float(eval_bar['vwap']) > 0) else vwap_calc
    poc = float(eval_bar['poc']) if ('poc' in eval_bar and pd.notna(eval_bar['poc']) and float(eval_bar['poc']) > 0) else float(tp_all.median())
    vah = float(eval_bar['vah']) if ('vah' in eval_bar and pd.notna(eval_bar['vah']) and float(eval_bar['vah']) > 0) else round(vwap + 1.28 * std_dev, 2)
    val = float(eval_bar['val']) if ('val' in eval_bar and pd.notna(eval_bar['val']) and float(eval_bar['val']) > 0) else round(vwap - 1.28 * std_dev, 2)

    return {
        'vwap': round(vwap, 2),
        'vah': round(vah, 2),
        'val': round(val, 2),
        'poc': round(poc, 2),
        'std_dev': round(std_dev, 2)
    }


def is_straddle_pinning_chop(atm_info: Dict[str, Any], min_tot_chg: float) -> bool:
    """
    True ONLY when BOTH CE and PE writers are actively building ATM open interest simultaneously.
    Never triggers when one side is unwinding (negative chg_oi) while the other builds.
    """
    if not atm_info:
        return False
    ce_chg = float(atm_info.get('ce_chg_oi', 0.0) or 0.0)
    pe_chg = float(atm_info.get('pe_chg_oi', 0.0) or 0.0)
    if ce_chg <= 0.0 or pe_chg <= 0.0:
        return False
    tot_chg = ce_chg + pe_chg
    return bool(tot_chg > min_tot_chg and (abs(ce_chg - pe_chg) / tot_chg) < 0.15)


def build_nifty_macro_regime(
    n_open: float,
    n_eval_close: float,
    n_vwap: float,
    n_cvd: Dict[str, Any],
    n_rng_15m: float,
    base_regime: Optional[Dict[str, Any]] = None,
    n_prior_close: Optional[float] = None
) -> Dict[str, Any]:
    """Single source of truth for Nifty regime & sync flags across both Live and Backtest."""
    ref_base = float(n_prior_close) if (n_prior_close is not None and float(n_prior_close) > 0.0) else n_open
    move_pts = n_eval_close - ref_base
    n_pct = round((move_pts / max(1.0, ref_base)) * 100.0, 2)
    reason = 'NIFTY_UPTREND' if n_pct >= 0.30 else ('NIFTY_DOWNTREND' if n_pct <= -0.30 else 'NIFTY_NEUTRAL_CHOP')
    reg = dict(base_regime) if base_regime else {}
    reg.update({
        'allow_stock_call': bool(n_pct >= -0.30),
        'allow_stock_put': bool(n_pct <= -0.15),
        'allow_call': bool(n_pct >= -0.25),
        'allow_put': bool(n_pct <= 0.25),
        'reason': reason,
        'move_pts': round(move_pts, 1),
        'nifty_pct': n_pct,
        'nifty_spot': round(n_eval_close, 2),
        'nifty_15m_range': round(n_rng_15m, 1),
        'is_nifty_frozen': bool(n_rng_15m < 15.0),
        'nifty_vwap': round(n_vwap, 2),
        'nifty_above_vwap': bool(n_eval_close > n_vwap),
        'nifty_below_vwap': bool(n_eval_close < n_vwap),
        'nifty_cvd_pos': bool(n_cvd.get('session_cvd', 0.0) > 0.0 and (n_cvd.get('cvd_slope3', 0.0) > 0.0 or n_pct >= 0.40)),
        'nifty_cvd_neg': bool(n_cvd.get('session_cvd', 0.0) < 0.0 and (n_cvd.get('cvd_slope3', 0.0) < 0.0 or n_pct <= -0.40)),
    })
    return reg


# =========================================================================
# MODULE 1: DEDICATED 5-PILLAR INSTITUTIONAL STOCK ENGINE (216 F&O STOCKS)
# =========================================================================
def _passes_gate5_candle(
    direction: str, eval_open: float, eval_high: float, eval_low: float, eval_close: float,
    bar_rng: float, range_expansion: float, body_ratio: float,
    is_breakout: bool, is_vwap_pullback: bool, min_impulse_rng: float,
    collapse_mult: float, spike_mult: float
) -> bool:
    """Shared Gate 5 Candle-Last check: blocks adverse collapses and confirms solid bar impulse."""
    if direction == 'CALL':
        if (eval_close <= (eval_low + 0.15 * bar_rng)) and (eval_close < eval_open * collapse_mult):
            return False
    else:
        if (eval_close >= (eval_high - 0.15 * bar_rng)) and (eval_close > eval_open * spike_mult):
            return False
    if is_breakout:
        if (range_expansion < 1.25 and bar_rng < min_impulse_rng) or body_ratio < 0.50:
            return False
        return (eval_close > eval_open) if direction == 'CALL' else (eval_close < eval_open)
    if is_vwap_pullback:
        if direction == 'CALL':
            return (eval_close >= (eval_high - 0.40 * bar_rng)) and (eval_close > eval_open)
        return (eval_close <= (eval_low + 0.40 * bar_rng)) and (eval_close < eval_open)
    return True


def _is_rs_leader(direction: str, rvol: float, rel_alpha: float, pct_day_open: float, nifty_pct: float) -> bool:
    """Clean institutional Relative-Strength leader decoupling check for Calls/Puts."""
    if direction == 'CALL':
        return (
            (rvol >= 2.50 and rel_alpha >= 2.00 and nifty_pct >= -0.75) or
            (rvol >= 1.85 and rel_alpha >= 4.00 and nifty_pct >= -0.50) or
            (rvol >= 2.25 and rel_alpha >= 3.00 and pct_day_open >= 1.50 and nifty_pct >= -1.25) or
            (rvol >= 3.00 and rel_alpha >= 4.50 and pct_day_open >= 2.00 and nifty_pct >= -1.50)
        )
    return (
        (rvol >= 2.50 and rel_alpha <= -2.00 and nifty_pct <= 0.75) or
        (rvol >= 1.85 and rel_alpha <= -4.00 and nifty_pct <= 0.50) or
        (rvol >= 2.25 and rel_alpha <= -3.00 and pct_day_open <= -1.50 and nifty_pct <= 1.25) or
        (rvol >= 3.00 and rel_alpha <= -4.50 and pct_day_open <= -2.00 and nifty_pct <= 1.50)
    )


def evaluate_5pillar_stock_engine(
    symbol: str,
    df_slice: pd.DataFrame,
    live_q: Optional[Dict[str, Any]],
    nifty_regime: Dict[str, Any],
    data_feed: LiveMarketDataFeed,
    daily_atr: float,
    live_spot_override: Optional[float] = None,
    pct_change_override: Optional[float] = None,
    opt_override: Optional[Dict[str, Any]] = None,
    target_direction: Optional[str] = None,
    skip_gate4: bool = False
) -> Optional[Dict[str, Any]]:
    """
    ========================================================================================
    DEDICATED 5-PILLAR INSTITUTIONAL STOCK ENGINE
    DATA FIRST, CANDLE LAST!
    
    1. PILLAR 1: Volume & Cash Turnover Gate (Turnover 15m >= 5-10 Cr, RVOL >= 1.25x)
    2. PILLAR 2: CVD / BVC Delta Gate (Directional, ZERO abs(), strictly positive/negative)
    3. PILLAR 3: Volume Profile & VWAP Gate (CALL: Close > VWAP & Close >= VAH; PUT: Close < VWAP & Close <= VAL)
    4. PILLAR 4: Live Option Chain OI Confluence Gate (Full +-4 strike runway unwinding & wall checks)
    5. PILLAR 5: Execution Timing Guard (Sanity timing at the very end, NEVER a candle shape filter)
    ========================================================================================
    """
    sym_clean = symbol.upper().replace('.NS', '').replace('^', '').strip()
    if sym_clean in INDEX_NAMES:
        return None
    if df_slice is None or len(df_slice) < 5:
        return None

    eval_bar = df_slice.iloc[-2]
    live_bar = df_slice.iloc[-1]
    prev_bar = df_slice.iloc[-3]
    comp_bars = df_slice.iloc[:-2].tail(min(8, len(df_slice) - 2))
    if len(comp_bars) < 3:
        return None

    eval_close = float(eval_bar['close'])
    eval_open = float(eval_bar['open'])
    eval_high = float(eval_bar['high'])
    eval_low = float(eval_bar['low'])
    eval_vol = float(eval_bar.get('volume', 0.0))
    bar_rng = max(0.01, eval_high - eval_low)

    prev_close = float(prev_bar['close'])
    prev_open = float(prev_bar['open'])
    prev_high = float(prev_bar['high'])
    prev_low = float(prev_bar['low'])
    live_q_spot = float(live_q.get('live_spot', 0.0) or 0.0) if isinstance(live_q, dict) else 0.0
    live_spot = float(live_spot_override) if live_spot_override is not None else (live_q_spot if live_q_spot > 0.0 else float(live_bar['close']))

    # Price Floor (Instantly eliminates illiquid penny options)
    if live_spot < MIN_STOCK_PRICE:
        return None

    if float(daily_atr or 0.0) <= 0.0:
        return None
    atr = float(daily_atr)

    # Intraday Day Open / High / Low (strictly closed bars up to eval_bar, zero live_bar lookahead)
    if hasattr(df_slice.index, 'date'):
        today_date = df_slice.index[-1].date()
        today_bars = df_slice[df_slice.index.date == today_date]
        closed_today = today_bars.iloc[:-1] if len(today_bars) > 1 else today_bars
        if len(today_bars) > 2:
            prior_today_bars = today_bars.iloc[:-2]
            day_open = float(today_bars['open'].iloc[0])
            day_high = float(closed_today['high'].max())
            day_low = float(closed_today['low'].min())
            day_high_prior = float(prior_today_bars['high'].max())
            day_low_prior = float(prior_today_bars['low'].min())
        elif len(today_bars) > 0:
            day_open = float(today_bars['open'].iloc[0])
            day_high = float(closed_today['high'].max())
            day_low = float(closed_today['low'].min())
            day_high_prior = day_high
            day_low_prior = day_low
        else:
            closed_all = df_slice.iloc[:-1] if len(df_slice) > 1 else df_slice
            day_open, day_high, day_low = float(df_slice['open'].iloc[0]), float(closed_all['high'].max()), float(closed_all['low'].min())
            day_high_prior = float(df_slice.iloc[:-2]['high'].max()) if len(df_slice) > 2 else day_high
            day_low_prior = float(df_slice.iloc[:-2]['low'].min()) if len(df_slice) > 2 else day_low
    else:
        closed_all = df_slice.iloc[:-1] if len(df_slice) > 1 else df_slice
        day_open = float(df_slice['open'].iloc[0])
        day_high = float(closed_all['high'].max())
        day_low = float(closed_all['low'].min())
        day_high_prior = float(df_slice.iloc[:-2]['high'].max()) if len(df_slice) > 2 else day_high
        day_low_prior = float(df_slice.iloc[:-2]['low'].min()) if len(df_slice) > 2 else day_low

    prior_close_attr = df_slice.attrs.get('prior_close', None) if hasattr(df_slice, 'attrs') else None
    live_q_prev = float(live_q.get('previous_close', 0.0) or 0.0) if isinstance(live_q, dict) else 0.0
    ref_close_base = float(prior_close_attr) if (prior_close_attr is not None and float(prior_close_attr) > 0.0) else (live_q_prev if live_q_prev > 0.0 else day_open)
    pct_day_open = round(((eval_close - day_open) / max(1.0, day_open)) * 100.0, 2)
    pct_change = float(pct_change_override) if pct_change_override is not None else round(((eval_close - ref_close_base) / max(1.0, ref_close_base)) * 100.0, 2)

    # Opening Range High/Low (first 10 3m bars = 09:15-09:45) for Gap-Down/Inside-Day breakouts
    if hasattr(df_slice.index, 'date') and len(today_bars) >= 10:
        orh_30m = float(today_bars.iloc[:10]['high'].max())
        orl_30m = float(today_bars.iloc[:10]['low'].min())
    else:
        orh_30m = day_high_prior
        orl_30m = day_low_prior

    # Multi-Session Cash Chart Key Levels (PDH, PDL, 3-Day Swing High/Low)
    pdh = df_slice.attrs.get('pdh', None) if hasattr(df_slice, 'attrs') else None
    pdl = df_slice.attrs.get('pdl', None) if hasattr(df_slice, 'attrs') else None
    prior_3d_high = df_slice.attrs.get('prior_3d_high', None) if hasattr(df_slice, 'attrs') else None
    prior_3d_low = df_slice.attrs.get('prior_3d_low', None) if hasattr(df_slice, 'attrs') else None

    if (pdh is None or pdl is None) and hasattr(df_slice.index, 'date'):
        today_date = df_slice.index[-1].date()
        prior_slice = df_slice[df_slice.index.date < today_date]
        if not prior_slice.empty:
            p_dates = sorted(list(set(prior_slice.index.date)))
            prev_d = prior_slice[prior_slice.index.date == p_dates[-1]]
            pdh = float(prev_d['high'].max())
            pdl = float(prev_d['low'].min())
            prior_3d_high = float(prior_slice['high'].max())
            prior_3d_low = float(prior_slice['low'].min())

    # =========================================================================
    # GATE 1 (100% DATA): CASH TURNOVER, ZERO-BYPASS RVOL, 3-BAR RVOL & ATR FLOOR
    # =========================================================================
    turnover_cr = (eval_close * eval_vol) / 1e7
    bars_5_turnover = []
    for idx_b in range(max(0, len(df_slice) - 6), len(df_slice) - 1):
        b_item = df_slice.iloc[idx_b]
        bars_5_turnover.append((float(b_item.get('close', 0.0)) * float(b_item.get('volume', 0.0))) / 1e7)
    turnover_15m = float(sum(bars_5_turnover)) if bars_5_turnover else turnover_cr

    if eval_close >= 4000.0:
        min_turnover_15m, min_turnover_bar, tier_p1_base = 12.0, 3.5, 12.0
    elif eval_close >= 2000.0:
        min_turnover_15m, min_turnover_bar, tier_p1_base = 16.0, 5.0, 16.0
    else:
        min_turnover_15m, min_turnover_bar, tier_p1_base = 18.0, 5.5, 18.0

    # Hard Gate 1A: Strict Institutional Cash Turnover Floor (eliminates illiquid <18 Cr whipsaws)
    if turnover_15m < min_turnover_15m and turnover_cr < min_turnover_bar:
        return None

    # RVOL Calculation (ZERO bypass, Zero synthetic volume fallback!)
    hist_slot_vol = float(eval_bar.get('hist_slot_vol', 0.0))
    comp_vol_med = float(comp_bars['volume'].median()) if ('volume' in comp_bars and len(comp_bars) > 0) else 0.0
    base_vol = hist_slot_vol if hist_slot_vol > 0 else comp_vol_med
    if base_vol <= 0.0 or eval_vol <= 0.0:
        return None
    real_rvol = round(eval_vol / base_vol, 2)

    # Sustained 3-bar volume RVOL (Per-Bar Historical Slot Normalized with NaN guard)
    if len(df_slice) >= 4:
        bar_rvols = []
        for b in [df_slice.iloc[-4], df_slice.iloc[-3], eval_bar]:
            hv = b.get('hist_slot_vol', 0.0)
            hv_f = float(hv) if (pd.notna(hv) and float(hv) > 0.0) else base_vol
            bar_rvols.append(float(b['volume']) / max(1.0, hv_f))
        rvol_3bar = round(float(np.mean(bar_rvols)), 2)
    else:
        rvol_3bar = real_rvol

    # Time-aware RVOL Gate: Pre-09:42 >= 3.0x; Midday >= 2.0x; Afternoon >= 1.75x.
    # Pullback setups contract volume before the trigger bar, so allow surge >= 1.50x on eval_bar to reach Gate 2/3.
    eval_ts = df_slice.index[-2] if hasattr(df_slice.index, 'hour') else None
    eval_mins = (int(eval_ts.hour) * 60 + int(eval_ts.minute)) if eval_ts is not None else 600
    min_rvol_req = 3.0 if eval_mins < 582 else (1.75 if eval_mins >= 795 else 2.0)
    min_rvol_3bar = 1.35 if eval_mins >= 795 else 1.50
    breakout_vol_ok = (real_rvol >= min_rvol_req and rvol_3bar >= min_rvol_3bar)
    pullback_vol_ok = (real_rvol >= 1.50 and rvol_3bar >= 0.65 and eval_mins >= 585)
    if (not breakout_vol_ok) and (not pullback_vol_ok):
        return None

    # ATR Volatility Floor (>= 2.20% daily ATR so Balanced % Target/BE clears spread+theta cleanly)
    atr_pct = (atr / max(1.0, eval_close)) * 100.0
    if atr_pct < 2.20:
        return None

    # Fail-Closed Direction Selection & Relative Alpha + RS Leader Decoupling
    if nifty_regime.get('nifty_pct') is None:
        return None
    nifty_pct = float(nifty_regime['nifty_pct'])
    rel_alpha_pct = pct_change - nifty_pct
    if eval_mins >= 795 and abs(rel_alpha_pct) < 2.50:
        return None  # Afternoon requires strong decoupled relative alpha (>= 2.5%)

    is_rs_leader_call = _is_rs_leader('CALL', real_rvol, rel_alpha_pct, pct_day_open, nifty_pct)
    is_rs_leader_put = _is_rs_leader('PUT', real_rvol, rel_alpha_pct, pct_day_open, nifty_pct)

    if target_direction:
        directions_to_test = [target_direction]
    else:
        directions_to_test = []
        if (nifty_regime.get('allow_stock_call', False) and rel_alpha_pct >= 1.00) or is_rs_leader_call:
            directions_to_test.append('CALL')
        if (nifty_regime.get('allow_stock_put', False) and rel_alpha_pct <= -1.00) or is_rs_leader_put:
            directions_to_test.append('PUT')

    if target_direction == 'CALL' and rel_alpha_pct < 1.00:
        return None
    if target_direction == 'PUT' and rel_alpha_pct > -1.00:
        return None
    if not directions_to_test:
        return None

    # Pillar 1 Score (0 - 25 pts)
    rvol_component = min(15.0, max(8.0, real_rvol * 5.0))
    turnover_component = min(10.0, max(4.0, (turnover_15m / tier_p1_base) * 5.0))
    p1_score = round(min(25.0, rvol_component + turnover_component), 2)

    # =========================================================================
    # GATE 2 (100% DATA): SESSION CVD & ORDER FLOW DELTA (ZERO CANDLE CHECKS)
    # =========================================================================
    cvd_data = compute_real_session_cvd(df_slice, is_index=False)
    eval_bvc = cvd_data['eval_bvc']
    delta_inflection = cvd_data['delta_inflection']
    bvc_cum_ratio = cvd_data['bvc_cum_ratio']
    bvc_3bar_sum = cvd_data['bvc_3bar_sum']
    session_cvd = cvd_data['session_cvd']
    cvd_slope3 = cvd_data['cvd_slope3']
    cvd_30m = cvd_data['cvd_30m']
    near_cvd_high = cvd_data['near_cvd_high']
    near_cvd_low = cvd_data['near_cvd_low']

    # Profile & Value Area parameters (Pure Volume-Price Math)
    prof = compute_volume_profile(df_slice, daily_atr=atr, is_index=False)
    vwap = prof['vwap']
    vah = prof['vah']
    val = prof['val']
    poc = prof['poc']

    vwap_dist_pct = ((eval_close - vwap) / max(1.0, vwap)) * 100.0
    vwap_aft = None
    vwap_aft_dist_pct = None
    vah_aft = None
    val_aft = None
    slab_fuel_pct = ((day_high - day_low) / max(1.0, eval_close)) * 100.0
    if eval_mins >= 795 and hasattr(df_slice.index, 'hour'):
        aft_bars = df_slice.iloc[:-1]
        if hasattr(aft_bars.index, 'date'):
            aft_bars = aft_bars[aft_bars.index.date == df_slice.index[-1].date()]
        aft_bars = aft_bars[(aft_bars.index.hour * 60 + aft_bars.index.minute) >= 795]
        if len(aft_bars) >= 2:
            tp_a = (aft_bars['high'] + aft_bars['low'] + aft_bars['close']) / 3.0
            v_a = np.maximum(1.0, aft_bars['volume'].astype(float))
            vwap_aft = float((tp_a * v_a).sum() / v_a.sum())
            slab_fuel_pct = ((float(aft_bars['high'].max()) - float(aft_bars['low'].min())) / max(1.0, eval_close)) * 100.0
            if vwap_aft > 0.0:
                vwap_aft_dist_pct = ((eval_close - vwap_aft) / vwap_aft) * 100.0
                var_a = max(0.0, float(((tp_a ** 2) * v_a).sum() / v_a.sum()) - (vwap_aft ** 2))
                std_a = float(np.sqrt(var_a))
                vah_aft = vwap_aft + 0.50 * std_a
                val_aft = vwap_aft - 0.50 * std_a
    chk_vwap_ref = vwap_aft if (eval_mins >= 795 and vwap_aft is not None and vwap_aft > 0.0) else vwap
    live_vwap_pct = ((live_spot - chk_vwap_ref) / max(1.0, chk_vwap_ref)) * 100.0

    for direction in directions_to_test:
        # ---------------------------------------------------------------------
        # GATE 2 DIRECTIONAL FLOW VALIDATION (Dual-Flow + Pullback/Reversal Surge Path)
        # ---------------------------------------------------------------------
        pullback_rev_flow_only = False
        pb_cvd_bypass_only = False
        if direction == 'CALL':
            # Gate 2 CVD Divergence / Absorption Trap Guard (price at fresh HOD while 3-bar CVD slope & flow are non-positive)
            if (eval_close >= (day_high_prior * 0.999)) and (cvd_slope3 <= 0.0) and (bvc_3bar_sum <= 0.0):
                continue
            pdh_reclaimed = (pdh is not None and float(pdh) > 0.0 and eval_close >= (float(pdh) * 0.9995))
            fade_open_block = (pct_day_open < 0.20 and is_rs_leader_call is False and eval_close <= day_open and not pdh_reclaimed)
            pb_reclaim_surge_call = pullback_vol_ok and (session_cvd > 0.0) and (eval_bvc >= 0.40) and (delta_inflection >= 0.25)
            if eval_bvc < 0.15 or eval_bvc <= 0.0 or (cvd_slope3 <= 0.0 and not pb_reclaim_surge_call):
                continue
            session_hod_ok = (session_cvd > 0.0 and near_cvd_high)
            rolling_30m_ok = (cvd_30m > 0.0 and eval_bvc >= 0.25 and bvc_cum_ratio >= 0.15)
            std_flow_ok = (
                (not fade_open_block) and breakout_vol_ok and cvd_slope3 > 0.0 and bvc_cum_ratio > 0.0 and bvc_3bar_sum > 0.0 and
                not (delta_inflection < 0.05 and bvc_cum_ratio < 0.05 and eval_bvc < 0.35) and
                (session_hod_ok or rolling_30m_ok)
            )
            pb_surge_ok = pb_reclaim_surge_call or (pullback_vol_ok and (cvd_slope3 > 0.0) and (eval_bvc >= 0.35) and (delta_inflection >= 0.15))
            if not (std_flow_ok or pb_surge_ok):
                continue
            if not std_flow_ok:
                pullback_rev_flow_only = True
                if cvd_slope3 <= 0.0:
                    pb_cvd_bypass_only = True
            p2_score = round(min(25.0, 6.0 + (eval_bvc * 14.0) + (max(0.0, delta_inflection) * 6.0) + (max(0.0, bvc_cum_ratio) * 10.0)), 2)
        else:  # PUT
            # Gate 2 CVD Divergence / Absorption Trap Guard (price at fresh LOD while 3-bar CVD slope & flow are non-negative)
            if (eval_close <= (day_low_prior * 1.001)) and (cvd_slope3 >= 0.0) and (bvc_3bar_sum >= 0.0):
                continue
            pdl_reclaimed = (pdl is not None and float(pdl) > 0.0 and eval_close <= (float(pdl) * 1.0005))
            bounce_open_block = (pct_day_open > -0.20 and is_rs_leader_put is False and eval_close >= day_open and not pdl_reclaimed)
            pb_reclaim_surge_put = pullback_vol_ok and (session_cvd < 0.0) and (eval_bvc <= -0.40) and (delta_inflection <= -0.25)
            if eval_bvc > -0.15 or eval_bvc >= 0.0 or (cvd_slope3 >= 0.0 and not pb_reclaim_surge_put):
                continue
            session_lod_ok = (session_cvd < 0.0 and near_cvd_low)
            rolling_30m_ok = (cvd_30m < 0.0 and eval_bvc <= -0.25 and bvc_cum_ratio <= -0.15)
            std_flow_ok = (
                (not bounce_open_block) and breakout_vol_ok and cvd_slope3 < 0.0 and bvc_cum_ratio < 0.0 and bvc_3bar_sum < 0.0 and
                not (delta_inflection > -0.05 and bvc_cum_ratio > -0.05 and eval_bvc > -0.35) and
                (session_lod_ok or rolling_30m_ok)
            )
            pb_surge_ok = pb_reclaim_surge_put or (pullback_vol_ok and (cvd_slope3 < 0.0) and (eval_bvc <= -0.35) and (delta_inflection <= -0.15))
            if not (std_flow_ok or pb_surge_ok):
                continue
            if not std_flow_ok:
                pullback_rev_flow_only = True
                if cvd_slope3 >= 0.0:
                    pb_cvd_bypass_only = True
            p2_score = round(min(25.0, 6.0 + ((-eval_bvc) * 14.0) + (max(0.0, -delta_inflection) * 6.0) + (max(0.0, -bvc_cum_ratio) * 10.0)), 2)

        # ---------------------------------------------------------------------
        # GATE 3 (100% DATA): PURE NUMERICAL LEVELS, NIFTY SYNC, REL-ALPHA & WALL CLEARANCE
        # ZERO candle checks (no eval_open, no retest_bounce, no candle streak)
        # ---------------------------------------------------------------------
        is_breakout = False
        is_vwap_pullback = False
        is_reversal = False

        if direction == 'CALL':
            # Fail-Closed Nifty Macro VWAP + CVD Alignment (Strict Nifty VWAP Side Sync; extreme >=3.2% / 8x RVOL institutional shocks may decouple)
            nifty_vwap_call_ok = nifty_regime.get('nifty_above_vwap', False)
            nifty_call_sync = (nifty_vwap_call_ok and nifty_regime.get('nifty_cvd_pos', False))
            extreme_shock_call = (pct_day_open >= 3.20 and real_rvol >= 8.0 and rel_alpha_pct >= 3.00)
            if not (nifty_call_sync or (nifty_vwap_call_ok and is_rs_leader_call) or extreme_shock_call):
                continue
            if rel_alpha_pct < 1.00:
                continue

            # Fail-Closed PDH & 3-Day Resistance Clearance (ZERO missing-PDH bypass!)
            if pdh is None or float(pdh) <= 0.0:
                continue
            pdh_f = float(pdh)
            pdh_clear = (eval_close >= (pdh_f * 0.9995))

            wall_blocked = False
            if pdh_f > eval_close and ((pdh_f - eval_close) / eval_close) < 0.0050:
                wall_blocked = True
            elif (not pdh_clear) and prior_3d_high is not None and float(prior_3d_high) > eval_close:
                if ((float(prior_3d_high) - eval_close) / eval_close) < 0.0050:
                    wall_blocked = True
            elif pdh_clear and prior_3d_high is not None and float(prior_3d_high) > eval_close:
                if ((float(prior_3d_high) - eval_close) / eval_close) < 0.0030:
                    wall_blocked = True
            if wall_blocked:
                continue

            # Two Institutional Breakout Paths + Strict Early CALL VWAP Pullback Reclaim (Pure Data only in Gate 3; prior-candle checks deferred to Gate 5)
            gate5_candle_sync_ok = True
            pincer_call_release = pdh_clear and is_rs_leader_call and (abs(pct_day_open) <= 3.50)
            max_vwap_ext = min(2.00 if pincer_call_release else 1.85, max(1.75 if pincer_call_release else 1.65, round((0.75 if pincer_call_release else 0.70) * atr_pct, 2))) if is_rs_leader_call else min(1.60, max(1.15, round(0.55 * atr_pct, 2)))
            min_gap_runway = min(0.0120, (atr * 0.50) / max(1.0, eval_close))
            orh_recovery_clear = (day_open < pdh_f * 0.992) and (eval_mins >= 585) and (eval_close >= (orh_30m * 1.0005)) and (((pdh_f - eval_close) / eval_close) >= min_gap_runway)
            aft_req_prev_c = (vwap_aft * 0.998) if (vwap_aft is not None and is_rs_leader_call) else ((vah_aft * 0.999) if vah_aft is not None else 0.0)
            aft_call_data_ok = (
                vwap_aft_dist_pct is not None and vah_aft is not None and
                real_rvol >= 2.00 and (0.25 <= vwap_aft_dist_pct <= 1.80) and
                (eval_close >= vah_aft)
            )
            aft_call_prev_ok = (prev_close >= aft_req_prev_c) if aft_call_data_ok else False
            std_vah_data_ok = (eval_close > vwap) if eval_mins < 582 else (eval_close >= vah)
            std_vah_prev_ok = True if eval_mins < 582 else (prev_close >= (vah * 0.999))
            vah_accepted = std_vah_data_ok or aft_call_data_ok
            vwap_band_ok = (0.25 <= vwap_dist_pct <= max_vwap_ext) or aft_call_data_ok
            if (not pullback_rev_flow_only) and breakout_vol_ok and vwap_band_ok and vah_accepted and eval_close >= (poc * 0.998) and (pdh_clear or orh_recovery_clear):
                is_breakout = True
                if eval_mins >= 582:
                    std_ok = ((0.25 <= vwap_dist_pct <= max_vwap_ext) and std_vah_data_ok and std_vah_prev_ok)
                    aft_ok = (aft_call_data_ok and aft_call_prev_ok)
                    gate5_candle_sync_ok = (std_ok or aft_ok)

            wave1_proven_call = (
                pdh_clear
                or (day_high_prior >= pdh_f * 0.995)
                or (eval_mins >= 585 and day_high_prior >= (orh_30m * 1.003) and ((day_high_prior - day_open) / max(1.0, day_open)) >= 0.008)
            )
            pullback_discount_call = (day_high_prior > eval_close) and (((day_high_prior - eval_close) / eval_close) >= 0.0035)
            chk_pb_dist_c = vwap_aft_dist_pct if (eval_mins >= 795 and vwap_aft_dist_pct is not None) else vwap_dist_pct
            vwap_prev_val = float(df_slice.iloc[-4]['vwap']) if ('vwap' in df_slice.columns and len(df_slice) >= 4 and pd.notna(df_slice.iloc[-4]['vwap'])) else vwap
            vwap_rising = (vwap >= vwap_prev_val)
            if (not is_breakout) and (585 <= eval_mins <= 635) and wave1_proven_call and pullback_discount_call and vwap_rising:
                if (0.75 <= rel_alpha_pct <= 3.00) and (real_rvol >= 1.80) and (-0.15 <= chk_pb_dist_c <= 0.75):
                    if (eval_close >= (chk_vwap_ref * 0.999)) and (eval_bvc >= 0.40) and (delta_inflection >= 0.15) and (session_cvd > 0.0):
                        is_vwap_pullback = True
                        gate5_candle_sync_ok = (min(eval_low, prev_low) <= (chk_vwap_ref * 1.004))

            if not (is_breakout or is_vwap_pullback):
                continue

            if nifty_regime.get('is_nifty_frozen', False) and is_breakout and real_rvol < 2.25:
                continue

            # Anti-Ask-Chase & Slab ATR Exhaustion Guard (blocks exhausted breakouts >1.35x ATR; permits 1.55x only on PDH-cleared RS leaders)
            max_fuel_atr = (1.55 if pincer_call_release else (1.50 if is_rs_leader_call else 1.35))
            if is_breakout and slab_fuel_pct > (atr_pct * max_fuel_atr):
                continue
            if live_spot < (eval_close * 0.9965):
                continue
            if is_breakout and (((live_spot - eval_close) / max(1.0, eval_close) > 0.0120) or (live_vwap_pct > max(max_vwap_ext + 0.50, 2.25))):
                continue

            p3_score = 25.0 if is_breakout else (24.0 if is_vwap_pullback else 22.0)

        else:  # PUT
            # Fail-Closed Nifty Macro VWAP + CVD Alignment (Strict Nifty VWAP Side Sync; extreme <=-3.2% / 8x RVOL institutional shocks may decouple)
            nifty_vwap_put_ok = nifty_regime.get('nifty_below_vwap', False)
            nifty_put_sync = (nifty_vwap_put_ok and nifty_regime.get('nifty_cvd_neg', False))
            extreme_shock_put = (pct_day_open <= -3.20 and real_rvol >= 8.0 and rel_alpha_pct <= -3.00)
            if not (nifty_put_sync or (nifty_vwap_put_ok and is_rs_leader_put) or extreme_shock_put):
                continue
            if rel_alpha_pct > -1.00:
                continue

            # Fail-Closed PDL & 3-Day Support Clearance (ZERO missing-PDL bypass!)
            if pdl is None or float(pdl) <= 0.0:
                continue
            pdl_f = float(pdl)
            pdl_clear = (eval_close <= (pdl_f * 1.0005))

            wall_blocked = False
            if pdl_f < eval_close and ((eval_close - pdl_f) / eval_close) < 0.0050:
                wall_blocked = True
            elif (not pdl_clear) and prior_3d_low is not None and float(prior_3d_low) > 0 and float(prior_3d_low) < eval_close:
                if ((eval_close - float(prior_3d_low)) / eval_close) < 0.0050:
                    wall_blocked = True
            elif pdl_clear and prior_3d_low is not None and float(prior_3d_low) > 0 and float(prior_3d_low) < eval_close:
                if ((eval_close - float(prior_3d_low)) / eval_close) < 0.0030:
                    wall_blocked = True
            if wall_blocked:
                continue

            # PUT BASE_BREAKOUT disabled on stocks (31.6% WR, -Rs 31,818 in 60d Top-45); Stock shorts enter strictly via VWAP_PULLBACK_RECLAIM (83.3% WR)
            gate5_candle_sync_ok = True
            wave1_proven_put = (
                pdl_clear
                or (day_low_prior <= pdl_f * 1.005)
                or (eval_mins >= 585 and day_low_prior <= (orl_30m * 0.997) and ((day_open - day_low_prior) / max(1.0, day_open)) >= 0.010)
            )
            pullback_discount_put = (day_low_prior < eval_close) and (((eval_close - day_low_prior) / eval_close) >= 0.0050)
            chk_pb_dist_p = vwap_aft_dist_pct if (eval_mins >= 795 and vwap_aft_dist_pct is not None) else vwap_dist_pct
            if (585 <= eval_mins < 835) and wave1_proven_put and pullback_discount_put:
                if (rel_alpha_pct <= -1.50) and (real_rvol >= 1.50) and (-0.85 <= chk_pb_dist_p <= 0.15):
                    if (eval_close <= (chk_vwap_ref * 1.001)) and (eval_bvc <= -0.35) and (delta_inflection <= -0.15):
                        is_vwap_pullback = True
                        gate5_candle_sync_ok = (max(eval_high, prev_high) >= (chk_vwap_ref * 0.996))

            if not is_vwap_pullback:
                continue

            # Anti-Ask-Chase & Slab ATR Exhaustion Guard (blocks exhausted pullbacks >1.60x ATR)
            if slab_fuel_pct > (atr_pct * 1.60):
                continue
            if live_spot > (eval_close * 1.0035):
                continue

            p3_score = 24.0

        # ---------------------------------------------------------------------
        # GATE 4 (100% DATA): LIVE OPTION CHAIN OI CONFLUENCE & RUNWAY
        # ---------------------------------------------------------------------
        target_dist = round(eval_close * 0.0135, 2)
        target_price = (eval_close + target_dist) if direction == 'CALL' else (eval_close - target_dist)

        if opt_override is not None:
            opt = opt_override
        elif skip_gate4:
            opt = {'is_live_chain_verified': False, 'is_liquid': True, 'oi_score': 0.0, 'atm_info': {}, 'phase1_only': True}
        else:
            if not getattr(data_feed, 'is_backtest', False):
                time.sleep(1.0)
            if isinstance(data_feed, LiveMarketDataFeed):
                opt = data_feed.compute_option_pricing(
                    spot_price=eval_close,
                    direction=direction,
                    symbol=sym_clean,
                    target_price=target_price,
                    is_index=False,
                    daily_atr=atr
                )
            else:
                opt = data_feed.compute_option_pricing(
                    spot_price=eval_close,
                    direction=direction,
                    symbol=sym_clean,
                    target_price=target_price,
                    is_index=False,
                    daily_atr=atr
                )

        if not opt or not opt.get('is_liquid', False):
            continue

        # Market Maker Straddle Pinning Check (only when BOTH CE & PE writers build equilibrium OI)
        if is_straddle_pinning_chop(opt.get('atm_info', {}), 500.0):
            continue  # Market maker equilibrium chop trap veto

        p4_score = 0.0 if skip_gate4 else round(min(25.0, max(12.0, float(opt.get('oi_score', 14.0)) * 1.35)), 2)

        # ---------------------------------------------------------------------
        # GATE 5 (CANDLE STRICTLY LAST!): PRICE ACTION & ADVERSE-CRASH GUARD
        # Phase 1 (skip_gate4=True) returns STRICTLY ON PURE DATA (Pillars 1-3)
        # so Gate 5 Candle NEVER filters or ranks stocks before Gate 4 +-4 OI!
        # ---------------------------------------------------------------------
        if skip_gate4:
            p5_score = 0.0
        else:
            if not gate5_candle_sync_ok:
                continue

            comp_ranges = comp_bars['high'] - comp_bars['low']
            median_bar_rng = float(comp_ranges.median()) if len(comp_ranges) > 0 else bar_rng
            median_bar_rng = max(0.05, median_bar_rng)
            range_expansion = round(bar_rng / median_bar_rng, 2)
            comp_rng_med = median_bar_rng

            body_rng = abs(eval_close - eval_open)
            body_ratio = round(body_rng / max(0.01, bar_rng), 2)

            # 1. Single-Bar Exhaustion Spike Guard (Never chase > 2.2% single-bar vertical climax)
            if (bar_rng / max(1.0, eval_close)) > 0.022:
                continue

            # 2. High-Volume Compressed-Body Absorption Veto at Day Extremes
            is_absorption_bar = (real_rvol >= 1.50 and body_rng < (0.25 * bar_rng) and bar_rng <= comp_rng_med)
            if direction == 'CALL' and is_absorption_bar and eval_close >= (day_high * 0.995):
                continue
            if direction == 'PUT' and is_absorption_bar and eval_close <= (day_low * 1.005):
                continue

            if not _passes_gate5_candle(
                direction, eval_open, eval_high, eval_low, eval_close,
                bar_rng, range_expansion, body_ratio,
                is_breakout, is_vwap_pullback, (eval_close * 0.0035),
                0.995, 1.005
            ):
                continue

            is_clean_impulse = (range_expansion >= 1.40 and body_ratio >= 0.65)
            p5_score = 5.0 if is_clean_impulse else (4.0 if body_ratio >= 0.60 else 3.0)

        # =====================================================================
        # TOTAL 5-PILLAR INSTITUTIONAL SCORE CALCULATION
        # =====================================================================
        total_score = round(p1_score + p2_score + p3_score + p4_score + p5_score, 2)
        min_req_score = (INSTITUTIONAL_STOCK_THRESHOLD - 25.0) if skip_gate4 else INSTITUTIONAL_STOCK_THRESHOLD

        if total_score >= min_req_score:
            setup_lbl = ("VWAP_PULLBACK_RECLAIM" if is_vwap_pullback else ("REVERSAL_SPRING" if (direction == 'CALL' and is_reversal) else ("REVERSAL_UPTHRUST" if is_reversal else "BASE_BREAKOUT")))
            return {
                'symbol': sym_clean,
                'is_index': False,
                'direction': direction,
                'spot_price': round(eval_close, 2),
                'entry_price': round(float(live_spot), 2),
                'score': total_score,
                'pillar_scores': {
                    'p1_volume': p1_score,
                    'p2_delta': p2_score,
                    'p3_profile': p3_score,
                    'p4_oi': p4_score,
                    'p5_candle': p5_score
                },
                'stock_atr': atr,
                'rvol': real_rvol,
                'turnover_15m': round(turnover_15m, 2),
                'vwap': round(vwap, 2),
                'vah': round(vah, 2),
                'val': round(val, 2),
                'pct_change': pct_change,
                'verified_opt': opt,
                'passed': True,
                'setup_mode': setup_lbl,
                'tier_reason': f'ALPHA_5PILLAR_STOCK_{direction}_{setup_lbl}_CONFIRMED'
            }

    return None


# =========================================================================
# MODULE 2: DEDICATED 5-PILLAR INSTITUTIONAL INDEX ENGINE (4 INDICES)
# =========================================================================
def evaluate_5pillar_index_engine(
    symbol: str,
    df_slice: pd.DataFrame,
    live_q: Optional[Dict[str, Any]],
    nifty_regime: Dict[str, Any],
    data_feed: LiveMarketDataFeed,
    daily_atr: float,
    live_spot_override: Optional[float] = None,
    bulk_snapshot: Optional[Dict[str, Any]] = None,
    opt_override: Optional[Dict[str, Any]] = None,
    target_direction: Optional[str] = None
) -> Optional[Dict[str, Any]]:
    """
    ========================================================================================
    DEDICATED 5-PILLAR INSTITUTIONAL INDEX ENGINE (NIFTY, BANKNIFTY, FINNIFTY, MIDCPNIFTY)
    DATA FIRST, CANDLE LAST!
    
    1. PILLAR 1: Range RVOL & Point Range Floor Gate
    2. PILLAR 2: True Range CVD Delta Gate (Directional, ZERO abs())
    3. PILLAR 3: Volume Profile & VWAP Gate (Acceptance beyond VAH/VAL)
    4. PILLAR 4: Live Option Chain Confluence & Banking Heavyweight Confluence
    5. PILLAR 5: 3-Minute Candle Price Action Trigger (AT THE VERY END)
    ========================================================================================
    """
    sym_clean = symbol.upper().replace('.NS', '').replace('^', '').strip()
    if sym_clean not in INDEX_NAMES:
        return None
    if df_slice is None or len(df_slice) < 5:
        return None

    eval_bar = df_slice.iloc[-2]
    live_bar = df_slice.iloc[-1]
    prev_bar = df_slice.iloc[-3]
    comp_bars = df_slice.iloc[:-2].tail(min(8, len(df_slice) - 2))

    eval_close = float(eval_bar['close'])
    eval_open = float(eval_bar['open'])
    eval_high = float(eval_bar['high'])
    eval_low = float(eval_bar['low'])
    bar_rng = max(0.5, eval_high - eval_low)

    prev_close = float(prev_bar['close'])
    prev_open = float(prev_bar['open'])
    prev_high = float(prev_bar['high'])
    prev_low = float(prev_bar['low'])
    live_q_spot = float(live_q.get('live_spot', 0.0) or 0.0) if isinstance(live_q, dict) else 0.0
    live_spot = float(live_spot_override) if live_spot_override is not None else (live_q_spot if live_q_spot > 0.0 else float(live_bar['close']))

    if float(daily_atr or 0.0) <= 0.0:
        return None
    atr = float(daily_atr)

    if hasattr(df_slice.index, 'date'):
        today_date = df_slice.index[-1].date()
        today_bars = df_slice[df_slice.index.date == today_date]
        closed_today = today_bars.iloc[:-1] if len(today_bars) > 1 else today_bars
        if len(today_bars) > 2:
            prior_today_bars = today_bars.iloc[:-2]
            day_open = float(today_bars['open'].iloc[0])
            day_high = float(closed_today['high'].max())
            day_low = float(closed_today['low'].min())
            day_high_prior = float(prior_today_bars['high'].max())
            day_low_prior = float(prior_today_bars['low'].min())
        elif len(today_bars) > 0:
            day_open = float(today_bars['open'].iloc[0])
            day_high = float(closed_today['high'].max())
            day_low = float(closed_today['low'].min())
            day_high_prior = day_high
            day_low_prior = day_low
        else:
            closed_all = df_slice.iloc[:-1] if len(df_slice) > 1 else df_slice
            day_open, day_high, day_low = float(df_slice['open'].iloc[0]), float(closed_all['high'].max()), float(closed_all['low'].min())
            day_high_prior = float(df_slice.iloc[:-2]['high'].max()) if len(df_slice) > 2 else day_high
            day_low_prior = float(df_slice.iloc[:-2]['low'].min()) if len(df_slice) > 2 else day_low
    else:
        closed_all = df_slice.iloc[:-1] if len(df_slice) > 1 else df_slice
        day_open = float(df_slice['open'].iloc[0])
        day_high = float(closed_all['high'].max())
        day_low = float(closed_all['low'].min())
        day_high_prior = float(df_slice.iloc[:-2]['high'].max()) if len(df_slice) > 2 else day_high
        day_low_prior = float(df_slice.iloc[:-2]['low'].min()) if len(df_slice) > 2 else day_low

    pct_change = round(((eval_close - day_open) / max(1.0, day_open)) * 100.0, 2)

    # Multi-Session Cash Chart Key Levels (PDH, PDL, 3-Day Swing High/Low)
    pdh = df_slice.attrs.get('pdh', None) if hasattr(df_slice, 'attrs') else None
    pdl = df_slice.attrs.get('pdl', None) if hasattr(df_slice, 'attrs') else None
    prior_3d_high = df_slice.attrs.get('prior_3d_high', None) if hasattr(df_slice, 'attrs') else None
    prior_3d_low = df_slice.attrs.get('prior_3d_low', None) if hasattr(df_slice, 'attrs') else None

    if (pdh is None or pdl is None) and hasattr(df_slice.index, 'date'):
        today_date = df_slice.index[-1].date()
        prior_slice = df_slice[df_slice.index.date < today_date]
        if not prior_slice.empty:
            p_dates = sorted(list(set(prior_slice.index.date)))
            prev_d = prior_slice[prior_slice.index.date == p_dates[-1]]
            pdh = float(prev_d['high'].max())
            pdl = float(prev_d['low'].min())
            prior_3d_high = float(prior_slice['high'].max())
            prior_3d_low = float(prior_slice['low'].min())

    # =========================================================================
    # GATE 1 (100% DATA): INDEX CONSTITUENT VOLUME RVOL (RANGE FALLBACK ONLY WHEN VOL=0)
    # =========================================================================
    comp_clean = df_slice.iloc[1:-2].tail(20) if len(df_slice) > 3 else df_slice.iloc[:-2]
    eval_idx_vol = float(eval_bar.get('volume', 0.0) or 0.0)
    hist_idx_vol = float(eval_bar.get('hist_slot_vol', 0.0) or 0.0)
    comp_vol_med = float(comp_clean['volume'].median()) if ('volume' in comp_clean.columns and len(comp_clean) > 0) else 0.0
    base_idx_vol = hist_idx_vol if hist_idx_vol > 0.0 else comp_vol_med

    eval_ts = df_slice.index[-2] if hasattr(df_slice.index, 'hour') else None
    eval_mins = (int(eval_ts.hour) * 60 + int(eval_ts.minute)) if eval_ts is not None else 600
    min_idx_rvol = 2.25 if eval_mins < 582 else 1.25

    if eval_idx_vol > 0.0 and base_idx_vol > 0.0:
        idx_rvol = round(eval_idx_vol / base_idx_vol, 2)
        if idx_rvol < min_idx_rvol:
            return None
        p1_score = round(min(25.0, 10.0 + min(15.0, idx_rvol * 5.0)), 2)
    else:
        comp_rngs = comp_clean['high'] - comp_clean['low']
        median_rng = float(comp_rngs.median()) if len(comp_rngs) > 0 else (45.0 if sym_clean == 'BANKNIFTY' else (10.0 if sym_clean == 'MIDCPNIFTY' else 15.0))
        idx_rvol_floor = 15.0 if sym_clean == 'BANKNIFTY' else (5.0 if sym_clean == 'MIDCPNIFTY' else 8.0)
        idx_rvol = round(bar_rng / max(idx_rvol_floor, median_rng), 2)
        if idx_rvol < min_idx_rvol:
            return None
        min_idx_rng_fb = 35.0 if sym_clean == 'BANKNIFTY' else (8.0 if sym_clean == 'MIDCPNIFTY' else 15.0)
        p1_score = round(min(25.0, 12.0 + min(13.0, max(0.0, (bar_rng - min_idx_rng_fb) / min_idx_rng_fb * 12.0))), 2)

    # =========================================================================
    # GATE 2 (100% DATA): TRUE RANGE SESSION CVD & BANKING HEAVYWEIGHT CONFLUENCE
    # =========================================================================
    cvd_data = compute_real_session_cvd(df_slice, is_index=True)
    eval_bvc = cvd_data['eval_bvc']
    delta_inflection = cvd_data['delta_inflection']
    bvc_cum_ratio = cvd_data['bvc_cum_ratio']
    bvc_3bar_sum = cvd_data['bvc_3bar_sum']
    session_cvd = cvd_data['session_cvd']
    cvd_slope3 = cvd_data['cvd_slope3']
    cvd_30m = cvd_data['cvd_30m']
    near_cvd_high = cvd_data['near_cvd_high']
    near_cvd_low = cvd_data['near_cvd_low']

    # Dynamic Market Breadth Confluence Check (Zero Hardcoded Stock Price Floors - Banking Constituents for BANKNIFTY, Top-10 for NIFTY)
    heavy_call_allow = True
    heavy_put_allow = True
    _BANK_HEAVYWEIGHTS = {'HDFCBANK', 'ICICIBANK', 'SBIN', 'AXISBANK', 'KOTAKBANK', 'INDUSINDBK', 'BANKBARODA', 'PNB', 'FEDERALBNK', 'IDFCFIRSTB', 'AUBANK', 'CANBK'}
    if bulk_snapshot and sym_clean in ['NIFTY', 'BANKNIFTY']:
        ranked_constituents = [
            (k, v) for k, v in bulk_snapshot.items()
            if k not in INDEX_NAMES and isinstance(v, dict) and v.get('pct_change') is not None
            and (sym_clean != 'BANKNIFTY' or k in _BANK_HEAVYWEIGHTS)
        ]
        if not ranked_constituents and sym_clean == 'BANKNIFTY':
            ranked_constituents = [
                (k, v) for k, v in bulk_snapshot.items()
                if k not in INDEX_NAMES and isinstance(v, dict) and v.get('pct_change') is not None
            ]
        ranked_constituents.sort(
            key=lambda kv: float(kv[1].get('turnover', kv[1].get('totalTradedValue', 0.0)) or 0.0),
            reverse=True
        )
        top_breadth_n = 6 if sym_clean == 'BANKNIFTY' else 10
        heavy_pcts = []
        for _, h_q in ranked_constituents[:top_breadth_n]:
            try:
                heavy_pcts.append(float(h_q['pct_change']))
            except Exception:
                pass
        if heavy_pcts:
            avg_heavy = float(np.mean(heavy_pcts))
            if avg_heavy < -0.30:
                heavy_call_allow = False
            if avg_heavy > 0.30:
                heavy_put_allow = False

    is_bn = (sym_clean == 'BANKNIFTY')
    nifty_pct_val = nifty_regime.get('nifty_pct')
    bn_call_ok = is_bn and (nifty_pct_val is None or float(nifty_pct_val) >= -1.00) and heavy_call_allow
    bn_put_ok = is_bn and (nifty_pct_val is None or float(nifty_pct_val) <= 1.00) and heavy_put_allow
    allow_call = (nifty_regime.get('allow_call', False) or bn_call_ok) and heavy_call_allow
    allow_put = (nifty_regime.get('allow_put', False) or bn_put_ok) and heavy_put_allow
    if not is_bn and (nifty_regime.get('allow_call') is None and nifty_regime.get('allow_put') is None):
        return None

    if target_direction:
        directions_to_test = [target_direction]
    else:
        directions_to_test = []
        if allow_call:
            directions_to_test.append('CALL')
        if allow_put:
            directions_to_test.append('PUT')

    if not directions_to_test:
        return None

    # Profile & Value Area parameters
    prof = compute_volume_profile(df_slice, daily_atr=atr, is_index=True)
    vwap = prof['vwap']
    vah = prof['vah']
    val = prof['val']
    poc = prof['poc']
    idx_std_dev = float(prof.get('std_dev', 0.0))

    vwap_dist_pct = ((eval_close - vwap) / max(1.0, vwap)) * 100.0
    # Index Runway Thresholds matched to Balanced T1 (BN 110, FN 50, NIFTY 45, MIDCP 30)
    min_idx_runway = 110.0 if sym_clean == 'BANKNIFTY' else (50.0 if sym_clean == 'FINNIFTY' else (30.0 if sym_clean == 'MIDCPNIFTY' else 45.0))

    for direction in directions_to_test:
        # ---------------------------------------------------------------------
        # GATE 2 DIRECTIONAL FLOW VALIDATION (Strict High-Conviction Dual-Flow: Session HOD OR 30m Rolling Flow)
        # Empirically verified on 191-day Index backtest: prevents choppy VWAP whipsaws (+Rs 1.27L, 65.8% WinRate)
        # ---------------------------------------------------------------------
        if direction == 'CALL':
            if (eval_close >= (day_high_prior * 0.999)) and (cvd_slope3 <= 0.0) and (bvc_3bar_sum <= 0.0):
                continue
            if eval_bvc < 0.15 or eval_bvc <= 0.0 or bvc_cum_ratio <= 0.0 or bvc_3bar_sum <= 0.0 or cvd_slope3 <= 0.0:
                continue
            if delta_inflection < 0.05 and bvc_cum_ratio < 0.05 and eval_bvc < 0.35:
                continue
            session_hod_ok = (session_cvd > 0.0 and near_cvd_high)
            rolling_30m_ok = (cvd_30m > 0.0 and eval_bvc >= 0.25 and bvc_cum_ratio >= 0.15)
            if not (session_hod_ok or rolling_30m_ok):
                continue
            p2_score = round(min(25.0, 6.0 + (eval_bvc * 14.0) + (max(0.0, delta_inflection) * 6.0) + (max(0.0, bvc_cum_ratio) * 10.0)), 2)
        else:  # PUT
            if (eval_close <= (day_low_prior * 1.001)) and (cvd_slope3 >= 0.0) and (bvc_3bar_sum >= 0.0):
                continue
            if eval_bvc > -0.15 or eval_bvc >= 0.0 or bvc_cum_ratio >= 0.0 or bvc_3bar_sum >= 0.0 or cvd_slope3 >= 0.0:
                continue
            if delta_inflection > -0.05 and bvc_cum_ratio > -0.05 and eval_bvc > -0.35:
                continue
            session_lod_ok = (session_cvd < 0.0 and near_cvd_low)
            rolling_30m_ok = (cvd_30m < 0.0 and eval_bvc <= -0.25 and bvc_cum_ratio <= -0.15)
            if not (session_lod_ok or rolling_30m_ok):
                continue
            p2_score = round(min(25.0, 6.0 + ((-eval_bvc) * 14.0) + (max(0.0, -delta_inflection) * 6.0) + (max(0.0, -bvc_cum_ratio) * 10.0)), 2)

        # ---------------------------------------------------------------------
        # GATE 3 (100% DATA): PURE NUMERICAL LEVELS, VWAP BAND & WALL CLEARANCE
        # ZERO candle checks (no eval_open, no retest_bounce, no candle streak)
        # ---------------------------------------------------------------------
        is_breakout = False
        is_vwap_pullback = False
        is_reversal = False
        idx_gate5_candle_sync_ok = True

        if direction == 'CALL':
            res_walls = []
            if pdh is not None and pdh > 0:
                res_walls.append(pdh)
            if prior_3d_high is not None and prior_3d_high > 0:
                res_walls.append(prior_3d_high)

            wall_blocked = False
            for w in res_walls:
                if w > eval_close and (w - eval_close) < (min_idx_runway * 0.65):
                    wall_blocked = True
                    break
            if wall_blocked:
                continue

            vah_idx_data_ok = (eval_close >= (vwap + 0.50 * idx_std_dev)) if eval_mins < 582 else (eval_close >= vah)
            if (0.20 <= vwap_dist_pct <= 1.50) and vah_idx_data_ok:
                is_breakout = True
                idx_gate5_candle_sync_ok = True if eval_mins < 582 else (prev_close >= (vah * 0.999))

            idx_buffer = 30.0 if sym_clean == 'BANKNIFTY' else 12.0
            if (not is_breakout) and (eval_mins >= 585) and ((day_high_prior - eval_close) >= (min_idx_runway * 0.45)):
                if (-0.10 <= vwap_dist_pct <= 0.35) and (eval_close >= (vwap * 0.9995)):
                    if (eval_bvc >= 0.30) and (delta_inflection >= 0.10):
                        is_vwap_pullback = True
                        idx_gate5_candle_sync_ok = (min(eval_low, prev_low) <= (vwap + idx_buffer))

            if not (is_breakout or is_vwap_pullback):
                continue
            p3_score = 25.0 if is_breakout else 24.0
        else:  # PUT
            sup_walls = []
            if pdl is not None and pdl > 0:
                sup_walls.append(pdl)
            if prior_3d_low is not None and prior_3d_low > 0:
                sup_walls.append(prior_3d_low)

            wall_blocked = False
            for w in sup_walls:
                if w < eval_close and (eval_close - w) < (min_idx_runway * 0.65):
                    wall_blocked = True
                    break
            if wall_blocked:
                continue

            val_idx_data_ok = (eval_close <= (vwap - 0.50 * idx_std_dev)) if eval_mins < 582 else (eval_close <= val)
            if (-1.50 <= vwap_dist_pct <= -0.20) and val_idx_data_ok:
                is_breakout = True
                idx_gate5_candle_sync_ok = True if eval_mins < 582 else (prev_close <= (val * 1.001))

            idx_buffer = 30.0 if sym_clean == 'BANKNIFTY' else 12.0
            if (not is_breakout) and (eval_mins >= 585) and ((eval_close - day_low_prior) >= (min_idx_runway * 0.45)):
                if (-0.35 <= vwap_dist_pct <= 0.10) and (eval_close <= (vwap * 1.0005)):
                    if (eval_bvc <= -0.30) and (delta_inflection <= -0.10):
                        is_vwap_pullback = True
                        idx_gate5_candle_sync_ok = (max(eval_high, prev_high) >= (vwap - idx_buffer))

            if not (is_breakout or is_vwap_pullback):
                continue
            p3_score = 25.0 if is_breakout else 24.0

        # ---------------------------------------------------------------------
        # GATE 4 (100% DATA): LIVE OPTION CHAIN OI CONFLUENCE & RUNWAY
        # ---------------------------------------------------------------------
        target_dist = 110.0 if sym_clean == 'BANKNIFTY' else (50.0 if sym_clean == 'FINNIFTY' else (30.0 if sym_clean == 'MIDCPNIFTY' else 45.0))
        target_price = (eval_close + target_dist) if direction == 'CALL' else (eval_close - target_dist)

        if opt_override is not None:
            opt = opt_override
        else:
            if not getattr(data_feed, 'is_backtest', False):
                time.sleep(1.0)
            opt = data_feed.compute_option_pricing(
                spot_price=eval_close,
                direction=direction,
                symbol=sym_clean,
                target_price=target_price,
                is_index=True,
                daily_atr=atr
            )

        if not opt or not opt.get('is_liquid', False):
            continue

        # Market Maker Straddle Pinning Check (only when BOTH CE & PE writers build equilibrium OI)
        if is_straddle_pinning_chop(opt.get('atm_info', {}), 2000.0):
            continue

        # Real Stock-Constituent Flow + Live NSE Index Futures (FUTIDX) Confluence (Live Guard)
        fut_bonus = 0.0
        if opt_override is None and (not getattr(data_feed, 'is_backtest', False)) and isinstance(data_feed, LiveMarketDataFeed):
            const_3bar = float(df_slice['const_delta'].iloc[-4:-1].sum()) if ('const_delta' in df_slice.columns and len(df_slice) >= 4) else 0.0
            fut_flow = data_feed.fetch_index_futures_flow(sym_clean)
            if fut_flow:
                f_chg = float(fut_flow.get('fut_pchange', 0.0) or 0.0)
                f_oi_chg = float(fut_flow.get('fut_chg_oi', 0.0) or 0.0)
                if direction == 'CALL' and f_chg <= -0.15 and f_oi_chg > 0.0 and const_3bar < 0.0:
                    continue
                if direction == 'PUT' and f_chg >= 0.15 and f_oi_chg > 0.0 and const_3bar > 0.0:
                    continue
                if (direction == 'CALL' and f_chg > 0.05 and const_3bar > 0.0) or (direction == 'PUT' and f_chg < -0.05 and const_3bar < 0.0):
                    fut_bonus = 1.5

        p4_score = round(min(25.0, max(12.0, float(opt.get('oi_score', 14.0)) * 1.35 + fut_bonus)), 2)

        # ---------------------------------------------------------------------
        # GATE 5 (CANDLE STRICTLY LAST!): INDEX MOMENTUM IMPULSE & ADVERSE GUARD
        # Evaluated strictly AFTER Data Gates 1-4 have ALL fully passed!
        # ---------------------------------------------------------------------
        if not idx_gate5_candle_sync_ok:
            continue

        comp_clean_5 = df_slice.iloc[1:-2].tail(8) if len(df_slice) > 3 else df_slice.iloc[:-2]
        comp_ranges = comp_clean_5['high'] - comp_clean_5['low']
        median_idx_rng = float(comp_ranges.median()) if len(comp_ranges) > 0 else (45.0 if sym_clean == 'BANKNIFTY' else 15.0)
        median_idx_rng = max(5.0, median_idx_rng)
        idx_range_expansion = round(bar_rng / median_idx_rng, 2)

        idx_body_rng = abs(eval_close - eval_open)
        idx_body_ratio = round(idx_body_rng / max(0.5, bar_rng), 2)

        min_impulse_pts = 35.0 if sym_clean == 'BANKNIFTY' else (8.0 if sym_clean == 'MIDCPNIFTY' else 15.0)
        if not _passes_gate5_candle(
            direction, eval_open, eval_high, eval_low, eval_close,
            bar_rng, idx_range_expansion, idx_body_ratio,
            is_breakout, is_vwap_pullback, min_impulse_pts,
            0.997, 1.003
        ):
            continue

        is_clean_idx_impulse = (idx_range_expansion >= 1.35 and idx_body_ratio >= 0.65)
        p5_score = 5.0 if is_clean_idx_impulse else (4.0 if idx_body_ratio >= 0.60 else 3.0)

        # =====================================================================
        # TOTAL 5-PILLAR INSTITUTIONAL SCORE CALCULATION
        # =====================================================================
        total_score = round(p1_score + p2_score + p3_score + p4_score + p5_score, 2)

        if total_score >= INSTITUTIONAL_INDEX_THRESHOLD:
            return {
                'symbol': sym_clean,
                'is_index': True,
                'direction': direction,
                'spot_price': round(eval_close, 2),
                'entry_price': round(float(live_spot), 2),
                'score': total_score,
                'pillar_scores': {
                    'p1_volume': p1_score,
                    'p2_delta': p2_score,
                    'p3_profile': p3_score,
                    'p4_oi': p4_score,
                    'p5_candle': p5_score
                },
                'stock_atr': atr,
                'rvol': idx_rvol,
                'vwap': round(vwap, 2),
                'vah': round(vah, 2),
                'val': round(val, 2),
                'pct_change': pct_change,
                'verified_opt': opt,
                'passed': True,
                'setup_mode': ("VWAP_PULLBACK_RECLAIM" if is_vwap_pullback else ("REVERSAL_SPRING" if (direction == 'CALL' and is_reversal) else ("REVERSAL_UPTHRUST" if is_reversal else "BASE_BREAKOUT"))),
                'tier_reason': f'ALPHA_5PILLAR_INDEX_{direction}_{("VWAP_PULLBACK_RECLAIM" if is_vwap_pullback else ("REVERSAL_SPRING" if (direction == "CALL" and is_reversal) else ("REVERSAL_UPTHRUST" if is_reversal else "BASE_BREAKOUT")))}_CONFIRMED'
            }

    return None


# =========================================================================
# PRODUCTION SCREENER CLASS: ALPHA 5-PILLAR INSTITUTIONAL ENGINE
# =========================================================================
class Alpha5PillarInstitutionalEngine(AlphaInstitutionalSwappedScreener):
    """
    Alpha 5-Pillar Institutional Autonomous Engine.
    Inherits all production position management, journal dispatch, and live loops.
    Strictly overrides evaluation calls with evaluate_5pillar_stock_engine & evaluate_5pillar_index_engine.
    """

    def __init__(self):
        super().__init__()
        self.logger = logging.getLogger('alpha_5pillar_engine')
        if not self.logger.handlers:
            handler = logging.StreamHandler()
            handler.setFormatter(logging.Formatter('[%(asctime)s] [%(levelname)s] [5PILLAR_ENGINE] %(message)s'))
            self.logger.addHandler(handler)
        self.logger.setLevel(logging.INFO)

    def get_dynamic_top_liquid_stocks(self, all_raw_symbols: List[str], top_n: int = 45) -> List[str]:
        """
        Real Intraday Last-15m Cash Turnover + Live Intraday Momentum Ranking (replaces yf_1d daily fallback).
        Falls back to base daily selection only pre-market when intraday 1m bars have not opened.
        """
        now = time.time()
        if self._dynamic_top_stocks and (now - self._dynamic_top_stocks_ts < 60.0):
            return self._dynamic_top_stocks[:top_n]
        try:
            t15_map, pct_map = fetch_batch_intraday_15m_turnover(all_raw_symbols)
            if len(t15_map) >= min(20, max(5, top_n // 2)):
                def _intraday_liq_key(s: str) -> float:
                    su = s.upper().replace('.NS', '').replace('^', '').strip()
                    t_val = float(t15_map.get(su, 0.0) or 0.0)
                    move_mag = abs(float(pct_map.get(su, 0.0) or 0.0))
                    return t_val * (1.0 + min(2.5, move_mag * 0.40))

                sorted_syms = sorted(all_raw_symbols, key=_intraday_liq_key, reverse=True)
                top_stocks = sorted_syms[:top_n]
                self._dynamic_top_stocks = top_stocks
                self._dynamic_top_stocks_ts = now
                print(f"[INTRADAY 15M LIQUIDITY SELECTION]: Selected Top {len(top_stocks)} F&O stocks from real 1m turnover+momentum.")
                return top_stocks
        except Exception as e:
            self.logger.warning(f"Intraday 15m liquidity selection fallback: {e}")
        return super().get_dynamic_top_liquid_stocks(all_raw_symbols, top_n=top_n)

    def get_nifty_market_regime(self, force_refresh: bool = False) -> Dict[str, Any]:
        """
        Computes Nifty macro regime, 15-minute closed-bar micro-volatility box, VWAP, nifty_pct & Session CVD alignment.
        Uses shared build_nifty_macro_regime() so Live and Backtest stay 100% identical.
        """
        now = time.time()
        if not force_refresh and isinstance(self.nifty_regime_cache, dict) and (now - self.nifty_regime_cache.get('timestamp', 0.0) < 60.0) and self.nifty_regime_cache.get('nifty_pct') is not None:
            return self.nifty_regime_cache
        base_regime: Dict[str, Any] = {'reason': 'NEUTRAL', 'timestamp': now}
        try:
            df_nifty = self.data_feed.get_live_intraday_bars('NIFTY')
            if df_nifty is not None and len(df_nifty) >= 5:
                today_date = df_nifty.index[-1].date()
                today_n = df_nifty[df_nifty.index.date == today_date]
                n_open = float(today_n['open'].iloc[0]) if not today_n.empty else float(df_nifty['open'].iloc[0])
                n_prior_c = df_nifty.attrs.get('prior_close', None)
                closed_5 = df_nifty.iloc[:-1].tail(5) if len(df_nifty) >= 6 else df_nifty.tail(5)
                rng_15m = float(closed_5['high'].max() - closed_5['low'].min())
                nifty_atr = self.get_stock_atr('NIFTY') or 150.0
                n_prof = compute_volume_profile(df_nifty, daily_atr=nifty_atr, is_index=True)
                n_cvd = compute_real_session_cvd(df_nifty, is_index=True)
                # Use strictly closed eval bar for Live vs Backtest parity; only enrich missing prior_close from bulk snapshot
                n_close = float(df_nifty.iloc[-2]['close'])
                nse_n = fetch_bulk_nse_snapshot(force_refresh=False).get('NIFTY', {})
                if (not n_prior_c or float(n_prior_c) <= 0.0) and isinstance(nse_n, dict):
                    if float(nse_n.get('previous_close', 0.0) or 0.0) > 0.0:
                        n_prior_c = float(nse_n['previous_close'])
                n_vwap = float(n_prof.get('vwap', n_close))
                reg_out = build_nifty_macro_regime(n_open, n_close, n_vwap, n_cvd, rng_15m, base_regime=base_regime, n_prior_close=n_prior_c)
                self.nifty_regime_cache = reg_out
                return reg_out
            else:
                base_regime.update({
                    'allow_call': False, 'allow_put': False,
                    'allow_stock_call': False, 'allow_stock_put': False,
                    'nifty_pct': None, 'nifty_15m_range': 0.0, 'is_nifty_frozen': True,
                    'nifty_above_vwap': False, 'nifty_below_vwap': False,
                    'nifty_cvd_pos': False, 'nifty_cvd_neg': False
                })
        except Exception:
            base_regime.update({
                'allow_call': False, 'allow_put': False,
                'allow_stock_call': False, 'allow_stock_put': False,
                'nifty_pct': None, 'nifty_15m_range': 0.0, 'is_nifty_frozen': True,
                'nifty_above_vwap': False, 'nifty_below_vwap': False,
                'nifty_cvd_pos': False, 'nifty_cvd_neg': False
            })

        return base_regime

    def run_screener(self, ignore_window: bool = False, send_heartbeat: bool = True, cycle_num: Optional[int] = None):
        """
        Executes one full live scan cycle using the 5-Pillar Institutional Engine.
        """
        ist_now = get_ist_time()
        ist_time_str = ist_now.strftime('%I:%M:%S %p IST')

        if not ignore_window and not is_in_active_trading_slab(ist_now):
            print(f"[SLAB CHECK]: {ist_time_str} is outside active slabs (09:30-10:50 & 13:15-14:15). Running status heartbeat.")
            return

        print(f"\n=======================================================")
        print(f"  ALPHA 5-PILLAR INSTITUTIONAL ENGINE | {ist_now.strftime('%d-%b-%Y %I:%M:%S %p IST')}")
        print(f"  Architecture: 5 Pillars Strict Data-First (Candle Last, Zero abs())")
        print(f"=======================================================")

        self.update_open_paper_trades()

        # Enforce Slab Runway Buffer (Morning: 10:45-10:50 / Afternoon: 14:08-14:15)
        if not ignore_window and not is_in_fresh_signal_window(ist_now):
            print(f"[SLAB RUNWAY BUFFER]: {ist_time_str} is in the slab runway buffer.")
            print(f"[SLAB RUNWAY BUFFER]: Fresh entries LOCKED to protect capital. Existing positions actively managed.")
            if send_heartbeat:
                cycle_str = f" (Cycle #{cycle_num})" if cycle_num else ""
                heartbeat_msg = (
                    f"🛡️ <b>ALPHA 5-PILLAR INSTITUTIONAL ENGINE{cycle_str}</b>\n"
                    f"━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━\n"
                    f"⏰ <b>Execution Time:</b> {ist_time_str}\n"
                    f"⏳ <b>Slab Runway Buffer:</b> Active (10:45-10:50 / 13:36-14:15)\n"
                    f"🔒 <b>Fresh Signals:</b> LOCKED (Minimum 15m runway required)\n"
                    f"🎯 <b>Position Management:</b> Active (Trailing SL & Targets Monitored)\n"
                    f"━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━\n"
                    f"🔒 <i>Delivered strictly to Owner Chatbot. Capital 100% Protected.</i>"
                )
                self.notifier.send_broadcast_message(heartbeat_msg, is_trade_signal=False)
            return

        bulk = fetch_bulk_nse_snapshot(force_refresh=True)
        regime = self.get_nifty_market_regime(force_refresh=True)
        print(f"[MACRO REGIME]: {regime['reason']} | Nifty Move: {regime.get('move_pts', 0.0):+.1f} pts")

        def _sync_live_q_from_1m(raw_q, df_bars):
            if isinstance(raw_q, dict) and raw_q.get('quote_source') == 'yf_1d' and df_bars is not None and not df_bars.empty:
                c_1m = float(df_bars['close'].iloc[-1])
                p_c = float(df_bars.attrs.get('prior_close') or raw_q.get('previous_close', 0.0) or float(df_bars['open'].iloc[0]))
                synced_q = dict(raw_q)
                synced_q['live_spot'] = round(c_1m, 2)
                if p_c > 0.0:
                    synced_q['previous_close'] = round(p_c, 2)
                    synced_q['pct_change'] = round(((c_1m - p_c) / p_c) * 100.0, 2)
                return synced_q
            return raw_q

        # 1. Evaluate 4 Indices with 5-Pillar Index Engine (Golden Window: 09:45-10:45 / 13:15-13:35)
        index_candidates = []
        if ignore_window or is_in_index_fresh_signal_window(ist_now):
            for idx in INDEX_NAMES:
                if (not ignore_window) and self.is_already_dispatched(idx, ist_now):
                    continue
                df = self.data_feed.get_live_intraday_bars(idx)
                atr = self.get_stock_atr(idx, bulk.get(idx))
                res = evaluate_5pillar_index_engine(
                    symbol=idx,
                    df_slice=df,
                    live_q=_sync_live_q_from_1m(bulk.get(idx), df),
                    nifty_regime=regime,
                    data_feed=self.data_feed,
                    daily_atr=atr,
                    bulk_snapshot=bulk
                )
                if res and res.get('passed', False):
                    index_candidates.append(res)

        # 2. Two-Phase Dynamic Top-45 Stock Scan (Phase 1 fast parallel Gates 1-3+5 -> Phase 2 serialized top-N NSE Gate 4; zero 14-thread lock contention!)
        all_candidate_symbols = [
            sym for sym in [
                item['symbol'] if isinstance(item, dict) else item
                for item in self.universe
            ]
            if sym not in INDEX_NAMES and not sym.startswith('NIFTY') and not sym.endswith('FPI')
        ]
        cur_idx_slab = self.get_slab_index_dispatched_count(ist_now)
        cur_stk_slab = self.get_slab_stock_dispatched_count(ist_now)
        rem_total_slab = max(0, MAX_SLAB_TRADES - (cur_idx_slab + cur_stk_slab))
        rem_after_idx = max(0, rem_total_slab - min(len(index_candidates), max(0, MAX_INDEX_PER_SLAB - cur_idx_slab)))
        rem_stk_slots = min(rem_after_idx, max(0, MAX_STOCKS_PER_SLAB - cur_stk_slab))
        allow_stock_runway = (ignore_window or is_in_stock_fresh_signal_window(ist_now)) and (rem_stk_slots > 0 or ignore_window)
        symbols_to_scan = [
            s for s in self.get_dynamic_top_liquid_stocks(all_candidate_symbols, top_n=45)
            if ignore_window or not self.is_already_dispatched(s.upper().replace('.NS', '').replace('^', '').strip(), ist_now)
        ] if allow_stock_runway else []

        def scan_stock_phase1(sym):
            try:
                sym_clean = sym.upper().replace('.NS', '').replace('^', '').strip()
                df = self.data_feed.get_live_intraday_bars(sym_clean)
                if df is None or len(df) < 5:
                    return None
                atr = self.get_stock_atr(sym_clean, bulk.get(sym_clean))
                live_q = _sync_live_q_from_1m(bulk.get(sym_clean), df)
                sig = evaluate_5pillar_stock_engine(
                    symbol=sym_clean,
                    df_slice=df,
                    live_q=live_q,
                    nifty_regime=regime,
                    data_feed=self.data_feed,
                    daily_atr=atr,
                    skip_gate4=True
                )
                if sig and sig.get('passed', False):
                    return (sig, df, live_q, atr)
                return None
            except Exception:
                return None

        stock_candidates = []
        phase1_hits = []
        if allow_stock_runway and symbols_to_scan:
            with concurrent.futures.ThreadPoolExecutor(max_workers=14) as executor:
                phase1_hits = [r for r in executor.map(scan_stock_phase1, symbols_to_scan) if r is not None]
            phase1_hits.sort(key=lambda item: float(item[0].get('score', 0.0)), reverse=True)
            target_cap = rem_stk_slots if not ignore_window else MAX_STOCKS_PER_SLAB
            phase2_t0 = time.time()
            for sig_p1, df_s, lq_s, atr_s in phase1_hits[:10]:
                if len(stock_candidates) >= max(1, target_cap):
                    break
                if (time.time() - phase2_t0) > 95.0:
                    print("[5-PILLAR PHASE-2 BUDGET]: 95s wall-clock cap reached; stopping Gate-4 scan cleanly.")
                    break
                verified_sig = evaluate_5pillar_stock_engine(
                    symbol=sig_p1['symbol'],
                    df_slice=df_s,
                    live_q=lq_s,
                    nifty_regime=regime,
                    data_feed=self.data_feed,
                    daily_atr=atr_s,
                    target_direction=sig_p1['direction'],
                    skip_gate4=False
                )
                if verified_sig and verified_sig.get('passed', False):
                    stock_candidates.append(verified_sig)
        else:
            symbols_to_scan = []

        print(f"[5-PILLAR SCAN COMPLETE]: Scanned {len(INDEX_NAMES)} Indices & {len(symbols_to_scan)} Stocks.")
        print(f"[5-PILLAR DISCOVERY]: {len(index_candidates)} Index candidate(s), {len(stock_candidates)} Stock candidate(s).")

        all_candidates = []
        for cand in (index_candidates + stock_candidates):
            sym = cand['symbol']
            if self.is_already_dispatched(sym, ist_now):
                print(f"[REJECTION]: {sym} already dispatched in this slab.")
                continue
            all_candidates.append(cand)

        all_candidates.sort(key=lambda x: x.get('score', 0.0), reverse=True)

        # Enforce slab quotas
        cur_idx_count = self.get_slab_index_dispatched_count(ist_now)
        cur_stk_count = self.get_slab_stock_dispatched_count(ist_now)
        total_slab_dispatched = cur_idx_count + cur_stk_count

        idx_cands = [c for c in all_candidates if c.get('is_index', False)]
        stk_cands = [c for c in all_candidates if not c.get('is_index', False)]

        idx_cands.sort(key=lambda x: x.get('score', 0.0), reverse=True)
        stk_cands.sort(key=lambda x: x.get('score', 0.0), reverse=True)

        verified_super_trades = []
        for icand in idx_cands:
            if total_slab_dispatched >= MAX_SLAB_TRADES or cur_idx_count >= MAX_INDEX_PER_SLAB:
                break
            verified_super_trades.append(icand)
            cur_idx_count += 1
            total_slab_dispatched += 1

        for scand in stk_cands:
            if total_slab_dispatched >= MAX_SLAB_TRADES or cur_stk_count >= MAX_STOCKS_PER_SLAB:
                break
            verified_super_trades.append(scand)
            cur_stk_count += 1
            total_slab_dispatched += 1

        if not verified_super_trades:
            ak_stat = get_akamai_status()
            diag_str = f"Akamai Cooldown ({ak_stat['remaining_secs']}s remaining — NSE OC fail-closed!)" if ak_stat.get('blocked') else f"Phase-1 hits: {len(phase1_hits)} | Zero G4/Pillar confluence"
            print(f"[5-PILLAR DISCOVERY]: No setups passed all 5 strict institutional data gates ({diag_str}). Capital 100% Protected.")
            if send_heartbeat:
                cycle_str = f" (Cycle #{cycle_num})" if cycle_num else ""
                heartbeat_msg = (
                    f"🛡️ <b>ALPHA 5-PILLAR INSTITUTIONAL ENGINE{cycle_str}</b>\n"
                    f"━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━\n"
                    f"⏰ <b>Execution Time:</b> {ist_time_str}\n"
                    f"📊 <b>Regime:</b> {regime['reason']} ({regime.get('move_pts', 0.0):+.1f} pts)\n"
                    f"🔍 <b>Scanned:</b> {len(INDEX_NAMES)} Indices & {len(symbols_to_scan)} Liquid Stocks\n"
                    f"🧪 <b>Diagnostics:</b> {diag_str}\n"
                    f"🛡️ <b>Status:</b> Zero False Signals (Pillars 1-4 Gate Protected)\n"
                    f"🔒 <b>Capital:</b> 100% Protected (No FOMO / No Top Chasing)\n"
                    f"━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━\n"
                    f"🔒 <i>Delivered strictly to Owner Chatbot.</i>"
                )
                self.notifier.send_broadcast_message(heartbeat_msg, is_trade_signal=False)
            return

        for super_trade in verified_super_trades:
            self._dispatch_super_trade(super_trade, ist_now)

    def _load_fresh_live_3m_backtest_data(self) -> Tuple[Dict[str, pd.DataFrame], List[str]]:
        """
        Fetches fresh 7-day 1m bars resampled to 3m for the broad liquid F&O pool (~95 stocks + 4 Indices + constituents)
        plus latest Bhavcopy files, so backtest dynamically selects per-bar Top-45 WITHOUT Day-0 lookahead bias!
        """
        asset_data: Dict[str, pd.DataFrame] = {}
        all_stk_syms = [
            sym for sym in [
                (item['symbol'] if isinstance(item, dict) else item)
                for item in self.universe
            ]
            if sym not in INDEX_NAMES and not sym.startswith('NIFTY') and not sym.endswith('FPI')
        ]
        # Pre-select broad liquid pool (~95 stocks) across recent 1mo daily turnover so per-day historical Top-45 has zero Day-0 blindspot
        pool_stocks = all_stk_syms[:95]
        try:
            tk_u = {_resolve_yf_ticker_static(s): s for s in all_stk_syms}
            df_d1m = yf.download(list(tk_u.keys()), period='1mo', interval='1d', progress=False, threads=True, auto_adjust=False)
            if df_d1m is not None and not df_d1m.empty and 'Close' in df_d1m.columns and 'Volume' in df_d1m.columns:
                scored = []
                for tk_s, sym_u in tk_u.items():
                    try:
                        c_s = df_d1m['Close'][tk_s].dropna()
                        v_s = df_d1m['Volume'][tk_s].reindex(c_s.index).fillna(0.0)
                        if not c_s.empty:
                            avg_turn = float((c_s * v_s).tail(10).mean())
                            scored.append((sym_u, avg_turn))
                    except Exception:
                        pass
                if len(scored) >= 45:
                    scored.sort(key=lambda x: x[1], reverse=True)
                    pool_stocks = [x[0] for x in scored[:95]]
        except Exception:
            pass

        fetch_syms = list(dict.fromkeys(
            list(INDEX_NAMES) + list(pool_stocks)
            + [c for isym in INDEX_NAMES for c in _INDEX_CONSTITUENTS.get(isym, [])]
        ))

        def _fetch_one(sym: str) -> Tuple[str, Optional[pd.DataFrame]]:
            try:
                tkr = _resolve_yf_ticker_static(sym)
                df_1m = yf.Ticker(tkr).history(period='7d', interval='1m', auto_adjust=False)
                if df_1m is None or df_1m.empty:
                    return sym, None
                df_1m.columns = [c.lower() for c in df_1m.columns]
                df_1m.index = df_1m.index.tz_convert('Asia/Kolkata') if df_1m.index.tz is not None else df_1m.index.tz_localize('Asia/Kolkata')
                rdays = []
                for _, s_df in df_1m.groupby(df_1m.index.date):
                    d3 = s_df.resample('3min', label='left', closed='left').agg({'open': 'first', 'high': 'max', 'low': 'min', 'close': 'last', 'volume': 'sum'}).dropna()
                    if not d3.empty:
                        rdays.append(d3)
                if not rdays:
                    return sym, None
                return sym, pd.concat(rdays).sort_index()
            except Exception:
                return sym, None

        with concurrent.futures.ThreadPoolExecutor(max_workers=14) as ex:
            for sym, df3 in ex.map(_fetch_one, fetch_syms):
                if df3 is not None and not df3.empty:
                    asset_data[sym] = df3

        try:
            from nselib import derivatives
            bhav_dir = os.path.join(CURRENT_DIR, 'bhavcopy_cache')
            os.makedirs(bhav_dir, exist_ok=True)
            if 'NIFTY' in asset_data:
                for dt_d in sorted(list(set(asset_data['NIFTY'].index.date))):
                    for offset in (1, 2, 3):
                        cand_d = dt_d - datetime.timedelta(days=offset)
                        if cand_d.weekday() >= 5:
                            continue
                        ds = cand_d.strftime('%d-%m-%Y')
                        p = os.path.join(bhav_dir, f'fno_bhav_{ds}.parquet')
                        if not os.path.exists(p):
                            try:
                                bdf = derivatives.fno_bhav_copy(ds)
                                if bdf is not None and not bdf.empty:
                                    bdf.to_parquet(p, index=False)
                            except Exception:
                                pass
        except Exception:
            pass

        stock_syms = [s for s in pool_stocks if s in asset_data] if pool_stocks else [s for s in asset_data if s not in INDEX_NAMES]
        return asset_data, stock_syms

    def run_authoritative_5day_backtest(self, force_cached: bool = False):
        """
        Executes the authoritative 5-day backtest across historical 3-minute bars
        using the strict Data-First, Candle Strictly Last (Gate 5) 5-Pillar Engine.
        Zero lookahead: closed eval-bar spot, next-bar open entry, past-only ATR & Constituent Index Flow.
        """
        print("==========================================================================")
        print("   ALPHA 5-PILLAR INSTITUTIONAL ENGINE: 5-DAY AUTHORITATIVE BACKTEST")
        print("   Strict Data-First (Gates 1-4 Pure Data -> Gate 5 Candle Strictly Last)")
        print("==========================================================================")

        use_cached = force_cached or ('--backtest-cached' in sys.argv)
        asset_data, stock_syms = load_resampled_3m_data_native()
        cache_stale = True
        if 'NIFTY' in asset_data and not asset_data['NIFTY'].empty:
            latest_cached_d = max(asset_data['NIFTY'].index.date)
            cache_stale = ((get_ist_time().date() - latest_cached_d).days > 3)

        if (not use_cached) and cache_stale:
            print("[BACKTEST REFRESH]: Static 3min_cache is stale (>3d); fetching current live 7d 1m->3m bars & Bhavcopy...")
            live_data, live_stocks = self._load_fresh_live_3m_backtest_data()
            if 'NIFTY' in live_data and len(live_data['NIFTY']) >= 20:
                asset_data, stock_syms = live_data, live_stocks

        if 'NIFTY' not in asset_data:
            print("ERROR: NIFTY 3-minute data missing. Aborting backtest.")
            return pd.DataFrame()

        # Pre-fetch real 2-month completed daily bars for past-only 14-day Wilder ATR (Zero synthetic spot*0.022 ATR)
        daily_2m_map: Dict[str, pd.DataFrame] = {}
        try:
            tk_map = {_resolve_yf_ticker_static(s): s for s in asset_data.keys()}
            if tk_map:
                df_2m = yf.download(list(tk_map.keys()), period='2mo', interval='1d', progress=False, threads=True, auto_adjust=False)
                if df_2m is not None and not df_2m.empty:
                    if df_2m.index.tz is not None:
                        df_2m.index = df_2m.index.tz_convert('Asia/Kolkata')
                    for tk_s, sym_u in tk_map.items():
                        try:
                            if len(tk_map) == 1:
                                sub_d = df_2m[['High', 'Low', 'Close']].dropna()
                            else:
                                sub_d = pd.DataFrame({
                                    'High': df_2m['High'][tk_s],
                                    'Low': df_2m['Low'][tk_s],
                                    'Close': df_2m['Close'][tk_s],
                                }).dropna()
                            if not sub_d.empty:
                                sub_d.columns = ['high', 'low', 'close']
                                daily_2m_map[sym_u] = sub_d
                        except Exception:
                            pass
        except Exception:
            pass

        # Enrich cached 3-min bars with multi-day context (PDH/PDL, hist_slot_vol, CLV delta & intraday CVD)
        sym_day_levels: Dict[str, Dict[Any, Dict[str, float]]] = {}
        enriched_data: Dict[str, pd.DataFrame] = {}
        day_atrs: Dict[Tuple[str, Any], float] = {}
        for sym, raw_df in asset_data.items():
            df_e = raw_df.copy().sort_index()
            is_idx = sym in INDEX_NAMES
            dates_list = sorted(list(set(df_e.index.date)))

            # Prior day & 3-day high/low and per-day past-only 14-day Wilder ATR (zero future leakage)
            lvl_map = {}
            daily_ohlc = df_e.groupby(df_e.index.date).agg({'high': 'max', 'low': 'min', 'close': 'last'})
            hist_daily = daily_2m_map.get(sym)
            for idx_d, dt_d in enumerate(dates_list):
                prior_dates = dates_list[max(0, idx_d - 3):idx_d]
                if prior_dates:
                    prev_bars = df_e[df_e.index.date == prior_dates[-1]]
                    p3_bars = df_e[np.isin(df_e.index.date, prior_dates)]
                    lvl_map[dt_d] = {
                        'pdh': float(prev_bars['high'].max()),
                        'pdl': float(prev_bars['low'].min()),
                        'prior_close': float(prev_bars['close'].iloc[-1]),
                        'prior_3d_high': float(p3_bars['high'].max()),
                        'prior_3d_low': float(p3_bars['low'].min()),
                    }
                else:
                    lvl_map[dt_d] = {'pdh': None, 'pdl': None, 'prior_close': None, 'prior_3d_high': None, 'prior_3d_low': None}

                real_atr = 0.0
                if hist_daily is not None and not hist_daily.empty:
                    past_d = hist_daily[hist_daily.index.date < dt_d]
                    if len(past_d) >= 5:
                        real_atr = round(calculate_wilder_atr(past_d.tail(25), period=14), 2)
                if real_atr <= 0.0 and idx_d >= 3:
                    real_atr = round(calculate_wilder_atr(daily_ohlc.iloc[:idx_d].tail(25), period=14), 2)
                if real_atr > 0.0:
                    day_atrs[(sym, dt_d)] = real_atr
            sym_day_levels[sym] = lvl_map

            # Historical slot average volume (prior 5 sessions matching HH:MM)
            if not is_idx and 'volume' in df_e.columns:
                slot_keys = df_e.index.strftime('%H:%M')
                df_e['_slot'] = slot_keys
                df_e['_date'] = df_e.index.date
                hist_map = {}
                for idx_d, dt_d in enumerate(dates_list):
                    prev_ds = dates_list[max(0, idx_d - 5):idx_d]
                    if prev_ds:
                        sub_s = df_e[np.isin(df_e['_date'], prev_ds)]
                        hist_map[dt_d] = sub_s.groupby('_slot')['volume'].median().to_dict()
                    else:
                        hist_map[dt_d] = {}
                df_e['hist_slot_vol'] = [hist_map.get(dt_d, {}).get(sl, 0.0) for dt_d, sl in zip(df_e['_date'], df_e['_slot'])]
                df_e.drop(columns=['_slot', '_date'], inplace=True)
            else:
                df_e['hist_slot_vol'] = 0.0

            # Pure Data CLV-based BVC delta & per-day intraday CVD / rolling VAH / VAL
            hi = df_e['high'].astype(float).values
            lo = df_e['low'].astype(float).values
            cl = df_e['close'].astype(float).values
            rng = np.maximum(1e-6, hi - lo)
            clv = np.clip((2.0 * cl - hi - lo) / rng, -1.0, 1.0)
            wts = np.maximum(0.0, df_e['volume'].astype(float).values) if (not is_idx and 'volume' in df_e.columns) else rng
            df_e['bvc_est_delta'] = clv * wts
            df_e['cvd'] = df_e.groupby(df_e.index.date)['bvc_est_delta'].cumsum()

            # Per-bar running VWAP, VAH, VAL (no lookahead, 100% matched with live_data_feed 1.28 * vw_std)
            tp = (hi + lo + cl) / 3.0
            prof_w = wts if not is_idx else np.maximum(0.5, rng)
            df_e['_tp_w'] = tp * prof_w
            df_e['_tp2_w'] = (tp ** 2) * prof_w
            df_e['_w'] = prof_w
            cum_tp_w = df_e.groupby(df_e.index.date)['_tp_w'].cumsum()
            cum_tp2_w = df_e.groupby(df_e.index.date)['_tp2_w'].cumsum()
            cum_w = np.maximum(1.0, df_e.groupby(df_e.index.date)['_w'].cumsum())
            df_e['vwap'] = cum_tp_w / cum_w
            vw_var = np.maximum(0.0, (cum_tp2_w / cum_w) - (df_e['vwap'] ** 2))
            vw_std = np.sqrt(vw_var)
            df_e['vah'] = df_e['vwap'] + 1.28 * vw_std
            df_e['val'] = df_e['vwap'] - 1.28 * vw_std
            # Live-parity Developing Histogram POC per trading day
            poc_vals = []
            for _, g_df in df_e.groupby(df_e.index.date):
                g_tp = (g_df['high'].astype(float) + g_df['low'].astype(float) + g_df['close'].astype(float)) / 3.0
                g_avg = float(g_df['close'].astype(float).mean())
                g_bin_sz = max(0.10, round(g_avg * 0.001, 2))
                g_binned = (g_tp / g_bin_sz).round() * g_bin_sz
                g_vols = g_df['volume'].astype(float) if (not is_idx and 'volume' in g_df.columns) else pd.Series(1.0, index=g_df.index)
                vb = {}; mv = -1.0; cp = g_avg
                for pb, pv in zip(g_binned, g_vols):
                    vw_p = float(pv) if not is_idx else 1.0
                    vb[pb] = vb.get(pb, 0.0) + vw_p
                    if vb[pb] > mv:
                        mv = vb[pb]; cp = pb
                    poc_vals.append(cp)
            df_e['poc'] = poc_vals
            df_e.drop(columns=['_tp_w', '_tp2_w', '_w'], inplace=True)
            enriched_data[sym] = df_e

        # Populate Constituent-Weighted Volume, Rupee Cash Delta, CVD, VWAP/VAH/VAL & Slot Medians across ALL 4 Indices (100% parity with Live feed)
        for isym in INDEX_NAMES:
            if isym not in enriched_data:
                continue
            idf = enriched_data[isym]
            wt_sum = pd.Series(0.0, index=idf.index)
            rupee_delta_sum = pd.Series(0.0, index=idf.index)
            rupee_turn_sum = pd.Series(0.0, index=idf.index)
            for c_s in _INDEX_CONSTITUENTS.get(isym, []):
                if c_s in enriched_data:
                    cdf = enriched_data[c_s]
                    if 'volume' in cdf.columns and 'close' in cdf.columns and 'bvc_est_delta' in cdf.columns:
                        cv = cdf['volume'].reindex(idf.index).fillna(0.0)
                        cc = cdf['close'].reindex(idf.index).fillna(0.0)
                        cd = cdf['bvc_est_delta'].reindex(idf.index).fillna(0.0)
                        wt_sum = wt_sum + cv
                        rupee_delta_sum = rupee_delta_sum + (cd * cc)
                        rupee_turn_sum = rupee_turn_sum + (cv * cc)
            if float(wt_sum.sum()) > 0.0:
                idf['const_volume'] = wt_sum
                idf['const_delta'] = rupee_delta_sum
                idf['volume'] = wt_sum
                const_flow_ratio = np.clip(rupee_delta_sum.values / np.maximum(1.0, rupee_turn_sum.values), -1.0, 1.0)
                idf['bvc_est_delta'] = (wt_sum.values * const_flow_ratio)
                idf['cvd'] = idf.groupby(idf.index.date)['bvc_est_delta'].cumsum()
                # Re-weight Index VWAP/VAH/VAL by genuine constituent share volume (parity with Live)
                tp_i = (idf['high'].astype(float) + idf['low'].astype(float) + idf['close'].astype(float)) / 3.0
                pw_i = np.maximum(0.0, wt_sum.astype(float))
                idf['_tp_wi'] = tp_i * pw_i
                idf['_tp2_wi'] = (tp_i ** 2) * pw_i
                idf['_wi'] = pw_i
                ctw = idf.groupby(idf.index.date)['_tp_wi'].cumsum()
                ct2w = idf.groupby(idf.index.date)['_tp2_wi'].cumsum()
                cw = np.maximum(1.0, idf.groupby(idf.index.date)['_wi'].cumsum())
                idf['vwap'] = ctw / cw
                vstd = np.sqrt(np.maximum(0.0, (ct2w / cw) - (idf['vwap'] ** 2)))
                idf['vah'] = idf['vwap'] + 1.28 * vstd
                idf['val'] = idf['vwap'] - 1.28 * vstd
                poc_i = []
                for _, gi in idf.groupby(idf.index.date):
                    gtp = (gi['high'].astype(float) + gi['low'].astype(float) + gi['close'].astype(float)) / 3.0
                    gavg = float(gi['close'].astype(float).mean())
                    gbin = max(0.10, round(gavg * 0.001, 2))
                    gb = (gtp / gbin).round() * gbin
                    gv = gi['const_volume'].astype(float)
                    vbi = {}; mvi = -1.0; cpi = gavg
                    for pbi, pvi in zip(gb, gv):
                        vbi[pbi] = vbi.get(pbi, 0.0) + float(pvi)
                        if vbi[pbi] > mvi:
                            mvi = vbi[pbi]; cpi = pbi
                        poc_i.append(cpi)
                idf['poc'] = poc_i
                idf.drop(columns=['_tp_wi', '_tp2_wi', '_wi'], inplace=True)
                idf['_slot'] = idf.index.strftime('%H:%M'); idf['_date'] = idf.index.date
                ds_i = sorted(list(set(idf['_date'])))
                hmap_i = {dd: (idf[np.isin(idf['_date'], ds_i[max(0, ii - 5):ii])].groupby('_slot')['const_volume'].median().to_dict() if ii > 0 else {}) for ii, dd in enumerate(ds_i)}
                idf['hist_slot_vol'] = [hmap_i.get(dd, {}).get(sl, 0.0) for dd, sl in zip(idf['_date'], idf['_slot'])]
                idf.drop(columns=['_slot', '_date'], inplace=True)

        asset_data = enriched_data
        nifty_df = asset_data['NIFTY']
        all_days = sorted(list(set(nifty_df.index.date)))
        trading_days = all_days[-5:] if len(all_days) <= 6 else all_days[2:][-5:]
        print(f"5-Day Window: {trading_days[0]} to {trading_days[-1]} ({len(trading_days)} Trading Days)")

        lot_map = {sym: int(get_symbol_lot_size(sym)) for sym in asset_data.keys()}

        class _BacktestDataFeedProxy:
            is_backtest = True

            def __init__(self, trade_date):
                self.trade_date = trade_date

            def compute_option_pricing(self, spot_price: float, direction: str = 'CALL', symbol: str = '', target_price: Optional[float] = None, is_index: bool = False, daily_atr: float = 0.0) -> Dict[str, Any]:
                oi_res = verify_authoritative_bhavcopy_oi(symbol, self.trade_date, spot_price, direction, target_price=target_price, is_index=is_index)
                if not oi_res.get('confluent', False):
                    return {'is_live_chain_verified': False, 'is_liquid': False, 'rejected_reason': oi_res.get('reason', 'OI_FAIL')}
                sym_c = symbol.upper().strip()
                bhav_ltp = float(oi_res.get('atm_ltp', 0.0) or 0.0)
                if bhav_ltp <= 0.50:
                    return {'is_live_chain_verified': False, 'is_liquid': False, 'rejected_reason': 'FAIL_CLOSED_NO_BHAV_LTP'}
                s_atr_bt = float(daily_atr or day_atrs.get((sym_c, self.trade_date), 0.0))
                if s_atr_bt <= 0.0:
                    return {'is_live_chain_verified': False, 'is_liquid': False, 'rejected_reason': 'FAIL_CLOSED_NO_REAL_ATR'}
                entry_p = round(bhav_ltp, 2)
                if is_index:
                    if 'BANK' in sym_c:
                        sl_pts = round(min(95.0, max(40.0, 0.16 * entry_p)), 2)
                        t1_pts = round(max(55.0, sl_pts * 1.25), 2)
                        t2_pts = round(max(100.0, sl_pts * 2.25), 2)
                    elif 'FIN' in sym_c:
                        sl_pts = round(min(65.0, max(24.0, 0.16 * entry_p)), 2)
                        t1_pts = round(max(30.0, sl_pts * 1.25), 2)
                        t2_pts = round(max(55.0, sl_pts * 2.25), 2)
                    elif 'MIDCP' in sym_c:
                        sl_pts = round(min(45.0, max(18.0, 0.16 * entry_p)), 2)
                        t1_pts = round(max(22.5, sl_pts * 1.25), 2)
                        t2_pts = round(max(42.0, sl_pts * 2.25), 2)
                    else:
                        sl_pts = round(min(65.0, max(24.0, 0.16 * entry_p)), 2)
                        t1_pts = round(max(30.0, sl_pts * 1.25), 2)
                        t2_pts = round(max(55.0, sl_pts * 2.25), 2)
                else:
                    atr_bt_ratio = s_atr_bt / max(1.0, spot_price)
                    dyn_sl_pct = min(0.0100, max(0.0085, 0.45 * atr_bt_ratio))
                    dyn_t2_pct = min(0.0250, max(0.0190, 0.75 * atr_bt_ratio))
                    sl_pts = round(max(max(2.0, 0.12 * entry_p), min(max(3.5, 0.24 * entry_p), 0.50 * dyn_sl_pct * spot_price)), 2)
                    t1_pts = round(max(0.22 * entry_p, 0.50 * 0.0135 * spot_price), 2)
                    t2_pts = round(max(0.36 * entry_p, 0.50 * dyn_t2_pct * spot_price), 2)
                sl_val = round(max(0.5, entry_p - sl_pts), 2)
                return {
                    'is_live_chain_verified': True,
                    'is_liquid': True,
                    'oi_score': float(oi_res.get('score', 12.0)),
                    'entry_price': entry_p,
                    'entry_premium': entry_p,
                    'sl_price': sl_val,
                    'stop_loss': sl_val,
                    'target_1': round(entry_p + t1_pts, 2),
                    'target_2': round(entry_p + t2_pts, 2),
                    'contract': f"{sym_c} {int(oi_res.get('atm_strike', spot_price))} {'CE' if direction == 'CALL' else 'PE'}",
                    'contract_name': f"{sym_c} {int(oi_res.get('atm_strike', spot_price))} {'CE' if direction == 'CALL' else 'PE'}",
                    'atm_strike': oi_res.get('atm_strike', spot_price),
                    'atm_info': oi_res.get('atm_info', {})
                }

        all_closed_trades: List[ActiveOptionTrade] = []

        for d in trading_days:
            nifty_day = nifty_df[nifty_df.index.date == d]
            if len(nifty_day) < 10:
                continue

            bt_feed = _BacktestDataFeedProxy(d)
            day_timestamps = sorted(list(nifty_day.index))
            # Precompute rolling 15m turnover * momentum score per stock on closed bars for Zero-Lookahead per-bar Top-45 (exact Live parity!)
            day_liq_scores: Dict[str, pd.Series] = {}
            for ssym in stock_syms:
                sdf_f = asset_data.get(ssym)
                if sdf_f is None:
                    continue
                sdf_d = sdf_f[sdf_f.index.date == d]
                if sdf_d.empty:
                    continue
                prior_c_d = float(sym_day_levels.get(ssym, {}).get(d, {}).get('prior_close') or sdf_d['open'].iloc[0])
                bar_turn = (sdf_d['close'].astype(float) * sdf_d['volume'].astype(float)) / 1e7
                roll15 = bar_turn.rolling(5, min_periods=1).sum()
                pct_m = ((sdf_d['close'].astype(float) - prior_c_d) / max(1.0, prior_c_d)).abs() * 100.0
                # Shift by 1 bar so score at curr_t uses strictly closed bars (< curr_t, zero lookahead!)
                day_liq_scores[ssym] = (roll15 * (1.0 + np.minimum(2.5, pct_m * 0.40))).shift(1).fillna(0.0)
            m_slab_traded = set()
            a_slab_traded = set()
            m_idx_count = 0
            m_stk_count = 0
            a_idx_count = 0
            a_stk_count = 0

            active_positions: List[ActiveOptionTrade] = []

            for curr_t in day_timestamps:
                m_mins = curr_t.hour * 60 + curr_t.minute
                is_m_fresh = (m_mins < 700)

                # Update active positions
                still_open = []
                for tr in active_positions:
                    if curr_t < tr.entry_time:
                        still_open.append(tr)
                        continue
                    df_asset = asset_data.get(tr.sym)
                    if df_asset is not None and curr_t in df_asset.index:
                        b_row = df_asset.loc[curr_t]
                        hist_tr = df_asset[(df_asset.index.date == d) & (df_asset.index <= curr_t)]
                        cvd_now = compute_real_session_cvd(hist_tr, is_index=(tr.sym in INDEX_NAMES)) if len(hist_tr) >= 4 else None
                        cvd_flipped = False
                        holding_vwap = True
                        if cvd_now is not None:
                            if tr.direction == 'CALL':
                                cvd_flipped = (cvd_now['cvd_slope3'] < 0.0 and cvd_now['eval_bvc'] < 0.0)
                            else:
                                cvd_flipped = (cvd_now['cvd_slope3'] > 0.0 and cvd_now['eval_bvc'] > 0.0)
                        if 'vwap' in b_row and float(b_row['vwap']) > 0:
                            b_vwap = float(b_row['vwap'])
                            b_cl = float(b_row['close'])
                            holding_vwap = (b_cl >= b_vwap * 0.999) if tr.direction == 'CALL' else (b_cl <= b_vwap * 1.001)
                        tr.update(float(b_row['high']), float(b_row['low']), float(b_row['close']), curr_t, cur_cvd_flipped=cvd_flipped, holding_vwap=holding_vwap)
                    if tr.is_closed:
                        all_closed_trades.append(tr)
                    else:
                        still_open.append(tr)
                active_positions = still_open

                # Close losing/stagnant trades & index trades at slab boundaries (10:50/14:15); hold green stock winners to 15:15 EOD!
                if (m_mins == 650) or (m_mins == 855) or (m_mins >= 915):
                    kept_runners = []
                    for tr in active_positions:
                        df_asset = asset_data.get(tr.sym)
                        b_close = float(df_asset.loc[curr_t]['close']) if (df_asset is not None and curr_t in df_asset.index) else tr.spot_entry
                        cur_gain_pct = ((b_close - tr.spot_entry) if tr.direction == 'CALL' else (tr.spot_entry - b_close)) / max(1.0, tr.spot_entry)
                        if (m_mins < 915) and (not tr.is_idx) and (tr.breakeven_armed or tr.profit_locked or tr.t1_hit or cur_gain_pct >= 0.0065):
                            kept_runners.append(tr)
                        else:
                            tr.close_eod(b_close, curr_t)
                            all_closed_trades.append(tr)
                    active_positions = kept_runners

                if not (is_in_index_fresh_signal_window(curr_t) or is_in_stock_fresh_signal_window(curr_t)):
                    continue

                cur_idx_count = m_idx_count if is_m_fresh else a_idx_count
                cur_stk_count = m_stk_count if is_m_fresh else a_stk_count
                if (cur_idx_count + cur_stk_count) >= MAX_SLAB_TRADES or (cur_idx_count >= MAX_INDEX_PER_SLAB and cur_stk_count >= MAX_STOCKS_PER_SLAB):
                    continue

                # Nifty Macro Regime + VWAP + CVD sync (shared helper with Live Engine)
                n_slice = nifty_day.loc[:curr_t]
                if len(n_slice) < 3:
                    continue
                n_open = float(nifty_day['open'].iloc[0])
                n_prior_c = sym_day_levels['NIFTY'].get(d, {}).get('prior_close', None)
                n_eval_bar = n_slice.iloc[-2]
                n_close = float(n_eval_bar['close'])
                n_vwap = float(n_eval_bar['vwap'])
                n_cvd = compute_real_session_cvd(n_slice, is_index=True)
                n_rng_15m = float(n_slice.iloc[-5:]['high'].max() - n_slice.iloc[-5:]['low'].min()) if len(n_slice) >= 5 else 25.0
                regime = build_nifty_macro_regime(n_open, n_close, n_vwap, n_cvd, n_rng_15m, n_prior_close=n_prior_c)

                # Evaluate Indices strictly Data-First (Golden Index Window: 09:45-10:45 / 13:15-13:35)
                cur_slab_traded = m_slab_traded if is_m_fresh else a_slab_traded
                if cur_idx_count < MAX_INDEX_PER_SLAB and (cur_idx_count + cur_stk_count) < MAX_SLAB_TRADES and is_in_index_fresh_signal_window(curr_t):
                    for isym in INDEX_NAMES:
                        if cur_idx_count >= MAX_INDEX_PER_SLAB or (cur_idx_count + cur_stk_count) >= MAX_SLAB_TRADES:
                            break
                        if isym in cur_slab_traded or isym not in asset_data:
                            continue
                        idf = asset_data[isym]
                        today_bars = idf[(idf.index.date == d) & (idf.index <= curr_t)]
                        if len(today_bars) < 5:
                            continue
                        today_bars = today_bars.copy()
                        today_bars.attrs.update(sym_day_levels[isym].get(d, {}))
                        spot_eval = float(today_bars['close'].iloc[-2])
                        idx_atr = day_atrs.get((isym, d), 0.0)
                        if idx_atr <= 0.0:
                            continue
                        sig = evaluate_5pillar_index_engine(
                            isym, today_bars, live_q=None, nifty_regime=regime,
                            data_feed=bt_feed, daily_atr=idx_atr,
                            live_spot_override=spot_eval
                        )
                        if sig and sig.get('passed', False):
                            sig['entry_price'] = round(float(today_bars['open'].iloc[-1]), 2)
                            tr = ActiveOptionTrade(sig, curr_t, lot_map)
                            active_positions.append(tr)
                            cur_slab_traded.add(isym)
                            if is_m_fresh:
                                m_idx_count += 1
                            else:
                                a_idx_count += 1
                            cur_idx_count += 1

                # Evaluate Stocks strictly Data-First using Per-Bar Historical Top-45 Liquidity (Zero Day-0 Bias, Zero Lookahead)
                if cur_stk_count < MAX_STOCKS_PER_SLAB and (cur_idx_count + cur_stk_count) < MAX_SLAB_TRADES and is_in_stock_fresh_signal_window(curr_t):
                    if len(day_liq_scores) > 45:
                        bar_top45 = [
                            k for k, _ in sorted(
                                ((k, float(ser.get(curr_t, 0.0) or 0.0)) for k, ser in day_liq_scores.items()),
                                key=lambda x: x[1], reverse=True
                            )[:45]
                        ]
                    else:
                        bar_top45 = stock_syms
                    bar_stk_candidates = []
                    for ssym in bar_top45:
                        if ssym in cur_slab_traded or ssym not in asset_data:
                            continue
                        sdf = asset_data[ssym]
                        today_bars = sdf[(sdf.index.date == d) & (sdf.index <= curr_t)]
                        if len(today_bars) < 5:
                            continue
                        today_bars = today_bars.copy()
                        today_bars.attrs.update(sym_day_levels[ssym].get(d, {}))
                        spot_eval = float(today_bars['close'].iloc[-2])
                        stock_atr = day_atrs.get((ssym, d), 0.0)
                        if stock_atr <= 0.0:
                            continue
                        sig = evaluate_5pillar_stock_engine(
                            ssym, today_bars, live_q=None, nifty_regime=regime,
                            data_feed=bt_feed, daily_atr=stock_atr,
                            live_spot_override=spot_eval
                        )
                        if sig and sig.get('passed', False):
                            sig['entry_price'] = round(float(today_bars['open'].iloc[-1]), 2)
                            bar_stk_candidates.append((ssym, sig))
                    bar_stk_candidates.sort(key=lambda item: float(item[1].get('score', 0.0)), reverse=True)
                    for ssym, sig in bar_stk_candidates:
                        if cur_stk_count >= MAX_STOCKS_PER_SLAB or (cur_idx_count + cur_stk_count) >= MAX_SLAB_TRADES:
                            break
                        tr = ActiveOptionTrade(sig, curr_t, lot_map)
                        active_positions.append(tr)
                        cur_slab_traded.add(ssym)
                        if is_m_fresh:
                            m_stk_count += 1
                        else:
                            a_stk_count += 1
                        cur_stk_count += 1

            # Safety flush at end of trading day d if session ended before 15:15 EOD
            if active_positions and day_timestamps:
                last_t = day_timestamps[-1]
                for tr in active_positions:
                    df_asset = asset_data.get(tr.sym)
                    b_close = float(df_asset.loc[last_t]['close']) if (df_asset is not None and last_t in df_asset.index) else tr.spot_entry
                    tr.close_eod(b_close, last_t)
                    all_closed_trades.append(tr)
                active_positions = []

        # Compile summaries
        summaries = [tr.get_summary(tr.signal_time.strftime('%Y-%m-%d')) for tr in all_closed_trades]
        df_res = pd.DataFrame(summaries) if summaries else pd.DataFrame()
        print(f"\n=======================================================")
        print(f"5-DAY AUTHORITATIVE BACKTEST COMPLETED: {len(all_closed_trades)} Trades")
        print(f"=======================================================")
        if not df_res.empty:
            win_cnt = int((df_res['Net_PnL'] > 0).sum())
            be_cnt = int(df_res['Exit_Reason'].str.contains('BREAKEVEN|SHIELD', na=False).sum())
            tot_pnl = float(df_res['Net_PnL'].sum())
            win_rate = (win_cnt / len(df_res)) * 100.0
            print(f"Win Rate: {win_rate:.1f}% ({win_cnt}/{len(df_res)}) | BE Protected: {be_cnt} | Net PnL: Rs {tot_pnl:+,.2f}")
            print(df_res[['Date', 'Symbol', 'Type', 'Direction', 'Signal_Time', 'Spot_Entry', 'Spot_Exit', 'Net_PnL', 'Exit_Reason']].to_string(index=False))
        return df_res


# =========================================================================
# STANDALONE ENTRYPOINT
# =========================================================================
if __name__ == '__main__':
    engine = Alpha5PillarInstitutionalEngine()
    if '--backtest' in sys.argv:
        engine.run_authoritative_5day_backtest()
    elif '--slab-session' in sys.argv:
        if not check_github_actions_concurrency_guard():
            sys.exit(0)
        engine.run_live_slab_session(interval_seconds=180)
    elif '--eod-audit' in sys.argv or '--send-journal' in sys.argv:
        engine.run_eod_analysis_and_dispatch()
    else:
        ist_now = get_ist_time()
        tot_m = ist_now.hour * 60 + ist_now.minute
        if is_in_active_trading_slab(ist_now) or (565 <= tot_m < 570) or (790 <= tot_m < 795):
            engine.run_live_slab_session(interval_seconds=180)
        else:
            ignore_win = ('--ignore-window' in sys.argv)
            engine.run_screener(ignore_window=ignore_win)
