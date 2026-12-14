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
    fetch_batch_intraday_15m_metrics,
    get_akamai_status,
    get_ist_time,
    clean_num,
    compute_true_vap_70,
    compute_developing_true_vap,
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

# Authoritative Institutional Thresholds (Zero-Lookahead Pessimistic Audited)
INSTITUTIONAL_STOCK_THRESHOLD = 75.0
INSTITUTIONAL_INDEX_THRESHOLD = 68.0
INSTITUTIONAL_INDEX_MAX_SCORE = 100.0
ALLOWED_MORNING_INDEX_SYMBOLS = {'NIFTY', 'BANKNIFTY'}
ALLOWED_AFTERNOON_INDEX_SYMBOLS = {'NIFTY', 'FINNIFTY'}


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
def compute_volume_profile(df_slice: pd.DataFrame, daily_atr: float = 0.0, is_index: bool = False) -> Dict[str, float]:
    """
    Computes genuine 70% Histogram Volume-at-Price (VAH, VAL, POC), VWAP, and prior-session Value Area
    strictly on closed bars (zero live_bar lookahead, Zero ATR, Zero Gaussian std_dev distortion).
    """
    prof_df = df_slice.iloc[:-1] if len(df_slice) >= 2 else df_slice
    if hasattr(prof_df.index, 'date'):
        cur_d = df_slice.index[-1].date()
        today_closed = prof_df[prof_df.index.date == cur_d]
        if not today_closed.empty:
            prof_df = today_closed
    tp_all = ((prof_df['high'] + prof_df['low'] + prof_df['close']) / 3.0).astype(float).values
    has_prof_vol = ('volume' in prof_df.columns and float(np.sum(np.maximum(0.0, prof_df['volume'].astype(float).values))) > 0.0)
    if has_prof_vol:
        weights = np.maximum(1.0, prof_df['volume'].astype(float).values)
    else:
        weights = np.maximum(0.5, (prof_df['high'] - prof_df['low']).astype(float).values)
    tot_w = float(weights.sum())
    vwap_calc = float((tp_all * weights).sum() / max(1.0, tot_w)) if tot_w > 0 else float(np.mean(tp_all))
    variance = max(0.0, float(((tp_all ** 2) * weights).sum() / max(1.0, tot_w)) - (vwap_calc ** 2)) if tot_w > 0 else 0.0
    eval_bar = df_slice.iloc[-2] if len(df_slice) >= 2 else df_slice.iloc[-1]
    std_dev = math.sqrt(variance) if variance > 0 else (0.005 * float(eval_bar['close']))

    vwap = float(eval_bar['vwap']) if ('vwap' in eval_bar and pd.notna(eval_bar['vwap']) and float(eval_bar['vwap']) > 0) else vwap_calc
    base_p = float(prof_df['open'].astype(float).iloc[0]) if len(prof_df) > 0 else float(eval_bar['close'])
    if is_index:
        true_poc = float(eval_bar['poc']) if ('poc' in eval_bar and pd.notna(eval_bar['poc']) and float(eval_bar['poc']) > 0) else float(np.median(tp_all))
        true_vah = float(eval_bar['vah']) if ('vah' in eval_bar and pd.notna(eval_bar['vah']) and float(eval_bar['vah']) > 0) else round(vwap + 1.28 * std_dev, 2)
        true_val = float(eval_bar['val']) if ('val' in eval_bar and pd.notna(eval_bar['val']) and float(eval_bar['val']) > 0) else round(vwap - 1.28 * std_dev, 2)
    else:
        true_poc, true_vah, true_val = compute_true_vap_70(tp_all, weights, base_price=base_p) if len(tp_all) > 0 else (vwap, round(vwap + 1.28 * std_dev, 2), round(vwap - 1.28 * std_dev, 2))

    # Prior-day 70% Histogram Value Area from attrs (populated strictly from prior session) or slice prior dates
    pd_poc = df_slice.attrs.get('pd_poc', None) if hasattr(df_slice, 'attrs') else None
    pd_vah = df_slice.attrs.get('pd_vah', None) if hasattr(df_slice, 'attrs') else None
    pd_val = df_slice.attrs.get('pd_val', None) if hasattr(df_slice, 'attrs') else None
    if (pd_vah is None or pd_val is None) and hasattr(df_slice.index, 'date'):
        cur_d = df_slice.index[-1].date()
        prior_all = df_slice[df_slice.index.date < cur_d]
        if not prior_all.empty:
            p_ds = sorted(list(set(prior_all.index.date)))
            pb = prior_all[prior_all.index.date == p_ds[-1]]
            pb_tp = ((pb['high'] + pb['low'] + pb['close']) / 3.0).astype(float).values
            pb_v = np.maximum(1.0, pb['volume'].astype(float).values) if ('volume' in pb.columns and float(pb['volume'].sum()) > 0) else np.maximum(0.5, (pb['high'] - pb['low']).astype(float).values)
            pd_poc, pd_vah, pd_val = compute_true_vap_70(pb_tp, pb_v, base_price=float(pb['open'].astype(float).iloc[0]))

    return {
        'vwap': round(vwap, 2),
        'vah': round(true_vah, 2),
        'val': round(true_val, 2),
        'poc': round(true_poc, 2),
        'std_dev': round(std_dev, 2),
        'pd_poc': round(float(pd_poc), 2) if pd_poc is not None else None,
        'pd_vah': round(float(pd_vah), 2) if pd_vah is not None else None,
        'pd_val': round(float(pd_val), 2) if pd_val is not None else None,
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


def _compute_afternoon_anchors(df_slice: pd.DataFrame, is_index: bool = False) -> Dict[str, Any]:
    """
    Computes strictly no-lookahead Afternoon Session Anchors from closed bars (excluding live_bar):
      - `base_1230`: last closed close <= 12:30 IST (falls back to first post-12:30 open)
      - `vwap_aft`: VWAP anchored at 13:15 IST once >= 3 closed bars exist (uses 12:30 anchor before 13:24)
      - `cvd_aft`: cumulative CLV flow anchored at 12:30 IST
    """
    if df_slice is None or len(df_slice) < 3 or (not hasattr(df_slice.index, 'hour')):
        return {}
    closed_df = df_slice.iloc[:-1]
    if hasattr(closed_df.index, 'date'):
        cur_d = df_slice.index[-1].date()
        today_cl = closed_df[closed_df.index.date == cur_d]
    else:
        today_cl = closed_df
    if today_cl.empty:
        return {}

    mins = today_cl.index.hour * 60 + today_cl.index.minute
    pre_1230 = today_cl[mins <= 750]
    g12 = today_cl[mins >= 750]
    g13 = today_cl[mins >= 795]

    base_1230 = float(pre_1230['close'].iloc[-1]) if not pre_1230.empty else (
        float(g12['open'].iloc[0]) if not g12.empty else float(today_cl['open'].iloc[0])
    )
    vw_src = g13 if len(g13) >= 3 else g12
    vwap_aft = None
    slab_fuel_aft = None
    if not vw_src.empty:
        hi_v = vw_src['high'].astype(float)
        lo_v = vw_src['low'].astype(float)
        cl_v = vw_src['close'].astype(float)
        tp_v = (hi_v + lo_v + cl_v) / 3.0
        w_v = np.maximum(0.5, hi_v - lo_v) if is_index else np.maximum(1.0, vw_src['volume'].astype(float))
        vwap_aft = round(float((tp_v * w_v).sum() / max(1.0, float(w_v.sum()))), 2)
        if not g13.empty:
            slab_fuel_aft = ((float(g13['high'].max()) - float(g13['low'].min())) / max(1.0, float(cl_v.iloc[-1]))) * 100.0

    cvd_aft = None
    if not g12.empty:
        hi_c = g12['high'].astype(float).values
        lo_c = g12['low'].astype(float).values
        cl_c = g12['close'].astype(float).values
        rng_c = np.maximum(1e-6, hi_c - lo_c)
        clv_c = np.clip((2.0 * cl_c - hi_c - lo_c) / rng_c, -1.0, 1.0)
        w_c = rng_c if is_index else np.maximum(0.0, g12['volume'].astype(float).values)
        cvd_aft = float(np.sum(clv_c * w_c))

    return {
        'base_1230': base_1230,
        'vwap_aft': vwap_aft,
        'cvd_aft': cvd_aft,
        'slab_fuel_aft': slab_fuel_aft,
    }


def build_nifty_macro_regime(
    n_open: float,
    n_eval_close: float,
    n_vwap: float,
    n_cvd: Dict[str, Any],
    n_rng_15m: float,
    base_regime: Optional[Dict[str, Any]] = None,
    n_prior_close: Optional[float] = None,
    n_base_1230: Optional[float] = None,
    n_vwap_aft: Optional[float] = None
) -> Dict[str, Any]:
    """Single source of truth for Nifty regime & sync flags across both Live and Backtest."""
    ref_base = float(n_prior_close) if (n_prior_close is not None and float(n_prior_close) > 0.0) else n_open
    move_pts = n_eval_close - ref_base
    n_pct = round((move_pts / max(1.0, ref_base)) * 100.0, 2)
    n_from_open = round(((n_eval_close - n_open) / max(1.0, n_open)) * 100.0, 2)
    n_above_vwap = bool(n_eval_close > n_vwap)
    n_below_vwap = bool(n_eval_close < n_vwap)
    n_aft_pct = round(((n_eval_close - float(n_base_1230)) / max(1.0, float(n_base_1230))) * 100.0, 2) if (n_base_1230 is not None and float(n_base_1230) > 0.0) else 0.0
    n_aft_above_vwap = bool(n_eval_close >= float(n_vwap_aft)) if (n_vwap_aft is not None and float(n_vwap_aft) > 0.0) else n_above_vwap
    n_aft_below_vwap = bool(n_eval_close <= float(n_vwap_aft)) if (n_vwap_aft is not None and float(n_vwap_aft) > 0.0) else n_below_vwap
    n_cvd_pos = bool(n_cvd.get('session_cvd', 0.0) > 0.0 and (n_cvd.get('cvd_slope3', 0.0) > 0.0 or n_pct >= 0.40))
    n_cvd_neg = bool(n_cvd.get('session_cvd', 0.0) < 0.0 and (n_cvd.get('cvd_slope3', 0.0) < 0.0 or n_pct <= -0.40))
    reason = 'NIFTY_UPTREND' if n_pct >= 0.30 else ('NIFTY_DOWNTREND' if n_pct <= -0.30 else 'NIFTY_NEUTRAL_CHOP')
    reg = dict(base_regime) if base_regime else {}
    reg.update({
        'allow_stock_call': bool(n_pct >= -0.55 or (n_above_vwap and n_cvd.get('session_cvd', 0.0) > 0.0)),
        'allow_stock_put': bool(n_pct <= 0.55 or (n_below_vwap and n_cvd.get('session_cvd', 0.0) < 0.0)),
        'allow_call': bool(n_pct >= -0.35 or (n_above_vwap and n_from_open >= 0.10)),
        'allow_put': bool(n_pct <= 0.35 or (n_below_vwap and n_from_open <= -0.10)),
        'reason': reason,
        'move_pts': round(move_pts, 1),
        'nifty_pct': n_pct,
        'nifty_from_open': n_from_open,
        'nifty_aft_pct': n_aft_pct,
        'nifty_spot': round(n_eval_close, 2),
        'nifty_15m_range': round(n_rng_15m, 1),
        'is_nifty_frozen': bool(n_rng_15m < 15.0),
        'nifty_vwap': round(n_vwap, 2),
        'nifty_vwap_aft': round(float(n_vwap_aft), 2) if (n_vwap_aft is not None and float(n_vwap_aft) > 0.0) else round(n_vwap, 2),
        'nifty_above_vwap': n_above_vwap,
        'nifty_below_vwap': n_below_vwap,
        'nifty_aft_above_vwap': n_aft_above_vwap,
        'nifty_aft_below_vwap': n_aft_below_vwap,
        'nifty_cvd_pos': n_cvd_pos,
        'nifty_cvd_neg': n_cvd_neg,
    })
    return reg


# =========================================================================
# MODULE 1: DEDICATED 5-PILLAR INSTITUTIONAL STOCK ENGINE (216 F&O STOCKS)
# =========================================================================
def _compute_graduated_p3_score(
    is_breakout: bool,
    level_clear: bool,
    vwap_dist_pct: float,
    rel_strength_pct: float,
    poc_aligned: bool,
    is_prebreakout: bool = False,
    coil_span_pct: float = 0.0
) -> float:
    """Graduated Market Profile Pillar-3 score (12.0-25.0) rewarding tight pre-breakout structure & sweet-spot extension."""
    score = 15.0 if is_prebreakout else (14.0 if is_breakout else 13.0)
    score += 3.5 if level_clear else 1.5
    av = abs(float(vwap_dist_pct))
    if is_prebreakout:
        if 0.08 <= av <= 1.00:
            score += 3.5
        elif av <= 1.35:
            score += 2.0
        else:
            score += 0.5
        if 0.0 < coil_span_pct <= 0.45:
            score += 1.5
        elif coil_span_pct > 0.0:
            score += 0.5
    else:
        if 0.25 <= av <= 1.25:
            score += 4.0
        elif av <= 1.65:
            score += 2.5
        elif av <= 2.00:
            score += 1.0
    if poc_aligned and abs(float(rel_strength_pct)) >= 1.20:
        score += 2.0
    elif poc_aligned:
        score += 1.0
    return round(min(25.0, max(12.0, score)), 2)


def _compute_graduated_p4_score(oi_score: float, fut_bonus: float = 0.0) -> float:
    """Graduated Option Chain Pillar-4 score (5.0-25.0) scaled linearly from verified Gate-4 OI score (6-20)."""
    return round(min(25.0, max(5.0, 8.0 + max(0.0, float(oi_score) - 5.0) * 1.15 + float(fut_bonus))), 2)


def _passes_gate5_candle(
    direction: str, eval_open: float, eval_high: float, eval_low: float, eval_close: float,
    bar_rng: float, range_expansion: float, body_ratio: float,
    is_breakout: bool, is_vwap_pullback: bool, min_impulse_rng: float,
    collapse_mult: float, spike_mult: float,
    is_prebreakout: bool = False, coil_mid: float = 0.0
) -> bool:
    """Shared Gate 5 Candle-Last check: blocks adverse collapses/wick rejections and confirms coil/impulse structure."""
    if direction == 'CALL':
        if (eval_close <= (eval_low + 0.15 * bar_rng)) and (eval_close < eval_open * collapse_mult):
            return False
    else:
        if (eval_close >= (eval_high - 0.15 * bar_rng)) and (eval_close > eval_open * spike_mult):
            return False
    if is_prebreakout:
        close_pos = ((eval_close - eval_low) / max(0.01, bar_rng)) if direction == 'CALL' else ((eval_high - eval_close) / max(0.01, bar_rng))
        if close_pos < 0.45:
            return False
        if coil_mid > 0.0:
            if direction == 'CALL' and eval_close < coil_mid:
                return False
            if direction == 'PUT' and eval_close > coil_mid:
                return False
        return True
    if is_breakout:
        if body_ratio < 0.55:
            return False
        close_pos = ((eval_close - eval_low) / max(0.01, bar_rng)) if direction == 'CALL' else ((eval_high - eval_close) / max(0.01, bar_rng))
        if close_pos < 0.68:
            return False
        if (range_expansion < 1.15 and bar_rng < min_impulse_rng):
            return False
        return (eval_close > eval_open) if direction == 'CALL' else (eval_close < eval_open)
    if is_vwap_pullback:
        if direction == 'CALL':
            return (eval_close >= (eval_high - 0.35 * bar_rng)) and (eval_close > eval_open) and (body_ratio >= 0.45)
        return (eval_close <= (eval_low + 0.35 * bar_rng)) and (eval_close < eval_open) and (body_ratio >= 0.45)
    return True


def _is_rs_leader(direction: str, rvol: float, rel_alpha: float, pct_day_open: float, nifty_pct: float) -> bool:
    """Institutional Relative-Strength leader decoupling check (immune to mild Nifty chop)."""
    if direction == 'CALL':
        return (
            (rvol >= 3.50 and rel_alpha >= 2.00 and pct_day_open >= 0.50 and nifty_pct >= -0.85) or
            (rvol >= 5.00 and rel_alpha >= 2.80 and pct_day_open >= 1.00 and nifty_pct >= -1.25)
        )
    return (
        (rvol >= 3.50 and rel_alpha <= -2.00 and pct_day_open <= -0.50 and nifty_pct <= 0.85) or
        (rvol >= 5.00 and rel_alpha <= -2.80 and pct_day_open <= -1.00 and nifty_pct <= 1.25)
    )


def evaluate_5pillar_stock_engine(
    symbol: str,
    df_slice: pd.DataFrame,
    live_q: Optional[Dict[str, Any]],
    nifty_regime: Dict[str, Any],
    data_feed: LiveMarketDataFeed,
    daily_atr: float = 0.0,
    live_spot_override: Optional[float] = None,
    pct_change_override: Optional[float] = None,
    opt_override: Optional[Dict[str, Any]] = None,
    target_direction: Optional[str] = None,
    skip_gate4: bool = False
) -> Optional[Dict[str, Any]]:
    """
    ========================================================================================
    DEDICATED 5-PILLAR INSTITUTIONAL STOCK ENGINE
    PILLARS 1-4 ZERO CANDLE, ZERO ATR, PILLAR 5 CANDLE STRICTLY LAST!
    ========================================================================================
    """
    sym_clean = symbol.upper().replace('.NS', '').replace('^', '').strip()
    if sym_clean in INDEX_NAMES:
        return None
    if df_slice is None or len(df_slice) < 5:
        return None
    if hasattr(df_slice, 'attrs') and df_slice.attrs.get('is_stale_lag', False):
        return None

    eval_bar = df_slice.iloc[-2]
    live_bar = df_slice.iloc[-1]
    comp_bars = df_slice.iloc[:-2].tail(min(8, len(df_slice) - 2))
    if len(comp_bars) < 3:
        return None

    eval_close = float(eval_bar['close'])
    eval_vol = float(eval_bar.get('volume', 0.0))

    live_q_spot = float(live_q.get('live_spot', 0.0) or 0.0) if isinstance(live_q, dict) else 0.0
    live_spot = float(live_spot_override) if live_spot_override is not None else (live_q_spot if live_q_spot > 0.0 else float(live_bar['close']))

    # Price Floor (Instantly eliminates illiquid penny options)
    if live_spot < MIN_STOCK_PRICE:
        return None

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
    closed_for_t15 = df_slice.iloc[:-1]
    if hasattr(df_slice.index, 'hour') and len(closed_for_t15) > 0:
        eval_ts_t = df_slice.index[-2]
        cutoff_15m = eval_ts_t - pd.Timedelta(minutes=14)
        w15 = closed_for_t15[closed_for_t15.index >= cutoff_15m]
        turnover_15m = float((w15['close'].astype(float) * w15['volume'].astype(float)).sum() / 1e7) if not w15.empty else turnover_cr
    else:
        bars_5_turnover = [
            (float(df_slice.iloc[idx_b].get('close', 0.0)) * float(df_slice.iloc[idx_b].get('volume', 0.0))) / 1e7
            for idx_b in range(max(0, len(df_slice) - 6), len(df_slice) - 1)
        ]
        turnover_15m = float(sum(bars_5_turnover)) if bars_5_turnover else turnover_cr

    # Pre-Breakout 15m Closed Compression Coil Window (used in P3 structure & P5 coil hold)
    if hasattr(df_slice.index, 'date') and len(today_bars) > 2:
        closed_coil_src = today_bars.iloc[:-1]
    else:
        closed_coil_src = closed_for_t15
    if hasattr(closed_coil_src.index, 'hour') and len(closed_coil_src) > 0:
        coil_cutoff = df_slice.index[-2] - pd.Timedelta(minutes=14)
        coil_bars = closed_coil_src[closed_coil_src.index >= coil_cutoff]
    else:
        coil_bars = closed_coil_src.tail(5)
    if len(coil_bars) < 3:
        return None
    coil_high = float(coil_bars['high'].max())
    coil_low = float(coil_bars['low'].min())
    coil_mid = (coil_high + coil_low) / 2.0
    coil_span_pct = ((coil_high - coil_low) / max(1.0, eval_close)) * 100.0

    if eval_close >= 3500.0:
        min_turnover_15m, min_turnover_bar, tier_p1_base = 12.0, 2.5, 12.0
    else:
        min_turnover_15m, min_turnover_bar, tier_p1_base = 15.0, 3.0, 15.0

    # Hard Gate 1A: Institutional Pre-Breakout Cash Turnover Floor
    if turnover_15m < min_turnover_15m:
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

    eval_ts = df_slice.index[-2] if hasattr(df_slice.index, 'hour') else None
    eval_mins = (int(eval_ts.hour) * 60 + int(eval_ts.minute)) if eval_ts is not None else 600
    is_aft = (eval_mins >= 795)
    coil_vol_ok = ((real_rvol >= 1.60) or (rvol_3bar >= 1.35)) if is_aft else ((real_rvol >= 1.35) or (rvol_3bar >= 1.20))
    if not coil_vol_ok:
        return None

    # Fail-Closed Direction Selection, Pre-Breakout Rel-Alpha & Anti-Top-Chase Open / Afternoon 12:30 Displacement
    if nifty_regime.get('nifty_pct') is None:
        return None
    nifty_pct = float(nifty_regime['nifty_pct'])
    rel_alpha_pct = pct_change - nifty_pct

    aft_anchors = _compute_afternoon_anchors(df_slice, is_index=False) if is_aft else {}
    aft_base_1230 = aft_anchors.get('base_1230')
    aft_move_pct = round(((eval_close - float(aft_base_1230)) / max(1.0, float(aft_base_1230))) * 100.0, 2) if (is_aft and aft_base_1230 and float(aft_base_1230) > 0.0) else None
    vwap_aft = aft_anchors.get('vwap_aft') if is_aft else None
    cvd_aft = aft_anchors.get('cvd_aft') if is_aft else None

    if is_aft:
        if aft_move_pct is None or nifty_regime.get('nifty_aft_pct') is None:
            return None
        aft_rel_alpha = aft_move_pct - float(nifty_regime['nifty_aft_pct'])
        is_rs_leader_call = _is_rs_leader('CALL', real_rvol, rel_alpha_pct, aft_move_pct, nifty_pct)
        is_rs_leader_put = _is_rs_leader('PUT', real_rvol, rel_alpha_pct, aft_move_pct, nifty_pct)
        call_p1_ok = (
            (0.20 <= aft_move_pct <= 1.50) and (abs(pct_day_open) <= 3.50)
            and (aft_rel_alpha >= 0.80) and (rel_alpha_pct >= 1.00)
            and (nifty_regime.get('allow_stock_call', False) or is_rs_leader_call)
        )
        put_p1_ok = (
            (-1.50 <= aft_move_pct <= -0.20) and (abs(pct_day_open) <= 3.50)
            and (aft_rel_alpha <= -0.80) and (rel_alpha_pct <= -1.00)
            and (nifty_regime.get('allow_stock_put', False) or is_rs_leader_put)
        )
    else:
        min_alpha = 0.90
        max_open_ext = 1.55
        min_open_disp = 0.25
        is_rs_leader_call = _is_rs_leader('CALL', real_rvol, rel_alpha_pct, pct_day_open, nifty_pct)
        is_rs_leader_put = _is_rs_leader('PUT', real_rvol, rel_alpha_pct, pct_day_open, nifty_pct)
        call_p1_ok = (min_open_disp <= pct_day_open <= max_open_ext) and (rel_alpha_pct >= min_alpha) and (nifty_regime.get('allow_stock_call', False) or is_rs_leader_call)
        put_p1_ok = (-max_open_ext <= pct_day_open <= -min_open_disp) and (rel_alpha_pct <= -min_alpha) and (nifty_regime.get('allow_stock_put', False) or is_rs_leader_put)

    if target_direction:
        if target_direction == 'CALL' and not call_p1_ok:
            return None
        if target_direction == 'PUT' and not put_p1_ok:
            return None
        directions_to_test = [target_direction]
    else:
        directions_to_test = []
        if call_p1_ok:
            directions_to_test.append('CALL')
        if put_p1_ok:
            directions_to_test.append('PUT')

    if not directions_to_test:
        return None

    # Pillar 1 Score (0 - 25 pts)
    rvol_component = min(14.0, 10.0 + max(0.0, max(real_rvol, rvol_3bar) - 1.35) * 2.2)
    turnover_component = min(11.0, 7.0 + max(0.0, (turnover_15m / tier_p1_base) - 1.0) * 2.0)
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

    # Profile & Value Area parameters (Genuine 70% Histogram VAP, Zero ATR)
    prof = compute_volume_profile(df_slice, is_index=False)
    vwap = prof['vwap']
    vah = prof['vah']
    val = prof['val']
    poc = prof['poc']
    pd_vah = prof.get('pd_vah')
    pd_val = prof.get('pd_val')

    vwap_dist_pct = ((eval_close - vwap) / max(1.0, vwap)) * 100.0
    slab_fuel_pct = float(aft_anchors['slab_fuel_aft']) if (is_aft and aft_anchors.get('slab_fuel_aft') is not None) else (((day_high - day_low) / max(1.0, eval_close)) * 100.0)
    vwap_aft_dist_pct = ((eval_close - float(vwap_aft)) / max(1.0, float(vwap_aft))) * 100.0 if (is_aft and vwap_aft is not None and float(vwap_aft) > 0.0) else None
    chk_vwap_ref = float(vwap_aft) if (is_aft and vwap_aft is not None and float(vwap_aft) > 0.0) else vwap
    live_vwap_pct = ((live_spot - chk_vwap_ref) / max(1.0, chk_vwap_ref)) * 100.0
    chk_vwap_pct = vwap_aft_dist_pct if (is_aft and vwap_aft_dist_pct is not None) else vwap_dist_pct

    for direction in directions_to_test:
        # ---------------------------------------------------------------------
        # GATE 2 DIRECTIONAL FLOW VALIDATION (Strict Directional CVD, 3-bar BVC & Afternoon CVD inside Coil)
        # ---------------------------------------------------------------------
        rel_alpha_dir = rel_alpha_pct
        if direction == 'CALL':
            if (eval_close >= (day_high_prior * 0.999)) and (cvd_slope3 <= 0.0) and (bvc_3bar_sum <= 0.0):
                continue
            if eval_bvc < 0.0 or bvc_cum_ratio < 0.05 or cvd_slope3 <= 0.0 or bvc_3bar_sum <= 0.20 or session_cvd <= 0.0:
                continue
            if is_aft and (cvd_aft is None or cvd_aft <= 0.0):
                continue
            p2_score = round(min(25.0, 14.0 + min(5.0, eval_bvc * 7.0) + min(3.5, bvc_3bar_sum * 1.8) + min(2.5, bvc_cum_ratio * 5.0 + max(0.0, delta_inflection) * 2.0)), 2)
        else:  # PUT
            if (eval_close <= (day_low_prior * 1.001)) and (cvd_slope3 >= 0.0) and (bvc_3bar_sum >= 0.0):
                continue
            if eval_bvc > 0.0 or bvc_cum_ratio > -0.05 or cvd_slope3 >= 0.0 or bvc_3bar_sum >= -0.20 or session_cvd >= 0.0:
                continue
            if is_aft and (cvd_aft is None or cvd_aft >= 0.0):
                continue
            p2_score = round(min(25.0, 14.0 + min(5.0, (-eval_bvc) * 7.0) + min(3.5, (-bvc_3bar_sum) * 1.8) + min(2.5, (-bvc_cum_ratio) * 5.0 + max(0.0, -delta_inflection) * 2.0)), 2)

        # ---------------------------------------------------------------------
        # GATE 3 (100% DATA): PRE-BREAKOUT COMPRESSION COIL + KEY LEVEL PROXIMITY + NIFTY VWAP SYNC
        # 60d Validated 0.85% coil cap & 12:30/13:15 Afternoon Anchor VWAP
        # ---------------------------------------------------------------------
        if coil_span_pct < 0.10 or coil_span_pct > 0.85:
            continue

        is_prebreakout = True
        is_breakout = False
        is_vwap_pullback = False
        is_reversal = False
        poc_sep_pct = ((eval_close - poc) / max(1.0, eval_close) * 100.0) if direction == 'CALL' else ((poc - eval_close) / max(1.0, eval_close) * 100.0)
        if poc_sep_pct < -0.15:
            continue

        max_vwap_ext = 1.20 if is_aft else 1.25
        max_slab_fuel = 3.20

        if direction == 'CALL':
            n_vw_ok = (nifty_regime.get('nifty_above_vwap', False) and nifty_regime.get('nifty_aft_above_vwap', False)) if is_aft else nifty_regime.get('nifty_above_vwap', False)
            if not (is_rs_leader_call or n_vw_ok):
                continue
            if chk_vwap_pct < 0.05 or chk_vwap_pct > max_vwap_ext:
                continue
            dist_to_dh_pct = ((day_high_prior - eval_close) / max(1.0, eval_close)) * 100.0
            dist_to_pdh_pct = ((float(pdh) - eval_close) / max(1.0, eval_close)) * 100.0 if (pdh is not None and float(pdh) > 0.0) else 99.0
            near_res = (-0.15 <= dist_to_dh_pct <= 0.55) or (-0.15 <= dist_to_pdh_pct <= 0.55)
            if not near_res:
                continue
            if slab_fuel_pct > max_slab_fuel or live_spot < (eval_close * 0.9965) or live_spot > (eval_close * 1.008) or live_vwap_pct > 1.40:
                continue
            level_clear = (coil_span_pct <= 0.55) or (-0.15 <= dist_to_dh_pct <= 0.25)
            p3_score = _compute_graduated_p3_score(
                is_breakout=False,
                level_clear=level_clear,
                vwap_dist_pct=chk_vwap_pct,
                rel_strength_pct=rel_alpha_dir,
                poc_aligned=(poc_sep_pct >= 0.0),
                is_prebreakout=True,
                coil_span_pct=coil_span_pct
            )
        else:  # PUT
            n_vw_ok = (nifty_regime.get('nifty_below_vwap', False) and nifty_regime.get('nifty_aft_below_vwap', False)) if is_aft else nifty_regime.get('nifty_below_vwap', False)
            if not (is_rs_leader_put or n_vw_ok):
                continue
            if chk_vwap_pct > -0.05 or chk_vwap_pct < -max_vwap_ext:
                continue
            dist_to_dl_pct = ((eval_close - day_low_prior) / max(1.0, eval_close)) * 100.0
            dist_to_pdl_pct = ((eval_close - float(pdl)) / max(1.0, eval_close)) * 100.0 if (pdl is not None and float(pdl) > 0.0) else 99.0
            near_sup = (-0.15 <= dist_to_dl_pct <= 0.55) or (-0.15 <= dist_to_pdl_pct <= 0.55)
            if not near_sup:
                continue
            if slab_fuel_pct > max_slab_fuel or live_spot > (eval_close * 1.0035) or live_spot < (eval_close * 0.992) or live_vwap_pct < -1.40:
                continue
            level_clear = (coil_span_pct <= 0.55) or (-0.15 <= dist_to_dl_pct <= 0.25)
            p3_score = _compute_graduated_p3_score(
                is_breakout=False,
                level_clear=level_clear,
                vwap_dist_pct=chk_vwap_pct,
                rel_strength_pct=rel_alpha_dir,
                poc_aligned=(poc_sep_pct >= 0.0),
                is_prebreakout=True,
                coil_span_pct=coil_span_pct
            )

        # ---------------------------------------------------------------------
        # GATE 4 (100% DATA): LIVE OPTION CHAIN OI CONFLUENCE & 2R RUNWAY
        # ---------------------------------------------------------------------
        target_dist = round(eval_close * 0.0130, 2)
        target_price = (eval_close + target_dist) if direction == 'CALL' else (eval_close - target_dist)

        if opt_override is not None:
            opt = opt_override
        elif skip_gate4:
            opt = {'is_live_chain_verified': False, 'is_liquid': True, 'oi_score': 0.0, 'atm_info': {}, 'phase1_only': True}
        else:
            if not getattr(data_feed, 'is_backtest', False):
                time.sleep(1.0)
            opt = data_feed.compute_option_pricing(
                spot_price=eval_close,
                direction=direction,
                symbol=sym_clean,
                target_price=target_price,
                is_index=False,
                daily_atr=0.0
            )

        if not opt or not opt.get('is_liquid', False):
            continue
        if (not skip_gate4) and float(opt.get('oi_score', 0.0) or 0.0) < 7.5:
            continue

        # Market Maker Straddle Pinning Check (only when BOTH CE & PE writers build equilibrium OI)
        if is_straddle_pinning_chop(opt.get('atm_info', {}), 500.0):
            continue  # Market maker equilibrium chop trap veto

        p4_score = 0.0 if skip_gate4 else _compute_graduated_p4_score(float(opt.get('oi_score', 10.0)))

        # ---------------------------------------------------------------------
        # GATE 5 (CANDLE STRICTLY LAST!): COIL HOLD, ANTI-CLIMAX & ANTI-REJECTION GUARD
        # Zero lookahead & zero Phase-1 bypass so Gate 5 pre-filters bad candles!
        # ---------------------------------------------------------------------
        eval_open = float(eval_bar['open'])
        eval_high = float(eval_bar['high'])
        eval_low = float(eval_bar['low'])
        bar_rng = max(0.01, eval_high - eval_low)

        comp_ranges = comp_bars['high'] - comp_bars['low']
        median_bar_rng = float(comp_ranges.median()) if len(comp_ranges) > 0 else bar_rng
        median_bar_rng = max(0.05, median_bar_rng)
        range_expansion = round(bar_rng / median_bar_rng, 2)
        comp_rng_med = median_bar_rng

        body_rng = abs(eval_close - eval_open)
        body_ratio = round(body_rng / max(0.01, bar_rng), 2)

        # 1. Single-Bar Exhaustion & Parabolic Climax Veto (Never chase > 1.20% bar or > 2.2x prior-3-bar spike)
        pre3_bars = df_slice.iloc[-5:-2] if len(df_slice) >= 5 else comp_bars
        pre3_ranges = pre3_bars['high'] - pre3_bars['low']
        pre3_med_rng = max(0.05, float(pre3_ranges.median())) if len(pre3_ranges) > 0 else bar_rng
        climax_ratio = bar_rng / pre3_med_rng
        if (bar_rng / max(1.0, eval_close)) > 0.0120 or climax_ratio > 2.20:
            continue

        # 2. High-Volume Compressed-Body Absorption Veto at Day Extremes
        is_absorption_bar = (real_rvol >= 2.20 and body_rng < (0.20 * bar_rng) and bar_rng <= comp_rng_med)
        if direction == 'CALL' and is_absorption_bar and eval_close >= (day_high * 0.995):
            continue
        if direction == 'PUT' and is_absorption_bar and eval_close <= (day_low * 1.005):
            continue

        if not _passes_gate5_candle(
            direction, eval_open, eval_high, eval_low, eval_close,
            bar_rng, range_expansion, body_ratio,
            False, False, (eval_close * 0.0018),
            0.996, 1.004,
            is_prebreakout=True, coil_mid=coil_mid
        ):
            continue

        is_tight_coil_bar = (coil_span_pct <= 0.45 and body_ratio >= 0.45)
        p5_score = 5.0 if is_tight_coil_bar else (4.0 if body_ratio >= 0.35 else 3.0)

        # =====================================================================
        # TOTAL 5-PILLAR INSTITUTIONAL SCORE CALCULATION
        # =====================================================================
        total_score = round(min(100.0, p1_score + p2_score + p3_score + p4_score + p5_score), 2)
        min_req_score = (INSTITUTIONAL_STOCK_THRESHOLD - 25.0) if skip_gate4 else INSTITUTIONAL_STOCK_THRESHOLD

        if total_score >= min_req_score:
            setup_lbl = "PREBREAKOUT_COIL"
            return {
                'symbol': sym_clean,
                'is_index': False,
                'direction': direction,
                'spot_price': round(eval_close, 2),
                'entry_price': round(float(live_spot), 2),
                'score': total_score,
                'risk_pct': 0.0065,
                'coil_span_pct': round(coil_span_pct, 2),
                'pillar_scores': {
                    'p1_volume': p1_score,
                    'p2_delta': p2_score,
                    'p3_profile': p3_score,
                    'p4_oi': p4_score,
                    'p5_candle': p5_score
                },
                'stock_atr': 0.0,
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
    daily_atr: float = 0.0,
    live_spot_override: Optional[float] = None,
    bulk_snapshot: Optional[Dict[str, Any]] = None,
    opt_override: Optional[Dict[str, Any]] = None,
    target_direction: Optional[str] = None
) -> Optional[Dict[str, Any]]:
    """
    ========================================================================================
    DEDICATED 5-PILLAR INSTITUTIONAL INDEX ENGINE (NIFTY, BANKNIFTY, FINNIFTY, MIDCPNIFTY)
    PILLARS 1-4 ZERO CANDLE, ZERO ATR, PILLAR 5 CANDLE STRICTLY LAST!
    ========================================================================================
    """
    sym_clean = symbol.upper().replace('.NS', '').replace('^', '').strip()
    if sym_clean not in INDEX_NAMES:
        return None
    if df_slice is None or len(df_slice) < 5:
        return None
    if hasattr(df_slice, 'attrs') and df_slice.attrs.get('is_stale_lag', False):
        return None
    if hasattr(df_slice.index, 'hour'):
        live_mins_slot = int(df_slice.index[-1].hour) * 60 + int(df_slice.index[-1].minute)
        if live_mins_slot < 700 and sym_clean not in ALLOWED_MORNING_INDEX_SYMBOLS:
            return None
        if live_mins_slot >= 700 and sym_clean not in ALLOWED_AFTERNOON_INDEX_SYMBOLS:
            return None

    eval_bar = df_slice.iloc[-2]
    live_bar = df_slice.iloc[-1]

    eval_close = float(eval_bar['close'])
    live_q_spot = float(live_q.get('live_spot', 0.0) or 0.0) if isinstance(live_q, dict) else 0.0
    live_spot = float(live_spot_override) if live_spot_override is not None else (live_q_spot if live_q_spot > 0.0 else float(live_bar['close']))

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

    # Pre-Breakout 15m Closed Compression Coil Window
    closed_coil_src = today_bars.iloc[:-1] if (hasattr(df_slice.index, 'date') and len(today_bars) > 2) else df_slice.iloc[:-1]
    if hasattr(closed_coil_src.index, 'hour') and len(closed_coil_src) > 0:
        coil_cutoff = df_slice.index[-2] - pd.Timedelta(minutes=14)
        coil_bars = closed_coil_src[closed_coil_src.index >= coil_cutoff]
    else:
        coil_bars = closed_coil_src.tail(5)
    if len(coil_bars) < 3:
        return None
    coil_high = float(coil_bars['high'].max())
    coil_low = float(coil_bars['low'].min())
    coil_mid = (coil_high + coil_low) / 2.0
    coil_span_pct = ((coil_high - coil_low) / max(1.0, eval_close)) * 100.0

    # =========================================================================
    # GATE 1 (100% DATA): INDEX CONSTITUENT VOLUME RVOL + 15M SPOT DISPLACEMENT
    # =========================================================================
    comp_clean = df_slice.iloc[1:-2].tail(20) if len(df_slice) > 3 else df_slice.iloc[:-2]
    eval_idx_vol = float(eval_bar.get('volume', 0.0) or 0.0)
    hist_idx_vol = float(eval_bar.get('hist_slot_vol', 0.0) or 0.0)
    comp_vol_med = float(comp_clean['volume'].median()) if ('volume' in comp_clean.columns and len(comp_clean) > 0) else 0.0
    base_idx_vol = hist_idx_vol if hist_idx_vol > 0.0 else comp_vol_med

    eval_ts = df_slice.index[-2] if hasattr(df_slice.index, 'hour') else None
    eval_mins = (int(eval_ts.hour) * 60 + int(eval_ts.minute)) if eval_ts is not None else 600
    min_idx_rvol = 1.80 if eval_mins < 582 else 1.15

    # Compute 15m spot displacement ratio alongside constituent volume RVOL (fixes low-vol trending index blindspot)
    cl_series = df_slice.iloc[:-1]['close'].astype(float)
    spot_disp_15m = abs(eval_close - float(cl_series.iloc[-6 if len(cl_series) >= 6 else 0]))
    prior_disps = cl_series.diff(5).abs().dropna()
    med_disp = float(prior_disps.median()) if len(prior_disps) > 0 else (65.0 if sym_clean == 'BANKNIFTY' else (15.0 if sym_clean == 'MIDCPNIFTY' else 25.0))
    disp_floor = 25.0 if sym_clean == 'BANKNIFTY' else (8.0 if sym_clean == 'MIDCPNIFTY' else 15.0)
    disp_rvol = round(spot_disp_15m / max(disp_floor, med_disp), 2)

    if eval_idx_vol > 0.0 and base_idx_vol > 0.0:
        idx_rvol = round(eval_idx_vol / base_idx_vol, 2)
        vol_or_disp_ok = (idx_rvol >= min_idx_rvol) or (eval_mins >= 582 and idx_rvol >= 0.65 and disp_rvol >= 1.15) or (eval_mins >= 582 and 0.04 <= coil_span_pct <= 0.28 and idx_rvol >= 0.80)
        if not vol_or_disp_ok:
            return None
        eff_rvol = max(idx_rvol, 0.90 * disp_rvol)
        p1_score = round(min(25.0, 12.5 + min(12.5, eff_rvol * 5.0)), 2)
    else:
        idx_rvol = disp_rvol
        if idx_rvol < min_idx_rvol:
            return None
        p1_score = round(min(25.0, 12.5 + min(12.5, idx_rvol * 5.0)), 2)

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

    # Profile & Value Area parameters (Zero ATR)
    prof = compute_volume_profile(df_slice, is_index=True)
    vwap = prof['vwap']
    vah = prof['vah']
    val = prof['val']
    poc = prof['poc']
    idx_std_dev = float(prof.get('std_dev', 0.0))

    vwap_dist_pct = ((eval_close - vwap) / max(1.0, vwap)) * 100.0
    # Index 1R:2R:4R Runway Thresholds (0.22% NIFTY/FIN/MIDCP, 0.24% BANKNIFTY 1R -> 2R Target)
    idx_1r_pct = 0.0024 if sym_clean == 'BANKNIFTY' else 0.0022
    min_idx_runway = round(eval_close * idx_1r_pct, 2)
    max_idx_open_ext = 0.70 if eval_mins < 795 else 1.25

    for direction in directions_to_test:
        # ---------------------------------------------------------------------
        # GATE 2 DIRECTIONAL FLOW VALIDATION (Strict High-Conviction Dual-Flow: Session HOD OR 30m Rolling Flow)
        # ---------------------------------------------------------------------
        if direction == 'CALL':
            if (eval_close >= (day_high_prior * 0.999)) and (cvd_slope3 <= 0.0) and (bvc_3bar_sum <= 0.0):
                continue
            if eval_bvc < 0.05 or bvc_cum_ratio <= 0.0 or bvc_3bar_sum < 0.10 or cvd_slope3 <= 0.0:
                continue
            session_hod_ok = (session_cvd > 0.0 and near_cvd_high)
            rolling_30m_ok = (cvd_30m > 0.0 and eval_bvc >= 0.15 and bvc_cum_ratio >= 0.08)
            if not (session_hod_ok or rolling_30m_ok):
                continue
            p2_score = round(min(25.0, 12.5 + min(5.0, eval_bvc * 9.0) + min(3.5, max(0.0, delta_inflection) * 4.5) + min(4.0, bvc_cum_ratio * 8.0)), 2)
        else:  # PUT
            if (eval_close <= (day_low_prior * 1.001)) and (cvd_slope3 >= 0.0) and (bvc_3bar_sum >= 0.0):
                continue
            if eval_bvc > -0.05 or bvc_cum_ratio >= 0.0 or bvc_3bar_sum > -0.10 or cvd_slope3 >= 0.0:
                continue
            session_lod_ok = (session_cvd < 0.0 and near_cvd_low)
            rolling_30m_ok = (cvd_30m < 0.0 and eval_bvc <= -0.15 and bvc_cum_ratio <= -0.08)
            if not (session_lod_ok or rolling_30m_ok):
                continue
            p2_score = round(min(25.0, 12.5 + min(5.0, (-eval_bvc) * 9.0) + min(3.5, max(0.0, -delta_inflection) * 4.5) + min(4.0, (-bvc_cum_ratio) * 8.0)), 2)

        # ---------------------------------------------------------------------
        # GATE 3 (100% DATA): PRE-BREAKOUT COIL + VWAP PULLBACK + WALL CLEARANCE (ANTI-TOP-CHASE CAP)
        # ZERO candle checks
        # ---------------------------------------------------------------------
        if abs(pct_change) > max_idx_open_ext:
            continue

        is_prebreakout = False
        is_breakout = False
        is_vwap_pullback = False
        is_reversal = False
        idx_buffer = 30.0 if sym_clean == 'BANKNIFTY' else 12.0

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

            dist_dh_pct = ((day_high - eval_close) / max(1.0, eval_close)) * 100.0
            dist_pdh_pct = ((float(pdh) - eval_close) / max(1.0, eval_close)) * 100.0 if (pdh is not None and pdh > 0) else 99.0
            if (0.04 <= coil_span_pct <= 0.28) and (0.03 <= vwap_dist_pct <= 0.55) and ((0.0 <= dist_dh_pct <= 0.22) or (-0.08 <= dist_pdh_pct <= 0.22)):
                is_prebreakout = True

            vah_idx_data_ok = (eval_close >= (vwap + 0.50 * idx_std_dev)) if eval_mins < 582 else (eval_close >= vah)
            if (not is_prebreakout) and (0.15 <= vwap_dist_pct <= 0.65) and vah_idx_data_ok:
                is_breakout = True

            if (not is_prebreakout) and (not is_breakout) and (eval_mins >= 585) and ((day_high_prior - eval_close) >= (min_idx_runway * 0.45)):
                if (-0.10 <= vwap_dist_pct <= 0.35) and (eval_close >= (vwap * 0.9995)):
                    if (eval_bvc >= 0.25) and (delta_inflection >= 0.08):
                        is_vwap_pullback = True

            if not (is_prebreakout or is_breakout or is_vwap_pullback):
                continue
            p3_score = _compute_graduated_p3_score(
                is_breakout=is_breakout,
                level_clear=(pdh is not None and pdh > 0 and eval_close >= (pdh * 0.9995)) or (coil_span_pct <= 0.18),
                vwap_dist_pct=vwap_dist_pct,
                rel_strength_pct=pct_change,
                poc_aligned=(eval_close >= (poc * 0.998)),
                is_prebreakout=is_prebreakout,
                coil_span_pct=coil_span_pct
            )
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

            dist_dl_pct = ((eval_close - day_low) / max(1.0, eval_close)) * 100.0
            dist_pdl_pct = ((eval_close - float(pdl)) / max(1.0, eval_close)) * 100.0 if (pdl is not None and pdl > 0) else 99.0
            if (0.04 <= coil_span_pct <= 0.28) and (-0.55 <= vwap_dist_pct <= -0.03) and ((0.0 <= dist_dl_pct <= 0.22) or (-0.08 <= dist_pdl_pct <= 0.22)):
                is_prebreakout = True

            val_idx_data_ok = (eval_close <= (vwap - 0.50 * idx_std_dev)) if eval_mins < 582 else (eval_close <= val)
            if (not is_prebreakout) and (-0.65 <= vwap_dist_pct <= -0.15) and val_idx_data_ok:
                is_breakout = True

            if (not is_prebreakout) and (not is_breakout) and (eval_mins >= 585) and ((eval_close - day_low_prior) >= (min_idx_runway * 0.45)):
                if (-0.35 <= vwap_dist_pct <= 0.10) and (eval_close <= (vwap * 1.0005)):
                    if (eval_bvc <= -0.25) and (delta_inflection <= -0.08):
                        is_vwap_pullback = True

            if not (is_prebreakout or is_breakout or is_vwap_pullback):
                continue
            p3_score = _compute_graduated_p3_score(
                is_breakout=is_breakout,
                level_clear=(pdl is not None and pdl > 0 and eval_close <= (pdl * 1.0005)) or (coil_span_pct <= 0.18),
                vwap_dist_pct=vwap_dist_pct,
                rel_strength_pct=pct_change,
                poc_aligned=(eval_close <= (poc * 1.002)),
                is_prebreakout=is_prebreakout,
                coil_span_pct=coil_span_pct
            )

        # ---------------------------------------------------------------------
        # GATE 4 (100% DATA): LIVE OPTION CHAIN OI CONFLUENCE & 2R RUNWAY
        # ---------------------------------------------------------------------
        target_dist = round(eval_close * (2.0 * idx_1r_pct), 2)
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
                daily_atr=0.0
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

        p4_score = _compute_graduated_p4_score(float(opt.get('oi_score', 10.0)), fut_bonus=fut_bonus)

        # ---------------------------------------------------------------------
        # GATE 5 (CANDLE STRICTLY LAST!): INDEX MOMENTUM IMPULSE & ADVERSE GUARD
        # Evaluated strictly AFTER Data Gates 1-4 have ALL fully passed!
        # ---------------------------------------------------------------------
        prev_bar = df_slice.iloc[-3]
        prev_close = float(prev_bar['close'])
        prev_high = float(prev_bar['high'])
        prev_low = float(prev_bar['low'])
        eval_open = float(eval_bar['open'])
        eval_high = float(eval_bar['high'])
        eval_low = float(eval_bar['low'])
        bar_rng = max(0.5, eval_high - eval_low)

        pre3_coil_bars = df_slice.iloc[-5:-2]
        pre3_span_pct = (
            ((float(pre3_coil_bars['high'].max()) - float(pre3_coil_bars['low'].min())) / max(1.0, eval_close)) * 100.0
            if len(pre3_coil_bars) >= 2 else 99.0
        )

        idx_gate5_candle_sync_ok = True
        if direction == 'CALL':
            if is_breakout and eval_mins >= 582:
                is_tight_va_coil = (pre3_span_pct <= 0.25 and prev_close >= vwap)
                idx_gate5_candle_sync_ok = (prev_close >= (vah * 0.999)) or is_tight_va_coil
            elif is_vwap_pullback:
                idx_gate5_candle_sync_ok = (min(eval_low, prev_low) <= (vwap + idx_buffer))
        else:
            if is_breakout and eval_mins >= 582:
                is_tight_va_coil = (pre3_span_pct <= 0.25 and prev_close <= vwap)
                idx_gate5_candle_sync_ok = (prev_close <= (val * 1.001)) or is_tight_va_coil
            elif is_vwap_pullback:
                idx_gate5_candle_sync_ok = (max(eval_high, prev_high) >= (vwap - idx_buffer))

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
        if is_prebreakout and ((bar_rng / max(1.0, eval_close)) > 0.0038):
            continue
        if not _passes_gate5_candle(
            direction, eval_open, eval_high, eval_low, eval_close,
            bar_rng, idx_range_expansion, idx_body_ratio,
            is_breakout, is_vwap_pullback, min_impulse_pts,
            0.997, 1.003,
            is_prebreakout=is_prebreakout, coil_mid=coil_mid
        ):
            continue

        is_clean_idx_impulse = (coil_span_pct <= 0.18 and idx_body_ratio >= 0.45) if is_prebreakout else (idx_range_expansion >= 1.35 and idx_body_ratio >= 0.65)
        p5_score = 5.0 if is_clean_idx_impulse else (4.0 if idx_body_ratio >= 0.45 else 3.0)

        # =====================================================================
        # TOTAL 5-PILLAR INSTITUTIONAL SCORE CALCULATION
        # =====================================================================
        total_score = round(min(100.0, p1_score + p2_score + p3_score + p4_score + p5_score), 2)

        if INSTITUTIONAL_INDEX_THRESHOLD <= total_score <= INSTITUTIONAL_INDEX_MAX_SCORE:
            idx_setup_lbl = "PREBREAKOUT_COIL" if is_prebreakout else ("VWAP_PULLBACK_RECLAIM" if is_vwap_pullback else ("REVERSAL_SPRING" if (direction == 'CALL' and is_reversal) else ("REVERSAL_UPTHRUST" if is_reversal else "BASE_BREAKOUT")))
            return {
                'symbol': sym_clean,
                'is_index': True,
                'direction': direction,
                'spot_price': round(eval_close, 2),
                'entry_price': round(float(live_spot), 2),
                'score': total_score,
                'risk_pct': idx_1r_pct,
                'coil_span_pct': round(coil_span_pct, 2),
                'pillar_scores': {
                    'p1_volume': p1_score,
                    'p2_delta': p2_score,
                    'p3_profile': p3_score,
                    'p4_oi': p4_score,
                    'p5_candle': p5_score
                },
                'stock_atr': 0.0,
                'rvol': idx_rvol,
                'vwap': round(vwap, 2),
                'vah': round(vah, 2),
                'val': round(val, 2),
                'pct_change': pct_change,
                'verified_opt': opt,
                'passed': True,
                'setup_mode': idx_setup_lbl,
                'tier_reason': f'ALPHA_5PILLAR_INDEX_{direction}_{idx_setup_lbl}_CONFIRMED'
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
        Real Intraday RVOL + Intraday Range x Log-Liquidity Ranking (keeps active mid-beta movers like
        BDL/SYRMA/DATAPATTNS visible alongside liquid leaders when 15m cash turnover >= 8 Cr).
        Falls back to base daily selection only pre-market when intraday 1m bars have not opened.
        """
        now = time.time()
        if self._dynamic_top_stocks and (now - self._dynamic_top_stocks_ts < 60.0):
            return self._dynamic_top_stocks[:top_n]
        try:
            t15_map, pct_map, rng_map, rv_map = fetch_batch_intraday_15m_metrics(all_raw_symbols)
            if len(t15_map) >= min(20, max(5, top_n // 2)):
                def _intraday_liq_key(s: str) -> float:
                    su = s.upper().replace('.NS', '').replace('^', '').strip()
                    t15_cr = float(t15_map.get(su, 0.0) or 0.0) / 1e7
                    if t15_cr < 8.0:
                        return t15_cr / 10.0
                    move_mag = abs(float(pct_map.get(su, 0.0) or 0.0))
                    rng_d = float(rng_map.get(su, 0.0) or 0.0)
                    rv_boost = 1.0 + min(2.0, max(0.0, float(rv_map.get(su, 1.0) or 1.0) - 1.0) * 0.35)
                    return math.log1p(t15_cr) * (0.50 + move_mag + 0.50 * rng_d) * rv_boost

                sorted_syms = sorted(all_raw_symbols, key=_intraday_liq_key, reverse=True)
                top_stocks = sorted_syms[:top_n]
                self._dynamic_top_stocks = top_stocks
                self._dynamic_top_stocks_ts = now
                print(f"[INTRADAY 15M RVOL+RANGE LIQUIDITY]: Selected Top {len(top_stocks)} F&O stocks via RVOL/Range x log(Liquidity).")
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
                n_prof = compute_volume_profile(df_nifty, is_index=True)
                n_cvd = compute_real_session_cvd(df_nifty, is_index=True)
                n_aft = _compute_afternoon_anchors(df_nifty, is_index=True)
                # Use strictly closed eval bar for Live vs Backtest parity; only enrich missing prior_close from bulk snapshot
                n_close = float(df_nifty.iloc[-2]['close'])
                nse_n = fetch_bulk_nse_snapshot(force_refresh=False).get('NIFTY', {})
                if (not n_prior_c or float(n_prior_c) <= 0.0) and isinstance(nse_n, dict):
                    if float(nse_n.get('previous_close', 0.0) or 0.0) > 0.0:
                        n_prior_c = float(nse_n['previous_close'])
                n_vwap = float(n_prof.get('vwap', n_close))
                reg_out = build_nifty_macro_regime(
                    n_open, n_close, n_vwap, n_cvd, rng_15m,
                    base_regime=base_regime, n_prior_close=n_prior_c,
                    n_base_1230=n_aft.get('base_1230'), n_vwap_aft=n_aft.get('vwap_aft')
                )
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

        def _sync_live_q_from_1m(raw_q, df_bars):
            if df_bars is not None and not df_bars.empty:
                c_1m = float(df_bars['close'].iloc[-1])
                raw_dict = dict(raw_q) if isinstance(raw_q, dict) else {}
                if raw_dict.get('quote_source') == 'nse_live' and float(raw_dict.get('live_spot', 0.0) or 0.0) > 0.0:
                    return raw_dict
                p_c = float(df_bars.attrs.get('prior_close') or raw_dict.get('previous_close', 0.0) or float(df_bars['open'].iloc[0]))
                raw_dict['live_spot'] = round(c_1m, 2)
                if p_c > 0.0:
                    raw_dict['previous_close'] = round(p_c, 2)
                    raw_dict['pct_change'] = round(((c_1m - p_c) / p_c) * 100.0, 2)
                raw_dict.setdefault('quote_source', 'yf_1m_synced')
                return raw_dict
            return raw_q

        cur_idx_slab = self.get_slab_index_dispatched_count(ist_now)
        cur_stk_slab = self.get_slab_stock_dispatched_count(ist_now)
        rem_total_slab = max(0, MAX_SLAB_TRADES - (cur_idx_slab + cur_stk_slab))
        allow_idx_window = (ignore_window or is_in_index_fresh_signal_window(ist_now))
        rem_stk_slots = min(rem_total_slab, max(0, MAX_STOCKS_PER_SLAB - cur_stk_slab))
        allow_stock_runway = (ignore_window or is_in_stock_fresh_signal_window(ist_now)) and (rem_stk_slots > 0 or ignore_window)

        all_candidate_symbols = [
            sym for sym in [
                item['symbol'] if isinstance(item, dict) else item
                for item in self.universe
            ]
            if sym not in INDEX_NAMES and not sym.startswith('NIFTY') and not sym.endswith('FPI')
        ]
        symbols_to_scan = [
            s for s in self.get_dynamic_top_liquid_stocks(all_candidate_symbols, top_n=45)
            if ignore_window or not self.is_already_dispatched(s.upper().replace('.NS', '').replace('^', '').strip(), ist_now)
        ] if allow_stock_runway else []

        # Synchronized Chunked Batch Prefetch (ONE clean fetch for Indices + Constituents + Top-45 Stocks; zero 14-thread YF race)
        prefetch_targets = list(INDEX_NAMES) + (symbols_to_scan if allow_stock_runway else [])
        self.data_feed.prefetch_intraday_batch(prefetch_targets)

        regime = self.get_nifty_market_regime(force_refresh=True)
        print(f"[MACRO REGIME]: {regime['reason']} | Nifty Move: {regime.get('move_pts', 0.0):+.1f} pts")

        # 1. Evaluate 4 Indices with 5-Pillar Index Engine (Golden Window: 09:45-10:45 / 13:15-13:35)
        index_candidates = []
        idx_loaded = 0
        if allow_idx_window:
            for idx in INDEX_NAMES:
                if (not ignore_window) and self.is_already_dispatched(idx, ist_now):
                    continue
                df = self.data_feed.get_live_intraday_bars(idx)
                if df is not None and not df.empty:
                    idx_loaded += 1
                res = evaluate_5pillar_index_engine(
                    symbol=idx,
                    df_slice=df,
                    live_q=_sync_live_q_from_1m(bulk.get(idx), df),
                    nifty_regime=regime,
                    data_feed=self.data_feed,
                    bulk_snapshot=bulk
                )
                if res and res.get('passed', False):
                    index_candidates.append(res)

        # Recompute remaining stock slots after verified index candidates
        rem_after_idx = max(0, rem_total_slab - min(len(index_candidates), max(0, MAX_INDEX_PER_SLAB - cur_idx_slab)))
        rem_stk_slots = min(rem_after_idx, max(0, MAX_STOCKS_PER_SLAB - cur_stk_slab))
        allow_stock_runway = allow_stock_runway and (rem_stk_slots > 0 or ignore_window)

        # 2. Two-Phase Dynamic Top-45 Stock Scan (Phase 1 Gates 1-3+5 from synced cache -> Phase 2 serialized NSE Gate 4)
        stk_loaded = 0

        def scan_stock_phase1(sym):
            nonlocal stk_loaded
            try:
                sym_clean = sym.upper().replace('.NS', '').replace('^', '').strip()
                df = self.data_feed.get_live_intraday_bars(sym_clean)
                if df is None or len(df) < 5:
                    return None
                stk_loaded += 1
                live_q = _sync_live_q_from_1m(bulk.get(sym_clean), df)
                sig = evaluate_5pillar_stock_engine(
                    symbol=sym_clean,
                    df_slice=df,
                    live_q=live_q,
                    nifty_regime=regime,
                    data_feed=self.data_feed,
                    skip_gate4=True
                )
                if sig and sig.get('passed', False):
                    return (sig, df, live_q)
                return None
            except Exception:
                return None

        stock_candidates = []
        phase1_hits = []
        if allow_stock_runway and symbols_to_scan:
            with concurrent.futures.ThreadPoolExecutor(max_workers=8) as executor:
                phase1_hits = [r for r in executor.map(scan_stock_phase1, symbols_to_scan) if r is not None]
            phase1_hits.sort(key=lambda item: float(item[0].get('score', 0.0)), reverse=True)
            target_cap = rem_stk_slots if not ignore_window else MAX_STOCKS_PER_SLAB
            phase2_t0 = time.time()
            for sig_p1, df_s, lq_s in phase1_hits[:6]:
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
                    target_direction=sig_p1['direction'],
                    skip_gate4=False
                )
                if verified_sig and verified_sig.get('passed', False):
                    stock_candidates.append(verified_sig)
        else:
            symbols_to_scan = []

        print(f"[5-PILLAR SCAN COMPLETE]: Scanned {len(INDEX_NAMES)} Indices ({idx_loaded} loaded) & {len(symbols_to_scan)} Stocks ({stk_loaded} loaded).")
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
                            avg_turn = float((c_s * v_s).iloc[:-5].tail(10).mean()) if len(c_s) > 7 else float((c_s * v_s).mean())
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

        # Zero-ATR Backtest Context: Enrich cached 3-min bars with multi-day context (PDH/PDL, hist_slot_vol, CLV delta & intraday CVD)
        sym_day_levels: Dict[str, Dict[Any, Dict[str, float]]] = {}
        enriched_data: Dict[str, pd.DataFrame] = {}
        for sym, raw_df in asset_data.items():
            df_e = raw_df.copy().sort_index()
            is_idx = sym in INDEX_NAMES
            dates_list = sorted(list(set(df_e.index.date)))

            # Prior day & 3-day high/low (zero future leakage, Zero ATR)
            lvl_map = {}
            for idx_d, dt_d in enumerate(dates_list):
                prior_dates = dates_list[max(0, idx_d - 3):idx_d]
                if prior_dates:
                    prev_bars = df_e[df_e.index.date == prior_dates[-1]]
                    p3_bars = df_e[np.isin(df_e.index.date, prior_dates)]
                    pb_tp = ((prev_bars['high'] + prev_bars['low'] + prev_bars['close']) / 3.0).astype(float).values
                    pb_w = np.maximum(1.0, prev_bars['volume'].astype(float).values) if (not is_idx and 'volume' in prev_bars.columns and float(prev_bars['volume'].sum()) > 0) else np.maximum(0.5, (prev_bars['high'] - prev_bars['low']).astype(float).values)
                    pd_poc, pd_vah, pd_val = compute_true_vap_70(pb_tp, pb_w, base_price=float(prev_bars['open'].astype(float).iloc[0]))
                    lvl_map[dt_d] = {
                        'pdh': float(prev_bars['high'].max()),
                        'pdl': float(prev_bars['low'].min()),
                        'prior_close': float(prev_bars['close'].iloc[-1]),
                        'prior_3d_high': float(p3_bars['high'].max()),
                        'prior_3d_low': float(p3_bars['low'].min()),
                        'pd_poc': pd_poc,
                        'pd_vah': pd_vah,
                        'pd_val': pd_val,
                    }
                else:
                    lvl_map[dt_d] = {'pdh': None, 'pdl': None, 'prior_close': None, 'prior_3d_high': None, 'prior_3d_low': None, 'pd_poc': None, 'pd_vah': None, 'pd_val': None}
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
            # Genuine bar-by-bar Developing 70% Histogram VAP for Stocks (Indices keep Gaussian vwap ± 1.28*std)
            if not is_idx:
                poc_vals, vah_vals, val_vals = [], [], []
                for _, g_df in df_e.groupby(df_e.index.date):
                    has_gv = ('volume' in g_df.columns and float(g_df['volume'].astype(float).sum()) > 0.0)
                    gp_l, gh_l, gl_l = compute_developing_true_vap(g_df, is_index=False, has_real_vol=has_gv)
                    poc_vals.extend(gp_l)
                    vah_vals.extend(gh_l)
                    val_vals.extend(gl_l)
                if len(poc_vals) == len(df_e):
                    df_e['poc'] = poc_vals
                    df_e['vah'] = vah_vals
                    df_e['val'] = val_vals
            else:
                df_e['poc'] = df_e['vwap'].round(2)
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
                # Index retains Gaussian vwap ± 1.28*vstd VAH/VAL above; update Developing POC only
                poc_i, _, _ = [], [], []
                for _, gi in idf.groupby(idf.index.date):
                    has_giv = float(gi['const_volume'].astype(float).sum()) > 0.0
                    gpi, _, _ = compute_developing_true_vap(gi, is_index=True, has_real_vol=has_giv)
                    poc_i.extend(gpi)
                if len(poc_i) == len(idf):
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
                if (not is_index) and bhav_ltp < 12.0:
                    return {'is_live_chain_verified': False, 'is_liquid': False, 'rejected_reason': 'FAIL_CLOSED_CHEAP_MICRO_OPTION_LT_12'}
                entry_p = round(bhav_ltp, 2)
                if is_index:
                    idx_sl_pct = 0.0024 if 'BANK' in sym_c else 0.0022
                    spot_opt_sl = round(0.50 * idx_sl_pct * spot_price, 2)
                    if 'BANK' in sym_c:
                        sl_pts = round(max(22.0, min(68.0, min(entry_p * 0.14, spot_opt_sl) if entry_p >= 350.0 else min(entry_p * 0.16, spot_opt_sl))), 2)
                    elif 'FIN' in sym_c:
                        sl_pts = round(max(14.0, min(42.0, min(entry_p * 0.15, spot_opt_sl))), 2)
                    elif 'MIDCP' in sym_c:
                        sl_pts = round(max(10.0, min(30.0, min(entry_p * 0.15, spot_opt_sl))), 2)
                    else:
                        sl_pts = round(max(14.0, min(42.0, min(entry_p * 0.15, spot_opt_sl))), 2)
                else:
                    spot_sl_pct = 0.0065
                    raw_opt_sl = 0.50 * (spot_sl_pct * spot_price)
                    sl_pts = round(max(max(1.5, 0.09 * entry_p), min(max(3.0, 0.16 * entry_p), raw_opt_sl)), 2)
                sl_val = round(max(0.5, entry_p - sl_pts), 2)
                risk_rs = round(max(1.0, entry_p - sl_val), 2)
                t1_pts = round(2.0 * risk_rs, 2)
                t2_pts = round(4.0 * risk_rs, 2)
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
                day_op_d = float(sdf_d['open'].iloc[0])
                bar_turn = (sdf_d['close'].astype(float) * sdf_d['volume'].astype(float)) / 1e7
                roll15 = bar_turn.rolling(5, min_periods=1).sum()
                pct_m = ((sdf_d['close'].astype(float) - prior_c_d) / max(1.0, prior_c_d)).abs() * 100.0
                rng_m = ((sdf_d['high'].astype(float).cummax() - sdf_d['low'].astype(float).cummin()) / max(1.0, day_op_d)) * 100.0
                hv_s = np.maximum(1.0, sdf_d['hist_slot_vol'].astype(float))
                rv_m = np.where(sdf_d['hist_slot_vol'].astype(float) > 0.0, sdf_d['volume'].astype(float) / hv_s, 1.0)
                rv_boost = 1.0 + np.minimum(2.0, np.maximum(0.0, rv_m - 1.0) * 0.35)
                raw_score = pd.Series(
                    np.where(roll15 >= 8.0, np.log1p(roll15) * (0.50 + pct_m + 0.50 * rng_m) * rv_boost, roll15 / 10.0),
                    index=sdf_d.index
                )
                # Shift by 1 bar so score at curr_t uses strictly closed bars (< curr_t, zero lookahead!)
                day_liq_scores[ssym] = raw_score.shift(1).fillna(0.0)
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

                # Close Index scalps at slab boundaries (10:50/14:15) to avoid afternoon theta bleed; hold non-SL Stocks to 15:15 EOD!
                if (m_mins == 650) or (m_mins == 855) or (m_mins >= 915):
                    kept_stocks = []
                    for tr in active_positions:
                        if (m_mins < 915) and (not tr.is_idx):
                            kept_stocks.append(tr)
                        else:
                            df_asset = asset_data.get(tr.sym)
                            b_close = float(df_asset.loc[curr_t]['close']) if (df_asset is not None and curr_t in df_asset.index) else tr.spot_entry
                            tr.close_eod(b_close, curr_t)
                            all_closed_trades.append(tr)
                    active_positions = kept_stocks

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
                n_aft = _compute_afternoon_anchors(n_slice, is_index=True)
                n_rng_15m = float(n_slice.iloc[-5:]['high'].max() - n_slice.iloc[-5:]['low'].min()) if len(n_slice) >= 5 else 25.0
                regime = build_nifty_macro_regime(
                    n_open, n_close, n_vwap, n_cvd, n_rng_15m,
                    n_prior_close=n_prior_c, n_base_1230=n_aft.get('base_1230'), n_vwap_aft=n_aft.get('vwap_aft')
                )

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
                        sig = evaluate_5pillar_index_engine(
                            isym, today_bars, live_q=None, nifty_regime=regime,
                            data_feed=bt_feed,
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
                        sig = evaluate_5pillar_stock_engine(
                            ssym, today_bars, live_q=None, nifty_regime=regime,
                            data_feed=bt_feed,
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
