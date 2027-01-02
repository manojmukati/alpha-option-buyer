# -*- coding: utf-8 -*-
"""
alpha_5pillar_institutional_engine.py
=====================================
Alpha 5-Pillar Institutional Screener & Trading Engine (Ratio + Exhaustion-Guarded).

HONEST DATA-ARCHITECTURE NOTE:
Free Yahoo Finance 1m/3m OHLCV does NOT provide tick-level Bid/Ask aggressive order flow.
Pillars 1-3 are OHLCV-derived proxies (RVOL/turnover, bar close-location proxy CLV, VWAP/VAP).
The ONLY independent live external feed is NSE Option Chain JSON (capped at <=180s age).
To prevent late-candle exhaustion chasing & lagging option-writer traps, this engine enforces:
  1. Hard pre-signal exhaustion vetoes (PreMove% / ADR cap & PosPre in day range <= 0.80 stk / 0.82 idx).
  2. PANIC_GAP_DOWN_NO_PUT_CHASE veto (gap_pct <= -1.50% stk / -1.00% idx blocks PUT chasing).
  3. Extended-move OI unwinding requirement (is_extended_move=True blocks lagging same-side writing alone).
  4. Broad-panic gap-down reversal CE lane (evaluate_panic_gap_reversal_ce, 09:20-09:45, NIFTY gap <= -1.00%).

STRICT 5-PILLAR HIERARCHY:
----------------------------------------------------------------------------------------
PILLAR 1: Cash Turnover & Volume Proxy Gate (OHLCV-derived)
  - Stocks: 15m Cash Turnover/lot_notional >= 25x, OR RVOL >= 2.0x, Spot >= Rs 400.
  - Indices: Slot-normalized RVOL & ADR-scaled range box.
  - Hard Gate: If turnover or volume fails, instant rejection (0 points).

PILLAR 2: Bar Close-Location Proxy (CLV = (2*C - H - L)/(H - L)) Directional Gate (ZERO abs())
  - CALL: eval_bvc >= +0.15 AND bvc_cum_ratio (5-bar) >= +0.05 AND cvd_slope_ratio >= +0.05.
  - PUT:  eval_bvc <= -0.15 AND bvc_cum_ratio (5-bar) <= -0.05 AND cvd_slope_ratio <= -0.05.
  - Uses recent 5-bar & 3-bar slope flow so an early 09:15 wick cannot permanently invert the session.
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
SCORING MATRIX (100 PTS — REAL NSE DERIVATIVES LEAD; MAX OHLCV = 55 PTS!):
  Pillar 1: 0 - 20 pts (Cash Turnover & Volume RVOL proxy)
  Pillar 2: 0 - 15 pts (OHLCV Close-Location Proxy CLV — ZERO abs())
  Pillar 3: 0 - 20 pts (Profile VWAP/VAH/VAL/POC & VA clearance — ZERO candle body ratio!)
  Pillar 4: 0 - 45 pts (REAL NSE Option Chain -4..+4 OI/chg_OI/squeeze/recent_vol_diff/OrderBook [0-30]
                        + Live NSE Futures OI buildup/unwinding [0-15]!)
  Pillar 5: 0 - 5 pts (Execution Sanity Gate only — not added to total score)
  Hard Pass Threshold: >= 70.0 pts (Stocks), >= 68.0 pts (Indices).
  MATHEMATICAL GUARANTEE: OHLCV alone (max 55.0) can NEVER pass without strong real NSE derivatives data!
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
import threading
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
    compute_flow_ratio_1m,
    detect_latest_corp_action_date,
    _INDEX_CONSTITUENTS,
    _resolve_yf_ticker_static,
    _compute_index_option_sl_pts,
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
INSTITUTIONAL_STOCK_THRESHOLD = 70.0
INSTITUTIONAL_INDEX_THRESHOLD = 68.0
INSTITUTIONAL_INDEX_MAX_SCORE = 100.0
# Data-backed 60-day IS+OOS Verified Final Config:
# - RUNAWAY ON (+101 trades, +19.1R, IS PF 1.92, OOS PF 1.38)
# - Losing PDH/PDL Indices OFF (60d PF 0.47, -6.3R)
ENABLE_RUNAWAY_LANE = True
# Live Derivatives-First Indices enabled (NIFTY & BANKNIFTY): requires real NSE OC unwind/squeeze + Futures buildup!
ALLOWED_MORNING_INDEX_SYMBOLS = {'NIFTY', 'BANKNIFTY'}
ALLOWED_AFTERNOON_INDEX_SYMBOLS = {'NIFTY', 'BANKNIFTY'}

STOCKS_IN_PLAY_TOP_N = 5

# Why each symbol was blocked & real live data telemetry in the current scan cycle (thread-safe)
_REJECTIONS_LOCK = threading.Lock()
REJECTIONS: Dict[str, str] = {}
DATA_TELEMETRY: Dict[str, Dict[str, Any]] = {}
_ROUTINE_BLOCKS = {
    'INDEX_SYMBOL', 'PRICE_BELOW_400', 'OUTSIDE_STOCK_WINDOW', 'LOW_15M_TURNOVER',
    'OPEN_RVOL_BELOW_2', 'NO_ORB_SETUP', 'NO_FRESH_PDH_PDL_BREAK',
}


def _record_telemetry(symbol: str, row: Dict[str, Any]) -> None:
    with _REJECTIONS_LOCK:
        DATA_TELEMETRY[symbol] = row


def format_data_telemetry() -> str:
    """Prints real live derivatives/volume metrics for every evaluated Stage-2/Index candidate."""
    with _REJECTIONS_LOCK:
        snap = dict(DATA_TELEMETRY)
    if not snap:
        return "[DATA TELEMETRY]: none"
    lines = ["[DATA TELEMETRY] Sym | Dir | Spurt% | RVOL | OI_Sc | Unw% | Sup% | Sqz | Vol/OI | FlowΔ | FutState(OI%) | Total | Status"]
    for sym, r in sorted(snap.items(), key=lambda kv: (-float(kv[1].get('total', 0.0) or 0.0), kv[0])):
        lines.append(
            f"  {sym:11s} | {str(r.get('dir','-')):4s} | {float(r.get('spurt_pct',0.0)):+6.1f}% | "
            f"{float(r.get('rvol',0.0)):4.2f}x | {float(r.get('oi_score',0.0)):4.1f} | "
            f"{float(r.get('unwind_pct',0.0)):4.1f}% | {float(r.get('sup_pct',0.0)):4.1f}% | "
            f"{str(r.get('sqz','-')):5s} | {float(r.get('vol_oi',0.0)):5.2f}x | "
            f"{float(r.get('flow_ratio',0.0)):5.2f}x | {str(r.get('fut_state','NA')):14s}({float(r.get('fut_oi_pct',0.0)):+4.1f}%) | "
            f"{float(r.get('total',0.0)):5.1f} | {r.get('status','')}"
        )
    return "\n".join(lines)


def _reject(symbol: str, reason: str) -> None:
    with _REJECTIONS_LOCK:
        REJECTIONS[symbol] = reason
    return None


def _clear_rejection(symbol: str) -> None:
    with _REJECTIONS_LOCK:
        REJECTIONS.pop(symbol, None)


def format_rejections() -> str:
    """Counts of all blocks, then each non-routine one by symbol."""
    with _REJECTIONS_LOCK:
        snap = dict(REJECTIONS)
    if not snap:
        return "[BLOCKED]: none"
    counts: Dict[str, int] = {}
    for reason in snap.values():
        key = reason.split(' (')[0]
        counts[key] = counts.get(key, 0) + 1
    lines = ["[BLOCKED SUMMARY]: " + ", ".join(f"{k}={v}" for k, v in sorted(counts.items(), key=lambda kv: -kv[1]))]
    for sym, reason in sorted(snap.items()):
        if reason not in _ROUTINE_BLOCKS or sym in INDEX_NAMES:
            lines.append(f"  [BLOCKED] {sym}: {reason}")
    return "\n".join(lines)


def day_rvol_entry(sym_clean: str, df: pd.DataFrame, live_q: Optional[Dict[str, Any]], day: datetime.date) -> Optional[Tuple[str, float]]:
    """Eligibility for the day-level Stocks-in-Play pool. Shared by live scan and backtest."""
    if df is None or len(df) < 5 or bool(df.attrs.get('is_stale_lag', False)):
        return None
    _lq_spot = float(live_q.get('live_spot', 0.0) or 0.0) if isinstance(live_q, dict) else 0.0
    # Use strictly closed eval_bar close (iloc[-2]) when live_q is absent (fixes 3m lookahead in backtest!)
    spot = _lq_spot if (np.isfinite(_lq_spot) and _lq_spot > 0.0) else float(df['close'].iloc[-2])
    if (not np.isfinite(spot)) or spot < float(MIN_STOCK_PRICE) or not hasattr(df.index, 'date') or not hasattr(df.index, 'hour') or df.index[-1].date() != day:
        return None
    today = df[df.index.date == day]
    if len(today) < 2:
        return None
    ev_m = int(today.index[-2].hour) * 60 + int(today.index[-2].minute)
    if ev_m < 570 or ev_m > 640 or bool(df.attrs.get('is_split_glitch', False)):
        return None
    _raw_pc_a = df.attrs.get('prior_close', None)
    try:
        _pc_af = float(_raw_pc_a) if _raw_pc_a is not None else float('nan')
    except Exception:
        _pc_af = float('nan')
    _raw_pc_q = live_q.get('previous_close', 0.0) if isinstance(live_q, dict) else 0.0
    try:
        _pc_qf = float(_raw_pc_q) if _raw_pc_q is not None else float('nan')
    except Exception:
        _pc_qf = float('nan')
    pc = _pc_af if (np.isfinite(_pc_af) and _pc_af > 0.0) else (_pc_qf if (np.isfinite(_pc_qf) and _pc_qf > 0.0) else 0.0)
    op = float(today['open'].iloc[0]) if not today.empty else 0.0
    if pc > 0.0 and op > 0.0 and np.isfinite(pc) and np.isfinite(op) and abs(op - pc) / pc >= 0.18:
        return None
    closed = today.iloc[:-1]
    c_mins = closed.index.hour * 60 + closed.index.minute
    or_df = closed[(c_mins >= 555) & (c_mins < 570)]
    if len(or_df) < 4:
        return None
    or_turn_rs = float((or_df['close'].astype(float) * or_df['volume'].astype(float)).sum())
    w15 = closed[closed.index >= (closed.index[-1] - pd.Timedelta(minutes=14))]
    t15_rs = float((w15['close'].astype(float) * w15['volume'].astype(float)).sum()) if not w15.empty else 0.0
    # Pure execution-capacity ratio relative to 1-lot notional (fail-closed if official lot missing!)
    _lot_sz = float(get_symbol_lot_size(sym_clean) or 0.0)
    if _lot_sz <= 0.0:
        return None
    _lot_notional = max(1.0, spot * _lot_sz)
    raw = df.attrs.get('open_15m_rvol', None)
    try:
        raw_f = float(raw) if raw is not None else float('nan')
    except Exception:
        raw_f = float('nan')
    if np.isfinite(raw_f) and (or_turn_rs / _lot_notional) >= 15.0 and (t15_rs / _lot_notional) >= 25.0 and raw_f >= 2.0:
        return (sym_clean, round(raw_f, 2))
    return None


def detect_bar_minutes(df: pd.DataFrame) -> float:
    """Infers bar cadence (minutes) from median positive timestamp delta, defaulting to 3.0m."""
    if df is None or len(df) < 2 or (not hasattr(df.index, 'hour')):
        return 3.0
    try:
        diffs = pd.Series(df.index).diff().dropna().dt.total_seconds() / 60.0
        pos = diffs[(diffs >= 0.5) & (diffs <= 15.0)]
        if not pos.empty:
            return float(pos.median())
    except Exception:
        pass
    return 3.0


# =========================================================================
# PILLAR 2: OHLCV BAR CLOSE-LOCATION PROXY (CLV) — NOT TRUE TICK ORDER FLOW!
# =========================================================================
def compute_real_session_cvd(df_slice: pd.DataFrame, is_index: bool = False) -> Dict[str, Any]:
    """
    Computes Session Cumulative bar_close_location_proxy (CLV = (2*Close - High - Low)/(High - Low))
    weighted by Volume (Stocks) or Range (Indices), or 1m constituent rupee proxy.
    HONEST LABEL: Yahoo OHLCV CLV is a bar close-location proxy (not tick-level Bid/Ask delta).
    """
    empty_res = {
        'eval_bvc': 0.0, 'prev_bvc': 0.0, 'delta_inflection': 0.0,
        'bvc_cum_ratio': 0.0, 'bvc_session_ratio': 0.0, 'bvc_3bar_sum': 0.0, 'bvc_3bar_mean': 0.0, 'bvc_15m_mean': 0.0,
        'session_cvd': 0.0, 'cvd_slope3': 0.0, 'cvd_slope_ratio': 0.0, 'cvd_30m': 0.0,
        'cvd_day_max': 0.0, 'cvd_day_min': 0.0,
        'near_cvd_high': False, 'near_cvd_low': False,
        'flow_source': 'ohlcv_clv_proxy',
    }
    if df_slice is None or len(df_slice) < 3:
        return empty_res

    closed_df = df_slice.iloc[:-1]
    if hasattr(closed_df.index, 'date'):
        today_date = df_slice.index[-1].date()
        sess_df = closed_df[closed_df.index.date == today_date]
        if sess_df.empty:
            return empty_res
    else:
        sess_df = closed_df

    if len(sess_df) < 2:
        return empty_res

    # Pure Data Close Location Value (CLV in [-1, +1]) -> zero CLV on non-finite OHLC rows (prevents NaN -> -1.0!)
    _hi_raw = pd.to_numeric(sess_df['high'], errors='coerce').to_numpy(dtype=float)
    _lo_raw = pd.to_numeric(sess_df['low'], errors='coerce').to_numpy(dtype=float)
    _cl_raw = pd.to_numeric(sess_df['close'], errors='coerce').to_numpy(dtype=float)
    _ohlc_ok = np.isfinite(_hi_raw) & np.isfinite(_lo_raw) & np.isfinite(_cl_raw)
    hi = np.where(_ohlc_ok, _hi_raw, 0.0)
    lo = np.where(_ohlc_ok, _lo_raw, 0.0)
    cl = np.where(_ohlc_ok, _cl_raw, 0.0)
    rng = np.maximum(1e-6, hi - lo)
    clv = np.where(_ohlc_ok, np.clip((2.0 * cl - hi - lo) / rng, -1.0, 1.0), 0.0)

    _raw_v_arr = np.nan_to_num(sess_df['volume'].astype(float).values, nan=0.0, posinf=0.0, neginf=0.0) if ('volume' in sess_df.columns) else np.zeros(len(sess_df), dtype=float)
    _raw_ct_arr = np.nan_to_num(sess_df['const_turnover'].astype(float).values, nan=0.0, posinf=0.0, neginf=0.0) if ('const_turnover' in sess_df.columns) else np.zeros(len(sess_df), dtype=float)
    _raw_cd_arr = np.nan_to_num(sess_df['const_delta'].astype(float).values, nan=0.0, posinf=0.0, neginf=0.0) if ('const_delta' in sess_df.columns) else None
    use_const_rupee = bool(is_index and _raw_cd_arr is not None and float(np.sum(np.maximum(0.0, _raw_ct_arr))) > 0.0)
    has_real_vol = ('volume' in sess_df.columns and float(np.sum(np.maximum(0.0, _raw_v_arr))) > 0.0)
    if use_const_rupee:
        weights = np.maximum(0.0, _raw_ct_arr)
    elif has_real_vol:
        weights = np.maximum(0.0, _raw_v_arr)
    else:
        weights = rng

    # Use unit-consistent rupee constituent delta for indices when available; otherwise precomputed bvc_est_delta or CLV
    _bvc_arr_raw = pd.to_numeric(sess_df['bvc_est_delta'], errors='coerce').to_numpy(dtype=float) if ('bvc_est_delta' in sess_df.columns) else None
    use_precomp_bvc = (_bvc_arr_raw is not None and np.isfinite(_bvc_arr_raw).all())
    if use_const_rupee:
        bar_deltas = _raw_cd_arr
        norm_flow = np.where(weights > 0.0, np.clip(bar_deltas / np.maximum(1.0, weights), -1.0, 1.0), 0.0)
        cvd_series = np.cumsum(bar_deltas)
    else:
        if use_precomp_bvc and has_real_vol:
            if float(np.max(weights)) > 0.0 and float(np.max(np.abs(_bvc_arr_raw))) > float(np.max(weights)) * 1.05:
                use_precomp_bvc = False
            elif is_index and float(np.max(np.abs(_bvc_arr_raw))) <= float(np.max(rng)) * 1.05 and float(np.max(weights)) > float(np.max(rng)) * 5.0:
                use_precomp_bvc = False
        if use_precomp_bvc:
            bar_deltas = _bvc_arr_raw
            norm_flow = np.where(weights > 0.0, np.clip(bar_deltas / np.maximum(1e-6, weights), -1.0, 1.0), 0.0)
        else:
            bar_deltas = clv * weights
            norm_flow = np.where(weights > 0.0, clv, 0.0)

        _cvd_col_arr = pd.to_numeric(sess_df['cvd'], errors='coerce').to_numpy(dtype=float) if (use_precomp_bvc and 'cvd' in sess_df.columns) else None
        if _cvd_col_arr is not None and np.isfinite(_cvd_col_arr).all():
            cvd_series = _cvd_col_arr - _cvd_col_arr[0] + bar_deltas[0]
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
    n_3bar = min(3, len(norm_flow))
    bvc_3bar_sum = round(float(np.sum(norm_flow[-3:])), 4)
    bvc_3bar_mean = round(bvc_3bar_sum / max(1, n_3bar), 4)
    if hasattr(sess_df.index, 'hour') and len(sess_df) > 0:
        c15_mask = (sess_df.index >= (sess_df.index[-1] - pd.Timedelta(minutes=14)))
        f15_arr = norm_flow[c15_mask]
        bvc_15m_mean = round(float(np.mean(f15_arr)), 4) if len(f15_arr) > 0 else bvc_3bar_mean
    else:
        bvc_15m_mean = bvc_3bar_mean

    session_cvd = float(cvd_series[-1])
    tot_sess_w = float(np.sum(weights))
    bvc_session_ratio = (session_cvd / tot_sess_w) if tot_sess_w > 0.0 else 0.0
    _k_slope = min(3, len(cvd_series) - 1)
    cvd_3_ago = float(cvd_series[-1 - _k_slope])
    cvd_slope3 = float((session_cvd - cvd_3_ago) / max(1, _k_slope))
    _mean_w_k = float(np.mean(weights[-_k_slope:])) if _k_slope > 0 else 1.0
    cvd_slope_ratio = float(np.clip(cvd_slope3 / max(1e-6, _mean_w_k), -1.0, 1.0))
    cvd_day_max = float(np.max(cvd_series))
    cvd_day_min = float(np.min(cvd_series))

    near_cvd_high = bool(session_cvd > 0.0 and cvd_day_max > 0.0 and session_cvd >= (0.90 * cvd_day_max))
    near_cvd_low = bool(session_cvd < 0.0 and cvd_day_min < 0.0 and session_cvd <= (0.90 * cvd_day_min))
    if hasattr(sess_df.index, 'hour') and len(sess_df) > 0:
        c30_mask = (sess_df.index >= (sess_df.index[-1] - pd.Timedelta(minutes=29)))
        cvd_30m = float(np.sum(bar_deltas[c30_mask]))
    else:
        cvd_30m = float(np.sum(bar_deltas[-10:])) if len(bar_deltas) >= 1 else 0.0

    return {
        'eval_bvc': round(eval_bvc, 4),
        'prev_bvc': round(prev_bvc, 4),
        'delta_inflection': delta_inflection,
        'bvc_cum_ratio': round(bvc_cum_ratio, 4),
        'bvc_session_ratio': round(bvc_session_ratio, 4),
        'bvc_3bar_sum': bvc_3bar_sum,
        'bvc_3bar_mean': bvc_3bar_mean,
        'bvc_15m_mean': bvc_15m_mean,
        'session_cvd': round(session_cvd, 2),
        'cvd_slope3': round(cvd_slope3, 2),
        'cvd_slope_ratio': round(cvd_slope_ratio, 4),
        'cvd_30m': round(cvd_30m, 2),
        'cvd_day_max': round(cvd_day_max, 2),
        'cvd_day_min': round(cvd_day_min, 2),
        'near_cvd_high': near_cvd_high,
        'near_cvd_low': near_cvd_low,
        'flow_source': 'const_rupee_1m_proxy' if use_const_rupee else ('precomp_bvc_proxy' if use_precomp_bvc else 'ohlcv_clv_proxy'),
    }


# =========================================================================
# PILLAR 3: WYCKOFF MARKET PROFILE & VWAP ENGINE
# =========================================================================
def compute_volume_profile(df_slice: pd.DataFrame, daily_atr: float = 0.0, is_index: bool = False) -> Dict[str, float]:
    """
    Computes genuine 70% Histogram Volume-at-Price (VAH, VAL, POC), VWAP, and prior-session Value Area
    strictly on closed bars (zero live_bar lookahead, Zero ATR, Zero Gaussian std_dev distortion).
    """
    prof_df = df_slice.iloc[:-1] if len(df_slice) >= 2 else df_slice
    eval_bar = df_slice.iloc[-2] if len(df_slice) >= 2 else df_slice.iloc[-1]
    # Prior-day 70% Histogram Value Area from attrs (populated strictly from prior session) or slice prior dates
    pd_poc = df_slice.attrs.get('pd_poc', None) if hasattr(df_slice, 'attrs') else None
    pd_vah = df_slice.attrs.get('pd_vah', None) if hasattr(df_slice, 'attrs') else None
    pd_val = df_slice.attrs.get('pd_val', None) if hasattr(df_slice, 'attrs') else None
    if (pd_vah is None or pd_val is None) and hasattr(df_slice.index, 'date'):
        cur_d_pd = df_slice.index[-1].date()
        prior_all = df_slice[df_slice.index.date < cur_d_pd]
        if not prior_all.empty:
            p_ds = sorted(list(set(prior_all.index.date)))
            pb = prior_all[prior_all.index.date == p_ds[-1]]
            pb_tp = ((pb['high'] + pb['low'] + pb['close']) / 3.0).astype(float).values
            pb_has_ct = is_index and ('const_turnover' in pb.columns) and float(np.sum(np.maximum(0.0, np.nan_to_num(pb['const_turnover'].astype(float).values, nan=0.0)))) > 0.0
            pb_has_v = ('volume' in pb.columns) and float(np.sum(np.maximum(0.0, np.nan_to_num(pb['volume'].astype(float).values, nan=0.0)))) > 0.0
            if pb_has_ct:
                pb_v = np.maximum(1.0, np.nan_to_num(pb['const_turnover'].astype(float).values, nan=0.0))
            elif pb_has_v:
                pb_v = np.maximum(1.0, np.nan_to_num(pb['volume'].astype(float).values, nan=0.0))
            else:
                pb_v = np.maximum(0.5, (pb['high'] - pb['low']).astype(float).values)
            pd_poc, pd_vah, pd_val = compute_true_vap_70(
                pb_tp, pb_v,
                base_price=float(pb['open'].astype(float).iloc[0]),
                lo_arr=pb['low'].astype(float).values,
                hi_arr=pb['high'].astype(float).values,
            )

    if hasattr(prof_df.index, 'date'):
        cur_d = df_slice.index[-1].date()
        today_closed = prof_df[prof_df.index.date == cur_d]
        if today_closed.empty:
            # Fail-closed (never fabricate vwap=vah=val=poc=eval_close!)
            return {
                'vwap': 0.0, 'vah': 0.0, 'val': 0.0, 'poc': 0.0, 'std_dev': 0.0, 'va_width_pct': 0.0,
                'pd_poc': round(float(pd_poc), 2) if pd_poc is not None else None,
                'pd_vah': round(float(pd_vah), 2) if pd_vah is not None else None,
                'pd_val': round(float(pd_val), 2) if pd_val is not None else None,
            }
        prof_df = today_closed
    tp_all = np.nan_to_num(((prof_df['high'] + prof_df['low'] + prof_df['close']) / 3.0).astype(float).values, nan=0.0, posinf=0.0, neginf=0.0)
    lo_all = np.nan_to_num(prof_df['low'].astype(float).values, nan=0.0, posinf=0.0, neginf=0.0)
    hi_all = np.nan_to_num(prof_df['high'].astype(float).values, nan=0.0, posinf=0.0, neginf=0.0)
    _pv_clean = np.nan_to_num(prof_df['volume'].astype(float).values, nan=0.0, posinf=0.0, neginf=0.0) if ('volume' in prof_df.columns) else np.zeros(len(prof_df), dtype=float)
    _pct_clean = np.nan_to_num(prof_df['const_turnover'].astype(float).values, nan=0.0, posinf=0.0, neginf=0.0) if ('const_turnover' in prof_df.columns) else np.zeros(len(prof_df), dtype=float)
    has_prof_vol = ('volume' in prof_df.columns and float(np.sum(np.maximum(0.0, _pv_clean))) > 0.0)
    if is_index and ('const_turnover' in prof_df.columns) and float(np.sum(np.maximum(0.0, _pct_clean))) > 0.0:
        weights = np.maximum(0.0, _pct_clean)
    elif has_prof_vol:
        weights = np.maximum(0.0, _pv_clean)
    else:
        weights = np.maximum(0.05, np.nan_to_num((prof_df['high'] - prof_df['low']).astype(float).values, nan=0.05, posinf=0.05, neginf=0.05))
    tot_w = float(weights.sum())
    vwap_calc = float((tp_all * weights).sum() / tot_w) if tot_w > 0 else float(np.mean(tp_all[tp_all > 0])) if (tp_all > 0).any() else float(eval_bar['close'])
    _ev_vw_raw = float(eval_bar['vwap']) if ('vwap' in eval_bar and pd.notna(eval_bar['vwap'])) else float('nan')
    vwap = _ev_vw_raw if (np.isfinite(_ev_vw_raw) and _ev_vw_raw > 0.0) else vwap_calc
    variance = max(0.0, float((((tp_all - vwap) ** 2) * weights).sum() / tot_w)) if tot_w > 0 else 0.0
    std_dev = math.sqrt(variance) if variance > 0 else (0.005 * float(eval_bar['close']))
    base_p = float(prof_df['open'].astype(float).iloc[0]) if len(prof_df) > 0 else float(eval_bar['close'])
    if is_index:
        fb_poc, fb_vah, fb_val = compute_true_vap_70(tp_all, weights, base_price=base_p, lo_arr=lo_all, hi_arr=hi_all) if len(tp_all) > 0 else (vwap, round(vwap + 1.28 * std_dev, 2), round(vwap - 1.28 * std_dev, 2))
        true_poc = float(eval_bar['poc']) if ('poc' in eval_bar and pd.notna(eval_bar['poc']) and float(eval_bar['poc']) > 0) else fb_poc
        true_vah = float(eval_bar['vah']) if ('vah' in eval_bar and pd.notna(eval_bar['vah']) and float(eval_bar['vah']) > 0) else fb_vah
        true_val = float(eval_bar['val']) if ('val' in eval_bar and pd.notna(eval_bar['val']) and float(eval_bar['val']) > 0) else fb_val
    else:
        true_poc, true_vah, true_val = compute_true_vap_70(tp_all, weights, base_price=base_p, lo_arr=lo_all, hi_arr=hi_all) if len(tp_all) > 0 else (vwap, round(vwap + 1.28 * std_dev, 2), round(vwap - 1.28 * std_dev, 2))

    va_width_pct = round(((true_vah - true_val) / max(1.0, vwap)) * 100.0, 4) if vwap > 0.0 else 0.0
    return {
        'vwap': round(vwap, 2),
        'vah': round(true_vah, 2),
        'val': round(true_val, 2),
        'poc': round(true_poc, 2),
        'std_dev': round(std_dev, 2),
        'va_width_pct': va_width_pct,
        'pd_poc': round(float(pd_poc), 2) if pd_poc is not None else None,
        'pd_vah': round(float(pd_vah), 2) if pd_vah is not None else None,
        'pd_val': round(float(pd_val), 2) if pd_val is not None else None,
    }


def is_straddle_pinning_chop(atm_info: Dict[str, Any], eval_mins: Optional[int] = None) -> bool:
    """
    Pure ratio straddle pinning check scaled by elapsed session fraction.
    Blocks balanced ATM writing chop at >= 8% * time_frac (no raw 500/2000 contract floor!).
    """
    if not atm_info:
        return False
    ce_oi = float(atm_info.get('ce_oi', 0.0) or 0.0)
    pe_oi = float(atm_info.get('pe_oi', 0.0) or 0.0)
    ce_chg = float(atm_info.get('ce_chg_oi', 0.0) or 0.0)
    pe_chg = float(atm_info.get('pe_chg_oi', 0.0) or 0.0)
    if (not np.isfinite(ce_oi)) or (not np.isfinite(pe_oi)) or (not np.isfinite(ce_chg)) or (not np.isfinite(pe_chg)):
        return False
    if ce_chg <= 0.0 or pe_chg <= 0.0:
        return False
    tot_chg = ce_chg + pe_chg
    prev_tot = max(0.0, (ce_oi - ce_chg) + (pe_oi - pe_chg))
    if prev_tot <= 0.0:
        return False
    em = int(eval_mins) if eval_mins is not None else 630
    time_frac = max(0.25, min(1.0, (float(em) - 555.0) / 180.0))
    return bool((tot_chg / prev_tot) >= (0.08 * time_frac) and (abs(ce_chg - pe_chg) / tot_chg) < 0.15)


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
    g12 = today_cl[mins > 750]
    g13 = today_cl[mins >= 792]  # Aligned with is_aft (eval_mins >= 792)!

    base_1230 = float(pre_1230['close'].iloc[-1]) if not pre_1230.empty else (
        float(g12['open'].iloc[0]) if not g12.empty else float(today_cl['open'].iloc[0])
    )
    # Continuous afternoon anchor (12:30+) — eliminates 13:24 VWAP teleport jump!
    vw_src = g12
    vwap_aft = None
    slab_fuel_aft = None
    if not vw_src.empty:
        hi_v = np.nan_to_num(vw_src['high'].astype(float).values, nan=0.0, posinf=0.0, neginf=0.0)
        lo_v = np.nan_to_num(vw_src['low'].astype(float).values, nan=0.0, posinf=0.0, neginf=0.0)
        cl_v = np.nan_to_num(vw_src['close'].astype(float).values, nan=0.0, posinf=0.0, neginf=0.0)
        tp_v = (hi_v + lo_v + cl_v) / 3.0
        _ct_aft = np.nan_to_num(vw_src['const_turnover'].astype(float).values, nan=0.0, posinf=0.0, neginf=0.0) if ('const_turnover' in vw_src.columns) else np.zeros(len(vw_src), dtype=float)
        _vol_aft = np.nan_to_num(vw_src['volume'].astype(float).values, nan=0.0, posinf=0.0, neginf=0.0) if ('volume' in vw_src.columns) else np.zeros(len(vw_src), dtype=float)
        if is_index and ('const_turnover' in vw_src.columns) and float(np.sum(np.maximum(0.0, _ct_aft))) > 0.0:
            w_v = np.maximum(0.0, _ct_aft)
        else:
            has_v_aft = ('volume' in vw_src.columns and float(np.sum(np.maximum(0.0, _vol_aft))) > 0.0)
            w_v = np.maximum(1.0, _vol_aft) if has_v_aft else np.maximum(0.5, hi_v - lo_v)
        _ws_aft = float(np.sum(w_v))
        _fin_tp = tp_v[tp_v > 0.0]
        vwap_aft = round(float(np.sum(tp_v * w_v) / _ws_aft) if _ws_aft > 0.0 else (float(np.mean(_fin_tp)) if len(_fin_tp) > 0 else 0.0), 2)
        if vwap_aft <= 0.0:
            vwap_aft = None
        if not g13.empty:
            slab_fuel_aft = ((float(g13['high'].max()) - float(g13['low'].min())) / max(1.0, float(cl_v[-1]))) * 100.0

    cvd_aft = None
    if not g12.empty:
        hi_c = g12['high'].astype(float).values
        lo_c = g12['low'].astype(float).values
        cl_c = g12['close'].astype(float).values
        rng_c = np.maximum(1e-6, hi_c - lo_c)
        clv_c = np.clip((2.0 * cl_c - hi_c - lo_c) / rng_c, -1.0, 1.0)
        if is_index and ('const_turnover' in g12.columns) and float(np.sum(np.maximum(0.0, g12['const_turnover'].astype(float).values))) > 0.0:
            w_c = np.maximum(0.0, g12['const_turnover'].astype(float).values)
        else:
            has_v_c = ('volume' in g12.columns and float(np.sum(np.maximum(0.0, g12['volume'].astype(float).values))) > 0.0)
            w_c = np.maximum(0.0, g12['volume'].astype(float).values) if has_v_c else rng_c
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
    n_vwap_aft: Optional[float] = None,
    n_eval_ts: Any = None,
    n_adr_pct: float = 0.80,
) -> Dict[str, Any]:
    """Single source of truth for ratio-based Nifty regime & sync flags across both Live and Backtest."""
    n_cvd = n_cvd if isinstance(n_cvd, dict) else {}
    n_open = float(n_open) if (n_open is not None and np.isfinite(float(n_open)) and float(n_open) > 0.0) else float(n_eval_close)
    n_vwap = float(n_vwap) if (n_vwap is not None and np.isfinite(float(n_vwap)) and float(n_vwap) > 0.0) else float(n_eval_close)
    ref_base = float(n_prior_close) if (n_prior_close is not None and np.isfinite(float(n_prior_close)) and float(n_prior_close) > 0.0) else n_open
    move_pts = n_eval_close - ref_base
    n_pct = round((move_pts / max(1.0, ref_base)) * 100.0, 2)
    n_from_open = round(((n_eval_close - n_open) / max(1.0, n_open)) * 100.0, 2)
    n_above_vwap = bool(n_eval_close > n_vwap)
    n_below_vwap = bool(n_eval_close < n_vwap)
    n_aft_pct = round(((n_eval_close - float(n_base_1230)) / max(1.0, float(n_base_1230))) * 100.0, 2) if (n_base_1230 is not None and float(n_base_1230) > 0.0) else 0.0
    n_aft_above_vwap = bool(n_eval_close >= float(n_vwap_aft)) if (n_vwap_aft is not None and float(n_vwap_aft) > 0.0) else n_above_vwap
    n_aft_below_vwap = bool(n_eval_close <= float(n_vwap_aft)) if (n_vwap_aft is not None and float(n_vwap_aft) > 0.0) else n_below_vwap
    _sess_r = float(n_cvd.get('bvc_session_ratio', 0.0) or 0.0)
    _slope_r = float(n_cvd.get('cvd_slope_ratio', 0.0) or 0.0)
    n_cvd_pos = bool(_sess_r > 0.0 and (_slope_r > 0.0 or n_pct >= 0.40))
    n_cvd_neg = bool(_sess_r < 0.0 and (_slope_r < 0.0 or n_pct <= -0.40))
    _strict_bull_macro = bool(n_above_vwap and _sess_r >= 0.05 and _slope_r > 0.0)
    _strict_bear_macro = bool(n_below_vwap and _sess_r <= -0.05 and _slope_r < 0.0)
    _rng_15m_pct = (float(n_rng_15m) / max(1.0, n_eval_close)) * 100.0
    _exp_15m_pct = max(0.08, float(n_adr_pct if (n_adr_pct and n_adr_pct > 0.0) else 0.80) * 0.16)
    _rng_15m_ratio = round(_rng_15m_pct / _exp_15m_pct, 2)
    _is_frozen = bool(_rng_15m_pct < 0.50 * _exp_15m_pct)
    _is_sideways_regime = bool(_is_frozen or _rng_15m_ratio < 0.65)
    _nifty_gap_pct = round(((n_open - ref_base) / max(1.0, ref_base)) * 100.0, 2)
    reason = 'NIFTY_FROZEN_CHOP' if _is_frozen else ('NIFTY_UPTREND' if n_pct >= 0.30 else ('NIFTY_DOWNTREND' if n_pct <= -0.30 else 'NIFTY_NEUTRAL_CHOP'))
    reg = dict(base_regime) if base_regime else {}
    reg.update({
        'allow_stock_call': bool((not _is_frozen) and (not _strict_bear_macro) and n_above_vwap),
        'allow_stock_put': bool((not _is_frozen) and (not _strict_bull_macro) and n_below_vwap),
        'allow_call': bool((not _is_frozen) and (n_above_vwap or (n_pct >= -0.35 and n_from_open >= 0.0))),
        'allow_put': bool((not _is_frozen) and (n_below_vwap or (n_pct <= 0.35 and n_from_open <= 0.0))),
        'aft_allow_call': bool((not _is_frozen) and n_aft_above_vwap),
        'aft_allow_put': bool((not _is_frozen) and n_aft_below_vwap),
        'reason': reason,
        'move_pts': round(move_pts, 1),
        'nifty_pct': n_pct,
        'nifty_gap_pct': _nifty_gap_pct,
        'nifty_from_open': n_from_open,
        'nifty_aft_pct': n_aft_pct,
        'nifty_spot': round(n_eval_close, 2),
        'nifty_15m_range': round(n_rng_15m, 1),
        'nifty_rng_15m_ratio': _rng_15m_ratio,
        'is_nifty_frozen': _is_frozen,
        'is_sideways_regime': _is_sideways_regime,
        'nifty_vwap': round(n_vwap, 2),
        'nifty_vwap_aft': round(float(n_vwap_aft), 2) if (n_vwap_aft is not None and float(n_vwap_aft) > 0.0) else round(n_vwap, 2),
        'nifty_above_vwap': n_above_vwap,
        'nifty_below_vwap': n_below_vwap,
        'nifty_aft_above_vwap': n_aft_above_vwap,
        'nifty_aft_below_vwap': n_aft_below_vwap,
        'nifty_cvd_pos': n_cvd_pos,
        'nifty_cvd_neg': n_cvd_neg,
        'eval_ts': n_eval_ts,
    })
    return reg


# =========================================================================
# MODULE 1: DEDICATED 5-PILLAR INSTITUTIONAL STOCK ENGINE (216 F&O STOCKS)
# =========================================================================
def _compute_graduated_p4_score(oi_score: float, fut_bonus: float = 0.0) -> float:
    """Real NSE Derivatives Pillar-4 score (0.0-45.0): Option Chain (0-30) + Futures OI buildup/unwinding (0-15). Zero fake base!"""
    try:
        oi_f = float(oi_score)
        fb_f = float(fut_bonus)
    except Exception:
        return 0.0
    if (not np.isfinite(oi_f)) or (not np.isfinite(fb_f)):
        return 0.0
    return round(min(45.0, max(0.0, max(0.0, oi_f) + max(0.0, fb_f))), 2)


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


def compute_pre_signal_exhaustion(
    eval_close: float,
    day_open: float,
    day_high: float,
    day_low: float,
    ref_close_base: float,
    direction: str,
    adr_pct: float,
    is_index: bool = False,
) -> Dict[str, Any]:
    """Strictly causal exhaustion diagnostics measured up to closed eval_bar."""
    dir_u = str(direction).upper().strip()
    dir_sgn = 1.0 if dir_u == 'CALL' else -1.0
    ev_c = float(eval_close)
    d_open = float(day_open) if (day_open and float(day_open) > 0.0) else ev_c
    d_hi = float(day_high) if (day_high and float(day_high) > 0.0) else ev_c
    d_lo = float(day_low) if (day_low and float(day_low) > 0.0) else ev_c
    prev_c = float(ref_close_base) if (ref_close_base and float(ref_close_base) > 0.0) else d_open

    day_rng = max(0.0, d_hi - d_lo)
    raw_pos = ((ev_c - d_lo) / day_rng) if day_rng > 1e-6 else 0.5
    raw_pos = max(0.0, min(1.0, raw_pos))
    pos_chase = raw_pos if dir_u == 'CALL' else (1.0 - raw_pos)

    move_from_open_pct = ((ev_c - d_open) / max(1.0, d_open)) * 100.0
    move_from_prev_pct = ((ev_c - prev_c) / max(1.0, prev_c)) * 100.0
    gap_pct = ((d_open - prev_c) / max(1.0, prev_c)) * 100.0
    pre_move_pct = max(0.0, dir_sgn * move_from_prev_pct, dir_sgn * move_from_open_pct)

    adr_safe = max(0.40 if is_index else 0.50, float(adr_pct if (adr_pct and np.isfinite(float(adr_pct)) and float(adr_pct) > 0.0) else (0.80 if is_index else 2.2)))
    pre_move_adr_ratio = pre_move_pct / adr_safe
    is_extended_move = bool(pre_move_adr_ratio >= 0.50 or pre_move_pct >= (0.40 if is_index else 1.20))

    return {
        'pos_in_day_range': round(raw_pos, 3),
        'pos_chase': round(pos_chase, 3),
        'gap_pct': round(gap_pct, 2),
        'move_from_open_pct': round(move_from_open_pct, 2),
        'move_from_prev_pct': round(move_from_prev_pct, 2),
        'pre_move_pct': round(pre_move_pct, 2),
        'pre_move_adr_ratio': round(pre_move_adr_ratio, 3),
        'is_extended_move': is_extended_move,
    }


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
    _clear_rejection(sym_clean)
    if sym_clean in INDEX_NAMES:
        return _reject(sym_clean, 'INDEX_SYMBOL')
    if df_slice is None or len(df_slice) < 5:
        return _reject(sym_clean, 'NO_DATA')
    if hasattr(df_slice, 'attrs') and df_slice.attrs.get('is_stale_lag', False):
        return _reject(sym_clean, 'STALE_BARS')

    eval_bar = df_slice.iloc[-2]
    live_bar = df_slice.iloc[-1]
    comp_bars = df_slice.iloc[:-2].tail(min(8, len(df_slice) - 2))
    if len(comp_bars) < 3:
        return _reject(sym_clean, 'TOO_FEW_BARS')

    eval_close = float(eval_bar['close'])
    eval_vol = float(eval_bar.get('volume', 0.0))

    live_q_spot = float(live_q.get('live_spot', 0.0) or 0.0) if isinstance(live_q, dict) else 0.0
    _lso_ok = (live_spot_override is not None and np.isfinite(float(live_spot_override)) and float(live_spot_override) > 0.0)
    live_spot = float(live_spot_override) if _lso_ok else (live_q_spot if (np.isfinite(live_q_spot) and live_q_spot > 0.0) else float(live_bar['close']))

    # Price Floor (Spot >= Rs 400 eliminates low-price high-lot spread traps like BANKINDIA; OOS PF 1.32 -> 1.79)
    min_stk_price = max(400.0, float(MIN_STOCK_PRICE))
    if (not np.isfinite(live_spot)) or live_spot < min_stk_price:
        return _reject(sym_clean, 'PRICE_BELOW_400')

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
    pct_day_open = round(((eval_close - day_open) / day_open) * 100.0, 2) if (np.isfinite(day_open) and day_open > 0.0) else 0.0
    pct_change = float(pct_change_override) if pct_change_override is not None else (round(((eval_close - ref_close_base) / ref_close_base) * 100.0, 2) if (np.isfinite(ref_close_base) and ref_close_base > 0.0) else 0.0)

    # Opening Range High/Low (first 10 closed 3m bars = 09:15-09:45)
    if hasattr(df_slice.index, 'date') and len(closed_today) >= 10:
        orh_30m = float(closed_today.iloc[:10]['high'].max())
        orl_30m = float(closed_today.iloc[:10]['low'].min())
    else:
        orh_30m = day_high_prior
        orl_30m = day_low_prior

    # Multi-Session Cash Chart Key Levels (PDH, PDL, 3-Day Swing High/Low)
    pdh = df_slice.attrs.get('pdh', None) if hasattr(df_slice, 'attrs') else None
    pdl = df_slice.attrs.get('pdl', None) if hasattr(df_slice, 'attrs') else None
    prior_3d_high = df_slice.attrs.get('prior_3d_high', None) if hasattr(df_slice, 'attrs') else None
    prior_3d_low = df_slice.attrs.get('prior_3d_low', None) if hasattr(df_slice, 'attrs') else None

    def _pos_finite(v) -> bool:
        try:
            fv = float(v)
            return bool(np.isfinite(fv) and fv > 0.0)
        except Exception:
            return False

    if (not _pos_finite(pdh) or not _pos_finite(pdl)) and hasattr(df_slice.index, 'date'):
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
    # GATE 1 (S11 — 60d TRN/VAL/HLD + DELAY VERIFIED): ORB15 BREAK -> RETEST -> RECLAIM
    # + TOP-5 CAUSAL OPENING 15M RVOL ("STOCKS IN PLAY")
    # Replaces proven-choppy Near DH/DL & DRY RVOL filters.
    # =========================================================================
    turnover_cr = (eval_close * eval_vol) / 1e7
    closed_for_t15 = df_slice.iloc[:-1]
    if hasattr(df_slice.index, 'hour') and len(closed_for_t15) > 0:
        eval_ts_t = df_slice.index[-2]
        cutoff_15m = eval_ts_t - pd.Timedelta(minutes=14)
        w15 = closed_for_t15[closed_for_t15.index >= cutoff_15m]
        turnover_15m = float((w15['close'].astype(float) * w15['volume'].astype(float)).sum() / 1e7) if not w15.empty else turnover_cr
        eval_mins = int(eval_ts_t.hour) * 60 + int(eval_ts_t.minute)
    else:
        bars_5_turnover = [
            (float(df_slice.iloc[idx_b].get('close', 0.0)) * float(df_slice.iloc[idx_b].get('volume', 0.0))) / 1e7
            for idx_b in range(max(0, len(df_slice) - 6), len(df_slice) - 1)
        ]
        turnover_15m = float(sum(bars_5_turnover)) if bars_5_turnover else turnover_cr
        eval_mins = 600

    # Morning-only stock window (09:30-10:40 IST, matches screener cutoff); afternoon stocks disabled
    if eval_mins < 570 or eval_mins > 640:
        return _reject(sym_clean, 'OUTSIDE_STOCK_WINDOW_0930_1040')
    if not hasattr(df_slice.index, 'hour') or not hasattr(df_slice.index, 'date'):
        return _reject(sym_clean, 'BAD_INDEX')

    # Fail-closed split-glitch guards
    if bool(df_slice.attrs.get('is_split_glitch', False)) if hasattr(df_slice, 'attrs') else False:
        return _reject(sym_clean, 'SPLIT_GLITCH')
    if ref_close_base > 0.0 and day_open > 0.0 and (abs(day_open - ref_close_base) / ref_close_base >= 0.18):
        return _reject(sym_clean, 'GAP_OVER_18PCT')

    # Active Nifty frozen-chop gate (previously dead flag!)
    if nifty_regime.get('is_nifty_frozen', False) is True:
        return _reject(sym_clean, 'NIFTY_FROZEN_CHOP')

    # Pure execution-capacity ratio relative to 1-lot notional (fail-closed if official lot missing!)
    _stk_lot_sz = float(get_symbol_lot_size(sym_clean) or 0.0)
    if _stk_lot_sz <= 0.0:
        return _reject(sym_clean, 'MISSING_OFFICIAL_LOT_SIZE')
    _stk_lot_notional = max(1.0, eval_close * _stk_lot_sz)
    _t15_rs = turnover_15m * 1e7
    if (_t15_rs / _stk_lot_notional) < 25.0:
        return _reject(sym_clean, 'LOW_15M_TURNOVER_CAPACITY_RATIO')

    today_date = df_slice.index[-1].date()
    closed_today_s11 = df_slice[(df_slice.index.date == today_date)].iloc[:-1]
    if len(closed_today_s11) < 5:
        return _reject(sym_clean, 'TOO_FEW_TODAY_BARS')
    ct_mins = closed_today_s11.index.hour * 60 + closed_today_s11.index.minute
    or_bars = closed_today_s11[(ct_mins >= 555) & (ct_mins < 570)] # strictly 09:15-09:29:59 (works for 3m & 5m feeds)
    post_or_bars = closed_today_s11[ct_mins >= 570] # strictly closed bars from 09:30 onward
    # Require >=4 OR bars (on 3m) or >=3 (on 5m), and >=3 post-OR bars
    _is_3m_or = (detect_bar_minutes(df_slice) <= 3.5)
    _min_or_slots = 4 if _is_3m_or else 3
    if len(or_bars) < _min_or_slots or len(post_or_bars) < 3:
        return _reject(sym_clean, 'TOO_FEW_OR_BARS')

    or_hi = float(or_bars['high'].max())
    or_lo = float(or_bars['low'].min())
    if or_hi <= 0.0 or or_lo <= 0.0 or or_hi <= or_lo:
        return _reject(sym_clean, 'BAD_OPENING_RANGE')
    or_mid = 0.5 * (or_hi + or_lo)
    coil_span_pct = ((or_hi - or_lo) / max(1.0, eval_close)) * 100.0
    _adr_raw = df_slice.attrs.get('adr_pct', None) if hasattr(df_slice, 'attrs') else None
    try:
        _adr_pct = float(_adr_raw) if (_adr_raw is not None and np.isfinite(float(_adr_raw)) and float(_adr_raw) > 0.0) else 2.2
    except Exception:
        _adr_pct = 2.2
    # Ratio OR-width guard vs prior ADR (rejects dead micro-ranges & exhausted blowoff openings)
    if coil_span_pct < (0.15 * _adr_pct) or coil_span_pct > (0.85 * _adr_pct):
        return _reject(sym_clean, 'OR_WIDTH_ADR_RATIO_OUT_OF_BAND')

    # Historical 15m turnover ratio for same time-of-day window (zero free points when prior rows unavailable!)
    _t15_ratio = 0.0
    _prior_all_t15 = df_slice[df_slice.index.date < today_date] if hasattr(df_slice.index, 'date') else pd.DataFrame()
    if not _prior_all_t15.empty:
        _pm_t = _prior_all_t15.index.hour * 60 + _prior_all_t15.index.minute
        _h_t15 = []
        for _pdt in sorted(set(_prior_all_t15.index.date))[-10:]:
            _pw = _prior_all_t15[(_prior_all_t15.index.date == _pdt) & (_pm_t >= eval_mins - 14) & (_pm_t <= eval_mins)]
            if not _pw.empty:
                _tv = float((_pw['close'].astype(float) * _pw['volume'].astype(float)).sum())
                if _tv > 0.0:
                    _h_t15.append(_tv)
        if len(_h_t15) >= 2 and float(np.median(_h_t15)) > 0.0:
            _t15_ratio = _t15_rs / float(np.median(_h_t15))
            if _t15_ratio < 1.50:
                return _reject(sym_clean, 'LOW_15M_TURNOVER_RATIO')

    # Robust per-slot median Opening 15m RVOL (immune to 1-bar opening block deals like 34.85x!)
    attr_or_rv = df_slice.attrs.get('open_15m_rvol', None) if hasattr(df_slice, 'attrs') else None
    if attr_or_rv is not None and np.isfinite(float(attr_or_rv)) and float(attr_or_rv) > 0.0:
        open_15m_rvol = round(float(attr_or_rv), 2)
    else:
        prior_df_s11 = df_slice[df_slice.index.date < today_date]
        corp_dt_s11 = detect_latest_corp_action_date(prior_df_s11, gap_thresh=0.18) if not prior_df_s11.empty else None
        if corp_dt_s11 is not None:
            prior_df_s11 = prior_df_s11[prior_df_s11.index.date >= corp_dt_s11]
        _t_or_map = or_bars.groupby(or_bars.index.strftime('%H:%M'))['volume'].sum().to_dict()
        if sum(1 for v in _t_or_map.values() if float(v or 0.0) > 0.0) >= _min_or_slots and (not prior_df_s11.empty):
            _p_or_all = prior_df_s11[((prior_df_s11.index.hour * 60 + prior_df_s11.index.minute) >= 555) & ((prior_df_s11.index.hour * 60 + prior_df_s11.index.minute) < 570)].copy()
            _slot_ratios = []
            if not _p_or_all.empty:
                _p_or_all['_slot'] = _p_or_all.index.strftime('%H:%M')
                _p_or_all['_vnz'] = pd.to_numeric(_p_or_all['volume'], errors='coerce').replace(0.0, np.nan)
                for _sl, _tv_r in _t_or_map.items():
                    _tv_f = float(_tv_r or 0.0)
                    _h_vals = _p_or_all.loc[_p_or_all['_slot'] == _sl, '_vnz'].dropna()
                    if _tv_f > 0.0 and len(_h_vals) >= 2:
                        _med_p = float(_h_vals.median())
                        if _med_p > 0.0:
                            _slot_ratios.append(_tv_f / _med_p)
            if len(_slot_ratios) >= _min_or_slots:
                open_15m_rvol = round(float(np.median(_slot_ratios)), 2)
            else:
                return _reject(sym_clean, 'NO_RVOL_HISTORY')
        else:
            return _reject(sym_clean, 'NO_OR_VOLUME')

    if open_15m_rvol < 2.0:
        return _reject(sym_clean, 'OPEN_RVOL_BELOW_2')
    real_rvol = open_15m_rvol

    # Market Profile VWAP / VAH / VAL / POC (closed bars only, range-distributed, fail-closed!)
    prof = compute_volume_profile(df_slice, is_index=False)
    vwap = prof['vwap']
    vah = prof['vah']
    val = prof['val']
    poc = prof['poc']
    if vwap <= 0.0 or vah <= 0.0 or val <= 0.0 or poc <= 0.0:
        return _reject(sym_clean, 'INVALID_VOLUME_PROFILE')
    _va_tol_stk = 0.10 * max(0.0, vah - val)

    # Contiguous prev_bar & NIFTY timestamp alignment guard
    eval_ts_s11 = post_or_bars.index[-1]
    prev_bar = post_or_bars.iloc[-2]
    if (eval_ts_s11 - prev_bar.name).total_seconds() > 240.0:
        return _reject(sym_clean, 'NON_CONTIGUOUS_PREV_BAR')
    _n_ev_ts = nifty_regime.get('eval_ts')
    if _n_ev_ts is not None and abs((eval_ts_s11 - _n_ev_ts).total_seconds()) > 240.0:
        return _reject(sym_clean, 'NIFTY_STOCK_TS_MISMATCH')

    # Lane 1: S11 Exact Causal State (includes prev_bar in invalidation check + OR-ratio retest tol + reclaim candle & volume!)
    prev_close = float(prev_bar['close'])
    prev_low = float(prev_bar['low'])
    prev_high = float(prev_bar['high'])
    or_rng_s11 = or_hi - or_lo
    tol = max(0.0008, min(0.0035, 0.20 * (or_rng_s11 / max(1.0, or_hi))))
    s11_retest_floor_c = or_hi - (0.35 * or_rng_s11)
    s11_retest_ceil_p = or_lo + (0.35 * or_rng_s11)

    _ev_open_r = float(eval_bar['open'])
    _ev_high_r = float(eval_bar['high'])
    _ev_low_r = float(eval_bar['low'])
    _ev_rng_r = max(1e-6, _ev_high_r - _ev_low_r)
    _ev_bp_r = (eval_close - _ev_low_r) / _ev_rng_r
    _ev_body_r = abs(eval_close - _ev_open_r) / _ev_rng_r

    # Compare against zero-masked post-open 30m MEDIAN volume (requires >= 3 prior post-OR bars, not 2!)
    _prior_post_or = post_or_bars.iloc[:-1]
    if len(_prior_post_or) >= 3:
        if hasattr(_prior_post_or.index, 'hour'):
            _p30_cut = eval_bar.name - pd.Timedelta(minutes=30)
            _p30_w = _prior_post_or[_prior_post_or.index >= _p30_cut]
            _vol_src = _p30_w['volume'].astype(float) if len(_p30_w) >= 3 else _prior_post_or['volume'].astype(float)
        else:
            _vol_src = _prior_post_or.tail(10)['volume'].astype(float)
        _vol_nz = _vol_src.replace(0.0, np.nan).dropna()
        _prior_vol_med = float(_vol_nz.median()) if len(_vol_nz) >= 3 else 0.0
        _run_brv_ok = (np.isfinite(eval_vol) and np.isfinite(_prior_vol_med) and _prior_vol_med > 0.0 and eval_vol > 0.0 and (eval_vol >= 1.20 * _prior_vol_med))
    else:
        _run_brv_ok = False

    if len(post_or_bars) >= 4:
        # Include prev_bar so post-breakout crashes are NEVER skipped!
        prior_all_s11 = post_or_bars.iloc[:-1].tail(6)
        _c_arr_s11 = prior_all_s11['close'].astype(float).to_numpy()
        _call_bo_idxs = np.where(_c_arr_s11 > or_hi)[0]
        _put_bo_idxs = np.where(_c_arr_s11 < or_lo)[0]
        _call_still_valid = (len(_call_bo_idxs) > 0) and (float(np.min(_c_arr_s11[_call_bo_idxs[-1]:])) >= (or_hi * (1.0 - tol)))
        _put_still_valid = (len(_put_bo_idxs) > 0) and (float(np.max(_c_arr_s11[_put_bo_idxs[-1]:])) <= (or_lo * (1.0 + tol)))
        s11_call_ok = (
            _call_still_valid
            and (s11_retest_floor_c <= prev_low <= or_hi * (1.0 + tol))
            and (eval_close > or_hi)
            and (eval_close > prev_close)
            and (eval_close > _ev_open_r)
            and (_ev_bp_r >= 0.60)
            and (eval_close > vwap)
            and _run_brv_ok
        )
        s11_put_ok = (
            _put_still_valid
            and (or_lo * (1.0 - tol) <= prev_high <= s11_retest_ceil_p)
            and (eval_close < or_lo)
            and (eval_close < prev_close)
            and (eval_close < _ev_open_r)
            and (_ev_bp_r <= 0.40)
            and (eval_close < vwap)
            and _run_brv_ok
        )
    else:
        s11_call_ok = False
        s11_put_ok = False

    # Lane 2: ORB15_RUNAWAY_CONT (ADR-relative extension cap instead of fixed 2.5%!)
    _ext_or_hi_adr = (((eval_close - or_hi) / max(1.0, or_hi)) * 100.0) / max(0.5, _adr_pct)
    _ext_or_lo_adr = (((or_lo - eval_close) / max(1.0, or_lo)) * 100.0) / max(0.5, _adr_pct)
    run_call_ok = (
        (open_15m_rvol >= 3.0)
        and _run_brv_ok
        and (prev_close > or_hi)
        and (eval_close > or_hi)
        and (_ext_or_hi_adr <= 1.10)
        and (eval_close > prev_close)
        and (eval_close > vwap)
        and (eval_close > _ev_open_r)
        and (_ev_bp_r >= 0.65)
        and (_ev_body_r >= 0.50)
    )
    run_put_ok = (
        (open_15m_rvol >= 3.0)
        and _run_brv_ok
        and (prev_close < or_lo)
        and (eval_close < or_lo)
        and (_ext_or_lo_adr <= 1.10)
        and (eval_close < prev_close)
        and (eval_close < vwap)
        and (eval_close < _ev_open_r)
        and (_ev_bp_r <= 0.35)
        and (_ev_body_r >= 0.50)
    )

    dir_setup_mode = {}
    if s11_call_ok:
        dir_setup_mode['CALL'] = 'ORB15_RECLAIM_S11'
    elif ENABLE_RUNAWAY_LANE and run_call_ok:
        dir_setup_mode['CALL'] = 'ORB15_RUNAWAY_CONT'
    if s11_put_ok:
        dir_setup_mode['PUT'] = 'ORB15_RECLAIM_S11'
    elif ENABLE_RUNAWAY_LANE and run_put_ok:
        dir_setup_mode['PUT'] = 'ORB15_RUNAWAY_CONT'

    if target_direction:
        if target_direction not in dir_setup_mode:
            return _reject(sym_clean, 'NO_SETUP_FOR_DIRECTION')
        directions_to_test = [target_direction]
    else:
        directions_to_test = list(dir_setup_mode.keys())
    if not directions_to_test:
        return _reject(sym_clean, 'NO_ORB_SETUP')

    # Structural OR-Mid SL clamped [0.50%, 1.00%]
    raw_or_dist = abs(eval_close - or_mid) / max(1.0, eval_close)
    risk_pct = round(max(0.0050, min(0.0100, raw_or_dist)), 4)
    # Zero-free-base Pillar 1 ratio score (0 - 20 pts; real NSE derivatives Pillar 4 carries 45 pts!)
    p1_score = round(min(20.0, min(12.0, (open_15m_rvol / 4.0) * 12.0) + min(8.0, (_t15_ratio / 2.5) * 8.0)), 2)
    nifty_pct = float(nifty_regime['nifty_pct']) if nifty_regime.get('nifty_pct') is not None else 0.0
    rel_alpha_pct = pct_change - nifty_pct

    # Pillar 2 CVD (strict directional hard gate enforced inside loop!)
    cvd_data = compute_real_session_cvd(df_slice, is_index=False)
    eval_bvc = float(cvd_data['eval_bvc'])
    _sess_bvc_r = float(cvd_data.get('bvc_session_ratio', 0.0) or 0.0)
    _bvc_5b_r = float(cvd_data.get('bvc_cum_ratio', 0.0) or 0.0)
    _cvd_slope_r = float(cvd_data.get('cvd_slope_ratio', 0.0) or 0.0)
    vwap_dist_pct = ((eval_close - vwap) / max(1.0, vwap)) * 100.0
    _vw_ext_adr = abs(vwap_dist_pct) / max(0.5, _adr_pct)

    for direction in directions_to_test:
        _sgn = 1.0 if direction == 'CALL' else -1.0
        # FORENSIC EXHAUSTION & GAP-TRAP HARD VETOES (kills 79.2% reversal top-chasing & 30-41% WR gap-dn PUT bleeds!)
        exh = compute_pre_signal_exhaustion(
            eval_close=eval_close,
            day_open=day_open,
            day_high=day_high,
            day_low=day_low,
            ref_close_base=ref_close_base,
            direction=direction,
            adr_pct=_adr_pct,
            is_index=False,
        )
        if direction == 'PUT' and exh['gap_pct'] <= -1.50:
            _reject(sym_clean, f"PANIC_GAP_DOWN_NO_PUT_CHASE ({exh['gap_pct']:.2f}%)")
            continue
        _pre_move_cap = min(1.80, 0.70 * _adr_pct)
        if exh['pre_move_pct'] > _pre_move_cap:
            _reject(sym_clean, f"EXHAUSTION_PREMOVE_OVER_CAP ({exh['pre_move_pct']:.2f}% > {_pre_move_cap:.2f}%)")
            continue
        _pos_cap = 0.85 if (coil_span_pct <= 0.40 * _adr_pct) else 0.80
        _pos_exh_armed = (exh['pre_move_pct'] >= 1.00 or exh['pre_move_adr_ratio'] >= 0.40)
        if _pos_exh_armed and exh['pos_chase'] > _pos_cap:
            _reject(sym_clean, f"EXHAUSTION_POS_IN_DAY_RANGE ({exh['pos_chase']:.2f} > {_pos_cap:.2f}, pre={exh['pre_move_pct']:.2f}%)")
            continue

        # PILLAR 2 HARD GATE (bar_close_location_proxy CLV; recent 5-bar + slope avoids 09:15 wick distortion!)
        _dir_bvc = _sgn * eval_bvc
        _dir_5b = _sgn * _bvc_5b_r
        _dir_slope = _sgn * _cvd_slope_r
        if not (_dir_bvc >= 0.15 and _dir_5b >= 0.05 and _dir_slope >= 0.05):
            _reject(sym_clean, f'P2_CVD_DELTA_FAIL_{direction}')
            continue

        # PILLAR 3 HARD GATE: Wyckoff Market Profile Value Area Acceptance (VA-width ratio tolerance!)
        if direction == 'CALL':
            if vah <= 0.0 or poc <= 0.0 or eval_close < (vah - _va_tol_stk) or eval_close < poc:
                _reject(sym_clean, 'P3_VALUE_AREA_FAIL_CALL')
                continue
        else:
            if val <= 0.0 or poc <= 0.0 or eval_close > (val + _va_tol_stk) or eval_close > poc:
                _reject(sym_clean, 'P3_VALUE_AREA_FAIL_PUT')
                continue

        # Pillar 3 ADR-relative anti-chase ceiling
        _max_vw_adr = 0.95 if dir_setup_mode.get(direction) == 'ORB15_RUNAWAY_CONT' else 0.75
        if _vw_ext_adr > _max_vw_adr:
            _reject(sym_clean, 'VWAP_EXTENSION_CAP')
            continue

        # Gate 3 active Nifty regime & VWAP alignment (uses allow_stock_call/put!)
        if direction == 'CALL' and (nifty_regime.get('allow_stock_call') is not True):
            _reject(sym_clean, 'NIFTY_REGIME_BLOCK_CALL')
            continue
        if direction == 'PUT' and (nifty_regime.get('allow_stock_put') is not True):
            _reject(sym_clean, 'NIFTY_REGIME_BLOCK_PUT')
            continue

        # RUNAWAY uses tighter structural invalidation behind max(prev_low, vwap) / min(prev_high, vwap)
        if dir_setup_mode.get(direction) == 'ORB15_RUNAWAY_CONT':
            _ref_inv = max(prev_low, vwap) if direction == 'CALL' else min(prev_high, vwap)
            _dir_risk_pct = round(max(0.0050, min(0.0100, abs(eval_close - _ref_inv) / max(1.0, eval_close))), 4)
        else:
            _dir_risk_pct = risk_pct

        # Pillar 1 live_spot confirmation + ±0.35R anti-chase ratio band (never spend >35% of 1R chasing!)
        if (not np.isfinite(live_spot)) or live_spot <= 0.0:
            _reject(sym_clean, 'INVALID_LIVE_SPOT')
            continue
        _max_chase_frac = 0.35 * _dir_risk_pct
        if not df_slice.attrs.get('has_synthetic_forming_bar', False):
            if live_spot < (eval_close * (1.0 - _max_chase_frac)) or live_spot > (eval_close * (1.0 + _max_chase_frac)):
                _reject(sym_clean, 'LIVE_SPOT_CHASE_OUT_OF_BAND')
                continue
            if direction == 'CALL' and (live_spot <= or_hi or live_spot <= vwap):
                _reject(sym_clean, 'LIVE_SPOT_BACK_INSIDE_CALL')
                continue
            if direction == 'PUT' and (live_spot >= or_lo or live_spot >= vwap):
                _reject(sym_clean, 'LIVE_SPOT_BACK_INSIDE_PUT')
                continue

        # Pillar 2 (0 - 15 pts: OHLCV CLV proxy capped low!) & Pillar 3 (0 - 20 pts: ZERO candle body ratio!)
        p2_score = round(min(15.0, max(0.0, _dir_bvc * 9.0 + max(0.0, _dir_5b) * 9.0 + max(0.0, _dir_slope) * 9.0)), 2)
        _dir_rel_alpha = max(0.0, _sgn * rel_alpha_pct)
        _va_w_stk = max(1e-6, vah - val)
        _va_clr_stk = ((eval_close - vah) / _va_w_stk) if direction == 'CALL' else ((val - eval_close) / _va_w_stk)
        _va_clr_pts = max(0.0, min(5.0, 2.5 + _va_clr_stk * 4.0))
        p3_score = round(min(20.0, max(0.0, (1.0 - min(1.0, max(0.0, _vw_ext_adr - 0.25))) * 11.0 + _va_clr_pts + min(4.0, _dir_rel_alpha * 2.0))), 2)

        # GATE 5 (pre-G4 fast fail): ADR-relative exhaustion + active _passes_gate5_candle call!
        eval_open_g5 = float(eval_bar['open'])
        eval_high = float(eval_bar['high'])
        eval_low = float(eval_bar['low'])
        _bar_rng_g5 = max(0.01, eval_high - eval_low)
        if (_bar_rng_g5 / max(1.0, eval_close) * 100.0) > (0.65 * _adr_pct):
            _reject(sym_clean, 'BAR_RANGE_ADR_EXHAUSTION')
            continue
        _is_run_g5 = (dir_setup_mode.get(direction) == 'ORB15_RUNAWAY_CONT')
        if not _passes_gate5_candle(
            direction=direction,
            eval_open=eval_open_g5,
            eval_high=eval_high,
            eval_low=eval_low,
            eval_close=eval_close,
            bar_rng=_bar_rng_g5,
            range_expansion=1.20 if _run_brv_ok else 1.0,
            body_ratio=_ev_body_r,
            is_breakout=_is_run_g5,
            is_vwap_pullback=False,
            min_impulse_rng=0.0,
            collapse_mult=0.992,
            spike_mult=1.008,
            is_prebreakout=(not _is_run_g5),
            coil_mid=or_mid,
        ):
            _reject(sym_clean, f'GATE5_CANDLE_FAIL_{direction}')
            continue
        p5_score = round(min(5.0, max(0.0, (_ev_body_r * 3.0) + (2.0 if coil_span_pct <= 0.55 * _adr_pct else 1.0))), 2)

        # Phase-1 fast-fail: save Akamai budget if even max P4 (45.0) cannot reach INSTITUTIONAL_STOCK_THRESHOLD!
        if skip_gate4 and (p1_score + p2_score + p3_score + 45.0) < INSTITUTIONAL_STOCK_THRESHOLD:
            _reject(sym_clean, f'MAX_POSSIBLE_SCORE_BELOW_{int(INSTITUTIONAL_STOCK_THRESHOLD)} ({p1_score + p2_score + p3_score + 45.0:.1f})')
            continue

        # ---------------------------------------------------------------------
        # GATE 4 (100% DATA): LIVE OPTION CHAIN OI CONFLUENCE & 2R RUNWAY
        # ---------------------------------------------------------------------
        target_dist = round(eval_close * (2.0 * _dir_risk_pct), 2)
        target_price = (eval_close + target_dist) if direction == 'CALL' else (eval_close - target_dist)

        if opt_override is not None:
            opt = opt_override
        elif skip_gate4:
            opt = {'is_live_chain_verified': False, 'is_liquid': True, 'oi_score': 0.0, 'atm_info': {}, 'phase1_only': True}
        else:
            if getattr(data_feed, 'is_backtest', False):
                opt = data_feed.compute_option_pricing(
                    spot_price=eval_close,
                    direction=direction,
                    symbol=sym_clean,
                    target_price=target_price,
                    is_index=False,
                    daily_atr=0.0,
                    spot_prior_close=ref_close_base,
                    risk_pct=_dir_risk_pct,
                    is_extended_move=exh['is_extended_move']
                )
            else:
                opt = data_feed.compute_option_pricing(
                    spot_price=eval_close,
                    direction=direction,
                    symbol=sym_clean,
                    target_price=target_price,
                    is_index=False,
                    daily_atr=0.0,
                    risk_pct=_dir_risk_pct,
                    eval_mins=eval_mins,
                    is_extended_move=exh['is_extended_move'],
                    intraday_move_pct=pct_day_open
                )

        if not opt or not opt.get('is_liquid', False):
            _reject(sym_clean, f"G4 {(opt or {}).get('rejected_reason', 'NO_OPTION_DATA')}")
            continue
        # Re-verify real-time NSE Option Chain spot still holds beyond OR & VWAP within ±0.35R chase!
        _opt_spot_s = float(opt.get('live_spot') or 0.0)
        if (not skip_gate4) and (not getattr(data_feed, 'is_backtest', False)) and (opt_override is None) and _opt_spot_s <= 0.0:
            _reject(sym_clean, 'MISSING_NSE_OC_LIVE_SPOT')
            continue
        if (not skip_gate4) and _opt_spot_s > 0.0:
            if _opt_spot_s < (eval_close * (1.0 - _max_chase_frac)) or _opt_spot_s > (eval_close * (1.0 + _max_chase_frac)):
                _reject(sym_clean, 'NSE_SPOT_CHASE_OUT_OF_BAND')
                continue
            if (abs(_opt_spot_s - vwap) / max(1e-6, vwap * (_adr_pct / 100.0))) > _max_vw_adr:
                _reject(sym_clean, 'NSE_SPOT_VWAP_EXTENSION_CAP')
                continue
            if direction == 'CALL' and (_opt_spot_s <= or_hi or _opt_spot_s <= vwap):
                _reject(sym_clean, 'NSE_SPOT_BACK_INSIDE_CALL')
                continue
            if direction == 'PUT' and (_opt_spot_s >= or_lo or _opt_spot_s >= vwap):
                _reject(sym_clean, 'NSE_SPOT_BACK_INSIDE_PUT')
                continue
        # Re-check OI 2R runway if post-clamp effective spot SL widened/shifted from structural _dir_risk_pct! (Straddle pinning already enforced inside get_live_dual_oi_confluence)
        _eff_sl_pct = float(opt.get('eff_spot_sl_pct') or _dir_risk_pct)
        if (not skip_gate4) and (opt_override is None) and (not getattr(data_feed, 'is_backtest', False)) and _opt_spot_s > 0.0 and abs(_eff_sl_pct - _dir_risk_pct) > 0.0008 and hasattr(data_feed, 'get_live_dual_oi_confluence'):
            _true_2r_s = _opt_spot_s * (1.0 + _sgn * 2.0 * _eff_sl_pct)
            _oi_rechk = data_feed.get_live_dual_oi_confluence(sym_clean, _opt_spot_s, direction=direction, target_price=_true_2r_s, is_index=False, eval_mins=eval_mins, is_extended_move=exh['is_extended_move'])
            if not _oi_rechk.get('confluent', False):
                _reject(sym_clean, f"G4_TRUE_2R_{_oi_rechk.get('reason', 'WALL')}")
                continue
            opt['oi_score'] = _oi_rechk.get('score', opt.get('oi_score', 10.0))

        p4_score = 0.0 if skip_gate4 else _compute_graduated_p4_score(float(opt.get('oi_score', 0.0) or 0.0), fut_bonus=float(opt.get('fut_score', 0.0) or 0.0))

        # Pure 0-100 Score (P1[20] + P2[15] + P3[20] + REAL NSE Derivatives P4[45]!)
        total_score = round(min(100.0, p1_score + p2_score + p3_score + p4_score), 2)
        if (not skip_gate4) and total_score < INSTITUTIONAL_STOCK_THRESHOLD:
            _reject(sym_clean, f'SCORE_BELOW_{int(INSTITUTIONAL_STOCK_THRESHOLD)} ({total_score:.1f})')
            continue
        _clear_rejection(sym_clean)
        setup_lbl = dir_setup_mode.get(direction, 'ORB15_RECLAIM_S11')
        _final_stk_entry = _opt_spot_s if ((not skip_gate4) and (not _lso_ok) and _opt_spot_s > 0.0) else live_spot
        return {
            'symbol': sym_clean,
            'is_index': False,
            'direction': direction,
            'spot_price': round(eval_close, 2),
            'entry_price': round(float(_final_stk_entry), 2),
            'score': total_score,
            'risk_pct': round(_eff_sl_pct, 5),
            'open_15m_rvol': open_15m_rvol,
            't15_ratio': round(_t15_ratio, 2),
            'or_high': round(or_hi, 2),
            'or_low': round(or_lo, 2),
            'or_mid': round(or_mid, 2),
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
            'flow_source': cvd_data.get('flow_source', 'ohlcv_clv_proxy'),
            'futures_flow': {'fut_state': opt.get('fut_state', 'UNAVAILABLE'), 'fut_score': float(opt.get('fut_score', 0.0) or 0.0), 'fut_oi_chg_ratio': float(opt.get('fut_oi_chg_ratio', 0.0) or 0.0)},
            'exhaustion_metrics': exh,
            'verified_opt': opt,
            'passed': True,
            'setup_mode': setup_lbl,
            'tier_reason': f'ALPHA_S11_STOCK_{direction}_{setup_lbl}_NSE_OI_FUT_CONFIRMED'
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
    _clear_rejection(sym_clean)
    if sym_clean not in INDEX_NAMES:
        return None
    if df_slice is None or len(df_slice) < 5:
        return _reject(sym_clean, 'NO_DATA')
    if hasattr(df_slice, 'attrs') and df_slice.attrs.get('is_stale_lag', False):
        return _reject(sym_clean, 'STALE_BARS')
    if hasattr(df_slice.index, 'hour'):
        # Use finalized eval_bar timestamp (iloc[-2]) consistently for morning/afternoon routing!
        _eval_slot_m = int(df_slice.index[-2].hour) * 60 + int(df_slice.index[-2].minute)
        if _eval_slot_m < 700 and sym_clean not in ALLOWED_MORNING_INDEX_SYMBOLS:
            return _reject(sym_clean, 'SYMBOL_NOT_ALLOWED_MORNING')
        if _eval_slot_m >= 700 and sym_clean not in ALLOWED_AFTERNOON_INDEX_SYMBOLS:
            return _reject(sym_clean, 'SYMBOL_NOT_ALLOWED_AFTERNOON')
    if nifty_regime.get('is_nifty_frozen', False) is True:
        return _reject(sym_clean, 'NIFTY_FROZEN_CHOP')

    eval_bar = df_slice.iloc[-2]
    live_bar = df_slice.iloc[-1]

    eval_close = float(eval_bar['close'])
    live_q_spot = float(live_q.get('live_spot', 0.0) or 0.0) if isinstance(live_q, dict) else 0.0
    _lso_ok = (live_spot_override is not None and np.isfinite(float(live_spot_override)) and float(live_spot_override) > 0.0)
    live_spot = float(live_spot_override) if _lso_ok else (live_q_spot if (np.isfinite(live_q_spot) and live_q_spot > 0.0) else float(live_bar['close']))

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

    def _pos_finite(v) -> bool:
        try:
            fv = float(v)
            return bool(np.isfinite(fv) and fv > 0.0)
        except Exception:
            return False

    if (not _pos_finite(pdh) or not _pos_finite(pdl)) and hasattr(df_slice.index, 'date'):
        today_date = df_slice.index[-1].date()
        prior_slice = df_slice[df_slice.index.date < today_date]
        if not prior_slice.empty:
            p_dates = sorted(list(set(prior_slice.index.date)))
            prev_d = prior_slice[prior_slice.index.date == p_dates[-1]]
            pdh = float(prev_d['high'].max())
            pdl = float(prev_d['low'].min())
            prior_3d_high = float(prior_slice['high'].max())
            prior_3d_low = float(prior_slice['low'].min())

    # Pre-Breakout 15m Time-Aligned Compression Coil (5 bars on 3m, 3 bars on 5m) + 60m Narrow-Range Ratio
    closed_coil_src = today_bars.iloc[:-1] if (hasattr(df_slice.index, 'date') and len(today_bars) > 2) else df_slice.iloc[:-1]
    if len(closed_coil_src) < 3:
        return _reject(sym_clean, 'TOO_FEW_BARS')
    if hasattr(closed_coil_src.index, 'hour') and len(closed_coil_src) > 0:
        coil_cutoff = df_slice.index[-2] - pd.Timedelta(minutes=14)
        coil_bars = closed_coil_src[closed_coil_src.index >= coil_cutoff]
        if len(coil_bars) < 3:
            coil_bars = closed_coil_src.tail(3)
    else:
        coil_bars = closed_coil_src.tail(3)
    coil_high = float(coil_bars['high'].max())
    coil_low = float(coil_bars['low'].min())
    coil_mid = (coil_high + coil_low) / 2.0
    coil_span_pct = ((coil_high - coil_low) / max(1.0, eval_close)) * 100.0

    eval_ts = df_slice.index[-2] if hasattr(df_slice.index, 'hour') else None
    eval_mins = (int(eval_ts.hour) * 60 + int(eval_ts.minute)) if eval_ts is not None else 600
    # 13:15 afternoon cycle evaluates eval_bar=13:12 (792) -> include 792 so afternoon VWAP/regime applies on Cycle #1!
    is_aft = (eval_mins >= 792)

    if hasattr(closed_coil_src.index, 'hour') and len(closed_coil_src) > 0:
        cut_60m = df_slice.index[-2] - pd.Timedelta(minutes=60)
        bars_60m = closed_coil_src[closed_coil_src.index >= cut_60m]
    else:
        bars_60m = closed_coil_src.tail(15)
    if len(bars_60m) < 3:
        bars_60m = closed_coil_src.tail(min(15, len(closed_coil_src)))
    rng_60m = max(1e-6, float(bars_60m['high'].max()) - float(bars_60m['low'].min()))
    nr_ratio = round((coil_high - coil_low) / rng_60m, 3)

    aft_anchors = _compute_afternoon_anchors(df_slice, is_index=True) if is_aft else {}
    aft_base_1230 = aft_anchors.get('base_1230')
    vwap_aft = aft_anchors.get('vwap_aft') if is_aft else None
    cvd_aft = aft_anchors.get('cvd_aft') if is_aft else None
    aft_move_pct = round(((eval_close - float(aft_base_1230)) / max(1.0, float(aft_base_1230))) * 100.0, 2) if (is_aft and aft_base_1230 and float(aft_base_1230) > 0.0) else None

    # =========================================================================
    # GATE 1-3 (I02 — 60d TRN/VAL/HLD VERIFIED): PDH/PDL + VWAP FRESH BREAK BAR ONLY
    # Replaces Near DH/DL & NR-coil compression lockouts.
    # CRITICAL: Only the FIRST closed bar crossing PDH/PDL fires (d=1/d=2 decays edge!).
    # =========================================================================
    if not hasattr(df_slice.index, 'date') or eval_mins < 570:
        return _reject(sym_clean, 'BEFORE_0930')
    # Morning cutoff (10:45) & Afternoon runway guard (13:45) — 30m runway before slab close!
    if (not is_aft) and eval_mins > 645:
        return _reject(sym_clean, 'AFTER_1045')
    if is_aft and eval_mins > 825:
        return _reject(sym_clean, 'AFTER_1345')
    if len(closed_today) < 2:
        return _reject(sym_clean, 'TOO_FEW_TODAY_BARS')
    prior_closed_idx = closed_today.iloc[:-1]
    if prior_closed_idx.empty:
        return _reject(sym_clean, 'TOO_FEW_TODAY_BARS')

    # Time-of-day Index RVOL (avoid distorting 09:33 against non-matching intraday .tail(20) bars!)
    eval_idx_turn = float(eval_bar.get('const_turnover', 0.0) or 0.0)
    hist_idx_turn = float(eval_bar.get('hist_slot_turn', 0.0) or 0.0)
    if eval_idx_turn > 0.0 and hist_idx_turn > 0.0:
        idx_rvol = round(eval_idx_turn / hist_idx_turn, 2)
    else:
        eval_idx_vol = float(eval_bar.get('volume', 0.0) or 0.0)
        hist_idx_vol = float(eval_bar.get('hist_slot_vol', 0.0) or 0.0)
        idx_rvol = round(eval_idx_vol / hist_idx_vol, 2) if (eval_idx_vol > 0.0 and hist_idx_vol > 0.0) else 0.0

    prof = compute_volume_profile(df_slice, is_index=True)
    vwap = prof['vwap']
    vah = prof['vah']
    val = prof['val']
    poc = prof['poc']
    if vwap <= 0.0 or vah <= 0.0 or val <= 0.0 or poc <= 0.0:
        return _reject(sym_clean, 'INVALID_VOLUME_PROFILE')
    _va_tol_idx = 0.10 * max(0.0, vah - val)
    chk_vwap = float(vwap_aft) if (is_aft and vwap_aft is not None and float(vwap_aft) > 0.0) else vwap
    vwap_dist_pct = ((eval_close - chk_vwap) / max(1.0, chk_vwap)) * 100.0

    # Timestamp alignment guard vs NIFTY regime
    _n_ev_ts_i = nifty_regime.get('eval_ts')
    if eval_ts is not None and _n_ev_ts_i is not None and abs((eval_ts - _n_ev_ts_i).total_seconds()) > 240.0:
        return _reject(sym_clean, 'NIFTY_INDEX_TS_MISMATCH')

    # Dual Index Modes:
    #  1) PDH_PDL_FRESH_I02: fresh cross of PDH/PDL aligned with VWAP
    #  2) DATA_FIRST_INDEX_OI_FUT: live intraday VWAP + mandatory NSE Option Chain unwind/squeeze + fresh Futures OI buildup!
    pdh_f = float(pdh) if _pos_finite(pdh) else 0.0
    pdl_f = float(pdl) if _pos_finite(pdl) else 0.0
    prior_max_c = float(prior_closed_idx['close'].astype(float).max())
    prior_min_c = float(prior_closed_idx['close'].astype(float).min())
    i02_call_ok = (pdh_f > 0.0) and (eval_close > pdh_f) and (eval_close > chk_vwap) and (prior_max_c <= pdh_f)
    i02_put_ok = (pdl_f > 0.0) and (eval_close < pdl_f) and (eval_close < chk_vwap) and (prior_min_c >= pdl_f)
    _is_live_idx = (not getattr(data_feed, 'is_backtest', False)) and (opt_override is None)
    df_idx_call_ok = _is_live_idx and (eval_close > chk_vwap) and (pct_change >= 0.05)
    df_idx_put_ok = _is_live_idx and (eval_close < chk_vwap) and (pct_change <= -0.05)
    idx_dir_mode: Dict[str, str] = {}
    if i02_call_ok:
        idx_dir_mode['CALL'] = 'PDH_PDL_FRESH_I02'
    elif df_idx_call_ok:
        idx_dir_mode['CALL'] = 'DATA_FIRST_INDEX_OI_FUT'
    if i02_put_ok:
        idx_dir_mode['PUT'] = 'PDH_PDL_FRESH_I02'
    elif df_idx_put_ok:
        idx_dir_mode['PUT'] = 'DATA_FIRST_INDEX_OI_FUT'

    if target_direction:
        _td_u = str(target_direction).upper().strip()
        if _td_u not in ('CALL', 'PUT'):
            return _reject(sym_clean, 'INVALID_DIRECTION')
        if _td_u not in idx_dir_mode:
            return _reject(sym_clean, f'NO_SETUP_{_td_u}')
        directions_to_test = [_td_u]
    else:
        directions_to_test = list(idx_dir_mode.keys())
    if not directions_to_test:
        return _reject(sym_clean, 'NO_FRESH_PDH_PDL_OR_VWAP_SETUP')

    # PILLAR 2 CVD/BVC DATA (Strict directional gate incl. session_cvd enforced inside loop!)
    cvd_data = compute_real_session_cvd(df_slice, is_index=True)
    eval_bvc = float(cvd_data['eval_bvc'])
    delta_inflection = float(cvd_data['delta_inflection'])
    bvc_cum_ratio = float(cvd_data['bvc_cum_ratio'])
    bvc_sess_ratio_i = float(cvd_data.get('bvc_session_ratio', 0.0) or 0.0)
    cvd_slope_ratio_i = float(cvd_data.get('cvd_slope_ratio', 0.0) or 0.0)

    idx_1r_pct = 0.0030 if sym_clean == 'BANKNIFTY' else 0.0025
    _max_idx_chase = 0.35 * idx_1r_pct
    # Zero-free-base Pillar 1 ratio score (0 - 20 pts; real NSE derivatives Pillar 4 carries 45 pts!)
    p1_score = round(min(20.0, min(14.0, (idx_rvol / 2.2) * 14.0) + (6.0 if nr_ratio <= 0.45 else 3.0)), 2)
    _vw_i_r = abs(vwap_dist_pct) / max(0.15, idx_1r_pct * 100.0)
    _vw_i_pts = 14.0 if (0.20 <= _vw_i_r <= 1.50) else (7.5 if _vw_i_r < 0.20 else max(0.0, 14.0 - (_vw_i_r - 1.50) * 9.0))

    _idx_prior_attr = df_slice.attrs.get('prior_close', None) if hasattr(df_slice, 'attrs') else None
    _idx_lq_prev = float(live_q.get('previous_close', 0.0) or 0.0) if isinstance(live_q, dict) else 0.0
    _idx_ref_prev = float(_idx_prior_attr) if (_idx_prior_attr is not None and float(_idx_prior_attr) > 0.0) else (_idx_lq_prev if _idx_lq_prev > 0.0 else day_open)
    _idx_adr_pct = float(df_slice.attrs.get('adr_pct', 0.80) or 0.80) if hasattr(df_slice, 'attrs') else 0.80

    for direction in directions_to_test:
        _sgn_i = 1.0 if direction == 'CALL' else -1.0
        # FORENSIC EXHAUSTION & GAP-TRAP HARD VETOES (5-yr NIFTY/BANKNIFTY verified!)
        exh_i = compute_pre_signal_exhaustion(
            eval_close=eval_close,
            day_open=day_open,
            day_high=day_high,
            day_low=day_low,
            ref_close_base=_idx_ref_prev,
            direction=direction,
            adr_pct=_idx_adr_pct,
            is_index=True,
        )
        if direction == 'PUT' and exh_i['gap_pct'] <= -1.00:
            _reject(sym_clean, f"PANIC_GAP_DOWN_NO_PUT_CHASE ({exh_i['gap_pct']:.2f}%)")
            continue
        if direction == 'PUT' and exh_i['gap_pct'] >= 1.50:
            _reject(sym_clean, f"PANIC_GAP_UP_NO_PE_FADE ({exh_i['gap_pct']:.2f}%)")
            continue
        if exh_i['pre_move_pct'] > 0.55:
            _reject(sym_clean, f"EXHAUSTION_PREMOVE_OVER_CAP ({exh_i['pre_move_pct']:.2f}% > 0.55%)")
            continue
        if (exh_i['pre_move_pct'] >= 0.30 or exh_i['pre_move_adr_ratio'] >= 0.40) and exh_i['pos_chase'] > 0.82:
            _reject(sym_clean, f"EXHAUSTION_POS_IN_DAY_RANGE ({exh_i['pos_chase']:.2f} > 0.82, pre={exh_i['pre_move_pct']:.2f}%)")
            continue

        _is_df_idx_mode = (idx_dir_mode.get(direction) == 'DATA_FIRST_INDEX_OI_FUT')
        _dir_bvc_i = _sgn_i * eval_bvc
        _dir_5b_i = _sgn_i * bvc_cum_ratio
        _dir_infl_i = _sgn_i * delta_inflection
        _dir_slope_i = _sgn_i * cvd_slope_ratio_i
        # For PDH/PDL breakout lane enforce CLV/VA/breakout checks; for DATA_FIRST_INDEX_OI_FUT let live NSE OC + Futures OI lead!
        if not _is_df_idx_mode:
            if not (_dir_bvc_i >= 0.15 and _dir_5b_i >= 0.05 and (_dir_slope_i >= 0.05 or _dir_infl_i >= 0.10)):
                _reject(sym_clean, f'P2_CVD_DELTA_FAIL_{direction}')
                continue
            if direction == 'CALL':
                if vah <= 0.0 or poc <= 0.0 or eval_close < (vah - _va_tol_idx) or eval_close < poc:
                    _reject(sym_clean, 'P3_VALUE_AREA_FAIL_CALL')
                    continue
            else:
                if val <= 0.0 or poc <= 0.0 or eval_close > (val + _va_tol_idx) or eval_close > poc:
                    _reject(sym_clean, 'P3_VALUE_AREA_FAIL_PUT')
                    continue

        # Anti-chase live spot check (±0.35R ratio band!)
        if (not np.isfinite(live_spot)) or live_spot <= 0.0:
            _reject(sym_clean, 'INVALID_LIVE_SPOT')
            continue
        if not df_slice.attrs.get('has_synthetic_forming_bar', False):
            if direction == 'CALL':
                if ((not _is_df_idx_mode) and pdh_f > 0.0 and live_spot <= pdh_f) or live_spot < (eval_close * (1.0 - _max_idx_chase)) or live_spot > (eval_close * (1.0 + _max_idx_chase)):
                    _reject(sym_clean, 'LIVE_SPOT_CHASE_CALL')
                    continue
            else:
                if ((not _is_df_idx_mode) and pdl_f > 0.0 and live_spot >= pdl_f) or live_spot > (eval_close * (1.0 + _max_idx_chase)) or live_spot < (eval_close * (1.0 - _max_idx_chase)):
                    _reject(sym_clean, 'LIVE_SPOT_CHASE_PUT')
                    continue

        p2_score = round(min(15.0, max(0.0, _dir_bvc_i * 9.0 + max(0.0, _dir_5b_i) * 9.0 + max(0.0, _dir_slope_i) * 9.0)), 2)
        eval_open_i = float(eval_bar['open'])
        eval_high = float(eval_bar['high'])
        eval_low = float(eval_bar['low'])
        _i_rng = max(0.5, eval_high - eval_low)
        _i_body_r = abs(eval_close - eval_open_i) / _i_rng
        _va_w_idx = max(1e-6, vah - val)
        _va_clr_idx = ((eval_close - vah) / _va_w_idx) if direction == 'CALL' else ((val - eval_close) / _va_w_idx)
        _va_clr_idx_pts = max(0.0, min(6.0, 3.0 + _va_clr_idx * 4.5))
        p3_score = round(min(20.0, _vw_i_pts + _va_clr_idx_pts), 2)

        # ---------------------------------------------------------------------
        # GATE 4 (100% REAL NSE DATA FIRST): OPTION CHAIN + FUTURES OI + 2R RUNWAY
        # ---------------------------------------------------------------------
        target_dist = round(eval_close * (2.0 * idx_1r_pct), 2)
        target_price = (eval_close + target_dist) if direction == 'CALL' else (eval_close - target_dist)

        if opt_override is not None:
            opt = opt_override
        elif getattr(data_feed, 'is_backtest', False):
            opt = data_feed.compute_option_pricing(
                spot_price=eval_close,
                direction=direction,
                symbol=sym_clean,
                target_price=target_price,
                is_index=True,
                daily_atr=0.0,
                is_extended_move=exh_i['is_extended_move'],
                intraday_move_pct=pct_change,
            )
        else:
            opt = data_feed.compute_option_pricing(
                spot_price=eval_close,
                direction=direction,
                symbol=sym_clean,
                target_price=target_price,
                is_index=True,
                daily_atr=0.0,
                eval_mins=eval_mins,
                is_extended_move=exh_i['is_extended_move'],
                intraday_move_pct=pct_change,
            )

        if not opt or not opt.get('is_liquid', False):
            _rej_g4_i = f"G4 {(opt or {}).get('rejected_reason', 'NO_OPTION_DATA')}"
            _reject(sym_clean, _rej_g4_i)
            _record_telemetry(sym_clean, {'dir': direction, 'spurt_pct': 0.0, 'rvol': idx_rvol, 'oi_score': 0.0, 'unwind_pct': 0.0, 'sup_pct': 0.0, 'sqz': '-', 'vol_oi': 0.0, 'flow_ratio': 0.0, 'fut_state': (opt or {}).get('fut_state', 'NA'), 'fut_oi_pct': 0.0, 'total': 0.0, 'status': _rej_g4_i})
            continue
        _opt_spot = float(opt.get('live_spot') or 0.0)
        if (not getattr(data_feed, 'is_backtest', False)) and (opt_override is None) and _opt_spot <= 0.0:
            _reject(sym_clean, 'MISSING_NSE_OC_LIVE_SPOT')
            continue
        if _opt_spot > 0.0:
            if _opt_spot < (eval_close * (1.0 - _max_idx_chase)) or _opt_spot > (eval_close * (1.0 + _max_idx_chase)):
                _reject(sym_clean, 'NSE_SPOT_CHASE_OUT_OF_BAND')
                continue
            if (not _is_df_idx_mode) and direction == 'CALL' and pdh_f > 0.0 and _opt_spot <= pdh_f:
                _reject(sym_clean, 'NSE_SPOT_BACK_INSIDE_CALL')
                continue
            if (not _is_df_idx_mode) and direction == 'PUT' and pdl_f > 0.0 and _opt_spot >= pdl_f:
                _reject(sym_clean, 'NSE_SPOT_BACK_INSIDE_PUT')
                continue
        if _is_df_idx_mode:
            # Strict Derivatives-First index gate: require fresh Futures OI buildup (LONG/SHORT_BUILDUP >= 6.0) + real option unwind/squeeze!
            _idx_fut_sc = float(opt.get('fut_score', 0.0) or 0.0)
            _idx_has_sqz_or_unw = bool(opt.get('is_gamma_squeeze') or opt.get('is_panic_squeeze') or float(opt.get('unwind_ratio', 0.0) or 0.0) >= 0.02)
            if _idx_fut_sc < 6.0 or (not _idx_has_sqz_or_unw):
                _rej_dfi = f"DF_IDX_NEEDS_FUT_BUILDUP_AND_UNWIND (fut={opt.get('fut_state','NA')}:{_idx_fut_sc:.1f}, unw={float(opt.get('unwind_ratio',0.0) or 0.0)*100:.1f}%)"
                _reject(sym_clean, _rej_dfi)
                _record_telemetry(sym_clean, {'dir': direction, 'spurt_pct': 0.0, 'rvol': idx_rvol, 'oi_score': float(opt.get('oi_score', 0.0) or 0.0), 'unwind_pct': float(opt.get('unwind_ratio', 0.0) or 0.0)*100.0, 'sup_pct': float(opt.get('sup_write_ratio', 0.0) or 0.0)*100.0, 'sqz': 'GAMMA' if opt.get('is_gamma_squeeze') else ('PANIC' if opt.get('is_panic_squeeze') else '-'), 'vol_oi': float(opt.get('vol_oi_ratio', 0.0) or 0.0), 'flow_ratio': float(opt.get('recent_vol_ratio', 0.0) or 0.0), 'fut_state': str(opt.get('fut_state', 'NA')), 'fut_oi_pct': float(opt.get('fut_oi_chg_ratio', 0.0) or 0.0)*100.0, 'total': round(p1_score + p2_score + p3_score + _compute_graduated_p4_score(float(opt.get('oi_score', 0.0) or 0.0), fut_bonus=_idx_fut_sc), 1), 'status': _rej_dfi})
                continue

        # GATE 5 (Execution-Only Candle Guard STRICTLY LAST!)
        if (_i_rng / max(1.0, eval_close)) > (1.40 * idx_1r_pct):
            _reject(sym_clean, 'BAR_RANGE_EXHAUSTION')
            continue
        if not _passes_gate5_candle(
            direction=direction,
            eval_open=eval_open_i,
            eval_high=eval_high,
            eval_low=eval_low,
            eval_close=eval_close,
            bar_rng=_i_rng,
            range_expansion=idx_rvol,
            body_ratio=_i_body_r,
            is_breakout=(not _is_df_idx_mode),
            is_vwap_pullback=False,
            min_impulse_rng=eval_close * (0.25 * idx_1r_pct),
            collapse_mult=0.997,
            spike_mult=1.003,
            is_prebreakout=False,
            coil_mid=coil_mid,
        ):
            _reject(sym_clean, f'GATE5_CANDLE_FAIL_{direction}')
            continue
        p5_score = round(min(5.0, max(0.0, _i_body_r * 3.0 + (2.0 if nr_ratio <= 0.40 else 1.0))), 2)

        _atm_i_idx = opt.get('atm_info', {}) or {}
        if not opt.get('is_live_chain_verified', False) and is_straddle_pinning_chop(_atm_i_idx, eval_mins=eval_mins):
            _reject(sym_clean, 'STRADDLE_PINNING')
            continue

        p4_score = _compute_graduated_p4_score(float(opt.get('oi_score', 0.0) or 0.0), fut_bonus=float(opt.get('fut_score', 0.0) or 0.0))
        if _is_df_idx_mode:
            # In DATA_FIRST_INDEX_OI_FUT, P2 scores real NSE squeeze/unwind/flow-velocity/fut-OI magnitude (ZERO OHLCV CLV penalty!)
            _idx_unw_r = float(opt.get('unwind_ratio', 0.0) or 0.0)
            _idx_vdr = float(opt.get('recent_vol_ratio', 0.0) or 0.0)
            _idx_foi_abs = abs(float(opt.get('fut_oi_chg_ratio', 0.0) or 0.0)) * 100.0
            _idx_sqz_b = bool(opt.get('is_gamma_squeeze') or opt.get('is_panic_squeeze'))
            p2_score = round(min(15.0, (6.0 if _idx_sqz_b else min(5.0, (_idx_unw_r / 0.05) * 5.0)) + min(5.0, max(0.0, _idx_vdr - 1.0) * 5.0) + min(5.0, _idx_foi_abs * 2.5)), 2)

        # Pure 0-100 Score (P1[20] + P2[15] + P3[20] + REAL NSE Derivatives P4[45]!)
        total_score = round(min(100.0, p1_score + p2_score + p3_score + p4_score), 2)
        _sqz_ti = 'GAMMA' if opt.get('is_gamma_squeeze') else ('PANIC' if opt.get('is_panic_squeeze') else '-')
        _record_telemetry(sym_clean, {'dir': direction, 'spurt_pct': 0.0, 'rvol': idx_rvol, 'oi_score': float(opt.get('oi_score', 0.0) or 0.0), 'unwind_pct': float(opt.get('unwind_ratio', 0.0) or 0.0)*100.0, 'sup_pct': float(opt.get('sup_write_ratio', 0.0) or 0.0)*100.0, 'sqz': _sqz_ti, 'vol_oi': float(opt.get('vol_oi_ratio', 0.0) or 0.0), 'flow_ratio': float(opt.get('recent_vol_ratio', 0.0) or 0.0), 'fut_state': str(opt.get('fut_state', 'NA')), 'fut_oi_pct': float(opt.get('fut_oi_chg_ratio', 0.0) or 0.0)*100.0, 'total': total_score, 'status': 'PASS' if total_score >= INSTITUTIONAL_INDEX_THRESHOLD else f'SCORE<{int(INSTITUTIONAL_INDEX_THRESHOLD)}'})
        if total_score < INSTITUTIONAL_INDEX_THRESHOLD:
            _reject(sym_clean, f'SCORE_BELOW_{int(INSTITUTIONAL_INDEX_THRESHOLD)} ({total_score:.1f})')
            continue
        _final_idx_entry = _opt_spot if ((not _lso_ok) and _opt_spot > 0.0) else live_spot
        _clear_rejection(sym_clean)
        idx_setup_lbl = idx_dir_mode.get(direction, 'PDH_PDL_FRESH_I02')
        return {
            'symbol': sym_clean,
            'is_index': True,
            'direction': direction,
            'spot_price': round(eval_close, 2),
            'entry_price': round(float(_final_idx_entry), 2),
            'score': total_score,
            'risk_pct': idx_1r_pct,
            'pdh': round(pdh_f, 2),
            'pdl': round(pdl_f, 2),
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
            'vwap': round(chk_vwap, 2),
            'vah': round(vah, 2),
            'val': round(val, 2),
            'pct_change': pct_change,
            'flow_source': cvd_data.get('flow_source', 'ohlcv_clv_proxy'),
            'futures_flow': {'fut_state': opt.get('fut_state', 'UNAVAILABLE'), 'fut_score': float(opt.get('fut_score', 0.0) or 0.0), 'fut_oi_chg_ratio': float(opt.get('fut_oi_chg_ratio', 0.0) or 0.0)},
            'exhaustion_metrics': exh_i,
            'verified_opt': opt,
            'passed': True,
            'setup_mode': idx_setup_lbl,
            'tier_reason': f'ALPHA_INDEX_{direction}_{idx_setup_lbl}_NSE_OI_FUT_CONFIRMED'
        }

    return None


# =========================================================================
# MODULE 3: BROAD PANIC GAP-DOWN REVERSAL CE LANE (EMPIRICALLY VERIFIED)
# =========================================================================
def discover_derivatives_first_candidates(
    oi_spurts_pkg: Optional[Dict[str, Any]],
    allowed_symbols: Optional[set] = None,
    min_price: float = 400.0,
    top_n: int = 18,
) -> List[Dict[str, Any]]:
    """
    STAGE 1 — True Full-Universe Derivatives-Data-First Discovery (ZERO OHLC candle kills!).
    Ranks ALL ~230 F&O stocks purely by live NSE OI Spurts:
      - |avg_in_oi_pct| (daily OI buildup/unwinding surge)
      - |intraday_d_oi_pct_per_min| (real-time poll-to-poll OI acceleration)
      - oi-spurts-contracts hits (Rise-in-OI-Rise, Rise-in-OI-Slide, Slide-in-OI-Rise, Slide-in-OI-Slide)
      - fut_value + opt_value liquidity
    """
    if not isinstance(oi_spurts_pkg, dict):
        return []
    underlyings = oi_spurts_pkg.get('underlyings') or {}
    if not underlyings:
        return []
    scored = []
    for sym, rec in underlyings.items():
        su = str(sym or '').upper().strip()
        if not su or su in INDEX_NAMES or su.startswith('NIFTY') or su.endswith('FPI'):
            continue
        if allowed_symbols is not None and su not in allowed_symbols:
            continue
        uval = float(rec.get('underlying_value', 0.0) or 0.0)
        if uval > 0.0 and uval < float(min_price):
            continue
        fut_val = float(rec.get('fut_value', 0.0) or 0.0)
        opt_val = float(rec.get('opt_value', 0.0) or 0.0)
        tot_cr = (fut_val + opt_val) / 1e7
        if tot_cr < 5.0:
            continue
        avg_oi_abs = abs(float(rec.get('avg_in_oi_pct', 0.0) or 0.0))
        d_oi_rate_abs = abs(float(rec.get('intraday_d_oi_pct_per_min', 0.0) or 0.0))
        bull_h = int(rec.get('bull_contract_hits', 0) or 0)
        bear_h = int(rec.get('bear_contract_hits', 0) or 0)
        spurt_score = (
            min(35.0, avg_oi_abs * 1.8)
            + min(20.0, d_oi_rate_abs * 25.0)
            + min(25.0, (bull_h + bear_h) * 5.0)
            + min(20.0, math.log1p(tot_cr) * 2.5)
        )
        bias_dir = 'CALL' if bull_h > bear_h else ('PUT' if bear_h > bull_h else None)
        entry = dict(rec)
        entry['spurt_score'] = round(spurt_score, 2)
        entry['contract_bias_dir'] = bias_dir
        entry['total_deriv_cr'] = round(tot_cr, 2)
        scored.append(entry)
    scored.sort(key=lambda x: x['spurt_score'], reverse=True)
    return scored[:max(1, int(top_n))]


def evaluate_data_first_stock_engine(
    symbol: str,
    spurt_rec: Dict[str, Any],
    df_slice: pd.DataFrame,
    live_q: Optional[Dict[str, Any]],
    nifty_regime: Dict[str, Any],
    data_feed: LiveMarketDataFeed,
    live_spot_override: Optional[float] = None,
    opt_override: Optional[Dict[str, Any]] = None,
) -> Optional[Dict[str, Any]]:
    """
    STAGE 2 + STAGE 3 — TRUE DERIVATIVES-DATA-FIRST STOCK ENGINE:
      - Zero ORB15 retest pattern, zero green/red body_ratio >= 0.55 discovery blocker!
      - Real NSE OI Spurts + Contract Buckets + Live Cash Volume + VWAP/VA pick direction.
      - Live NSE Option Chain (-4..+4 OI, chg_OI, gamma/panic squeeze, vol_oi_ratio, recent_vol_diff, OB)
        + Conditional Live NSE Futures OI buildup/unwinding drive 45/100 score & hard gates.
      - Candle check (_passes_gate5_candle, execution-only) runs STRICTLY LAST!
    """
    sym_clean = symbol.upper().replace('.NS', '').replace('^', '').strip()
    _clear_rejection(sym_clean)
    if sym_clean in INDEX_NAMES:
        return _reject(sym_clean, 'INDEX_SYMBOL')
    if df_slice is None or len(df_slice) < 5:
        return _reject(sym_clean, 'NO_DATA')
    if hasattr(df_slice, 'attrs') and df_slice.attrs.get('is_stale_lag', False):
        return _reject(sym_clean, 'STALE_BARS')
    if not hasattr(df_slice.index, 'date') or not hasattr(df_slice.index, 'hour'):
        return _reject(sym_clean, 'BAD_INDEX')
    if bool(df_slice.attrs.get('is_split_glitch', False)) if hasattr(df_slice, 'attrs') else False:
        return _reject(sym_clean, 'SPLIT_GLITCH')

    eval_bar = df_slice.iloc[-2]
    live_bar = df_slice.iloc[-1]
    eval_close = float(eval_bar['close'])
    live_q_spot = float(live_q.get('live_spot', 0.0) or 0.0) if isinstance(live_q, dict) else 0.0
    _lso_ok = (live_spot_override is not None and np.isfinite(float(live_spot_override)) and float(live_spot_override) > 0.0)
    live_spot = float(live_spot_override) if _lso_ok else (live_q_spot if (np.isfinite(live_q_spot) and live_q_spot > 0.0) else float(live_bar['close']))
    if (not np.isfinite(live_spot)) or live_spot < max(400.0, float(MIN_STOCK_PRICE)):
        return _reject(sym_clean, 'PRICE_BELOW_400')

    today_date = df_slice.index[-1].date()
    today_bars = df_slice[df_slice.index.date == today_date]
    closed_today = today_bars.iloc[:-1] if len(today_bars) > 1 else today_bars
    if len(closed_today) < 3:
        return _reject(sym_clean, 'TOO_FEW_TODAY_BARS')
    day_open = float(today_bars['open'].iloc[0])
    day_high = float(closed_today['high'].max())
    day_low = float(closed_today['low'].min())
    prior_close_attr = df_slice.attrs.get('prior_close', None) if hasattr(df_slice, 'attrs') else None
    live_q_prev = float(live_q.get('previous_close', 0.0) or 0.0) if isinstance(live_q, dict) else 0.0
    ref_close_base = float(prior_close_attr) if (prior_close_attr is not None and float(prior_close_attr) > 0.0) else (live_q_prev if live_q_prev > 0.0 else day_open)
    if ref_close_base > 0.0 and day_open > 0.0 and (abs(day_open - ref_close_base) / ref_close_base >= 0.18):
        return _reject(sym_clean, 'GAP_OVER_18PCT')

    eval_ts_t = df_slice.index[-2]
    eval_mins = int(eval_ts_t.hour) * 60 + int(eval_ts_t.minute)
    if not ((570 <= eval_mins <= 655) or (795 <= eval_mins <= 835)):
        return _reject(sym_clean, 'OUTSIDE_STOCK_WINDOW')
    if nifty_regime.get('is_nifty_frozen', False) is True:
        return _reject(sym_clean, 'NIFTY_FROZEN_CHOP')

    # Stage 2: Cash volume & liquidity capacity (fail-closed on missing official lot; NO ORB15 candle kills!)
    closed_all = df_slice.iloc[:-1]
    w15 = closed_all[closed_all.index >= (eval_ts_t - pd.Timedelta(minutes=14))]
    turnover_15m_rs = float((w15['close'].astype(float) * w15['volume'].astype(float)).sum()) if not w15.empty else 0.0
    _stk_lot_sz = float(get_symbol_lot_size(sym_clean) or 0.0)
    if _stk_lot_sz <= 0.0:
        return _reject(sym_clean, 'MISSING_OFFICIAL_LOT_SIZE')
    _stk_lot_notional = max(1.0, eval_close * _stk_lot_sz)
    if (turnover_15m_rs / _stk_lot_notional) < 20.0:
        return _reject(sym_clean, 'LOW_15M_TURNOVER_CAPACITY_RATIO')
    turnover_15m = turnover_15m_rs / 1e7

    _adr_raw = df_slice.attrs.get('adr_pct', None) if hasattr(df_slice, 'attrs') else None
    try:
        _adr_pct = float(_adr_raw) if (_adr_raw is not None and np.isfinite(float(_adr_raw)) and float(_adr_raw) > 0.0) else 2.2
    except Exception:
        _adr_pct = 2.2
    _raw_orv = df_slice.attrs.get('open_15m_rvol', None) if hasattr(df_slice, 'attrs') else None
    open_15m_rvol = round(float(_raw_orv), 2) if (_raw_orv is not None and np.isfinite(float(_raw_orv)) and float(_raw_orv) > 0.0) else 0.0

    # Historical 15m cash turnover ratio (zero free points when unavailable; never hard-kills active OI-spurt leaders!)
    _t15_ratio = 0.0
    _prior_all_t15 = df_slice[df_slice.index.date < today_date]
    if not _prior_all_t15.empty:
        _pm_t = _prior_all_t15.index.hour * 60 + _prior_all_t15.index.minute
        _h_t15 = []
        for _pdt in sorted(set(_prior_all_t15.index.date))[-10:]:
            _pw = _prior_all_t15[(_prior_all_t15.index.date == _pdt) & (_pm_t >= eval_mins - 14) & (_pm_t <= eval_mins)]
            if not _pw.empty:
                _tv = float((_pw['close'].astype(float) * _pw['volume'].astype(float)).sum())
                if _tv > 0.0:
                    _h_t15.append(_tv)
        if len(_h_t15) >= 2 and float(np.median(_h_t15)) > 0.0:
            _t15_ratio = turnover_15m_rs / float(np.median(_h_t15))

    prof = compute_volume_profile(df_slice, is_index=False)
    vwap, vah, val, poc = prof['vwap'], prof['vah'], prof['val'], prof['poc']
    if vwap <= 0.0 or vah <= 0.0 or val <= 0.0 or poc <= 0.0:
        return _reject(sym_clean, 'INVALID_VOLUME_PROFILE')

    pct_day_open = round(((eval_close - day_open) / max(1.0, day_open)) * 100.0, 2)
    pct_change = round(((eval_close - ref_close_base) / max(1.0, ref_close_base)) * 100.0, 2)
    nifty_pct = float(nifty_regime['nifty_pct']) if nifty_regime.get('nifty_pct') is not None else 0.0
    rel_alpha_pct = pct_change - nifty_pct

    # Determine direction from REAL Derivatives spurt contract bias + VWAP proximity (0.3% pullback tolerance for contract-confirmed leaders!)
    c_bias = spurt_rec.get('contract_bias_dir')
    cand_dirs = []
    if c_bias == 'CALL' and eval_close >= (vwap * 0.997) and pct_day_open >= -0.35:
        cand_dirs = ['CALL']
    elif c_bias == 'PUT' and eval_close <= (vwap * 1.003) and pct_day_open <= 0.35:
        cand_dirs = ['PUT']
    else:
        if eval_close > vwap and pct_day_open >= 0.10:
            cand_dirs.append('CALL')
        if eval_close < vwap and pct_day_open <= -0.10:
            cand_dirs.append('PUT')
    if not cand_dirs:
        return _reject(sym_clean, 'DF_NO_DIRECTIONAL_VWAP_ALIGNMENT')

    vwap_dist_pct = ((eval_close - vwap) / max(1.0, vwap)) * 100.0
    _vw_ext_adr = abs(vwap_dist_pct) / max(0.5, _adr_pct)
    risk_pct = round(max(0.0050, min(0.0100, abs(eval_close - vwap) / max(1.0, eval_close) if abs(eval_close - vwap) > 0 else 0.0070)), 4)

    p1_score = round(min(20.0, min(12.0, (open_15m_rvol / 4.0) * 12.0) + min(8.0, (_t15_ratio / 2.5) * 8.0)), 2)
    _spurt_oi_pct = float(spurt_rec.get('avg_in_oi_pct', 0.0) or 0.0)
    _cash_rv_disp = round(max(open_15m_rvol, _t15_ratio), 2)

    for direction in cand_dirs:
        _sgn = 1.0 if direction == 'CALL' else -1.0
        exh = compute_pre_signal_exhaustion(
            eval_close=eval_close, day_open=day_open, day_high=day_high, day_low=day_low,
            ref_close_base=ref_close_base, direction=direction, adr_pct=_adr_pct, is_index=False,
        )
        if direction == 'PUT' and exh['gap_pct'] <= -1.50:
            _reject(sym_clean, f"PANIC_GAP_DOWN_NO_PUT_CHASE ({exh['gap_pct']:.2f}%)")
            continue
        # Empirical blowoff cap = 2.00% (1.20%-2.00% MUST pass real Option Unwinding/Gamma Squeeze inside G4!)
        if exh['pre_move_pct'] > 2.00:
            _reject(sym_clean, f"EXHAUSTION_PREMOVE_OVER_CAP ({exh['pre_move_pct']:.2f}% > 2.00%)")
            continue
        if exh['pre_move_pct'] >= 1.25 and exh['pos_chase'] > 0.85:
            _reject(sym_clean, f"EXHAUSTION_POS_IN_DAY_RANGE ({exh['pos_chase']:.2f} > 0.85, pre={exh['pre_move_pct']:.2f}%)")
            continue
        if _vw_ext_adr > 1.00:
            _reject(sym_clean, 'VWAP_EXTENSION_CAP')
            continue
        # Only block stock direction against a genuine NIFTY trend (±0.30%), never on flat ±0.07% chop!
        if direction == 'CALL' and nifty_pct <= -0.30 and (nifty_regime.get('allow_stock_call') is not True):
            _reject(sym_clean, 'NIFTY_REGIME_BLOCK_CALL')
            continue
        if direction == 'PUT' and nifty_pct >= 0.30 and (nifty_regime.get('allow_stock_put') is not True):
            _reject(sym_clean, 'NIFTY_REGIME_BLOCK_PUT')
            continue

        # STAGE 3A: REAL NSE DERIVATIVES FIRST (Option Chain -4..+4 + near-ATM ITM OI/chg_OI/squeeze/vol_oi/recent_vol_rate/OB -> Conditional Futures OI!)
        target_price = round(eval_close * (1.0 + _sgn * 2.0 * risk_pct), 2)
        if opt_override is not None:
            opt = opt_override
        else:
            opt = data_feed.compute_option_pricing(
                spot_price=eval_close,
                direction=direction,
                symbol=sym_clean,
                target_price=target_price,
                is_index=False,
                daily_atr=0.0,
                risk_pct=risk_pct,
                eval_mins=eval_mins,
                is_extended_move=exh['is_extended_move'],
                intraday_move_pct=pct_day_open,
            )
        if not opt or not opt.get('is_liquid', False):
            _rej_df4 = f"DF_G4 {(opt or {}).get('rejected_reason', 'NO_OPTION_DATA')}"
            _reject(sym_clean, _rej_df4)
            _record_telemetry(sym_clean, {'dir': direction, 'spurt_pct': _spurt_oi_pct, 'rvol': _cash_rv_disp, 'oi_score': 0.0, 'unwind_pct': 0.0, 'sup_pct': 0.0, 'sqz': '-', 'vol_oi': 0.0, 'flow_ratio': 0.0, 'fut_state': (opt or {}).get('fut_state', 'NA'), 'fut_oi_pct': 0.0, 'total': 0.0, 'status': _rej_df4})
            continue

        _opt_spot_s = float(opt.get('live_spot') or 0.0)
        _max_chase_frac = 0.35 * risk_pct
        if opt_override is None and _opt_spot_s <= 0.0:
            _reject(sym_clean, 'MISSING_NSE_OC_LIVE_SPOT')
            continue
        if _opt_spot_s > 0.0:
            if _opt_spot_s < (eval_close * (1.0 - _max_chase_frac)) or _opt_spot_s > (eval_close * (1.0 + _max_chase_frac)):
                _reject(sym_clean, 'NSE_SPOT_CHASE_OUT_OF_BAND')
                continue
            _vw_ok_sp = (_opt_spot_s >= vwap * 0.997) if (direction == 'CALL' and c_bias == 'CALL') else ((_opt_spot_s > vwap) if direction == 'CALL' else ((_opt_spot_s <= vwap * 1.003) if c_bias == 'PUT' else (_opt_spot_s < vwap)))
            if not _vw_ok_sp:
                _reject(sym_clean, f'NSE_SPOT_WRONG_SIDE_VWAP_{direction}')
                continue

        # STAGE 3B: EXECUTION-ONLY CANDLE GUARD STRICTLY LAST (blocks catastrophic adverse collapse/spike ONLY!)
        eval_open_g5 = float(eval_bar['open'])
        eval_high = float(eval_bar['high'])
        eval_low = float(eval_bar['low'])
        _bar_rng_g5 = max(0.01, eval_high - eval_low)
        _ev_body_r = abs(eval_close - eval_open_g5) / _bar_rng_g5
        if not _passes_gate5_candle(
            direction=direction, eval_open=eval_open_g5, eval_high=eval_high, eval_low=eval_low,
            eval_close=eval_close, bar_rng=_bar_rng_g5, range_expansion=1.0, body_ratio=_ev_body_r,
            is_breakout=False, is_vwap_pullback=False, min_impulse_rng=0.0,
            collapse_mult=0.992, spike_mult=1.008, is_prebreakout=False, coil_mid=0.0,
        ):
            _reject(sym_clean, f'GATE5_ADVERSE_BAR_{direction}')
            continue

        # Data-First scoring: 60 pts REAL NSE Derivatives (p_spurt[15] + p4_oi_fut[45]) + Cash Vol[20] + Profile[20] = 100!
        p2_score = round(min(15.0, max(0.0, float(spurt_rec.get('spurt_score', 0.0) or 0.0) * 0.15)), 2)
        _dir_rel_alpha = max(0.0, _sgn * rel_alpha_pct)
        _va_w_stk = max(1e-6, vah - val)
        _va_clr_stk = ((eval_close - vah) / _va_w_stk) if direction == 'CALL' else ((val - eval_close) / _va_w_stk)
        _va_clr_pts = max(0.0, min(5.0, 2.5 + _va_clr_stk * 4.0))
        p3_score = round(min(20.0, max(0.0, (1.0 - min(1.0, max(0.0, _vw_ext_adr - 0.25))) * 11.0 + _va_clr_pts + min(4.0, _dir_rel_alpha * 2.0))), 2)
        p4_score = _compute_graduated_p4_score(float(opt.get('oi_score', 0.0) or 0.0), fut_bonus=float(opt.get('fut_score', 0.0) or 0.0))
        total_score = round(min(100.0, p1_score + p2_score + p3_score + p4_score), 2)
        _sqz_ts = 'GAMMA' if opt.get('is_gamma_squeeze') else ('PANIC' if opt.get('is_panic_squeeze') else '-')
        _record_telemetry(sym_clean, {
            'dir': direction, 'spurt_pct': _spurt_oi_pct, 'rvol': _cash_rv_disp,
            'oi_score': float(opt.get('oi_score', 0.0) or 0.0),
            'unwind_pct': float(opt.get('unwind_ratio', 0.0) or 0.0) * 100.0,
            'sup_pct': float(opt.get('sup_write_ratio', 0.0) or 0.0) * 100.0,
            'sqz': _sqz_ts, 'vol_oi': float(opt.get('vol_oi_ratio', 0.0) or 0.0),
            'flow_ratio': float(opt.get('recent_vol_ratio', 0.0) or 0.0),
            'fut_state': str(opt.get('fut_state', 'NA')),
            'fut_oi_pct': float(opt.get('fut_oi_chg_ratio', 0.0) or 0.0) * 100.0,
            'total': total_score,
            'status': 'PASS' if total_score >= INSTITUTIONAL_STOCK_THRESHOLD else f'SCORE<{int(INSTITUTIONAL_STOCK_THRESHOLD)}(P4={p4_score:.1f})',
        })
        if total_score < INSTITUTIONAL_STOCK_THRESHOLD:
            _reject(sym_clean, f'SCORE_BELOW_{int(INSTITUTIONAL_STOCK_THRESHOLD)} ({total_score:.1f}, P4={p4_score:.1f})')
            continue

        _eff_sl_pct = float(opt.get('eff_spot_sl_pct') or risk_pct)
        _final_stk_entry = _opt_spot_s if ((not _lso_ok) and _opt_spot_s > 0.0) else live_spot
        _clear_rejection(sym_clean)
        return {
            'symbol': sym_clean,
            'is_index': False,
            'direction': direction,
            'spot_price': round(eval_close, 2),
            'entry_price': round(float(_final_stk_entry), 2),
            'score': total_score,
            'risk_pct': round(_eff_sl_pct, 5),
            'open_15m_rvol': open_15m_rvol,
            't15_ratio': round(_t15_ratio, 2),
            'pillar_scores': {
                'p1_volume': p1_score,
                'p2_delta': p2_score,
                'p3_profile': p3_score,
                'p4_oi': p4_score,
                'p5_candle': round(_ev_body_r * 5.0, 2),
            },
            'stock_atr': 0.0,
            'rvol': open_15m_rvol,
            'turnover_15m': round(turnover_15m, 2),
            'vwap': round(vwap, 2),
            'vah': round(vah, 2),
            'val': round(val, 2),
            'pct_change': pct_change,
            'flow_source': 'nse_oi_spurts_data_first',
            'spurt_info': {
                'avg_in_oi_pct': spurt_rec.get('avg_in_oi_pct', 0.0),
                'intraday_d_oi_pct_per_min': spurt_rec.get('intraday_d_oi_pct_per_min', 0.0),
                'contract_buckets': spurt_rec.get('contract_buckets', [])[:4],
                'spurt_score': spurt_rec.get('spurt_score', 0.0),
            },
            'futures_flow': {
                'fut_state': opt.get('fut_state', 'UNAVAILABLE'),
                'fut_score': float(opt.get('fut_score', 0.0) or 0.0),
                'fut_oi_chg_ratio': float(opt.get('fut_oi_chg_ratio', 0.0) or 0.0),
            },
            'exhaustion_metrics': exh,
            'verified_opt': opt,
            'passed': True,
            'setup_mode': 'DATA_FIRST_OI_SPURT',
            'tier_reason': f"DATA_FIRST_{direction}_OI_SPURT_{opt.get('fut_state', 'NA')}",
        }
    return None


def evaluate_panic_gap_reversal_ce(
    symbol: str,
    df_slice: pd.DataFrame,
    live_q: Optional[Dict[str, Any]],
    nifty_regime: Dict[str, Any],
    data_feed: LiveMarketDataFeed,
    is_index: bool = False,
    live_spot_override: Optional[float] = None,
    opt_override: Optional[Dict[str, Any]] = None,
) -> Optional[Dict[str, Any]]:
    """
    Strictly causal morning broad-panic gap-down rebound CE lane (09:20-09:45 IST).
    Empirical basis:
      - 5-yr index study (2022-2026): NIFTY gap <= -1.0% -> CE 3/4 yrs (+0.182%, 58.3% WR);
        BANKNIFTY gap <= -1.0% -> CE 5/5 yrs (+0.133%, 52.5% WR).
      - 2-yr equity anti-illusion study: isolated stock gaps failed in 2026 (-0.277%),
        whereas ALL 7 broad NIFTY panic gap-down days rebounded (+0.53% to +3.03%).
      - 60d 5m auction-settle confirm (green reclaim): 09:20 (+0.586%, 57.1% WR) / 09:25 (+0.568%, 60.7% WR).
    """
    sym_clean = symbol.upper().replace('.NS', '').replace('^', '').strip()
    if df_slice is None or len(df_slice) < 3:
        return None
    if hasattr(df_slice, 'attrs') and (df_slice.attrs.get('is_stale_lag', False) or df_slice.attrs.get('is_split_glitch', False)):
        return None
    if not hasattr(df_slice.index, 'date') or not hasattr(df_slice.index, 'hour'):
        return None

    # Mandatory broad-market panic filter (excludes failing isolated single-stock gaps!)
    n_gap = nifty_regime.get('nifty_gap_pct', None)
    try:
        n_gap_f = float(n_gap) if n_gap is not None else float('nan')
    except Exception:
        n_gap_f = float('nan')
    if (not np.isfinite(n_gap_f)) or n_gap_f > -1.00:
        return None

    today_date = df_slice.index[-1].date()
    today_bars = df_slice[df_slice.index.date == today_date]
    if len(today_bars) < 3:
        return None
    closed_today = today_bars.iloc[:-1]
    eval_bar = closed_today.iloc[-1]
    eval_ts = eval_bar.name
    eval_mins = int(eval_ts.hour) * 60 + int(eval_ts.minute)
    if eval_mins < 560 or eval_mins > 585:
        return None

    day_open = float(today_bars['open'].iloc[0])
    day_high = float(closed_today['high'].max())
    day_low = float(closed_today['low'].min())
    eval_open = float(eval_bar['open'])
    eval_high = float(eval_bar['high'])
    eval_low = float(eval_bar['low'])
    eval_close = float(eval_bar['close'])
    live_q_spot = float(live_q.get('live_spot', 0.0) or 0.0) if isinstance(live_q, dict) else 0.0
    _lso_ok = (live_spot_override is not None and np.isfinite(float(live_spot_override)) and float(live_spot_override) > 0.0)
    live_spot = float(live_spot_override) if _lso_ok else (live_q_spot if (np.isfinite(live_q_spot) and live_q_spot > 0.0) else float(today_bars['close'].iloc[-1]))

    if (not is_index) and ((not np.isfinite(live_spot)) or live_spot < max(400.0, float(MIN_STOCK_PRICE))):
        return None

    prior_close_attr = df_slice.attrs.get('prior_close', None) if hasattr(df_slice, 'attrs') else None
    live_q_prev = float(live_q.get('previous_close', 0.0) or 0.0) if isinstance(live_q, dict) else 0.0
    ref_close_base = float(prior_close_attr) if (prior_close_attr is not None and float(prior_close_attr) > 0.0) else (live_q_prev if live_q_prev > 0.0 else 0.0)
    if ref_close_base <= 0.0 or day_open <= 0.0:
        return None

    gap_pct = ((day_open - ref_close_base) / ref_close_base) * 100.0
    min_gap, max_gap = (-5.00, -1.00) if is_index else (-8.00, -1.50)
    if not (min_gap <= gap_pct <= max_gap):
        return None
    # Require meaningful remaining rebound room below prior close
    if eval_close >= ref_close_base * (0.996 if is_index else 0.992):
        return None

    # Green reclaim confirmation bar closing in upper 40%
    bar_rng = max(1e-6, eval_high - eval_low)
    close_pos = (eval_close - eval_low) / bar_rng
    if not (eval_close > eval_open and close_pos >= 0.60 and eval_close >= day_low * 1.001):
        return None

    # Structural SL behind opening low clamped [0.60%, 1.50%] stk / [0.25%, 0.45%] idx
    raw_sl_pct = (eval_close - (day_low * 0.9985)) / max(1.0, eval_close)
    if is_index:
        risk_pct = round(max(0.0025, min(0.0045, raw_sl_pct)), 4)
    else:
        risk_pct = round(max(0.0060, min(0.0150, raw_sl_pct)), 4)
    target_price = round(max(eval_close * (1.0 + 1.5 * risk_pct), min(ref_close_base, eval_close * (1.0 + 2.0 * risk_pct))), 2)
    opt_risk_pct = min(0.0100, max(0.0050, risk_pct)) if not is_index else None

    # Keep execution fail-closed via live bid/ask liquidity, spread, IV, Theta/1R & Call-wall check
    if opt_override is not None:
        opt = opt_override
    elif getattr(data_feed, 'is_backtest', False):
        opt = data_feed.compute_option_pricing(
            spot_price=eval_close,
            direction='CALL',
            symbol=sym_clean,
            target_price=target_price,
            is_index=is_index,
            daily_atr=0.0,
            spot_prior_close=ref_close_base,
            risk_pct=opt_risk_pct,
            is_extended_move=False,
        )
    else:
        opt = data_feed.compute_option_pricing(
            spot_price=eval_close,
            direction='CALL',
            symbol=sym_clean,
            target_price=target_price,
            is_index=is_index,
            daily_atr=0.0,
            risk_pct=opt_risk_pct,
            eval_mins=eval_mins,
            is_extended_move=False,
        )

    if not opt or not opt.get('is_liquid', False):
        _reject(sym_clean, f"PANIC_GAP_G4 {(opt or {}).get('rejected_reason', 'NO_OPTION_DATA')}")
        return None

    _opt_spot = float(opt.get('live_spot') or 0.0)
    if (not getattr(data_feed, 'is_backtest', False)) and (opt_override is None) and _opt_spot <= 0.0:
        _reject(sym_clean, 'PANIC_GAP_MISSING_NSE_OC_SPOT')
        return None
    if _opt_spot > 0.0 and (_opt_spot < day_low or abs(_opt_spot - eval_close) / max(1.0, eval_close) > (0.0040 if is_index else 0.0080)):
        _reject(sym_clean, 'PANIC_GAP_SPOT_DRIFT_OR_NEW_LOW')
        return None

    _gap_depth_pts = min(25.0, abs(gap_pct) * (10.0 if is_index else 4.0))
    _reclaim_pts = min(25.0, close_pos * 25.0)
    _oi_pts = _compute_graduated_p4_score(float(opt.get('oi_score', 0.0) or 0.0), fut_bonus=float(opt.get('fut_score', 0.0) or 0.0))
    _panic_score = round(min(100.0, 20.0 + _gap_depth_pts + _reclaim_pts + _oi_pts), 2)
    _eff_sl = float(opt.get('eff_spot_sl_pct') or risk_pct)
    _final_entry = _opt_spot if ((not _lso_ok) and _opt_spot > 0.0) else live_spot
    _clear_rejection(sym_clean)
    return {
        'symbol': sym_clean,
        'is_index': is_index,
        'direction': 'CALL',
        'spot_price': round(eval_close, 2),
        'entry_price': round(float(_final_entry), 2),
        'score': _panic_score,
        'risk_pct': round(_eff_sl, 5),
        'gap_pct': round(gap_pct, 2),
        'nifty_gap_pct': round(n_gap_f, 2),
        'target_price': target_price,
        'pillar_scores': {
            'p1_volume': 25.0,
            'p2_delta': round(_reclaim_pts, 2),
            'p3_profile': round(_gap_depth_pts, 2),
            'p4_oi': _oi_pts,
            'p5_candle': round(close_pos * 5.0, 2),
        },
        'stock_atr': 0.0,
        'rvol': 0.0,
        'pct_change': round(((eval_close - ref_close_base) / ref_close_base) * 100.0, 2),
        'flow_source': 'panic_gap_auction_reclaim',
        'verified_opt': opt,
        'passed': True,
        'setup_mode': 'PANIC_GAP_REVERSAL_CE',
        'tier_reason': f'PANIC_GAP_REVERSAL_CE_CONFIRMED (NiftyGap={n_gap_f:.2f}%, SymGap={gap_pct:.2f}%)',
    }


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
        # Persistent intraday Top-5 causal opening-15m RVOL lock ("Stocks in Play") — atomic sibling JSON write for restart safety
        self._daily_rvol_file: str = os.path.join(CURRENT_DIR, 'config', 'daily_rvol_lock.json')
        self._daily_rvol_date: str = ""
        self._daily_rvol_map: Dict[str, float] = {}
        self._split_rejected_today: set = set()
        self._dynamic_top_stocks_ist_min: int = -1
        try:
            _td_k = get_ist_time().strftime('%Y-%m-%d')
            if os.path.exists(self._daily_rvol_file):
                with open(self._daily_rvol_file, 'r', encoding='utf-8') as _rf:
                    _rd = json.load(_rf)
                if _rd.get('date') == _td_k and isinstance(_rd.get('rvol_map'), dict):
                    self._daily_rvol_date = _td_k
                    self._daily_rvol_map = {str(k): float(v) for k, v in _rd['rvol_map'].items()}
                    if isinstance(_rd.get('split_rejected'), list):
                        self._split_rejected_today = {str(x) for x in _rd['split_rejected']}
        except Exception as _rle:
            self.logger.warning(f"[DAILY RVOL LOAD WARNING]: {_rle}")

    def _save_daily_rvol_lock(self) -> None:
        """Atomically persists daily Top-5 RVOL lock JSON via temp file + os.replace."""
        try:
            os.makedirs(os.path.dirname(self._daily_rvol_file), exist_ok=True)
            _tmp_p = f"{self._daily_rvol_file}.tmp"
            with open(_tmp_p, 'w', encoding='utf-8') as _wf:
                json.dump({'date': self._daily_rvol_date, 'rvol_map': self._daily_rvol_map, 'split_rejected': sorted(self._split_rejected_today)}, _wf, indent=2)
            os.replace(_tmp_p, self._daily_rvol_file)
        except Exception as _rwe:
            self.logger.debug(f"[DAILY RVOL SAVE WARNING]: {_rwe}")

    def get_dynamic_top_liquid_stocks(self, all_raw_symbols: List[str], top_n: int = 45) -> List[str]:
        """
        Real Intraday RVOL + Intraday Range x Log-Liquidity Ranking (keeps active mid-beta movers like
        BDL/SYRMA/DATAPATTNS visible alongside liquid leaders when 15m cash turnover >= 8 Cr).
        Falls back to base daily selection only pre-market when intraday 1m bars have not opened.
        """
        now = time.time()
        _cur_ist_liq = get_ist_time()
        _cur_m_liq_chk = _cur_ist_liq.hour * 60 + _cur_ist_liq.minute
        _pre_open_stale = (getattr(self, '_dynamic_top_stocks_ist_min', -1) < 570 and _cur_m_liq_chk >= 570)
        if self._dynamic_top_stocks and (not _pre_open_stale) and (now - self._dynamic_top_stocks_ts < 60.0):
            return self._dynamic_top_stocks[:top_n]
        try:
            t15_map, pct_map, rng_map, rv_map = fetch_batch_intraday_15m_metrics(all_raw_symbols)
            if len(t15_map) >= min(20, max(5, top_n // 2)):
                def _intraday_liq_key(s: str) -> float:
                    su = s.upper().replace('.NS', '').replace('^', '').strip()
                    t15_cr = float(t15_map.get(su, 0.0) or 0.0) / 1e7
                    if t15_cr < 1.0:
                        return t15_cr / 10.0
                    rv_boost = 1.0 + min(2.0, max(0.0, float(rv_map.get(su, 1.0) or 1.0) - 1.0) * 0.35)
                    # S11 "Stocks in Play": do NOT penalize active high-range / moving stocks
                    return math.log1p(t15_cr) * rv_boost

                sorted_syms = sorted(all_raw_symbols, key=_intraday_liq_key, reverse=True)
                self._dynamic_top_stocks = sorted_syms
                self._dynamic_top_stocks_ts = now
                self._dynamic_top_stocks_ist_min = _cur_m_liq_chk
                top_stocks = sorted_syms[:top_n]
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
            if (
                df_nifty is not None
                and len(df_nifty) >= 5
                and not (hasattr(df_nifty, 'attrs') and df_nifty.attrs.get('is_stale_lag', False))
                and df_nifty.index[-1].date() == get_ist_time().date()
            ):
                today_date = df_nifty.index[-1].date()
                today_n = df_nifty[df_nifty.index.date == today_date]
                if len(today_n) >= 2:
                    n_open = float(today_n['open'].iloc[0])
                    n_prior_c = df_nifty.attrs.get('prior_close', None)
                    closed_5 = today_n.iloc[:-1].tail(5)
                    rng_15m = float(closed_5['high'].max() - closed_5['low'].min())
                    n_prof = compute_volume_profile(df_nifty, is_index=True)
                    n_cvd = compute_real_session_cvd(df_nifty, is_index=True)
                    n_aft = _compute_afternoon_anchors(df_nifty, is_index=True)
                    # Use strictly closed eval bar for Live vs Backtest parity; only enrich missing prior_close from bulk snapshot
                    n_close = float(today_n.iloc[-2]['close'])
                    nse_n = fetch_bulk_nse_snapshot(force_refresh=False).get('NIFTY', {})
                    if (not n_prior_c or float(n_prior_c) <= 0.0) and isinstance(nse_n, dict):
                        if float(nse_n.get('previous_close', 0.0) or 0.0) > 0.0:
                            n_prior_c = float(nse_n['previous_close'])
                    n_vwap = float(n_prof.get('vwap', n_close))
                    n_adr_val = float(df_nifty.attrs.get('adr_pct', 0.80) or 0.80)
                    reg_out = build_nifty_macro_regime(
                        n_open, n_close, n_vwap, n_cvd, rng_15m,
                        base_regime=base_regime, n_prior_close=n_prior_c,
                        n_base_1230=n_aft.get('base_1230'), n_vwap_aft=n_aft.get('vwap_aft'),
                        n_eval_ts=today_n.index[-2], n_adr_pct=n_adr_val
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
                    self.nifty_regime_cache = None
            else:
                base_regime.update({
                    'allow_call': False, 'allow_put': False,
                    'allow_stock_call': False, 'allow_stock_put': False,
                    'nifty_pct': None, 'nifty_15m_range': 0.0, 'is_nifty_frozen': True,
                    'nifty_above_vwap': False, 'nifty_below_vwap': False,
                    'nifty_cvd_pos': False, 'nifty_cvd_neg': False
                })
                self.nifty_regime_cache = None
        except Exception as _re:
            self.logger.warning(f"[NIFTY REGIME ERROR]: {_re} (stocks fail-closed until NIFTY recovers)")
            base_regime.update({
                'allow_call': False, 'allow_put': False,
                'allow_stock_call': False, 'allow_stock_put': False,
                'nifty_pct': None, 'nifty_15m_range': 0.0, 'is_nifty_frozen': True,
                'nifty_above_vwap': False, 'nifty_below_vwap': False,
                'nifty_cvd_pos': False, 'nifty_cvd_neg': False
            })
            self.nifty_regime_cache = None

        return base_regime

    def run_screener(self, ignore_window: bool = False, send_heartbeat: bool = True, cycle_num: Optional[int] = None):
        """
        Executes one full live scan cycle using the 5-Pillar Institutional Engine.
        """
        ist_now = get_ist_time()
        ist_time_str = ist_now.strftime('%I:%M:%S %p IST')

        if not ignore_window and not is_in_active_trading_slab(ist_now):
            print(f"[SLAB CHECK]: {ist_time_str} is outside active slabs (09:30-11:15 & 13:15-14:15). Running status heartbeat.")
            return

        print(f"\n=======================================================")
        print(f"  ALPHA 5-PILLAR PRE-MOVE ENGINE | {ist_now.strftime('%d-%b-%Y %I:%M:%S %p IST')}")
        print(f"  Architecture: 5 Pillars Pure Data Pre-Move (Zero Candle-Color Blockers)")
        print(f"=======================================================")

        self.update_open_paper_trades()

        # Enforce Slab Runway Buffer (Morning: 10:45 idx / 10:55 stk - 11:15 | Afternoon: 13:45 idx / 13:55 stk - 14:15)
        if not ignore_window and not is_in_fresh_signal_window(ist_now):
            print(f"[SLAB RUNWAY BUFFER]: {ist_time_str} is in the slab runway buffer.")
            print(f"[SLAB RUNWAY BUFFER]: Fresh entries LOCKED to protect capital. Existing positions actively managed.")
            if send_heartbeat:
                cycle_str = f" (Cycle #{cycle_num})" if cycle_num else ""
                heartbeat_msg = (
                    f"🛡️ <b>ALPHA 5-PILLAR INSTITUTIONAL ENGINE{cycle_str}</b>\n"
                    f"━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━\n"
                    f"⏰ <b>Execution Time:</b> {ist_time_str}\n"
                    f"⏳ <b>Slab Runway Buffer:</b> Active (10:45 idx / 10:55 stk - 11:15 | 13:45 idx / 13:55 stk - 14:15)\n"
                    f"🔒 <b>Fresh Signals:</b> LOCKED (Minimum 20m runway required)\n"
                    f"🎯 <b>Position Management:</b> Active (Trailing SL & Targets Monitored)\n"
                    f"━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━\n"
                    f"🔒 <i>Delivered strictly to Owner Chatbot. Capital 100% Protected.</i>"
                )
                self.notifier.send_broadcast_message(heartbeat_msg, is_trade_signal=False)
            return

        with _REJECTIONS_LOCK:
            REJECTIONS.clear()
            DATA_TELEMETRY.clear()
        bulk = fetch_bulk_nse_snapshot(force_refresh=False)

        def _sync_live_q_from_1m(raw_q, df_bars):
            if df_bars is not None and not df_bars.empty:
                c_1m = float(df_bars['close'].iloc[-1])
                raw_dict = dict(raw_q) if isinstance(raw_q, dict) else {}
                if raw_dict.get('quote_source') == 'nse_live' and float(raw_dict.get('live_spot', 0.0) or 0.0) > 0.0:
                    return raw_dict
                _raw_pa = df_bars.attrs.get('prior_close', None)
                try:
                    _paf = float(_raw_pa) if _raw_pa is not None else float('nan')
                except Exception:
                    _paf = float('nan')
                _raw_pq = raw_dict.get('previous_close', 0.0)
                try:
                    _pqf = float(_raw_pq) if _raw_pq is not None else float('nan')
                except Exception:
                    _pqf = float('nan')
                p_c = _paf if (np.isfinite(_paf) and _paf > 0.0) else (_pqf if (np.isfinite(_pqf) and _pqf > 0.0) else float(df_bars['open'].iloc[0]))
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
        # Reset day-level RVOL locks BEFORE reading _forced_top5 (fixes stale yesterday carryover!)
        _today_rvol_key = ist_now.strftime('%Y-%m-%d')
        if getattr(self, '_daily_rvol_date', '') != _today_rvol_key:
            self._daily_rvol_date = _today_rvol_key
            self._daily_rvol_map = {}
            self._split_rejected_today = set()

        # =========================================================================
        # TRUE 3-STAGE DERIVATIVES-DATA-FIRST DISCOVERY (ALL ~230 F&O STOCKS IN 2 NSE CALLS!)
        # Falls back cleanly to legacy Yahoo ORB15 scan only if NSE OI Spurts is unreachable/backoff.
        # =========================================================================
        _oi_spurts_pkg = None
        _df_shortlist = []
        if allow_stock_runway and hasattr(self.data_feed, 'fetch_oi_spurts_snapshot'):
            _oi_spurts_pkg = self.data_feed.fetch_oi_spurts_snapshot()
            _cand_set = {s.upper().replace('.NS', '').replace('^', '').strip() for s in all_candidate_symbols}
            _undisp_set = {s for s in _cand_set if (ignore_window or not self.is_already_dispatched(s, ist_now))}
            _df_shortlist = discover_derivatives_first_candidates(_oi_spurts_pkg, allowed_symbols=_undisp_set, min_price=max(400.0, float(MIN_STOCK_PRICE)), top_n=18)
        _use_data_first = bool(_df_shortlist)

        if _use_data_first:
            symbols_to_scan = [x['symbol'] for x in _df_shortlist]
            _top_disp = ", ".join(f"{x['symbol']}({x['avg_in_oi_pct']:+.1f}%)" for x in _df_shortlist[:8])
            print(f"[STAGE 1 — LIVE NSE OI SPURTS]: Scanned {len((_oi_spurts_pkg or {}).get('underlyings', {}))} F&O stocks -> Top {len(symbols_to_scan)} Derivatives Leaders: {_top_disp}")
        else:
            _base_top = self.get_dynamic_top_liquid_stocks(all_candidate_symbols, top_n=120)
            _top5_lock = sorted(
                ((k, v) for k, v in self._daily_rvol_map.items() if k not in self._split_rejected_today),
                key=lambda kv: kv[1], reverse=True
            )[:STOCKS_IN_PLAY_TOP_N]
            _forced_top5 = [k for k, _ in _top5_lock]
            _merged_scan = list(dict.fromkeys(_forced_top5 + _base_top))
            symbols_to_scan = [
                s for s in _merged_scan
                if ignore_window or not self.is_already_dispatched(s.upper().replace('.NS', '').replace('^', '').strip(), ist_now)
            ] if allow_stock_runway else []

        # Synchronized Chunked Batch Prefetch (always prefetch NIFTY for macro regime VWAP; only scan enabled indices!)
        _enabled_idx_all = ALLOWED_MORNING_INDEX_SYMBOLS | ALLOWED_AFTERNOON_INDEX_SYMBOLS
        active_idx_scan = [ix for ix in INDEX_NAMES if ix in _enabled_idx_all]
        prefetch_targets = list(dict.fromkeys(['NIFTY'] + active_idx_scan + (symbols_to_scan if allow_stock_runway else [])))
        self.data_feed.prefetch_intraday_batch(prefetch_targets)

        regime = self.get_nifty_market_regime(force_refresh=True)
        print(f"[MACRO REGIME]: {regime['reason']} | Nifty Move: {regime.get('move_pts', 0.0):+.1f} pts | Gap: {regime.get('nifty_gap_pct', 0.0):+.2f}%")
        if regime.get('is_sideways_regime', False):
            print(f"[SIDEWAYS REGIME — NO OPTION BUY / CREDIT SPREAD ZONE]: Nifty 15m range compressed (ratio={regime.get('nifty_rng_15m_ratio', 0.0):.2f}x < 0.65x). Staying flat protects theta/spread.")

        # 1. Evaluate Active Indices (NIFTY, BANKNIFTY) with 5-Pillar Index Engine
        index_candidates = []
        idx_loaded = 0
        if allow_idx_window:
            for idx in active_idx_scan:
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

        # Seed already-dispatched same-slab index directions BEFORE slot reservation & correlation guard
        prior_dispatched_idx_dirs = set()
        try:
            _j_cg = os.path.join(CURRENT_DIR, 'Live_Paper_Trading_Journal.csv')
            _slab_now = get_current_trading_slab_name(ist_now)
            _today_cg = ist_now.strftime('%d-%b-%Y')
            if _slab_now and os.path.exists(_j_cg):
                _jdf_cg = pd.read_csv(_j_cg)
                if not _jdf_cg.empty and 'Date' in _jdf_cg.columns and 'Stock_Index' in _jdf_cg.columns:
                    for _, _jr in _jdf_cg[_jdf_cg['Date'].astype(str).str.contains(_today_cg, na=False)].iterrows():
                        if str(_jr.get('Stock_Index', '')).upper().strip() in INDEX_NAMES:
                            _tm_s = str(_jr.get('Signal_Time_IST', '')).strip()
                            try:
                                _t_dt = datetime.datetime.strptime(_tm_s.replace(' IST', ''), '%I:%M:%S %p')
                                _j_slab = get_current_trading_slab_name(_t_dt)
                            except Exception:
                                _j_slab = None
                            if _j_slab == _slab_now:
                                _oa = str(_jr.get('Option_Action', '')).upper()
                                _oa_toks = {tok.strip('()[] ') for tok in _oa.split()}
                                if 'CALL' in _oa_toks or 'CE' in _oa_toks:
                                    prior_dispatched_idx_dirs.add('CALL')
                                elif 'PUT' in _oa_toks or 'PE' in _oa_toks:
                                    prior_dispatched_idx_dirs.add('PUT')
        except Exception as _cge:
            self.logger.warning(f"[CORRELATION GUARD READ ERROR]: {_cge}")

        # Recompute remaining stock slots (reserve only NEW unique index directions not already dispatched in this slab)
        _uniq_idx_dirs = len({c.get('direction') for c in index_candidates if c.get('direction') not in prior_dispatched_idx_dirs})
        rem_after_idx = max(0, rem_total_slab - min(_uniq_idx_dirs, max(0, MAX_INDEX_PER_SLAB - cur_idx_slab)))
        rem_stk_slots = min(rem_after_idx, max(0, MAX_STOCKS_PER_SLAB - cur_stk_slab))
        allow_stock_runway = allow_stock_runway and (rem_stk_slots > 0 or ignore_window)

        # 2. Two-Phase Dynamic Top-120 Stock Scan with True Day-Level Top-5 Opening-15m RVOL Lock ("Stocks in Play")
        def scan_stock_phase1(sym):
            try:
                sym_clean = sym.upper().replace('.NS', '').replace('^', '').strip()
                df = self.data_feed.get_live_intraday_bars(sym_clean)
                if df is None or len(df) < 5:
                    return (None, False, None)
                live_q = _sync_live_q_from_1m(bulk.get(sym_clean), df)
                # Record causal opening-15m RVOL for day-level Top-5 ranking (shared helper with backtest)
                rvol_entry = None
                try:
                    rvol_entry = day_rvol_entry(sym_clean, df, live_q, ist_now.date())
                except Exception as _rve:
                    self.logger.debug(f"[DAILY RVOL EXTRACT SKIP] {sym_clean}: {_rve}")
                    rvol_entry = None
                sig = evaluate_5pillar_stock_engine(
                    symbol=sym_clean,
                    df_slice=df,
                    live_q=live_q,
                    nifty_regime=regime,
                    data_feed=self.data_feed,
                    skip_gate4=True
                )
                if sig and sig.get('passed', False):
                    # Strictly use day_rvol_entry() eligibility — no bypass for illiquid/missing or_turn stocks!
                    return ((sig, df, live_q), True, rvol_entry)
                return (None, True, rvol_entry)
            except Exception as _pe:
                self.logger.warning(f"Phase-1 scan error for {sym}: {_pe}")
                return (None, False, None)

        stock_candidates = []
        phase1_hits = []
        stk_loaded = 0
        day_top5_set = set()
        if allow_stock_runway and symbols_to_scan and _use_data_first:
            # STAGE 2 + STAGE 3: Derivatives-First — inspect Top 8 OI-spurt leaders directly through Option Chain + Futures OI!
            _df_t0 = time.time()
            _df_eval_cap = 8
            _df_checked = 0
            for _sp_rec in _df_shortlist:
                if _df_checked >= _df_eval_cap or (time.time() - _df_t0) > 110.0:
                    break
                _dsym = _sp_rec['symbol']
                _ddf = self.data_feed.get_live_intraday_bars(_dsym)
                if _ddf is None or len(_ddf) < 5:
                    continue
                stk_loaded += 1
                _dlq = _sync_live_q_from_1m(bulk.get(_dsym), _ddf)
                _dsig = evaluate_data_first_stock_engine(
                    symbol=_dsym,
                    spurt_rec=_sp_rec,
                    df_slice=_ddf,
                    live_q=_dlq,
                    nifty_regime=regime,
                    data_feed=self.data_feed,
                )
                if _dsig is not None:
                    stock_candidates.append(_dsig)
                    _df_checked += 1
                else:
                    # Only count against NSE OC budget if a live OC call was actually attempted
                    _r_chk = REJECTIONS.get(_dsym, '')
                    if _r_chk.startswith('DF_G4') or _r_chk.startswith('SCORE_BELOW') or _r_chk.startswith('GATE5_') or _r_chk.startswith('NSE_SPOT_'):
                        _df_checked += 1
            day_top5_set = {x['symbol'] for x in _df_shortlist[:_df_eval_cap]}
        elif allow_stock_runway and symbols_to_scan:
            with concurrent.futures.ThreadPoolExecutor(max_workers=8) as executor:
                _res_pairs = list(executor.map(scan_stock_phase1, symbols_to_scan))
            stk_loaded = sum(1 for _, ok, _ in _res_pairs if ok)
            for _, _, _rv_e in _res_pairs:
                if _rv_e is not None and _rv_e[0] not in self._split_rejected_today:
                    self._daily_rvol_map[_rv_e[0]] = _rv_e[1]
            if self._daily_rvol_map:
                self._save_daily_rvol_lock()
            # Evict already-dispatched symbols so traded/dead names never squat inside Top-5 lock slots!
            _sorted_day_rvol = sorted(
                (
                    (k, v) for k, v in self._daily_rvol_map.items()
                    if (k not in self._split_rejected_today)
                    and (ignore_window or not self.is_already_dispatched(k, ist_now))
                ),
                key=lambda kv: kv[1], reverse=True
            )
            _top5_pairs = _sorted_day_rvol[:STOCKS_IN_PLAY_TOP_N]
            day_top5_set = {k for k, _ in _top5_pairs}
            if _top5_pairs:
                print(f"[S11 TOP-5 DAY RVOL LOCK]: {', '.join(f'{k}({v:.1f}x)' for k, v in _top5_pairs)} (pool={len(self._daily_rvol_map)})")
            # STRICT Day-Level Top-5 lock: prevent sliding down to weak ORV 2.0-2.8 stocks across 4 daily slots!
            phase1_hits = [
                r for r, _, _ in _res_pairs
                if r is not None and r[0]['symbol'] in day_top5_set
            ]
            with _REJECTIONS_LOCK:
                for r, _, _ in _res_pairs:
                    if r is not None and r[0]['symbol'] not in day_top5_set:
                        REJECTIONS[r[0]['symbol']] = 'SETUP_OK_BUT_NOT_IN_TOP5_RVOL'
            phase1_hits.sort(
                key=lambda item: (float(item[0].get('open_15m_rvol', item[0].get('rvol', 0.0)) or 0.0), float(item[0].get('score', 0.0))),
                reverse=True
            )
            phase2_t0 = time.time()
            # S11 Top-5 Opening 15m RVOL cap ("Stocks in Play"): evaluate ALL locked Top-5 hits through Gate-4 (90s budget) to pick the BEST stock!
            _p2_list = phase1_hits[:STOCKS_IN_PLAY_TOP_N]
            for _p2_i, (sig_p1, df_s, lq_s) in enumerate(_p2_list):
                if (time.time() - phase2_t0) > 90.0:
                    print("[5-PILLAR PHASE-2 BUDGET]: 90s wall-clock cap reached; stopping Gate-4 scan cleanly.")
                    with _REJECTIONS_LOCK:
                        for _rem_sig, _, _ in _p2_list[_p2_i:]:
                            REJECTIONS[_rem_sig['symbol']] = 'PHASE2_BUDGET_TIMEOUT'
                    break
                # Refresh df_s & live_q if Phase-2 waited past rate limit so bar isn't 80-90s stale vs live NSE OC!
                if (time.time() - phase2_t0) >= 20.0:
                    _fresh_df_s = self.data_feed.get_live_intraday_bars(sig_p1['symbol'])
                    if _fresh_df_s is not None and len(_fresh_df_s) >= 5:
                        df_s = _fresh_df_s
                        lq_s = _sync_live_q_from_1m(bulk.get(sig_p1['symbol']), df_s)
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
                elif hasattr(self.data_feed, 'compute_option_pricing'):
                    # Evict split-poisoned symbol from Top-5 lock immediately so healthy runners aren't starved
                    _chk_oc_rej = ''
                    try:
                        _last_oi = getattr(self.data_feed, '_oc_cache', {}) or {}
                        _oc_entry = _last_oi.get(sig_p1['symbol']) or {}
                        _rec_u = float((_oc_entry.get('records') or {}).get('underlyingValue', 0.0) or 0.0) if isinstance(_oc_entry, dict) else 0.0
                        _sp_p1 = float(sig_p1.get('spot_price', 0.0) or 0.0)
                        if _rec_u <= 0.0 and bool(df_s.attrs.get('is_split_glitch', False)):
                            _chk_oc_rej = 'SPLIT_OR_STRIKE_MISMATCH'
                        elif _rec_u > 0.0 and _sp_p1 > 0.0 and (abs(_rec_u - _sp_p1) / _sp_p1) > 0.08:
                            _chk_oc_rej = 'SPLIT_OR_STRIKE_MISMATCH'
                    except Exception:
                        pass
                    if _chk_oc_rej == 'SPLIT_OR_STRIKE_MISMATCH':
                        self._split_rejected_today.add(sig_p1['symbol'])
                        self._daily_rvol_map.pop(sig_p1['symbol'], None)
                        self._save_daily_rvol_lock()
        else:
            symbols_to_scan = []

        # 2B. Broad Panic Gap-Down Reversal CE Lane (09:30-09:45 IST, strictly when NIFTY gap <= -1.00%)
        _cur_m_ist = ist_now.hour * 60 + ist_now.minute
        _n_gap_live = regime.get('nifty_gap_pct', None)
        _is_broad_panic_gap = (_n_gap_live is not None and np.isfinite(float(_n_gap_live)) and float(_n_gap_live) <= -1.00)
        if _is_broad_panic_gap and (ignore_window or (570 <= _cur_m_ist <= 585)) and allow_stock_runway and symbols_to_scan:
            _pg_cands = []
            _pg_t0 = time.time()
            for _pg_sym in symbols_to_scan[:30]:
                if (time.time() - _pg_t0) > 60.0:
                    break
                _pg_clean = _pg_sym.upper().replace('.NS', '').replace('^', '').strip()
                if (not ignore_window) and self.is_already_dispatched(_pg_clean, ist_now):
                    continue
                if any(c.get('symbol') == _pg_clean for c in stock_candidates):
                    continue
                _pg_df = self.data_feed.get_live_intraday_bars(_pg_clean)
                if _pg_df is None or len(_pg_df) < 3:
                    continue
                _pg_lq = _sync_live_q_from_1m(bulk.get(_pg_clean), _pg_df)
                _pg_sig = evaluate_panic_gap_reversal_ce(
                    symbol=_pg_clean,
                    df_slice=_pg_df,
                    live_q=_pg_lq,
                    nifty_regime=regime,
                    data_feed=self.data_feed,
                    is_index=False,
                )
                if _pg_sig and _pg_sig.get('passed', False):
                    _pg_cands.append(_pg_sig)
            if _pg_cands:
                print(f"[PANIC GAP REVERSAL CE]: {len(_pg_cands)} broad-panic rebound candidate(s) verified.")
                stock_candidates.extend(_pg_cands)

        print(f"[5-PILLAR SCAN COMPLETE]: Scanned {len(active_idx_scan)} Indices ({idx_loaded} loaded) & {len(symbols_to_scan)} Stocks ({stk_loaded} loaded).")
        print(f"[5-PILLAR DISCOVERY]: {len(index_candidates)} Index candidate(s), {len(stock_candidates)} Stock candidate(s).")

        with _REJECTIONS_LOCK:
            for _sym in sorted(day_top5_set):
                if _sym not in REJECTIONS and not any(c['symbol'] == _sym for c in stock_candidates):
                    REJECTIONS[_sym] = 'NOT_RESCANNED_OR_NOT_IN_PHASE1'
        print(format_data_telemetry())
        print(format_rejections())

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
        # Pick the BEST verified stock across all checked Phase-2 hits (combined P1-P5 score incl. real Gate-4 OI, tie-break by open_15m_rvol)
        stk_cands.sort(key=lambda x: (float(x.get('score', 0.0)), float(x.get('open_15m_rvol', x.get('rvol', 0.0)) or 0.0)), reverse=True)

        verified_super_trades = []
        dispatched_idx_dirs = set(prior_dispatched_idx_dirs)
        for icand in idx_cands:
            if total_slab_dispatched >= MAX_SLAB_TRADES or cur_idx_count >= MAX_INDEX_PER_SLAB:
                break
            if icand.get('direction') in dispatched_idx_dirs:
                print(f"[CORRELATION GUARD]: Skipping same-direction {icand['symbol']} {icand.get('direction')} (already taking 1 index {icand.get('direction')}).")
                continue
            verified_super_trades.append(icand)
            dispatched_idx_dirs.add(icand.get('direction'))
            cur_idx_count += 1
            total_slab_dispatched += 1

        for scand in stk_cands:
            if total_slab_dispatched >= MAX_SLAB_TRADES or cur_stk_count >= MAX_STOCKS_PER_SLAB:
                break
            if len([c for c in verified_super_trades if not c.get('is_index', False)]) >= 1:
                break
            verified_super_trades.append(scand)
            cur_stk_count += 1
            total_slab_dispatched += 1

        if not verified_super_trades:
            ak_stat = get_akamai_status()
            if ak_stat.get('blocked'):
                diag_str = f"Akamai Cooldown ({ak_stat['remaining_secs']}s remaining — NSE OC fail-closed!)"
            elif _use_data_first:
                diag_str = f"Data-First OI Spurts Checked: {len(DATA_TELEMETRY)} | Zero OC+Futures confluence >= 70"
            else:
                diag_str = f"Phase-1 hits: {len(phase1_hits)} | Zero G4/Pillar confluence"
            print(f"[5-PILLAR DISCOVERY]: No setups passed all 5 strict institutional data gates ({diag_str}). Capital 100% Protected.")
            if send_heartbeat:
                cycle_str = f" (Cycle #{cycle_num})" if cycle_num else ""
                heartbeat_msg = (
                    f"🛡️ <b>ALPHA 5-PILLAR INSTITUTIONAL ENGINE{cycle_str}</b>\n"
                    f"━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━\n"
                    f"⏰ <b>Execution Time:</b> {ist_time_str}\n"
                    f"📊 <b>Regime:</b> {regime['reason']} ({regime.get('move_pts', 0.0):+.1f} pts)\n"
                    f"🔍 <b>Scanned:</b> {len(active_idx_scan)} Indices & {len(symbols_to_scan)} Liquid Stocks\n"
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
        # Pre-select broad liquid pool (~120 stocks) across recent 1mo daily turnover so per-day historical Top-80 has zero Day-0 blindspot
        pool_stocks = all_stk_syms[:120]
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
                    pool_stocks = [x[0] for x in scored[:120]]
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
                df_1m = df_1m.dropna(subset=['open', 'high', 'low', 'close'])
                if df_1m.empty:
                    return sym, None
                df_1m.index = df_1m.index.tz_convert('Asia/Kolkata') if df_1m.index.tz is not None else df_1m.index.tz_localize('Asia/Kolkata')
                if df_1m.index.has_duplicates:
                    df_1m = df_1m[~df_1m.index.duplicated(keep='last')]
                try:
                    df_1m = df_1m.between_time('09:15', '15:29')
                except Exception:
                    pass
                if df_1m.empty:
                    return sym, None
                is_idx_s = sym in INDEX_NAMES
                flow1, clv1, rng1 = compute_flow_ratio_1m(df_1m, is_spot_index=is_idx_s)
                df_1m['bvc_est_delta'] = (rng1 * clv1) if is_idx_s else (df_1m['volume'].astype(float).fillna(0.0).to_numpy(dtype=float) * flow1)
                has_sp_bt = ('stock splits' in df_1m.columns)
                rdays = []
                for _, s_df in df_1m.groupby(df_1m.index.date):
                    agg_bt = {'open': 'first', 'high': 'max', 'low': 'min', 'close': 'last', 'volume': 'sum', 'bvc_est_delta': 'sum'}
                    if has_sp_bt:
                        agg_bt['stock splits'] = 'sum'
                    d3 = s_df.resample('3min', label='left', closed='left').agg(agg_bt).dropna(subset=['open', 'high', 'low', 'close'])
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
                    for offset in range(1, 6):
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
        print("[BACKTEST NOTE]: Bhavcopy lacks live intraday OI spurts/orderbook/recent-vol-rate; backtest validates prior-day EOD Bhavcopy + Futures OI (STF/IDF) + VWAP/cash-vol.")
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

            # Prior day & 3-day high/low with causal split isolation (zero future leakage, Zero ATR)
            _is_3m_bt = (detect_bar_minutes(df_e) <= 3.5)
            lvl_map = {}
            for idx_d, dt_d in enumerate(dates_list):
                # Strictly causal prior-day slice for corp_action detection (zero intraday full-day lookahead!)
                df_prior_d = df_e[df_e.index.date < dt_d]
                corp_d = None if (is_idx or df_prior_d.empty) else detect_latest_corp_action_date(df_prior_d, gap_thresh=0.18)
                clean_prior_all = [pd_x for pd_x in dates_list[:idx_d] if (corp_d is None or pd_x >= corp_d)]
                prior_dates = clean_prior_all[-3:]
                _d_rows_op = df_e[df_e.index.date == dt_d]
                _prev_cl_chk = float(df_e[df_e.index.date == clean_prior_all[-1]]['close'].iloc[-1]) if clean_prior_all else 0.0
                _today_op_chk = float(_d_rows_op['open'].iloc[0]) if not _d_rows_op.empty else 0.0
                _today_gap_split = (not is_idx) and (_prev_cl_chk > 0.0) and (_today_op_chk > 0.0) and (abs(_today_op_chk - _prev_cl_chk) / _prev_cl_chk >= 0.18)
                if _today_gap_split:
                    lvl_map[dt_d] = {'pdh': None, 'pdl': None, 'prior_close': None, 'prior_3d_high': None, 'prior_3d_low': None, 'pd_poc': None, 'pd_vah': None, 'pd_val': None, 'adr_pct': None, 'open_15m_rvol': None, 'is_split_glitch': True}
                elif prior_dates:
                    prev_bars = df_e[df_e.index.date == prior_dates[-1]]
                    p3_bars = df_e[np.isin(df_e.index.date, prior_dates)]
                    pb_tp = ((prev_bars['high'] + prev_bars['low'] + prev_bars['close']) / 3.0).astype(float).values
                    pb_w = np.maximum(1.0, prev_bars['volume'].astype(float).values) if (not is_idx and 'volume' in prev_bars.columns and float(prev_bars['volume'].sum()) > 0) else np.maximum(0.5, (prev_bars['high'] - prev_bars['low']).astype(float).values)
                    pd_poc, pd_vah, pd_val = compute_true_vap_70(
                        pb_tp, pb_w,
                        base_price=float(prev_bars['open'].astype(float).iloc[0]),
                        lo_arr=prev_bars['low'].astype(float).values,
                        hi_arr=prev_bars['high'].astype(float).values,
                    )
                    adr_list = []
                    for p_dt in prior_dates:
                        p_b = df_e[df_e.index.date == p_dt]
                        if len(p_b) >= 5 and float(p_b['open'].iloc[0]) > 0.0:
                            adr_list.append(((float(p_b['high'].max()) - float(p_b['low'].min())) / float(p_b['open'].iloc[0])) * 100.0)
                    _d_or_b = df_e[(df_e.index.date == dt_d) & ((df_e.index.hour * 60 + df_e.index.minute) >= 555) & ((df_e.index.hour * 60 + df_e.index.minute) < 570)]
                    _or_rvol_d = None
                    if (not is_idx) and (not _d_or_b.empty):
                        _t_or_m = _d_or_b.groupby(_d_or_b.index.strftime('%H:%M'))['volume'].sum().to_dict()
                        _min_or_b = 4 if _is_3m_bt else 3
                        if sum(1 for v in _t_or_m.values() if float(v or 0.0) > 0.0) >= _min_or_b and clean_prior_all:
                            _p_or_df = df_e[np.isin(df_e.index.date, clean_prior_all[-10:])]
                            _p_or_df = _p_or_df[((_p_or_df.index.hour * 60 + _p_or_df.index.minute) >= 555) & ((_p_or_df.index.hour * 60 + _p_or_df.index.minute) < 570)].copy()
                            _slot_rs = []
                            if not _p_or_df.empty:
                                _p_or_df['_slot'] = _p_or_df.index.strftime('%H:%M')
                                _p_or_df['_vnz'] = pd.to_numeric(_p_or_df['volume'], errors='coerce').replace(0.0, np.nan)
                                for _sl, _tv_r in _t_or_m.items():
                                    _tv_f = float(_tv_r or 0.0)
                                    _hv = _p_or_df.loc[_p_or_df['_slot'] == _sl, '_vnz'].dropna()
                                    if _tv_f > 0.0 and len(_hv) >= 2 and float(_hv.median()) > 0.0:
                                        _slot_rs.append(_tv_f / float(_hv.median()))
                            if len(_slot_rs) >= _min_or_b:
                                _or_rvol_d = round(float(np.median(_slot_rs)), 2)
                    lvl_map[dt_d] = {
                        'pdh': float(prev_bars['high'].max()),
                        'pdl': float(prev_bars['low'].min()),
                        'prior_close': float(prev_bars['close'].iloc[-1]),
                        'prior_3d_high': float(p3_bars['high'].max()),
                        'prior_3d_low': float(p3_bars['low'].min()),
                        'pd_poc': pd_poc,
                        'pd_vah': pd_vah,
                        'pd_val': pd_val,
                        'adr_pct': round(float(np.median(adr_list)), 2) if adr_list else None,
                        'open_15m_rvol': _or_rvol_d,
                        'is_split_glitch': False,
                    }
                else:
                    lvl_map[dt_d] = {'pdh': None, 'pdl': None, 'prior_close': None, 'prior_3d_high': None, 'prior_3d_low': None, 'pd_poc': None, 'pd_vah': None, 'pd_val': None, 'adr_pct': None, 'open_15m_rvol': None, 'is_split_glitch': False}
            sym_day_levels[sym] = lvl_map

            # Historical slot average volume (prior 5 clean post-split sessions matching HH:MM, zero-masked!)
            if not is_idx and 'volume' in df_e.columns:
                slot_keys = df_e.index.strftime('%H:%M')
                df_e['_slot'] = slot_keys
                df_e['_date'] = df_e.index.date
                hist_map = {}
                for idx_d, dt_d in enumerate(dates_list):
                    df_prior_dh = df_e[df_e.index.date < dt_d]
                    corp_dh = detect_latest_corp_action_date(df_prior_dh, gap_thresh=0.18) if not df_prior_dh.empty else None
                    prev_ds = [pd_x for pd_x in dates_list[:idx_d] if (corp_dh is None or pd_x >= corp_dh)][-5:]
                    if prev_ds:
                        sub_s = df_e[np.isin(df_e['_date'], prev_ds)]
                        hist_map[dt_d] = sub_s.assign(_vnz=sub_s['volume'].replace(0.0, np.nan)).groupby('_slot')['_vnz'].median().fillna(0.0).to_dict()
                    else:
                        hist_map[dt_d] = {}
                df_e['hist_slot_vol'] = [hist_map.get(dt_d, {}).get(sl, 0.0) for dt_d, sl in zip(df_e['_date'], df_e['_slot'])]
                df_e.drop(columns=['_slot', '_date'], inplace=True)
            else:
                df_e['hist_slot_vol'] = 0.0

            # Pure Data BVC delta (preserve 1m sub-bar sum if already fetched; CLV fallback otherwise) & intraday CVD
            hi = df_e['high'].astype(float).values
            lo = df_e['low'].astype(float).values
            cl = df_e['close'].astype(float).values
            rng = np.maximum(1e-6, hi - lo)
            clv = np.clip((2.0 * cl - hi - lo) / rng, -1.0, 1.0)
            wts = np.maximum(0.0, df_e['volume'].astype(float).values) if (not is_idx and 'volume' in df_e.columns) else rng
            if 'bvc_est_delta' not in df_e.columns or df_e['bvc_est_delta'].isna().any():
                df_e['bvc_est_delta'] = clv * wts
            df_e['cvd'] = df_e.groupby(df_e.index.date)['bvc_est_delta'].cumsum()

            # Per-bar running VWAP, VAH, VAL (no lookahead, safe cum_w == 0 guard -> tp fallback, never 0.5*tp!)
            tp = (hi + lo + cl) / 3.0
            prof_w = wts if not is_idx else np.maximum(0.5, rng)
            df_e['_tp_w'] = tp * prof_w
            df_e['_tp2_w'] = (tp ** 2) * prof_w
            df_e['_w'] = prof_w
            cum_tp_w = df_e.groupby(df_e.index.date)['_tp_w'].cumsum().to_numpy(dtype=float)
            cum_tp2_w = df_e.groupby(df_e.index.date)['_tp2_w'].cumsum().to_numpy(dtype=float)
            cum_w_raw = df_e.groupby(df_e.index.date)['_w'].cumsum().to_numpy(dtype=float)
            safe_cw = np.where(cum_w_raw > 0.0, cum_w_raw, 1.0)
            vwap_arr = np.where(cum_w_raw > 0.0, cum_tp_w / safe_cw, tp)
            df_e['vwap'] = vwap_arr
            vw_var = np.where(cum_w_raw > 0.0, np.maximum(0.0, (cum_tp2_w / safe_cw) - (vwap_arr ** 2)), 0.0)
            vw_std = np.sqrt(vw_var)
            df_e['vah'] = df_e['vwap'] + 1.28 * vw_std
            df_e['val'] = df_e['vwap'] - 1.28 * vw_std
            # Unified bar-by-bar Developing 70% Histogram VAP for BOTH Stocks & Indices (exact Live parity!)
            poc_vals, vah_vals, val_vals = [], [], []
            for _, g_df in df_e.groupby(df_e.index.date):
                has_gv = (not is_idx) and ('volume' in g_df.columns and float(g_df['volume'].astype(float).sum()) > 0.0)
                gp_l, gh_l, gl_l = compute_developing_true_vap(g_df, is_index=is_idx, has_real_vol=has_gv)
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
                idf['const_turnover'] = rupee_turn_sum
                idf['volume'] = wt_sum
                # Rupee-consistent bvc_est_delta/cvd (matches Live live_data_feed.py!)
                idf['bvc_est_delta'] = rupee_delta_sum.values
                idf['cvd'] = idf.groupby(idf.index.date)['bvc_est_delta'].cumsum()
                # Re-weight Index VWAP/VAH/VAL by genuine constituent rupee turnover (parity with Live!)
                tp_i = (idf['high'].astype(float) + idf['low'].astype(float) + idf['close'].astype(float)) / 3.0
                pw_i = np.maximum(0.0, rupee_turn_sum.astype(float)) if float(rupee_turn_sum.sum()) > 0.0 else np.maximum(0.0, wt_sum.astype(float))
                idf['_tp_wi'] = tp_i * pw_i
                idf['_tp2_wi'] = (tp_i ** 2) * pw_i
                idf['_wi'] = pw_i
                ctw = idf.groupby(idf.index.date)['_tp_wi'].cumsum().to_numpy(dtype=float)
                ct2w = idf.groupby(idf.index.date)['_tp2_wi'].cumsum().to_numpy(dtype=float)
                cw_raw = idf.groupby(idf.index.date)['_wi'].cumsum().to_numpy(dtype=float)
                tp_i_arr = tp_i.to_numpy(dtype=float)
                safe_cwi = np.where(cw_raw > 0.0, cw_raw, 1.0)
                vw_i_arr = np.where(cw_raw > 0.0, ctw / safe_cwi, tp_i_arr)
                idf['vwap'] = vw_i_arr
                vstd = np.sqrt(np.where(cw_raw > 0.0, np.maximum(0.0, (ct2w / safe_cwi) - (vw_i_arr ** 2)), 0.0))
                # Unified 70% Histogram VAP POC/VAH/VAL for indices (matches Live feed!)
                poc_i, vah_i, val_i = [], [], []
                for _, gi in idf.groupby(idf.index.date):
                    has_giv = float(gi['const_volume'].astype(float).sum()) > 0.0
                    gpi, ghi, gli = compute_developing_true_vap(gi, is_index=True, has_real_vol=has_giv)
                    poc_i.extend(gpi)
                    vah_i.extend(ghi)
                    val_i.extend(gli)
                if len(poc_i) == len(idf):
                    idf['poc'] = poc_i
                    idf['vah'] = vah_i
                    idf['val'] = val_i
                else:
                    idf['vah'] = idf['vwap'] + 1.28 * vstd
                    idf['val'] = idf['vwap'] - 1.28 * vstd
                idf.drop(columns=['_tp_wi', '_tp2_wi', '_wi'], inplace=True)
                idf['_slot'] = idf.index.strftime('%H:%M'); idf['_date'] = idf.index.date
                ds_i = sorted(list(set(idf['_date'])))
                for ii, dd in enumerate(ds_i):
                    if ii > 0 and dd in sym_day_levels.get(isym, {}):
                        _pv_b = idf[idf['_date'] == ds_i[ii - 1]]
                        if not _pv_b.empty and float(_pv_b['const_turnover'].sum()) > 0.0:
                            _ptp = ((_pv_b['high'] + _pv_b['low'] + _pv_b['close']) / 3.0).astype(float).values
                            _p_poc, _p_vah, _p_val = compute_true_vap_70(
                                _ptp,
                                _pv_b['const_turnover'].astype(float).values,
                                base_price=float(_pv_b['open'].astype(float).iloc[0]),
                                lo_arr=_pv_b['low'].astype(float).values,
                                hi_arr=_pv_b['high'].astype(float).values,
                            )
                            sym_day_levels[isym][dd].update({'pd_poc': _p_poc, 'pd_vah': _p_vah, 'pd_val': _p_val})
                hmap_i = {dd: (idf[np.isin(idf['_date'], ds_i[max(0, ii - 5):ii])].assign(_vnz=lambda x: x['const_volume'].replace(0.0, np.nan)).groupby('_slot')['_vnz'].median().fillna(0.0).to_dict() if ii > 0 else {}) for ii, dd in enumerate(ds_i)}
                idf['hist_slot_vol'] = [hmap_i.get(dd, {}).get(sl, 0.0) for dd, sl in zip(idf['_date'], idf['_slot'])]
                tmap_i = {dd: (idf[np.isin(idf['_date'], ds_i[max(0, ii - 5):ii])].assign(_tnz=lambda x: x['const_turnover'].replace(0.0, np.nan)).groupby('_slot')['_tnz'].median().fillna(0.0).to_dict() if ii > 0 else {}) for ii, dd in enumerate(ds_i)}
                idf['hist_slot_turn'] = [tmap_i.get(dd, {}).get(sl, 0.0) for dd, sl in zip(idf['_date'], idf['_slot'])]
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

            def compute_option_pricing(self, spot_price: float, direction: str = 'CALL', symbol: str = '', target_price: Optional[float] = None, is_index: bool = False, daily_atr: float = 0.0, spot_prior_close: float = 0.0, risk_pct: Optional[float] = None, eval_mins: Optional[int] = None, is_extended_move: bool = False, intraday_move_pct: Optional[float] = None) -> Dict[str, Any]:
                oi_res = verify_authoritative_bhavcopy_oi(symbol, self.trade_date, spot_price, direction, target_price=target_price, is_index=is_index, spot_prior_close=spot_prior_close, min_dte=2, is_extended_move=is_extended_move)
                if not oi_res.get('confluent', False):
                    return {'is_live_chain_verified': False, 'is_liquid': False, 'rejected_reason': oi_res.get('reason', 'OI_FAIL')}
                sym_c = symbol.upper().strip()
                bhav_ltp = float(oi_res.get('selected_ltp') or oi_res.get('atm_ltp') or 0.0)
                if bhav_ltp <= 0.50:
                    return {'is_live_chain_verified': False, 'is_liquid': False, 'rejected_reason': 'FAIL_CLOSED_NO_BHAV_LTP'}
                # Ratio-based premium floor (replaces raw Rs 12 / Rs 42 / Rs 140 magic numbers!)
                _min_prem_spot_bt = 0.0020 if is_index else 0.0080
                if (bhav_ltp / max(1.0, spot_price)) < _min_prem_spot_bt:
                    return {'is_live_chain_verified': False, 'is_liquid': False, 'rejected_reason': 'FAIL_CLOSED_PREM_TO_SPOT_TOO_LOW'}
                entry_p = round(bhav_ltp, 2)
                sel_delta = float(oi_res.get('delta') or 0.675)
                if is_index:
                    idx_sl_pct = 0.0030 if 'BANK' in sym_c else 0.0025
                    spot_opt_sl = round(sel_delta * idx_sl_pct * spot_price, 2)
                    sl_pts = _compute_index_option_sl_pts(sym_c, entry_p, spot_opt_sl, eff_delta=sel_delta, ref_spot=spot_price)
                else:
                    spot_sl_pct = float(risk_pct) if (risk_pct is not None and 0.0050 <= float(risk_pct) <= 0.0100) else 0.0070
                    raw_opt_sl = sel_delta * (spot_sl_pct * spot_price)
                    sl_pts = round(max(0.08 * entry_p, min(0.22 * entry_p, raw_opt_sl)), 2)
                sl_val = round(max(0.05, entry_p - sl_pts), 2)
                risk_rs = round(max(0.05, entry_p - sl_val), 2)
                eff_spot_sl_pct = (risk_rs / sel_delta) / max(1.0, spot_price)
                _min_noise_sl_pct = 0.0018 if is_index else 0.0040
                if eff_spot_sl_pct < _min_noise_sl_pct:
                    return {'is_live_chain_verified': False, 'is_liquid': False, 'rejected_reason': f'SL_TOO_TIGHT_NOISE_TRAP ({eff_spot_sl_pct*100:.3f}% < {_min_noise_sl_pct*100:.2f}% spot)'}
                t1_pts = round(2.0 * risk_rs, 2)
                t2_pts = round(4.0 * risk_rs, 2)
                _bt_true_atm = float(oi_res.get('atm_strike') or spot_price)
                _bt_sel = float(oi_res.get('selected_strike') or _bt_true_atm)
                _bt_stk_s = f"{int(_bt_sel)}" if _bt_sel == int(_bt_sel) else f"{_bt_sel:.1f}"
                return {
                    'is_live_chain_verified': True,
                    'is_liquid': True,
                    'oi_score': float(oi_res.get('score', 12.0)),
                    'fut_score': float(oi_res.get('fut_score', 0.0) or 0.0),
                    'fut_state': str(oi_res.get('fut_state', 'UNAVAILABLE')),
                    'fut_oi_chg_ratio': float(oi_res.get('fut_oi_chg_ratio', 0.0) or 0.0),
                    'entry_price': entry_p,
                    'entry_premium': entry_p,
                    # Do NOT populate live_spot with eval_close so ActiveOptionTrade enters at TRUE Next-Bar Open!
                    'live_spot': None,
                    'quantity': int(lot_map.get(sym_c) or get_symbol_lot_size(sym_c)),
                    'sl_price': sl_val,
                    'stop_loss': sl_val,
                    'target_1': round(entry_p + t1_pts, 2),
                    'target_2': round(entry_p + t2_pts, 2),
                    'contract': f"{sym_c} {_bt_stk_s} {'CE' if direction == 'CALL' else 'PE'}",
                    'contract_name': f"{sym_c} {_bt_stk_s} {'CE' if direction == 'CALL' else 'PE'}",
                    'atm_strike': _bt_sel,
                    'selected_strike': _bt_sel,
                    'true_atm_strike': _bt_true_atm,
                    'delta': round(sel_delta, 3),
                    'dte': int(oi_res.get('dte', 10) or 10),
                    'eff_spot_sl_pct': round(eff_spot_sl_pct, 5),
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
                bar_turn = (sdf_d['close'].astype(float) * sdf_d['volume'].astype(float)) / 1e7
                _bars_15m = max(1, int(round(15.0 / max(1.0, detect_bar_minutes(sdf_d)))))
                roll15 = bar_turn.rolling(_bars_15m, min_periods=1).sum()
                hv_s = np.maximum(1.0, sdf_d['hist_slot_vol'].astype(float))
                rv_m = np.where(sdf_d['hist_slot_vol'].astype(float) > 0.0, sdf_d['volume'].astype(float) / hv_s, 1.0)
                rv_boost = 1.0 + np.minimum(2.0, np.maximum(0.0, rv_m - 1.0) * 0.35)
                _liq_m = (sdf_d.index.hour * 60 + sdf_d.index.minute)
                _liq_fl_s = np.where(_liq_m < 585, 5.0, 6.0)
                raw_score = pd.Series(
                    np.where(roll15 >= _liq_fl_s, np.log1p(roll15) * rv_boost, roll15 / 10.0),
                    index=sdf_d.index
                )
                # Shift by 1 bar so score at curr_t uses strictly closed bars (< curr_t, zero lookahead!)
                day_liq_scores[ssym] = raw_score.shift(1).fillna(0.0)
            m_slab_traded = set()
            a_slab_traded = set()
            m_idx_dirs = set()
            a_idx_dirs = set()
            m_idx_count = 0
            m_stk_count = 0
            a_idx_count = 0
            a_stk_count = 0

            active_positions: List[ActiveOptionTrade] = []
            day_rvol_map: Dict[str, float] = {}

            for curr_t in day_timestamps:
                m_mins = curr_t.hour * 60 + curr_t.minute
                is_m_fresh = (m_mins < 700)

                # Slab force-close FIRST at bar OPEN (fixes 3-minute post-11:15/14:15 lookahead!)
                if (675 <= m_mins < 700) or (m_mins >= 855):
                    for tr in active_positions:
                        df_asset = asset_data.get(tr.sym)
                        if df_asset is not None and curr_t in df_asset.index:
                            b_exit = float(df_asset.loc[curr_t]['open'])
                        elif df_asset is not None:
                            _prior_ex = df_asset[(df_asset.index.date == d) & (df_asset.index < curr_t)]
                            b_exit = float(_prior_ex['close'].iloc[-1]) if not _prior_ex.empty else tr.spot_entry
                        else:
                            b_exit = tr.spot_entry
                        tr.close_eod(b_exit, curr_t)
                        all_closed_trades.append(tr)
                    active_positions = []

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
                                cvd_flipped = (cvd_now.get('cvd_slope_ratio', 0.0) < 0.0 and cvd_now['eval_bvc'] < 0.0)
                            else:
                                cvd_flipped = (cvd_now.get('cvd_slope_ratio', 0.0) > 0.0 and cvd_now['eval_bvc'] > 0.0)
                        if 'vwap' in b_row and pd.notna(b_row['vwap']) and np.isfinite(float(b_row['vwap'])) and float(b_row['vwap']) > 0:
                            b_vwap = float(b_row['vwap'])
                            b_cl = float(b_row['close'])
                            holding_vwap = (b_cl >= b_vwap * 0.999) if tr.direction == 'CALL' else (b_cl <= b_vwap * 1.001)
                        tr.update(float(b_row['high']), float(b_row['low']), float(b_row['close']), curr_t, cur_cvd_flipped=cvd_flipped, holding_vwap=holding_vwap, b_open=float(b_row['open']))
                    if tr.is_closed:
                        all_closed_trades.append(tr)
                    else:
                        still_open.append(tr)
                active_positions = still_open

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
                n_closed5 = n_slice.iloc[:-1].tail(5)
                n_rng_15m = float(n_closed5['high'].max() - n_closed5['low'].min()) if len(n_closed5) >= 3 else 25.0
                n_adr_d = float(sym_day_levels['NIFTY'].get(d, {}).get('adr_pct') or 0.80)
                regime = build_nifty_macro_regime(
                    n_open, n_close, n_vwap, n_cvd, n_rng_15m,
                    n_prior_close=n_prior_c, n_base_1230=n_aft.get('base_1230'), n_vwap_aft=n_aft.get('vwap_aft'),
                    n_eval_ts=n_eval_bar.name, n_adr_pct=n_adr_d
                )

                # Evaluate Indices strictly Data-First (Golden Index Window: 09:45-10:45 / 13:15-13:35)
                cur_slab_traded = m_slab_traded if is_m_fresh else a_slab_traded
                if cur_idx_count < MAX_INDEX_PER_SLAB and (cur_idx_count + cur_stk_count) < MAX_SLAB_TRADES and is_in_index_fresh_signal_window(curr_t):
                    _bt_allowed_idx = ALLOWED_MORNING_INDEX_SYMBOLS if is_m_fresh else ALLOWED_AFTERNOON_INDEX_SYMBOLS
                    for isym in INDEX_NAMES:
                        if isym not in _bt_allowed_idx:
                            continue
                        if cur_idx_count >= MAX_INDEX_PER_SLAB or (cur_idx_count + cur_stk_count) >= MAX_SLAB_TRADES:
                            break
                        if isym in cur_slab_traded or isym not in asset_data:
                            continue
                        idf = asset_data[isym]
                        if curr_t not in idf.index:
                            continue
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
                            _cur_idx_dirs = m_idx_dirs if is_m_fresh else a_idx_dirs
                            if sig['direction'] in _cur_idx_dirs:
                                continue
                            sig['entry_price'] = round(float(today_bars['open'].iloc[-1]), 2)
                            tr = ActiveOptionTrade(sig, curr_t, lot_map)
                            _eb = today_bars.iloc[-1]
                            tr.update(float(_eb['high']), float(_eb['low']), float(_eb['close']), curr_t, b_open=float(_eb['open']))
                            active_positions.append(tr)
                            cur_slab_traded.add(isym)
                            _cur_idx_dirs.add(sig['direction'])
                            if is_m_fresh:
                                m_idx_count += 1
                            else:
                                a_idx_count += 1
                            cur_idx_count += 1

                # Evaluate Stocks strictly Data-First using Per-Bar Historical Top-120 Liquidity (Zero Day-0 Bias, Zero Lookahead)
                if cur_stk_count < MAX_STOCKS_PER_SLAB and (cur_idx_count + cur_stk_count) < MAX_SLAB_TRADES and is_in_stock_fresh_signal_window(curr_t):
                    if len(day_liq_scores) > 120:
                        _forced_bt5 = [k for k, _ in sorted(day_rvol_map.items(), key=lambda kv: kv[1], reverse=True)[:STOCKS_IN_PLAY_TOP_N]]
                        _ranked_bt = [
                            k for k, _ in sorted(
                                ((k, float(ser.get(curr_t, 0.0) or 0.0)) for k, ser in day_liq_scores.items()),
                                key=lambda x: x[1], reverse=True
                            )[:120]
                        ]
                        bar_top45 = list(dict.fromkeys(_forced_bt5 + _ranked_bt))
                    else:
                        bar_top45 = stock_syms
                    bar_stk_candidates = []
                    for ssym in bar_top45:
                        if ssym in cur_slab_traded or ssym not in asset_data:
                            continue
                        sdf = asset_data[ssym]
                        if curr_t not in sdf.index:
                            continue
                        today_bars = sdf[(sdf.index.date == d) & (sdf.index <= curr_t)]
                        if len(today_bars) < 5:
                            continue
                        today_bars = today_bars.copy()
                        today_bars.attrs.update(sym_day_levels[ssym].get(d, {}))
                        entry = day_rvol_entry(ssym, today_bars, None, d)
                        if entry:
                            day_rvol_map[entry[0]] = entry[1]
                        spot_eval = float(today_bars['close'].iloc[-2])
                        sig = evaluate_5pillar_stock_engine(
                            ssym, today_bars, live_q=None, nifty_regime=regime,
                            data_feed=bt_feed,
                            live_spot_override=spot_eval
                        )
                        if sig and sig.get('passed', False):
                            sig['entry_price'] = round(float(today_bars['open'].iloc[-1]), 2)
                            bar_stk_candidates.append((ssym, sig))
                    bar_stk_candidates.sort(
                        key=lambda item: (float(item[1].get('score', 0.0)), float(item[1].get('open_15m_rvol', item[1].get('rvol', 0.0)) or 0.0)),
                        reverse=True
                    )
                    in_play = {k for k, _ in sorted(day_rvol_map.items(), key=lambda kv: kv[1], reverse=True)[:STOCKS_IN_PLAY_TOP_N]}
                    for ssym, sig in [c for c in bar_stk_candidates if c[0] in in_play][:1]:
                        if cur_stk_count >= MAX_STOCKS_PER_SLAB or (cur_idx_count + cur_stk_count) >= MAX_SLAB_TRADES:
                            break
                        tr = ActiveOptionTrade(sig, curr_t, lot_map)
                        _eb = asset_data[ssym].loc[curr_t]
                        tr.update(float(_eb['high']), float(_eb['low']), float(_eb['close']), curr_t, b_open=float(_eb['open']))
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
                    if df_asset is not None and last_t in df_asset.index:
                        b_close = float(df_asset.loc[last_t]['close'])
                    elif df_asset is not None:
                        _day_fb = df_asset[df_asset.index.date == d]
                        b_close = float(_day_fb['close'].iloc[-1]) if not _day_fb.empty else tr.spot_entry
                    else:
                        b_close = tr.spot_entry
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
            be_cnt = int(df_res['Exit_Reason'].str.contains('BREAKEVEN|SHIELD|T1_PROFIT_LOCKED', na=False).sum())
            tot_pnl = float(df_res['Net_PnL'].sum())
            win_rate = (win_cnt / len(df_res)) * 100.0
            print(f"Win Rate: {win_rate:.1f}% ({win_cnt}/{len(df_res)}) | BE Protected: {be_cnt} | Net PnL: Rs {tot_pnl:+,.2f}")
            gross_win = float(df_res.loc[df_res['Net_PnL'] > 0, 'Net_PnL'].sum())
            gross_loss = float(-df_res.loc[df_res['Net_PnL'] <= 0, 'Net_PnL'].sum())
            pf = gross_win / gross_loss if gross_loss > 0 else float('inf')
            print(f"Profit Factor: {pf:.2f} | Avg per trade: Rs {tot_pnl / len(df_res):+,.2f} | Trades: {len(df_res)}")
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
            if not check_github_actions_concurrency_guard():
                sys.exit(0)
            engine.run_live_slab_session(interval_seconds=180)
        else:
            ignore_win = ('--ignore-window' in sys.argv)
            engine.run_screener(ignore_window=ignore_win)
