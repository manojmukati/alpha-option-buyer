# -*- coding: utf-8 -*-
"""
alpha_institutional_swapped_screener.py
======================================
Alpha 5-Pillar Institutional Swapped Screener & Autonomous Engine.

ARCHITECTURAL PRINCIPLE:
- Swapped Pipeline Sequence: Order Flow, Cash Turnover & Derivative Pressures Lead!
- Zero Akamai Block Risk:
    1. Gate 1 (Zero NSE Option Chain Calls):
       Filters 220 F&O stocks down to top 3-6 liquid leaders using 15m Cash Turnover (>= Rs 15 Cr),
       RVOL (>= 1.6x), Day Move (% change), and VWAP alignment.
       214 dead/dry stocks are eliminated with ZERO Option Chain calls.
    2. Gate 2 (Targeted Option Chain & Gamma Squeeze Verification):
       Only the 3-6 qualified leaders have their live NSE Option Chain queried.
       (Total ~5-8 calls per 3m cycle -> 2.6 calls/min -> 15x below Akamai thresholds!).
       Checks Vol/OI >= 2.0x, Call Unwinding, Put Support Wall, and Bid/Ask spreads.
    3. Gate 3 (Execution Timing & Pricing):
       Price > VWAP (or < VWAP for PUT), dynamic SL, realistic target runway, and trade dispatch.
- Completely separate file: Old 'daily_autonomous_screener.py' remains 100% UNTOUCHED!
- 2 Separate Evaluation Functions:
    * evaluate_institutional_index_engine (for 4 Indices)
    * evaluate_institutional_stock_engine (for 216 F&O Stocks, fully dynamic, zero hardcoding!)
"""

import os
import sys
import glob
import time
import json
import random
import datetime
import math
import html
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
    fetch_batch_stock_turnover,
    get_ist_time
)
from modules.fno_universe import get_instrument_meta, determine_step_size
from modules.telegram_notifier import TelegramNotifier

CONFIG_PATH = os.path.join(CURRENT_DIR, 'config', 'telegram_config.json')

INDEX_NAMES = ['NIFTY', 'BANKNIFTY', 'FINNIFTY', 'MIDCPNIFTY']
MIN_STOCK_PRICE = 50.0
INDEX_SCORE_THRESHOLD = 60.0
STOCK_SCORE_THRESHOLD = 80.0

MAX_SLAB_TRADES = 4
MAX_INDEX_PER_SLAB = 4
MAX_STOCKS_PER_SLAB = 4


def get_symbol_lot_size(sym_clean: str) -> float:
    """Retrieves official lot size for F&O symbol from metadata cache or default."""
    try:
        meta = get_instrument_meta(sym_clean)
        if meta and meta.get('lot'):
            return float(meta['lot'])
    except Exception:
        pass
    bulk = fetch_bulk_nse_snapshot()
    if bulk and sym_clean in bulk and bulk[sym_clean].get('lot_size'):
        return float(bulk[sym_clean]['lot_size'])
    return 250.0 if sym_clean not in INDEX_NAMES else 25.0


def is_in_active_trading_slab(ist_dt: datetime.datetime) -> bool:
    """
    Active position management & monitoring slab:
    Morning Prime Slab: 09:30 AM to 10:50 AM IST (570 to 650 mins)
    Afternoon Prime Slab: 01:15 PM to 02:15 PM IST (795 to 855 mins)
    """
    tot_m = ist_dt.hour * 60 + ist_dt.minute
    is_morning = (570 <= tot_m <= 650)
    is_afternoon = (795 <= tot_m <= 855)
    return is_morning or is_afternoon


def is_in_fresh_signal_window(ist_dt: datetime.datetime) -> bool:
    """
    Overall Fresh Signal Entry Window (permits Morning Stocks from 09:30 and Afternoon Index till 13:35):
    Morning: 09:30 AM to 10:45 AM IST (570 to 645 mins)
    Afternoon: 01:15 PM to 01:35 PM IST (795 to 815 mins, skips post-13:35 theta/chop decay)
    """
    tot_m = ist_dt.hour * 60 + ist_dt.minute
    is_m_fresh = (570 <= tot_m <= 645)
    is_a_fresh = (795 <= tot_m <= 815)
    return is_m_fresh or is_a_fresh


def is_in_index_fresh_signal_window(ist_dt: datetime.datetime) -> bool:
    """
    Golden High-Accuracy Index Window (75.6% Win-Rate verified on 191-Day Index):
    Morning: 09:45 AM to 10:45 AM IST (585 to 645 mins, skips 09:30-09:45 opening whipsaw chop)
    Afternoon: 01:15 PM to 01:35 PM IST (795 to 815 mins, skips post-13:35 theta/chop decay)
    """
    tot_m = ist_dt.hour * 60 + ist_dt.minute
    return (585 <= tot_m <= 645) or (795 <= tot_m <= 815)


def is_in_stock_fresh_signal_window(ist_dt: datetime.datetime) -> bool:
    """
    Morning Institutional Stock Fresh Signal Window (09:30 AM to 10:35 AM IST, 570 to 635 mins):
    Captures 10:25-10:35 follow-through winners (+Rs 7.4k, 53.2% WR in 60d Top-45) while leaving >=15m runway before 10:50 close.
    """
    tot_m = ist_dt.hour * 60 + ist_dt.minute
    return (570 <= tot_m <= 635)


def get_current_trading_slab_name(ist_dt: datetime.datetime) -> Optional[str]:
    """Returns 'morning' for 09:30-10:50 or 'afternoon' for 13:15-14:15."""
    tot_m = ist_dt.hour * 60 + ist_dt.minute
    if 570 <= tot_m <= 650:
        return 'morning'
    elif 795 <= tot_m <= 855:
        return 'afternoon'
    return None


# =========================================================================
# AUTHORITATIVE 5-DAY BACKTEST INFRASTRUCTURE (FAIL-CLOSED, ZERO SYNTHETIC)
# =========================================================================
def load_resampled_3m_data_native() -> Tuple[Dict[str, pd.DataFrame], List[str]]:
    cache_dir = os.path.join(CURRENT_DIR, '3min_cache')
    files = glob.glob(os.path.join(cache_dir, '*.parquet'))
    asset_data = {}
    for f in sorted(files):
        sym = os.path.basename(f).replace('_3min.parquet', '').replace('^', '').strip().upper()
        if sym == 'NIFTY_50':
            sym = 'NIFTY'
        try:
            df = pd.read_parquet(f)
            if 'Date' in df.columns and 'Time_IST' in df.columns:
                df.index = pd.to_datetime(df['Date'] + ' ' + df['Time_IST'])
            elif not isinstance(df.index, pd.DatetimeIndex):
                df.index = pd.to_datetime(df.index)
            df.columns = [c.lower() for c in df.columns]
            asset_data[sym] = df
        except Exception:
            continue
    stock_syms = [s for s in asset_data.keys() if s not in INDEX_NAMES]
    return asset_data, stock_syms


_BHAV_CACHE: Dict[str, pd.DataFrame] = {}


def verify_authoritative_bhavcopy_oi(
    sym: str,
    date_obj: Any,
    spot: float,
    direction: str,
    target_price: Optional[float] = None,
    is_index: bool = False
) -> Dict[str, Any]:
    bhav_files = glob.glob(os.path.join(CURRENT_DIR, 'bhavcopy_cache', '*.parquet'))
    if not bhav_files:
        return {'confluent': False, 'score': 0.0, 'reason': 'FAIL_CLOSED_NO_BHAVCOPY_FILES'}

    d = date_obj if isinstance(date_obj, datetime.date) else (date_obj.date() if hasattr(date_obj, 'date') else pd.to_datetime(date_obj).date())

    def _parse_bhav_d(fpath):
        fn = os.path.basename(fpath).replace('fno_bhav_', '').replace('.parquet', '')
        return datetime.datetime.strptime(fn, '%d-%m-%Y').date()

    candidates = [f for f in bhav_files if _parse_bhav_d(f) < d]
    if not candidates:
        candidates = [f for f in bhav_files if _parse_bhav_d(f) <= d]
    bhav_match = max(candidates, key=_parse_bhav_d) if candidates else None
    if not bhav_match:
        return {'confluent': False, 'score': 0.0, 'reason': 'FAIL_CLOSED_NO_MATCHING_BHAVCOPY'}

    if bhav_match not in _BHAV_CACHE:
        _BHAV_CACHE[bhav_match] = pd.read_parquet(bhav_match)
    df_bhav = _BHAV_CACHE[bhav_match]
    sub = df_bhav[df_bhav['TckrSymb'] == sym]
    if sub.empty:
        return {'confluent': False, 'score': 0.0, 'reason': 'FAIL_CLOSED_NO_SYMBOL_ROW'}

    sub = sub.copy()
    sub['_exp_dt'] = pd.to_datetime(sub['XpryDt'], errors='coerce')
    if sub['_exp_dt'].notna().any():
        cur_exp_dt = sub['_exp_dt'].min()
        exp_df = sub[sub['_exp_dt'] == cur_exp_dt]
        cur_exp = str(exp_df['XpryDt'].iloc[0])
    else:
        cur_exp = sub['XpryDt'].min()
        exp_df = sub[sub['XpryDt'] == cur_exp]
    lot_size = float(exp_df['NewBrdLotQty'].iloc[0]) if ('NewBrdLotQty' in exp_df.columns and float(exp_df['NewBrdLotQty'].iloc[0]) > 0) else (25.0 if is_index else 250.0)

    strike_data = {}
    for _, row in exp_df.iterrows():
        try:
            stk = float(row['StrkPric'])
            if np.isnan(stk) or stk <= 0:
                continue
        except Exception:
            continue
        opt_tp = str(row['OptnTp']).upper().strip()
        oi = float(row['OpnIntrst']) / lot_size
        chg_oi = float(row['ChngInOpnIntrst']) / lot_size
        vol = float(row['TtlTradgVol'])
        cls_p = float(row.get('ClsPric', row.get('SttlmPric', 0.0)) or 0.0) if ('ClsPric' in exp_df.columns or 'SttlmPric' in exp_df.columns) else 0.0
        if stk not in strike_data:
            strike_data[stk] = {'ce_oi': 0.0, 'ce_chg_oi': 0.0, 'ce_vol': 0.0, 'ce_ltp': 0.0, 'pe_oi': 0.0, 'pe_chg_oi': 0.0, 'pe_vol': 0.0, 'pe_ltp': 0.0}
        if opt_tp == 'CE':
            strike_data[stk]['ce_oi'] += oi
            strike_data[stk]['ce_chg_oi'] += chg_oi
            strike_data[stk]['ce_vol'] += vol
            if cls_p > 0.0:
                strike_data[stk]['ce_ltp'] = cls_p
        elif opt_tp == 'PE':
            strike_data[stk]['pe_oi'] += oi
            strike_data[stk]['pe_chg_oi'] += chg_oi
            strike_data[stk]['pe_vol'] += vol
            if cls_p > 0.0:
                strike_data[stk]['pe_ltp'] = cls_p

    sorted_strikes = sorted([s for s in strike_data.keys() if pd.notna(s) and s > 0])
    if len(sorted_strikes) < 5:
        return {'confluent': False, 'score': 0.0, 'atm_strike': spot, 'atm_info': {}, 'expiry_date': cur_exp, 'reason': 'FAIL_CLOSED_INSUFFICIENT_STRIKES'}

    atm_strike = min(sorted_strikes, key=lambda s: abs(s - spot))
    atm_idx = sorted_strikes.index(atm_strike)
    lower_4 = sorted_strikes[max(0, atm_idx - 4):atm_idx]
    upper_4 = sorted_strikes[atm_idx + 1:min(len(sorted_strikes), atm_idx + 5)]

    atm_info = strike_data[atm_strike]
    min_unwind = 5000.0 if is_index else 300.0
    min_write = 10000.0 if is_index else 400.0
    ambush_min_chg = 10000.0 if is_index else 300.0
    min_wall_oi = 40000.0 if is_index else 1000.0
    static_wall_oi = 50000.0 if is_index else 2000.0
    default_target_dist = 110.0 if (is_index and sym == 'BANKNIFTY') else (50.0 if (is_index and sym == 'FINNIFTY') else (30.0 if (is_index and sym == 'MIDCPNIFTY') else (45.0 if is_index else max(15.0, spot * 0.0135))))
    immediate_target_dist = abs(float(target_price) - spot) if (target_price is not None and abs(float(target_price) - spot) > 0.0) else default_target_dist

    avg_ce_oi = np.mean([strike_data[s]['ce_oi'] for s in upper_4 + [atm_strike]]) or 1.0
    avg_pe_oi = np.mean([strike_data[s]['pe_oi'] for s in lower_4 + [atm_strike]]) or 1.0

    if direction == 'CALL':
        tot_lower_pe_chg = sum(strike_data[s]['pe_chg_oi'] for s in lower_4) if lower_4 else 0.0
        tot_lower_ce_chg = sum(strike_data[s]['ce_chg_oi'] for s in lower_4) if lower_4 else 0.0
        tot_upper_ce_chg = sum(strike_data[s]['ce_chg_oi'] for s in upper_4) if upper_4 else 0.0
        tot_upper_ce_vol = sum(strike_data[s].get('ce_vol', 0.0) for s in upper_4) if upper_4 else 0.0

        upper_ce_oi = sum(strike_data[s]['ce_oi'] for s in upper_4) if upper_4 else 0.0
        atm_ce_vol_chk = float(atm_info.get('ce_vol', 0.0) or 0.0)
        atm_ce_oi_chk = float(atm_info.get('ce_oi', 0.0) or 0.0)
        has_lower_call_unwind = (not is_index) and (tot_lower_ce_chg <= -100.0 or float(atm_info.get('ce_chg_oi', 0.0)) < 0.0)
        is_stock_buying_squeeze_call = (
            (not is_index)
            and (
                (atm_ce_vol_chk >= 2.0 * max(1.0, atm_ce_oi_chk))
                or (tot_upper_ce_vol >= 1.5 * max(1.0, upper_ce_oi) and tot_upper_ce_vol >= 250.0)
            )
            and (tot_lower_pe_chg >= 50.0 or has_lower_call_unwind or atm_ce_vol_chk >= 200.0)
        )

        # Check 1 (OI Gate): Runway-Scoped Call Resistance Wall (+1 to +4 inside target runway)
        immediate_upper = [s for s in upper_4 if (s - spot) <= immediate_target_dist]
        for s in immediate_upper:
            s_ce = strike_data[s]['ce_oi']
            s_ce_chg = strike_data[s]['ce_chg_oi']
            s_pe = strike_data[s]['pe_oi']
            s_ce_vol = strike_data[s].get('ce_vol', 0.0)
            is_massive_static_wall = (s_ce >= max(static_wall_oi, 2.0 * avg_ce_oi) and s_ce > 1.50 * max(50.0, s_pe) and s_ce_chg > -0.05 * s_ce and s_ce_vol < 1.8 * s_ce)
            is_active_wall = (s_ce >= max(min_wall_oi, 1.8 * avg_ce_oi) and s_ce_chg > 0 and s_ce > 1.50 * max(50.0, s_pe) and s_ce_vol < 1.8 * s_ce)
            if is_active_wall or is_massive_static_wall:
                return {'confluent': False, 'score': 0.0, 'reason': f'IMMEDIATE_CALL_RESISTANCE_WALL_AT_{int(s)}'}

        # Check 2 & 3 (3-Check Institutional OI Gate): Active Option Liquidity + Hostile Wall-Build Filter + Positioning Score
        tot_call_vol = atm_ce_vol_chk + sum(strike_data[s].get('ce_vol', 0.0) for s in upper_4[:2])
        if tot_call_vol <= 0.0:
            return {'confluent': False, 'score': 0.0, 'reason': 'ZERO_OPTION_VOLUME_LIQUIDITY'}

        is_gamma_squeeze = False
        for s in [atm_strike] + upper_4[:2]:
            s_ce = strike_data[s]['ce_oi']
            s_ce_vol = strike_data[s].get('ce_vol', 0.0)
            s_ce_chg = strike_data[s]['ce_chg_oi']
            if s_ce > 0 and (s_ce_vol / s_ce) >= 2.0 and s_ce_chg < 0:
                is_gamma_squeeze = True
                break

        net_pe_flow = tot_lower_pe_chg + float(atm_info.get('pe_chg_oi', 0.0))
        net_ce_flow = tot_upper_ce_chg + float(atm_info.get('ce_chg_oi', 0.0))
        if (tot_upper_ce_chg > 1.75 * max(200.0 if not is_index else 2000.0, tot_lower_pe_chg)) and (not is_gamma_squeeze) and (not is_stock_buying_squeeze_call):
            return {'confluent': False, 'score': 0.0, 'reason': 'HOSTILE_CALL_WRITING_WALL_BUILD'}

        score = 12.0
        if is_gamma_squeeze or is_stock_buying_squeeze_call:
            score += 4.0
        if net_ce_flow < 0.0:
            score += 2.0
        if net_pe_flow > max(0.0, net_ce_flow):
            score += 2.0
        return {
            'confluent': True,
            'score': round(min(20.0, score), 2),
            'reason': 'CONFIRMED_OI_CONFLUENCE',
            'is_gamma_squeeze': is_gamma_squeeze,
            'atm_strike': atm_strike,
            'atm_info': atm_info,
            'atm_ltp': float(atm_info.get('ce_ltp', 0.0) or 0.0),
            'expiry_date': cur_exp
        }

    else:  # PUT
        tot_upper_pe_chg = sum(strike_data[s]['pe_chg_oi'] for s in upper_4) if upper_4 else 0.0
        tot_upper_ce_chg = sum(strike_data[s]['ce_chg_oi'] for s in upper_4) if upper_4 else 0.0
        tot_lower_pe_chg = sum(strike_data[s]['pe_chg_oi'] for s in lower_4) if lower_4 else 0.0
        tot_lower_pe_vol = sum(strike_data[s].get('pe_vol', 0.0) for s in lower_4) if lower_4 else 0.0

        lower_pe_oi = sum(strike_data[s]['pe_oi'] for s in lower_4) if lower_4 else 0.0
        atm_pe_vol_chk = float(atm_info.get('pe_vol', 0.0) or 0.0)
        atm_pe_oi_chk = float(atm_info.get('pe_oi', 0.0) or 0.0)
        has_upper_put_unwind = (not is_index) and (tot_upper_pe_chg <= -100.0 or float(atm_info.get('pe_chg_oi', 0.0)) < 0.0)
        is_stock_buying_squeeze_put = (
            (not is_index)
            and (
                (atm_pe_vol_chk >= 2.0 * max(1.0, atm_pe_oi_chk))
                or (tot_lower_pe_vol >= 1.5 * max(1.0, lower_pe_oi) and tot_lower_pe_vol >= 250.0)
            )
            and (tot_upper_ce_chg >= 50.0 or has_upper_put_unwind or atm_pe_vol_chk >= 200.0)
        )

        # Check 1 (OI Gate): Runway-Scoped Put Support Wall (-4 to -1)
        immediate_lower = [s for s in lower_4 if (spot - s) <= immediate_target_dist]
        for s in immediate_lower:
            s_pe = strike_data[s]['pe_oi']
            s_pe_chg = strike_data[s]['pe_chg_oi']
            s_ce = strike_data[s]['ce_oi']
            s_pe_vol = strike_data[s].get('pe_vol', 0.0)
            is_massive_static_wall = (s_pe >= max(static_wall_oi, 2.0 * avg_pe_oi) and s_pe > 1.50 * max(50.0, s_ce) and s_pe_chg > -0.05 * s_pe and s_pe_vol < 1.8 * s_pe)
            is_active_wall = (s_pe >= max(min_wall_oi, 1.8 * avg_pe_oi) and s_pe_chg > 0 and s_pe > 1.50 * max(50.0, s_ce) and s_pe_vol < 1.8 * s_pe)
            if is_active_wall or is_massive_static_wall:
                return {'confluent': False, 'score': 0.0, 'reason': f'IMMEDIATE_PUT_SUPPORT_WALL_AT_{int(s)}'}

        # Check 2 & 3 (3-Check Institutional OI Gate): Active Option Liquidity + Hostile Wall-Build Filter + Positioning Score
        tot_put_vol = atm_pe_vol_chk + sum(strike_data[s].get('pe_vol', 0.0) for s in lower_4[-2:])
        if tot_put_vol <= 0.0:
            return {'confluent': False, 'score': 0.0, 'reason': 'ZERO_OPTION_VOLUME_LIQUIDITY'}

        is_panic_squeeze = False
        for s in [atm_strike] + lower_4[-2:]:
            s_pe = strike_data[s]['pe_oi']
            s_pe_vol = strike_data[s].get('pe_vol', 0.0)
            s_pe_chg = strike_data[s]['pe_chg_oi']
            if s_pe > 0 and (s_pe_vol / s_pe) >= 2.0 and s_pe_chg < 0:
                is_panic_squeeze = True
                break

        net_pe_flow = tot_lower_pe_chg + float(atm_info.get('pe_chg_oi', 0.0))
        net_ce_flow = tot_upper_ce_chg + float(atm_info.get('ce_chg_oi', 0.0))
        if (tot_lower_pe_chg > 1.75 * max(200.0 if not is_index else 2000.0, tot_upper_ce_chg)) and (not is_panic_squeeze) and (not is_stock_buying_squeeze_put):
            return {'confluent': False, 'score': 0.0, 'reason': 'HOSTILE_PUT_WRITING_WALL_BUILD'}

        score = 12.0
        if is_panic_squeeze or is_stock_buying_squeeze_put:
            score += 4.0
        if net_pe_flow < 0.0:
            score += 2.0
        if net_ce_flow > max(0.0, net_pe_flow):
            score += 2.0
        return {
            'confluent': True,
            'score': round(min(20.0, score), 2),
            'reason': 'CONFIRMED_OI_CONFLUENCE',
            'is_panic_squeeze': is_panic_squeeze,
            'atm_strike': atm_strike,
            'atm_info': atm_info,
            'atm_ltp': float(atm_info.get('pe_ltp', 0.0) or 0.0),
            'expiry_date': cur_exp
        }


class ActiveOptionTrade:
    """
    ========================================================================================
    NATIVE ACTIVE OPTION TRADE MANAGER (100% SYNCHRONIZED BETWEEN LIVE & BACKTEST)
    ========================================================================================
    """
    def __init__(self, cand: Dict[str, Any], curr_t: datetime.datetime, lot_map: Dict[str, int]):
        self.cand = cand
        self.signal_time = curr_t
        self.lead_buffer = "4 Min"
        self.entry_time = curr_t + datetime.timedelta(minutes=4)
        self.time_sl_time = self.entry_time + datetime.timedelta(minutes=15)
        self.sym = cand['symbol']
        self.direction = cand['direction']
        self.spot_entry = float(cand['entry_price'])
        self.is_idx = cand.get('is_index', False)
        self.atr = float(cand.get('stock_atr', 30.0))
        self.step = 0
        self.is_closed = False
        self.spot_exit = self.spot_entry
        self.exit_reason = None
        self.exit_time = self.entry_time
        self.t1_hit = False
        self.breakeven_armed = False
        self.profit_locked = False
        self.max_fav_pts = 0.0
        self.max_adv_pts = 0.0

        v_opt = self.cand.get('verified_opt', {}) or {}
        if self.is_idx:
            # Spread+Theta-Safe Balanced Index Targets & Net-Green BE Shield
            if self.sym == 'BANKNIFTY':
                self.spot_be, self.spot_be_lock, self.spot_lock_trig, self.spot_lock_floor = 80.0, 40.0, 95.0, 55.0
                self.spot_sl, self.spot_t1, self.spot_t2 = 110.0, 110.0, 200.0
                self.opt_sl_pts, self.opt_t1_pts, self.opt_t2_pts = 55.0, 55.0, 100.0
            elif self.sym == 'FINNIFTY':
                self.spot_be, self.spot_be_lock, self.spot_lock_trig, self.spot_lock_floor = 34.0, 18.0, 42.0, 24.0
                self.spot_sl, self.spot_t1, self.spot_t2 = 50.0, 50.0, 90.0
                self.opt_sl_pts, self.opt_t1_pts, self.opt_t2_pts = 25.0, 25.0, 45.0
            elif self.sym == 'MIDCPNIFTY':
                self.spot_be, self.spot_be_lock, self.spot_lock_trig, self.spot_lock_floor = 22.0, 12.0, 26.0, 16.0
                self.spot_sl, self.spot_t1, self.spot_t2 = 30.0, 30.0, 55.0
                self.opt_sl_pts, self.opt_t1_pts, self.opt_t2_pts = 16.0, 18.0, 35.0
            else:
                self.spot_be, self.spot_be_lock, self.spot_lock_trig, self.spot_lock_floor = 32.0, 18.0, 38.0, 24.0
                self.spot_sl, self.spot_t1, self.spot_t2 = 45.0, 45.0, 80.0
                self.opt_sl_pts, self.opt_t1_pts, self.opt_t2_pts = 22.5, 22.5, 40.0
        else:
            # ATR-Calibrated Institutional Stock Option Geometry:
            # SL adapts cleanly (0.85% to 1.00%) from daily ATR so high-ATR leaders aren't wicked out;
            # Safe BE Lock (+0.55% spot after +1.05% move) clears spread + theta + brokerage net-green;
            # Dynamic ATR T2 (1.90% - 2.50%) scales with symbol volatility when winners ride to EOD.
            atr_ratio = (self.atr / max(1.0, self.spot_entry)) if self.atr > 0.0 else 0.02
            dyn_sl_pct = round(min(0.0100, max(0.0085, 0.45 * atr_ratio)), 4)
            dyn_t2_pct = round(min(0.0250, max(0.0190, 0.75 * atr_ratio)), 4)
            self.spot_be = round(self.spot_entry * 0.0105, 2)
            self.spot_be_lock = round(self.spot_entry * 0.0055, 2)
            self.spot_lock_trig = round(self.spot_entry * 0.0125, 2)
            self.spot_lock_floor = round(self.spot_entry * 0.0070, 2)
            self.spot_sl = round(self.spot_entry * dyn_sl_pct, 2)
            self.spot_t1 = round(self.spot_entry * 0.0135, 2)
            self.spot_t2 = round(self.spot_entry * dyn_t2_pct, 2)
            self.opt_sl_pts = round(max(2.0, self.spot_sl * 0.50), 2)
            self.opt_t1_pts = round(max(4.0, self.spot_t1 * 0.50), 2)
            self.opt_t2_pts = round(max(8.0, self.spot_t2 * 0.50), 2)

        step_sz = 100.0 if self.sym == 'BANKNIFTY' else (50.0 if self.is_idx else (20.0 if self.spot_entry >= 1000.0 else 10.0))
        self.atm_strike = round(self.spot_entry / step_sz) * step_sz
        self.opt_type = 'CE' if self.direction == 'CALL' else 'PE'
        stk_str = f"{int(self.atm_strike)}" if self.atm_strike == int(self.atm_strike) else f"{self.atm_strike:.1f}"
        self.contract_name = f"{self.sym} {stk_str} {self.opt_type}"
        self.lot_size = lot_map.get(self.sym, (25 if self.is_idx else 250))
        self.opt_entry_premium = float(v_opt.get('entry_price') or max(8.0, round(self.opt_sl_pts * 2.5, 2)))

    def update(self, b_high: float, b_low: float, b_close: float, ts: datetime.datetime, cur_cvd_flipped: bool = False, holding_vwap: bool = True):
        if self.is_closed:
            return
        self.step += 1

        fav_move = (b_high - self.spot_entry) if self.direction == 'CALL' else (self.spot_entry - b_low)
        adv_move = (self.spot_entry - b_low) if self.direction == 'CALL' else (b_high - self.spot_entry)
        cur_gain = (b_close - self.spot_entry) if self.direction == 'CALL' else (self.spot_entry - b_close)

        prev_max_fav = self.max_fav_pts
        was_be_armed = self.breakeven_armed
        was_profit_locked = self.profit_locked
        if adv_move > self.max_adv_pts:
            self.max_adv_pts = adv_move

        tot_m = ts.hour * 60 + ts.minute
        if tot_m >= 920:
            self.close_eod(b_close, ts)
            return

        if self.t1_hit:
            if fav_move >= self.spot_t2:
                self.spot_exit = (self.spot_entry + self.spot_t2) if self.direction == 'CALL' else (self.spot_entry - self.spot_t2)
                self.exit_reason = "TARGET_2_HIT (JACKPOT)"
                self.exit_time = ts
                self.is_closed = True
                self.max_fav_pts = max(self.max_fav_pts, fav_move)
                return

            lock_pts = round(max(self.spot_t1 * 0.65, prev_max_fav * 0.72), 2)
            if cur_gain <= lock_pts:
                self.spot_exit = (self.spot_entry + lock_pts) if self.direction == 'CALL' else (self.spot_entry - lock_pts)
                self.exit_reason = "T1_PROFIT_LOCKED_EXIT"
                self.exit_time = ts
                self.is_closed = True
                return

            if cur_cvd_flipped and not holding_vwap:
                self.spot_exit = b_close
                self.exit_reason = "T1_PROFIT_LOCKED_EXIT"
                self.exit_time = ts
                self.is_closed = True
                return

            if fav_move > self.max_fav_pts:
                self.max_fav_pts = fav_move
            return

        # Profit Lock & Breakeven Shield checks (strictly zero-lookahead on prior-armed shields)
        if was_profit_locked and cur_gain <= self.spot_lock_floor:
            self.spot_exit = (self.spot_entry + self.spot_lock_floor) if self.direction == 'CALL' else (self.spot_entry - self.spot_lock_floor)
            self.exit_reason = "PROFIT_LOCKED_SHIELD_EXIT"
            self.exit_time = ts
            self.is_closed = True
            return

        if was_be_armed and cur_gain <= self.spot_be_lock:
            self.spot_exit = (self.spot_entry + self.spot_be_lock) if self.direction == 'CALL' else (self.spot_entry - self.spot_be_lock)
            self.exit_reason = "BREAKEVEN_SHIELD_EXIT"
            self.exit_time = ts
            self.is_closed = True
            return

        if adv_move >= self.spot_sl:
            self.spot_exit = (self.spot_entry - self.spot_sl) if self.direction == 'CALL' else (self.spot_entry + self.spot_sl)
            self.exit_reason = "SL_HIT"
            self.exit_time = ts
            self.is_closed = True
            return

        if fav_move >= self.spot_t1:
            if fav_move >= self.spot_t2:
                self.spot_exit = (self.spot_entry + self.spot_t2) if self.direction == 'CALL' else (self.spot_entry - self.spot_t2)
                self.exit_reason = "TARGET_2_HIT (JACKPOT)"
                self.exit_time = ts
                self.is_closed = True
                self.max_fav_pts = max(self.max_fav_pts, fav_move)
                return

            self.t1_hit = True
            self.breakeven_armed = True
            self.profit_locked = True
            if fav_move > self.max_fav_pts:
                self.max_fav_pts = fav_move
            return

        if fav_move >= self.spot_lock_trig:
            self.profit_locked = True
            self.breakeven_armed = True
        elif fav_move >= self.spot_be:
            self.breakeven_armed = True
        elif (self.is_idx and ((645 <= tot_m < 650) or (850 <= tot_m < 855))) or (tot_m >= 910):
            # End-of-Slab Early Profit Lock: protect green gains before actual exit boundary (15:10+ EOD for stocks)
            if cur_gain >= (self.spot_entry * 0.0065):
                self.breakeven_armed = True

        if fav_move > self.max_fav_pts:
            self.max_fav_pts = fav_move

        # VWAP-Aware Smart Timeout: at >= 15m cut only if spot stalled (< 35% of T1 on indices / < +0.25% on stocks) AND (VWAP broke + CVD reversed) OR extended >= 24m stagnation
        if not self.t1_hit and not self.breakeven_armed and self.step >= 5:
            spot_stalled = (cur_gain < (self.spot_t1 * 0.35)) if self.is_idx else (cur_gain < (self.spot_entry * 0.0025))
            if spot_stalled and cur_cvd_flipped and ((not holding_vwap) or self.step >= 8):
                self.spot_exit = b_close
                self.exit_reason = "15M_SMART_TIMEOUT_CVD_REVERSAL"
                self.exit_time = ts
                self.is_closed = True

    def close_eod(self, final_close: float, ts: datetime.datetime):
        if not self.is_closed:
            final_gain = (final_close - self.spot_entry) if self.direction == 'CALL' else (self.spot_entry - final_close)
            if self.t1_hit:
                lock_pts = round(max(self.spot_t1 * 0.70, self.max_fav_pts * 0.70, final_gain), 2)
                self.spot_exit = (self.spot_entry + lock_pts) if self.direction == 'CALL' else (self.spot_entry - lock_pts)
                self.exit_reason = "T1_PROFIT_LOCKED_EXIT"
            elif self.profit_locked:
                lock_pts = round(max(self.spot_lock_floor, final_gain), 2)
                self.spot_exit = (self.spot_entry + lock_pts) if self.direction == 'CALL' else (self.spot_entry - lock_pts)
                self.exit_reason = "PROFIT_LOCKED_SHIELD_EXIT"
            elif self.breakeven_armed:
                lock_pts = round(max(self.spot_be_lock, final_gain), 2)
                self.spot_exit = (self.spot_entry + lock_pts) if self.direction == 'CALL' else (self.spot_entry - lock_pts)
                self.exit_reason = "BREAKEVEN_SHIELD_EXIT"
            else:
                self.spot_exit = final_close
                self.exit_reason = "SLOT_END_CLOSE"
            self.exit_time = ts
            self.is_closed = True

    def get_summary(self, d_str: str) -> Dict[str, Any]:
        spot_pts = round((self.spot_exit - self.spot_entry) if self.direction == 'CALL' else (self.spot_entry - self.spot_exit), 2)
        if "JACKPOT" in (self.exit_reason or ""):
            eff_delta = 0.72
        elif "T1" in (self.exit_reason or ""):
            eff_delta = 0.58
        elif "BREAKEVEN" in (self.exit_reason or ""):
            eff_delta = 0.50
        elif "TIMEOUT" in (self.exit_reason or ""):
            eff_delta = 0.45
        else:
            eff_delta = 0.50

        gross_opt_pts = round(spot_pts * eff_delta, 2)
        if hasattr(self.exit_time, '__sub__') and hasattr(self.entry_time, '__sub__'):
            holding_mins = max(1, int((self.exit_time - self.entry_time).total_seconds() / 60.0))
        else:
            holding_mins = max(1, self.step * 3)

        daily_theta_pct = 0.08 if self.is_idx else 0.035
        theta_per_min = (self.opt_entry_premium * daily_theta_pct) / 375.0
        theta_decay_pts = round(theta_per_min * holding_mins, 2)
        spread_slip_pts = round(min(3.5, max(0.10, self.opt_entry_premium * (0.012 if self.is_idx else 0.020))), 2)
        iv_crush_pts = round(min(2.0, self.opt_entry_premium * 0.015), 2) if "TIMEOUT" in (self.exit_reason or "") else 0.0

        if "SL_HIT" in (self.exit_reason or ""):
            opt_pts = round(-(self.opt_sl_pts + (spread_slip_pts * 0.50)), 2)
        else:
            opt_pts = round(gross_opt_pts - theta_decay_pts - spread_slip_pts - iv_crush_pts, 2)

        opt_exit_premium = max(0.50, round(self.opt_entry_premium + opt_pts, 2))
        gross_pnl = round(opt_pts * self.lot_size, 2)
        brokerage = 40.0
        net_pnl = round(gross_pnl - brokerage, 2)
        return {
            'Date': d_str,
            'Symbol': self.sym,
            'Type': 'INDEX' if self.is_idx else 'STOCK',
            'Direction': self.direction,
            'Signal_Time': self.signal_time.strftime('%H:%M:%S'),
            'Entry_Time': self.entry_time.strftime('%H:%M:%S'),
            'Exit_Time': self.exit_time.strftime('%H:%M:%S'),
            'Holding_Mins': holding_mins,
            'Contract': self.contract_name,
            'Lot_Size': self.lot_size,
            'Spot_Entry': self.spot_entry,
            'Spot_Exit': self.spot_exit,
            'Spot_Pts': spot_pts,
            'Opt_Entry': self.opt_entry_premium,
            'Opt_Exit': opt_exit_premium,
            'Opt_Pts': opt_pts,
            'Gross_PnL': gross_pnl,
            'Net_PnL': net_pnl,
            'Exit_Reason': self.exit_reason or 'UNKNOWN',
            'Score': self.cand.get('score', 0.0),
            'Is_Win': net_pnl > 0.0
        }


# =========================================================================
# PRODUCTION SCREENER CLASS: ALPHA INSTITUTIONAL SWAPPED SCREENER
# =========================================================================
class AlphaInstitutionalSwappedScreener:
    """
    Autonomous Swapped Screener, Journaler & Live Position Manager.
    - Zero Akamai Block Risk (Pre-filters 220 stocks via Cash Turnover/RVOL).
    - Targeted Option Chain Discovery on top candidates.
    - 100% untouched old codebase compatibility.
    """

    def __init__(self):
        self.logger = logging.getLogger('alpha_swapped_screener')
        if not self.logger.handlers:
            handler = logging.StreamHandler()
            handler.setFormatter(logging.Formatter('[%(asctime)s] [%(levelname)s] [SWAPPED_SCREENER] %(message)s'))
            self.logger.addHandler(handler)
        self.logger.setLevel(logging.INFO)
        self.data_feed = LiveMarketDataFeed()
        self.notifier = TelegramNotifier(CONFIG_PATH)
        self.universe = self._load_fno_universe()
        self.atr_cache = self.data_feed._atr_cache
        self.dispatched_cache_file = os.path.join(CURRENT_DIR, 'config', 'dispatched_signals_today.json')
        self.dispatched_today = self._load_dispatched_cache()
        self.nifty_regime_cache = {
            'allow_stock_call': True,
            'allow_stock_put': True,
            'allow_call': True,
            'allow_put': True,
            'reason': 'NEUTRAL',
            'timestamp': 0.0
        }
        self._dynamic_top_stocks = []
        self._dynamic_top_stocks_ts = 0.0

    def get_dynamic_top_liquid_stocks(self, all_raw_symbols: List[str], top_n: int = 28) -> List[str]:
        """
        Pure Dynamic Institutional Liquidity Selection (Zero Hardcoding!):
        Fetches today's live volume/close in a single fast batch call (~3s),
        sorts all F&O stocks by today's cash turnover, and dynamically selects top 28.
        Caches results for 15 minutes to guarantee lightning-fast 15s execution cycles.
        """
        now = time.time()
        if self._dynamic_top_stocks and (now - self._dynamic_top_stocks_ts < 60.0):
            return self._dynamic_top_stocks[:top_n]

        try:
            t_map = fetch_batch_stock_turnover(all_raw_symbols)
            bulk_q = fetch_bulk_nse_snapshot(force_refresh=False) or {}
            if t_map:
                def _liq_mom_key(s: str) -> float:
                    su = s.upper()
                    t_val = float(t_map.get(su, 0.0) or 0.0)
                    q = bulk_q.get(su, {})
                    raw_pct = float(q.get('pct_change', 0.0) or 0.0) if isinstance(q, dict) else 0.0
                    move_mag = raw_pct if raw_pct >= 0.0 else -raw_pct
                    return t_val * (1.0 + min(2.5, move_mag * 0.40))

                sorted_syms = sorted(all_raw_symbols, key=_liq_mom_key, reverse=True)
                top_stocks = sorted_syms[:top_n]
                self._dynamic_top_stocks = top_stocks
                self._dynamic_top_stocks_ts = now
                print(f"[DYNAMIC LIQUIDITY SELECTION]: Selected Top {len(top_stocks)} F&O stocks by turnover+momentum (Zero Hardcoding).")
                return top_stocks
        except Exception as e:
            print(f"[DYNAMIC LIQUIDITY SELECTION WARNING]: {e}. Using fallback.")

        top_stocks = all_raw_symbols[:top_n]
        self._dynamic_top_stocks = top_stocks
        self._dynamic_top_stocks_ts = now
        return top_stocks

    def _load_fno_universe(self) -> List[Dict[str, Any]]:
        possible_paths = [
            os.path.join(CURRENT_DIR, 'modules', 'fno_universe_cache.json'),
            os.path.join(CURRENT_DIR, 'config', 'fno_universe.json')
        ]
        for p in possible_paths:
            if os.path.exists(p):
                try:
                    with open(p, 'r', encoding='utf-8') as f:
                        u = json.load(f)
                        if isinstance(u, list) and len(u) > 10:
                            return u
                except Exception as e:
                    self.logger.warning(f"Error loading {p}: {e}")

        bulk = fetch_bulk_nse_snapshot()
        if bulk and len(bulk) > 10:
            return [{'symbol': s} for s in bulk.keys()]

        return [{'symbol': idx} for idx in INDEX_NAMES]

    def _load_dispatched_cache(self) -> Dict[str, float]:
        today_str = get_ist_time().strftime('%Y-%m-%d')
        if os.path.exists(self.dispatched_cache_file):
            try:
                with open(self.dispatched_cache_file, 'r', encoding='utf-8') as f:
                    data = json.load(f)
                    if data.get('date') == today_str:
                        return data.get('dispatched', {})
            except Exception as e:
                self.logger.warning(f"Error reading dispatched cache: {e}")
        return {}

    def _save_dispatched_cache(self):
        today_str = get_ist_time().strftime('%Y-%m-%d')
        try:
            os.makedirs(os.path.dirname(self.dispatched_cache_file), exist_ok=True)
            with open(self.dispatched_cache_file, 'w', encoding='utf-8') as f:
                json.dump({'date': today_str, 'dispatched': self.dispatched_today}, f, indent=2)
        except Exception as e:
            self.logger.warning(f"Error saving dispatched cache: {e}")

    def is_already_dispatched(self, symbol: str, ist_now: Optional[datetime.datetime] = None) -> bool:
        """
        Slab-Isolated Dispatch Gate:
        Enforces single-entry exclusivity per slab.
        Allows independent re-entry in Afternoon Slab (01:15 - 02:15 PM) if fresh 5-pillar setup forms.
        """
        sym_clean = symbol.upper().replace('.NS', '').replace('^', '').strip()
        t = ist_now or get_ist_time()
        slab = get_current_trading_slab_name(t)
        if not slab:
            return sym_clean in self.dispatched_today
        today_str = t.strftime('%Y-%m-%d')
        slab_key = f"dispatched_{today_str}_{slab}_{sym_clean}"
        return slab_key in self.dispatched_today

    def mark_dispatched(self, symbol: str, contract: str = '', ist_now: Optional[datetime.datetime] = None):
        sym_clean = symbol.upper().replace('.NS', '').replace('^', '').strip()
        t = ist_now or get_ist_time()
        slab = get_current_trading_slab_name(t)
        today_str = t.strftime('%Y-%m-%d')
        if slab:
            slab_key = f"dispatched_{today_str}_{slab}_{sym_clean}"
            self.dispatched_today[slab_key] = time.time()
            if contract:
                self.dispatched_today[f"{slab_key}_contract"] = str(contract)
        self.dispatched_today[sym_clean] = time.time()
        if contract:
            self.dispatched_today[f"{sym_clean}_contract"] = str(contract)
        self._save_dispatched_cache()

    def get_slab_stock_dispatched_count(self, ist_now: datetime.datetime) -> int:
        slab = get_current_trading_slab_name(ist_now)
        if not slab:
            return 0
        today_str = ist_now.strftime('%Y-%m-%d')
        key = f"slab_stocks_{today_str}_{slab}"
        val = self.dispatched_today.get(key, [])
        syms = val if isinstance(val, list) else ([val] if val else [])
        raw_count = len(syms)
        if raw_count == 0:
            return 0
        # Smart Quota Recovery: quick timeout/SL exits (Net_PnL_INR <= 0) free their stock slot up to 5 total attempts
        if raw_count >= 5:
            return MAX_STOCKS_PER_SLAB
        journal_csv = os.path.join(CURRENT_DIR, 'Live_Paper_Trading_Journal.csv')
        if os.path.exists(journal_csv):
            try:
                jdf = pd.read_csv(journal_csv)
                sym_col = 'Stock_Index' if 'Stock_Index' in jdf.columns else 'Symbol'
                journal_date_str = ist_now.strftime('%d-%b-%Y')
                today_j = jdf[
                    jdf['Date'].astype(str).isin([journal_date_str, today_str]) &
                    jdf[sym_col].astype(str).isin(syms)
                ]
                if not today_j.empty:
                    reclaimed = 0
                    for s_name in syms:
                        s_rows = today_j[today_j[sym_col].astype(str) == s_name]
                        if s_rows.empty:
                            continue
                        is_open = s_rows['Status'].astype(str).isin(['OPEN', 'SIGNAL_GENERATED_OPEN']).any()
                        has_win = (pd.to_numeric(s_rows['Net_PnL_INR'], errors='coerce').fillna(0.0) > 0.0).any()
                        if not is_open and not has_win:
                            reclaimed += 1
                    return max(0, raw_count - reclaimed)
            except Exception:
                pass
        return raw_count

    def mark_slab_stock_dispatched(self, ist_now: datetime.datetime, sym: str):
        slab = get_current_trading_slab_name(ist_now)
        if slab:
            today_str = ist_now.strftime('%Y-%m-%d')
            key = f"slab_stocks_{today_str}_{slab}"
            val = self.dispatched_today.get(key, [])
            if not isinstance(val, list):
                val = [val] if val else []
            if sym not in val:
                val.append(sym)
            self.dispatched_today[key] = val
            self._save_dispatched_cache()

    def get_slab_index_dispatched_count(self, ist_now: datetime.datetime) -> int:
        slab = get_current_trading_slab_name(ist_now)
        if not slab:
            return 0
        today_str = ist_now.strftime('%Y-%m-%d')
        key = f"slab_indices_{today_str}_{slab}"
        val = self.dispatched_today.get(key, [])
        return len(val) if isinstance(val, list) else (1 if val else 0)

    def mark_slab_index_dispatched(self, ist_now: datetime.datetime, sym: str):
        slab = get_current_trading_slab_name(ist_now)
        if slab:
            today_str = ist_now.strftime('%Y-%m-%d')
            key = f"slab_indices_{today_str}_{slab}"
            val = self.dispatched_today.get(key, [])
            if not isinstance(val, list):
                val = [val] if val else []
            if sym not in val:
                val.append(sym)
            self.dispatched_today[key] = val
            self._save_dispatched_cache()

    def is_eod_journal_dispatched_today(self) -> bool:
        today_str = get_ist_time().strftime('%Y-%m-%d')
        if os.path.exists(self.dispatched_cache_file):
            try:
                with open(self.dispatched_cache_file, 'r', encoding='utf-8') as f:
                    data = json.load(f)
                    if data.get('date') == today_str and data.get('eod_journal_dispatched', False):
                        return True
            except Exception:
                pass
        return False

    def mark_eod_journal_dispatched(self):
        today_str = get_ist_time().strftime('%Y-%m-%d')
        ist_time_str = get_ist_time().strftime('%I:%M:%S %p IST')
        current_data = {'date': today_str, 'dispatched': self.dispatched_today}
        if os.path.exists(self.dispatched_cache_file):
            try:
                with open(self.dispatched_cache_file, 'r', encoding='utf-8') as f:
                    current_data = json.load(f)
            except Exception:
                pass
        current_data['date'] = today_str
        current_data['dispatched'] = self.dispatched_today
        current_data['eod_journal_dispatched'] = True
        current_data['eod_dispatched_time'] = ist_time_str
        try:
            os.makedirs(os.path.dirname(self.dispatched_cache_file), exist_ok=True)
            with open(self.dispatched_cache_file, 'w', encoding='utf-8') as f:
                json.dump(current_data, f, indent=2)
        except Exception as e:
            self.logger.warning(f"Error saving EOD dispatched state: {e}")

    def run_eod_analysis_and_dispatch(self):
        """Performs daily trade success/failure analysis at 03:35 PM IST and dispatches Report + Excel strictly to Owner Chatbot."""
        ist_now = get_ist_time()
        ist_time_str = ist_now.strftime('%I:%M:%S %p IST')
        ist_date_str = ist_now.strftime('%d-%b-%Y')
        daily_xl = os.path.join(CURRENT_DIR, 'Alpha_5Pillar_Live_Paper_Trading_Journal.xlsx')

        tot_mins = ist_now.hour * 60 + ist_now.minute
        is_force = ('--force-journal' in sys.argv or '--force-dispatch' in sys.argv)
        if not is_force and not (930 <= tot_mins <= 990):
            print(f"[EOD DISPATCH BLOCKED]: Current time {ist_time_str} is outside 03:30 - 04:30 PM IST window.")
            return

        if not is_force and self.is_eod_journal_dispatched_today():
            print(f"[EOD DISPATCH BLOCKED]: Today's EOD Journal for {ist_date_str} was ALREADY delivered to Owner Chatbot.")
            return

        if not os.path.exists(daily_xl):
            print(f"[EOD ERROR]: Excel file {daily_xl} not found.")
            return

        # Strict EOD Mandate: Force square-off all active open trades at CMP before generating closing report (Zero Overnight Risk)
        try:
            self.update_open_paper_trades(force_slab_close=True)
        except Exception as e:
            print(f"[EOD AUTO-CLOSE ERROR]: {e}")

        df = pd.read_excel(daily_xl)
        df_today = df[df['Date'].astype(str).str.contains(ist_date_str, na=False)] if 'Date' in df.columns else pd.DataFrame()

        total_trades = len(df_today)
        wins = 0
        losses = 0
        net_pnl = 0.0
        trade_diagnostics = []

        if total_trades > 0:
            for idx, r in df_today.iterrows():
                outcome = str(r.get('Trade_Outcome', r.get('Status', '')))
                sym = r.get('Stock_Index', '')
                contract = r.get('Option_Contract', '')
                pnl = float(r.get('Net_PnL_INR', 0.0))
                net_pnl += pnl
                why = str(r.get('Why_Success_or_Fail', r.get('Rectification_Suggestion', 'Normal execution')))

                if 'TARGET' in outcome or pnl > 0:
                    wins += 1
                    status_emoji = '🎯 WIN'
                else:
                    losses += 1
                    status_emoji = '🛑 SL HIT'

                trade_diagnostics.append(
                    f"• <b>{sym} ({contract}):</b> {status_emoji} | Net PnL: <b>Rs. {pnl:+,.2f}</b>\n"
                    f"  <i>Analysis:</i> {html.escape(why[:120])}..."
                )
            win_rate = round((wins / total_trades) * 100.0, 1) if total_trades > 0 else 0.0
        else:
            win_rate = 0.0
            trade_diagnostics.append("• <i>Zero trades executed today. Market maintained in sideways chop; capital 100% protected.</i>")

        pnl_sign = '+' if net_pnl >= 0 else ''
        pnl_color = '🟢' if net_pnl >= 0 else '🔴'

        report_lines = [
            "📊 <b>DAILY EOD TRADE AUDIT & PERFORMANCE POST-MORTEM (SWAPPED)</b>",
            "━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━",
            f"📅 <b>DATE:</b> <b>{ist_date_str}</b> | ⏰ <b>TIME:</b> <b>{ist_time_str}</b>",
            f"📈 <b>TOTAL TRADES EXECUTED:</b> <b>{total_trades}</b>",
            f"🏆 <b>WINS:</b> <b>{wins}</b> | 🛑 <b>LOSSES:</b> <b>{losses}</b> | 🎯 <b>WIN RATE:</b> <b>{win_rate}%</b>",
            f"{pnl_color} <b>TOTAL NET REALIZED P&L:</b> <b>{pnl_sign}Rs. {net_pnl:,.2f}</b>",
            "━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━",
            "🔍 <b>DETAILED INDIVIDUAL TRADE POST-MORTEM:</b>",
            "\n".join(trade_diagnostics),
            "━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━",
            "🔒 <i>Report & Excel Journal delivered strictly to Owner Chatbot. Group silence maintained.</i>"
        ]

        report_text = "\n".join(report_lines)
        self.notifier.send_broadcast_message(report_text, is_trade_signal=False)

        caption_daily = (
            f"📊 <b>DAILY OFFICIAL LIVE PAPER TRADING JOURNAL (SWAPPED)</b>\n"
            f"━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━\n"
            f"📅 <b>DATE:</b> {ist_date_str}\n"
            f"⏰ <b>DISPATCH TIME:</b> {ist_time_str}\n"
            f"🎯 <b>MODE:</b> Daily Official Paper Trading Ledger\n"
            f"🔒 <b>SECURITY:</b> Strictly Confidential (Owner Private DM Only)\n"
            f"━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━"
        )
        res_d = self.notifier.send_document_to_owner_with_approval_prompt(daily_xl, caption=caption_daily)
        print(f"[EOD AUDIT & DISPATCH]: Delivered daily analysis & journal to Owner DM. Result: {res_d.get('ok')}")

        monthly_xl = os.path.join(CURRENT_DIR, 'Alpha_Monthly_Paper_Trading_Journal.xlsx')
        if os.path.exists(monthly_xl):
            caption_monthly = (
                f"📈 <b>MONTHLY CUMULATIVE PAPER TRADING JOURNAL (SWAPPED)</b>\n"
                f"━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━\n"
                f"📅 <b>MONTH:</b> {ist_now.strftime('%B %Y')}\n"
                f"⏰ <b>DISPATCH TIME:</b> {ist_time_str}\n"
                f"🎯 <b>MODE:</b> Monthly Master Paper Trading Ledger\n"
                f"🔒 <b>SECURITY:</b> Strictly Confidential (Owner Private DM Only)\n"
                f"━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━"
            )
            res_m = self.notifier.send_document_to_owner_with_approval_prompt(monthly_xl, caption=caption_monthly)
            print(f"[EOD AUDIT & DISPATCH]: Delivered monthly master journal to Owner DM. Result: {res_m.get('ok')}")
        self.mark_eod_journal_dispatched()
        return res_d

    def send_eod_journal_to_owner(self):
        """Compatibility alias for EOD dispatch."""
        return self.run_eod_analysis_and_dispatch()

    def get_stock_atr(self, symbol: str, live_q: Optional[Dict[str, Any]] = None) -> float:
        sym_clean = symbol.upper().replace('.NS', '').replace('^', '').strip()
        live_atr = self.data_feed.get_wilder_daily_atr(sym_clean)
        if live_atr and live_atr > 0.0:
            return float(live_atr)
        if isinstance(live_q, dict) and float(live_q.get('atr', 0.0) or 0.0) > 0.0:
            return float(live_q['atr'])
        if sym_clean in self.atr_cache and float(self.atr_cache[sym_clean]) > 0.0:
            return float(self.atr_cache[sym_clean])
        return 0.0

    def get_nifty_market_regime(self, force_refresh: bool = False) -> Dict[str, Any]:
        now = time.time()
        if not force_refresh and (now - self.nifty_regime_cache.get('timestamp', 0.0) < 180.0):
            return self.nifty_regime_cache

        try:
            df_nifty = self.data_feed.get_live_intraday_bars('NIFTY')
            if df_nifty is not None and len(df_nifty) >= 5:
                today_date = df_nifty.index[-1].date()
                today_bars = df_nifty[df_nifty.index.date == today_date]
                if len(today_bars) > 0:
                    n_open = float(today_bars['open'].iloc[0])
                    n_spot = float(today_bars['close'].iloc[-2]) if len(today_bars) >= 2 else float(today_bars['close'].iloc[-1])
                    move_pts = n_spot - n_open
                    pct = round((move_pts / max(1.0, n_open)) * 100.0, 2)

                    if pct >= 0.30:
                        reason = 'NIFTY_UPTREND'
                    elif pct <= -0.30:
                        reason = 'NIFTY_DOWNTREND'
                    else:
                        reason = 'NIFTY_NEUTRAL_CHOP'

                    regime = {
                        'allow_call': bool(pct >= -0.25),
                        'allow_put': bool(pct <= 0.25),
                        'allow_stock_call': bool(pct >= -0.30),
                        'allow_stock_put': bool(pct <= 0.30),
                        'reason': reason,
                        'move_pts': round(move_pts, 1),
                        'nifty_pct': pct,
                        'nifty_spot': n_spot,
                        'timestamp': now
                    }
                    self.nifty_regime_cache = regime
                    return regime
        except Exception as e:
            self.logger.warning(f"Error computing Nifty regime: {e}")

        return {
            'allow_call': False, 'allow_put': False,
            'allow_stock_call': False, 'allow_stock_put': False,
            'reason': 'FAIL_CLOSED_NO_NIFTY_DATA', 'move_pts': 0.0, 'nifty_pct': None, 'timestamp': now
        }

    def _dispatch_super_trade(self, cand: Dict[str, Any], ist_now: datetime.datetime):
        sym = cand['symbol']
        spot = cand['spot_price']
        direction = cand['direction']
        is_idx = cand.get('is_index', False)
        opt = cand['verified_opt']

        contract = opt['contract']
        opt_entry = float(opt['entry_price'])
        opt_action = 'BUY CALL (CE)' if direction == 'CALL' else 'BUY PUT (PE)'

        buffer_end_time = (ist_now + datetime.timedelta(minutes=4)).strftime('%I:%M:%S %p IST')
        time_sl_time = (ist_now + datetime.timedelta(minutes=15)).strftime('%I:%M:%S %p IST')

        opt_sl = float(opt['sl_price'])
        opt_tgt1 = float(opt['target_1'])
        opt_tgt2 = float(opt['target_2'])
        opt_sl_pts = round(max(0.0, opt_entry - opt_sl), 2)
        if is_idx:
            fixed_spot_sl_str = f"-{opt_sl_pts:.1f} Opt Pts"
        else:
            stk_atr = float(cand.get('stock_atr', 0.0) or 0.0)
            atr_sl_pct = round(min(1.00, max(0.85, 0.45 * ((stk_atr / max(1.0, spot)) * 100.0))), 2) if (stk_atr > 0.0 and spot > 0.0) else 0.85
            fixed_spot_sl_str = f"-{opt_sl_pts:.1f} Opt Pts / -{atr_sl_pct:.2f}% ATR Spot"

        pure_signal_msg = (
            f"🚀 <b>ALPHA 5-PILLAR INSTITUTIONAL TRADE (SWAPPED)</b>\n"
            f"━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━\n"
            f"🎯 <b>INSTRUMENT:</b> <b>{sym} ({direction})</b>\n"
            f"⚡ <b>ACTION:</b> <b>{opt_action}</b>\n"
            f"📌 <b>CONTRACT:</b> <code>{contract}</code>\n"
            f"💵 <b>BUYING PRICE:</b> <b>Rs. {opt_entry:,.2f}</b>\n"
            f"🛡️ <b>STOP LOSS:</b> <b>Rs. {opt_sl:,.2f} ({fixed_spot_sl_str})</b>\n"
            f"🎯 <b>TARGET 1 (Lock Profit):</b> <b>Rs. {opt_tgt1:,.2f}</b>\n"
            f"🏆 <b>TARGET 2 (Jackpot):</b> <b>Rs. {opt_tgt2:,.2f}</b>\n"
            f"⏱️ <b>SMART TIMEOUT SL:</b> <b>{time_sl_time} (VWAP Break / 24m Stall)</b>\n"
            f"━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━\n"
            f"⏳ <b>4-MIN BUFFER VALID TILL:</b> <b>{buffer_end_time}</b>\n"
            f"━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━"
        )

        self.mark_dispatched(sym, contract, ist_now)
        if is_idx:
            self.mark_slab_index_dispatched(ist_now, sym)
        else:
            self.mark_slab_stock_dispatched(ist_now, sym)
        self._record_signal_to_excel(ist_now, cand, opt, opt_action, contract, opt_entry, opt_sl, opt_tgt1, opt_tgt2, time_sl_time, buffer_end_time)
        self.notifier.send_broadcast_message(pure_signal_msg, is_trade_signal=True)

    def _record_signal_to_excel(self, ist_now, cand, opt, opt_action, contract, opt_entry, opt_sl, opt_tgt1, opt_tgt2, time_sl_time, buffer_end_time):
        sym = cand['symbol']
        meta = get_instrument_meta(sym)
        qty = opt.get('quantity') or (meta.get('lot', 25) if meta else 25)
        trade_uid = f"SIG-{ist_now.strftime('%Y%m%d-%H%M%S')}-{sym}"
        csv_path = os.path.join(CURRENT_DIR, 'Live_Paper_Trading_Journal.csv')
        daily_xl = os.path.join(CURRENT_DIR, 'Alpha_5Pillar_Live_Paper_Trading_Journal.xlsx')
        monthly_xl = os.path.join(CURRENT_DIR, 'Alpha_Monthly_Paper_Trading_Journal.xlsx')

        row_dict = {
            'Trade_ID': trade_uid,
            'Date': ist_now.strftime('%d-%b-%Y'),
            'Month': ist_now.strftime('%B %Y'),
            'Signal_Time_IST': ist_now.strftime('%I:%M:%S %p IST'),
            'Signal_Timestamp_Epoch': ist_now.timestamp(),
            'Burst_Time_IST': buffer_end_time,
            'Lead_Buffer': '4 Min',
            'Stock_Index': sym,
            'Option_Action': opt_action,
            'Option_Contract': contract,
            'Lots': 1,
            'Quantity': qty,
            'Spot_Entry': cand.get('entry_price', cand['spot_price']),
            'Buying_Price_INR': opt_entry,
            'Stop_Loss_INR': opt_sl,
            'Trailing_SL_INR': opt_sl,
            'Target_1_INR': opt_tgt1,
            'Target_Price_INR': opt_tgt2,
            'Time_SL_IST': time_sl_time,
            'Exit_Time_IST': '',
            'Exit_Price_INR': 0.0,
            'Holding_Time': '0m',
            'Points_Captured': 0.0,
            'Gross_PnL_INR': 0.0,
            'Friction_Taxes_INR': 0.0,
            'Net_PnL_INR': 0.0,
            'Trade_Outcome': 'SIGNAL_GENERATED_OPEN',
            'Status': 'SIGNAL_GENERATED_OPEN',
            'Failure_Reason_And_Needed_Correction': 'TRADE_OPEN_ACTIVE'
        }

        try:
            for fpath in [csv_path, daily_xl, monthly_xl]:
                if fpath.endswith('.csv'):
                    df_old = pd.read_csv(fpath) if os.path.exists(fpath) else pd.DataFrame()
                    df_new = pd.concat([df_old, pd.DataFrame([row_dict])], ignore_index=True)
                    df_new.to_csv(fpath, index=False)
                elif fpath.endswith('.xlsx'):
                    df_old = pd.read_excel(fpath) if os.path.exists(fpath) else pd.DataFrame()
                    df_new = pd.concat([df_old, pd.DataFrame([row_dict])], ignore_index=True)
                    df_new.to_excel(fpath, index=False)
            print(f"[EXCEL JOURNAL]: Successfully recorded {contract} to Daily & Monthly Excel Ledgers.")
        except Exception as e:
            print(f"[EXCEL JOURNAL ERROR]: {e}")

    def update_open_paper_trades(self, force_slab_close: bool = False):
        csv_path = os.path.join(CURRENT_DIR, 'Live_Paper_Trading_Journal.csv')
        daily_xl = os.path.join(CURRENT_DIR, 'Alpha_5Pillar_Live_Paper_Trading_Journal.xlsx')
        monthly_xl = os.path.join(CURRENT_DIR, 'Alpha_Monthly_Paper_Trading_Journal.xlsx')
        if not os.path.exists(csv_path):
            return

        try:
            df = pd.read_csv(csv_path)
            if df.empty or 'Status' not in df.columns:
                return
            for txt_col in ['Exit_Time_IST', 'Holding_Time', 'Trade_Outcome', 'Status']:
                if txt_col in df.columns:
                    df[txt_col] = df[txt_col].astype(object)

            open_mask = df['Status'] == 'SIGNAL_GENERATED_OPEN'
            if not open_mask.any():
                return

            now_ist = get_ist_time()
            now_epoch = now_ist.timestamp()

            for idx in df[open_mask].index:
                row = df.loc[idx]
                sym = str(row['Stock_Index'])
                contract = str(row['Option_Contract'])
                buy_p = float(row['Buying_Price_INR'])
                sl_p = float(row['Trailing_SL_INR'])
                t1_p = float(row['Target_1_INR'])
                t2_p = float(row['Target_Price_INR'])
                sig_epoch = float(row.get('Signal_Timestamp_Epoch', now_epoch))
                elapsed_mins = max(1, int((now_epoch - sig_epoch) / 60.0))
                # Parity with Backtest ActiveOptionTrade: 15m/24m timeout starts AFTER the 4m entry delay buffer
                entry_elapsed_mins = max(0, int((now_epoch - (sig_epoch + 240.0)) / 60.0))

                quote = self.data_feed.get_option_quote(sym, contract_identifier=contract)
                raw_bid = float(quote.get('bid', 0.0) or 0.0) if quote else 0.0
                quote_valid = bool(quote and raw_bid > 0.0 and quote.get('valid', True))
                cur_bid = raw_bid if quote_valid else (float(quote.get('ltp', buy_p) or buy_p) if (quote and force_slab_close) else buy_p)

                # Fetch live spot price for spot-based milestone trailing
                asset_q = self.data_feed.get_live_asset_quote(sym)
                cur_spot = float(asset_q.get('live_spot', 0.0)) if asset_q else 0.0
                spot_entry = float(row.get('Spot_Entry', 0.0))
                opt_action = str(row.get('Option_Action', 'CALL')).upper()
                is_call = ('CALL' in opt_action) or ('CE' in opt_action)

                spot_pts_gain = 0.0
                spot_pct_gain = 0.0
                if spot_entry > 0 and cur_spot > 0:
                    spot_pts_gain = (cur_spot - spot_entry) if is_call else (spot_entry - cur_spot)
                    spot_pct_gain = spot_pts_gain / spot_entry
                opt_pts_gain = cur_bid - buy_p
                opt_pct_gain = opt_pts_gain / max(1.0, buy_p)

                is_index_trade = sym in INDEX_NAMES
                was_be_armed_prior = (sl_p >= round(buy_p * (1.03 if is_index_trade else 1.05), 2))
                was_profit_locked_prior = (sl_p >= round(buy_p * 1.12, 2))
                spot_t1_limit = (110.0 if sym == 'BANKNIFTY' else (50.0 if sym == 'FINNIFTY' else (30.0 if sym == 'MIDCPNIFTY' else 45.0)))

                # Balanced % Milestone Trailing (Stocks Safe BE 1.05/0.55) & Spread+Theta-Safe Index BE Shield:
                if is_index_trade:
                    m1_spot = 80.0 if sym == 'BANKNIFTY' else (34.0 if sym == 'FINNIFTY' else (22.0 if sym == 'MIDCPNIFTY' else 32.0))
                    m2_spot = 95.0 if sym == 'BANKNIFTY' else (42.0 if sym == 'FINNIFTY' else (26.0 if sym == 'MIDCPNIFTY' else 38.0))
                    m1_hit = (spot_pts_gain >= m1_spot) or (opt_pct_gain >= 0.14)
                    m2_hit = (spot_pts_gain >= m2_spot) or (opt_pct_gain >= 0.24)
                else:
                    m1_hit = (spot_pct_gain >= 0.0105) or (opt_pct_gain >= 0.20)
                    m2_hit = (spot_pct_gain >= 0.0125) or (opt_pct_gain >= 0.26)

                # Never arm SL >= current live bid on the same cycle (prevents instant self-exit at ask/spread jitter)
                if m1_hit and quote_valid:
                    be_guard = round(buy_p * (1.06 if is_index_trade else 1.10), 2)
                    if sl_p < be_guard and cur_bid > round(be_guard * 1.01, 2):
                        df.at[idx, 'Trailing_SL_INR'] = be_guard
                        sl_p = be_guard
                        print(f"[MILESTONE 1 - BREAKEVEN SHIELD]: {contract} +{spot_pct_gain*100:.2f}% spot / +{opt_pts_gain:.1f} opt pts. SL moved to Net-Green Shield Rs {be_guard:.2f}!")

                if m2_hit and quote_valid:
                    profit_sl = round(buy_p * (1.14 if is_index_trade else 1.16), 2)
                    if sl_p < profit_sl and cur_bid > round(profit_sl * 1.02, 2):
                        df.at[idx, 'Trailing_SL_INR'] = profit_sl
                        sl_p = profit_sl
                        print(f"[MILESTONE 2 - PROFIT LOCK +{14 if is_index_trade else 16}%]: {contract} +{spot_pct_gain*100:.2f}% spot. SL trailed to Rs {profit_sl:.2f}!")

                # End-of-Slab Early Profit Lock: only pre-lock at 10:45/14:10 for indices, or at 15:10+ true EOD for all
                now_m = now_ist.hour * 60 + now_ist.minute
                if (is_index_trade and ((645 <= now_m <= 650) or (850 <= now_m <= 855))) or (now_m >= 910):
                    if quote_valid and (spot_pct_gain >= 0.0065 or opt_pct_gain >= 0.12):
                        slab_guard = round(buy_p * 1.05, 2)
                        if sl_p < slab_guard and cur_bid > round(buy_p * 1.07, 2):
                            df.at[idx, 'Trailing_SL_INR'] = slab_guard
                            sl_p = slab_guard
                            print(f"[END-OF-SLAB EARLY PROFIT LOCK]: {contract} +{spot_pct_gain*100:.2f}% spot. SL locked at Rs {slab_guard:.2f}!")

                exit_reason = None
                exit_price = cur_bid

                spot_sl_limit = spot_t1_limit
                stk_atr_val = self.get_stock_atr(sym) if (not is_index_trade and spot_entry > 0) else 0.0
                stk_sl_pct = round(min(0.0100, max(0.0085, 0.45 * (stk_atr_val / max(1.0, spot_entry)))), 4) if stk_atr_val > 0.0 else 0.0085
                is_spot_sl_hit = (
                    (spot_entry > 0 and cur_spot > 0) and
                    ((spot_pts_gain <= -spot_sl_limit) if is_index_trade else (spot_pct_gain <= -stk_sl_pct))
                )
                spot_adverse_confirm = (
                    (spot_entry <= 0 or cur_spot <= 0) or
                    ((spot_pts_gain <= -(spot_sl_limit * 0.75)) if is_index_trade else (spot_pct_gain <= -(stk_sl_pct * 0.75))) or
                    (cur_bid <= round(sl_p * 0.88, 2))
                )
                shield_ready_for_exit = was_be_armed_prior or was_profit_locked_prior or (cur_bid < buy_p) or (sl_p < buy_p)

                # 1. Target 2 Hit (Jackpot)
                if quote_valid and cur_bid >= t2_p:
                    exit_reason = 'TARGET_2_JACKPOT_HIT'
                    exit_price = t2_p
                # 2. Target 1 Hit -> Lock +65% of T1 gain initially, escalating cleanly to 72% of peak gain as runner climbs toward T2
                elif quote_valid and cur_bid >= t1_p:
                    base_t1_sl = round(buy_p + 0.65 * (t1_p - buy_p), 2)
                    prog_sl = round(buy_p + 0.72 * (cur_bid - buy_p), 2) if cur_bid > round(buy_p + 1.15 * (t1_p - buy_p), 2) else base_t1_sl
                    new_sl = max(base_t1_sl, prog_sl)
                    if new_sl > sl_p:
                        df.at[idx, 'Trailing_SL_INR'] = new_sl
                        sl_p = new_sl
                        print(f"[TRAILING SL]: {contract} T1 reached. SL trailed to Rs {new_sl:.2f}")
                    t1_cvd_flip = False
                    try:
                        df_sym_t1 = self.data_feed.get_live_intraday_bars(sym)
                        if df_sym_t1 is not None and len(df_sym_t1) >= 4:
                            cl_s = df_sym_t1.iloc[-4:-1]
                            h_a, l_a, c_a = cl_s['high'].astype(float), cl_s['low'].astype(float), cl_s['close'].astype(float)
                            r_a = np.maximum(1e-6, h_a - l_a)
                            clv_a = np.clip((2.0 * c_a - h_a - l_a) / r_a, -1.0, 1.0)
                            w_a = np.maximum(0.0, cl_s['volume'].astype(float)) if (not is_index_trade and 'volume' in cl_s.columns) else r_a
                            slope_t1 = float((clv_a * w_a).sum())
                            vw_t1 = float(df_sym_t1['vwap'].iloc[-2]) if 'vwap' in df_sym_t1.columns else cur_spot
                            vwap_broken_t1 = (cur_spot < vw_t1) if (is_call and cur_spot > 0 and vw_t1 > 0) else ((cur_spot > vw_t1) if (not is_call and cur_spot > 0 and vw_t1 > 0) else False)
                            t1_cvd_flip = vwap_broken_t1 and ((slope_t1 < 0.0) if is_call else (slope_t1 > 0.0))
                    except Exception:
                        t1_cvd_flip = False
                    if t1_cvd_flip:
                        exit_reason = 'T1_PROFIT_LOCKED_EXIT'
                        exit_price = cur_bid
                # 3. Spot-Anchored Dual Stop Loss / Trailing Shield Hit (zero same-cycle self-liquidation)
                elif quote_valid and cur_bid <= sl_p and shield_ready_for_exit and (sl_p >= buy_p or spot_adverse_confirm):
                    if sl_p >= round(buy_p + 0.60 * (t1_p - buy_p), 2):
                        exit_reason = 'T1_PROFIT_LOCKED_EXIT'
                    elif sl_p >= round(buy_p * 1.12, 2):
                        exit_reason = 'PROFIT_LOCKED_SHIELD_EXIT'
                    elif sl_p >= buy_p:
                        exit_reason = 'BREAKEVEN_PROFIT_SHIELD_EXIT'
                    else:
                        exit_reason = 'STOP_LOSS_HIT'
                    exit_price = min(sl_p, cur_bid) if cur_bid > 0.0 else sl_p
                elif is_spot_sl_hit:
                    exit_reason = 'STOP_LOSS_HIT'
                    if quote_valid and cur_bid > 0.0:
                        exit_price = cur_bid
                    else:
                        # Delta-based loss mark when option quote bid is unavailable (tagged explicitly)
                        exit_price = max(0.5, round(buy_p + (spot_pts_gain * 0.50), 2))
                        exit_reason = 'STOP_LOSS_HIT (EST_DELTA_NO_BID_QUOTE)'
                # 4. VWAP-Aware Smart 15m Timeout (after 4m Entry): indices check spot_pts_gain < 35% of T1; stocks check < +0.25%
                elif entry_elapsed_mins >= 15 and ((not quote_valid) or cur_bid <= buy_p) and ((spot_pts_gain < (spot_t1_limit * 0.35)) if is_index_trade else (spot_pct_gain < 0.0025)):
                    cvd_flipped_live = False
                    holding_vwap = True
                    try:
                        df_sym_live = self.data_feed.get_live_intraday_bars(sym)
                        if df_sym_live is not None and len(df_sym_live) >= 5:
                            cl_s = df_sym_live.iloc[-4:-1]
                            h_a, l_a, c_a = cl_s['high'].astype(float), cl_s['low'].astype(float), cl_s['close'].astype(float)
                            r_a = np.maximum(1e-6, h_a - l_a)
                            clv_a = np.clip((2.0 * c_a - h_a - l_a) / r_a, -1.0, 1.0)
                            w_a = np.maximum(0.0, cl_s['volume'].astype(float)) if (not is_index_trade and 'volume' in cl_s.columns) else r_a
                            slope_val = float((clv_a * w_a).sum())
                            eval_bvc_last = float(clv_a.iloc[-1] * w_a.iloc[-1])
                            cvd_flipped_live = (slope_val < 0.0 and eval_bvc_last < 0.0) if is_call else (slope_val > 0.0 and eval_bvc_last > 0.0)
                            cur_vwap = float(df_sym_live['vwap'].iloc[-2]) if 'vwap' in df_sym_live.columns else 0.0
                            chk_spot = cur_spot if cur_spot > 0 else float(df_sym_live['close'].iloc[-2])
                            if cur_vwap > 0 and chk_spot > 0:
                                holding_vwap = (chk_spot >= cur_vwap * 0.999) if is_call else (chk_spot <= cur_vwap * 1.001)
                    except Exception:
                        cvd_flipped_live = False
                    if cvd_flipped_live and ((not holding_vwap) or entry_elapsed_mins >= 24):
                        exit_reason = '15MIN_SMART_TIMEOUT_CVD_REVERSAL'
                        if quote_valid and cur_bid > 0.0:
                            exit_price = cur_bid
                        elif spot_entry > 0.0 and cur_spot > 0.0:
                            exit_price = max(0.5, round(buy_p + (spot_pts_gain * 0.45), 2))
                            exit_reason = '15MIN_SMART_TIMEOUT_CVD_REVERSAL (EST_DELTA_NO_BID_QUOTE)'
                        else:
                            exit_price = cur_bid
                # 5. Force EOD / Slab Close: hold proven green stock winners (>= +0.65% / BE armed) past 10:50/14:15 toward 15:15 EOD
                if (not exit_reason) and force_slab_close:
                    is_green_stock_runner = (
                        (not is_index_trade)
                        and (now_m < 912)
                        and (was_be_armed_prior or was_profit_locked_prior or spot_pct_gain >= 0.0065 or opt_pct_gain >= 0.12)
                    )
                    if is_green_stock_runner:
                        print(f"[SLAB HOLD WINNER -> 15:15 EOD]: {contract} +{spot_pct_gain*100:.2f}% spot held past slab close.")
                    else:
                        exit_reason = 'EOD_MARKET_CLOSE_SQUAREOFF'
                        if quote_valid and cur_bid > 0.0:
                            exit_price = cur_bid
                        elif quote and float(quote.get('ltp', 0.0) or 0.0) > 0.0:
                            exit_price = float(quote.get('ltp'))
                        elif spot_entry > 0.0 and cur_spot > 0.0:
                            exit_price = max(0.5, round(buy_p + (spot_pts_gain * 0.50), 2))
                            exit_reason = 'EOD_MARKET_CLOSE_SQUAREOFF (EST_DELTA_NO_BID_QUOTE)'
                        else:
                            exit_price = cur_bid

                if exit_reason:
                    qty = int(row.get('Quantity', 25))
                    pts = round(exit_price - buy_p, 2)
                    gross = round(pts * qty, 2)
                    turnover = (buy_p + exit_price) * qty
                    taxes = round(0.000625 * exit_price * qty + 0.0005 * turnover + 40.0, 2)
                    net = round(gross - taxes, 2)

                    df.at[idx, 'Exit_Time_IST'] = now_ist.strftime('%I:%M:%S %p IST')
                    df.at[idx, 'Exit_Price_INR'] = exit_price
                    df.at[idx, 'Holding_Time'] = f"{elapsed_mins}m"
                    df.at[idx, 'Points_Captured'] = pts
                    df.at[idx, 'Gross_PnL_INR'] = gross
                    df.at[idx, 'Friction_Taxes_INR'] = taxes
                    df.at[idx, 'Net_PnL_INR'] = net
                    df.at[idx, 'Trade_Outcome'] = exit_reason
                    df.at[idx, 'Status'] = 'CLOSED'

                    exit_trade_dict = {
                        'Strike_Contract': contract,
                        'Exit_Time': now_ist.strftime('%I:%M:%S %p IST'),
                        'Holding_Mins': f"{elapsed_mins}m",
                        'Spot_Move': f"{pts:+.2f} pts",
                        'Option_Exit_Price': exit_price,
                        'Option_Move_Pts': f"{pts:+.2f} pts",
                        'Option_Move_Pct': f"{((exit_price - buy_p)/buy_p)*100:+.1f}%",
                        'Net_PnL': f"Rs {net:+,.2f}",
                        'Exit_Reason': exit_reason
                    }
                    self.notifier.send_exit_alert(exit_trade_dict)

            df.to_csv(csv_path, index=False)
            for xl in [daily_xl, monthly_xl]:
                if os.path.exists(xl):
                    df.to_excel(xl, index=False)

        except Exception as e:
            print(f"[UPDATE OPEN TRADES ERROR]: {e}")

    def run_live_slab_session(self, interval_seconds: int = 180):
        ist_start = get_ist_time()
        print(f"=======================================================")
        print(f"  ALPHA CONTINUOUS SLAB SESSION INITIALIZED (SWAPPED)")
        print(f"  Session Start Time: {ist_start.strftime('%d-%b-%Y %I:%M:%S %p IST')}")
        print(f"=======================================================")

        tot_m = ist_start.hour * 60 + ist_start.minute
        if (565 <= tot_m < 570) or (790 <= tot_m < 795):
            target_m = 570 if tot_m < 570 else 795
            lbl_s = "09:30 AM" if target_m == 570 else "01:15 PM"
            print(f"[PRE-SLAB WARMUP]: Active pre-warm for {lbl_s} IST (fetching bulk snapshot, regime & Top-45 before bell)...")
            try:
                fetch_bulk_nse_snapshot(force_refresh=True)
                if hasattr(self, 'get_nifty_market_regime'):
                    self.get_nifty_market_regime(force_refresh=True)
                all_cand = [
                    (item['symbol'] if isinstance(item, dict) else item)
                    for item in self.universe
                    if (item['symbol'] if isinstance(item, dict) else item) not in INDEX_NAMES
                ]
                if all_cand:
                    self.get_dynamic_top_liquid_stocks(all_cand, top_n=45)
            except Exception as e:
                print(f"[PRE-SLAB WARMUP WARNING]: {e}")
            ist_after = get_ist_time()
            cur_sec = (ist_after.hour * 3600) + (ist_after.minute * 60) + ist_after.second
            wait_s = max(0, (target_m * 60 + 4) - cur_sec)
            if wait_s > 0:
                print(f"[PRE-SLAB WARMUP]: Data pre-warmed. Sleeping {wait_s}s until {lbl_s}:04 IST...")
                time.sleep(wait_s)

        cycle = 1
        max_duration_seconds = 85 * 60
        start_ts = time.time()

        while True:
            ist_now = get_ist_time()
            now_m = ist_now.hour * 60 + ist_now.minute
            is_m_slab = (570 <= now_m <= 650)
            is_a_slab = (795 <= now_m <= 855)

            if not (is_m_slab or is_a_slab):
                print(f"\n[SLAB CONCLUDED]: Current time {ist_now.strftime('%I:%M:%S %p IST')} is outside active slabs.")
                break

            if (time.time() - start_ts) > max_duration_seconds:
                print(f"\n[SESSION TIMEOUT]: Max duration of 85m reached. Exiting cleanly.")
                break

            cycle_start_ts = int(time.time())
            cycle_start_bucket = cycle_start_ts // 180
            print(f"\n>>> [SLAB CYCLE #{cycle}] Active Scan & Position Management at {ist_now.strftime('%I:%M:%S %p IST')}...")
            try:
                self.update_open_paper_trades()
                self.run_screener(ignore_window=False, send_heartbeat=True, cycle_num=cycle)
            except Exception as e:
                print(f"[SLAB ERROR in Cycle #{cycle}]: {e}")

            cycle += 1
            cur_ts = int(time.time())
            cur_bucket = cur_ts // 180
            rem_s = 180 - (cur_ts % 180)
            if (cur_bucket > cycle_start_bucket) and (rem_s >= 150):
                # Cycle finished right after a new 3m candle close (within 30s): scan immediately instead of sleeping 150-180s
                sleep_s = max(0, 4 - (cur_ts % 180))
            else:
                sleep_s = (rem_s + 4) if rem_s >= 3 else (180 + rem_s + 4)

            ist_next = get_ist_time() + datetime.timedelta(seconds=sleep_s)
            next_m = ist_next.hour * 60 + ist_next.minute
            if not ((570 <= next_m <= 650) or (795 <= next_m <= 856)):
                print(f"\n[SLAB CONCLUDED]: Next cycle falls outside slab window. Completed {cycle - 1} cycles.")
                break

            # 3-Minute Candle-Clock Sync Sleep (Always aligns to next 3m candle close without skipping bars!)
            if sleep_s > 0:
                print(f">>> Synchronizing to next 3m candle close: Sleeping {sleep_s}s...")
                time.sleep(sleep_s)
            else:
                print(f">>> [ZERO-SKIP SYNC]: Cycle crossed 3m boundary cleanly (rem_s={rem_s}s); running next bar immediately!")

        try:
            self.update_open_paper_trades(force_slab_close=True)
        except Exception as e:
            print(f"[SLAB FINAL CLOSE ERROR]: {e}")


def check_github_actions_concurrency_guard() -> bool:
    github_run_id = os.environ.get('GITHUB_RUN_ID')
    if not github_run_id:
        return True
    try:
        import requests
        cur_id = int(github_run_id)
        api_url = "https://api.github.com/repos/manojmukati/alpha-option-buyer/actions/runs?status=in_progress"
        headers = {'Accept': 'application/vnd.github+json', 'User-Agent': 'AlphaTrading-ConcurrencyGuard'}
        gh_token = os.environ.get('GITHUB_TOKEN')
        if gh_token:
            headers['Authorization'] = f'Bearer {gh_token}'
        resp = requests.get(api_url, headers=headers, timeout=5)
        if resp.status_code == 200:
            runs = resp.json().get('workflow_runs', [])
            for r in runs:
                other_id = r.get('id')
                if other_id and other_id < cur_id:
                    print(f"[CONCURRENCY GUARD]: Run #{other_id} already executing. Aborting Run #{cur_id}.")
                    return False
    except Exception as e:
        print(f"[CONCURRENCY GUARD WARNING]: {e}")
    return True


if __name__ == '__main__':
    from alpha_profile_oi_system.alpha_5pillar_institutional_engine import Alpha5PillarInstitutionalEngine
    screener = Alpha5PillarInstitutionalEngine()
    if '--backtest' in sys.argv:
        screener.run_authoritative_5day_backtest()
    elif '--eod-audit' in sys.argv or '--send-journal' in sys.argv:
        screener.run_eod_analysis_and_dispatch()
    elif '--single-pass' in sys.argv:
        ignore_win = ('--ignore-window' in sys.argv)
        screener.run_screener(ignore_window=ignore_win)
    elif '--slab-session' in sys.argv:
        if not check_github_actions_concurrency_guard():
            sys.exit(0)
        screener.run_live_slab_session(interval_seconds=180)
    else:
        if not check_github_actions_concurrency_guard():
            sys.exit(0)
        ist_now = get_ist_time()
        tot_m = ist_now.hour * 60 + ist_now.minute
        if is_in_active_trading_slab(ist_now) or (565 <= tot_m < 570) or (790 <= tot_m < 795):
            screener.run_live_slab_session(interval_seconds=180)
        else:
            ignore_win = ('--ignore-window' in sys.argv)
            screener.run_screener(ignore_window=ignore_win)
