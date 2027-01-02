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
    get_ist_time,
    clean_num
)
from modules.fno_universe import get_fno_universe, get_instrument_meta, determine_step_size
from modules.telegram_notifier import TelegramNotifier

CONFIG_PATH = os.path.join(CURRENT_DIR, 'config', 'telegram_config.json')

INDEX_NAMES = ['NIFTY', 'BANKNIFTY', 'FINNIFTY', 'MIDCPNIFTY']
MIN_STOCK_PRICE = 400.0

MAX_SLAB_TRADES = 4
MAX_INDEX_PER_SLAB = 4
MAX_STOCKS_PER_SLAB = 4


def calc_fno_option_taxes(buy_p: float, exit_p: float, qty: int) -> float:
    """Exact post-April 1, 2026 Budget India NSE F&O option statutory charges & Rs 40 flat brokerage."""
    q = max(0, int(qty))
    if q <= 0:
        return 0.0
    buy_val = max(0.0, float(buy_p)) * q
    sell_val = max(0.0, float(exit_p)) * q
    turnover = buy_val + sell_val
    brok = 40.0
    stt = 0.0015 * sell_val       # 0.15% sell-side STT effective Apr 1, 2026
    exch = 0.0003553 * turnover   # 0.03553% NSE txn charge both legs
    sebi = 0.000001 * turnover    # Rs 10 / Cr (0.0001%)
    stamp = 0.00003 * buy_val     # 0.003% buy-side stamp duty
    gst = 0.18 * (brok + exch + sebi)
    return round(brok + stt + exch + sebi + stamp + gst, 2)


def get_symbol_lot_size(sym_clean: str) -> float:
    """Retrieves official lot size for F&O symbol from metadata cache or default (normalized symbol, warns on fallback)."""
    sym_u = str(sym_clean or '').upper().replace('.NS', '').replace('^', '').strip()
    try:
        meta = get_instrument_meta(sym_u)
        if meta and meta.get('lot'):
            return float(meta['lot'])
    except Exception:
        pass
    bulk = fetch_bulk_nse_snapshot()
    if bulk and sym_u in bulk and bulk[sym_u].get('lot_size'):
        return float(bulk[sym_u]['lot_size'])
    _idx_def_lots = {'NIFTY': 65.0, 'BANKNIFTY': 30.0, 'FINNIFTY': 60.0, 'MIDCPNIFTY': 120.0}
    if sym_u in INDEX_NAMES:
        return _idx_def_lots.get(sym_u, 65.0)
    print(f"[LOT SIZE WARNING]: Missing official lot for {sym_u}; failing closed (0.0).")
    return 0.0


def is_in_active_trading_slab(ist_dt: datetime.datetime) -> bool:
    """
    Active position management & monitoring slab:
    Morning Prime Slab: 09:30 AM to 11:15 AM IST (570 to 675 mins — covers I02 PDH/PDL morning breaks)
    Afternoon Prime Slab: 01:15 PM to 02:15 PM IST (795 to 855 mins)
    """
    tot_m = ist_dt.hour * 60 + ist_dt.minute
    is_morning = (570 <= tot_m <= 675)
    is_afternoon = (795 <= tot_m <= 855)
    return is_morning or is_afternoon


def is_in_fresh_signal_window(ist_dt: datetime.datetime) -> bool:
    """
    Overall Fresh Signal Entry Window (Index or Stock fresh window):
    Morning: 09:42 AM to 10:45 AM IST (582 to 645 mins)
    Afternoon: 01:15 PM to 01:45 PM IST (795 to 825 mins; Indices lock at 13:35 inside index check)
    """
    return is_in_index_fresh_signal_window(ist_dt) or is_in_stock_fresh_signal_window(ist_dt)


def is_in_index_fresh_signal_window(ist_dt: datetime.datetime) -> bool:
    """
    Index Fresh Entry Window (enforces >=30m runway before BOTH 11:15 & 14:15 force-close!):
    Morning: 09:30 AM to 10:45 AM IST (570 to 645 mins)
    Afternoon: 01:15 PM to 01:45 PM IST (795 to 825 mins)
    """
    tot_m = ist_dt.hour * 60 + ist_dt.minute
    return (570 <= tot_m <= 645) or (795 <= tot_m <= 825)


def is_in_stock_fresh_signal_window(ist_dt: datetime.datetime) -> bool:
    """
    Stock Derivatives-First Fresh Entry Window (enforces >=20m runway before BOTH 11:15 & 14:15 force-close!):
    Morning Prime: 09:30 AM to 10:55 AM IST (570 to 655 mins)
    Afternoon Prime: 01:15 PM to 01:55 PM IST (795 to 835 mins)
    """
    tot_m = ist_dt.hour * 60 + ist_dt.minute
    return (570 <= tot_m <= 655) or (795 <= tot_m <= 835)


def get_current_trading_slab_name(ist_dt: datetime.datetime) -> Optional[str]:
    """Returns 'morning' for 09:30-11:15 or 'afternoon' for 13:15-14:15."""
    tot_m = ist_dt.hour * 60 + ist_dt.minute
    if 570 <= tot_m <= 675:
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


def _atomic_write_csv(df: pd.DataFrame, path: str) -> None:
    tmp_p = f"{path}.{os.getpid()}.{time.time_ns()}.tmp"
    df.to_csv(tmp_p, index=False)
    os.replace(tmp_p, path)


def _atomic_write_excel(df: pd.DataFrame, path: str) -> None:
    tmp_p = f"{path}.{os.getpid()}.{time.time_ns()}.tmp.xlsx"
    df.to_excel(tmp_p, index=False)
    os.replace(tmp_p, path)


def verify_authoritative_bhavcopy_oi(
    sym: str,
    date_obj: Any,
    spot: float,
    direction: str,
    target_price: Optional[float] = None,
    is_index: bool = False,
    spot_prior_close: float = 0.0,
    min_dte: int = 2,
    is_extended_move: bool = False,
) -> Dict[str, Any]:
    bhav_files = glob.glob(os.path.join(CURRENT_DIR, 'bhavcopy_cache', '*.parquet'))
    if not bhav_files:
        return {'confluent': False, 'score': 0.0, 'reason': 'FAIL_CLOSED_NO_BHAVCOPY_FILES'}

    d = date_obj.date() if isinstance(date_obj, datetime.datetime) else (date_obj if isinstance(date_obj, datetime.date) else (date_obj.date() if hasattr(date_obj, 'date') else pd.to_datetime(date_obj).date()))

    def _parse_bhav_d(fpath):
        try:
            fn = os.path.basename(fpath).replace('fno_bhav_', '').replace('.parquet', '')
            return datetime.datetime.strptime(fn, '%d-%m-%Y').date()
        except Exception:
            return None

    candidates = [f for f in bhav_files if (_parse_bhav_d(f) is not None and _parse_bhav_d(f) < d)]
    bhav_match = max(candidates, key=_parse_bhav_d) if candidates else None
    if not bhav_match:
        return {'confluent': False, 'score': 0.0, 'reason': 'FAIL_CLOSED_NO_PRIOR_BHAVCOPY_ZERO_LOOKAHEAD'}
    _bhav_d_sel = _parse_bhav_d(bhav_match)
    if _bhav_d_sel is None or (d - _bhav_d_sel).days > 5:
        return {'confluent': False, 'score': 0.0, 'reason': f'FAIL_CLOSED_STALE_BHAVCOPY ({_bhav_d_sel} vs {d})'}

    sym = str(sym or '').upper().replace('.NS', '').replace('^', '').strip()
    if bhav_match not in _BHAV_CACHE:
        _BHAV_CACHE[bhav_match] = pd.read_parquet(bhav_match)
    df_bhav = _BHAV_CACHE[bhav_match]
    sub = df_bhav[df_bhav['TckrSymb'].astype(str).str.strip().str.upper() == sym]
    if sub.empty:
        return {'confluent': False, 'score': 0.0, 'reason': 'FAIL_CLOSED_NO_SYMBOL_ROW'}

    sub = sub.copy()
    # Extract front active-expiry Futures (STF/IDF) OI buildup/unwinding from the same Bhavcopy for live parity!
    fut_score = 0.0
    fut_state = 'UNAVAILABLE'
    fut_oi_chg_ratio = 0.0
    fut_hostile_block = False
    if 'FinInstrmTp' in sub.columns:
        _fut_rows = sub[sub['FinInstrmTp'].astype(str).str.upper().str.strip().isin(['STF', 'IDF'])].copy()
        if not _fut_rows.empty:
            _fut_rows['_fexp'] = pd.to_datetime(_fut_rows['XpryDt'], errors='coerce')
            _fut_act = _fut_rows[_fut_rows['_fexp'].dt.normalize() >= pd.Timestamp(d)]
            if not _fut_act.empty:
                _fr = _fut_act.sort_values('_fexp', na_position='last').iloc[0]
                _f_oi = clean_num(_fr.get('OpnIntrst', 0.0))
                _f_chg = clean_num(_fr.get('ChngInOpnIntrst', 0.0))
                _f_cls = clean_num(_fr.get('ClsPric', 0.0))
                _f_prv = clean_num(_fr.get('PrvsClsgPric', 0.0))
                _f_pchg = ((_f_cls - _f_prv) / _f_prv * 100.0) if (_f_cls > 0.0 and _f_prv > 0.0) else 0.0
                _f_prev_oi = _f_oi - _f_chg
                fut_oi_chg_ratio = (_f_chg / _f_prev_oi) if (_f_oi > 0.0 and _f_prev_oi > 0.0) else 0.0
                if _f_pchg >= 0.15 and fut_oi_chg_ratio >= 0.002:
                    fut_state = 'LONG_BUILDUP'
                elif _f_pchg >= 0.15 and fut_oi_chg_ratio <= -0.002:
                    fut_state = 'SHORT_COVERING'
                elif _f_pchg <= -0.15 and fut_oi_chg_ratio >= 0.002:
                    fut_state = 'SHORT_BUILDUP'
                elif _f_pchg <= -0.15 and fut_oi_chg_ratio <= -0.002:
                    fut_state = 'LONG_UNWINDING'
                else:
                    fut_state = 'NEUTRAL'
                _mag = min(7.0, abs(fut_oi_chg_ratio) / 0.025 * 7.0)
                if direction == 'CALL':
                    if fut_state == 'LONG_BUILDUP':
                        fut_score = 6.0 + _mag
                    elif fut_state == 'SHORT_COVERING':
                        fut_score = 2.0 + min(2.0, _mag * 0.3)
                    elif fut_state == 'SHORT_BUILDUP' and fut_oi_chg_ratio >= 0.015:
                        fut_hostile_block = True
                else:
                    if fut_state == 'SHORT_BUILDUP':
                        fut_score = 6.0 + _mag
                    elif fut_state == 'LONG_UNWINDING':
                        fut_score = 2.0 + min(2.0, _mag * 0.3)
                    elif fut_state == 'LONG_BUILDUP' and fut_oi_chg_ratio >= 0.015:
                        fut_hostile_block = True
                fut_score = round(min(15.0, max(0.0, fut_score)), 2)
    if fut_hostile_block:
        return {'confluent': False, 'score': 0.0, 'reason': f'HOSTILE_BHAVCOPY_FUTURES_{fut_state}'}

    sub['OptnTp'] = sub['OptnTp'].astype(str).str.upper().str.strip()
    sub = sub[sub['OptnTp'].isin(['CE', 'PE'])]
    if sub.empty:
        return {'confluent': False, 'score': 0.0, 'reason': 'FAIL_CLOSED_NO_OPTIONS_ROW'}
    sub['_exp_dt'] = pd.to_datetime(sub['XpryDt'], errors='coerce')
    if sub['_exp_dt'].notna().any():
        # Strict >= min_dte (default 2 DTE to match live _select_non_zero_dte_expiry; avoid 0/1-DTE theta & gamma crush!)
        _future_exp = sub[(sub['_exp_dt'].dt.normalize() - pd.Timestamp(d)).dt.days >= int(min_dte)]
        if _future_exp.empty:
            return {'confluent': False, 'score': 0.0, 'reason': f'FAIL_CLOSED_NO_DTE_GE_{int(min_dte)}_BHAV_EXPIRY'}
        cur_exp_dt = _future_exp['_exp_dt'].min()
        exp_df = _future_exp[_future_exp['_exp_dt'] == cur_exp_dt]
        cur_exp = str(exp_df['XpryDt'].iloc[0])
    else:
        return {'confluent': False, 'score': 0.0, 'reason': 'FAIL_CLOSED_INVALID_BHAV_EXPIRY'}
    _idx_lot_fb = {'NIFTY': 65.0, 'BANKNIFTY': 30.0, 'FINNIFTY': 60.0, 'MIDCPNIFTY': 120.0}.get(sym.upper(), 65.0) if is_index else 250.0
    _raw_lot = clean_num(exp_df['NewBrdLotQty'].iloc[0]) if ('NewBrdLotQty' in exp_df.columns) else 0.0
    lot_size = _raw_lot if _raw_lot > 0.0 else _idx_lot_fb

    strike_data = {}
    for _, row in exp_df.iterrows():
        try:
            stk = float(row['StrkPric'])
            if np.isnan(stk) or stk <= 0:
                continue
        except Exception:
            continue
        opt_tp = str(row['OptnTp']).upper().strip()
        oi = clean_num(row.get('OpnIntrst', 0.0)) / lot_size
        chg_oi = clean_num(row.get('ChngInOpnIntrst', 0.0)) / lot_size
        vol = clean_num(row.get('TtlTradgVol', 0.0))
        _raw_cp = row.get('ClsPric')
        cls_p = clean_num(_raw_cp)
        has_real_cls = (cls_p > 0.0)
        if not has_real_cls:
            cls_p = clean_num(row.get('SttlmPric', 0.0))
        if stk not in strike_data:
            strike_data[stk] = {
                'ce_oi': 0.0, 'ce_chg_oi': 0.0, 'ce_vol': 0.0, 'ce_ltp': 0.0, 'ce_real_cls': False,
                'pe_oi': 0.0, 'pe_chg_oi': 0.0, 'pe_vol': 0.0, 'pe_ltp': 0.0, 'pe_real_cls': False,
            }
        if opt_tp == 'CE':
            strike_data[stk]['ce_oi'] += oi
            strike_data[stk]['ce_chg_oi'] += chg_oi
            strike_data[stk]['ce_vol'] += vol
            if cls_p > 0.0:
                strike_data[stk]['ce_ltp'] = cls_p
                strike_data[stk]['ce_real_cls'] = bool(strike_data[stk]['ce_real_cls'] or has_real_cls)
        elif opt_tp == 'PE':
            strike_data[stk]['pe_oi'] += oi
            strike_data[stk]['pe_chg_oi'] += chg_oi
            strike_data[stk]['pe_vol'] += vol
            if cls_p > 0.0:
                strike_data[stk]['pe_ltp'] = cls_p
                strike_data[stk]['pe_real_cls'] = bool(strike_data[stk]['pe_real_cls'] or has_real_cls)

    sorted_strikes = sorted([s for s in strike_data.keys() if pd.notna(s) and s > 0])
    if len(sorted_strikes) < 9:
        return {'confluent': False, 'score': 0.0, 'atm_strike': spot, 'atm_info': {}, 'expiry_date': cur_exp, 'reason': 'FAIL_CLOSED_INSUFFICIENT_STRIKES'}

    atm_strike = min(sorted_strikes, key=lambda s: abs(s - spot))
    if spot > 0.0 and (abs(atm_strike - spot) / spot) > 0.08:
        return {'confluent': False, 'score': 0.0, 'atm_strike': atm_strike, 'atm_info': {}, 'expiry_date': cur_exp, 'reason': 'FAIL_CLOSED_SPLIT_OR_STRIKE_MISMATCH'}
    atm_idx = sorted_strikes.index(atm_strike)
    lower_4 = sorted_strikes[max(0, atm_idx - 4):atm_idx]
    upper_4 = sorted_strikes[atm_idx + 1:min(len(sorted_strikes), atm_idx + 5)]
    if len(lower_4) < 4 or len(upper_4) < 4:
        return {'confluent': False, 'score': 0.0, 'atm_strike': atm_strike, 'atm_info': {}, 'expiry_date': cur_exp, 'reason': 'FAIL_CLOSED_ATM_AT_CHAIN_BOUNDARY_NEEDS_4'}

    atm_info = strike_data[atm_strike]
    adj_steps = [
        sorted_strikes[i + 1] - sorted_strikes[i]
        for i in range(max(0, atm_idx - 2), min(len(sorted_strikes) - 1, atm_idx + 2))
        if (sorted_strikes[i + 1] - sorted_strikes[i]) > 0
    ]
    strike_step = float(np.median(adj_steps)) if adj_steps else (sorted_strikes[1] - sorted_strikes[0])
    default_target_dist = (spot * (0.0060 if (is_index and sym == 'BANKNIFTY') else 0.0050)) if is_index else (spot * 0.0135)
    immediate_target_dist = max(
        abs(float(target_price) - spot) if (target_price is not None and abs(float(target_price) - spot) > 0.0) else default_target_dist,
        1.5 * strike_step,
    )
    bhav_dte_days = max(1, (cur_exp_dt.date() - d).days)

    avg_ce_oi = float(np.mean([strike_data[s]['ce_oi'] for s in upper_4 + [atm_strike]])) or 1.0
    avg_pe_oi = float(np.mean([strike_data[s]['pe_oi'] for s in lower_4 + [atm_strike]])) or 1.0
    if min(float(atm_info.get('ce_oi', 0.0) or 0.0), float(atm_info.get('pe_oi', 0.0) or 0.0)) < 0.15 * max(avg_ce_oi, avg_pe_oi):
        return {'confluent': False, 'score': 0.0, 'reason': 'FAIL_CLOSED_ILLIQUID_TWO_SIDED_ATM_OI'}

    if direction == 'CALL':
        tot_lower_pe_chg = sum(strike_data[s]['pe_chg_oi'] for s in lower_4) if lower_4 else 0.0
        tot_lower_pe_oi = sum(strike_data[s]['pe_oi'] for s in lower_4) if lower_4 else 0.0
        tot_upper_ce_chg = sum(strike_data[s]['ce_chg_oi'] for s in upper_4) if upper_4 else 0.0
        tot_upper_ce_oi = sum(strike_data[s]['ce_oi'] for s in upper_4) if upper_4 else 0.0
        atm_ce_vol_chk = float(atm_info.get('ce_vol', 0.0) or 0.0)

        # Include ATM wall whenever strike is not clearly ITM (> 0.25 step below spot)
        _upp_wall_pool = ([atm_strike] if atm_strike >= (spot - 0.25 * strike_step) else []) + upper_4
        immediate_upper = [s for s in _upp_wall_pool if abs(s - spot) <= immediate_target_dist]
        for s in immediate_upper:
            s_ce = float(strike_data[s]['ce_oi'] or 0.0)
            s_ce_chg = float(strike_data[s]['ce_chg_oi'] or 0.0)
            s_pe = float(strike_data[s]['pe_oi'] or 0.0)
            s_pe_chg = float(strike_data[s]['pe_chg_oi'] or 0.0)
            _oth_ce = [float(strike_data[x]['ce_oi'] or 0.0) for x in upper_4 + [atm_strike] if x != s]
            _avg_ce_ex = float(np.mean(_oth_ce)) if _oth_ce else avg_ce_oi
            _prev_s_ce = max(1.0, s_ce - s_ce_chg)
            is_active_wall = (
                (s_ce_chg / _prev_s_ce) >= 0.03
                and s_ce >= 1.50 * _avg_ce_ex
                and (s_ce / max(1.0, s_pe)) >= 1.45
                and s_ce_chg > 1.40 * max(0.0, s_pe_chg)
            )
            is_static_wall = (
                s_ce >= 1.90 * _avg_ce_ex
                and (s_ce / max(1.0, s_pe)) >= 2.00
                and (s_ce_chg > 0.0 or (s_ce_chg == 0.0 and s_pe_chg <= 0.0))
            )
            if is_active_wall or is_static_wall:
                return {'confluent': False, 'score': 0.0, 'reason': f'IMMEDIATE_CALL_RESISTANCE_WALL_AT_{int(s)}'}

        tot_call_vol = atm_ce_vol_chk + sum(strike_data[s].get('ce_vol', 0.0) for s in upper_4[:2])
        _min_band_vol_b = 50.0 if is_index else 5.0
        if tot_call_vol < _min_band_vol_b:
            return {'confluent': False, 'score': 0.0, 'reason': f'LOW_CALL_OPTION_VOLUME ({int(tot_call_vol)} < {int(_min_band_vol_b)})'}

        _near_itm_cb = lower_4[-1:]
        opp_oi = sum(float(strike_data[s]['ce_oi'] or 0.0) for s in _near_itm_cb + [atm_strike] + upper_4)
        opp_chg = sum(float(strike_data[s]['ce_chg_oi'] or 0.0) for s in _near_itm_cb + [atm_strike] + upper_4)
        sup_oi = sum(float(strike_data[s]['pe_oi'] or 0.0) for s in lower_4 + [atm_strike] + upper_4[:1])
        sup_chg = sum(float(strike_data[s]['pe_chg_oi'] or 0.0) for s in lower_4 + [atm_strike] + upper_4[:1])
        opp_prev = opp_oi - opp_chg
        sup_prev = sup_oi - sup_chg
        if opp_prev <= 0.0 or sup_prev <= 0.0:
            return {'confluent': False, 'score': 0.0, 'reason': 'FAIL_CLOSED_INVALID_PRIOR_OI'}
        unwind_ratio = (-opp_chg / opp_prev) if opp_chg < 0.0 else 0.0
        sup_write_ratio = (sup_chg / sup_prev) if sup_chg > 0.0 else 0.0
        pcr_chg_ratio = (sup_chg / opp_chg) if opp_chg > 0.0 else (9.99 if sup_chg > 0.0 else 1.0)
        vol_oi_ratio = round(tot_call_vol / opp_prev, 3)

        if (opp_chg / opp_prev) >= 0.005 and pcr_chg_ratio < 1.40:
            return {'confluent': False, 'score': 0.0, 'reason': f'HOSTILE_CALL_WRITING_WALL_BUILD (PCR_chg={pcr_chg_ratio:.2f})'}

        _sq_v_mult = 1.8 if is_index else 0.70
        _sq_chg_min = 0.08 if is_index else 0.04
        is_gamma_squeeze = False
        for s in [atm_strike] + upper_4[:2]:
            s_ce = float(strike_data[s]['ce_oi'] or 0.0)
            s_ce_vol = float(strike_data[s].get('ce_vol', 0.0) or 0.0)
            s_ce_chg = float(strike_data[s]['ce_chg_oi'] or 0.0)
            s_prev_ce = s_ce - s_ce_chg
            if s_prev_ce > 0.0 and s_prev_ce >= 0.25 * avg_ce_oi and s_ce_chg < 0.0:
                if (s_ce_vol / s_prev_ce) >= _sq_v_mult and (abs(s_ce_chg) / s_prev_ce) >= _sq_chg_min:
                    is_gamma_squeeze = True
                    break

        has_unwind = (unwind_ratio >= 0.05) or is_gamma_squeeze
        has_dominant_support = (sup_write_ratio >= 0.06) and ((opp_chg / opp_prev) < 0.005 or pcr_chg_ratio >= 1.50)
        if is_extended_move and (not has_unwind):
            return {'confluent': False, 'score': 0.0, 'reason': 'LAGGING_PUT_WRITING_ONLY_ON_EXTENDED_MOVE_BLOCKED'}
        if not (has_unwind or has_dominant_support):
            return {'confluent': False, 'score': 0.0, 'reason': 'NO_BULLISH_BHAVCOPY_OI_RATIO'}

        _voi_ref = 1.0 if is_index else 0.35
        _voi_pts = round(min(3.0, (vol_oi_ratio / _voi_ref) * 1.5), 2) if vol_oi_ratio >= (0.5 * _voi_ref) else 0.0
        score = 4.0
        if is_gamma_squeeze:
            score += 9.0
        elif has_unwind:
            score += min(7.0, 3.0 + (unwind_ratio / 0.05) * 2.0)
        if has_dominant_support:
            score += min(5.0, 1.5 + min(3.5, max(0.0, pcr_chg_ratio - 1.0) * 1.4))
        if atm_info.get('pe_chg_oi', 0.0) > 0.0:
            score += 2.0
        score += _voi_pts
        _min_sel_vol_b = 20.0 if is_index else 3.0
        # ITM 1-strike selection (require real ClsPric > 0.50, liquid vol, oi > 0 on the SELECTED strike!)
        itm_cands = [
            s for s in reversed(lower_4)
            if s < spot
            and float(strike_data[s].get('ce_ltp', 0.0) or 0.0) > 0.50
            and bool(strike_data[s].get('ce_real_cls', False))
            and float(strike_data[s].get('ce_vol', 0.0) or 0.0) >= _min_sel_vol_b
            and float(strike_data[s].get('ce_oi', 0.0) or 0.0) > 0.0
        ]
        if not itm_cands:
            return {'confluent': False, 'score': 0.0, 'reason': 'FAIL_CLOSED_NO_LIQUID_ITM_CE_STRIKE'}
        sel_strike = itm_cands[0]
        sel_ltp = float(strike_data[sel_strike].get('ce_ltp', 0.0) or 0.0)
        atm_ce_ltp_v = float(atm_info.get('ce_ltp', 0.0) or 0.0)
        if atm_ce_ltp_v > 0.0 and sel_ltp < (atm_ce_ltp_v * 0.98):
            return {'confluent': False, 'score': 0.0, 'reason': f'STALE_NON_MONOTONIC_OPTION_CHAIN (ITM Rs {sel_ltp:.2f} < ATM Rs {atm_ce_ltp_v:.2f})'}
        est_delta = round(max(0.55, min(0.82, 0.52 + (abs(spot - sel_strike) / max(1.0, spot)) * 8.0)), 3)
        return {
            'confluent': True,
            'score': round(min(30.0, max(6.0, score)), 2),
            'fut_score': fut_score,
            'fut_state': fut_state,
            'fut_oi_chg_ratio': round(fut_oi_chg_ratio, 4),
            'reason': 'CONFIRMED_OI_CONFLUENCE',
            'is_gamma_squeeze': is_gamma_squeeze,
            'vol_oi_ratio': vol_oi_ratio,
            'unwind_ratio': round(unwind_ratio, 4),
            'sup_write_ratio': round(sup_write_ratio, 4),
            'pcr_chg_ratio': round(pcr_chg_ratio, 2),
            'atm_strike': atm_strike,
            'selected_strike': sel_strike,
            'selected_ltp': sel_ltp,
            'delta': est_delta,
            'dte': bhav_dte_days,
            'atm_info': atm_info,
            'atm_ltp': atm_ce_ltp_v,
            'expiry_date': cur_exp
        }

    else:  # PUT (100% symmetric pure ratios!)
        tot_upper_ce_chg = sum(strike_data[s]['ce_chg_oi'] for s in upper_4) if upper_4 else 0.0
        tot_upper_ce_oi = sum(strike_data[s]['ce_oi'] for s in upper_4) if upper_4 else 0.0
        tot_lower_pe_chg = sum(strike_data[s]['pe_chg_oi'] for s in lower_4) if lower_4 else 0.0
        tot_lower_pe_oi = sum(strike_data[s]['pe_oi'] for s in lower_4) if lower_4 else 0.0
        atm_pe_vol_chk = float(atm_info.get('pe_vol', 0.0) or 0.0)

        # Include ATM wall whenever strike is not clearly ITM (> 0.25 step above spot)
        _low_wall_pool = lower_4 + ([atm_strike] if atm_strike <= (spot + 0.25 * strike_step) else [])
        immediate_lower = [s for s in _low_wall_pool if abs(spot - s) <= immediate_target_dist]
        for s in immediate_lower:
            s_pe = float(strike_data[s]['pe_oi'] or 0.0)
            s_pe_chg = float(strike_data[s]['pe_chg_oi'] or 0.0)
            s_ce = float(strike_data[s]['ce_oi'] or 0.0)
            s_ce_chg = float(strike_data[s]['ce_chg_oi'] or 0.0)
            _oth_pe = [float(strike_data[x]['pe_oi'] or 0.0) for x in lower_4 + [atm_strike] if x != s]
            _avg_pe_ex = float(np.mean(_oth_pe)) if _oth_pe else avg_pe_oi
            _prev_s_pe = max(1.0, s_pe - s_pe_chg)
            is_active_wall = (
                (s_pe_chg / _prev_s_pe) >= 0.03
                and s_pe >= 1.50 * _avg_pe_ex
                and (s_pe / max(1.0, s_ce)) >= 1.45
                and s_pe_chg > 1.40 * max(0.0, s_ce_chg)
            )
            is_static_wall = (
                s_pe >= 1.90 * _avg_pe_ex
                and (s_pe / max(1.0, s_ce)) >= 2.00
                and (s_pe_chg > 0.0 or (s_pe_chg == 0.0 and s_ce_chg <= 0.0))
            )
            if is_active_wall or is_static_wall:
                return {'confluent': False, 'score': 0.0, 'reason': f'IMMEDIATE_PUT_SUPPORT_WALL_AT_{int(s)}'}

        tot_put_vol = atm_pe_vol_chk + sum(strike_data[s].get('pe_vol', 0.0) for s in lower_4[-2:])
        _min_band_vol_b = 50.0 if is_index else 5.0
        if tot_put_vol < _min_band_vol_b:
            return {'confluent': False, 'score': 0.0, 'reason': f'LOW_PUT_OPTION_VOLUME ({int(tot_put_vol)} < {int(_min_band_vol_b)})'}

        _near_itm_pb = upper_4[:1]
        opp_oi = sum(float(strike_data[s]['pe_oi'] or 0.0) for s in lower_4 + [atm_strike] + _near_itm_pb)
        opp_chg = sum(float(strike_data[s]['pe_chg_oi'] or 0.0) for s in lower_4 + [atm_strike] + _near_itm_pb)
        sup_oi = sum(float(strike_data[s]['ce_oi'] or 0.0) for s in lower_4[-1:] + [atm_strike] + upper_4)
        sup_chg = sum(float(strike_data[s]['ce_chg_oi'] or 0.0) for s in lower_4[-1:] + [atm_strike] + upper_4)
        opp_prev = opp_oi - opp_chg
        sup_prev = sup_oi - sup_chg
        if opp_prev <= 0.0 or sup_prev <= 0.0:
            return {'confluent': False, 'score': 0.0, 'reason': 'FAIL_CLOSED_INVALID_PRIOR_OI'}
        unwind_ratio = (-opp_chg / opp_prev) if opp_chg < 0.0 else 0.0
        sup_write_ratio = (sup_chg / sup_prev) if sup_chg > 0.0 else 0.0
        cpr_chg_ratio = (sup_chg / opp_chg) if opp_chg > 0.0 else (9.99 if sup_chg > 0.0 else 1.0)
        vol_oi_ratio = round(tot_put_vol / opp_prev, 3)

        if (opp_chg / opp_prev) >= 0.005 and cpr_chg_ratio < 1.40:
            return {'confluent': False, 'score': 0.0, 'reason': f'HOSTILE_PUT_WRITING_WALL_BUILD (CPR_chg={cpr_chg_ratio:.2f})'}

        _sq_v_mult = 1.8 if is_index else 0.70
        _sq_chg_min = 0.08 if is_index else 0.04
        is_panic_squeeze = False
        for s in [atm_strike] + lower_4[-2:]:
            s_pe = float(strike_data[s]['pe_oi'] or 0.0)
            s_pe_vol = float(strike_data[s].get('pe_vol', 0.0) or 0.0)
            s_pe_chg = float(strike_data[s]['pe_chg_oi'] or 0.0)
            s_prev_pe = s_pe - s_pe_chg
            if s_prev_pe > 0.0 and s_prev_pe >= 0.25 * avg_pe_oi and s_pe_chg < 0.0:
                if (s_pe_vol / s_prev_pe) >= _sq_v_mult and (abs(s_pe_chg) / s_prev_pe) >= _sq_chg_min:
                    is_panic_squeeze = True
                    break

        has_unwind = (unwind_ratio >= 0.05) or is_panic_squeeze
        has_dominant_resistance = (sup_write_ratio >= 0.06) and ((opp_chg / opp_prev) < 0.005 or cpr_chg_ratio >= 1.50)
        if is_extended_move and (not has_unwind):
            return {'confluent': False, 'score': 0.0, 'reason': 'LAGGING_CALL_WRITING_ONLY_ON_EXTENDED_MOVE_BLOCKED'}
        if not (has_unwind or has_dominant_resistance):
            return {'confluent': False, 'score': 0.0, 'reason': 'NO_BEARISH_BHAVCOPY_OI_RATIO'}

        _voi_ref = 1.0 if is_index else 0.35
        _voi_pts = round(min(3.0, (vol_oi_ratio / _voi_ref) * 1.5), 2) if vol_oi_ratio >= (0.5 * _voi_ref) else 0.0
        score = 4.0
        if is_panic_squeeze:
            score += 9.0
        elif has_unwind:
            score += min(7.0, 3.0 + (unwind_ratio / 0.05) * 2.0)
        if has_dominant_resistance:
            score += min(5.0, 1.5 + min(3.5, max(0.0, cpr_chg_ratio - 1.0) * 1.4))
        if atm_info.get('ce_chg_oi', 0.0) > 0.0:
            score += 2.0
        score += _voi_pts
        _min_sel_vol_b = 20.0 if is_index else 3.0
        itm_cands = [
            s for s in upper_4
            if s > spot
            and float(strike_data[s].get('pe_ltp', 0.0) or 0.0) > 0.50
            and bool(strike_data[s].get('pe_real_cls', False))
            and float(strike_data[s].get('pe_vol', 0.0) or 0.0) >= _min_sel_vol_b
            and float(strike_data[s].get('pe_oi', 0.0) or 0.0) > 0.0
        ]
        if not itm_cands:
            return {'confluent': False, 'score': 0.0, 'reason': 'FAIL_CLOSED_NO_LIQUID_ITM_PE_STRIKE'}
        sel_strike = itm_cands[0]
        sel_ltp = float(strike_data[sel_strike].get('pe_ltp', 0.0) or 0.0)
        atm_pe_ltp_v = float(atm_info.get('pe_ltp', 0.0) or 0.0)
        if atm_pe_ltp_v > 0.0 and sel_ltp < (atm_pe_ltp_v * 0.98):
            return {'confluent': False, 'score': 0.0, 'reason': f'STALE_NON_MONOTONIC_OPTION_CHAIN (ITM Rs {sel_ltp:.2f} < ATM Rs {atm_pe_ltp_v:.2f})'}
        est_delta = round(max(0.55, min(0.82, 0.52 + (abs(sel_strike - spot) / max(1.0, spot)) * 8.0)), 3)
        return {
            'confluent': True,
            'score': round(min(30.0, max(6.0, score)), 2),
            'fut_score': fut_score,
            'fut_state': fut_state,
            'fut_oi_chg_ratio': round(fut_oi_chg_ratio, 4),
            'reason': 'CONFIRMED_OI_CONFLUENCE',
            'is_panic_squeeze': is_panic_squeeze,
            'vol_oi_ratio': vol_oi_ratio,
            'unwind_ratio': round(unwind_ratio, 4),
            'sup_write_ratio': round(sup_write_ratio, 4),
            'cpr_chg_ratio': round(cpr_chg_ratio, 2),
            'atm_strike': atm_strike,
            'selected_strike': sel_strike,
            'selected_ltp': sel_ltp,
            'delta': est_delta,
            'dte': bhav_dte_days,
            'atm_info': atm_info,
            'atm_ltp': atm_pe_ltp_v,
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
        self.lead_buffer = "Next-Bar Open"
        self.entry_time = curr_t
        self.time_sl_time = curr_t + datetime.timedelta(minutes=21)
        self.sym = cand['symbol']
        self.direction = cand['direction']
        v_opt_pre = cand.get('verified_opt', {}) or {}
        # Always honor explicit Next-Bar Open entry_price first (prevents 1-bar lookahead/close shift in backtest!)
        self.spot_entry = float(cand.get('entry_price') or v_opt_pre.get('live_spot') or 0.0)
        if (not math.isfinite(self.spot_entry)) or self.spot_entry <= 0.0:
            raise ValueError(f"ActiveOptionTrade invalid spot_entry={self.spot_entry} for {self.sym}")
        self.is_idx = cand.get('is_index', False)
        self.atr = 0.0
        self.step = 0
        self.is_closed = False
        self.spot_exit = self.spot_entry
        self.exit_reason = None
        self.exit_time = self.entry_time
        self.t1_hit = False
        self.breakeven_armed = False
        self.profit_locked = False
        self.eod_lock_armed = False
        self.max_fav_pts = 0.0
        self.max_adv_pts = 0.0

        v_opt = self.cand.get('verified_opt', {}) or {}
        _raw_d = float(v_opt.get('delta') or 0.675)
        self.eff_delta = round(_raw_d, 3) if (math.isfinite(_raw_d) and 0.50 <= _raw_d <= 0.85) else 0.675
        self.opt_gamma = max(0.0, float(v_opt.get('gamma', 0.0) or 0.0))
        self.opt_theta_per_day = max(0.0, float(v_opt.get('theta_per_day', 0.0) or 0.0))
        self.opt_dte = max(1.0, float(v_opt.get('dte', 10.0) or 10.0))

        if self.is_idx:
            # High R:R 1R:2R:4R (NO premature 1R BE choke)
            idx_sl_pct = 0.0030 if self.sym == 'BANKNIFTY' else 0.0025
            self.spot_sl = round(self.spot_entry * idx_sl_pct, 2)
        else:
            # High R:R 1R:2R:4R unified with live_data_feed & engine (clamped [0.50%, 1.00%])
            _raw_dp = float(self.cand.get('risk_pct', 0.0070) or 0.0070)
            dyn_sl_pct = max(0.0050, min(0.0100, _raw_dp)) if math.isfinite(_raw_dp) else 0.0070
            self.spot_sl = round(self.spot_entry * dyn_sl_pct, 2)

        v_ep = float(v_opt.get('entry_price', 0.0) or 0.0)
        v_sl = float(v_opt.get('sl_price', 0.0) or 0.0)
        if v_ep > 0.0 and v_sl > 0.0 and v_ep > v_sl:
            self.opt_sl_pts = round(v_ep - v_sl, 2)
        else:
            self.opt_sl_pts = round(max(1.5, self.spot_sl * self.eff_delta), 2)

        # Symmetric 1R:2R:4R geometry from TRUE effective stop distance (fixes clamped SL vs unclamped target!)
        self.eff_spot_sl = round(min(self.spot_sl, self.opt_sl_pts / self.eff_delta), 2)
        self.spot_be = round(self.eff_spot_sl * 2.00, 2)
        self.spot_be_lock = round(self.eff_spot_sl * 1.15, 2)
        self.spot_lock_trig = round(self.eff_spot_sl * 2.00, 2)
        self.spot_lock_floor = round(self.eff_spot_sl * 1.15, 2)
        self.spot_eod_lock = round(self.eff_spot_sl * 0.50, 2)
        self.spot_t1 = round(self.eff_spot_sl * 2.00, 2)
        self.spot_t2 = round(self.eff_spot_sl * 4.00, 2)
        self.opt_t1_pts = round(2.0 * self.opt_sl_pts, 2)
        self.opt_t2_pts = round(4.0 * self.opt_sl_pts, 2)

        self.opt_type = 'CE' if self.direction == 'CALL' else 'PE'
        _v_stk = float(v_opt.get('atm_strike', 0.0) or 0.0)
        if _v_stk > 0.0:
            self.atm_strike = _v_stk
        else:
            step_sz = determine_step_size(self.spot_entry, is_index=self.is_idx, symbol=self.sym)
            self.atm_strike = round(self.spot_entry / step_sz) * step_sz
        stk_str = f"{int(self.atm_strike)}" if self.atm_strike == int(self.atm_strike) else f"{self.atm_strike:.1f}"
        self.contract_name = str(v_opt.get('contract') or f"{self.sym} {stk_str} {self.opt_type}")
        self.lot_size = int(v_opt.get('quantity') or lot_map.get(self.sym) or get_symbol_lot_size(self.sym))
        self.opt_entry_premium = float(v_opt.get('entry_price') or max(8.0, round(self.opt_sl_pts * 2.5, 2)))

    def update(self, b_high: float, b_low: float, b_close: float, ts: datetime.datetime, cur_cvd_flipped: bool = False, holding_vwap: bool = True, b_open: Optional[float] = None):
        if self.is_closed:
            return
        self.step += 1

        fav_move = (b_high - self.spot_entry) if self.direction == 'CALL' else (self.spot_entry - b_low)
        adv_move = (self.spot_entry - b_low) if self.direction == 'CALL' else (b_high - self.spot_entry)
        worst_gain = (b_low - self.spot_entry) if self.direction == 'CALL' else (self.spot_entry - b_high)
        cur_gain = (b_close - self.spot_entry) if self.direction == 'CALL' else (self.spot_entry - b_close)
        open_gain = ((float(b_open) - self.spot_entry) if self.direction == 'CALL' else (self.spot_entry - float(b_open))) if (b_open is not None and math.isfinite(float(b_open)) and float(b_open) > 0.0) else None

        prev_max_fav = self.max_fav_pts
        was_eod_locked = self.eod_lock_armed
        if adv_move > self.max_adv_pts:
            self.max_adv_pts = adv_move

        tot_m = ts.hour * 60 + ts.minute

        # Strict Zero-Lookahead Order 1: Prior Trailing Shields checked against worst_gain (realistic gap-aware fill!)
        if self.t1_hit:
            if prev_max_fav >= (self.eff_spot_sl * 3.00):
                lock_pts = round(max(self.eff_spot_sl * 2.00, prev_max_fav * 0.65), 2)
            else:
                lock_pts = round(self.eff_spot_sl * 1.15, 2)
            if worst_gain <= lock_pts:
                fill_pts = min(lock_pts, open_gain) if open_gain is not None else lock_pts
                self.spot_exit = (self.spot_entry + fill_pts) if self.direction == 'CALL' else (self.spot_entry - fill_pts)
                self.exit_reason = "T1_PROFIT_LOCKED_EXIT"
                self.exit_time = ts
                self.is_closed = True
                return

            if fav_move >= self.spot_t2:
                self.spot_exit = (self.spot_entry + self.spot_t2) if self.direction == 'CALL' else (self.spot_entry - self.spot_t2)
                self.exit_reason = "TARGET_2_HIT (JACKPOT)"
                self.exit_time = ts
                self.is_closed = True
                self.max_fav_pts = max(self.max_fav_pts, fav_move)
                return

            if tot_m >= 920:
                self.close_eod(b_close, ts)
                return
            if fav_move > self.max_fav_pts:
                self.max_fav_pts = fav_move
            return

        if was_eod_locked and worst_gain <= self.spot_eod_lock:
            fill_pts = min(self.spot_eod_lock, open_gain) if open_gain is not None else self.spot_eod_lock
            self.spot_exit = (self.spot_entry + fill_pts) if self.direction == 'CALL' else (self.spot_entry - fill_pts)
            self.exit_reason = "EOD_PROFIT_LOCK_EXIT"
            self.exit_time = ts
            self.is_closed = True
            return

        # Live exits on whichever stop fires first (gap-aware when b_open supplied)
        stop_dist = self.eff_spot_sl
        if adv_move >= stop_dist:
            fill_sl_pts = max(stop_dist, -open_gain) if (open_gain is not None and open_gain < -stop_dist) else stop_dist
            self.spot_exit = (self.spot_entry - fill_sl_pts) if self.direction == 'CALL' else (self.spot_entry + fill_sl_pts)
            self.exit_reason = "SL_HIT"
            self.exit_time = ts
            self.is_closed = True
            return

        if tot_m >= 920:
            self.close_eod(b_close, ts)
            return

        # Strict Order 2: Favorable Milestones + Pessimistic Same-Bar Wick Reversal Guard (fills at real cur_gain if gapped below floor!)
        if fav_move >= self.spot_t1:
            t1_floor = round(self.eff_spot_sl * 1.15, 2)
            if cur_gain <= t1_floor:
                self.spot_exit = (self.spot_entry + cur_gain) if self.direction == 'CALL' else (self.spot_entry - cur_gain)
                self.exit_reason = "T1_PROFIT_LOCKED_EXIT"
                self.exit_time = ts
                self.is_closed = True
                return
            if fav_move >= self.spot_t2 and cur_gain >= self.spot_t1:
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

        # EOD early profit lock parity with live (+0.50R slab_guard, NOT +1.00R!)
        if tot_m >= 910 and cur_gain >= (self.eff_spot_sl * 1.50):
            self.eod_lock_armed = True

        # Option-Buyer Theta Defense (unified option-equivalent peak parity with live update_open_paper_trades!)
        if (not self.is_idx) and (not self.t1_hit) and (not self.profit_locked) and (not self.breakeven_armed) and (not self.eod_lock_armed):
            if hasattr(ts, '__sub__') and hasattr(self.entry_time, '__sub__'):
                held_secs = (ts - self.entry_time).total_seconds()
            else:
                held_secs = float(max(0, self.step - 1) * 180)
            _est_theta_pts = (self.opt_theta_per_day if self.opt_theta_per_day > 0.0 else (self.opt_entry_premium * min(0.25, 0.035 * math.sqrt(20.0 / max(2.0, self.opt_dte))))) * (max(0.0, held_secs) / (375.0 * 60.0))
            _peak_opt_gain = (max(self.max_fav_pts, fav_move) * self.eff_delta) - _est_theta_pts
            _cur_opt_gain = (cur_gain * self.eff_delta) - _est_theta_pts
            if held_secs >= 2700.0 and _cur_opt_gain <= 0.0 and _peak_opt_gain < (self.opt_sl_pts * 0.50):
                self.spot_exit = b_close
                self.exit_reason = "TIMEOUT_NO_MOM_45M"
                self.exit_time = ts
                self.is_closed = True
                return

        if fav_move > self.max_fav_pts:
            self.max_fav_pts = fav_move

    def close_eod(self, final_close: float, ts: datetime.datetime):
        if not self.is_closed:
            # Realistic market fill at final_close (NEVER magically fabricate max(trail_floor, final_gain) on a gap!)
            self.spot_exit = final_close
            if self.t1_hit:
                self.exit_reason = "T1_PROFIT_LOCKED_EXIT"
            elif self.eod_lock_armed:
                self.exit_reason = "EOD_PROFIT_LOCK_EXIT"
            else:
                self.exit_reason = "SLOT_END_CLOSE"
            self.exit_time = ts
            self.is_closed = True

    def get_summary(self, d_str: str) -> Dict[str, Any]:
        spot_pts = round((self.spot_exit - self.spot_entry) if self.direction == 'CALL' else (self.spot_entry - self.spot_exit), 2)
        eff_delta = self.eff_delta
        # Second-order Delta + Gamma approximation (preserves TRUE gap-down SL loss — NEVER caps SL_HIT at -1R!)
        gross_opt_pts = round((spot_pts * eff_delta) + (0.5 * self.opt_gamma * (spot_pts ** 2)), 2)
        if hasattr(self.exit_time, '__sub__') and hasattr(self.entry_time, '__sub__'):
            holding_mins = max(1, int((self.exit_time - self.entry_time).total_seconds() / 60.0))
        else:
            holding_mins = max(1, self.step * 3)

        # DTE-aware Theta decay (uses BS theta_per_day when available; sqrt-DTE scaled fallback otherwise)
        if self.opt_theta_per_day > 0.0:
            theta_per_min = self.opt_theta_per_day / 375.0
        else:
            base_daily_theta_pct = (0.08 if self.is_idx else 0.035) * math.sqrt(20.0 / max(2.0, self.opt_dte))
            daily_theta_pct = min(0.35 if self.is_idx else 0.18, base_daily_theta_pct)
            theta_per_min = (self.opt_entry_premium * daily_theta_pct) / 375.0
        theta_decay_pts = round(theta_per_min * holding_mins, 2)
        spread_pct_cap = 0.025 if self.is_idx else 0.045
        spread_slip_pts = round(max(0.05, self.opt_entry_premium * spread_pct_cap), 2)
        iv_crush_pts = round(self.opt_entry_premium * 0.015, 2) if "TIMEOUT" in (self.exit_reason or "") else 0.0

        # TRUE market-fill P&L including gap-down SL overshoot
        raw_opt_pts = round(gross_opt_pts - theta_decay_pts - spread_slip_pts - iv_crush_pts, 2)
        opt_exit_premium = max(0.05, round(self.opt_entry_premium + raw_opt_pts, 2))
        opt_pts = round(opt_exit_premium - self.opt_entry_premium, 2)
        gross_pnl = round(opt_pts * self.lot_size, 2)
        brokerage = calc_fno_option_taxes(self.opt_entry_premium, opt_exit_premium, self.lot_size)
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
        if self._dynamic_top_stocks and len(self._dynamic_top_stocks) >= top_n and (now - self._dynamic_top_stocks_ts < 60.0):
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

        return all_raw_symbols[:top_n]

    def _load_fno_universe(self) -> List[Dict[str, Any]]:
        try:
            u = get_fno_universe()
            if isinstance(u, list) and len(u) > 10:
                return u
        except Exception as e:
            self.logger.warning(f"Error refreshing F&O universe via get_fno_universe(): {e}")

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
            payload: Dict[str, Any] = {'date': today_str, 'dispatched': self.dispatched_today}
            if os.path.exists(self.dispatched_cache_file):
                try:
                    with open(self.dispatched_cache_file, 'r', encoding='utf-8') as _rf:
                        prev = json.load(_rf)
                    if isinstance(prev, dict) and prev.get('date') == today_str:
                        for _ek in ('eod_journal_dispatched', 'eod_dispatched_time'):
                            if _ek in prev:
                                payload[_ek] = prev[_ek]
                except Exception:
                    pass
            tmp_p = f"{self.dispatched_cache_file}.tmp"
            with open(tmp_p, 'w', encoding='utf-8') as f:
                json.dump(payload, f, indent=2)
            os.replace(tmp_p, self.dispatched_cache_file)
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
        # Strict Slab Cap: exact dispatched count (no 5th-attempt reclaim leak exceeding MAX_SLAB_TRADES = 4)
        return min(MAX_STOCKS_PER_SLAB, len(syms))

    def mark_slab_stock_dispatched(self, ist_now: datetime.datetime, sym: str):
        sym_clean = str(sym or '').upper().replace('.NS', '').replace('^', '').strip()
        slab = get_current_trading_slab_name(ist_now)
        if slab:
            today_str = ist_now.strftime('%Y-%m-%d')
            key = f"slab_stocks_{today_str}_{slab}"
            val = self.dispatched_today.get(key, [])
            if not isinstance(val, list):
                val = [val] if val else []
            if sym_clean not in val:
                val.append(sym_clean)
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
        sym_clean = str(sym or '').upper().replace('.NS', '').replace('^', '').strip()
        slab = get_current_trading_slab_name(ist_now)
        if slab:
            today_str = ist_now.strftime('%Y-%m-%d')
            key = f"slab_indices_{today_str}_{slab}"
            val = self.dispatched_today.get(key, [])
            if not isinstance(val, list):
                val = [val] if val else []
            if sym_clean not in val:
                val.append(sym_clean)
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
        ist_now_eod = get_ist_time()
        today_str = ist_now_eod.strftime('%Y-%m-%d')
        ist_time_str = ist_now_eod.strftime('%I:%M:%S %p IST')
        current_data = {'date': today_str, 'dispatched': self.dispatched_today}
        if os.path.exists(self.dispatched_cache_file):
            try:
                with open(self.dispatched_cache_file, 'r', encoding='utf-8') as f:
                    loaded = json.load(f)
                    if isinstance(loaded, dict):
                        current_data = loaded
            except Exception:
                pass
        current_data['date'] = today_str
        current_data['dispatched'] = self.dispatched_today
        current_data['eod_journal_dispatched'] = True
        current_data['eod_dispatched_time'] = ist_time_str
        try:
            os.makedirs(os.path.dirname(self.dispatched_cache_file), exist_ok=True)
            tmp_p = f"{self.dispatched_cache_file}.tmp"
            with open(tmp_p, 'w', encoding='utf-8') as f:
                json.dump(current_data, f, indent=2)
            os.replace(tmp_p, self.dispatched_cache_file)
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
            # Still force-close any stale open trades after 16:30 so overnight leaks never persist!
            if tot_mins > 990:
                try:
                    self.update_open_paper_trades(force_slab_close=True)
                except Exception as _lce:
                    print(f"[POST-WINDOW AUTO-CLOSE ERROR]: {_lce}")
            print(f"[EOD DISPATCH BLOCKED]: Current time {ist_time_str} is outside 03:30 - 04:30 PM IST window.")
            return

        if not is_force and self.is_eod_journal_dispatched_today():
            print(f"[EOD DISPATCH BLOCKED]: Today's EOD Journal for {ist_date_str} was ALREADY delivered to Owner Chatbot.")
            return

        csv_path = os.path.join(CURRENT_DIR, 'Live_Paper_Trading_Journal.csv')
        if not os.path.exists(daily_xl) and not os.path.exists(csv_path):
            print(f"[EOD ERROR]: Journal files not found ({daily_xl}).")
            return

        # Strict EOD Mandate: Force square-off all active open trades at CMP before generating closing report (Zero Overnight Risk)
        try:
            self.update_open_paper_trades(force_slab_close=True)
        except Exception as e:
            print(f"[EOD AUTO-CLOSE ERROR]: {e}")

        # Prefer CSV (authoritative source of truth); fall back to Excel if CSV missing
        df = pd.read_csv(csv_path) if os.path.exists(csv_path) else pd.read_excel(daily_xl)
        df_today = df[df['Date'].astype(str).str.strip().str.lower() == ist_date_str.lower()] if 'Date' in df.columns else pd.DataFrame()

        total_trades = len(df_today)
        wins = 0
        losses = 0
        net_pnl = 0.0
        trade_diagnostics = []

        if total_trades > 0:
            for idx, r in df_today.iterrows():
                status_s = str(r.get('Status', '')).upper().strip()
                outcome = str(r.get('Trade_Outcome', r.get('Status', '')))
                is_open_row = (status_s == 'SIGNAL_GENERATED_OPEN') or ('SIGNAL_GENERATED_OPEN' in outcome.upper())
                sym = html.escape(str(r.get('Stock_Index', '')))
                contract = html.escape(str(r.get('Option_Contract', '')))
                _raw_pnl = pd.to_numeric(r.get('Net_PnL_INR', 0.0), errors='coerce')
                pnl = float(_raw_pnl) if pd.notna(_raw_pnl) else 0.0
                if not is_open_row:
                    net_pnl += pnl
                why = str(r.get('Failure_Reason_And_Needed_Correction', r.get('Why_Success_or_Fail', r.get('Rectification_Suggestion', 'Normal execution'))))
                if why.lower() in ('nan', 'none', ''):
                    why = 'Normal execution'

                if is_open_row:
                    status_emoji = '⏳ OPEN'
                elif pnl > 0:
                    wins += 1
                    status_emoji = '🎯 WIN'
                elif pnl == 0:
                    status_emoji = '⚖️ FLAT / BE'
                else:
                    losses += 1
                    status_emoji = '🛑 SL HIT'

                trade_diagnostics.append(
                    f"• <b>{sym} ({contract}):</b> {status_emoji} | Net PnL: <b>Rs. {pnl:+,.2f}</b>\n"
                    f"  <i>Analysis:</i> {html.escape(why[:120])}..."
                )
            decided_cnt = wins + losses
            win_rate = round((wins / decided_cnt) * 100.0, 1) if decided_cnt > 0 else 0.0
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
        res_rep = self.notifier.send_broadcast_message(report_text, is_trade_signal=False) or {}

        res_d = {'ok': False}
        if (not os.path.exists(daily_xl)) and os.path.exists(csv_path):
            try:
                _atomic_write_excel(df, daily_xl)
            except Exception as _rxe:
                print(f"[DAILY XLSX RECREATE WARNING]: {_rxe}")
        if os.path.exists(daily_xl):
            caption_daily = (
                f"📊 <b>DAILY OFFICIAL LIVE PAPER TRADING JOURNAL (SWAPPED)</b>\n"
                f"━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━\n"
                f"📅 <b>DATE:</b> {ist_date_str}\n"
                f"⏰ <b>DISPATCH TIME:</b> {ist_time_str}\n"
                f"🎯 <b>MODE:</b> Daily Official Paper Trading Ledger\n"
                f"🔒 <b>SECURITY:</b> Strictly Confidential (Owner Private DM Only)\n"
                f"━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━"
            )
            res_d = self.notifier.send_document_to_owner_with_approval_prompt(daily_xl, caption=caption_daily) or {}
            print(f"[EOD AUDIT & DISPATCH]: Delivered daily analysis & journal to Owner DM. Result: {res_d.get('ok')}")
        daily_ok = (not os.path.exists(daily_xl)) or bool(res_d.get('ok'))

        monthly_xl = os.path.join(CURRENT_DIR, 'Alpha_Monthly_Paper_Trading_Journal.xlsx')
        monthly_ok = (not os.path.exists(monthly_xl))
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
            res_m = self.notifier.send_document_to_owner_with_approval_prompt(monthly_xl, caption=caption_monthly) or {}
            monthly_ok = bool(res_m.get('ok'))
            print(f"[EOD AUDIT & DISPATCH]: Delivered monthly master journal to Owner DM. Result: {monthly_ok}")
        if bool(res_rep.get('ok', False)) and daily_ok and monthly_ok:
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
                if today_date != get_ist_time().date():
                    return {
                        'allow_call': False, 'allow_put': False,
                        'allow_stock_call': False, 'allow_stock_put': False,
                        'reason': 'FAIL_CLOSED_STALE_NIFTY_DATA', 'move_pts': 0.0, 'nifty_pct': None, 'timestamp': now
                    }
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
        time_sl_time = (ist_now + datetime.timedelta(minutes=21)).strftime('%I:%M:%S %p IST')

        opt_sl = float(opt['sl_price'])
        opt_tgt1 = float(opt['target_1'])
        opt_tgt2 = float(opt['target_2'])
        if not (
            math.isfinite(opt_entry) and math.isfinite(opt_sl) and math.isfinite(opt_tgt1) and math.isfinite(opt_tgt2)
            and opt_entry > 0.0 and 0.0 < opt_sl < opt_entry and opt_tgt1 > opt_entry and opt_tgt2 > opt_tgt1
        ):
            print(f"[DISPATCH SANITY GUARD]: Refusing malformed pricing for {sym} {contract} (entry={opt_entry}, sl={opt_sl}, t1={opt_tgt1}, t2={opt_tgt2}).")
            return
        opt_sl_pts = round(max(0.0, opt_entry - opt_sl), 2)
        setup_lbl = html.escape(str(cand.get('setup_mode', 'PREBREAKOUT_COIL')))
        sym_esc = html.escape(str(sym))
        contract_esc = html.escape(str(contract))
        if is_idx:
            idx_sl_str = "-0.30% Spot" if sym == 'BANKNIFTY' else "-0.25% Spot"
            fixed_spot_sl_str = f"-{opt_sl_pts:.1f} Opt Pts (1R) / {idx_sl_str}"
        else:
            _raw_crp = float(cand.get('risk_pct', 0.0070) or 0.0070)
            stk_sl_pct = max(0.0050, min(0.0100, _raw_crp if math.isfinite(_raw_crp) else 0.0070)) * 100.0
            fixed_spot_sl_str = f"-{opt_sl_pts:.1f} Opt Pts (1R) / -{stk_sl_pct:.2f}% Spot"

        _chk_meta = get_instrument_meta(sym)
        _chk_lot = int(opt.get('quantity') or (_chk_meta.get('lot') if _chk_meta and _chk_meta.get('lot') else get_symbol_lot_size(sym)))
        if _chk_lot <= 0:
            print(f"[DISPATCH SANITY GUARD]: Missing official lot size for {sym} {contract}; aborting dispatch.")
            return
        exit_rule_txt = "11:15 Slab Close (Entries stop 10:45 idx / 10:55 stk)" if ist_now.hour < 12 else "14:15 Slab Close (Entries stop 13:45 idx / 13:55 stk)"
        chase_txt = "±0.25%" if is_idx else "±0.50%"
        t1_pts_disp = round(opt_tgt1 - opt_entry, 1)
        t2_pts_disp = round(opt_tgt2 - opt_entry, 1)
        _sqz_lbl = "GAMMA_SQZ" if opt.get('is_gamma_squeeze') else ("PANIC_SQZ" if opt.get('is_panic_squeeze') else "UNWIND/SUP")
        _fut_lbl = html.escape(f"{opt.get('fut_state', 'NA')} ({float(opt.get('fut_oi_chg_ratio', 0.0) or 0.0)*100:+.1f}%)")
        _voi_lbl = f"{float(opt.get('vol_oi_ratio', 0.0) or 0.0):.2f}x"
        _vdr_lbl = f"{float(opt.get('recent_vol_ratio', 0.0) or 0.0):.2f}x"
        _sc_lbl = f"{float(cand.get('score', 0.0) or 0.0):.1f}"
        pure_signal_msg = (
            f"🚀 <b>ALPHA DATA-FIRST CONFIRMED ({setup_lbl} | Score {_sc_lbl})</b>\n"
            f"━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━\n"
            f"🎯 <b>INSTRUMENT:</b> <b>{sym_esc} ({html.escape(str(direction))})</b>\n"
            f"⚡ <b>ACTION:</b> <b>{html.escape(str(opt_action))}</b>\n"
            f"📌 <b>CONTRACT:</b> <code>{contract_esc}</code>\n"
            f"📊 <b>LIVE DATA:</b> <code>{_sqz_lbl} | Fut: {_fut_lbl} | Vol/OI: {_voi_lbl} | FlowΔ: {_vdr_lbl}</code>\n"
            f"💵 <b>BUYING PRICE (ASK):</b> <b>Rs. {opt_entry:,.2f}</b>\n"
            f"🛡️ <b>STOP LOSS (1R):</b> <b>Rs. {opt_sl:,.2f} ({fixed_spot_sl_str})</b>\n"
            f"🎯 <b>TARGET 1 (2R | Lock +1.15R):</b> <b>Rs. {opt_tgt1:,.2f} (+{t1_pts_disp:.1f} pts)</b>\n"
            f"🏆 <b>TARGET 2 (4R | Jackpot):</b> <b>Rs. {opt_tgt2:,.2f} (+{t2_pts_disp:.1f} pts)</b>\n"
            f"⏱️ <b>EXIT RULE:</b> <b>{exit_rule_txt}</b>\n"
            f"━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━\n"
            f"⚡ <b>CONFIRMED ENTRY — EXECUTE NOW (MAX CHASE {chase_txt})</b>\n"
            f"━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━"
        )

        # Send Telegram alert FIRST; only mark dispatched & record open trade if delivered (prevents phantom un-notified trades!)
        try:
            tg_res = self.notifier.send_broadcast_message(pure_signal_msg, is_trade_signal=True) or {}
        except Exception as _te:
            tg_res = {'ok': False, 'owner_ok': False, 'group_ok': False}
            print(f"[TELEGRAM SEND ERROR]: {_te}")
        if not (tg_res.get('owner_ok', False) or tg_res.get('group_ok', False) or tg_res.get('simulated', False)):
            print(f"[DISPATCH ABORTED]: Telegram delivery failed completely for {contract}; NOT recording phantom open trade.")
            return
        if not tg_res.get('group_ok', False):
            print(f"[TELEGRAM GROUP WARNING]: Signal {contract} owner_ok={tg_res.get('owner_ok')} group_ok={tg_res.get('group_ok')}.")
        self.mark_dispatched(sym, contract, ist_now)
        if is_idx:
            self.mark_slab_index_dispatched(ist_now, sym)
        else:
            self.mark_slab_stock_dispatched(ist_now, sym)
        try:
            self._record_signal_to_excel(ist_now, cand, opt, opt_action, contract, opt_entry, opt_sl, opt_tgt1, opt_tgt2, time_sl_time, buffer_end_time)
        except Exception as _xe:
            print(f"[EXCEL RECORD ERROR]: {_xe}")

    def _record_signal_to_excel(self, ist_now, cand, opt, opt_action, contract, opt_entry, opt_sl, opt_tgt1, opt_tgt2, time_sl_time, buffer_end_time):
        sym = cand['symbol']
        meta = get_instrument_meta(sym)
        qty = int(opt.get('quantity') or (meta.get('lot') if meta and meta.get('lot') else get_symbol_lot_size(sym)))
        if qty <= 0:
            print(f"[EXCEL RECORD ABORT]: Missing official lot size for {sym} {contract}.")
            return
        _ps_map = cand.get('pillar_scores') or {}
        _sp_map = cand.get('spurt_info') or {}
        _sqz_flag = "GAMMA_SQZ" if opt.get('is_gamma_squeeze') else ("PANIC_SQZ" if opt.get('is_panic_squeeze') else "NONE")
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
            'Lead_Buffer': 'Next-Bar Open',
            'Stock_Index': sym,
            'Option_Action': opt_action,
            'Option_Contract': contract,
            'Lots': 1,
            'Quantity': qty,
            'Spot_Entry': opt.get('live_spot') or cand.get('entry_price', cand['spot_price']),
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
            'Failure_Reason_And_Needed_Correction': 'TRADE_OPEN_ACTIVE',
            'Risk_Pct': round(max(0.0050, min(0.0100, float(cand.get('risk_pct', 0.0070) or 0.0070) if math.isfinite(float(cand.get('risk_pct', 0.0070) or 0.0070)) else 0.0070)), 4),
            'Peak_Option_INR': opt_entry,
            'Delta': round(float(opt.get('delta', 0.675) or 0.675), 3),
            'Theta_Per_Day': round(float(opt.get('theta_per_day', 0.0) or 0.0), 3),
            'DTE_At_Entry': int(opt.get('dte', 10) or 10),
            'Setup_Mode': str(cand.get('setup_mode', '')),
            'Total_Score': round(float(cand.get('score', 0.0) or 0.0), 2),
            'P1_Cash_Vol': round(float(_ps_map.get('p1_volume', 0.0) or 0.0), 2),
            'P2_Spurt_Or_Delta': round(float(_ps_map.get('p2_delta', 0.0) or 0.0), 2),
            'P3_Profile': round(float(_ps_map.get('p3_profile', 0.0) or 0.0), 2),
            'P4_Derivatives': round(float(_ps_map.get('p4_oi', 0.0) or 0.0), 2),
            'OI_Score': round(float(opt.get('oi_score', 0.0) or 0.0), 2),
            'OI_Reason': str(opt.get('oi_reason', '')),
            'Unwind_Ratio': round(float(opt.get('unwind_ratio', 0.0) or 0.0), 4),
            'Sup_Write_Ratio': round(float(opt.get('sup_write_ratio', 0.0) or 0.0), 4),
            'Vol_OI_Ratio': round(float(opt.get('vol_oi_ratio', 0.0) or 0.0), 3),
            'Recent_Vol_Ratio': round(float(opt.get('recent_vol_ratio', 0.0) or 0.0), 2),
            'Gamma_Panic_Squeeze': _sqz_flag,
            'Fut_State': str(opt.get('fut_state', 'UNAVAILABLE')),
            'Fut_OI_Chg_Pct': round(float(opt.get('fut_oi_chg_ratio', 0.0) or 0.0) * 100.0, 2),
            'Fut_Score': round(float(opt.get('fut_score', 0.0) or 0.0), 2),
            'Spurt_OI_Pct': round(float(_sp_map.get('avg_in_oi_pct', 0.0) or 0.0), 2),
            'Cash_RVOL': round(float(cand.get('open_15m_rvol', cand.get('rvol', 0.0)) or 0.0), 2),
        }

        _ok_cnt = 0
        for fpath in [csv_path, daily_xl, monthly_xl]:
            try:
                if fpath.endswith('.csv'):
                    df_old = pd.read_csv(fpath) if os.path.exists(fpath) else pd.DataFrame()
                    if 'Trade_ID' in df_old.columns and trade_uid in set(df_old['Trade_ID'].dropna().astype(str)):
                        _ok_cnt += 1
                        continue
                    df_new = pd.concat([df_old, pd.DataFrame([row_dict])], ignore_index=True)
                    _atomic_write_csv(df_new, fpath)
                    _ok_cnt += 1
                elif fpath.endswith('.xlsx'):
                    df_old = pd.read_excel(fpath) if os.path.exists(fpath) else pd.DataFrame()
                    if 'Trade_ID' in df_old.columns and trade_uid in set(df_old['Trade_ID'].dropna().astype(str)):
                        _ok_cnt += 1
                        continue
                    df_new = pd.concat([df_old, pd.DataFrame([row_dict])], ignore_index=True)
                    _atomic_write_excel(df_new, fpath)
                    _ok_cnt += 1
            except Exception as _fe:
                print(f"[EXCEL JOURNAL ERROR] ({os.path.basename(fpath)}): {_fe}")
        print(f"[EXCEL JOURNAL]: Recorded {contract} across {_ok_cnt}/3 ledger files.")

    @staticmethod
    def _sync_monthly_journal(df: pd.DataFrame, path: str) -> None:
        """Atomically updates today's rows in the monthly ledger by Trade_ID and keeps all older history without duplicating NaN/blank rows."""
        if not os.path.exists(path):
            _atomic_write_excel(df, path)
            return
        old = pd.read_excel(path)
        if 'Trade_ID' in old.columns and 'Trade_ID' in df.columns:
            new_ids = {s for s in df['Trade_ID'].dropna().astype(str).str.strip() if s and s.lower() != 'nan'}
            old_ids = old['Trade_ID'].astype(str).str.strip()
            keep_mask = old['Trade_ID'].isna() | (old_ids == '') | (old_ids.str.lower() == 'nan') | (~old_ids.isin(new_ids))
            _df_ids = df['Trade_ID'].astype(str).str.strip()
            df_valid_ids = df['Trade_ID'].notna() & (_df_ids != '') & (_df_ids.str.lower() != 'nan')
            df_to_append = df[df_valid_ids].drop_duplicates(subset=['Trade_ID'], keep='last')
            merged = pd.concat([old[keep_mask], df_to_append], ignore_index=True)
            _atomic_write_excel(merged, path)
        else:
            print("[MONTHLY EXCEL GUARD]: No Trade_ID column; monthly ledger left unchanged.")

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
            for txt_col in ['Exit_Time_IST', 'Holding_Time', 'Trade_Outcome', 'Status', 'Failure_Reason_And_Needed_Correction']:
                if txt_col in df.columns:
                    df[txt_col] = df[txt_col].astype(object)

            open_mask = df['Status'] == 'SIGNAL_GENERATED_OPEN'
            if not open_mask.any():
                return

            now_ist = get_ist_time()
            now_epoch = now_ist.timestamp()

            if 'Peak_Option_INR' not in df.columns:
                df['Peak_Option_INR'] = np.nan
            dirty_journal = False
            for idx in df[open_mask].index:
              try:
                row = df.loc[idx]
                sym = str(row['Stock_Index'])
                contract = str(row['Option_Contract'])
                _bp_num = pd.to_numeric(row.get('Buying_Price_INR', 0.0), errors='coerce')
                buy_p = float(_bp_num) if (pd.notna(_bp_num) and math.isfinite(float(_bp_num))) else 0.0
                if buy_p <= 0.0:
                    continue
                _sl_num = pd.to_numeric(row.get('Trailing_SL_INR', 0.0), errors='coerce')
                sl_p = float(_sl_num) if (pd.notna(_sl_num) and math.isfinite(float(_sl_num))) else 0.0
                _t1_num = pd.to_numeric(row.get('Target_1_INR', None), errors='coerce')
                _t2_num = pd.to_numeric(row.get('Target_Price_INR', None), errors='coerce')
                t1_p = float(_t1_num) if (pd.notna(_t1_num) and math.isfinite(float(_t1_num)) and float(_t1_num) > buy_p) else round(buy_p * 1.5, 2)
                t2_p = float(_t2_num) if (pd.notna(_t2_num) and math.isfinite(float(_t2_num)) and float(_t2_num) > t1_p) else max(round(buy_p * 2.0, 2), round(t1_p + (t1_p - buy_p), 2))
                _ep_num = pd.to_numeric(row.get('Signal_Timestamp_Epoch', None), errors='coerce')
                if pd.notna(_ep_num) and math.isfinite(float(_ep_num)) and float(_ep_num) > 0.0:
                    sig_epoch = float(_ep_num)
                else:
                    # Parse Date + Signal_Time_IST fallback before defaulting to now_epoch!
                    sig_epoch = now_epoch
                    _ds_ep = str(row.get('Date', '') or '').strip()
                    _ts_ep = str(row.get('Signal_Time_IST', '') or '').replace(' IST', '').strip()
                    if _ds_ep and _ts_ep:
                        for _df_ep in ('%d-%b-%Y', '%Y-%m-%d', '%d-%m-%Y'):
                            try:
                                _dt_ep = datetime.datetime.strptime(f"{_ds_ep} {_ts_ep}", f"{_df_ep} %I:%M:%S %p")
                                _dt_ep = _dt_ep.replace(tzinfo=datetime.timezone(datetime.timedelta(hours=5, minutes=30)))
                                sig_epoch = _dt_ep.timestamp()
                                break
                            except ValueError:
                                continue
                elapsed_mins = max(1, int((now_epoch - sig_epoch) / 60.0))
                entry_elapsed_mins = elapsed_mins
                # Fail-safe overnight leak guard: any open row from a prior calendar date is force-closed immediately!
                _is_stale_prior_day = False
                _row_date_s = str(row.get('Date', '') or '').strip()
                if _row_date_s:
                    for _dfmt in ('%d-%b-%Y', '%Y-%m-%d', '%d-%m-%Y'):
                        try:
                            if datetime.datetime.strptime(_row_date_s, _dfmt).date() < now_ist.date():
                                _is_stale_prior_day = True
                            break
                        except ValueError:
                            continue

                quote = self.data_feed.get_option_quote(sym, contract_identifier=contract)
                raw_bid = float(quote.get('bid', 0.0) or 0.0) if quote else 0.0
                quote_valid = bool(quote and raw_bid > 0.0 and quote.get('valid', True))

                # Fetch live spot price FIRST so invalid quote fallback shows true delta mark (ignore stale prior-day quotes!)
                asset_q = self.data_feed.get_live_asset_quote(sym)
                _aq_stale = bool(asset_q.get('is_stale_quote', False)) if isinstance(asset_q, dict) else False
                cur_spot = float(asset_q.get('live_spot', 0.0)) if (asset_q and not _aq_stale) else 0.0
                _se_num = pd.to_numeric(row.get('Spot_Entry', 0.0), errors='coerce')
                spot_entry = float(_se_num) if (pd.notna(_se_num) and math.isfinite(float(_se_num)) and float(_se_num) > 0.0) else 0.0
                _oa_raw = row.get('Option_Action', None)
                opt_action = '' if (pd.isna(_oa_raw) or str(_oa_raw).strip().lower() in ('', 'nan', 'none')) else str(_oa_raw).upper()
                if ('CALL' in opt_action) or ('CE' in opt_action):
                    is_call = True
                elif ('PUT' in opt_action) or ('PE' in opt_action):
                    is_call = False
                elif contract.upper().endswith('CE'):
                    is_call = True
                elif contract.upper().endswith('PE'):
                    is_call = False
                else:
                    print(f"[OPEN TRADE SKIP]: Ambiguous Option_Action/Contract for {sym} {contract}; skipping row.")
                    continue

                spot_pts_gain = 0.0
                spot_pct_gain = 0.0
                if spot_entry > 0 and cur_spot > 0:
                    spot_pts_gain = (cur_spot - spot_entry) if is_call else (spot_entry - cur_spot)
                    spot_pct_gain = spot_pts_gain / spot_entry

                _row_delta_num = pd.to_numeric(row.get('Delta', None), errors='coerce')
                row_delta = float(_row_delta_num) if (pd.notna(_row_delta_num) and 0.50 <= float(_row_delta_num) <= 0.85) else 0.675
                _row_theta_num = pd.to_numeric(row.get('Theta_Per_Day', None), errors='coerce')
                _row_dte_num = pd.to_numeric(row.get('DTE_At_Entry', None), errors='coerce')
                _row_dte = float(_row_dte_num) if (pd.notna(_row_dte_num) and float(_row_dte_num) > 0.0) else 10.0
                _is_idx_mark = sym in INDEX_NAMES
                _est_theta_day = float(_row_theta_num) if (pd.notna(_row_theta_num) and float(_row_theta_num) > 0.0) else (
                    buy_p * min(0.35 if _is_idx_mark else 0.18, (0.08 if _is_idx_mark else 0.035) * math.sqrt(20.0 / max(2.0, _row_dte)))
                )
                _est_theta_elapsed = (_est_theta_day / 375.0) * float(max(0, elapsed_mins))
                # Prefer fresh live_bid -> theta-adjusted spot_delta -> stale_ltp -> entry
                if quote_valid:
                    cur_bid = raw_bid
                    cur_bid_src = 'live_bid'
                elif spot_entry > 0.0 and cur_spot > 0.0:
                    cur_bid = max(0.05, round(buy_p + (spot_pts_gain * row_delta) - _est_theta_elapsed, 2))
                    cur_bid_src = 'spot_delta'
                elif quote and float(quote.get('ltp', 0.0) or 0.0) > 0.0:
                    cur_bid = float(quote.get('ltp'))
                    cur_bid_src = 'stale_ltp'
                else:
                    cur_bid = buy_p
                    cur_bid_src = 'missing_both'

                opt_pts_gain = cur_bid - buy_p
                opt_pct_gain = opt_pts_gain / max(1.0, buy_p)

                is_index_trade = sym in INDEX_NAMES
                _raw_isl_num = pd.to_numeric(row.get('Stop_Loss_INR', None), errors='coerce')
                if pd.notna(_raw_isl_num) and math.isfinite(float(_raw_isl_num)) and 0.0 < float(_raw_isl_num) < buy_p:
                    init_sl_p = float(_raw_isl_num)
                    risk_1r_opt = max(0.5, round(buy_p - init_sl_p, 2))
                elif sl_p > 0.0 and sl_p < buy_p:
                    init_sl_p = sl_p
                    risk_1r_opt = max(0.5, round(buy_p - init_sl_p, 2))
                else:
                    init_sl_p = max(0.5, round(buy_p - max(0.5, (t1_p - buy_p) / 2.0), 2))
                    risk_1r_opt = max(0.5, round((t1_p - buy_p) / 2.0, 2))
                if sl_p <= 0.0:
                    sl_p = init_sl_p
                idx_sl_pct = 0.0030 if sym == 'BANKNIFTY' else 0.0025
                _raw_rp = pd.to_numeric(row.get('Risk_Pct', None), errors='coerce')
                stk_sl_pct = max(0.0050, min(0.0100, float(_raw_rp))) if (pd.notna(_raw_rp) and math.isfinite(float(_raw_rp))) else 0.0070
                _raw_spot_1r_pct = idx_sl_pct if is_index_trade else stk_sl_pct
                _eff_opt_spot_pct = ((risk_1r_opt / row_delta) / spot_entry) if (spot_entry > 0.0 and row_delta > 0.0) else _raw_spot_1r_pct
                spot_1r_pct = min(_raw_spot_1r_pct, _eff_opt_spot_pct)

                was_be_armed_prior = (sl_p >= buy_p)
                was_profit_locked_prior = (sl_p >= round(buy_p + 0.50 * risk_1r_opt, 2))

                exit_reason = None
                exit_price = cur_bid
                now_m = now_ist.hour * 60 + now_ist.minute

                # Short-circuit stale prior-day trades BEFORE mutating Peak/SL or checking Day-2 T2/T1/SL/timeout!
                if _is_stale_prior_day:
                    exit_reason = 'STALE_PRIOR_DAY_FORCE_CLOSE'
                    if quote_valid and cur_bid > 0.0:
                        exit_price = cur_bid
                    elif cur_bid_src == 'spot_delta':
                        exit_price = cur_bid
                        exit_reason = 'STALE_PRIOR_DAY_FORCE_CLOSE (EST_DELTA_NO_BID_QUOTE)'
                    elif cur_bid_src == 'stale_ltp':
                        exit_price = cur_bid
                        exit_reason = 'STALE_PRIOR_DAY_FORCE_CLOSE (STALE_LTP_NO_BID_QUOTE)'
                    else:
                        exit_price = buy_p
                        exit_reason = 'STALE_PRIOR_DAY_FORCE_CLOSE (NO_QUOTE_NO_SPOT_EST_ENTRY)'
                else:
                    # Persist Peak_Option_INR high-water mark safely (coerce malformed CSV strings without aborting loop!)
                    _prev_peak_num = pd.to_numeric(row.get('Peak_Option_INR', buy_p), errors='coerce')
                    _prev_peak = float(_prev_peak_num) if (pd.notna(_prev_peak_num) and float(_prev_peak_num) > 0.0) else buy_p
                    peak_bid = max(_prev_peak, cur_bid) if quote_valid else _prev_peak
                    if peak_bid > _prev_peak:
                        df.at[idx, 'Peak_Option_INR'] = round(peak_bid, 2)
                        dirty_journal = True

                    # Unified High R:R 1R:2R:4R Milestones (unified +1.15R lock; wrap intermediate writes!)
                    t1_mult = 2.00
                    t1_lock_mult = 1.15
                    m2_hit = (spot_pct_gain >= t1_mult * spot_1r_pct) or ((peak_bid - buy_p) >= t1_mult * risk_1r_opt)

                    if m2_hit and quote_valid and (peak_bid < t1_p):
                        profit_sl = round(buy_p + t1_lock_mult * risk_1r_opt, 2)
                        if sl_p < profit_sl and cur_bid > round(profit_sl + 0.15 * risk_1r_opt, 2):
                            df.at[idx, 'Trailing_SL_INR'] = profit_sl
                            sl_p = profit_sl
                            dirty_journal = True
                            try:
                                _atomic_write_csv(df, csv_path)
                            except Exception as _twe:
                                print(f"[INTERMEDIATE CSV WRITE WARNING]: {_twe}")
                            print(f"[MILESTONE - {t1_mult:.2f}R T1 HIT (+{t1_lock_mult:.2f}R LOCK)]: {contract} +{spot_pct_gain*100:.2f}% spot. SL locked at Rs {profit_sl:.2f}!")

                    # End-of-Day Early Profit Lock: only lock at 15:10+ true EOD when >= +1.50R (never choke morning trend runners)
                    if now_m >= 910:
                        if quote_valid and (spot_pct_gain >= 1.50 * spot_1r_pct or opt_pts_gain >= 1.50 * risk_1r_opt):
                            slab_guard = round(buy_p + 0.50 * risk_1r_opt, 2)
                            if sl_p < slab_guard and cur_bid > round(buy_p + 0.75 * risk_1r_opt, 2):
                                df.at[idx, 'Trailing_SL_INR'] = slab_guard
                                sl_p = slab_guard
                                dirty_journal = True
                                try:
                                    _atomic_write_csv(df, csv_path)
                                except Exception as _twe:
                                    print(f"[INTERMEDIATE CSV WRITE WARNING]: {_twe}")
                                print(f"[EOD EARLY PROFIT LOCK]: {contract} +{spot_pct_gain*100:.2f}% spot. SL locked at Rs {slab_guard:.2f}!")

                    # Auto slab-expiry guard: morning >= 11:15 IST (675), afternoon >= 14:15 IST (855), hard EOD >= 15:15 IST (915)
                    sig_ist_dt = datetime.datetime.fromtimestamp(sig_epoch, tz=datetime.timezone.utc).astimezone(
                        datetime.timezone(datetime.timedelta(hours=5, minutes=30))
                    )
                    sig_m = sig_ist_dt.hour * 60 + sig_ist_dt.minute
                    _is_slab_expired = (
                        ((570 <= sig_m <= 675) and (now_m >= 675))
                        or ((795 <= sig_m <= 855) and (now_m >= 855))
                        or (now_m >= 915)
                    )

                    is_spot_sl_hit = (
                        (spot_entry > 0 and cur_spot > 0) and
                        (spot_pct_gain <= -spot_1r_pct)
                    )
                    _is_trailed_outage_hit = (
                        (not quote_valid)
                        and (cur_bid_src == 'spot_delta')
                        and (sl_p >= buy_p)
                        and (cur_bid <= sl_p)
                    )

                    # 1. Target 2 Hit (4R Jackpot) — record actual executable bid price!
                    if quote_valid and cur_bid >= t2_p:
                        exit_reason = 'TARGET_2_JACKPOT_HIT'
                        exit_price = cur_bid
                    # 2. Target 1 (2R) Hit -> Lock +1.15R until >=3R option peak cleared, then trail max(+2R, 65% peak gain) toward 4R
                    elif quote_valid and peak_bid >= t1_p:
                        prior_sl_p = sl_p
                        base_t1_sl = round(buy_p + 1.15 * risk_1r_opt, 2)
                        is_3r_cleared = (peak_bid >= round(buy_p + 3.00 * risk_1r_opt, 2))
                        prog_sl = max(round(buy_p + 2.00 * risk_1r_opt, 2), round(buy_p + 0.65 * (peak_bid - buy_p), 2)) if is_3r_cleared else base_t1_sl
                        new_sl = max(base_t1_sl, prog_sl)
                        if new_sl > sl_p and cur_bid > round(new_sl + 0.10 * risk_1r_opt, 2):
                            df.at[idx, 'Trailing_SL_INR'] = new_sl
                            sl_p = new_sl
                            dirty_journal = True
                            try:
                                _atomic_write_csv(df, csv_path)
                            except Exception as _twe:
                                print(f"[INTERMEDIATE CSV WRITE WARNING]: {_twe}")
                            print(f"[TRAILING SL]: {contract} 2R T1 reached (peak Rs {peak_bid:.2f}). SL trailed to Rs {new_sl:.2f}")
                        if cur_bid <= max(prior_sl_p, new_sl):
                            exit_reason = 'T1_PROFIT_LOCKED_EXIT'
                            exit_price = cur_bid
                    # 3. Direct Real Option SL / Trailing Shield Hit (also defended via spot_delta during OC outages!)
                    elif (quote_valid and cur_bid <= sl_p) or _is_trailed_outage_hit:
                        if sl_p >= round(buy_p + 0.90 * risk_1r_opt, 2):
                            exit_reason = 'T1_PROFIT_LOCKED_EXIT'
                        elif sl_p >= round(buy_p + 0.50 * risk_1r_opt, 2):
                            exit_reason = 'PROFIT_LOCKED_SHIELD_EXIT'
                        elif sl_p >= buy_p:
                            exit_reason = 'BREAKEVEN_PROFIT_SHIELD_EXIT'
                        else:
                            exit_reason = 'STOP_LOSS_HIT'
                        if _is_trailed_outage_hit:
                            exit_reason = f'{exit_reason} (EST_DELTA_NO_BID_QUOTE)'
                            exit_price = cur_bid
                        else:
                            exit_price = min(sl_p, cur_bid) if cur_bid > 0.0 else sl_p
                    elif is_spot_sl_hit:
                        exit_reason = 'STOP_LOSS_HIT'
                        if quote_valid and cur_bid > 0.0:
                            exit_price = cur_bid
                        else:
                            exit_price = max(0.05, round(buy_p + (spot_pts_gain * row_delta) - _est_theta_elapsed, 2))
                            exit_reason = 'STOP_LOSS_HIT (EST_DELTA_NO_BID_QUOTE)'
                    # 3B. Option-Buyer Theta Defense: cut stagnant underwater stocks after 45+ mins (<+0.50R peak & opt_pts <= 0)
                    elif (not is_index_trade) and entry_elapsed_mins >= 45 and (not was_be_armed_prior) and (not was_profit_locked_prior) and (sl_p < buy_p):
                        _peak_under_half_r = ((peak_bid - buy_p) < (0.50 * risk_1r_opt))
                        if (cur_bid_src in ('live_bid', 'spot_delta')) and _peak_under_half_r and (opt_pts_gain <= 0.0):
                            exit_reason = 'TIMEOUT_NO_MOM_45M'
                            if quote_valid and cur_bid > 0.0:
                                exit_price = cur_bid
                            else:
                                exit_price = max(0.05, round(buy_p + (spot_pts_gain * row_delta) - _est_theta_elapsed, 2))
                                exit_reason = 'TIMEOUT_NO_MOM_45M (EST_DELTA_NO_BID_QUOTE)'
                    # 4. End-of-Slab / Morning Auto-Close / Hard EOD Clean Exit
                    if (not exit_reason) and (force_slab_close or _is_slab_expired):
                        _base_close_lbl = 'MORNING_SLAB_AUTO_CLOSE' if (_is_slab_expired and now_m < 855) else 'EOD_MARKET_CLOSE_SQUAREOFF'
                        exit_reason = _base_close_lbl
                        if quote_valid and cur_bid > 0.0:
                            exit_price = cur_bid
                        elif cur_bid_src == 'spot_delta':
                            exit_price = max(0.05, round(buy_p + (spot_pts_gain * row_delta) - _est_theta_elapsed, 2))
                            exit_reason = f'{_base_close_lbl} (EST_DELTA_NO_BID_QUOTE)'
                        elif cur_bid_src == 'stale_ltp':
                            exit_price = cur_bid
                            exit_reason = f'{_base_close_lbl} (STALE_LTP_NO_BID_QUOTE)'
                        else:
                            exit_price = cur_bid
                            exit_reason = f'{_base_close_lbl} (NO_QUOTE_NO_SPOT_EST_ENTRY)'

                if exit_reason:
                    _raw_qty = pd.to_numeric(row.get('Quantity', None), errors='coerce')
                    qty = int(float(_raw_qty)) if (pd.notna(_raw_qty) and float(_raw_qty) > 0) else int(get_symbol_lot_size(sym))
                    pts = round(exit_price - buy_p, 2)
                    gross = round(pts * qty, 2)
                    # Exact post-April 1, 2026 Budget India F&O statutory charges (0.15% sell STT + NSE txn + SEBI + stamp + GST + Rs 40 brok)
                    taxes = calc_fno_option_taxes(buy_p, exit_price, qty)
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
                    if 'Failure_Reason_And_Needed_Correction' in df.columns:
                        df.at[idx, 'Failure_Reason_And_Needed_Correction'] = exit_reason

                    # Persist CSV/Excel atomically BEFORE sending Telegram exit alert; recreate missing daily_xl!
                    _atomic_write_csv(df, csv_path)
                    _xl_all_ok = True
                    for xl in [daily_xl, monthly_xl]:
                        if xl == daily_xl or os.path.exists(xl):
                            try:
                                if xl == monthly_xl:
                                    self._sync_monthly_journal(df, xl)
                                else:
                                    _atomic_write_excel(df, xl)
                            except Exception as _xle:
                                _xl_all_ok = False
                                print(f"[EXCEL UPDATE WARNING] ({os.path.basename(xl)}): {_xle}")
                    dirty_journal = (not _xl_all_ok)

                    exit_trade_dict = {
                        'Strike_Contract': contract,
                        'Exit_Time': now_ist.strftime('%I:%M:%S %p IST'),
                        'Holding_Mins': f"{elapsed_mins}m",
                        'Spot_Move': f"{spot_pts_gain:+.2f} pts" if (spot_entry > 0 and cur_spot > 0) else "N/A",
                        'Option_Exit_Price': exit_price,
                        'Option_Move_Pts': f"{pts:+.2f} pts",
                        'Option_Move_Pct': f"{((exit_price - buy_p)/max(0.01, buy_p))*100:+.1f}%",
                        'Net_PnL': f"Rs {net:+,.2f}",
                        'Exit_Reason': exit_reason
                    }
                    try:
                        self.notifier.send_exit_alert(exit_trade_dict)
                    except Exception as _ne:
                        print(f"[EXIT ALERT NOTIFY ERROR]: {_ne}")
              except Exception as _row_e:
                print(f"[OPEN TRADE ROW ERROR] (idx={idx}): {_row_e}")
                continue

            if dirty_journal:
                _atomic_write_csv(df, csv_path)
                for xl in [daily_xl, monthly_xl]:
                    if os.path.exists(xl):
                        try:
                            if xl == monthly_xl:
                                self._sync_monthly_journal(df, xl)
                            else:
                                _atomic_write_excel(df, xl)
                        except Exception as _xle:
                            print(f"[EXCEL UPDATE WARNING] ({os.path.basename(xl)}): {_xle}")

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
            cur_sec0 = (ist_start.hour * 3600) + (ist_start.minute * 60) + ist_start.second
            pre_wait = max(0, (target_m * 60 - 30) - cur_sec0)
            if pre_wait > 0:
                print(f"[PRE-SLAB WARMUP]: Sleeping {pre_wait}s until T-30s so 45s/60s caches stay FRESH for {lbl_s}!")
                time.sleep(pre_wait)
            print(f"[PRE-SLAB WARMUP]: Active pre-warm for {lbl_s} IST (T-30s fresh cache!)...")
            try:
                fetch_bulk_nse_snapshot(force_refresh=True)
                if hasattr(self, 'get_nifty_market_regime'):
                    self.get_nifty_market_regime(force_refresh=True)
                all_cand = [
                    (item['symbol'] if isinstance(item, dict) else item)
                    for item in self.universe
                    if (item['symbol'] if isinstance(item, dict) else item) not in INDEX_NAMES
                    and not str(item['symbol'] if isinstance(item, dict) else item).startswith('NIFTY')
                    and not str(item['symbol'] if isinstance(item, dict) else item).endswith('FPI')
                ]
                if all_cand:
                    self.get_dynamic_top_liquid_stocks(all_cand, top_n=120)
            except Exception as e:
                print(f"[PRE-SLAB WARMUP WARNING]: {e}")
            ist_after = get_ist_time()
            cur_sec = (ist_after.hour * 3600) + (ist_after.minute * 60) + ist_after.second
            wait_s = max(0, (target_m * 60 + 15) - cur_sec)
            if wait_s > 0:
                print(f"[PRE-SLAB WARMUP]: Data pre-warmed. Sleeping {wait_s}s until {lbl_s}:15 IST...")
                time.sleep(wait_s)
            # Evict warmup NIFTY/BANKNIFTY/constituent frames so Cycle #1 reads finalized 09:27/13:12 bar!
            try:
                for _w_ix in ('NIFTY', 'BANKNIFTY'):
                    if hasattr(self.data_feed, '_intraday_cache'):
                        self.data_feed._intraday_cache.pop(_w_ix, None)
                        self.data_feed._intraday_ts.pop(_w_ix, None)
                    if hasattr(self.data_feed, '_const_cache'):
                        self.data_feed._const_cache.pop(_w_ix, None)
            except Exception:
                pass

        cycle = 1
        max_duration_seconds = 115 * 60
        start_ts = time.time()
        _step_secs = max(30, int(interval_seconds))

        try:
            while True:
                ist_now = get_ist_time()
                now_m = ist_now.hour * 60 + ist_now.minute
                is_m_slab = (570 <= now_m <= 675)
                is_a_slab = (795 <= now_m <= 855)

                if not (is_m_slab or is_a_slab):
                    print(f"\n[SLAB CONCLUDED]: Current time {ist_now.strftime('%I:%M:%S %p IST')} is outside active slabs.")
                    break

                if (time.time() - start_ts) > max_duration_seconds:
                    print(f"\n[SESSION TIMEOUT]: Max duration of {int(max_duration_seconds // 60)}m reached. Exiting cleanly.")
                    break

                cycle_start_ts = int(time.time())
                cycle_start_bucket = cycle_start_ts // _step_secs
                print(f"\n>>> [SLAB CYCLE #{cycle}] Active Scan & Position Management at {ist_now.strftime('%I:%M:%S %p IST')}...")
                try:
                    self.run_screener(ignore_window=False, send_heartbeat=True, cycle_num=cycle)
                except Exception as e:
                    print(f"[SLAB ERROR in Cycle #{cycle}]: {e}")

                cycle += 1
                cur_ts = int(time.time())
                cur_bucket = cur_ts // _step_secs
                rem_s = _step_secs - (cur_ts % _step_secs)
                if cur_bucket > cycle_start_bucket:
                    # Cycle crossed a bar boundary -> never skip a whole bar (protects single-bar I02 breakouts!)
                    sleep_s = max(0, 15 - (cur_ts % _step_secs))
                else:
                    sleep_s = rem_s + 15

                ist_next = get_ist_time() + datetime.timedelta(seconds=sleep_s)
                next_m = ist_next.hour * 60 + ist_next.minute
                if not ((570 <= next_m <= 675) or (795 <= next_m <= 855)):
                    print(f"\n[SLAB CONCLUDED]: Next cycle falls outside slab window. Completed {cycle - 1} cycles.")
                    break

                # Candle-Clock Sync Sleep with single mid-cycle position guard ONLY when live trades are open
                if sleep_s > 0:
                    print(f">>> Synchronizing to next candle close: Sleeping {sleep_s}s...")
                    csv_chk = os.path.join(CURRENT_DIR, 'Live_Paper_Trading_Journal.csv')
                    has_open = False
                    try:
                        if os.path.exists(csv_chk):
                            j_df = pd.read_csv(csv_chk)
                            has_open = ('Status' in j_df.columns and not j_df[j_df['Status'] == 'SIGNAL_GENERATED_OPEN'].empty)
                    except Exception:
                        has_open = False
                    if has_open and sleep_s >= 60:
                        half_s = int(sleep_s // 2)
                        time.sleep(half_s)
                        upd_t0 = time.time()
                        try:
                            self.update_open_paper_trades()
                        except Exception as me:
                            print(f"[MID-CYCLE MONITOR WARNING]: {me}")
                        upd_elapsed = max(0.0, time.time() - upd_t0)
                        time.sleep(max(1.0, (sleep_s - half_s) - upd_elapsed))
                    else:
                        time.sleep(sleep_s)
                else:
                    print(f">>> [ZERO-SKIP SYNC]: Cycle crossed bar boundary cleanly (rem_s={rem_s}s); running next bar immediately!")
        finally:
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
        api_url = "https://api.github.com/repos/manojmukati/alpha-option-buyer/actions/workflows/alpha_trading_cron.yml/runs?status=in_progress"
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
        else:
            print(f"[CONCURRENCY GUARD WARNING]: GitHub API HTTP {resp.status_code} (GITHUB_TOKEN set={bool(gh_token)}). Proceeding fail-open; add GITHUB_TOKEN env in workflow for strict lock.")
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
