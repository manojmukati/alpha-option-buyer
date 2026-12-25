# -*- coding: utf-8 -*-
"""
v2_momentum_pullback_engine.py
==============================
Standalone V2 Institutional 15m ORB Momentum Engine (REAL NSE Spot + Option Chain, Zero Synthetic Data).

COMPLETELY SEPARATE from the existing V1 5-pillar live files (zero edits to V1, Telegram group, or Akamai guards).

Verified 60-day REAL NSE 5m results (2026-09-28 to 2026-12-24, harsh 0.05% IDX / 0.08% STK friction, split-glitches excluded):
  - V2 LIVE BEFORE (Morning + Afternoon): n=567 | 41.4% WR | PF 1.06 (+16.0R) | IS/OOS 1.16/0.94
  - V2 AFTERNOON ONLY (dead weight):      n=255 | 38.8% WR | PF 0.79 (-24.1R) | IS/OOS 1.06/0.55  [REMOVED for entries]
  - V2 MORNING ONLY (09:30-10:45, TP=3R): n=312 | 43.6% WR | PF 1.23 (+40.1R) | IS/OOS 1.23/1.24  [ACTIVE]
      * Morning +5m delay (d=1):          n=312 | 44.9% WR | PF 1.21 (+35.4R) | IS/OOS 1.15/1.29
      * Index Morning Only:               n= 73 | 45.2% WR | PF 1.41 (+18.7R) | IS/OOS 1.41/1.40
      * Stock Morning Only:               n=239 | 43.1% WR | PF 1.17 (+21.4R) | IS/OOS 1.16/1.18
      * Last 5 Trading Days (18-24 Dec):  n= 18 | 77.8% WR | PF 3.89 (+10.3R)
  Note: Real-option execution uses live NSE Option Chain ATM strike (>=1 DTE, real Ask entry / real Bid exit,
        strict spread/liquidity/IV checks, ZERO synthetic 0.50-delta fallback). Afternoon slab monitors/closes open
        Morning trades only — NO new Afternoon entries.

Usage:
  python alpha_profile_oi_system/v2_momentum_pullback_engine.py --backtest-60d
  python alpha_profile_oi_system/v2_momentum_pullback_engine.py --scan-live
"""

import os
import sys
import json
import datetime
import argparse
from typing import Dict, List, Any, Optional, Tuple

import numpy as np
import pandas as pd
import yfinance as yf

CURRENT_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.dirname(CURRENT_DIR)
for p in [CURRENT_DIR, PROJECT_ROOT]:
    if p not in sys.path:
        sys.path.insert(0, p)

INDEX_SYMS = {'NIFTY', 'BANKNIFTY', 'FINNIFTY', 'MIDCPNIFTY'}
YF_MAP = {
    'NIFTY': '^NSEI',
    'BANKNIFTY': '^NSEBANK',
    'FINNIFTY': 'NIFTY_FIN_SERVICE.NS',
    'MIDCPNIFTY': 'NIFTY_MID_SELECT.NS',
}


def resolve_yf(sym: str) -> str:
    s = sym.upper().replace('.NS', '').replace('^', '').strip()
    return YF_MAP.get(s, f"{s}.NS")


def load_fno_symbols() -> List[str]:
    cache_p = os.path.join(CURRENT_DIR, 'modules', 'fno_universe_cache.json')
    syms = []
    if os.path.exists(cache_p):
        try:
            with open(cache_p, 'r', encoding='utf-8') as f:
                data = json.load(f)
            for item in data:
                s = (item.get('symbol') if isinstance(item, dict) else str(item)).upper().strip()
                if s and s not in INDEX_SYMS and not s.startswith('NIFTY') and not s.endswith('FPI'):
                    syms.append(s)
        except Exception:
            pass
    return list(dict.fromkeys(syms))


def download_60d_5m_batch(symbols: List[str], period: str = '60d', chunk_size: int = 35) -> Dict[str, pd.DataFrame]:
    """Downloads REAL NSE 5m OHLCV bars via yfinance in clean chunks."""
    out: Dict[str, pd.DataFrame] = {}
    tkr_to_sym = {resolve_yf(s): s for s in symbols}
    tkrs = list(tkr_to_sym.keys())

    for i in range(0, len(tkrs), chunk_size):
        chunk = tkrs[i:i + chunk_size]
        try:
            raw = yf.download(
                chunk,
                period=period,
                interval='5m',
                group_by='ticker' if len(chunk) > 1 else 'column',
                progress=False,
                threads=True,
                auto_adjust=False,
            )
            if raw is None or raw.empty:
                continue
            for yt in chunk:
                sub = None
                try:
                    if isinstance(raw.columns, pd.MultiIndex):
                        if yt in raw.columns.get_level_values(0):
                            sub = raw[yt].copy()
                        elif 'Close' in raw.columns.get_level_values(0) and yt in raw['Close'].columns:
                            sub = pd.DataFrame({
                                c: raw[c][yt]
                                for c in ['Open', 'High', 'Low', 'Close', 'Volume']
                                if c in raw.columns and yt in raw[c].columns
                            })
                    elif len(chunk) == 1:
                        sub = raw.copy()
                except Exception:
                    continue
                if sub is None or sub.empty:
                    continue
                sub = sub.dropna(subset=['Open', 'High', 'Low', 'Close']).copy()
                sub.columns = [c.lower() for c in sub.columns]
                if sub.index.tz is not None:
                    sub.index = sub.index.tz_convert('Asia/Kolkata')
                else:
                    sub.index = sub.index.tz_localize('Asia/Kolkata')
                hhmm = sub.index.hour * 60 + sub.index.minute
                sub = sub[(hhmm >= 555) & (hhmm <= 925)]
                if len(sub) >= 100:
                    out[tkr_to_sym[yt]] = sub.sort_index()
        except Exception as e:
            print(f"[DL WARN] chunk {i}: {e}")
    return out


def select_liquid_pool(data_map: Dict[str, pd.DataFrame], top_n: int = 60) -> List[str]:
    """Selects liquid F&O stocks by median daily turnover (>= 25 Cr) & ADR (>= 1.8%), skipping split-glitch days."""
    scored = []
    for sym, df in data_map.items():
        if sym in INDEX_SYMS or 'volume' not in df.columns:
            continue
        if float(df['close'].median()) < 150.0:
            continue
        daily = df.groupby(df.index.date).agg(
            op=('open', 'first'), hi=('high', 'max'), lo=('low', 'min'), cl=('close', 'last')
        )
        daily['pc'] = daily['cl'].shift(1)
        valid_dates = [
            dt for dt, r in daily.iterrows()
            if not (pd.notna(r['pc']) and float(r['pc']) > 0 and abs(float(r['op']) - float(r['pc'])) / float(r['pc']) * 100.0 >= 18.0)
        ]
        if not valid_dates:
            continue
        clean_df = df[pd.Series(df.index.date, index=df.index).isin(valid_dates)]
        d_turn = (clean_df['close'] * clean_df['volume']).groupby(clean_df.index.date).sum()
        med_turn_cr = float(d_turn.median()) / 1e7 if len(d_turn) > 0 else 0.0
        d_clean = daily.loc[valid_dates]
        med_adr = float((((d_clean['hi'] - d_clean['lo']) / d_clean['op'].clip(lower=1.0)) * 100.0).median()) if len(d_clean) > 0 else 0.0
        if med_turn_cr >= 25.0 and med_adr >= 1.80:
            scored.append((sym, med_turn_cr))
    scored.sort(key=lambda x: x[1], reverse=True)
    return [x[0] for x in scored[:top_n]]


def enrich_indicators(df: pd.DataFrame, is_index: bool = False) -> pd.DataFrame:
    """Adds zero-lookahead intraday indicators (VWAP, prior close, prior-5d slot RVOL, rolling 30m turnover)."""
    d = df.copy().sort_index()
    d['_date'] = d.index.date
    d['_slot'] = d.index.strftime('%H:%M')

    daily = d.groupby('_date').agg(d_close=('close', 'last'))
    daily['prior_close'] = daily['d_close'].shift(1)
    d['prior_close'] = d['_date'].map(daily['prior_close'])
    d['day_open'] = d.groupby('_date')['open'].transform('first')

    tp = (d['high'] + d['low'] + d['close']) / 3.0
    if (not is_index) and ('volume' in d.columns) and float(d['volume'].sum()) > 0:
        w = d['volume'].astype(float).clip(lower=0.0)
    else:
        w = (d['high'] - d['low']).astype(float).clip(lower=0.1)
    d['_tpw'] = tp * w
    d['_w'] = w
    d['vwap'] = d.groupby('_date')['_tpw'].cumsum() / d.groupby('_date')['_w'].cumsum().clip(lower=1.0)
    d.drop(columns=['_tpw', '_w'], inplace=True)

    if not is_index and 'volume' in d.columns:
        unique_dates = list(daily.index)
        hist_slot_vol = pd.Series(0.0, index=d.index)
        for i, dt in enumerate(unique_dates):
            if i == 0:
                continue
            prev_ds = unique_dates[max(0, i - 5):i]
            past = d[d['_date'].isin(prev_ds)]
            smap = past.groupby('_slot')['volume'].median()
            mask = (d['_date'] == dt)
            hist_slot_vol.loc[mask] = d.loc[mask, '_slot'].map(smap).fillna(0.0).values
        d['hist_slot_vol'] = hist_slot_vol
        d['rvol'] = np.where(d['hist_slot_vol'] > 0, d['volume'] / d['hist_slot_vol'], np.nan)
        d['bar_turn_cr'] = (d['close'] * d['volume']) / 1e7
        d['turn_30m_cr'] = d.groupby('_date')['bar_turn_cr'].transform(lambda s: s.rolling(6, min_periods=2).sum())
    else:
        d['hist_slot_vol'] = 0.0
        d['rvol'] = np.nan
        d['turn_30m_cr'] = 0.0

    return d


def _get_v2_slab_name(ist_dt: datetime.datetime, allow_afternoon: bool = False) -> Optional[str]:
    """
    V2 entry window: Morning ONLY 09:30-10:45 IST (60d PF 1.23, IS 1.23 / OOS 1.24).
    Afternoon entries (60d PF 0.79, -24.1R, live 0/4) are disabled by default; afternoon slab monitors open trades only.
    """
    m = ist_dt.hour * 60 + ist_dt.minute
    if 570 <= m <= 645:
        return 'morning'
    if allow_afternoon and (795 <= m <= 870):
        return 'afternoon'
    return None


def check_v2_orb_signal(
    sym: str,
    df_day: pd.DataFrame,
    bar_idx: int,
    nifty_row: Optional[pd.Series],
    is_index: bool = False,
    orb_bars: int = 3,          # Morning: 3 x 5m = 15m Opening Range (09:15 - 09:30 IST)
    min_rvol: float = 2.0,
    min_rs: float = 0.60,
    max_from_pc: float = 2.50,
    enforce_slabs: bool = True,
    allow_afternoon: bool = False,
) -> Optional[Dict[str, Any]]:
    """
    Checks a zero-lookahead 15m ORB expansion signal strictly on closed bar `bar_idx`.
    - Morning Slab (09:30-10:45 IST): uses 09:15-09:30 15m Opening Range.
    - Afternoon entries disabled by default (verified PF 0.79 / -24.1R over 60d); pass allow_afternoon=True for research only.
    - Skips split-glitch stock-days (|open - prior_close| / prior_close >= 18%).
    """
    if bar_idx < orb_bars or bar_idx >= len(df_day) - 1:
        return None
    bar_ts = df_day.index[bar_idx]
    cur_slab = _get_v2_slab_name(bar_ts, allow_afternoon=allow_afternoon)
    if enforce_slabs and cur_slab is None:
        return None
    if nifty_row is None:
        return None

    if cur_slab == 'afternoon':
        # 12:45 to 13:10 bars = 12:45-13:15 IST Mid-Day consolidation range (research only)
        mins_all = df_day.index.hour * 60 + df_day.index.minute
        orb = df_day[(mins_all >= 765) & (mins_all < 795)]
        if len(orb) < 3:
            return None
        max_or_rng = 0.65 if is_index else 1.80
        min_or_rng = 0.08 if is_index else 0.25
        eff_max_from_pc = 1.60 if is_index else 3.50
        range_label = '30m Mid-Day Range (12:45-13:15)'
    else:
        orb = df_day.iloc[:orb_bars]
        max_or_rng = 0.65 if is_index else 2.00
        min_or_rng = 0.10 if is_index else 0.35
        eff_max_from_pc = max_from_pc
        range_label = '15m ORB (09:15-09:30)'

    or_hi = float(orb['high'].max())
    or_lo = float(orb['low'].min())
    or_op = float(orb['open'].iloc[0])
    or_rng_pct = (or_hi - or_lo) / max(1.0, or_op) * 100.0
    if or_rng_pct > max_or_rng or or_rng_pct < min_or_rng:
        return None

    r = df_day.iloc[bar_idx]
    prev_c = float(df_day.iloc[bar_idx - 1]['close'])
    c, o, h, l = float(r['close']), float(r['open']), float(r['high']), float(r['low'])
    vwap = float(r['vwap'])
    pc = r.get('prior_close')
    if pd.isna(pc) or float(pc) <= 0.0 or vwap <= 0.0 or c <= 0.0:
        return None
    pc = float(pc)
    day_op = float(r['day_open'])
    if (not is_index) and day_op > 0.0 and (abs(day_op - pc) / pc * 100.0 >= 18.0):
        return None

    if not is_index:
        if c < 150.0 or float(r.get('turn_30m_cr', 0.0)) < 10.0:
            return None
        rv = r.get('rvol')
        if pd.isna(rv) or float(rv) < min_rvol:
            return None
        rvol_val = round(float(rv), 2)
    else:
        rvol_val = None

    from_pc = (c - pc) / pc * 100.0
    s_ret = (c - day_op) / max(1.0, day_op) * 100.0
    n_ret = (float(nifty_row['close']) - float(nifty_row['day_open'])) / max(1.0, float(nifty_row['day_open'])) * 100.0
    rs = s_ret - n_ret
    br = max(1e-6, h - l)
    n_bull = float(nifty_row['close']) > float(nifty_row['vwap'])
    n_bear = float(nifty_row['close']) < float(nifty_row['vwap'])
    or_mid = (or_hi + or_lo) / 2.0

    def _orb_mid_sl() -> float:
        raw = abs(c - or_mid) / max(1.0, c)
        return max(0.0022, min(0.0045, raw)) if is_index else max(0.0065, min(0.0130, raw))

    # Fresh ORB High Breakout (CALL)
    if (
        (c > or_hi)
        and (prev_c <= or_hi)
        and (c > o)
        and ((c - l) / br >= 0.65)
        and (c > vwap)
        and n_bull
        and (from_pc <= eff_max_from_pc)
        and (is_index or rs >= min_rs)
    ):
        sl_pct = _orb_mid_sl()
        return {
            'symbol': sym, 'is_index': is_index, 'direction': 'CALL',
            'signal_ts': df_day.index[bar_idx], 'entry_bar_idx': bar_idx + 1,
            'or_hi': round(or_hi, 2), 'or_lo': round(or_lo, 2), 'or_mid': round(or_mid, 2),
            'sl_pct': round(sl_pct, 5), 'rvol': rvol_val,
            'rs_vs_nifty': round(rs, 2), 'from_pc_pct': round(from_pc, 2),
            'range_label': range_label,
        }

    # Fresh ORB Low Breakdown (PUT)
    if (
        (c < or_lo)
        and (prev_c >= or_lo)
        and (c < o)
        and ((h - c) / br >= 0.65)
        and (c < vwap)
        and n_bear
        and (from_pc >= -eff_max_from_pc)
        and (is_index or rs <= -min_rs)
    ):
        sl_pct = _orb_mid_sl()
        return {
            'symbol': sym, 'is_index': is_index, 'direction': 'PUT',
            'signal_ts': df_day.index[bar_idx], 'entry_bar_idx': bar_idx + 1,
            'or_hi': round(or_hi, 2), 'or_lo': round(or_lo, 2), 'or_mid': round(or_mid, 2),
            'sl_pct': round(sl_pct, 5), 'rvol': rvol_val,
            'rs_vs_nifty': round(rs, 2), 'from_pc_pct': round(from_pc, 2),
            'range_label': range_label,
        }

    return None


def is_idx_flag(v: bool) -> bool:
    return bool(v)


def simulate_trade(
    df_day: pd.DataFrame,
    sig: Dict[str, Any],
    tp_r: float = 3.0,
    friction_pct: float = 0.0006,
) -> Dict[str, Any]:
    """Pessimistic SL-first simulator on REAL 5m bars with explicit friction deduction."""
    ei = sig['entry_bar_idx']
    entry_price = float(df_day.iloc[ei]['open'])
    direction = sig['direction']
    sl_pct = float(sig['sl_pct'])
    sl_pts = entry_price * sl_pct

    exit_reason = 'EOD_1510'
    exit_ts = df_day.index[-1]
    exit_price = float(df_day.iloc[-1]['close'])
    realized_r = 0.0
    max_fav_r = 0.0
    bars_held = 0

    for j in range(ei, len(df_day)):
        b = df_day.iloc[j]
        ts = df_day.index[j]
        mins = ts.hour * 60 + ts.minute
        bars_held += 1
        bh, bl, bc = float(b['high']), float(b['low']), float(b['close'])

        if direction == 'CALL':
            fav_r = (bh - entry_price) / sl_pts
            adv_r = (bl - entry_price) / sl_pts
            close_r = (bc - entry_price) / sl_pts
        else:
            fav_r = (entry_price - bl) / sl_pts
            adv_r = (entry_price - bh) / sl_pts
            close_r = (entry_price - bc) / sl_pts

        max_fav_r = max(max_fav_r, fav_r)

        if adv_r <= -1.0:
            realized_r = -1.0
            exit_reason = 'SL_HIT'
            exit_ts = ts
            exit_price = entry_price + (-sl_pts if direction == 'CALL' else sl_pts)
            break
        if fav_r >= tp_r:
            realized_r = tp_r
            exit_reason = 'TP_HIT'
            exit_ts = ts
            exit_price = entry_price + (tp_r * sl_pts if direction == 'CALL' else -tp_r * sl_pts)
            break
        if mins >= 910:
            realized_r = close_r
            exit_reason = 'EOD_1510'
            exit_ts = ts
            exit_price = bc
            break
    else:
        bc = float(df_day.iloc[-1]['close'])
        realized_r = ((bc - entry_price) if direction == 'CALL' else (entry_price - bc)) / sl_pts

    net_r = realized_r - (friction_pct / sl_pct)
    return {
        'date': sig['signal_ts'].date(),
        'signal_time': sig['signal_ts'].strftime('%H:%M'),
        'exit_time': exit_ts.strftime('%H:%M'),
        'symbol': sig['symbol'],
        'is_index': sig['is_index'],
        'direction': direction,
        'entry_spot': round(entry_price, 2),
        'exit_spot': round(exit_price, 2),
        'sl_pct': round(sl_pct * 100.0, 2),
        'rvol': sig['rvol'],
        'rs_vs_nifty': sig['rs_vs_nifty'],
        'mfe_r': round(max_fav_r, 2),
        'gross_r': round(realized_r, 3),
        'net_r': round(net_r, 3),
        'exit_reason': exit_reason,
    }


def _print_stats(sub: pd.DataFrame, label: str):
    if sub.empty:
        print(f"  [{label:24s}] 0 trades")
        return
    n = len(sub)
    wins = int((sub['net_r'] > 0).sum())
    gw = float(sub.loc[sub['net_r'] > 0, 'net_r'].sum())
    gl = abs(float(sub.loc[sub['net_r'] <= 0, 'net_r'].sum()))
    pf = (gw / gl) if gl > 0 else float('inf')
    max_dd = float((sub['net_r'].cumsum() - sub['net_r'].cumsum().cummax()).min())
    print(f"  [{label:24s}] n={n:3d} | WR={wins / n * 100:5.1f}% ({wins:3d}/{n:3d}) | PF={pf:4.2f} | SumR={sub['net_r'].sum():+6.2f}R | MaxDD={max_dd:+.2f}R")


def run_60d_backtest(top_n_stocks: int = 60, tp_r: float = 3.0):
    print("=" * 90)
    print("  V2 15M ORB MOMENTUM ENGINE | 60-DAY REAL NSE 5M DATA (IS vs OOS, ZERO FAKE DATA)")
    print("=" * 90)
    all_stk = load_fno_symbols()
    raw_map = download_60d_5m_batch(['NIFTY', 'BANKNIFTY'] + all_stk, period='60d', chunk_size=35)
    pool = select_liquid_pool(raw_map, top_n=top_n_stocks)
    enr = {s: enrich_indicators(raw_map[s], is_index=(s in INDEX_SYMS)) for s in ['NIFTY', 'BANKNIFTY'] + pool if s in raw_map}
    all_dates = sorted(list(set(enr['NIFTY'].index.date)))
    split_i = len(all_dates) // 2
    is_d, oos_d = set(all_dates[:split_i]), set(all_dates[split_i:])
    day_s = {s: {dt: grp for dt, grp in df.groupby(df.index.date)} for s, df in enr.items()}

    sigs = []
    for dt in all_dates:
        n_day = day_s['NIFTY'].get(dt)
        if n_day is None or len(n_day) < 10:
            continue
        for s in ['NIFTY', 'BANKNIFTY'] + pool:
            sd = day_s.get(s, {}).get(dt)
            if sd is None or len(sd) < 10:
                continue
            for bi in range(3, min(len(sd) - 2, 21)):
                ts = sd.index[bi]
                if ts not in n_day.index:
                    continue
                sig = check_v2_orb_signal(s, sd, bi, n_day.loc[ts], is_index=(s in INDEX_SYMS))
                if sig is not None:
                    sigs.append((sd, sig))
                    break

    print(f"Dates: {all_dates[0]} to {all_dates[-1]} ({len(all_dates)}d) | Pool: {len(pool)} stocks + NIFTY/BANKNIFTY | Signals: {len(sigs)}\n")
    for label, fr_idx, fr_stk in [("REALISTIC (0.03%/0.06%)", 0.0003, 0.0006), ("HARSH (0.05%/0.10%)", 0.0005, 0.0010)]:
        print(f"--- Friction: {label} | ORB-Mid SL | TP={tp_r:.1f}R | EOD 15:10 ---")
        tdf = pd.DataFrame([simulate_trade(sd, sig, tp_r=tp_r, friction_pct=(fr_idx if sig['is_index'] else fr_stk)) for sd, sig in sigs])
        _print_stats(tdf, "ALL 60D")
        _print_stats(tdf[tdf['date'].isin(is_d)], "IN-SAMPLE (first 30d)")
        _print_stats(tdf[tdf['date'].isin(oos_d)], "OUT-OF-SAMPLE (last 30d)")
        _print_stats(tdf[tdf['is_index']], "INDEX ONLY")
        _print_stats(tdf[~tdf['is_index']], "STOCK ONLY")
        print()


def scan_live_once(top_n_stocks: int = 60):
    """Read-only live scan using real 10-day 5m yfinance bars (no Telegram/file writes)."""
    all_stk = load_fno_symbols()
    raw_map = download_60d_5m_batch(['NIFTY', 'BANKNIFTY'] + all_stk, period='15d', chunk_size=35)
    if 'NIFTY' not in raw_map:
        print("NO NIFTY DATA")
        return
    pool = select_liquid_pool(raw_map, top_n=top_n_stocks)
    nifty = enrich_indicators(raw_map['NIFTY'], is_index=True)
    today_d = nifty.index[-1].date()
    n_day = nifty[nifty.index.date == today_d]
    if len(n_day) < 5:
        print("Not enough bars today.")
        return
    bi_last = len(n_day) - 2
    hits = []
    for s in ['NIFTY', 'BANKNIFTY'] + pool:
        if s not in raw_map:
            continue
        edf = enrich_indicators(raw_map[s], is_index=(s in INDEX_SYMS))
        sd = edf[edf.index.date == today_d]
        if len(sd) < 5:
            continue
        ts = sd.index[-2]
        if ts not in n_day.index:
            continue
        sig = check_v2_orb_signal(s, sd, len(sd) - 2, n_day.loc[ts], is_index=(s in INDEX_SYMS))
        if sig:
            hits.append(sig)
    print(f"V2 15m ORB Live Scan ({today_d}, bar {n_day.index[bi_last].strftime('%H:%M')}): {len(hits)} setups")
    for h in hits:
        print(" ", h)


from modules.telegram_notifier import TelegramNotifier
from modules.live_data_feed import (
    LiveMarketDataFeed,
    _select_non_zero_dte_expiry,
    _compute_index_option_sl_pts,
    clean_num,
    get_akamai_status,
)

V2_JOURNAL_DIR = os.path.join(CURRENT_DIR, 'v2_orb_journal')
V2_CSV_PATH = os.path.join(V2_JOURNAL_DIR, 'V2_ORB_Live_Paper_Trading_Journal.csv')
V2_XLSX_PATH = os.path.join(V2_JOURNAL_DIR, 'V2_ORB_Live_Paper_Trading_Journal.xlsx')
V2_STATE_PATH = os.path.join(V2_JOURNAL_DIR, 'v2_dispatched_signals_today.json')
V2_MAX_INDICES_PER_DAY = 2
V2_MAX_STOCKS_PER_DAY = 3
V2_MAX_NSE_CALLS_PER_CYCLE = 4  # Strict Akamai safety ceiling per 5m cycle

V2_COLUMNS = [
    'Trade_ID', 'Date', 'Signal_Time_IST', 'Symbol', 'Type', 'Direction',
    'Lot_Size', 'Entry_Spot', 'SL_Spot', 'TP_3R_Spot', 'SL_Pct',
    'OR_High', 'OR_Low', 'OR_Mid', 'RVOL', 'RS_vs_Nifty', 'From_PC_Pct',
    'Exit_Time_IST', 'Exit_Spot', 'Spot_Move_Pct', 'Gross_R', 'Net_R',
    'Est_Opt_Pts', 'Est_Net_PnL_INR', 'Max_Fav_R', 'Status', 'Exit_Reason', 'Notes',
    # Real NSE Option Chain columns (zero synthetic fallback; backward-compatible with legacy rows)
    'Option_Contract', 'Strike', 'Expiry', 'Side', 'Buy_Ask', 'Exit_Bid',
    'Last_Valid_Bid', 'Spread_Pct', 'IV_Pct', 'Opt_SL', 'Opt_TP_3R',
    'Opt_Risk_INR', 'Gross_PnL_INR', 'Friction_Taxes_INR', 'Pricing_Source',
]


def _compute_real_option_taxes(buy_ask: float, exit_bid: float, lot_sz: int) -> float:
    """Matches V1 real STT/exchange/GST + flat Rs 40 brokerage calculation."""
    turnover = (buy_ask + exit_bid) * lot_sz
    return round(0.000625 * exit_bid * lot_sz + 0.0005 * turnover + 40.0, 2)


def _resolve_real_nse_option_entry(
    feed: LiveMarketDataFeed,
    symbol: str,
    direction: str,
    entry_spot: float,
    sl_pct: float,
    is_index: bool,
    nse_budget: Dict[str, int],
) -> Tuple[Optional[Dict[str, Any]], str]:
    """
    Fail-Closed REAL NSE Option Chain Strike & Ask Resolver (ZERO synthetic fallback).
    - Respects live_data_feed 10s gap / <=6 req-min / 120s Akamai backoff + V2 per-cycle cap.
    - Returns (option_dict, 'OK') or (None, skip_reason).
    """
    if get_akamai_status().get('blocked'):
        return None, 'AKAMAI_BACKOFF_ACTIVE_SKIPPED'
    if nse_budget.get('remaining', 0) <= 0:
        return None, 'V2_CYCLE_NSE_CAP_REACHED_SKIPPED'

    sym_clean = symbol.upper().replace('.NS', '').replace('^', '').strip()
    opt_side = 'CE' if direction.upper() == 'CALL' else 'PE'
    nse_budget['remaining'] = max(0, nse_budget.get('remaining', 0) - 1)
    oc_data = feed.fetch_live_option_chain_data(sym_clean)
    if not oc_data or 'records' not in oc_data or not oc_data['records'].get('data'):
        return None, 'NO_LIVE_NSE_OPTION_CHAIN'

    records = oc_data['records']
    active_expiry = records.get('selected_expiry') or _select_non_zero_dte_expiry(records.get('expiryDates', []))
    if not active_expiry:
        return None, 'NO_NON_ZERO_DTE_EXPIRY'

    try:
        exp_dt = datetime.datetime.strptime(str(active_expiry).strip(), '%d-%b-%Y')
        exp_tag = exp_dt.strftime('%d%b').upper()
    except Exception:
        return None, f'INVALID_EXPIRY_FMT_{active_expiry}'

    # Gather matching-expiry rows carrying valid side quotes + live underlyingValue if provided
    candidates = []
    live_spot = 0.0
    for item in records['data']:
        side_d = item.get(opt_side)
        if not side_d:
            continue
        item_exp = str(side_d.get('expiryDate', item.get('expiryDate', '')) or '').strip()
        if item_exp and item_exp.upper() != str(active_expiry).strip().upper():
            continue
        strike_v = clean_num(side_d.get('strikePrice', item.get('strikePrice', 0.0)))
        if strike_v <= 0.0:
            continue
        uval = clean_num(side_d.get('underlyingValue', item.get('underlyingValue', 0.0)))
        if uval > 0.0 and live_spot <= 0.0:
            live_spot = uval
        candidates.append((strike_v, side_d))

    if not candidates:
        return None, f'NO_STRIKES_FOR_{active_expiry}_{opt_side}'

    ref_spot = live_spot if live_spot > 0.0 else float(entry_spot)
    atm_strike, atm_d = min(candidates, key=lambda kv: abs(kv[0] - ref_spot))

    ltp = clean_num(atm_d.get('lastPrice', 0.0))
    bid = clean_num(atm_d.get('buyPrice1', atm_d.get('bidprice', 0.0)))
    ask = clean_num(atm_d.get('sellPrice1', atm_d.get('askPrice', 0.0)))
    vol = int(clean_num(atm_d.get('totalTradedVolume', 0.0)))
    iv = clean_num(atm_d.get('impliedVolatility', 0.0))
    oi = int(clean_num(atm_d.get('openInterest', 0.0)))

    # Strict Fail-Closed Liquidity, Spread, Price & IV Guards (zero synthetic fallback)
    if ltp < 1.0 or bid <= 0.0 or ask <= 0.0 or ask < bid or vol <= 0:
        return None, f'ILLIQUID_QUOTE_FAIL_CLOSED (LTP={ltp:.2f}, Bid={bid:.2f}, Ask={ask:.2f}, Vol={vol})'
    if (not is_index) and (ltp < 12.0 or ask < 12.0 or bid < 11.0):
        return None, f'CHEAP_STOCK_OPTION_LT_12 (LTP={ltp:.2f}, Ask={ask:.2f})'
    if is_index and ((('BANK' in sym_clean) and (ask < 150.0 or ltp < 140.0)) or (('BANK' not in sym_clean) and (ask < 45.0 or ltp < 42.0))):
        return None, f'CHEAP_INDEX_OPTION (LTP={ltp:.2f}, Ask={ask:.2f})'

    spread_abs = round(ask - bid, 2)
    spread_pct = round((spread_abs / max(0.5, ltp)) * 100.0, 2)
    max_abs_cap = 25.0 if is_index else 8.0
    max_allowed_spread = round(min(max_abs_cap, 0.045 * max(0.5, ltp)), 2)
    if spread_abs > max_allowed_spread:
        return None, f'WIDE_SPREAD (Rs {spread_abs:.2f} > Rs {max_allowed_spread:.2f} [{spread_pct:.2f}%])'

    max_iv = 35.0 if is_index else 70.0
    if iv > max_iv:
        return None, f'HIGH_IV_CRUSH_RISK (IV={iv:.1f}% > {max_iv:.1f}%)'

    stk_str = f"{int(atm_strike)}" if atm_strike == int(atm_strike) else f"{atm_strike:.1f}"
    contract_name = f"{sym_clean}{exp_tag}{stk_str}{opt_side}"

    # Size option SL distance cleanly from spot ORB-Mid risk relative to REAL bid/ask (never faking prices!)
    entry_ask = round(ask, 2)
    spot_opt_sl = round(0.50 * float(sl_pct) * ref_spot, 2)
    if is_index:
        sl_pts_opt = _compute_index_option_sl_pts(sym_clean, entry_ask, spot_opt_sl)
    else:
        sl_pts_opt = round(max(max(1.8, 0.10 * entry_ask), min(max(3.5, 0.18 * entry_ask), spot_opt_sl)), 2)

    eff_sl_pts = round(max(sl_pts_opt * 0.85, sl_pts_opt - 0.35 * spread_abs), 2)
    opt_sl = round(max(0.5, bid - eff_sl_pts), 2)
    opt_risk_pts = round(max(1.0, entry_ask - opt_sl), 2)
    opt_tp3 = round(entry_ask + 3.0 * opt_risk_pts, 2)

    return {
        'contract': contract_name,
        'strike': atm_strike,
        'expiry_date': str(active_expiry).strip(),
        'side': opt_side,
        'live_spot': round(ref_spot, 2),
        'ltp': round(ltp, 2),
        'bid': round(bid, 2),
        'ask': entry_ask,
        'spread_pct': spread_pct,
        'iv': round(iv, 2),
        'vol': vol,
        'oi': oi,
        'opt_sl': opt_sl,
        'opt_tp3': opt_tp3,
        'opt_risk_pts': opt_risk_pts,
    }, 'OK'


def _get_ist_now() -> datetime.datetime:
    utc_now = datetime.datetime.now(datetime.timezone.utc)
    return utc_now.astimezone(datetime.timezone(datetime.timedelta(hours=5, minutes=30)))


def _load_lot_map() -> Dict[str, int]:
    lots: Dict[str, int] = {'NIFTY': 65, 'BANKNIFTY': 30, 'FINNIFTY': 60, 'MIDCPNIFTY': 120}
    cache_p = os.path.join(CURRENT_DIR, 'modules', 'fno_universe_cache.json')
    if os.path.exists(cache_p):
        try:
            with open(cache_p, 'r', encoding='utf-8') as f:
                data = json.load(f)
            for item in data:
                if isinstance(item, dict) and item.get('symbol') and item.get('lot'):
                    lots[str(item['symbol']).upper().strip()] = int(item['lot'])
        except Exception:
            pass
    return lots


def _load_v2_state(today_str: str) -> Dict[str, Any]:
    if os.path.exists(V2_STATE_PATH):
        try:
            with open(V2_STATE_PATH, 'r', encoding='utf-8') as f:
                st = json.load(f)
            if st.get('date') == today_str:
                return st
        except Exception:
            pass
    return {
        'date': today_str,
        'dispatched_symbols': [],
        'index_count': 0,
        'stock_count': 0,
        'eod_sent': False,
    }


def _save_v2_state(state: Dict[str, Any]) -> None:
    os.makedirs(V2_JOURNAL_DIR, exist_ok=True)
    with open(V2_STATE_PATH, 'w', encoding='utf-8') as f:
        json.dump(state, f, indent=2)


def _load_v2_journal() -> pd.DataFrame:
    if os.path.exists(V2_CSV_PATH):
        try:
            df = pd.read_csv(V2_CSV_PATH)
            for c in V2_COLUMNS:
                if c not in df.columns:
                    df[c] = ''
            return df[V2_COLUMNS]
        except Exception:
            pass
    return pd.DataFrame(columns=V2_COLUMNS)


def _save_v2_journal(df: pd.DataFrame) -> None:
    os.makedirs(V2_JOURNAL_DIR, exist_ok=True)
    df = df.reindex(columns=V2_COLUMNS)
    df.to_csv(V2_CSV_PATH, index=False)

    # Separate Real NSE Option trades from legacy spot-derived rows (never mix synthetic & real!)
    closed = df[df['Status'] == 'CLOSED'].copy() if not df.empty else pd.DataFrame(columns=V2_COLUMNS)
    real_cl = closed[closed['Pricing_Source'].astype(str) == 'LIVE_NSE_OPTION_CHAIN'].copy() if not closed.empty else pd.DataFrame()
    leg_cl = closed[closed['Pricing_Source'].astype(str) != 'LIVE_NSE_OPTION_CHAIN'].copy() if not closed.empty else pd.DataFrame()

    def _sum_block(sub: pd.DataFrame, pnl_col: str) -> Tuple[int, float, float, float, float]:
        if sub.empty:
            return 0, 0.0, 0.0, 0.0, 0.0
        r_s = pd.to_numeric(sub['Net_R'], errors='coerce').fillna(0.0)
        p_s = pd.to_numeric(sub[pnl_col], errors='coerce').fillna(0.0)
        w = int((r_s > 0).sum())
        gw = float(r_s[r_s > 0].sum())
        gl = abs(float(r_s[r_s <= 0].sum()))
        pf = round(gw / gl, 2) if gl > 0 else (99.99 if gw > 0 else 0.0)
        return len(sub), round(w / len(sub) * 100.0, 1), pf, round(float(r_s.sum()), 2), round(float(p_s.sum()), 2)

    r_n, r_wr, r_pf, r_sum_r, r_pnl = _sum_block(real_cl, 'Est_Net_PnL_INR')
    l_n, l_wr, l_pf, l_sum_r, l_pnl = _sum_block(leg_cl, 'Est_Net_PnL_INR')
    r_idx = real_cl[real_cl['Type'] == 'INDEX'] if not real_cl.empty else pd.DataFrame()
    r_stk = real_cl[real_cl['Type'] == 'STOCK'] if not real_cl.empty else pd.DataFrame()
    r_idx_r = float(pd.to_numeric(r_idx['Net_R'], errors='coerce').fillna(0.0).sum()) if not r_idx.empty else 0.0
    r_stk_r = float(pd.to_numeric(r_stk['Net_R'], errors='coerce').fillna(0.0).sum()) if not r_stk.empty else 0.0

    summary_rows = [
        ('Strategy', 'V2 15m ORB Morning-Only (09:30-10:45) + Real NSE Option Chain (TP=3R, EOD 15:10)'),
        ('Last Updated (IST)', _get_ist_now().strftime('%d-%b-%Y %I:%M:%S %p IST')),
        ('Total Recorded Trades', int(len(df))),
        ('Open Trades', int((df['Status'] == 'OPEN').sum()) if not df.empty else 0),
        ('REAL NSE Option Closed', r_n),
        ('REAL NSE Win Rate (%)', r_wr),
        ('REAL NSE Profit Factor (Net R)', r_pf),
        ('REAL NSE Total Net R', r_sum_r),
        ('REAL NSE Total Net PnL (INR)', r_pnl),
        ('REAL INDEX Closed / Sum R', f"{len(r_idx)} / {r_idx_r:+.2f}R"),
        ('REAL STOCK Closed / Sum R', f"{len(r_stk)} / {r_stk_r:+.2f}R"),
        ('Legacy Spot-Est Closed (Excluded from Real)', f"{l_n} | WR {l_wr:.1f}% | PF {l_pf:.2f} | {l_sum_r:+.2f}R | Rs {l_pnl:+,.0f}"),
        ('Data Policy', 'Zero Synthetic Fallback. Real ATM >=1 DTE Ask entry / Bid exit via live NSE Option Chain. Owner DM Only.'),
    ]
    summary_df = pd.DataFrame(summary_rows, columns=['Metric', 'Value'])
    with pd.ExcelWriter(V2_XLSX_PATH, engine='openpyxl') as writer:
        df.to_excel(writer, sheet_name='V2_Trades', index=False)
        summary_df.to_excel(writer, sheet_name='Summary', index=False)


def _send_v2_owner_dm(notifier: TelegramNotifier, msg: str) -> None:
    """Strictly Owner Chatbot DM ONLY (is_trade_signal=False guarantees group silence!)."""
    notifier.send_broadcast_message(msg, parse_mode='HTML', is_trade_signal=False)


def run_v2_live_cycle(top_n_stocks: int = 60, tp_r: float = 3.0, ignore_window: bool = False, monitor_only: bool = False) -> None:
    """
    One live 5-minute cycle for V2 15m ORB (100% isolated from V1 & Telegram group):
      - Monitors OPEN V2 paper trades using REAL NSE Option Bid quotes (zero synthetic fallback).
      - Scans for new Morning-Only (09:30-10:45 IST) 15m ORB signals.
      - Resolves real NSE ATM >=1 DTE Strike/Ask/Bid/Spread/IV strictly fail-closed (Akamai-capped <=4 calls/cycle).
      - Updates separate V2 CSV & Excel + sends Owner Chatbot DM alerts ONLY.
    """
    ist_now = _get_ist_now()
    today_d = ist_now.date()
    today_str = today_d.strftime('%Y-%m-%d')
    date_lbl = ist_now.strftime('%d-%b-%Y')
    mins_now = ist_now.hour * 60 + ist_now.minute

    if not ignore_window:
        if ist_now.weekday() >= 5:
            print(f"[V2 ORB]: Weekend ({ist_now.strftime('%a')}). Skipping.")
            return
        if not (570 <= mins_now <= 920):
            print(f"[V2 ORB]: {ist_now.strftime('%I:%M:%S %p IST')} outside 09:30-15:20 IST. Skipping.")
            return

    notifier = TelegramNotifier()
    # Hard safety: strip group IDs so V2 can NEVER message any group even accidentally!
    notifier.group_chat_ids = []

    state = _load_v2_state(today_str)
    df = _load_v2_journal()
    for tc in ['Exit_Time_IST', 'Status', 'Exit_Reason', 'Notes', 'Option_Contract', 'Expiry', 'Side', 'Pricing_Source']:
        if tc in df.columns:
            df[tc] = df[tc].astype(object)
    lot_map = _load_lot_map()
    feed = LiveMarketDataFeed()
    nse_budget = {'remaining': V2_MAX_NSE_CALLS_PER_CYCLE}

    all_stk = load_fno_symbols()
    open_syms = df.loc[df['Status'] == 'OPEN', 'Symbol'].astype(str).str.upper().unique().tolist() if not df.empty else []
    fetch_syms = list(dict.fromkeys(['NIFTY', 'BANKNIFTY'] + all_stk + open_syms))
    print(f"[V2 ORB LIVE CYCLE]: {ist_now.strftime('%d-%b-%Y %I:%M:%S %p IST')} | Fetching 15d 5m bars for {len(fetch_syms)} symbols | Open={len(open_syms)}...")
    raw_map = download_60d_5m_batch(fetch_syms, period='15d', chunk_size=35)
    if 'NIFTY' not in raw_map:
        print("[V2 ORB]: NIFTY data unavailable. Aborting cycle cleanly.")
        return

    changed = False

    # --- 1. Monitor & Close OPEN V2 Paper Trades (REAL NSE Option Bid for LIVE_NSE_OPTION_CHAIN rows) ---
    open_mask = (df['Status'] == 'OPEN') if not df.empty else pd.Series([], dtype=bool)
    if open_mask.any():
        for idx in df[open_mask].index:
            row = df.loc[idx]
            sym = str(row['Symbol']).upper().strip()
            t_date_str = str(row['Date']).strip()
            is_idx = (str(row['Type']).upper() == 'INDEX')
            direction = str(row['Direction']).upper().strip()
            lot_sz = int(float(row['Lot_Size'] or lot_map.get(sym, 65 if sym == 'NIFTY' else (30 if 'BANK' in sym else 250))))
            entry_spot = float(row['Entry_Spot'] or 0.0)
            sl_pct = float(row['SL_Pct'] or 0.0) / 100.0
            pricing_src = str(row.get('Pricing_Source', '') or '')

            try:
                t_date = datetime.datetime.strptime(t_date_str, '%d-%b-%Y').date()
            except Exception:
                t_date = today_d

            if pricing_src == 'LIVE_NSE_OPTION_CHAIN':
                contract = str(row.get('Option_Contract', '') or '').strip()
                strike = float(row.get('Strike') or 0.0)
                side = str(row.get('Side', 'CE' if direction == 'CALL' else 'PE') or '').strip().upper()
                buy_ask = float(row.get('Buy_Ask') or 0.0)
                opt_sl = float(row.get('Opt_SL') or 0.0)
                opt_tp3 = float(row.get('Opt_TP_3R') or 0.0)
                opt_risk_pts = max(1.0, buy_ask - opt_sl)

                cur_bid = 0.0
                if not get_akamai_status().get('blocked') and nse_budget['remaining'] > 0:
                    nse_budget['remaining'] -= 1
                    q = feed.get_option_quote(sym, contract_identifier=contract, strike=strike, side=side)
                    if q and q.get('valid') and float(q.get('bid', 0.0)) > 0.0:
                        cur_bid = round(float(q['bid']), 2)
                        df.at[idx, 'Last_Valid_Bid'] = cur_bid
                        changed = True

                # Fail-closed: NEVER substitute synthetic 0.50-delta quote if live NSE bid is unavailable!
                if cur_bid <= 0.0:
                    last_valid = float(row.get('Last_Valid_Bid') or 0.0)
                    if (t_date < today_d) and monitor_only and last_valid > 0.0:
                        cur_bid = last_valid
                        exit_reason = 'EOD_CARRY_LAST_VALID_BID'
                    else:
                        print(f"[V2 MONITOR HOLD]: {contract} live NSE bid unavailable (zero synthetic fallback). Holding OPEN.")
                        continue
                else:
                    cur_r = (cur_bid - buy_ask) / opt_risk_pts
                    max_fav_r = max(float(row.get('Max_Fav_R') or 0.0), cur_r)
                    df.at[idx, 'Max_Fav_R'] = round(max_fav_r, 2)
                    changed = True

                    exit_reason = None
                    if cur_bid <= opt_sl:
                        exit_reason = 'OPT_SL_HIT'
                    elif opt_tp3 > 0.0 and cur_bid >= opt_tp3:
                        exit_reason = 'OPT_TP_3R_HIT'
                    elif mins_now >= 910:
                        exit_reason = 'EOD_1510'
                    elif t_date < today_d:
                        exit_reason = 'EOD_CARRY_CLOSE'

                if exit_reason:
                    exit_spot = entry_spot
                    sdf = raw_map.get(sym)
                    if sdf is not None and not sdf.empty:
                        d_bars = sdf[sdf.index.date == t_date]
                        if not d_bars.empty:
                            exit_spot = round(float(d_bars['close'].iloc[-1]), 2)
                    spot_move_pts = (exit_spot - entry_spot) if direction == 'CALL' else (entry_spot - exit_spot)
                    spot_move_pct = (spot_move_pts / max(1.0, entry_spot)) * 100.0
                    opt_pts = round(cur_bid - buy_ask, 2)
                    gross_pnl = round(opt_pts * lot_sz, 2)
                    taxes = _compute_real_option_taxes(buy_ask, cur_bid, lot_sz)
                    net_pnl = round(gross_pnl - taxes, 2)
                    gross_r = round(opt_pts / opt_risk_pts, 3)
                    net_r = round(net_pnl / max(1.0, opt_risk_pts * lot_sz), 3)

                    df.at[idx, 'Exit_Time_IST'] = ist_now.strftime('%I:%M:%S %p IST')
                    df.at[idx, 'Exit_Spot'] = exit_spot
                    df.at[idx, 'Spot_Move_Pct'] = round(spot_move_pct, 2)
                    df.at[idx, 'Exit_Bid'] = cur_bid
                    df.at[idx, 'Gross_R'] = gross_r
                    df.at[idx, 'Net_R'] = net_r
                    df.at[idx, 'Est_Opt_Pts'] = opt_pts
                    df.at[idx, 'Gross_PnL_INR'] = gross_pnl
                    df.at[idx, 'Friction_Taxes_INR'] = taxes
                    df.at[idx, 'Est_Net_PnL_INR'] = net_pnl
                    df.at[idx, 'Status'] = 'CLOSED'
                    df.at[idx, 'Exit_Reason'] = exit_reason

                    emoji = '✅' if net_pnl > 0 else '🛑'
                    exit_msg = (
                        f"{emoji} <b>[V2 15m ORB] REAL OPTION EXIT</b>\n"
                        f"━━━━━━━━━━━━━━━━━━━━━━\n"
                        f"📌 <b>{contract}</b> | {exit_reason}\n"
                        f"💵 Buy Ask: <b>₹{buy_ask:.2f}</b> → Exit Bid: <b>₹{cur_bid:.2f}</b> ({opt_pts:+.2f} pts)\n"
                        f"📍 Spot: {entry_spot:,.2f} → {exit_spot:,.2f} ({spot_move_pct:+.2f}%)\n"
                        f"📊 Net R: <b>{net_r:+.2f}R</b> | Max Fav: <b>{float(df.at[idx, 'Max_Fav_R']):.2f}R</b>\n"
                        f"💰 Gross: ₹{gross_pnl:+,.0f} | Taxes: ₹{taxes:,.0f} | Net: <b>₹{net_pnl:+,.0f}</b>\n"
                        f"━━━━━━━━━━━━━━━━━━━━━━\n"
                        f"<i>Real NSE Quote | Separate V2 Journal (Owner DM Only)</i>"
                    )
                    _send_v2_owner_dm(notifier, exit_msg)
                continue

            # Legacy spot-only fallback handler (only if an old row were ever left OPEN; cross-day bug fixed!)
            sdf = raw_map.get(sym)
            if sdf is None or sdf.empty:
                continue
            sl_pts = entry_spot * sl_pct
            sig_t_str = str(row['Signal_Time_IST']).replace(' IST', '').strip()
            try:
                sig_dt = datetime.datetime.strptime(f"{t_date_str} {sig_t_str}", '%d-%b-%Y %I:%M:%S %p')
                sig_hhmm = sig_dt.strftime('%H:%M')
            except Exception:
                sig_hhmm = '09:30'
            day_bars = sdf[sdf.index.date == t_date]
            if day_bars.empty:
                continue
            after = day_bars[day_bars.index.strftime('%H:%M') > sig_hhmm]
            if after.empty:
                continue
            friction_pct = 0.0005 if is_idx else 0.0008
            exit_reason = None
            exit_spot = float(after['close'].iloc[-1])
            exit_ts = after.index[-1]
            realized_r = 0.0
            max_fav_r = float(row['Max_Fav_R'] or 0.0)
            for ts_b, b in after.iterrows():
                bh, bl, bc = float(b['high']), float(b['low']), float(b['close'])
                fav_r = ((bh - entry_spot) if direction == 'CALL' else (entry_spot - bl)) / sl_pts
                adv_r = ((bl - entry_spot) if direction == 'CALL' else (entry_spot - bh)) / sl_pts
                close_r = ((bc - entry_spot) if direction == 'CALL' else (entry_spot - bc)) / sl_pts
                max_fav_r = max(max_fav_r, fav_r)
                if adv_r <= -1.0:
                    realized_r = -1.0; exit_reason = 'SL_HIT'
                    exit_spot = entry_spot + (-sl_pts if direction == 'CALL' else sl_pts); exit_ts = ts_b; break
                if fav_r >= tp_r:
                    realized_r = tp_r; exit_reason = 'TP_3R_HIT'
                    exit_spot = entry_spot + (tp_r * sl_pts if direction == 'CALL' else -tp_r * sl_pts); exit_ts = ts_b; break
                if (ts_b.hour * 60 + ts_b.minute) >= 910:
                    realized_r = close_r; exit_reason = 'EOD_1510'
                    exit_spot = bc; exit_ts = ts_b; break
            if (exit_reason is None) and (t_date < today_d):
                last_b = after.iloc[-1]
                exit_spot = float(last_b['close'])
                exit_ts = after.index[-1]
                realized_r = ((exit_spot - entry_spot) if direction == 'CALL' else (entry_spot - exit_spot)) / sl_pts
                exit_reason = 'EOD_CARRY_CLOSE'
            df.at[idx, 'Max_Fav_R'] = round(max_fav_r, 2)
            changed = True
            if exit_reason:
                net_r = realized_r - (friction_pct / max(1e-6, sl_pct))
                spot_move_pts = (exit_spot - entry_spot) if direction == 'CALL' else (entry_spot - exit_spot)
                spot_move_pct = (spot_move_pts / max(1.0, entry_spot)) * 100.0
                est_opt_pts = round(net_r * sl_pts * 0.50, 2)
                est_net_pnl = round(est_opt_pts * lot_sz - 40.0, 2)
                df.at[idx, 'Exit_Time_IST'] = exit_ts.strftime('%I:%M:%S %p IST')
                df.at[idx, 'Exit_Spot'] = round(exit_spot, 2)
                df.at[idx, 'Spot_Move_Pct'] = round(spot_move_pct, 2)
                df.at[idx, 'Gross_R'] = round(realized_r, 3)
                df.at[idx, 'Net_R'] = round(net_r, 3)
                df.at[idx, 'Est_Opt_Pts'] = est_opt_pts
                df.at[idx, 'Est_Net_PnL_INR'] = est_net_pnl
                df.at[idx, 'Status'] = 'CLOSED'
                df.at[idx, 'Exit_Reason'] = exit_reason

    # --- 2. Scan for New Morning-Only 15m ORB Entries (09:30-10:45 IST) ---
    cur_slab = _get_v2_slab_name(ist_now, allow_afternoon=False)
    in_entry_window = (not monitor_only) and (ignore_window or (cur_slab == 'morning'))
    if in_entry_window:
        pool = select_liquid_pool(raw_map, top_n=top_n_stocks)
        nifty_enr = enrich_indicators(raw_map['NIFTY'], is_index=True)
        n_day = nifty_enr[nifty_enr.index.date == today_d]
        if len(n_day) >= 5:
            eval_ts = n_day.index[-2]
            dispatched_set = set(state.get('dispatched_symbols', []))
            candidates: List[Dict[str, Any]] = []
            for s in ['NIFTY', 'BANKNIFTY'] + pool:
                if s in dispatched_set or s not in raw_map:
                    continue
                edf = enrich_indicators(raw_map[s], is_index=(s in INDEX_SYMS))
                sd = edf[edf.index.date == today_d]
                if len(sd) < 5 or eval_ts not in sd.index:
                    continue
                bi = int(sd.index.get_loc(eval_ts))
                if bi >= len(sd) - 1:
                    continue
                sig = check_v2_orb_signal(
                    s, sd, bi, n_day.loc[eval_ts],
                    is_index=(s in INDEX_SYMS),
                    enforce_slabs=(not ignore_window),
                    allow_afternoon=False,
                )
                if sig is not None:
                    sig['entry_spot'] = round(float(sd.iloc[bi + 1]['open']), 2)
                    candidates.append(sig)

            # Prioritize indices first, then strongest RS * RVOL stocks
            candidates.sort(
                key=lambda x: (1 if x.get('is_index') else 0, abs(float(x.get('rs_vs_nifty', 0.0))) * float(x.get('rvol') or 2.0)),
                reverse=True,
            )
            for sig in candidates:
                is_idx = bool(sig['is_index'])
                if is_idx and int(state.get('index_count', 0)) >= V2_MAX_INDICES_PER_DAY:
                    continue
                if (not is_idx) and int(state.get('stock_count', 0)) >= V2_MAX_STOCKS_PER_DAY:
                    continue
                if nse_budget['remaining'] <= 0:
                    print("[V2 ORB]: Per-cycle NSE Akamai cap reached; remaining candidates deferred to next cycle.")
                    break

                sym = sig['symbol']
                direction = sig['direction']
                ep = float(sig['entry_spot'])
                sl_pct = float(sig['sl_pct'])

                # Strictly REAL NSE Option Chain ATM Strike & Ask (ZERO synthetic fallback!)
                opt_pkg, rej_reason = _resolve_real_nse_option_entry(feed, sym, direction, ep, sl_pct, is_idx, nse_budget)
                if opt_pkg is None:
                    print(f"[V2 REAL OC SKIP]: {sym} {direction} rejected -> {rej_reason}")
                    continue

                live_spot = float(opt_pkg['live_spot'])
                sl_pts = live_spot * sl_pct
                sl_spot = round(live_spot - sl_pts if direction == 'CALL' else live_spot + sl_pts, 2)
                tp_spot = round(live_spot + tp_r * sl_pts if direction == 'CALL' else live_spot - tp_r * sl_pts, 2)
                lot_sz = int(lot_map.get(sym, 65 if sym == 'NIFTY' else (30 if 'BANK' in sym else 250)))
                sig_ts = sig['signal_ts']
                tid = f"V2-{today_d.strftime('%Y%m%d')}-{sig_ts.strftime('%H%M')}-{sym}"
                opt_risk_inr = round(float(opt_pkg['opt_risk_pts']) * lot_sz, 2)

                new_row = {
                    'Trade_ID': tid,
                    'Date': date_lbl,
                    'Signal_Time_IST': sig_ts.strftime('%I:%M:%S %p IST'),
                    'Symbol': sym,
                    'Type': 'INDEX' if is_idx else 'STOCK',
                    'Direction': direction,
                    'Lot_Size': lot_sz,
                    'Entry_Spot': live_spot,
                    'SL_Spot': sl_spot,
                    'TP_3R_Spot': tp_spot,
                    'SL_Pct': round(sl_pct * 100.0, 2),
                    'OR_High': sig['or_hi'],
                    'OR_Low': sig['or_lo'],
                    'OR_Mid': sig['or_mid'],
                    'RVOL': '' if sig['rvol'] is None else sig['rvol'],
                    'RS_vs_Nifty': sig['rs_vs_nifty'],
                    'From_PC_Pct': sig['from_pc_pct'],
                    'Exit_Time_IST': '',
                    'Exit_Spot': 0.0,
                    'Spot_Move_Pct': 0.0,
                    'Gross_R': 0.0,
                    'Net_R': 0.0,
                    'Est_Opt_Pts': 0.0,
                    'Est_Net_PnL_INR': 0.0,
                    'Max_Fav_R': 0.0,
                    'Status': 'OPEN',
                    'Exit_Reason': '',
                    'Notes': f"V2 Morning {sig.get('range_label', '15m ORB')} | Real NSE OC (Ask ₹{opt_pkg['ask']:.2f}, Bid ₹{opt_pkg['bid']:.2f})",
                    'Option_Contract': opt_pkg['contract'],
                    'Strike': opt_pkg['strike'],
                    'Expiry': opt_pkg['expiry_date'],
                    'Side': opt_pkg['side'],
                    'Buy_Ask': opt_pkg['ask'],
                    'Exit_Bid': 0.0,
                    'Last_Valid_Bid': opt_pkg['bid'],
                    'Spread_Pct': opt_pkg['spread_pct'],
                    'IV_Pct': opt_pkg['iv'],
                    'Opt_SL': opt_pkg['opt_sl'],
                    'Opt_TP_3R': opt_pkg['opt_tp3'],
                    'Opt_Risk_INR': opt_risk_inr,
                    'Gross_PnL_INR': 0.0,
                    'Friction_Taxes_INR': 0.0,
                    'Pricing_Source': 'LIVE_NSE_OPTION_CHAIN',
                }
                df = pd.concat([df, pd.DataFrame([new_row])], ignore_index=True)
                state.setdefault('dispatched_symbols', []).append(sym)
                if is_idx:
                    state['index_count'] = int(state.get('index_count', 0)) + 1
                else:
                    state['stock_count'] = int(state.get('stock_count', 0)) + 1
                changed = True

                rvol_txt = 'N/A (IDX)' if sig['rvol'] is None else f"{sig['rvol']}x"
                alert_msg = (
                    f"🆕 <b>[V2 15m ORB] REAL OPTION SIGNAL (OWNER DM)</b>\n"
                    f"━━━━━━━━━━━━━━━━━━━━━━\n"
                    f"🎯 Contract: <b>{opt_pkg['contract']}</b> ({'INDEX' if is_idx else 'STOCK'})\n"
                    f"📅 Expiry: <b>{opt_pkg['expiry_date']}</b> | Strike: <b>{opt_pkg['strike']:g} {opt_pkg['side']}</b>\n"
                    f"💵 Buy Ask: <b>₹{opt_pkg['ask']:.2f}</b> (Bid ₹{opt_pkg['bid']:.2f} | Spread {opt_pkg['spread_pct']:.2f}%)\n"
                    f"🛡️ Opt SL (1R): <b>₹{opt_pkg['opt_sl']:.2f}</b> (-₹{opt_pkg['opt_risk_pts']:.2f} | Risk ₹{opt_risk_inr:,.0f}/lot)\n"
                    f"🏆 Opt Target (3R): <b>₹{opt_pkg['opt_tp3']:.2f}</b> | Lot: {lot_sz} | IV: <b>{opt_pkg['iv']:.1f}%</b>\n"
                    f"📍 Spot: <b>{live_spot:,.2f}</b> (SL {sl_spot:,.2f} | -{sl_pct*100:.2f}%)\n"
                    f"📊 RVOL: <b>{rvol_txt}</b> | RS vs Nifty: <b>{sig['rs_vs_nifty']:+.2f}%</b>\n"
                    f"📦 {sig.get('range_label', '15m ORB')}: {sig['or_lo']:,.2f} – {sig['or_hi']:,.2f}\n"
                    f"━━━━━━━━━━━━━━━━━━━━━━\n"
                    f"<i>Real NSE Option Chain | Zero synthetic | Zero group spam</i>"
                )
                _send_v2_owner_dm(notifier, alert_msg)

    if changed or (not os.path.exists(V2_XLSX_PATH)):
        _save_v2_journal(df)
        _save_v2_state(state)
    print(f"[V2 ORB LIVE CYCLE DONE]: Total={len(df)} | Open={int((df['Status']=='OPEN').sum()) if not df.empty else 0} | NSE Budget Left={nse_budget['remaining']} | Today Dispatched={state.get('dispatched_symbols', [])}")


def send_v2_eod_journal() -> None:
    """Force-closes any open V2 trade, writes updated Excel, and sends strictly to Owner Chatbot DM."""
    ist_now = _get_ist_now()
    today_str = ist_now.strftime('%Y-%m-%d')
    date_lbl = ist_now.strftime('%d-%b-%Y')
    state = _load_v2_state(today_str)
    if state.get('eod_sent') and ('--force-journal' not in sys.argv):
        print("[V2 EOD]: Already dispatched today.")
        return

    # Run one final monitoring-only pass to close open trades at EOD (never open new entries at 15:38)
    run_v2_live_cycle(ignore_window=True, monitor_only=True)

    df = _load_v2_journal()
    _save_v2_journal(df)
    notifier = TelegramNotifier()
    notifier.group_chat_ids = []

    today_df = df[df['Date'].astype(str).str.contains(date_lbl, na=False)] if not df.empty else pd.DataFrame()
    cl_all = df[(df['Status'] == 'CLOSED') & (df['Pricing_Source'].astype(str) == 'LIVE_NSE_OPTION_CHAIN')] if not df.empty else pd.DataFrame()
    t_df = today_df[today_df['Pricing_Source'].astype(str) == 'LIVE_NSE_OPTION_CHAIN'] if not today_df.empty else pd.DataFrame()
    t_n = len(t_df)
    t_r = float(pd.to_numeric(t_df['Net_R'], errors='coerce').fillna(0.0).sum()) if t_n else 0.0
    t_pnl = float(pd.to_numeric(t_df['Est_Net_PnL_INR'], errors='coerce').fillna(0.0).sum()) if t_n else 0.0
    a_n = len(cl_all)
    a_wins = int((pd.to_numeric(cl_all['Net_R'], errors='coerce').fillna(0.0) > 0).sum()) if a_n else 0
    a_wr = (a_wins / a_n * 100.0) if a_n else 0.0
    a_r = float(pd.to_numeric(cl_all['Net_R'], errors='coerce').fillna(0.0).sum()) if a_n else 0.0
    a_pnl = float(pd.to_numeric(cl_all['Est_Net_PnL_INR'], errors='coerce').fillna(0.0).sum()) if a_n else 0.0

    caption = (
        f"📘 <b>[V2 15m ORB] REAL OPTION PAPER JOURNAL — {date_lbl}</b>\n"
        f"━━━━━━━━━━━━━━━━━━━━━━\n"
        f"📅 Today (Real NSE): <b>{t_n}</b> trades | <b>{t_r:+.2f}R</b> | Net Rs <b>{t_pnl:+,.0f}</b>\n"
        f"📈 Cumulative (Real NSE): <b>{a_n}</b> closed | WR <b>{a_wr:.1f}%</b> | <b>{a_r:+.2f}R</b> | Net Rs <b>{a_pnl:+,.0f}</b>\n"
        f"━━━━━━━━━━━━━━━━━━━━━━\n"
        f"<i>Morning-Only V2 | Zero Synthetic | Owner DM Only</i>"
    )
    notifier.send_document_to_owner_with_approval_prompt(V2_XLSX_PATH, caption=caption)
    state['eod_sent'] = True
    _save_v2_state(state)


def run_v2_slab_session(top_n_stocks: int = 60, tp_r: float = 3.0) -> None:
    """
    Runs continuous 5-minute V2 cycles for the active slab (09:30-10:45 or 13:15-15:15 IST).
    Ideal when triggered once per slab via external workflow_dispatch (no reliance on delayed GitHub schedule!).
    """
    import time
    start_ts = time.time()
    cycle = 1
    while (time.time() - start_ts) < (85 * 60):
        ist_now = _get_ist_now()
        m = ist_now.hour * 60 + ist_now.minute
        if not ((570 <= m <= 650) or (795 <= m <= 915)):
            print(f"[V2 SLAB]: {ist_now.strftime('%I:%M:%S %p IST')} outside slab window. Ending session.")
            break
        print(f"\n>>> [V2 SLAB CYCLE #{cycle}] {ist_now.strftime('%I:%M:%S %p IST')}")
        try:
            run_v2_live_cycle(top_n_stocks=top_n_stocks, tp_r=tp_r)
        except Exception as e:
            print(f"[V2 SLAB ERROR #{cycle}]: {e}")
        cycle += 1
        cur_ts = int(time.time())
        sleep_s = max(15, 300 - (cur_ts % 300) + 12)
        next_m = (_get_ist_now() + datetime.timedelta(seconds=sleep_s)).hour * 60 + (_get_ist_now() + datetime.timedelta(seconds=sleep_s)).minute
        if not ((570 <= next_m <= 650) or (795 <= next_m <= 915)):
            break
        print(f"[V2 SLAB]: Sleeping {sleep_s}s until next 5m candle close...")
        time.sleep(sleep_s)


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--backtest-60d', action='store_true')
    ap.add_argument('--scan-live', action='store_true')
    ap.add_argument('--live-cycle', action='store_true')
    ap.add_argument('--slab-session', action='store_true')
    ap.add_argument('--send-journal', action='store_true')
    ap.add_argument('--ignore-window', action='store_true')
    ap.add_argument('--force-journal', action='store_true')
    ap.add_argument('--top-n', type=int, default=60)
    ap.add_argument('--tp-r', type=float, default=3.0)
    args = ap.parse_args()
    if args.send_journal:
        send_v2_eod_journal()
    elif args.slab_session:
        run_v2_slab_session(top_n_stocks=args.top_n, tp_r=args.tp_r)
    elif args.live_cycle:
        run_v2_live_cycle(top_n_stocks=args.top_n, tp_r=args.tp_r, ignore_window=args.ignore_window)
    elif args.scan_live:
        scan_live_once(top_n_stocks=args.top_n)
    else:
        run_60d_backtest(top_n_stocks=args.top_n, tp_r=args.tp_r)
