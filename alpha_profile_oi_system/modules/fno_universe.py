# -*- coding: utf-8 -*-
# Dynamic FNO Universe from Official NSE Servers
import os
import json
import datetime
import pandas as pd

CACHE_FILE = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'fno_universe_cache.json')

DEFAULT_FALLBACK_UNIVERSE = [
    {'symbol': 'NIFTY', 'lot': 65, 'step': 50.0, 'sector': 'INDEX', 'base_p': 25000.0, 'type': 'INDEX'},
    {'symbol': 'BANKNIFTY', 'lot': 30, 'step': 100.0, 'sector': 'INDEX', 'base_p': 62000.0, 'type': 'INDEX'},
    {'symbol': 'FINNIFTY', 'lot': 60, 'step': 50.0, 'sector': 'INDEX', 'base_p': 25000.0, 'type': 'INDEX'},
    {'symbol': 'MIDCPNIFTY', 'lot': 120, 'step': 25.0, 'sector': 'INDEX', 'base_p': 13000.0, 'type': 'INDEX'},
    {'symbol': 'NIFTYNXT50', 'lot': 25, 'step': 100.0, 'sector': 'INDEX', 'base_p': 72000.0, 'type': 'INDEX'}
]

def _get_ist_now():
    return datetime.datetime.now(datetime.timezone.utc).astimezone(
        datetime.timezone(datetime.timedelta(hours=5, minutes=30))
    )

def determine_step_size(price, is_index=False, symbol=''):
    if is_index:
        if symbol == 'NIFTY': return 50.0
        if symbol == 'BANKNIFTY': return 100.0
        if symbol == 'FINNIFTY': return 50.0
        if symbol == 'MIDCPNIFTY': return 25.0
        if symbol == 'NIFTYNXT50': return 100.0
        return 50.0
    if price < 100: return 2.5
    elif price < 250: return 5.0
    elif price < 500: return 10.0
    elif price < 1500: return 20.0
    elif price < 3000: return 50.0
    else: return 100.0

def fetch_dynamic_fno_from_nse():
    try:
        from nselib import derivatives
        now = _get_ist_now()
        for days_back in range(0, 10):
            test_dt = (now - datetime.timedelta(days=days_back)).strftime('%d-%m-%Y')
            try:
                try:
                    from modules.live_data_feed import _acquire_nse_request_slot
                    if not _acquire_nse_request_slot(timeout=20.0):
                        print(f"[FNO UNIVERSE WARNING]: NSE rate/backoff shield skipped bhavcopy {test_dt}.")
                        break
                except Exception:
                    pass
                df = derivatives.derivative_data.fno_bhav_copy(test_dt)
                if df is not None and not df.empty and 'TckrSymb' in df.columns:
                    # STRICTLY FILTER FUTURES (STF / IDF) and sort by front expiry for real spot prices & lots
                    fut_df = df[df['FinInstrmTp'].isin(['STF', 'IDF'])].copy()
                    fut_df['TckrSymb'] = fut_df['TckrSymb'].astype(str).str.strip().str.upper()
                    fut_df['ClsPric'] = pd.to_numeric(fut_df['ClsPric'], errors='coerce').fillna(0.0)
                    fut_df['OpnPric'] = pd.to_numeric(fut_df['OpnPric'], errors='coerce').fillna(0.0)
                    fut_df['SttlmPric'] = pd.to_numeric(fut_df['SttlmPric'], errors='coerce').fillna(0.0) if 'SttlmPric' in fut_df.columns else 0.0
                    fut_df['NewBrdLotQty'] = pd.to_numeric(fut_df['NewBrdLotQty'], errors='coerce').fillna(0.0)
                    if 'XpryDt' in fut_df.columns:
                        _xraw = fut_df['XpryDt'].astype(str).str.strip()
                        _xdt = pd.to_datetime(_xraw, format='%Y-%m-%d', errors='coerce')
                        _xdt = _xdt.fillna(pd.to_datetime(_xraw, format='%d-%m-%Y', errors='coerce'))
                        _xdt = _xdt.fillna(pd.to_datetime(_xraw, format='%d-%b-%Y', errors='coerce'))
                        _xdt = _xdt.fillna(pd.to_datetime(_xraw, errors='coerce'))
                        fut_df['_exp_dt'] = _xdt
                        _today_d_u = pd.Timestamp(now.date())
                        _act_fut = fut_df[fut_df['_exp_dt'].dt.normalize() >= _today_d_u]
                        if not _act_fut.empty:
                            fut_df = _act_fut
                        fut_df = fut_df.sort_values('_exp_dt', na_position='last')
                    unique_df = fut_df.drop_duplicates(subset=['TckrSymb'], keep='first')
                    universe = []
                    index_syms = ['NIFTY', 'BANKNIFTY', 'FINNIFTY', 'MIDCPNIFTY', 'NIFTYNXT50']
                    idx_def_lots = {'NIFTY': 65, 'BANKNIFTY': 30, 'FINNIFTY': 60, 'MIDCPNIFTY': 120, 'NIFTYNXT50': 25}
                    idx_def_px = {'NIFTY': 25000.0, 'BANKNIFTY': 62000.0, 'FINNIFTY': 25000.0, 'MIDCPNIFTY': 13000.0, 'NIFTYNXT50': 72000.0}
                    
                    for idx_sym in index_syms:
                        row = unique_df[unique_df['TckrSymb'] == idx_sym]
                        raw_lot = int(row['NewBrdLotQty'].iloc[0]) if (not row.empty and float(row['NewBrdLotQty'].iloc[0]) > 0) else 0
                        lot = raw_lot if raw_lot > 0 else idx_def_lots[idx_sym]
                        cls_p = float(row['ClsPric'].iloc[0]) if (not row.empty and float(row['ClsPric'].iloc[0]) > 0) else (
                            float(row['SttlmPric'].iloc[0]) if (not row.empty and float(row['SttlmPric'].iloc[0]) > 0) else idx_def_px[idx_sym]
                        )
                        universe.append({
                            'symbol': idx_sym,
                            'lot': lot,
                            'step': determine_step_size(cls_p, is_index=True, symbol=idx_sym),
                            'sector': 'INDEX',
                            'base_p': cls_p,
                            'type': 'INDEX'
                        })
                        
                    for _, row in unique_df.iterrows():
                        sym = str(row['TckrSymb']).strip().upper()
                        if sym in index_syms or sym.endswith('FPI'):
                            continue
                        try:
                            raw_lot = int(row['NewBrdLotQty'])
                            if raw_lot <= 0:
                                print(f"[FNO UNIVERSE WARNING]: Missing lot size for {sym}; skipping fallback.")
                                continue
                            lot = raw_lot
                            cls_p = float(row['ClsPric']) if float(row['ClsPric']) > 0 else (
                                float(row['SttlmPric']) if float(row['SttlmPric']) > 0 else float(row['OpnPric'])
                            )
                            if cls_p <= 0:
                                continue
                        except Exception:
                            continue
                            
                        universe.append({
                            'symbol': sym,
                            'lot': lot,
                            'step': determine_step_size(cls_p, is_index=False, symbol=sym),
                            'sector': 'EQUITY_FNO',
                            'base_p': cls_p,
                            'type': 'STOCK'
                        })
                        
                    if len(universe) >= 100:
                        tmp_cache = f"{CACHE_FILE}.tmp"
                        with open(tmp_cache, 'w', encoding='utf-8') as f:
                            json.dump(universe, f, indent=2)
                        os.replace(tmp_cache, CACHE_FILE)
                        return universe
            except Exception:
                continue
    except Exception:
        pass
    return None

_LAST_REFRESH_FAIL_DATE = None

def get_fno_universe(force_refresh=False):
    global _LAST_REFRESH_FAIL_DATE
    cached_data = None
    cache_age_days = 999
    if os.path.exists(CACHE_FILE):
        try:
            with open(CACHE_FILE, 'r', encoding='utf-8') as f:
                data = json.load(f)
            if isinstance(data, list) and len(data) >= 100 and any(isinstance(x, dict) and str(x.get('symbol', '')).upper() == 'NIFTY' and float(x.get('base_p', 0) or 0) > 5000 for x in data[:10]):
                # Filter legacy poisoned NIFTYFPI entries even when serving cached JSON
                cached_data = [x for x in data if not str(x.get('symbol', '')).upper().endswith('FPI')]
                mtime_dt = datetime.datetime.fromtimestamp(os.path.getmtime(CACHE_FILE), tz=datetime.timezone.utc).astimezone(
                    datetime.timezone(datetime.timedelta(hours=5, minutes=30))
                ).date()
                cache_age_days = max(0, (_get_ist_now().date() - mtime_dt).days)
                if (not force_refresh) and cache_age_days == 0 and mtime_dt == _get_ist_now().date():
                    return cached_data
        except Exception:
            pass
    today_d = _get_ist_now().date()
    if (not force_refresh) and _LAST_REFRESH_FAIL_DATE == today_d:
        return cached_data if cached_data else DEFAULT_FALLBACK_UNIVERSE
    dynamic_data = fetch_dynamic_fno_from_nse()
    if dynamic_data and len(dynamic_data) >= 100:
        return dynamic_data
    _LAST_REFRESH_FAIL_DATE = today_d
    # Fail-safe: prefer stale 220-stock cache over shrinking to 5-index fallback if NSE is unreachable
    if cached_data:
        return cached_data
    return DEFAULT_FALLBACK_UNIVERSE

def get_instrument_meta(symbol):
    sym_u = str(symbol or '').upper().replace('.NS', '').replace('^', '').strip()
    u = get_fno_universe()
    for item in u:
        if str(item.get('symbol', '')).upper() == sym_u:
            return item
    idx_lots = {'NIFTY': 65, 'BANKNIFTY': 30, 'FINNIFTY': 60, 'MIDCPNIFTY': 120, 'NIFTYNXT50': 25}
    if sym_u in idx_lots:
        return {'symbol': sym_u, 'lot': idx_lots[sym_u], 'step': determine_step_size(0.0, is_index=True, symbol=sym_u), 'sector': 'INDEX', 'base_p': 0.0, 'type': 'INDEX'}
    print(f"[FNO UNIVERSE WARNING]: Unknown symbol {sym_u}; returning fail-closed metadata (lot=0).")
    return {'symbol': sym_u, 'lot': 0, 'step': 10.0, 'sector': 'STOCK', 'base_p': 0.0, 'type': 'STOCK', 'is_unknown': True}
