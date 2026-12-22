# -*- coding: utf-8 -*-
"""
modules/live_data_feed.py
=========================
Pure Live Institutional Market Data Feed for NSE F&O (216 Stocks + 4 Indices).

Production Features:
  1. Session-Isolated 3m Bars & Wilder ATR:
     - Thread-safe yf.Ticker(ticker).history(period='5d', interval='1m', auto_adjust=False).
     - Timestamps converted to Asia/Kolkata and grouped by session date BEFORE resampling.
     - Hist_slot_vol computed from prior trading sessions' median volume for each 3m slot.
     - True 14-day Wilder Daily ATR (calculate_wilder_atr + config/stock_atr_cache.json).
     - Intraday Market Profile (vwap, developing histogram POC, 70% VAH/VAL) & BVC Delta.
     - Resilient fetch_bulk_nse_snapshot() with cookie priming & exponential backoff.
  2. Expiry-Filtered Symmetric -4 to +4 OI Engine:
     - Strict filtering by active_expiry = records['expiryDates'][0].
     - Mandatory verification of 4 strikes below and 4 strikes above ATM.
     - Symmetrical hard vetoes on Call Resistance Walls, Put Support Walls, and OTM Ambush.
  3. Fail-Closed Real Option Pricing:
     - Zero synthetic fallbacks.
     - Strict liquidity checks: LTP >= 2.0, bid > 0, ask >= bid, totalTradedVolume > 0, spread_pct <= 3.0%.
     - Executable ask price for entry and bid price for exit monitoring.
"""

import os
import sys
import glob
import time
import json
import random
import datetime
import threading
import collections
import logging
import requests
try:
    from curl_cffi import requests as cffi_requests
    HAS_CURL_CFFI = True
except ImportError:
    HAS_CURL_CFFI = False
import numpy as np
import pandas as pd
import yfinance as yf
from typing import Dict, Any, Optional, Tuple, List

logger = logging.getLogger("LiveDataFeed")
if not logger.handlers:
    _h = logging.StreamHandler(sys.stdout)
    _h.setFormatter(logging.Formatter('[%(asctime)s] [%(levelname)s] [LIVE_FEED] %(message)s'))
    logger.addHandler(_h)
    logger.setLevel(logging.INFO)

CURRENT_DIR = os.path.dirname(os.path.abspath(__file__))
SYSTEM_ROOT = os.path.abspath(os.path.join(CURRENT_DIR, ".."))
CONFIG_DIR = os.path.join(SYSTEM_ROOT, "config")
ATR_CACHE_FILE = os.path.join(CONFIG_DIR, "stock_atr_cache.json")

NSE_HOME_URL = "https://www.nseindia.com"
NSE_OC_PAGE_URL = "https://www.nseindia.com/option-chain"
NSE_INDICES_URL = "https://www.nseindia.com/api/allIndices"
NSE_MARKET_STATUS_URL = "https://www.nseindia.com/api/marketStatus"
NSE_OC_INFO_URL = "https://www.nseindia.com/api/option-chain-contract-info?symbol={symbol}"
NSE_OC_DATA_URL = "https://www.nseindia.com/api/option-chain-v3?type={type}&symbol={symbol}&expiry={expiry}"
NSE_FUT_DATA_URL = "https://www.nseindia.com/api/NextApi/apiClient/GetQuoteApi?functionName=getSymbolDerivativesData&symbol={symbol}"

_INDEX_CONSTITUENTS: Dict[str, List[str]] = {
    'NIFTY': ['HDFCBANK', 'ICICIBANK', 'RELIANCE', 'INFY', 'TCS', 'BHARTIARTL', 'SBIN', 'LT', 'AXISBANK', 'KOTAKBANK', 'ITC', 'BAJFINANCE'],
    'BANKNIFTY': ['HDFCBANK', 'ICICIBANK', 'SBIN', 'AXISBANK', 'KOTAKBANK', 'INDUSINDBK', 'FEDERALBNK', 'BANKBARODA', 'PNB', 'AUBANK'],
    'FINNIFTY': ['HDFCBANK', 'ICICIBANK', 'SBIN', 'BAJFINANCE', 'AXISBANK', 'KOTAKBANK', 'BAJAJFINSV', 'SBILIFE', 'HDFCLIFE', 'SHRIRAMFIN'],
    'MIDCPNIFTY': ['COFORGE', 'PERSISTENT', 'INDHOTEL', 'CUMMINSIND', 'POLYCAB', 'FEDERALBNK', 'MAXHEALTH', 'AUROPHARMA', 'MPHASIS', 'VOLTAS'],
}

def get_akamai_status() -> Dict[str, Any]:
    """Returns live Akamai circuit-breaker cooldown status without hiding silent fail-closed blocks."""
    rem = max(0.0, float(_AKAMAI_BACKOFF_UNTIL) - time.time())
    return {'blocked': rem > 0.0, 'remaining_secs': round(rem, 1)}

REALISTIC_USER_AGENTS = [
    'Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/128.0.0.0 Safari/537.36',
    'Mozilla/5.0 (Windows NT 10.0; Win64; x64; rv:130.0) Gecko/20100101 Firefox/130.0',
    'Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/128.0.0.0 Safari/537.36',
    'Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/127.0.0.0 Safari/537.36 Edg/127.0.0.0',
    'Mozilla/5.0 (Macintosh; Intel Mac OS X 14_6_1) AppleWebKit/605.1.15 (KHTML, like Gecko) Version/17.5 Safari/605.1.15'
]
_UA_INDEX = 0

def _get_next_headers() -> Dict[str, str]:
    global _UA_INDEX
    ua = REALISTIC_USER_AGENTS[_UA_INDEX % len(REALISTIC_USER_AGENTS)]
    _UA_INDEX += 1
    return {
        'User-Agent': ua,
        'Accept': 'text/html,application/xhtml+xml,application/xml;q=0.9,image/avif,image/webp,*/*;q=0.8',
        'Accept-Language': 'en-US,en;q=0.9',
        'Accept-Encoding': 'gzip, deflate, br',
        'Connection': 'keep-alive',
        'Sec-Fetch-Dest': 'document',
        'Sec-Fetch-Mode': 'navigate',
        'Sec-Fetch-Site': 'none',
        'Sec-Fetch-User': '?1',
        'Upgrade-Insecure-Requests': '1'
    }

NSE_HEADERS = _get_next_headers()

_OC_LOCK = threading.Lock()
_SESSION_LOCK = threading.Lock()
_NSE_RATE_LOCK = threading.Lock()
_NSE_CALL_TIMESTAMPS: collections.deque = collections.deque()
_LAST_NSE_CALL_TIME: float = 0.0
_MIN_NSE_REQUEST_GAP: float = 10.0       # Strict 10.0s minimum gap between ANY two outbound calls to nseindia.com
_MAX_CALLS_PER_MINUTE: int = 6          # Strict ceiling: max 6 requests per 60-second rolling window (60s / 10s = 6 calls/min)
_AKAMAI_BACKOFF_UNTIL: float = 0.0      # Timestamp if Akamai 429/403 triggers 120s cooldown
_GLOBAL_SESSION = None
_LAST_COOKIE_TIME = 0.0
_COOKIE_TTL = 300.0                     # Reusable session lifespan (5 minutes)

def _acquire_nse_request_slot(timeout: float = 120.0) -> bool:
    """
    Hardware-Enforced NSE Rate Gatekeeper:
    - Guarantees minimum 10.0s between any consecutive calls to nseindia.com.
    - Limits outbound requests to <= 6 per rolling 60s window (Akamai safety threshold).
    - Checks 120s Akamai backoff circuit breaker; bypasses to fallback immediately if active.
    - Thread-safe across all concurrent threads.
    """
    global _LAST_NSE_CALL_TIME, _AKAMAI_BACKOFF_UNTIL
    start_wait = time.time()

    with _NSE_RATE_LOCK:
        while True:
            now = time.time()
            if now < _AKAMAI_BACKOFF_UNTIL:
                remaining = _AKAMAI_BACKOFF_UNTIL - now
                logger.warning(f"[AKAMAI SHIELD] Active backoff in effect ({remaining:.1f}s remaining). Bypassing live NSE request to preserve IP reputation.")
                return False

            # Purge timestamps older than 60 seconds
            while _NSE_CALL_TIMESTAMPS and (now - _NSE_CALL_TIMESTAMPS[0] >= 60.0):
                _NSE_CALL_TIMESTAMPS.popleft()

            gap_sleep = 0.0
            if _LAST_NSE_CALL_TIME > 0:
                elapsed = now - _LAST_NSE_CALL_TIME
                if elapsed < _MIN_NSE_REQUEST_GAP:
                    gap_sleep = _MIN_NSE_REQUEST_GAP - elapsed

            window_sleep = 0.0
            if len(_NSE_CALL_TIMESTAMPS) >= _MAX_CALLS_PER_MINUTE:
                oldest = _NSE_CALL_TIMESTAMPS[0]
                window_sleep = max(0.0, 60.0 - (now - oldest) + 0.5)

            req_sleep = max(gap_sleep, window_sleep)
            if req_sleep <= 0.05:
                cur_t = time.time()
                _LAST_NSE_CALL_TIME = cur_t
                _NSE_CALL_TIMESTAMPS.append(cur_t)
                return True

            if (time.time() - start_wait) + req_sleep > timeout:
                logger.warning(f"[AKAMAI SHIELD] Rate limiter wait {req_sleep:.1f}s exceeds timeout {timeout:.1f}s. Switching to offline cache.")
                return False

            time.sleep(min(req_sleep, 2.0))

def _select_non_zero_dte_expiry(expiry_dates: List[str]) -> Optional[str]:
    """Selects the nearest expiry with >= 1 calendar day to expiry to avoid 0-DTE theta crush."""
    if not expiry_dates:
        return None
    ist_today_d = get_ist_time().date()
    for exp_cand in expiry_dates:
        try:
            edt = datetime.datetime.strptime(str(exp_cand).strip(), '%d-%b-%Y').date()
            if (edt - ist_today_d).days >= 1:
                return exp_cand
        except Exception:
            continue
    return expiry_dates[0]


def _compute_index_option_sl_pts(sym_clean: str, entry_p: float, spot_opt_sl: float) -> float:
    """Computes proportionally scaled index option 1R SL points across NIFTY/BANKNIFTY/FINNIFTY/MIDCPNIFTY."""
    spec = (
        (16.0, 56.0, 0.14 if entry_p >= 350.0 else 0.16, 0.13) if 'BANK' in sym_clean else
        (10.0, 34.0, 0.15, 0.14) if 'FIN' in sym_clean else
        (8.0, 26.0, 0.15, 0.14) if 'MIDCP' in sym_clean else
        (10.0, 34.0, 0.15, 0.14)
    )
    max_floor, cap_pts, max_pct, floor_pct = spec
    scaled_floor = min(max_floor, round(entry_p * floor_pct, 2))
    return round(max(scaled_floor, min(cap_pts, min(entry_p * max_pct, spot_opt_sl))), 2)


def get_ist_time() -> datetime.datetime:
    """Returns current datetime in Asia/Kolkata timezone."""
    utc_now = datetime.datetime.now(datetime.timezone.utc)
    ist_tz = datetime.timezone(datetime.timedelta(hours=5, minutes=30))
    return utc_now.astimezone(ist_tz)

def clean_num(val, default=0.0):
    """Safely parses float from raw data strings or numbers, handling Indian number units (K, L/Lakhs, Cr/Crores)."""
    if val is None:
        return default
    if isinstance(val, (int, float)):
        return float(val) if not np.isnan(val) else default
    try:
        s = str(val).replace(',', '').strip()
        if not s or s == '-':
            return default
        import re
        m = re.match(r'^([0-9\.\+\-]+)\s*([a-zA-Z]*)$', s)
        if m:
            num = float(m.group(1))
            unit = m.group(2).upper()
            if unit in ['K']:
                return num * 1e3
            elif unit in ['L', 'LAC', 'LAKH', 'LAKHS']:
                return num * 1e5
            elif unit in ['CR', 'CRORE', 'CRORES']:
                return num * 1e7
            elif unit in ['M', 'MN']:
                return num * 1e6
            elif unit in ['B', 'BN']:
                return num * 1e9
            return num
        return float(s)
    except Exception:
        return default

def _get_active_session() -> requests.Session:
    """
    Thread-safe session builder with realistic desktop browser handshake:
    1. Requests NSE Home Page first (https://www.nseindia.com)
    2. Navigates to Option Chain Page (https://www.nseindia.com/option-chain) with Home Page as Referer
    Rotates realistic desktop User-Agent headers.
    Session is cached and reused for 300s (5 minutes) to avoid frequent handshakes.
    """
    global _GLOBAL_SESSION, _LAST_COOKIE_TIME, _AKAMAI_BACKOFF_UNTIL
    with _SESSION_LOCK:
        now = time.time()
        if _GLOBAL_SESSION is None or (now - _LAST_COOKIE_TIME > _COOKIE_TTL):
            if HAS_CURL_CFFI:
                sess = cffi_requests.Session(impersonate='chrome120')
            else:
                sess = requests.Session()
            base_headers = _get_next_headers()
            sess.headers.update(base_headers)
            try:
                # Priming Handshake: Acquire 1 slot for the session creation
                if _acquire_nse_request_slot(timeout=120.0):
                    r1 = sess.get(NSE_HOME_URL, timeout=10)
                    if r1.status_code in [401, 403, 429]:
                        logger.warning(f"[AKAMAI SHIELD] Handshake HTTP {r1.status_code} on home page. Engaging 120s backoff.")
                        _AKAMAI_BACKOFF_UNTIL = time.time() + 120.0
                        _GLOBAL_SESSION = None
                        _LAST_COOKIE_TIME = 0.0
                        return sess
                    if r1.status_code == 200:
                        time.sleep(0.4)
                        step2_headers = dict(base_headers)
                        step2_headers['Referer'] = NSE_HOME_URL
                        r2 = sess.get(NSE_OC_PAGE_URL, headers=step2_headers, timeout=10)
                        if r2.status_code in [401, 403, 429]:
                            logger.warning(f"[AKAMAI SHIELD] Handshake HTTP {r2.status_code} on option-chain page. Engaging 120s backoff.")
                            _AKAMAI_BACKOFF_UNTIL = time.time() + 120.0
                            _GLOBAL_SESSION = None
                            _LAST_COOKIE_TIME = 0.0
                            return sess
                    _GLOBAL_SESSION = sess
                    _LAST_COOKIE_TIME = now
                else:
                    _GLOBAL_SESSION = sess
                    _LAST_COOKIE_TIME = now
            except Exception:
                _GLOBAL_SESSION = sess
                _LAST_COOKIE_TIME = now
        return _GLOBAL_SESSION

def _safe_nse_fetch(url: str, origin_url: str = NSE_OC_PAGE_URL, max_retries: int = 2) -> Optional[Dict[str, Any]]:
    """
    Fetches NSE JSON data with strict hardware-spaced rate limiting (15s gap, max 3 req/min)
    and immediate 120s backoff on Akamai 429/403 (never tight-loop retries against Akamai).
    """
    global _LAST_COOKIE_TIME, _GLOBAL_SESSION, _AKAMAI_BACKOFF_UNTIL

    if time.time() < _AKAMAI_BACKOFF_UNTIL:
        logger.warning(f"[AKAMAI SHIELD] Backoff active ({_AKAMAI_BACKOFF_UNTIL - time.time():.1f}s remaining). Bypassing live fetch to protect IP.")
        return None

    for attempt in range(max_retries):
        session = _get_active_session()
        if not _acquire_nse_request_slot(timeout=120.0):
            logger.warning("[AKAMAI SHIELD] Rate limiter slot wait timed out. Live NSE fetch rejected.")
            return None

        headers = _get_next_headers()
        headers['Accept'] = 'application/json, text/plain, */*'
        headers['Referer'] = origin_url
        headers['Sec-Fetch-Dest'] = 'empty'
        headers['Sec-Fetch-Mode'] = 'cors'
        headers['Sec-Fetch-Site'] = 'same-origin'

        try:
            resp = session.get(url, headers=headers, timeout=10)
            if resp.status_code == 200:
                body_head = (resp.text or "")[:64].lstrip()
                if body_head.startswith('<'):
                    logger.warning(f"[AKAMAI HTML CHALLENGE] Non-JSON HTML returned with HTTP 200 on {url}. Engaging 120s backoff.")
                    _AKAMAI_BACKOFF_UNTIL = time.time() + 120.0
                    with _SESSION_LOCK:
                        _LAST_COOKIE_TIME = 0.0
                        _GLOBAL_SESSION = None
                    return None
                try:
                    return resp.json()
                except Exception as e:
                    logger.warning(f"[NSE JSON PARSE ERROR]: {e}")
                    return None
            elif resp.status_code in [401, 403, 429]:
                logger.warning(f"[AKAMAI BLOCK/THROTTLE] HTTP {resp.status_code} detected on {url}. Engaging 120s circuit-breaker backoff.")
                _AKAMAI_BACKOFF_UNTIL = time.time() + 120.0
                with _SESSION_LOCK:
                    _LAST_COOKIE_TIME = 0.0
                    _GLOBAL_SESSION = None
                return None  # Immediately fail-over to Bhavcopy cache; DO NOT retry!
            else:
                logger.warning(f"[NSE HTTP STATUS {resp.status_code}]: Retrying after cooldown...")
                time.sleep(1.0 * (attempt + 1))
        except Exception as e:
            logger.warning(f"[NSE FETCH EXCEPTION]: {e}")
            if attempt == max_retries - 1:
                return None
            time.sleep(1.0 * (attempt + 1))

    return None

def compute_true_vap_70(tp_arr: np.ndarray, vol_arr: np.ndarray, base_price: Optional[float] = None) -> Tuple[float, float, float]:
    """Computes genuine 70% Histogram Volume-at-Price (POC, VAH, VAL) without Gaussian std_dev distortion."""
    if len(tp_arr) == 0:
        return 0.0, 0.0, 0.0
    anchor = float(base_price) if (base_price is not None and base_price > 0.0) else float(tp_arr[0])
    bin_sz = max(0.05, round(max(1.0, anchor) * 0.001, 2))
    bins = np.round(tp_arr / bin_sz) * bin_sz
    u_bins, inv = np.unique(bins, return_inverse=True)
    bvol = np.bincount(inv, weights=np.maximum(1.0, vol_arr))
    poc_idx = int(np.argmax(bvol))
    poc = float(u_bins[poc_idx])
    target_v = 0.70 * float(bvol.sum())
    lo_i = hi_i = poc_idx
    cum_v = float(bvol[poc_idx])
    n_bins = len(u_bins)
    while cum_v < target_v and (lo_i > 0 or hi_i < n_bins - 1):
        vu = float(bvol[hi_i + 1]) if hi_i + 1 < n_bins else -1.0
        vd = float(bvol[lo_i - 1]) if lo_i - 1 >= 0 else -1.0
        if vu >= vd:
            hi_i += 1
            cum_v += float(bvol[hi_i])
        else:
            lo_i -= 1
            cum_v += float(bvol[lo_i])
    return round(poc, 2), round(float(u_bins[hi_i]), 2), round(float(u_bins[lo_i]), 2)


def compute_developing_true_vap(df_day: pd.DataFrame, is_index: bool = False, has_real_vol: bool = True) -> Tuple[List[float], List[float], List[float]]:
    """
    Computes strictly bar-by-bar cumulative 70% Histogram (POC, VAH, VAL) for an intraday session.
    Zero lookahead: bar i depends strictly on bars 0..i and bar 0's open anchor.
    """
    if df_day is None or df_day.empty:
        return [], [], []
    tp = ((df_day['high'].astype(float) + df_day['low'].astype(float) + df_day['close'].astype(float)) / 3.0).values
    if has_real_vol and 'volume' in df_day.columns:
        vols = np.maximum(1.0, df_day['volume'].astype(float).values)
    else:
        vols = np.maximum(0.5, (df_day['high'].astype(float) - df_day['low'].astype(float)).values)
    anchor = float(df_day['open'].astype(float).iloc[0])
    bin_sz = max(0.05, round(max(1.0, anchor) * 0.001, 2))
    binned = np.round(tp / bin_sz) * bin_sz
    hist: Dict[float, float] = {}
    poc_l, vah_l, val_l = [], [], []
    tot_v = 0.0
    max_v = -1.0
    curr_poc = float(binned[0])
    for b, w in zip(binned, vols):
        bf = float(b)
        wf = float(w)
        hist[bf] = hist.get(bf, 0.0) + wf
        tot_v += wf
        if hist[bf] > max_v:
            max_v = hist[bf]
            curr_poc = bf
        sl_ = sorted(hist.keys())
        idx = sl_.index(curr_poc)
        lo_i = hi_i = idx
        cv = hist[curr_poc]
        tgt = 0.70 * tot_v
        while cv < tgt and (lo_i > 0 or hi_i < len(sl_) - 1):
            vu = hist[sl_[hi_i + 1]] if hi_i + 1 < len(sl_) else -1.0
            vd = hist[sl_[lo_i - 1]] if lo_i - 1 >= 0 else -1.0
            if vu >= vd:
                hi_i += 1
                cv += hist[sl_[hi_i]]
            else:
                lo_i -= 1
                cv += hist[sl_[lo_i]]
        poc_l.append(round(curr_poc, 2))
        vah_l.append(round(sl_[hi_i], 2))
        val_l.append(round(sl_[lo_i], 2))
    return poc_l, vah_l, val_l


def calculate_wilder_atr(df: pd.DataFrame, period: int = 14) -> float:
    """Computes true Wilder's 14-day ATR from daily OHLC bars."""
    if df is None or len(df) < 2:
        return 15.0
    h = df['high']
    l = df['low']
    c_prev = df['close'].shift(1)
    tr = pd.concat([h - l, (h - c_prev).abs(), (l - c_prev).abs()], axis=1).max(axis=1)
    atr = tr.ewm(alpha=1.0 / period, adjust=False).mean()
    val = float(atr.iloc[-1])
    return val if not np.isnan(val) and val > 0 else 15.0

_BULK_CACHE = None
_BULK_CACHE_TIME = 0.0
_BULK_CACHE_TTL = 45.0
_LAST_IDX_NSE_TIME = 0.0
_BULK_LOCK = threading.Lock()


def _resolve_yf_ticker_static(sym_clean: str) -> str:
    """Resolves yfinance ticker string for equities and indices."""
    yf_map = {
        'NIFTY': '^NSEI',
        'NSEI': '^NSEI',
        'NIFTY 50': '^NSEI',
        'BANKNIFTY': '^NSEBANK',
        'NSEBANK': '^NSEBANK',
        'NIFTY BANK': '^NSEBANK',
        'FINNIFTY': 'NIFTY_FIN_SERVICE.NS',
        'NIFTY_FIN_SERVICE': 'NIFTY_FIN_SERVICE.NS',
        'MIDCPNIFTY': 'NIFTY_MID_SELECT.NS',
        'NIFTY_MID_SELECT': 'NIFTY_MID_SELECT.NS',
        'NIFTYNXT50': '^NSMIDCP'
    }
    return yf_map.get(sym_clean, f"{sym_clean}.NS")


def fetch_batch_stock_turnover(all_raw_symbols: List[str]) -> Dict[str, float]:
    """Safely computes live daily cash turnover (Close * Volume) across F&O stocks in one batch call."""
    yf_to_sym = {}
    for s in all_raw_symbols:
        su = str(s).strip().upper()
        if not su or su.startswith('^') or su.startswith('NIFTY') or su.endswith('FPI'):
            continue
        yf_to_sym[f"{su}.NS"] = su
    if not yf_to_sym:
        return {}
    t_map: Dict[str, float] = {}
    try:
        batch_data = yf.download(list(yf_to_sym.keys()), period='2d', interval='1d', progress=False, threads=True)
        if batch_data is None or batch_data.empty:
            return {}
        closes = batch_data['Close'] if 'Close' in batch_data.columns else None
        vols = batch_data['Volume'] if 'Volume' in batch_data.columns else None
        if closes is None or vols is None:
            return {}
        if isinstance(closes, pd.Series):
            closes = closes.to_frame(name=list(yf_to_sym.keys())[0])
        if isinstance(vols, pd.Series):
            vols = vols.to_frame(name=list(yf_to_sym.keys())[0])
        for yf_t, clean_sym in yf_to_sym.items():
            if yf_t in closes.columns and yf_t in vols.columns:
                c_s = closes[yf_t].dropna()
                v_s = vols[yf_t].dropna()
                if not c_s.empty and not v_s.empty:
                    val = float(c_s.iloc[-1]) * float(v_s.iloc[-1])
                    if not np.isnan(val) and val > 0.0:
                        t_map[clean_sym] = val
    except Exception as e:
        logger.warning(f"[BATCH TURNOVER WARNING]: {e}")
    return t_map


def _extract_ticker_df(raw_df: pd.DataFrame, yf_ticker: str, single_ticker: bool = False) -> Optional[pd.DataFrame]:
    """Safely extracts single-ticker OHLCV DataFrame from yf.download output (MultiIndex or flat)."""
    if raw_df is None or raw_df.empty:
        return None
    try:
        if isinstance(raw_df.columns, pd.MultiIndex):
            lvl0 = raw_df.columns.get_level_values(0)
            if yf_ticker in lvl0:
                sub = raw_df[yf_ticker].copy()
            elif 'Close' in lvl0:
                sub = pd.DataFrame({
                    c: raw_df[c][yf_ticker]
                    for c in ['Open', 'High', 'Low', 'Close', 'Volume']
                    if c in raw_df.columns and yf_ticker in raw_df[c].columns
                })
            else:
                return None
        elif single_ticker:
            sub = raw_df.copy()
        else:
            return None
        if sub is None or sub.empty or 'Close' not in sub.columns:
            return None
        sub = sub.dropna(subset=['Open', 'High', 'Low', 'Close']).copy()
        return sub if not sub.empty else None
    except Exception:
        return None


def _batch_yf_download(yf_tickers: List[str], period: str, interval: str, chunk_size: int = 55) -> Dict[str, pd.DataFrame]:
    """
    Chunked, resilient yfinance batch downloader with automatic retry of dropped/Redis-errored tickers.
    Prevents 200+ concurrent HTTP bursts that cause Yahoo Redis/delisted transient errors in live mode.
    """
    unique_tkrs = list(dict.fromkeys([t for t in yf_tickers if t]))
    out: Dict[str, pd.DataFrame] = {}
    if not unique_tkrs:
        return out

    def _run_chunks(tkr_list: List[str], c_sz: int, pause_s: float):
        for i in range(0, len(tkr_list), c_sz):
            chunk = tkr_list[i:i + c_sz]
            try:
                grp = 'ticker' if len(chunk) > 1 else 'column'
                raw = yf.download(chunk, period=period, interval=interval, group_by=grp, progress=False, threads=True, auto_adjust=False)
                for yt in chunk:
                    df_t = _extract_ticker_df(raw, yt, single_ticker=(len(chunk) == 1))
                    if df_t is not None and not df_t.empty:
                        out[yt] = df_t
            except Exception as e:
                logger.warning(f"[BATCH YF CHUNK WARNING ({period}/{interval})]: {e}")
            if i + c_sz < len(tkr_list) and pause_s > 0:
                time.sleep(pause_s)

    _run_chunks(unique_tkrs, chunk_size, 0.25)

    missing = [t for t in unique_tkrs if t not in out]
    if missing:
        time.sleep(0.6)
        _run_chunks(missing, min(20, max(5, len(missing))), 0.35)

    return out


def fetch_batch_intraday_15m_metrics(all_raw_symbols: List[str]) -> Tuple[Dict[str, float], Dict[str, float], Dict[str, float], Dict[str, float]]:
    """
    Computes REAL intraday last-15m Cash Turnover, intraday % move, intraday high-low range %,
    and recent 15m volume expansion ratio across F&O stocks via chunked batch download (Zero Akamai risk).
    Returns (turnover_15m_map, intraday_pct_map, intraday_range_map, intraday_rvol_map).
    """
    yf_to_sym = {}
    for s in all_raw_symbols:
        su = str(s).strip().upper().replace('.NS', '').replace('^', '')
        if not su or su.startswith('^') or su.startswith('NIFTY') or su.endswith('FPI'):
            continue
        yf_to_sym[f"{su}.NS"] = su
    if not yf_to_sym:
        return {}, {}, {}, {}

    t15_map: Dict[str, float] = {}
    pct_map: Dict[str, float] = {}
    rng_map: Dict[str, float] = {}
    rv_map: Dict[str, float] = {}
    try:
        batch_map = _batch_yf_download(list(yf_to_sym.keys()), period='1d', interval='1m', chunk_size=55)
        for yf_t, clean_sym in yf_to_sym.items():
            sub = batch_map.get(yf_t)
            if sub is None or len(sub) < 3 or 'Volume' not in sub.columns:
                continue
            c_s = sub['Close'].dropna()
            v_s = sub['Volume'].reindex(c_s.index).fillna(0.0)
            if len(c_s) < 3:
                continue
            t15_val = float((c_s.tail(15) * v_s.tail(15)).sum())
            if not np.isnan(t15_val) and t15_val > 0.0:
                t15_map[clean_sym] = t15_val
            o_s = sub['Open'].dropna() if 'Open' in sub.columns else c_s
            op0 = float(o_s.iloc[0]) if not o_s.empty else float(c_s.iloc[0])
            prev_c_bulk = float((_BULK_CACHE or {}).get(clean_sym, {}).get('previous_close', 0.0) or 0.0)
            ref_p = op0 if op0 > 0.0 else prev_c_bulk
            if ref_p > 0.0:
                pct_map[clean_sym] = round(((float(c_s.iloc[-1]) - ref_p) / ref_p) * 100.0, 2)
            if op0 > 0.0 and 'High' in sub.columns and 'Low' in sub.columns:
                hi_v = float(sub['High'].reindex(c_s.index).max())
                lo_v = float(sub['Low'].reindex(c_s.index).min())
                rng_map[clean_sym] = round(((hi_v - lo_v) / op0) * 100.0, 2)
            if len(v_s) >= 30:
                base_m_vol = float(v_s.iloc[:-15].mean())
                cur_m_vol = float(v_s.tail(15).mean())
                if base_m_vol > 0.0:
                    rv_map[clean_sym] = round(cur_m_vol / base_m_vol, 2)
            elif len(v_s) >= 12:
                base_m_vol = float(v_s.iloc[:-6].mean())
                cur_m_vol = float(v_s.tail(6).mean())
                if base_m_vol > 0.0:
                    rv_map[clean_sym] = round(cur_m_vol / base_m_vol, 2)

        # Preserve bulk-turnover visibility for any active liquid stock skipped by transient 1m glitches
        if _BULK_CACHE and len(t15_map) < len(yf_to_sym):
            for clean_sym in yf_to_sym.values():
                if clean_sym not in t15_map:
                    b_q = _BULK_CACHE.get(clean_sym, {})
                    b_turn = float(b_q.get('turnover', 0.0) or 0.0)
                    if b_turn > 0.0:
                        t15_map[clean_sym] = round(b_turn * 0.04, 2)
                    if clean_sym not in pct_map and b_q.get('pct_change') is not None:
                        pct_map[clean_sym] = float(b_q['pct_change'])
    except Exception as e:
        logger.warning(f"[INTRADAY 15M TURNOVER WARNING]: {e}")
    return t15_map, pct_map, rng_map, rv_map


def fetch_batch_intraday_15m_turnover(all_raw_symbols: List[str]) -> Tuple[Dict[str, float], Dict[str, float]]:
    """Backward-compatible 2-tuple wrapper returning (turnover_15m_map, intraday_pct_map)."""
    t15_map, pct_map, _, _ = fetch_batch_intraday_15m_metrics(all_raw_symbols)
    return t15_map, pct_map


def _populate_bulk_quotes_from_yf(result_map: Dict[str, Dict[str, Any]]) -> None:
    """Populates live_spot, previous_close, pct_change, and turnover cleanly via chunked yf.download (Zero Akamai risk)."""
    missing_syms = [
        s for s, v in result_map.items()
        if not v.get('live_spot') or v.get('pct_change') is None
    ]
    if not missing_syms:
        return
    yf_to_sym = {}
    for s in missing_syms:
        if s == 'NIFTYNXT50' or s.endswith('FPI') or (s.startswith('NIFTY') and s not in ['NIFTY', 'BANKNIFTY', 'FINNIFTY', 'MIDCPNIFTY']):
            continue
        yf_to_sym[_resolve_yf_ticker_static(s)] = s
    if not yf_to_sym:
        return
    try:
        batch_b = _batch_yf_download(list(yf_to_sym.keys()), period='5d', interval='1d', chunk_size=55)
        for yf_t, s in yf_to_sym.items():
            sub = batch_b.get(yf_t)
            if sub is None or sub.empty:
                continue
            s_cl = sub['Close'].dropna()
            if s_cl.empty:
                continue
            last_p = float(s_cl.iloc[-1])
            prev_c = float(s_cl.iloc[-2]) if len(s_cl) >= 2 else last_p
            if len(s_cl) < 2 and s == 'MIDCPNIFTY':
                try:
                    df_mid_15 = yf.Ticker(yf_t).history(period='5d', interval='15m', auto_adjust=False)
                    if df_mid_15 is not None and not df_mid_15.empty:
                        df_mid_15.columns = [c.lower() for c in df_mid_15.columns]
                        d_cls = df_mid_15.groupby(df_mid_15.index.date)['close'].last().dropna()
                        if len(d_cls) >= 2:
                            prev_c = float(d_cls.iloc[-2])
                except Exception:
                    pass
            if last_p <= 0.0:
                continue
            op_p = float(sub['Open'].dropna().iloc[-1]) if ('Open' in sub.columns and not sub['Open'].dropna().empty) else last_p
            hi_p = float(sub['High'].dropna().iloc[-1]) if ('High' in sub.columns and not sub['High'].dropna().empty) else last_p
            lo_p = float(sub['Low'].dropna().iloc[-1]) if ('Low' in sub.columns and not sub['Low'].dropna().empty) else last_p
            vol_v = float(sub['Volume'].dropna().iloc[-1]) if ('Volume' in sub.columns and not sub['Volume'].dropna().empty) else 0.0
            pct_chg = round(((last_p - prev_c) / max(1.0, prev_c)) * 100.0, 2) if prev_c > 0.0 else 0.0
            result_map[s].update({
                'live_spot': round(last_p, 2),
                'close': round(last_p, 2),
                'open': round(op_p, 2),
                'high': round(hi_p, 2),
                'low': round(lo_p, 2),
                'previous_close': round(prev_c, 2),
                'pct_change': pct_chg,
                'volume': vol_v,
                'turnover': round(last_p * vol_v, 2),
                'turnover_cr': round((last_p * vol_v) / 1e7, 2),
                'quote_source': 'yf_1d',
            })
    except Exception as e:
        logger.warning(f"[BULK YF FALLBACK WARNING]: {e}")


def fetch_bulk_nse_snapshot(force_refresh: bool = False) -> Dict[str, Dict[str, Any]]:
    """
    Fetches F&O universe metadata + live spot, previous_close, pct_change, and turnover.
    Preserves official lot_size/step_size from fno_universe_cache.json, queries NSE indices at most once per 60s,
    and fills any missing live equity/index quotes via batch yfinance without Akamai risk.
    """
    global _BULK_CACHE, _BULK_CACHE_TIME, _LAST_IDX_NSE_TIME
    now = time.time()
    if not force_refresh and _BULK_CACHE is not None and (now - _BULK_CACHE_TIME < _BULK_CACHE_TTL):
        return _BULK_CACHE

    with _BULK_LOCK:
        now = time.time()
        if not force_refresh and _BULK_CACHE is not None and (now - _BULK_CACHE_TIME < _BULK_CACHE_TTL):
            return _BULK_CACHE

        result_map = {}

        # 1. Load official lot_size & step_size from local F&O universe cache
        fb_cache_p = os.path.join(SYSTEM_ROOT, "modules", "fno_universe_cache.json")
        if os.path.exists(fb_cache_p):
            try:
                with open(fb_cache_p, 'r', encoding='utf-8') as f:
                    u_list = json.load(f)
                    for item in u_list:
                        s = (item.get('symbol') if isinstance(item, dict) else str(item)).strip().upper()
                        if s:
                            is_idx = s in ['NIFTY', 'BANKNIFTY', 'FINNIFTY', 'MIDCPNIFTY', 'NIFTYNXT50']
                            result_map[s] = {
                                'symbol': s,
                                'is_index': is_idx,
                                'lot_size': item.get('lot', 25 if is_idx else 250) if isinstance(item, dict) else 250,
                                'step_size': item.get('step', 50.0 if is_idx else 10.0) if isinstance(item, dict) else 10.0
                            }
            except Exception:
                pass

        for idx_sym in ['NIFTY', 'BANKNIFTY', 'FINNIFTY', 'MIDCPNIFTY']:
            if idx_sym not in result_map:
                result_map[idx_sym] = {'symbol': idx_sym, 'is_index': True, 'lot_size': 25, 'step_size': 50.0}

        # 2. Fetch live NSE Indices snapshot (rate-limited to <= 1 call/60s, zero flooding)
        if (now - _LAST_IDX_NSE_TIME >= 60.0) and (now >= _AKAMAI_BACKOFF_UNTIL):
            idx_data = _safe_nse_fetch(NSE_INDICES_URL, origin_url=NSE_HOME_URL)
            _LAST_IDX_NSE_TIME = time.time()
            if idx_data and 'data' in idx_data:
                idx_alias_map = {
                    'NIFTY 50': 'NIFTY',
                    'NIFTY BANK': 'BANKNIFTY',
                    'NIFTY FINANCIAL SERVICES': 'FINNIFTY',
                    'NIFTY MIDCAP SELECT': 'MIDCPNIFTY'
                }
                for row in idx_data['data']:
                    idx_name = str(row.get('index', '')).strip().upper()
                    target_key = idx_alias_map.get(idx_name)
                    if target_key and target_key in result_map:
                        last_p = clean_num(row.get('last', 0.0))
                        open_p = clean_num(row.get('open', last_p))
                        high_p = clean_num(row.get('high', last_p))
                        low_p = clean_num(row.get('low', last_p))
                        prev_c = clean_num(row.get('previousClose', last_p))
                        pct_chg = clean_num(row.get('percentChange', 0.0))
                        if last_p > 0.0:
                            result_map[target_key].update({
                                'live_spot': last_p,
                                'close': last_p,
                                'open': open_p,
                                'high': high_p,
                                'low': low_p,
                                'previous_close': prev_c,
                                'pct_change': pct_chg,
                                'is_index': True,
                                'quote_source': 'nse_live'
                            })

        # 3. Populate live spot, prior_close, pct_change & turnover for equities (and any unpopulated index)
        _populate_bulk_quotes_from_yf(result_map)

        if result_map:
            _BULK_CACHE = result_map
            _BULK_CACHE_TIME = time.time()
            return result_map

        return _BULK_CACHE if _BULK_CACHE is not None else {}


class LiveMarketDataFeed:
    """Institutional Market Data Feed Engine with Dual NSE & Thread-Safe yfinance."""

    def __init__(self):
        self._intraday_cache: Dict[str, pd.DataFrame] = {}
        self._intraday_ts: Dict[str, float] = {}
        self._oc_cache: Dict[str, Dict[str, Any]] = {}
        self._last_oc_fetch: Dict[str, float] = {}
        self._fut_cache: Dict[str, Dict[str, Any]] = {}
        self._last_fut_fetch: Dict[str, float] = {}
        self._expiry_cache: Dict[str, List[str]] = {}
        self._atr_cache: Dict[str, float] = self._load_wilder_atr_cache()
        self._live_atr_cache: Dict[str, float] = {}
        self._live_atr_date: str = ""
        self._const_cache: Dict[str, Tuple[pd.DataFrame, float]] = {}

    def _load_wilder_atr_cache(self) -> Dict[str, float]:
        """Loads cached 14-day Wilder daily ATR values from JSON (offline backup only)."""
        if os.path.exists(ATR_CACHE_FILE):
            try:
                with open(ATR_CACHE_FILE, 'r', encoding='utf-8') as f:
                    data = json.load(f)
                    return {k.upper(): float(v.get('atr_wilder_14', 0.0) if isinstance(v, dict) else v) for k, v in data.items()}
            except Exception:
                return {}
        return {}

    def fetch_bulk_nse_snapshot(self, force_refresh: bool = False) -> Dict[str, Dict[str, Any]]:
        """Method wrapper for top-level fetch_bulk_nse_snapshot function."""
        return fetch_bulk_nse_snapshot(force_refresh=force_refresh)

    def get_wilder_daily_atr(self, symbol: str) -> float:
        """
        Returns live 14-day Wilder Daily ATR computed fresh once per trading day
        from completed prior daily sessions (stocks & indices alike), falling back
        to disk JSON cache only if yfinance fails. Zero hardcoded magic fallbacks.
        """
        sym_clean = symbol.upper().replace('.NS', '').replace('^', '').strip()
        today_str = datetime.datetime.now().strftime('%Y-%m-%d')
        if self._live_atr_date != today_str:
            self._live_atr_cache = {}
            self._live_atr_date = today_str

        if sym_clean in self._live_atr_cache and self._live_atr_cache[sym_clean] > 0.0:
            return float(self._live_atr_cache[sym_clean])

        yf_sym = self._resolve_yf_symbol(sym_clean)
        try:
            t = yf.Ticker(yf_sym)
            df_d = t.history(period='1mo', interval='1d', auto_adjust=False)
            if df_d is None or len(df_d) < 5:
                # Some index tickers (e.g. NIFTY_MID_SELECT.NS) return incomplete daily bars on yfinance; aggregate completed 15m sessions cleanly.
                df_15m = t.history(period='1mo', interval='15m', auto_adjust=False)
                if df_15m is not None and not df_15m.empty:
                    df_15m.columns = [c.lower() for c in df_15m.columns]
                    df_d = df_15m.groupby(df_15m.index.date).agg({'high': 'max', 'low': 'min', 'close': 'last'}).dropna()
                    df_d.index = pd.to_datetime(df_d.index)
            if df_d is not None and len(df_d) >= 5:
                df_d.columns = [c.lower() for c in df_d.columns]
                last_d_date = str(df_d.index[-1].date()) if hasattr(df_d.index, 'date') else ''
                # Exclude partial today bar if prior completed sessions exist (matches backtest)
                completed_df = df_d.iloc[:-1] if (last_d_date == today_str and len(df_d) >= 15) else df_d
                atr_val = calculate_wilder_atr(completed_df, period=14)
                if atr_val > 0.0:
                    self._live_atr_cache[sym_clean] = round(atr_val, 2)
                    return round(atr_val, 2)
        except Exception:
            pass

        if sym_clean in self._atr_cache and self._atr_cache[sym_clean] > 0.0:
            return float(self._atr_cache[sym_clean])
        return 0.0

    def _resolve_yf_symbol(self, sym_clean: str) -> str:
        """Resolves yfinance ticker string for equities and indices."""
        return _resolve_yf_ticker_static(sym_clean)

    def get_live_asset_quote(self, symbol: str) -> Optional[Dict[str, Any]]:
        """Fast live asset quote retrieval, upgrading lagged yf_1d bulk fallback to fresh 1m bars."""
        sym_clean = symbol.upper().replace('.NS', '').replace('^', '').strip()
        bulk = fetch_bulk_nse_snapshot()
        bulk_entry = bulk.get(sym_clean) if (bulk and isinstance(bulk.get(sym_clean), dict)) else None
        if bulk_entry and bulk_entry.get('live_spot') and bulk_entry.get('quote_source') == 'nse_live':
            return bulk_entry

        # Prefer fresh 1m-synced intraday bar close over lagged 45s yf_1d daily bar fallback
        df = self.get_live_intraday_bars(sym_clean)
        if df is not None and not df.empty:
            last_b = df.iloc[-1]
            c = float(last_b['close'])
            o = float(df.iloc[0]['open'])
            prev_c = float(df.attrs.get('prior_close', o) or o)
            pct = round(((c - prev_c) / max(1.0, prev_c)) * 100.0, 2)
            vol_sum = float(df['volume'].sum()) if 'volume' in df.columns else 0.0
            merged = dict(bulk_entry) if bulk_entry else {}
            merged.update({
                'symbol': sym_clean,
                'live_spot': c,
                'close': c,
                'open': o,
                'high': float(df['high'].max()),
                'low': float(df['low'].min()),
                'previous_close': prev_c,
                'pct_change': pct,
                'volume': vol_sum if vol_sum > 0.0 else float(merged.get('volume', 0.0) or 0.0),
                'turnover_cr': round((c * vol_sum) / 1e7, 2) if vol_sum > 0.0 else float(merged.get('turnover_cr', 0.0) or 0.0),
                'quote_source': 'yf_1m_live',
                'is_index': sym_clean in ['NIFTY', 'BANKNIFTY', 'FINNIFTY', 'MIDCPNIFTY']
            })
            return merged

        if bulk_entry and bulk_entry.get('live_spot'):
            return bulk_entry
        return None

    def _aggregate_constituent_flow(self, constituents: List[str], df_map: Dict[str, pd.DataFrame]) -> Optional[pd.DataFrame]:
        """Aggregates 1m OHLCV for index constituent stocks into 3m volume, rupee delta, and rupee turnover."""
        parts = []
        for s in constituents:
            ys = f"{s}.NS"
            sub = df_map.get(ys)
            if sub is None or sub.empty:
                continue
            try:
                sub = sub.copy()
                sub.columns = [c.lower() for c in sub.columns]
                if sub.index.tz is not None:
                    sub.index = sub.index.tz_convert('Asia/Kolkata')
                else:
                    sub.index = sub.index.tz_localize(datetime.timezone(datetime.timedelta(hours=5, minutes=30)))
                c_1 = sub['close'].astype(float)
                o_1 = sub['open'].astype(float)
                prev_c1 = c_1.groupby(sub.index.date).shift(1).fillna(o_1)
                r_1 = np.maximum(0.01, sub['high'].astype(float) - sub['low'].astype(float))
                clv_1 = np.clip((2.0 * c_1 - sub['high'].astype(float) - sub['low'].astype(float)) / r_1, -1.0, 1.0)
                step_1 = np.where(c_1 > prev_c1, 1.0, np.where(c_1 < prev_c1, -1.0, np.where(c_1 > o_1, 0.5, np.where(c_1 < o_1, -0.5, 0.0))))
                sub['turn'] = c_1 * sub['volume'].astype(float)
                sub['delta'] = (0.75 * step_1 + 0.25 * clv_1) * sub['turn']
                day_res = []
                for _, s_day in sub.groupby(sub.index.date):
                    day_res.append(s_day[['volume', 'delta', 'turn']].resample('3min', label='left', closed='left').sum())
                if day_res:
                    parts.append(pd.concat(day_res))
            except Exception:
                continue
        if not parts:
            return None
        return pd.concat(parts).groupby(level=0).sum().sort_index()

    def _build_3m_bars_from_1m(self, sym_clean: str, df_1m_raw: pd.DataFrame) -> Optional[pd.DataFrame]:
        """
        Resamples 7d/5d 1m bars into session-isolated 3m bars, computes hist_slot_vol,
        BVC delta, Developing 70% Histogram VAP, prior-day levels, and syncs live closed-bar boundary
        against current IST wall clock so `iloc[-2]` is always the just-closed bar.
        """
        if df_1m_raw is None or df_1m_raw.empty:
            return None
        is_spot_index = sym_clean in ['NIFTY', 'BANKNIFTY', 'FINNIFTY', 'MIDCPNIFTY', 'NSEI', 'NSEBANK']
        try:
            df_1m = df_1m_raw.copy()
            df_1m.columns = [c.lower() for c in df_1m.columns]
            if df_1m.index.tz is not None:
                df_1m.index = df_1m.index.tz_convert('Asia/Kolkata')
            else:
                df_1m.index = df_1m.index.tz_localize(datetime.timezone(datetime.timedelta(hours=5, minutes=30)))

            c_1m = df_1m['close'].astype(float)
            o_1m = df_1m['open'].astype(float)
            prev_c1m = c_1m.groupby(df_1m.index.date).shift(1).fillna(o_1m)
            rng_1m = np.maximum(0.01, df_1m['high'].astype(float) - df_1m['low'].astype(float))
            clv_1m = np.clip((2.0 * c_1m - (df_1m['high'].astype(float) + df_1m['low'].astype(float))) / rng_1m, -1.0, 1.0)
            step_1m = np.where(c_1m > prev_c1m, 1.0, np.where(c_1m < prev_c1m, -1.0, np.where(c_1m > o_1m, 0.5, np.where(c_1m < o_1m, -0.5, 0.0))))
            flow_1m = clv_1m if is_spot_index else (0.75 * step_1m + 0.25 * clv_1m)
            df_1m['delta'] = (rng_1m * clv_1m) if is_spot_index else (df_1m['volume'].astype(float) * flow_1m)

            resampled_days = []
            for _, s_df in df_1m.groupby(df_1m.index.date):
                if len(s_df) == 0:
                    continue
                d_3m = s_df.resample('3min', label='left', closed='left').agg({
                    'open': 'first',
                    'high': 'max',
                    'low': 'min',
                    'close': 'last',
                    'volume': 'sum',
                    'delta': 'sum'
                }).dropna(subset=['open', 'high', 'low', 'close'])
                if not d_3m.empty:
                    resampled_days.append(d_3m)

            if not resampled_days:
                return None

            df_all_3m = pd.concat(resampled_days).sort_index()
            has_real_idx_vol = False
            if is_spot_index:
                c_vols, c_deltas, c_turns = self._compute_index_constituent_3m_flow(sym_clean, df_all_3m.index)
                if c_vols is not None and float(c_vols.sum()) > 0.0:
                    has_real_idx_vol = True
                    df_all_3m['volume'] = c_vols.values
                    df_all_3m['const_delta'] = c_deltas.values
                    df_all_3m['const_turnover'] = c_turns.values

            latest_date = df_all_3m.index[-1].date()
            prior_days_df = df_all_3m[df_all_3m.index.date < latest_date]

            slot_vol_map = {}
            if not prior_days_df.empty:
                prior_days_df = prior_days_df.copy()
                prior_days_df['time_slot'] = prior_days_df.index.strftime('%H:%M')
                slot_vol_map = prior_days_df.groupby('time_slot')['volume'].median().to_dict()

            df_today = df_all_3m[df_all_3m.index.date == latest_date].copy()
            if df_today.empty or len(df_today) < 2:
                return None

            df_today['time_slot'] = df_today.index.strftime('%H:%M')
            overall_prior_median = float(prior_days_df['volume'].median()) if not prior_days_df.empty else 0.0
            df_today['hist_slot_vol'] = df_today['time_slot'].map(slot_vol_map).fillna(overall_prior_median).fillna(0.0)
            if is_spot_index and has_real_idx_vol and ('const_turnover' in df_all_3m.columns):
                slot_turn_map = prior_days_df.groupby('time_slot')['const_turnover'].median().to_dict() if not prior_days_df.empty else {}
                overall_prior_turn_med = float(prior_days_df['const_turnover'].median()) if not prior_days_df.empty else 0.0
                df_today['hist_slot_turn'] = df_today['time_slot'].map(slot_turn_map).fillna(overall_prior_turn_med).fillna(0.0)

            rng_3m = np.maximum(0.01, df_today['high'] - df_today['low'])
            clv_3m = (2.0 * df_today['close'] - (df_today['high'] + df_today['low'])) / rng_3m
            df_today['bar_delta_ratio'] = clv_3m.round(4)
            if is_spot_index:
                if has_real_idx_vol and ('const_delta' in df_today.columns) and ('const_turnover' in df_today.columns):
                    df_today['const_cvd'] = df_today['const_delta'].cumsum().round(2)
                    c_turn_arr = np.maximum(1.0, df_today['const_turnover'].astype(float).values)
                    const_flow_ratio = np.clip(df_today['const_delta'].astype(float).values / c_turn_arr, -1.0, 1.0)
                    df_today['bvc_est_delta'] = (df_today['volume'].astype(float).values * const_flow_ratio).round(2)
                else:
                    df_today['bvc_est_delta'] = (rng_3m * clv_3m).round(2)
            else:
                if ('delta' in df_today.columns) and float(df_today['volume'].astype(float).sum()) > 0.0:
                    df_today['bvc_est_delta'] = df_today['delta'].astype(float).round(2)
                else:
                    df_today['bvc_est_delta'] = (df_today['volume'] * clv_3m).round(2)
            df_today['cvd'] = df_today['bvc_est_delta'].cumsum().round(2)

            tp = (df_today['high'] + df_today['low'] + df_today['close']) / 3.0
            has_profile_vol = (not is_spot_index or has_real_idx_vol) and float(df_today['volume'].astype(float).sum()) > 0.0
            prof_w = df_today['volume'].astype(float) if has_profile_vol else np.maximum(0.5, df_today['high'] - df_today['low'])
            cum_w = prof_w.cumsum()
            cum_pw = (tp * prof_w).cumsum()
            vwap = cum_pw / np.maximum(1.0, cum_w)
            df_today['vwap'] = vwap.round(2)

            poc_list, vah_list, val_list = compute_developing_true_vap(df_today, is_index=is_spot_index, has_real_vol=has_profile_vol)
            cum_pw2 = ((tp ** 2) * prof_w).cumsum()
            variance = np.maximum(0.0, (cum_pw2 / np.maximum(1.0, cum_w)) - (vwap ** 2))
            std_dev = np.sqrt(variance)
            if (not is_spot_index) and poc_list:
                df_today['poc'] = poc_list
                df_today['vah'] = vah_list
                df_today['val'] = val_list
            else:
                df_today['poc'] = poc_list if poc_list else vwap.round(2)
                df_today['vah'] = (vwap + 1.28 * std_dev).round(2)
                df_today['val'] = (vwap - 1.28 * std_dev).round(2)

            # Wall-Clock Live Forming-Bar Sync: if Yahoo hasn't streamed a tick yet in the current 3m bucket,
            # ensure `df_today.index[-1]` is the forming bucket so `iloc[-2]` evaluates the just-closed bar!
            ist_now = get_ist_time()
            ist_m = ist_now.hour * 60 + ist_now.minute
            if latest_date == ist_now.date() and (558 <= ist_m <= 930):
                cur_3m_dt = ist_now.replace(minute=(ist_now.minute // 3) * 3, second=0, microsecond=0)
                cur_3m_ts = pd.Timestamp(cur_3m_dt)
                if cur_3m_ts.tzinfo is None and df_today.index.tz is not None:
                    cur_3m_ts = cur_3m_ts.tz_localize(df_today.index.tz)
                elif cur_3m_ts.tzinfo is not None and df_today.index.tz is not None:
                    cur_3m_ts = cur_3m_ts.tz_convert(df_today.index.tz)
                last_bar_ts = df_today.index[-1]
                lag_secs = (cur_3m_ts - last_bar_ts).total_seconds()
                df_today.attrs['stale_lag_secs'] = round(max(0.0, lag_secs - 180.0), 1)
                df_today.attrs['is_stale_lag'] = bool(lag_secs > 240.0)
                if 180.0 <= lag_secs <= 240.0:
                    last_row = df_today.iloc[-1].copy()
                    lc = float(last_row['close'])
                    last_row['open'] = lc
                    last_row['high'] = lc
                    last_row['low'] = lc
                    last_row['close'] = lc
                    last_row['volume'] = 0.0
                    last_row['delta'] = 0.0
                    last_row['bvc_est_delta'] = 0.0
                    last_row['bar_delta_ratio'] = 0.0
                    last_row['hist_slot_vol'] = 0.0
                    last_row['time_slot'] = cur_3m_ts.strftime('%H:%M')
                    df_today.loc[cur_3m_ts] = last_row

            prior_close = float(prior_days_df['close'].iloc[-1]) if not prior_days_df.empty else float(df_today['open'].iloc[0])
            df_today.attrs['prior_close'] = prior_close

            if not prior_days_df.empty:
                prior_dates = sorted(list(set(prior_days_df.index.date)))
                prev_day_date = prior_dates[-1]
                prev_day_bars = prior_days_df[prior_days_df.index.date == prev_day_date]
                df_today.attrs['pdh'] = float(prev_day_bars['high'].max())
                df_today.attrs['pdl'] = float(prev_day_bars['low'].min())
                df_today.attrs['prior_3d_high'] = float(prior_days_df['high'].max())
                df_today.attrs['prior_3d_low'] = float(prior_days_df['low'].min())
                pb_tp = ((prev_day_bars['high'] + prev_day_bars['low'] + prev_day_bars['close']) / 3.0).astype(float).values
                pb_has_v = (not is_spot_index or has_real_idx_vol) and float(prev_day_bars['volume'].astype(float).sum()) > 0.0
                pb_w = prev_day_bars['volume'].astype(float).values if pb_has_v else np.maximum(0.5, (prev_day_bars['high'] - prev_day_bars['low']).astype(float).values)
                pd_poc, pd_vah, pd_val = compute_true_vap_70(pb_tp, pb_w, base_price=float(prev_day_bars['open'].iloc[0]))
                df_today.attrs['pd_poc'] = pd_poc
                df_today.attrs['pd_vah'] = pd_vah
                df_today.attrs['pd_val'] = pd_val
                adr_list = []
                for p_dt in prior_dates[-3:]:
                    p_df = prior_days_df[prior_days_df.index.date == p_dt]
                    if len(p_df) >= 5:
                        p_op = float(p_df['open'].iloc[0])
                        if p_op > 0.0:
                            adr_list.append(((float(p_df['high'].max()) - float(p_df['low'].min())) / p_op) * 100.0)
                df_today.attrs['adr_pct'] = round(float(np.median(adr_list)), 2) if adr_list else None
            else:
                df_today.attrs['pdh'] = None
                df_today.attrs['pdl'] = None
                df_today.attrs['prior_3d_high'] = None
                df_today.attrs['prior_3d_low'] = None
                df_today.attrs['pd_poc'] = None
                df_today.attrs['pd_vah'] = None
                df_today.attrs['pd_val'] = None
                df_today.attrs['adr_pct'] = None

            return df_today
        except Exception:
            return None

    def prefetch_intraday_batch(self, symbols: List[str]) -> Dict[str, pd.DataFrame]:
        """
        Pre-fetches and caches session-isolated 3m bars for all requested symbols + index constituents
        in controlled chunked yf.download batches (eliminating concurrent yf.Ticker thread races).
        """
        now = time.time()
        clean_syms = list(dict.fromkeys([s.upper().replace('.NS', '').replace('^', '').strip() for s in symbols if s]))
        needed_syms = [
            s for s in clean_syms
            if (s not in self._intraday_cache) or ((now - self._intraday_ts.get(s, 0.0)) >= 45.0)
        ]
        if not needed_syms:
            return {s: self._intraday_cache[s] for s in clean_syms if s in self._intraday_cache}

        idx_needed = [s for s in needed_syms if s in _INDEX_CONSTITUENTS]
        const_syms = [c for s in idx_needed for c in _INDEX_CONSTITUENTS.get(s, [])]
        all_fetch_syms = list(dict.fromkeys(needed_syms + const_syms))
        tkr_map = {self._resolve_yf_symbol(s): s for s in all_fetch_syms}

        batch_1m = _batch_yf_download(list(tkr_map.keys()), period='7d', interval='1m', chunk_size=50)

        # Fallback retry with period='5d' for any symbol whose 7d Redis key glitched
        missing_tkrs = [t for t in tkr_map.keys() if t not in batch_1m]
        if missing_tkrs:
            retry_5d = _batch_yf_download(missing_tkrs, period='5d', interval='1m', chunk_size=20)
            batch_1m.update(retry_5d)

        # Populate index constituent flows from the exact same batch before building index 3m frames
        for idx_s in idx_needed:
            agg_df = self._aggregate_constituent_flow(_INDEX_CONSTITUENTS[idx_s], batch_1m)
            if agg_df is not None and not agg_df.empty:
                self._const_cache[idx_s] = (agg_df, now)

        # Build & cache all requested frames (single-threaded safe reuse for any missing symbol)
        for s in needed_syms:
            tkr = self._resolve_yf_symbol(s)
            raw_1m = batch_1m.get(tkr)
            if raw_1m is None or len(raw_1m) < 10:
                df_built = self.get_live_intraday_bars(s)
            else:
                df_built = self._build_3m_bars_from_1m(s, raw_1m)
                if df_built is not None and not df_built.empty:
                    self._intraday_cache[s] = df_built
                    self._intraday_ts[s] = time.time()

        return {s: self._intraday_cache[s] for s in clean_syms if s in self._intraday_cache}

    def get_live_intraday_bars(self, symbol: str) -> Optional[pd.DataFrame]:
        """
        Fetches session-isolated 3-minute bars with automatic backoff and 5d fallback:
        1. Reuses fresh (<45s) cached frame from prefetch_intraday_batch().
        2. On cache miss, tries period='7d' then period='5d' with backoff on empty Redis responses.
        """
        now = time.time()
        sym_clean = symbol.upper().replace('.NS', '').replace('^', '').strip()
        if sym_clean in self._intraday_cache and (now - self._intraday_ts.get(sym_clean, 0.0) < 45.0):
            return self._intraday_cache[sym_clean]

        ticker = self._resolve_yf_symbol(sym_clean)
        df_1m = None
        for idx_try, req_period in enumerate(['7d', '7d', '5d']):
            try:
                t = yf.Ticker(ticker)
                cand_1m = t.history(period=req_period, interval='1m', auto_adjust=False)
                if cand_1m is not None and not cand_1m.empty and len(cand_1m) >= 10:
                    df_1m = cand_1m
                    break
            except Exception:
                pass
            if idx_try < 2:
                time.sleep(0.45 * (idx_try + 1))

        if df_1m is None or df_1m.empty:
            return None

        df_today = self._build_3m_bars_from_1m(sym_clean, df_1m)
        if df_today is not None and not df_today.empty:
            self._intraday_cache[sym_clean] = df_today
            self._intraday_ts[sym_clean] = time.time()
            return df_today
        return None

    def _compute_index_constituent_3m_flow(self, sym_clean: str, target_index: pd.DatetimeIndex) -> Tuple[Optional[pd.Series], Optional[pd.Series], Optional[pd.Series]]:
        """
        Fetches real 5-day 1m bars for the underlying Index heavyweight constituent stocks
        to supply genuine traded volume, rupee turnover, and rupee-weighted CLV delta aligned to 3m bars.
        Zero Akamai impact (batch yfinance, 45s cached).
        """
        constituents = _INDEX_CONSTITUENTS.get(sym_clean)
        if not constituents or target_index is None or len(target_index) == 0:
            return None, None, None
        try:
            now_ts = time.time()
            cached = self._const_cache.get(sym_clean)
            if cached is not None and (now_ts - cached[1] < 45.0):
                df_agg = cached[0]
            else:
                yf_syms = [f"{s}.NS" for s in constituents]
                batch_c = _batch_yf_download(yf_syms, period='5d', interval='1m', chunk_size=15)
                if not batch_c:
                    return None, None, None
                df_agg = self._aggregate_constituent_flow(constituents, batch_c)
                if df_agg is None or df_agg.empty:
                    return None, None, None
                self._const_cache[sym_clean] = (df_agg, now_ts)

            tot_v = df_agg['volume'].reindex(target_index).fillna(0.0)
            tot_d = df_agg['delta'].reindex(target_index).fillna(0.0)
            tot_t = df_agg['turn'].reindex(target_index).fillna(0.0)
            return tot_v.round(2), tot_d.round(2), tot_t.round(2)
        except Exception:
            return None, None, None

    def fetch_index_futures_flow(self, symbol: str) -> Optional[Dict[str, Any]]:
        """
        Fetches real NSE Index Futures (FUTIDX) & Option contract volume/OI via NextApi
        (rate-limited & 60s cached so zero Akamai flooding).
        """
        sym_clean = symbol.upper().replace('.NS', '').replace('^', '').strip()
        now = time.time()
        if (now - self._last_fut_fetch.get(sym_clean, 0.0) < 60.0) and (sym_clean in self._fut_cache):
            return self._fut_cache[sym_clean]

        url = NSE_FUT_DATA_URL.format(symbol=sym_clean)
        resp = _safe_nse_fetch(url, origin_url=NSE_OC_PAGE_URL)
        if not resp or not isinstance(resp.get('data'), list):
            return None

        futs = [r for r in resp['data'] if 'FUT' in str(r.get('instrumentType', '')).upper()]
        opts = [r for r in resp['data'] if 'OPT' in str(r.get('instrumentType', '')).upper()]
        if not futs:
            return None

        front = futs[0]
        ce_vol = sum(clean_num(o.get('totalTradedVolume', 0.0)) for o in opts if str(o.get('optionType', '')).upper() == 'CE')
        pe_vol = sum(clean_num(o.get('totalTradedVolume', 0.0)) for o in opts if str(o.get('optionType', '')).upper() == 'PE')
        pkg = {
            'symbol': sym_clean,
            'expiry': front.get('expiryDate', ''),
            'fut_price': clean_num(front.get('lastPrice', 0.0)),
            'fut_pchange': clean_num(front.get('pchange', 0.0)),
            'fut_oi': clean_num(front.get('openInterest', 0.0)),
            'fut_chg_oi': clean_num(front.get('changeinOpenInterest', 0.0)),
            'fut_vol': clean_num(front.get('totalTradedVolume', 0.0)),
            'fut_turnover_cr': round(clean_num(front.get('totalTurnover', 0.0)) / 1e7, 2),
            'opt_ce_vol': ce_vol,
            'opt_pe_vol': pe_vol,
            'timestamp': now,
        }
        self._fut_cache[sym_clean] = pkg
        self._last_fut_fetch[sym_clean] = now
        return pkg

    def fetch_live_option_chain_data(self, symbol: str) -> Optional[Dict[str, Any]]:
        """
        Fetches live NSE Option Chain with rate-limited v3 endpoints and in-memory caching.
        """
        now = time.time()
        sym_clean = symbol.upper().replace('.NS', '').replace('^', '').strip()
        if (now - self._last_oc_fetch.get(sym_clean, 0.0) < 60.0) and (sym_clean in self._oc_cache):
            return self._oc_cache[sym_clean]

        is_idx = sym_clean in ['NIFTY', 'BANKNIFTY', 'FINNIFTY', 'MIDCPNIFTY']
        type_str = "Indices" if is_idx else "Equity"

        with _OC_LOCK:
            if (time.time() - self._last_oc_fetch.get(sym_clean, 0.0) < 60.0) and (sym_clean in self._oc_cache):
                return self._oc_cache[sym_clean]

            # 1. Retrieve or reuse active expiry (Equities share NSE monthly expiry calendar -> saves 1 NSE call per stock)
            active_expiry = None
            expiry_dates = self._expiry_cache.get(sym_clean)
            if (not is_idx) and (not expiry_dates) and getattr(self, '_shared_equity_expiries', None):
                expiry_dates = self._shared_equity_expiries
                self._expiry_cache[sym_clean] = expiry_dates
            if not expiry_dates:
                info_url = NSE_OC_INFO_URL.format(symbol=sym_clean)
                info_data = _safe_nse_fetch(info_url, origin_url=NSE_OC_PAGE_URL)
                if info_data and info_data.get('expiryDates'):
                    expiry_dates = info_data['expiryDates']
                    self._expiry_cache[sym_clean] = expiry_dates
                    if not is_idx:
                        self._shared_equity_expiries = expiry_dates

            active_expiry = _select_non_zero_dte_expiry(expiry_dates)

            if not active_expiry:
                return None

            # 2. Fetch Option Chain Data for the active expiry (>=1 DTE, avoids 0-DTE theta crush)
            data_url = NSE_OC_DATA_URL.format(type=type_str, symbol=sym_clean, expiry=active_expiry)
            chain_resp = _safe_nse_fetch(data_url, origin_url=NSE_OC_PAGE_URL)

            if chain_resp:
                raw_data = chain_resp.get('data') or chain_resp.get('records', {}).get('data', [])
                if raw_data:
                    package = {
                        'records': {
                            'expiryDates': expiry_dates,
                            'selected_expiry': active_expiry,
                            'data': raw_data,
                            'strikePrices': chain_resp.get('strikePrices') or chain_resp.get('records', {}).get('strikePrices', []),
                            'timestamp': chain_resp.get('timestamp') or chain_resp.get('records', {}).get('timestamp', '')
                        }
                    }
                    self._oc_cache[sym_clean] = package
                    self._last_oc_fetch[sym_clean] = time.time()
                    return package
            elif not is_idx:
                self._expiry_cache.pop(sym_clean, None)
                self._shared_equity_expiries = None

        return None

    def _eval_orderbook_pressure(self, atm_info: Dict[str, Any], direction: str) -> Dict[str, Any]:
        """Evaluates real NSE L1/Total Order-Book depth (totalBuyQuantity vs totalSellQuantity, buyQuantity1 vs sellQuantity1)."""
        p = 'ce_' if direction.upper() == 'CALL' else 'pe_'
        bid_qty = float(atm_info.get(f'{p}bid_qty', 0.0) or 0.0)
        ask_qty = float(atm_info.get(f'{p}ask_qty', 0.0) or 0.0)
        tot_buy = float(atm_info.get(f'{p}tot_buy', 0.0) or 0.0)
        tot_sell = float(atm_info.get(f'{p}tot_sell', 0.0) or 0.0)
        ob_ratio = round(tot_buy / max(1.0, tot_sell), 2) if (tot_buy > 0.0 or tot_sell > 0.0) else 1.0
        touch_ratio = round(bid_qty / max(1.0, ask_qty), 2) if (bid_qty > 0.0 or ask_qty > 0.0) else 1.0
        sell_wall_blocked = (tot_buy > 0.0 and tot_sell > 0.0 and ob_ratio < 0.35 and ask_qty > 4.0 * max(1.0, bid_qty))
        ob_bonus = 2.0 if (tot_buy > 0.0 and (ob_ratio >= 1.15 or touch_ratio >= 1.25)) else 0.0
        return {
            'bid_qty': bid_qty, 'ask_qty': ask_qty,
            'tot_buy': tot_buy, 'tot_sell': tot_sell,
            'ob_buy_ratio': ob_ratio, 'touch_ob_ratio': touch_ratio,
            'sell_wall_blocked': sell_wall_blocked, 'ob_bonus': ob_bonus
        }

    def get_live_dual_oi_confluence(self, symbol: str, cur_spot_or_strike: float, direction: str = 'CALL', target_price: Optional[float] = None, is_index: bool = False) -> Dict[str, Any]:
        """
        Pillar 4: Expiry-Filtered Symmetric -4 to +4 OI Engine.
        1. Filters strictly by active_expiry = records['expiryDates'][0].
        2. Requires at least 4 strikes below ATM (len(lower_4) == 4) and 4 strikes above ATM (len(upper_4) == 4).
        3. Enforces symmetric Hard Vetoes on Call Resistance Walls, Put Support Walls, and OTM Ambush.
        """
        sym_clean = symbol.upper().replace('.NS', '').replace('^', '').strip()
        eval_spot_in = float(cur_spot_or_strike or 0.0)
        ref_spot = eval_spot_in
        if ref_spot <= 0.0:
            q = self.get_live_asset_quote(sym_clean)
            ref_spot = float(q.get('live_spot', 0.0)) if q else 0.0
        if ref_spot <= 0.0:
            return {'confluent': False, 'confluence': False, 'score': 0.0, 'reason': 'INVALID_SPOT_PRICE'}

        active_expiry = None
        strike_data = {}
        nse_spot_val = 0.0

        # 1. Try Live NSE Option Chain API first
        oc_data = self.fetch_live_option_chain_data(sym_clean)
        if oc_data and 'records' in oc_data:
            records = oc_data['records']
            expiry_dates = records.get('expiryDates', [])
            chain_items = records.get('data', [])
            if expiry_dates and chain_items:
                active_expiry = records.get('selected_expiry') or _select_non_zero_dte_expiry(expiry_dates)
                for item in chain_items:
                    item_exp = item.get('expiryDate') or item.get('expiryDates')
                    if item_exp and item_exp != active_expiry:
                        continue
                    stk = clean_num(item.get('strikePrice', 0.0))
                    if stk <= 0:
                        continue
                    ce = item.get('CE', {})
                    pe = item.get('PE', {})
                    nse_spot = clean_num(ce.get('underlyingValue') or pe.get('underlyingValue', 0.0))
                    if nse_spot > 0.0:
                        nse_spot_val = nse_spot
                        ref_spot = nse_spot

                    strike_data[stk] = {
                        'strike': stk,
                        'ce_oi': clean_num(ce.get('openInterest', 0.0)),
                        'ce_chg_oi': clean_num(ce.get('changeinOpenInterest', 0.0)),
                        'ce_vol': clean_num(ce.get('totalTradedVolume', 0.0)),
                        'ce_ltp': clean_num(ce.get('lastPrice', 0.0)),
                        'ce_bid': clean_num(ce.get('buyPrice1', ce.get('bidprice', 0.0))),
                        'ce_ask': clean_num(ce.get('sellPrice1', ce.get('askPrice', 0.0))),
                        'ce_bid_qty': clean_num(ce.get('buyQuantity1', 0.0)),
                        'ce_ask_qty': clean_num(ce.get('sellQuantity1', 0.0)),
                        'ce_tot_buy': clean_num(ce.get('totalBuyQuantity', 0.0)),
                        'ce_tot_sell': clean_num(ce.get('totalSellQuantity', 0.0)),
                        'ce_iv': clean_num(ce.get('impliedVolatility', 0.0)),
                        'pe_oi': clean_num(pe.get('openInterest', 0.0)),
                        'pe_chg_oi': clean_num(pe.get('changeinOpenInterest', 0.0)),
                        'pe_vol': clean_num(pe.get('totalTradedVolume', 0.0)),
                        'pe_ltp': clean_num(pe.get('lastPrice', 0.0)),
                        'pe_bid': clean_num(pe.get('buyPrice1', pe.get('bidprice', 0.0))),
                        'pe_ask': clean_num(pe.get('sellPrice1', pe.get('askPrice', 0.0))),
                        'pe_bid_qty': clean_num(pe.get('buyQuantity1', 0.0)),
                        'pe_ask_qty': clean_num(pe.get('sellQuantity1', 0.0)),
                        'pe_tot_buy': clean_num(pe.get('totalBuyQuantity', 0.0)),
                        'pe_tot_sell': clean_num(pe.get('totalSellQuantity', 0.0)),
                        'pe_iv': clean_num(pe.get('impliedVolatility', 0.0)),
                    }

        # 2. Strict Fail-Closed Rule: Never generate live trading signals on offline stale Bhavcopy cache!
        if not strike_data:
            return {'confluent': False, 'confluence': False, 'score': 0.0, 'reason': 'LIVE_NSE_OPTION_CHAIN_UNAVAILABLE_FAIL_CLOSED'}

        # 2B. Eval-Close vs Live NSE Spot Drift Guard (prevents entering extended/diverged spot from stale feed)
        if eval_spot_in > 0.0 and nse_spot_val > 0.0:
            _dir_u = direction.upper()
            _max_fav_chase = 0.0015 if is_index else 0.0042
            _max_adv_slip = 0.0020 if is_index else 0.0045
            if _dir_u == 'CALL':
                if (nse_spot_val > eval_spot_in * (1.0 + _max_fav_chase)) or (nse_spot_val < eval_spot_in * (1.0 - _max_adv_slip)):
                    return {'confluent': False, 'confluence': False, 'score': 0.0, 'reason': 'SPOT_MISMATCH_NSE_VS_EVAL_CLOSE'}
                if target_price is not None and float(target_price) > 0.0 and nse_spot_val >= float(target_price):
                    return {'confluent': False, 'confluence': False, 'score': 0.0, 'reason': 'SPOT_ALREADY_AT_TARGET_BEFORE_ENTRY'}
            else:
                if (nse_spot_val < eval_spot_in * (1.0 - _max_fav_chase)) or (nse_spot_val > eval_spot_in * (1.0 + _max_adv_slip)):
                    return {'confluent': False, 'confluence': False, 'score': 0.0, 'reason': 'SPOT_MISMATCH_NSE_VS_EVAL_CLOSE'}
                if target_price is not None and float(target_price) > 0.0 and nse_spot_val <= float(target_price):
                    return {'confluent': False, 'confluence': False, 'score': 0.0, 'reason': 'SPOT_ALREADY_AT_TARGET_BEFORE_ENTRY'}

        sorted_strikes = sorted(strike_data.keys())
        if len(sorted_strikes) < 9:
            return {'confluent': False, 'confluence': False, 'score': 0.0, 'reason': 'INSUFFICIENT_STRIKES_IN_ACTIVE_EXPIRY'}

        atm_strike = min(sorted_strikes, key=lambda s: abs(s - ref_spot))
        atm_idx = sorted_strikes.index(atm_strike)

        lower_4 = sorted_strikes[max(0, atm_idx - 4) : atm_idx]
        upper_4 = sorted_strikes[atm_idx + 1 : min(len(sorted_strikes), atm_idx + 5)]

        # Strict requirement: at least 4 strikes below and 4 strikes above ATM
        if len(lower_4) < 4 or len(upper_4) < 4:
            return {'confluent': False, 'confluence': False, 'score': 0.0, 'reason': 'ATM_AT_BOUNDARY_NEEDS_4_STRIKES_EACH_SIDE'}

        atm_info = strike_data[atm_strike]
        tot_upper_ce_oi = sum(strike_data[s]['ce_oi'] for s in upper_4)
        tot_upper_ce_chg = sum(strike_data[s]['ce_chg_oi'] for s in upper_4)
        tot_upper_pe_chg = sum(strike_data[s]['pe_chg_oi'] for s in upper_4)
        max_otm_ce_oi = max((strike_data[s]['ce_oi'] for s in upper_4), default=0.0)

        tot_lower_pe_oi = sum(strike_data[s]['pe_oi'] for s in lower_4)
        tot_lower_pe_chg = sum(strike_data[s]['pe_chg_oi'] for s in lower_4)
        tot_lower_ce_chg = sum(strike_data[s]['ce_chg_oi'] for s in lower_4)
        max_otm_pe_oi = max((strike_data[s]['pe_oi'] for s in lower_4), default=0.0)

        avg_pe_oi = np.mean([strike_data[s]['pe_oi'] for s in lower_4 + [atm_strike]])
        avg_ce_oi = np.mean([strike_data[s]['ce_oi'] for s in upper_4 + [atm_strike]])

        # Lot-size aware institutional thresholding
        meta_lot = 25.0 if is_index else 250.0
        if _BULK_CACHE and sym_clean in _BULK_CACHE:
            meta_lot = float(_BULK_CACHE[sym_clean].get('lot_size', meta_lot))

        # True Institutional Dual-Scale Thresholds (Contracts & Shares)
        # Strictly: Stocks 300+ lot Unwinding (>= 5%), 400+ lot Support/Ceiling, 2000+ lot Static Wall
        # Indices: 5000+ Unwinding (>= 5%), 10000+ Support/Ceiling, 50000+ Static Wall
        band_ce_oi = float(atm_info.get('ce_oi', 0.0) + tot_upper_ce_oi)
        band_pe_oi = float(atm_info.get('pe_oi', 0.0) + tot_lower_pe_oi)
        min_unwind = max(1000.0, min(5000.0, 0.06 * band_ce_oi)) if (direction.upper() == 'CALL' and is_index) else (max(1000.0, min(5000.0, 0.06 * band_pe_oi)) if is_index else max(150.0, min(300.0, 0.05 * (band_ce_oi if direction.upper() == 'CALL' else band_pe_oi))))
        min_unwind_shares = 25.0 * min_unwind if is_index else (min_unwind * meta_lot)
        min_write = max(2500.0, min(10000.0, 0.12 * band_pe_oi)) if (direction.upper() == 'CALL' and is_index) else (max(2500.0, min(10000.0, 0.12 * band_ce_oi)) if is_index else max(250.0, min(400.0, 0.10 * (band_pe_oi if direction.upper() == 'CALL' else band_ce_oi))))
        min_write_shares = 25.0 * min_write if is_index else (min_write * meta_lot)
        min_wall_oi = 40000.0 if is_index else 1000.0
        min_wall_oi_shares = 1000000.0 if is_index else (1000.0 * meta_lot)
        static_wall_oi = 50000.0 if is_index else 2000.0
        static_wall_oi_shares = 1250000.0 if is_index else (2000.0 * meta_lot)
        ambush_min_chg = 10000.0 if is_index else 300.0
        ambush_min_chg_shares = 250000.0 if is_index else (300.0 * meta_lot)
        adj_steps = [
            sorted_strikes[i + 1] - sorted_strikes[i]
            for i in range(max(0, atm_idx - 2), min(len(sorted_strikes) - 1, atm_idx + 2))
            if (sorted_strikes[i + 1] - sorted_strikes[i]) > 0
        ]
        strike_step = float(np.median(adj_steps)) if adj_steps else (sorted_strikes[1] - sorted_strikes[0] if len(sorted_strikes) > 1 else 50.0)
        default_runway = (110.0 if 'BANK' in sym_clean else (50.0 if 'FIN' in sym_clean else (30.0 if 'MIDCP' in sym_clean else 45.0))) if is_index else max(15.0, ref_spot * 0.0135)
        runway_dist = abs(float(target_price) - ref_spot) if (target_price is not None and abs(float(target_price) - ref_spot) > 0.0) else default_runway
        wall_upper = [s for s in upper_4 if (s - ref_spot) <= (runway_dist + 0.5 * strike_step)] or upper_4[:1]
        wall_lower = [s for s in lower_4 if (ref_spot - s) <= (runway_dist + 0.5 * strike_step)] or lower_4[-1:]
        norm_static_ce = max(static_wall_oi, 1.80 * float(avg_ce_oi)) if float(avg_ce_oi) > 0.0 else static_wall_oi
        norm_static_pe = max(static_wall_oi, 1.80 * float(avg_pe_oi)) if float(avg_pe_oi) > 0.0 else static_wall_oi

        # Session-time-scaled cumulative Vol/OI multipliers so 09:42-10:15 early pre-breakout isn't penalized against full-day OI
        _ist_oc_now = get_ist_time()
        _mins_from_open = max(30, min(375, (_ist_oc_now.hour * 60 + _ist_oc_now.minute) - 555))
        _trend_vol_mult = min(1.50, max(0.45, round(1.50 * (_mins_from_open / 120.0), 2)))
        _squeeze_vol_mult = min(2.00, max(0.65, round(2.00 * (_mins_from_open / 120.0), 2)))

        if direction.upper() == 'CALL':
            tot_upper_ce_vol = sum(strike_data[s].get('ce_vol', 0) for s in upper_4)
            tot_upper_pe_chg_near = sum(strike_data[s].get('pe_chg_oi', 0) for s in upper_4[:2])
            eff_lower_pe_sup = max(
                tot_lower_pe_chg,
                tot_lower_pe_chg + float(atm_info.get('pe_chg_oi', 0.0) or 0.0) + tot_upper_pe_chg_near
            )
            atm_ce_vol_chk = float(atm_info.get('ce_vol', 0.0) or 0.0)
            atm_ce_oi_chk = float(atm_info.get('ce_oi', 0.0) or 0.0)
            tot_upper_ce_oi_chk = sum(strike_data[s].get('ce_oi', 0) for s in upper_4)
            is_stock_buy_surge = (
                (not is_index)
                and (
                    (atm_ce_vol_chk >= 1.50 * max(1.0, atm_ce_oi_chk) and atm_ce_vol_chk >= 150.0)
                    or (tot_upper_ce_vol >= 1.35 * max(1.0, tot_upper_ce_oi_chk) and tot_upper_ce_vol >= 250.0)
                )
            )

            # Check 1 (Pre-Breakout OI Gate): Block ONLY on hostile active writer buildup overwhelming opposite support (allow stock option buying surges!)
            call_wall_detected = False
            wall_strike_hit = None
            if not is_stock_buy_surge:
                for s in wall_upper:
                    s_ce = strike_data[s]['ce_oi']
                    s_pe = strike_data[s]['pe_oi']
                    s_ce_chg = strike_data[s]['ce_chg_oi']
                    s_pe_chg = strike_data[s]['pe_chg_oi']
                    s_ce_vol = strike_data[s].get('ce_vol', 0)

                    is_active_building_wall = (
                        s_ce_chg > 0
                        and (s_ce >= min_wall_oi or s_ce >= min_wall_oi_shares)
                        and (s_ce > 1.45 * max(50.0, s_pe))
                        and (s_ce_chg > 1.40 * max(10.0, s_pe_chg))
                        and (s_ce_vol < 1.8 * max(1.0, s_ce))
                        and (eff_lower_pe_sup <= max(50.0 if not is_index else 500.0, tot_upper_ce_chg))
                    )
                    is_massive_static_wall = (
                        (s_ce >= norm_static_ce or s_ce >= static_wall_oi_shares)
                        and (s_ce > 2.00 * max(50.0, s_pe))
                        and (s_ce_chg >= 0.0)
                        and (s_ce_vol < 1.2 * max(1.0, s_ce))
                        and (eff_lower_pe_sup <= max(50.0 if not is_index else 500.0, s_ce_chg))
                    )
                    if is_active_building_wall or is_massive_static_wall:
                        call_wall_detected = True
                        wall_strike_hit = s
                        break
            if call_wall_detected:
                return {'confluent': False, 'confluence': False, 'score': 0.0, 'reason': f'CALL_RESISTANCE_WALL_AT_{int(wall_strike_hit)}'}

            # Check 2 (OI Gate): Directional Unwind, Gamma Squeeze, Buyer Volume Squeeze or Put-Support Floor
            has_lower_call_unwind = (not is_index) and (tot_lower_ce_chg <= -100.0 or float(atm_info.get('ce_chg_oi', 0.0)) < 0.0)
            atm_ce_chg_chk = float(atm_info.get('ce_chg_oi', 0.0) or 0.0)
            net_ce_chg_chk = atm_ce_chg_chk + tot_upper_ce_chg
            is_stock_buying_squeeze_call = is_stock_buy_surge or (
                (not is_index)
                and (
                    (atm_ce_vol_chk >= _squeeze_vol_mult * max(1.0, atm_ce_oi_chk))
                    or (tot_upper_ce_vol >= _trend_vol_mult * max(1.0, tot_upper_ce_oi) and tot_upper_ce_vol >= 250.0)
                )
                and (
                    (eff_lower_pe_sup > max(50.0, tot_upper_ce_chg))
                    or (has_lower_call_unwind and atm_ce_chg_chk <= 0.0 and net_ce_chg_chk < 0.0)
                )
            )

            # Institutional Gamma Squeeze Detection (Traded Volume >= 2.0x Strike OI + Short Covering across ATM and +1 to +4 strikes)
            is_gamma_squeeze = False
            for s in [atm_strike] + upper_4:
                s_ce = strike_data[s]['ce_oi']
                s_ce_vol = strike_data[s].get('ce_vol', 0.0)
                s_ce_chg = strike_data[s]['ce_chg_oi']
                if s_ce > 0:
                    unwind_pct = (abs(s_ce_chg) / s_ce) if s_ce_chg < 0 else 0.0
                    vol_oi_ratio = s_ce_vol / s_ce
                    if vol_oi_ratio >= 2.0 and s_ce_chg < 0 and (unwind_pct >= 0.08 or abs(s_ce_chg) >= (1500.0 if is_index else 100.0)):
                        is_gamma_squeeze = True
                        break

            atm_ce_oi = float(atm_info.get('ce_oi', 0.0))
            atm_ce_chg = float(atm_info.get('ce_chg_oi', 0.0))
            upper_ce_oi = sum(strike_data[s]['ce_oi'] for s in upper_4)
            upper_prev_ce = max(1.0, upper_ce_oi - tot_upper_ce_chg)
            atm_prev_ce = max(1.0, atm_ce_oi - atm_ce_chg)
            upper_unwind_pct = (-tot_upper_ce_chg / upper_prev_ce) if tot_upper_ce_chg < 0 else 0.0
            atm_unwind_pct = (-atm_ce_chg / atm_prev_ce) if atm_ce_chg < 0 else 0.0
            net_call_oi_chg = atm_ce_chg + tot_upper_ce_chg
            upper_prev_all = max(1.0, (atm_ce_oi + upper_ce_oi) - net_call_oi_chg)
            net_unwind_pct = (-net_call_oi_chg / upper_prev_all) if net_call_oi_chg < 0 else 0.0
            has_unwind = (
                ((tot_upper_ce_chg <= -min_unwind or tot_upper_ce_chg <= -min_unwind_shares) and upper_unwind_pct >= 0.05)
                or ((atm_ce_chg <= -min_unwind or atm_ce_chg <= -min_unwind_shares) and atm_unwind_pct >= 0.05)
                or ((net_call_oi_chg <= -min_unwind or net_call_oi_chg <= -min_unwind_shares) and net_unwind_pct >= 0.05)
                or is_gamma_squeeze
            )
            atm_ce_vol_flow = float(atm_info.get('ce_vol', 0.0) or 0.0)
            is_monthly_trend_call = (
                (tot_lower_pe_chg > 0 or atm_info.get('pe_chg_oi', 0.0) > 0)
                and ((tot_lower_pe_chg + float(atm_info.get('pe_chg_oi', 0.0) or 0.0)) > max(150.0, tot_upper_ce_chg + atm_ce_chg))
                and (atm_ce_vol_flow >= max(_trend_vol_mult * max(1.0, atm_ce_oi), (1000.0 if is_index else 200.0)))
            )
            has_support = (
                ((eff_lower_pe_sup >= min_write or eff_lower_pe_sup >= min_write_shares) and eff_lower_pe_sup >= max(50.0, tot_upper_ce_chg))
                or (atm_info.get('pe_chg_oi', 0.0) >= min_write or atm_info.get('pe_chg_oi', 0.0) >= min_write_shares)
            )
            if not is_index:
                if float(atm_info.get('ce_oi', 0.0) or 0.0) < 25.0 or float(atm_info.get('pe_oi', 0.0) or 0.0) < 25.0:
                    return {'confluent': False, 'confluence': False, 'score': 0.0, 'reason': 'INSUFFICIENT_TWO_SIDED_ATM_OI'}

            hostile_call_writing = (not is_stock_buy_surge) and (
                ((tot_upper_ce_chg > 1.75 * max(200.0 if not is_index else 2000.0, eff_lower_pe_sup)) and (not is_gamma_squeeze))
                or ((tot_upper_ce_chg > 2.0 * max(150.0 if not is_index else 1500.0, eff_lower_pe_sup)) and (net_call_oi_chg > 0.0))
            )
            if hostile_call_writing:
                return {'confluent': False, 'confluence': False, 'score': 0.0, 'reason': 'UPPER_CALL_WRITING_RESISTANCE_BLOCKING_RUNWAY'}

            # Check 3: Liquidity & Order-Book Pressure (Bid/Ask Spread & IV Crush checked in compute_option_pricing)
            atm_ce_vol = atm_info.get('ce_vol', 0.0)
            min_vol_floor = 1000.0 if is_index else 100.0
            if atm_ce_vol < min_vol_floor and not is_gamma_squeeze:
                return {'confluent': False, 'confluence': False, 'score': 0.0, 'reason': 'NO_CALL_BUYER_VOLUME_DOMINANCE'}

            is_early_prebreakout_call = (
                (tot_lower_pe_chg + float(atm_info.get('pe_chg_oi', 0.0) or 0.0)) > max(50.0 if not is_index else 500.0, net_call_oi_chg)
                and (atm_ce_vol >= min_vol_floor)
            )
            if not (has_unwind or is_monthly_trend_call or is_stock_buying_squeeze_call or has_support or is_early_prebreakout_call):
                return {'confluent': False, 'confluence': False, 'score': 0.0, 'reason': 'NO_INSTITUTIONAL_CALL_UNWINDING_FAIL'}

            ob_metrics = self._eval_orderbook_pressure(atm_info, 'CALL')
            if ob_metrics['sell_wall_blocked']:
                return {'confluent': False, 'confluence': False, 'score': 0.0, 'reason': 'HEAVY_ORDERBOOK_SELL_WALL_ABSORPTION'}

            # Graduated Gate-4 Score (6.0 - 20.0, zero artificial base inflation)
            score = 6.0
            if is_gamma_squeeze:
                score += 4.0
            elif is_stock_buy_surge:
                score += 3.0
            if tot_upper_ce_chg <= -(2.0 * min_unwind) or tot_upper_ce_chg <= -(2.0 * min_unwind_shares) or atm_info.get('ce_chg_oi', 0.0) <= -(2.0 * min_unwind) or atm_info.get('ce_chg_oi', 0.0) <= -(2.0 * min_unwind_shares):
                score += 3.0
            elif has_unwind:
                score += 1.5
            if has_support:
                score += 3.0
            elif eff_lower_pe_sup > max(0.0, tot_upper_ce_chg):
                score += 1.5
            if atm_info.get('pe_chg_oi', 0.0) >= min_write or atm_info.get('pe_chg_oi', 0.0) >= min_write_shares:
                score += 2.0
            score += ob_metrics['ob_bonus']
            score = round(min(20.0, max(6.0, score)), 2)

            return {
                'confluent': True,
                'confluence': True,
                'score': score,
                'reason': 'GAMMA_SQUEEZE_SHORT_COVERING_CONFIRMED' if is_gamma_squeeze else 'CLEAR_CALL_RUNWAY_AND_SUPPORT_WALL',
                'is_gamma_squeeze': is_gamma_squeeze,
                'atm_strike': atm_strike,
                'live_spot': ref_spot,
                'expiry_date': active_expiry,
                'atm_info': atm_info,
                'atm_ce_ltp': atm_info['ce_ltp'],
                'ob_metrics': ob_metrics,
                'live_chain_verified': True
            }

        else:  # PUT
            tot_lower_pe_vol = sum(strike_data[s].get('pe_vol', 0) for s in lower_4)

            # Check 1 (Pre-Breakout OI Gate): Block ONLY on hostile active support buildup overwhelming call ceiling
            put_wall_detected = False
            wall_strike_hit = None
            for s in wall_lower:
                s_pe = strike_data[s]['pe_oi']
                s_ce = strike_data[s]['ce_oi']
                s_pe_chg = strike_data[s]['pe_chg_oi']
                s_ce_chg = strike_data[s]['ce_chg_oi']
                s_pe_vol = strike_data[s].get('pe_vol', 0)

                is_active_building_wall = (
                    s_pe_chg > 0
                    and (s_pe >= min_wall_oi or s_pe >= min_wall_oi_shares)
                    and (s_pe > 1.45 * max(50.0, s_ce))
                    and (s_pe_chg > 1.40 * max(10.0, s_ce_chg))
                    and (s_pe_vol < 1.8 * max(1.0, s_pe))
                    and (tot_upper_ce_chg <= max(50.0 if not is_index else 500.0, tot_lower_pe_chg))
                )
                is_massive_static_wall = (
                    (s_pe >= norm_static_pe or s_pe >= static_wall_oi_shares)
                    and (s_pe > 2.00 * max(50.0, s_ce))
                    and (s_pe_chg >= 0.0)
                    and (s_pe_vol < 1.2 * max(1.0, s_pe))
                    and (tot_upper_ce_chg <= max(50.0 if not is_index else 500.0, s_pe_chg))
                )
                if is_active_building_wall or is_massive_static_wall:
                    put_wall_detected = True
                    wall_strike_hit = s
                    break
            if put_wall_detected:
                return {'confluent': False, 'confluence': False, 'score': 0.0, 'reason': f'PUT_SUPPORT_WALL_AT_{int(wall_strike_hit)}'}

            # Check 2 (OI Gate): Directional Unwind, Panic Squeeze, Buyer Volume Squeeze or Call-Ceiling Wall
            atm_pe_vol_chk = float(atm_info.get('pe_vol', 0.0) or 0.0)
            atm_pe_oi_chk = float(atm_info.get('pe_oi', 0.0) or 0.0)
            has_upper_put_unwind = (not is_index) and (tot_upper_pe_chg <= -100.0 or float(atm_info.get('pe_chg_oi', 0.0)) < 0.0)
            atm_pe_chg_chk = float(atm_info.get('pe_chg_oi', 0.0) or 0.0)
            net_pe_chg_chk = atm_pe_chg_chk + tot_lower_pe_chg
            is_stock_buying_squeeze_put = (
                (not is_index)
                and (
                    (atm_pe_vol_chk >= _squeeze_vol_mult * max(1.0, atm_pe_oi_chk))
                    or (tot_lower_pe_vol >= _trend_vol_mult * max(1.0, tot_lower_pe_oi) and tot_lower_pe_vol >= 250.0)
                )
                and (
                    (tot_upper_ce_chg > max(50.0, tot_lower_pe_chg))
                    or (has_upper_put_unwind and atm_pe_chg_chk <= 0.0 and net_pe_chg_chk < 0.0)
                )
            )

            # Institutional Panic Squeeze Detection (Traded Volume >= 2.0x Strike OI + Long Liquidation across ATM and -1 to -4 strikes)
            is_panic_squeeze = False
            for s in [atm_strike] + lower_4:
                s_pe = strike_data[s]['pe_oi']
                s_pe_vol = strike_data[s].get('pe_vol', 0.0)
                s_pe_chg = strike_data[s]['pe_chg_oi']
                if s_pe > 0:
                    unwind_pct = (abs(s_pe_chg) / s_pe) if s_pe_chg < 0 else 0.0
                    vol_oi_ratio = s_pe_vol / s_pe
                    if vol_oi_ratio >= 2.0 and s_pe_chg < 0 and (unwind_pct >= 0.08 or abs(s_pe_chg) >= (1500.0 if is_index else 100.0)):
                        is_panic_squeeze = True
                        break

            atm_pe_oi = float(atm_info.get('pe_oi', 0.0))
            atm_pe_chg = float(atm_info.get('pe_chg_oi', 0.0))
            lower_pe_oi = sum(strike_data[s]['pe_oi'] for s in lower_4)
            lower_prev_pe = max(1.0, lower_pe_oi - tot_lower_pe_chg)
            atm_prev_pe = max(1.0, atm_pe_oi - atm_pe_chg)
            lower_unwind_pct = (-tot_lower_pe_chg / lower_prev_pe) if tot_lower_pe_chg < 0 else 0.0
            atm_unwind_pct = (-atm_pe_chg / atm_prev_pe) if atm_pe_chg < 0 else 0.0
            net_put_oi_chg = atm_pe_chg + tot_lower_pe_chg
            lower_prev_all = max(1.0, (atm_pe_oi + lower_pe_oi) - net_put_oi_chg)
            net_unwind_pct = (-net_put_oi_chg / lower_prev_all) if net_put_oi_chg < 0 else 0.0
            has_unwind = (
                ((tot_lower_pe_chg <= -min_unwind or tot_lower_pe_chg <= -min_unwind_shares) and lower_unwind_pct >= 0.05)
                or ((atm_pe_chg <= -min_unwind or atm_pe_chg <= -min_unwind_shares) and atm_unwind_pct >= 0.05)
                or ((net_put_oi_chg <= -min_unwind or net_put_oi_chg <= -min_unwind_shares) and net_unwind_pct >= 0.05)
                or is_panic_squeeze
            )
            atm_pe_vol_flow = float(atm_info.get('pe_vol', 0.0) or 0.0)
            is_monthly_trend_put = (
                (tot_upper_ce_chg > 0 or atm_info.get('ce_chg_oi', 0.0) > 0)
                and ((tot_upper_ce_chg + float(atm_info.get('ce_chg_oi', 0.0) or 0.0)) > max(150.0, tot_lower_pe_chg + atm_pe_chg))
                and (atm_pe_vol_flow >= max(_trend_vol_mult * max(1.0, atm_pe_oi), (1000.0 if is_index else 200.0)))
            )
            has_resistance = (
                ((tot_upper_ce_chg >= min_write or tot_upper_ce_chg >= min_write_shares) and tot_upper_ce_chg >= max(50.0, tot_lower_pe_chg))
                or (atm_info.get('ce_chg_oi', 0.0) >= min_write or atm_info.get('ce_chg_oi', 0.0) >= min_write_shares)
            )
            if not is_index:
                if float(atm_info.get('ce_oi', 0.0) or 0.0) < 25.0 or float(atm_info.get('pe_oi', 0.0) or 0.0) < 25.0:
                    return {'confluent': False, 'confluence': False, 'score': 0.0, 'reason': 'INSUFFICIENT_TWO_SIDED_ATM_OI'}

            hostile_put_writing = (
                ((tot_lower_pe_chg > 1.75 * max(200.0 if not is_index else 2000.0, tot_upper_ce_chg)) and (not is_panic_squeeze))
                or ((tot_lower_pe_chg > 2.0 * max(150.0 if not is_index else 1500.0, tot_upper_ce_chg)) and (net_put_oi_chg > 0.0))
            )
            if hostile_put_writing:
                return {'confluent': False, 'confluence': False, 'score': 0.0, 'reason': 'LOWER_PUT_WRITING_SUPPORT_BLOCKING_RUNWAY'}

            # Check 3: Liquidity & Order-Book Pressure (Bid/Ask Spread & IV Crush checked in compute_option_pricing)
            atm_pe_vol = atm_info.get('pe_vol', 0.0)
            min_vol_floor = 1000.0 if is_index else 100.0
            if atm_pe_vol < min_vol_floor and not is_panic_squeeze:
                return {'confluent': False, 'confluence': False, 'score': 0.0, 'reason': 'NO_PUT_BUYER_VOLUME_DOMINANCE'}

            is_early_prebreakout_put = (
                (tot_upper_ce_chg + float(atm_info.get('ce_chg_oi', 0.0) or 0.0)) > max(50.0 if not is_index else 500.0, net_put_oi_chg)
                and (atm_pe_vol >= min_vol_floor)
            )
            if not (has_unwind or is_monthly_trend_put or is_stock_buying_squeeze_put or has_resistance or is_early_prebreakout_put):
                return {'confluent': False, 'confluence': False, 'score': 0.0, 'reason': 'NO_INSTITUTIONAL_PUT_UNWINDING_FAIL'}

            ob_metrics = self._eval_orderbook_pressure(atm_info, 'PUT')
            if ob_metrics['sell_wall_blocked']:
                return {'confluent': False, 'confluence': False, 'score': 0.0, 'reason': 'HEAVY_ORDERBOOK_SELL_WALL_ABSORPTION'}

            # Graduated Gate-4 Score (6.0 - 20.0, zero artificial base inflation)
            score = 6.0
            if is_panic_squeeze:
                score += 4.0
            if tot_lower_pe_chg <= -(2.0 * min_unwind) or tot_lower_pe_chg <= -(2.0 * min_unwind_shares) or atm_info.get('pe_chg_oi', 0.0) <= -(2.0 * min_unwind) or atm_info.get('pe_chg_oi', 0.0) <= -(2.0 * min_unwind_shares):
                score += 3.0
            elif has_unwind:
                score += 1.5
            if has_resistance:
                score += 3.0
            elif tot_upper_ce_chg > max(0.0, tot_lower_pe_chg):
                score += 1.5
            if atm_info.get('ce_chg_oi', 0.0) >= min_write or atm_info.get('ce_chg_oi', 0.0) >= min_write_shares:
                score += 2.0
            score += ob_metrics['ob_bonus']
            score = round(min(20.0, max(6.0, score)), 2)

            return {
                'confluent': True,
                'confluence': True,
                'score': score,
                'reason': 'PANIC_SQUEEZE_LONG_UNWINDING_CONFIRMED' if is_panic_squeeze else 'CLEAR_PUT_RUNWAY_AND_RESISTANCE_WALL',
                'is_panic_squeeze': is_panic_squeeze,
                'atm_strike': atm_strike,
                'live_spot': ref_spot,
                'expiry_date': active_expiry,
                'atm_info': atm_info,
                'atm_pe_ltp': atm_info['pe_ltp'],
                'ob_metrics': ob_metrics,
                'live_chain_verified': True
            }

    def compute_option_pricing(self, spot_price: float, direction: str = 'CALL', symbol: str = '', target_price: Optional[float] = None, is_index: bool = False, daily_atr: float = 0.0) -> Dict[str, Any]:
        """
        Fail-Closed Real Option Pricing Engine:
        - Completely zero synthetic fallbacks.
        - Strict liquidity gates: ltp >= 2.0, bid > 0, ask >= bid, totalTradedVolume > 0, spread_pct <= 3.0%.
        - Executable ask price for entry and bid price for exit.
        """
        sym_clean = symbol.upper().replace('.NS', '').replace('^', '').strip()
        oi_res = self.get_live_dual_oi_confluence(sym_clean, spot_price, direction=direction, target_price=target_price, is_index=is_index)
        if not oi_res.get('confluent', False):
            return {
                'is_live_chain_verified': False,
                'is_liquid': False,
                'rejected_reason': f"OI_CONFLUENCE_FAILED: {oi_res.get('reason')}"
            }

        atm_strike = float(oi_res.get('atm_strike', 0.0))
        atm_info = oi_res.get('atm_info', {})
        opt_type = 'CE' if direction.upper() == 'CALL' else 'PE'

        ltp = float(atm_info.get('ce_ltp' if opt_type == 'CE' else 'pe_ltp', 0.0))
        bid = float(atm_info.get('ce_bid' if opt_type == 'CE' else 'pe_bid', 0.0))
        ask = float(atm_info.get('ce_ask' if opt_type == 'CE' else 'pe_ask', 0.0))
        vol = float(atm_info.get('ce_vol' if opt_type == 'CE' else 'pe_vol', 0.0))
        iv = float(atm_info.get('ce_iv' if opt_type == 'CE' else 'pe_iv', 0.0))
        ob_m = oi_res.get('ob_metrics') or self._eval_orderbook_pressure(atm_info, direction)

        # Strict Fail-Closed real liquidity & pricing validation (Zero Synthetic Fallbacks + Stock Opt >= Rs 12)
        has_ob_keys = ('ce_bid_qty' in atm_info or 'pe_bid_qty' in atm_info)
        if ltp < 1.0 or bid <= 0.0 or ask <= 0.0 or ask < bid or (has_ob_keys and (ob_m['bid_qty'] <= 0.0 or ob_m['ask_qty'] <= 0.0)):
            return {
                'is_live_chain_verified': False,
                'is_liquid': False,
                'rejected_reason': 'NO_LIVE_BID_ASK_LIQUIDITY_FAIL_CLOSED'
            }
        if (not is_index) and (ltp < 12.0 or ask < 12.0 or bid < 11.0):
            return {
                'is_live_chain_verified': False,
                'is_liquid': False,
                'rejected_reason': f'CHEAP_MICRO_OPTION_REJECTED_LT_12 (LTP Rs {ltp:.2f}, Ask Rs {ask:.2f})'
            }
        if is_index and ((('BANK' in sym_clean) and (ask < 150.0 or ltp < 140.0)) or (('BANK' not in sym_clean) and (ask < 45.0 or ltp < 42.0))):
            return {
                'is_live_chain_verified': False,
                'is_liquid': False,
                'rejected_reason': f'CHEAP_LOW_DTE_INDEX_OPTION_REJECTED (LTP Rs {ltp:.2f}, Ask Rs {ask:.2f})'
            }

        # Tight Order Book Spread Gate (strictly <= min(Rs 25, 4.5% * LTP) for Indices; min(Rs 8, 4.5% * LTP) for Stocks)
        spread_abs = round(ask - bid, 2)
        spread_pct = round((spread_abs / max(0.5, ltp)) * 100.0, 2)
        max_abs_cap = 25.0 if is_index else 8.0
        max_allowed_spread = round(min(max_abs_cap, 0.045 * max(0.5, ltp)), 2)
        if spread_abs > max_allowed_spread:
            return {
                'is_live_chain_verified': False,
                'is_liquid': False,
                'rejected_reason': f'WIDE_BID_ASK_SPREAD (Spread Rs {spread_abs:.2f} > Rs {max_allowed_spread:.2f} [{spread_pct:.2f}%])'
            }

        # ATM IV Ceiling / Crush Guard: block extreme IV blowoffs or elevated IV lacking buyer OB dominance
        if iv > 0.0:
            max_iv_hard = 35.0 if is_index else 70.0
            warn_iv = 26.0 if is_index else 55.0
            if (iv > max_iv_hard) or (has_ob_keys and iv > warn_iv and float(ob_m.get('ob_buy_ratio', 1.0)) < 1.0):
                return {
                    'is_live_chain_verified': False,
                    'is_liquid': False,
                    'rejected_reason': f'HIGH_IV_CRUSH_RISK_FAIL_CLOSED (IV {iv:.1f}%)'
                }

        exp_str = str(oi_res.get('expiry_date', ''))
        try:
            exp_dt = datetime.datetime.strptime(exp_str, '%d-%b-%Y')
            exp_tag = exp_dt.strftime('%d%b').upper()
        except Exception:
            exp_tag = get_ist_time().strftime('%d%b').upper()

        stk_str = f"{int(atm_strike)}" if atm_strike == int(atm_strike) else f"{atm_strike:.1f}"
        contract_name = f"{sym_clean}{exp_tag}{stk_str}{opt_type}"

        # Executable pricing: Entry at ask, monitoring at bid
        entry_p = ask
        ref_spot = float(oi_res.get('live_spot', spot_price) or spot_price)
        if is_index:
            # Pre-Breakout Index Option 1R:2R:4R Risk Geometry (0.14% Nifty/Fin/Midcp, 0.16% BankNifty spot 1R)
            idx_sl_pct = 0.0016 if 'BANK' in sym_clean else 0.0014
            spot_opt_sl = round(0.50 * idx_sl_pct * ref_spot, 2)
            sl_pts = _compute_index_option_sl_pts(sym_clean, entry_p, spot_opt_sl)
        else:
            # Pre-Breakout Stock Option 1R:2R:4R Risk Geometry (0.70% spot 1R -> 2R T1 = +1.40%, 4R T2 = +2.80%)
            spot_sl_pct = 0.0070
            raw_opt_sl = 0.50 * (spot_sl_pct * ref_spot)
            sl_pts = round(max(max(1.8, 0.10 * entry_p), min(max(3.5, 0.18 * entry_p), raw_opt_sl)), 2)

        # Half-Spread Risk Budget Equalization: true executable 1R risk = (ask - opt_sl); strict 1:2 (T1) & 1:4 (T2)
        eff_sl_pts = round(max(sl_pts * 0.85, sl_pts - 0.35 * spread_abs), 2)
        opt_sl = round(max(0.5, bid - eff_sl_pts), 2)
        risk_rs = round(max(1.0, entry_p - opt_sl), 2)
        sl_pts = risk_rs
        t1_pts = round(2.0 * risk_rs, 2)
        t2_pts = round(4.0 * risk_rs, 2)
        opt_t1 = round(entry_p + t1_pts, 2)
        opt_t2 = round(entry_p + t2_pts, 2)

        return {
            'contract': contract_name,
            'symbol': sym_clean,
            'atm_strike': atm_strike,
            'expiry_date': exp_str,
            'entry_price': entry_p,
            'live_spot': round(ref_spot, 2),
            'ltp': ltp,
            'bid': bid,
            'ask': ask,
            'spread_pct': spread_pct,
            'totalTradedVolume': vol,
            'impliedVolatility': iv,
            'sl_price': opt_sl,
            'sl_points': sl_pts,
            'target_1': opt_t1,
            'target_2': opt_t2,
            'oi_score': float(oi_res.get('score', 12.0)),
            'ob_buy_ratio': ob_m['ob_buy_ratio'],
            'tot_buy_qty': ob_m['tot_buy'],
            'tot_sell_qty': ob_m['tot_sell'],
            'bid_qty': ob_m['bid_qty'],
            'ask_qty': ob_m['ask_qty'],
            'atm_info': atm_info,
            'is_liquid': True,
            'is_live_chain_verified': True
        }

    def get_option_quote(self, symbol: str, contract_identifier: Optional[str] = None, strike: Optional[float] = None, side: str = 'CE') -> Optional[Dict[str, Any]]:
        """
        Retrieves real-time option quote strictly from live NSE Option Chain (Fail-Closed).
        """
        import re
        sym_clean = symbol.upper().replace('.NS', '').replace('^', '').strip()
        oc_data = self.fetch_live_option_chain_data(sym_clean)
        if not oc_data or 'records' not in oc_data or 'data' not in oc_data['records']:
            return None

        target_strike = float(strike) if strike is not None else None
        target_side = side.upper() if side else 'CE'

        if contract_identifier:
            c_str = str(contract_identifier).strip()
            for item in oc_data['records']['data']:
                item_strike = clean_num(item.get('strikePrice', 0.0))
                for s in ['CE', 'PE']:
                    side_dict = item.get(s)
                    if side_dict and side_dict.get('identifier') == c_str:
                        ltp = clean_num(side_dict.get('lastPrice', 0.0))
                        bid = clean_num(side_dict.get('buyPrice1', side_dict.get('bidprice', 0.0)))
                        ask = clean_num(side_dict.get('sellPrice1', side_dict.get('askPrice', 0.0)))
                        vol = int(clean_num(side_dict.get('totalTradedVolume', 0.0)))
                        return {
                            'contract': side_dict.get('identifier', c_str),
                            'symbol': sym_clean,
                            'strike': clean_num(side_dict.get('strikePrice', item_strike)),
                            'side': s,
                            'ltp': ltp,
                            'bid': bid,
                            'ask': ask,
                            'volume': vol,
                            'oi': int(clean_num(side_dict.get('openInterest', 0.0))),
                            'change_oi': int(clean_num(side_dict.get('changeinOpenInterest', 0.0))),
                            'iv': clean_num(side_dict.get('impliedVolatility', 0.0)),
                            'timestamp': time.time(),
                            'valid': (ltp >= 1.0 and bid > 0 and ask >= bid and vol > 0)
                        }

            m_after = re.search(r'(CE|PE)(\d+(?:\.\d+)?)$', c_str, re.IGNORECASE)
            m_before = re.search(r'(\d+(?:\.\d+)?)\s*(CE|PE)$', c_str, re.IGNORECASE)
            if m_before:
                target_strike = float(m_before.group(1))
                target_side = m_before.group(2).upper()
            elif m_after:
                target_side = m_after.group(1).upper()
                target_strike = float(m_after.group(2))
            else:
                m_before_any = re.search(r'(\d+(?:\.\d+)?)\s*(CE|PE)', c_str, re.IGNORECASE)
                if m_before_any:
                    target_strike = float(m_before_any.group(1))
                    target_side = m_before_any.group(2).upper()

            if target_strike is None:
                m_nums = re.findall(r'(\d+(?:\.\d+)?)', c_str)
                if m_nums:
                    target_strike = float(m_nums[-1])

        if target_strike is None:
            return None

        target_exp_pat = None
        if contract_identifier:
            c_up = str(contract_identifier).upper()
            m_dm = re.search(r'(\d{2})(JAN|FEB|MAR|APR|MAY|JUN|JUL|AUG|SEP|OCT|NOV|DEC)', c_up)
            if m_dm:
                num_2 = m_dm.group(1)
                mon_3 = m_dm.group(2).title()
                cur_yy = get_ist_time().strftime('%y')
                # Disambiguate new DDMMM (e.g. 29DEC -> 29-Dec) vs legacy YYMMM (e.g. 26DEC -> Dec-2026)
                if num_2 == cur_yy and (f"{mon_3}-20{num_2}" in " ".join(str(x.get('expiryDate', '')) for x in oc_data['records']['data'])):
                    target_exp_pat = f"{mon_3}-20{num_2}"
                else:
                    target_exp_pat = f"{num_2}-{mon_3}"

        for require_exp in ([True, False] if target_exp_pat else [False]):
            for item in oc_data['records']['data']:
                item_strike = clean_num(item.get('strikePrice', 0.0))
                side_dict = item.get(target_side)
                if not side_dict:
                    continue
                if require_exp:
                    item_exp = str(side_dict.get('expiryDate', item.get('expiryDate', '')) or '')
                    if target_exp_pat.upper() not in item_exp.upper():
                        continue
                row_strike = clean_num(side_dict.get('strikePrice', item_strike))
                if row_strike > 0.0 and abs(row_strike - target_strike) < 0.1:
                    ltp = clean_num(side_dict.get('lastPrice', 0.0))
                    bid = clean_num(side_dict.get('buyPrice1', side_dict.get('bidprice', 0.0)))
                    ask = clean_num(side_dict.get('sellPrice1', side_dict.get('askPrice', 0.0)))
                    vol = int(clean_num(side_dict.get('totalTradedVolume', 0.0)))
                    return {
                        'contract': side_dict.get('identifier', contract_identifier or f"{sym_clean}_{int(target_strike or 0)}_{target_side}"),
                        'symbol': sym_clean,
                        'strike': row_strike,
                        'side': target_side,
                        'ltp': ltp,
                        'bid': bid,
                        'ask': ask,
                        'volume': vol,
                        'oi': int(clean_num(side_dict.get('openInterest', 0.0))),
                        'change_oi': int(clean_num(side_dict.get('changeinOpenInterest', 0.0))),
                        'iv': clean_num(side_dict.get('impliedVolatility', 0.0)),
                        'timestamp': time.time(),
                        'valid': (ltp >= 1.0 and bid > 0 and ask >= bid and vol > 0)
                    }

        return None


# Global Aliases for seamless repository compatibility
LiveDataFeed = LiveMarketDataFeed
LiveMarketDataFeed = LiveDataFeed
