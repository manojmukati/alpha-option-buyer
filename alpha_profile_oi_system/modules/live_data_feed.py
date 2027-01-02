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
     - Strict filtering by _select_non_zero_dte_expiry(expiry_dates) (DTE >= 2).
     - Mandatory verification of 4 strikes below and 4 strikes above ATM (plus near-ATM 1-strike ITM flow).
     - Symmetrical ratio-based vetoes on Call Resistance Walls, Put Support Walls, and stale OC (>180s).
  3. Fail-Closed Real Option Pricing:
     - Zero synthetic fallbacks.
     - Pure ratio liquidity checks (premium/spot, bid > 0, ask >= bid, vol min, spread % mid, IV > 0, Theta/1R <= 12%/hr).
     - Executable ask price for entry and bid price for exit monitoring.
"""

import os
import sys
import glob
import time
import json
import re
import random
import datetime
import threading
import collections
import logging
import requests
from urllib.parse import quote as _url_quote
try:
    from curl_cffi import requests as cffi_requests
    HAS_CURL_CFFI = True
except ImportError:
    HAS_CURL_CFFI = False
import numpy as np
import pandas as pd
import yfinance as yf
from typing import Dict, Any, Optional, Tuple, List

_INTRADAY_CACHE_LOCK = threading.Lock()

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
NSE_OI_SPURTS_PAGE_URL = "https://www.nseindia.com/market-data/oi-spurts"
NSE_OI_SPURTS_UNDERLYINGS_URL = "https://www.nseindia.com/api/live-analysis-oi-spurts-underlyings"
NSE_OI_SPURTS_CONTRACTS_URL = "https://www.nseindia.com/api/live-analysis-oi-spurts-contracts"

_INDEX_CONSTITUENTS: Dict[str, List[str]] = {
    'NIFTY': ['HDFCBANK', 'ICICIBANK', 'RELIANCE', 'INFY', 'TCS', 'BHARTIARTL', 'SBIN', 'LT', 'AXISBANK', 'KOTAKBANK', 'ITC', 'BAJFINANCE'],
    'BANKNIFTY': ['HDFCBANK', 'ICICIBANK', 'SBIN', 'AXISBANK', 'KOTAKBANK', 'INDUSINDBK', 'FEDERALBNK', 'BANKBARODA', 'PNB', 'AUBANK'],
    'FINNIFTY': ['HDFCBANK', 'ICICIBANK', 'SBIN', 'BAJFINANCE', 'AXISBANK', 'KOTAKBANK', 'BAJAJFINSV', 'SBILIFE', 'HDFCLIFE', 'SHRIRAMFIN'],
    'MIDCPNIFTY': ['COFORGE', 'PERSISTENT', 'INDHOTEL', 'CUMMINSIND', 'POLYCAB', 'FEDERALBNK', 'MAXHEALTH', 'AUROPHARMA', 'MPHASIS', 'VOLTAS'],
}

def get_akamai_status() -> Dict[str, Any]:
    """Returns live Akamai circuit-breaker cooldown status without hiding silent fail-closed blocks."""
    rem = max(0.0, float(_AKAMAI_BACKOFF_UNTIL) - time.monotonic())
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
_COOKIE_TTL = 600.0                     # Reusable session lifespan (10 minutes; cuts cold handshake stalls in half)

def _acquire_nse_request_slot(timeout: float = 120.0) -> bool:
    """
    Hardware-Enforced NSE Rate Gatekeeper:
    - Guarantees minimum 10.0s between any consecutive calls to nseindia.com.
    - Limits outbound requests to <= 6 per rolling 60s window (Akamai safety threshold).
    - Checks 120s Akamai backoff circuit breaker; bypasses to fallback immediately if active.
    - Releases lock while sleeping so concurrent callers immediately see backoff trips.
    """
    global _LAST_NSE_CALL_TIME, _AKAMAI_BACKOFF_UNTIL
    start_wait = time.monotonic()

    while True:
        sleep_for = 0.0
        with _NSE_RATE_LOCK:
            now = time.monotonic()
            if now < _AKAMAI_BACKOFF_UNTIL:
                remaining = _AKAMAI_BACKOFF_UNTIL - now
                logger.warning(f"[AKAMAI SHIELD] Active backoff in effect ({remaining:.1f}s remaining). Bypassing live NSE request to preserve IP reputation.")
                return False

            # Purge timestamps older than 60 seconds
            while _NSE_CALL_TIMESTAMPS and (now - _NSE_CALL_TIMESTAMPS[0] >= 60.0):
                _NSE_CALL_TIMESTAMPS.popleft()

            gap_sleep = 0.0
            if _LAST_NSE_CALL_TIME > 0.0:
                elapsed = now - _LAST_NSE_CALL_TIME
                if elapsed < _MIN_NSE_REQUEST_GAP:
                    gap_sleep = _MIN_NSE_REQUEST_GAP - elapsed

            window_sleep = 0.0
            if len(_NSE_CALL_TIMESTAMPS) >= _MAX_CALLS_PER_MINUTE:
                oldest = _NSE_CALL_TIMESTAMPS[0]
                window_sleep = max(0.0, 60.0 - (now - oldest) + 0.5)

            req_sleep = max(gap_sleep, window_sleep)
            if req_sleep <= 0.0:
                cur_t = time.monotonic()
                _LAST_NSE_CALL_TIME = cur_t
                _NSE_CALL_TIMESTAMPS.append(cur_t)
                return True

            if (now - start_wait) + req_sleep > timeout:
                logger.warning(f"[AKAMAI SHIELD] Rate limiter wait {req_sleep:.1f}s exceeds timeout {timeout:.1f}s. Switching to offline cache.")
                return False

            sleep_for = min(req_sleep, 2.0)

        time.sleep(sleep_for)

def _norm_cdf(x: float) -> float:
    """Standard normal CDF via math.erf (zero scipy dependency)."""
    import math
    return 0.5 * (1.0 + math.erf(float(x) / math.sqrt(2.0)))


def _norm_pdf(x: float) -> float:
    """Standard normal PDF via math.exp (zero scipy dependency)."""
    import math
    return math.exp(-0.5 * float(x) * float(x)) / math.sqrt(2.0 * math.pi)


def compute_trading_dte_frac(now_ist: datetime.datetime, expiry_date: datetime.date) -> float:
    """Fractional trading days to expiry on a consistent 252 trading-day basis (eliminates weekend DTE inflation)."""
    full_days = _trading_days_between(now_ist.date(), expiry_date)
    cur_m = now_ist.hour * 60 + now_ist.minute + now_ist.second / 60.0
    rem_frac = max(0.05, min(1.0, (930.0 - cur_m) / 375.0))
    if full_days <= 0:
        return rem_frac
    return max(0.05, float(full_days - 1) + rem_frac)


def compute_bs_greeks(
    spot: float,
    strike: float,
    dte_days: float,
    iv_pct: float,
    direction: str,
    rate: float = 0.065,
    forward_price: Optional[float] = None,
) -> Dict[str, float]:
    """Forward-adjusted Black-76 Delta, Gamma & Theta-per-trading-day (252 trading-day basis)."""
    import math
    if spot <= 0.0 or strike <= 0.0 or iv_pct <= 0.0 or dte_days <= 0.0:
        return {'delta': 0.0, 'theta_per_day': 0.0, 'gamma': 0.0}
    t = max(0.05, float(dte_days)) / 252.0
    sigma = float(iv_pct) / 100.0
    sqrt_t = math.sqrt(t)
    denom = sigma * sqrt_t
    if denom <= 1e-6:
        return {'delta': 0.0, 'theta_per_day': 0.0, 'gamma': 0.0}
    fwd = float(forward_price) if (forward_price and forward_price > 0.0) else (float(spot) * math.exp(rate * t))
    disc = math.exp(-rate * t)
    d1 = (math.log(fwd / float(strike)) + 0.5 * sigma * sigma * t) / denom
    nd1 = _norm_cdf(d1)
    pdf_d1 = _norm_pdf(d1)
    if str(direction).upper().strip() == 'CALL':
        delta = max(0.0, min(1.0, disc * nd1))
    else:
        delta = max(0.0, min(1.0, disc * (1.0 - nd1)))
    gamma = disc * pdf_d1 / max(1e-6, fwd * denom)
    theta_annual = (fwd * disc * pdf_d1 * sigma) / max(1e-6, 2.0 * sqrt_t)
    theta_per_day = max(0.0, theta_annual / 252.0)
    return {'delta': delta, 'theta_per_day': theta_per_day, 'gamma': gamma}


def compute_bs_option_delta(spot: float, strike: float, dte_days: float, iv_pct: float, direction: str, rate: float = 0.065) -> float:
    """Computes forward-adjusted Black-76 option Delta magnitude (0.0..1.0) on trading-day basis."""
    return compute_bs_greeks(spot, strike, dte_days, iv_pct, direction, rate=rate)['delta']


def _load_optional_nse_holidays() -> set:
    """Loads optional user-maintained NSE holiday ISO dates from config/nse_holidays.json (empty set if absent)."""
    hol_path = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'config', 'nse_holidays.json')
    out = set()
    if os.path.exists(hol_path):
        try:
            with open(hol_path, 'r', encoding='utf-8') as f:
                data = json.load(f)
            if isinstance(data, list):
                for item in data:
                    try:
                        out.add(datetime.datetime.strptime(str(item).strip(), '%Y-%m-%d').date())
                    except ValueError:
                        continue
        except Exception:
            pass
    return out


def _trading_days_between(start_d: datetime.date, end_d: datetime.date) -> int:
    """Counts NSE trading sessions strictly after start_d up to and including end_d (skips weekends & configured holidays)."""
    if end_d <= start_d:
        return 0
    holidays = _load_optional_nse_holidays()
    cur = start_d + datetime.timedelta(days=1)
    cnt = 0
    while cur <= end_d:
        if cur.weekday() < 5 and cur not in holidays:
            cnt += 1
        cur += datetime.timedelta(days=1)
    return cnt


def _select_non_zero_dte_expiry(expiry_dates: List[str], min_dte: int = 2) -> Optional[str]:
    """Selects the nearest expiry (chronologically sorted) with >= min_dte trading days to avoid 0/1-DTE theta & gamma crush."""
    if not expiry_dates:
        return None
    ist_today_d = get_ist_time().date()
    parsed = []
    for exp_cand in expiry_dates:
        s_cand = str(exp_cand).strip()
        for fmt in ('%d-%b-%Y', '%d-%m-%Y'):
            try:
                edt = datetime.datetime.strptime(s_cand, fmt).date()
                if _trading_days_between(ist_today_d, edt) >= int(min_dte):
                    parsed.append((edt, exp_cand))
                break
            except ValueError:
                continue
    if not parsed:
        return None
    parsed.sort(key=lambda pair: pair[0])
    return parsed[0][1]


def _compute_index_option_sl_pts(sym_clean: str, entry_p: float, spot_opt_sl: float, eff_delta: float = 0.675, ref_spot: float = 0.0) -> float:
    """Pure ratio-based index option 1R SL points scaled to entry premium [8%, 22%] and delta*spot."""
    entry_f = max(0.0, float(entry_p or 0.0))
    if entry_f <= 0.0:
        return 0.0
    d_ok = float(eff_delta) if (0.50 <= float(eff_delta) <= 0.85) else 0.675
    max_spot_pct = 0.0035 if 'BANK' in sym_clean else 0.0030
    floor_pct = 0.08
    max_pct = 0.22
    raw_sl = float(spot_opt_sl or 0.0)
    if ref_spot and float(ref_spot) > 0.0:
        raw_sl = min(raw_sl, d_ok * max_spot_pct * float(ref_spot))
    return round(max(entry_f * floor_pct, min(entry_f * max_pct, raw_sl)), 2)


def _get_oc_timestamp_age_secs(records: Dict[str, Any]) -> Optional[float]:
    """Returns age in seconds of NSE Option Chain records['timestamp'] relative to current IST time, or None if invalid/prior-day."""
    if not isinstance(records, dict):
        return None
    ts_str = str(records.get('timestamp') or '').strip()
    if not ts_str:
        return None
    parsed_ts = None
    for fmt in ('%d-%b-%Y %H:%M:%S', '%d-%b-%Y %H:%M'):
        try:
            parsed_ts = datetime.datetime.strptime(ts_str, fmt)
            break
        except Exception:
            continue
    if parsed_ts is None:
        return None
    ist_now_oc = get_ist_time()
    if parsed_ts.date() != ist_now_oc.date():
        return None
    ist_naive_oc = ist_now_oc.replace(tzinfo=None)
    return float((ist_naive_oc - parsed_ts).total_seconds())


def _is_oc_timestamp_fresh(records: Dict[str, Any], max_age_secs: float = 180.0) -> bool:
    """Fail-closed NSE Option Chain freshness check (rejects empty, unparseable, prior-day, future-skewed, or stale timestamps)."""
    age_secs = _get_oc_timestamp_age_secs(records)
    if age_secs is None:
        return False
    ist_now_oc = get_ist_time()
    ist_m_oc = ist_now_oc.hour * 60 + ist_now_oc.minute
    if (555 <= ist_m_oc <= 930) and (age_secs > float(max_age_secs) or age_secs < -60.0):
        return False
    return True


def _expiry_matches_hint(exp_val: Any, hint_val: Any) -> bool:
    """Exact/anchored expiry match: '05-DEC' matches '05-DEC-2026' (never '15-DEC-2026'); '29-DEC-2026' matches exact year."""
    ek = _expiry_key(exp_val)
    hk = _expiry_key(hint_val)
    if not ek or not hk:
        return False
    if len(hk) == 5 and hk[2] == '-':  # 'DD-MM' unlikely after _expiry_key
        return ek.startswith(hk + '-')
    if re.fullmatch(r'\d{1,2}-[A-Z]{3}', hk):
        d_part, m_part = hk.split('-')
        return ek.startswith(f"{int(d_part):02d}-{m_part}-")
    if re.fullmatch(r'\d{1,2}-[A-Z]{3}-\d{4}', hk):
        d_part, m_part, y_part = hk.split('-')
        return ek == f"{int(d_part):02d}-{m_part}-{y_part}"
    return ek == hk


def _same_3m_bucket(ts_a: float, ts_b: float) -> bool:
    """Returns True if two epoch timestamps belong to the same 3-minute IST candle bucket."""
    if ts_a <= 0.0 or ts_b <= 0.0:
        return False
    tz_ist = datetime.timezone(datetime.timedelta(hours=5, minutes=30))
    da = datetime.datetime.fromtimestamp(ts_a, tz=datetime.timezone.utc).astimezone(tz_ist)
    db = datetime.datetime.fromtimestamp(ts_b, tz=datetime.timezone.utc).astimezone(tz_ist)
    return (da.date() == db.date()) and ((da.hour * 60 + da.minute) // 3 == (db.hour * 60 + db.minute) // 3)


def get_ist_time() -> datetime.datetime:
    """Returns current datetime in Asia/Kolkata timezone."""
    utc_now = datetime.datetime.now(datetime.timezone.utc)
    ist_tz = datetime.timezone(datetime.timedelta(hours=5, minutes=30))
    return utc_now.astimezone(ist_tz)


def _expiry_key(val) -> str:
    """Normalises '29-Dec-2026' and '29-12-2026' to one comparable form ('29-DEC-2026')."""
    s = str(val or '').strip()
    for fmt in ('%d-%b-%Y', '%d-%m-%Y'):
        try:
            return datetime.datetime.strptime(s, fmt).strftime('%d-%b-%Y').upper()
        except ValueError:
            continue
    return s.upper()

def clean_num(val, default=0.0):
    """Safely parses finite float from raw data strings or numbers, handling Indian number units (K, L/Lakhs, Cr/Crores)."""
    if val is None or isinstance(val, bool):
        return default
    if isinstance(val, (int, float, np.integer, np.floating)):
        fv = float(val)
        return fv if np.isfinite(fv) else default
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
                out = num * 1e3
            elif unit in ['L', 'LAC', 'LAKH', 'LAKHS']:
                out = num * 1e5
            elif unit in ['CR', 'CRORE', 'CRORES']:
                out = num * 1e7
            elif unit in ['M', 'MN']:
                out = num * 1e6
            elif unit in ['B', 'BN']:
                out = num * 1e9
            else:
                out = num
            return float(out) if np.isfinite(out) else default
        out = float(s)
        return float(out) if np.isfinite(out) else default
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
    global _GLOBAL_SESSION, _LAST_COOKIE_TIME, _AKAMAI_BACKOFF_UNTIL, _LAST_NSE_CALL_TIME
    with _SESSION_LOCK:
        if time.monotonic() < _AKAMAI_BACKOFF_UNTIL:
            return None
        now = time.time()
        if _GLOBAL_SESSION is None or (now - _LAST_COOKIE_TIME > _COOKIE_TTL):
            if HAS_CURL_CFFI:
                sess = cffi_requests.Session(impersonate='chrome120')
                base_headers = {
                    'User-Agent': 'Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/120.0.0.0 Safari/537.36',
                    'Accept': 'text/html,application/xhtml+xml,application/xml;q=0.9,image/avif,image/webp,*/*;q=0.8',
                    'Accept-Language': 'en-US,en;q=0.9',
                }
            else:
                sess = requests.Session()
                base_headers = dict(_get_next_headers())
            sess.headers.update(base_headers)
            try:
                if _acquire_nse_request_slot(timeout=120.0):
                    r1 = sess.get(NSE_HOME_URL, timeout=10)
                    if r1.status_code in [401, 403, 429]:
                        logger.warning(f"[AKAMAI SHIELD] Handshake HTTP {r1.status_code} on home page. Engaging 120s backoff.")
                        with _NSE_RATE_LOCK:
                            _AKAMAI_BACKOFF_UNTIL = time.monotonic() + 120.0
                        _GLOBAL_SESSION = None
                        _LAST_COOKIE_TIME = 0.0
                        try:
                            sess.close()
                        except Exception:
                            pass
                        return None
                    if r1.status_code == 200:
                        if not _acquire_nse_request_slot(timeout=120.0):
                            logger.warning("[AKAMAI SHIELD] Handshake step-2 rate-limit slot unavailable; aborting session build.")
                            try:
                                sess.close()
                            except Exception:
                                pass
                            _GLOBAL_SESSION = None
                            _LAST_COOKIE_TIME = 0.0
                            return None
                        step2_headers = dict(base_headers)
                        step2_headers['Referer'] = NSE_HOME_URL
                        step2_headers['Sec-Fetch-Site'] = 'same-origin'
                        r2 = sess.get(NSE_OC_PAGE_URL, headers=step2_headers, timeout=10)
                        if r2.status_code in [401, 403, 429]:
                            logger.warning(f"[AKAMAI SHIELD] Handshake HTTP {r2.status_code} on option-chain page. Engaging 120s backoff.")
                            with _NSE_RATE_LOCK:
                                _AKAMAI_BACKOFF_UNTIL = time.monotonic() + 120.0
                            _GLOBAL_SESSION = None
                            _LAST_COOKIE_TIME = 0.0
                            try:
                                sess.close()
                            except Exception:
                                pass
                            return None
                        if r2.status_code == 200:
                            _GLOBAL_SESSION = sess
                            _LAST_COOKIE_TIME = time.time()
                        else:
                            logger.warning(f"[AKAMAI SHIELD] Option-chain handshake HTTP {r2.status_code}; not caching cookie-less session.")
                            try:
                                sess.close()
                            except Exception:
                                pass
                            _GLOBAL_SESSION = None
                            _LAST_COOKIE_TIME = 0.0
                    else:
                        logger.warning(f"[AKAMAI SHIELD] Home handshake HTTP {r1.status_code}; not caching cookie-less session.")
                        try:
                            sess.close()
                        except Exception:
                            pass
                        _GLOBAL_SESSION = None
                        _LAST_COOKIE_TIME = 0.0
                else:
                    try:
                        sess.close()
                    except Exception:
                        pass
                    _GLOBAL_SESSION = None
                    _LAST_COOKIE_TIME = 0.0
            except Exception as _hs_err:
                logger.warning(f"[AKAMAI SHIELD] Handshake exception (not caching session): {_hs_err}")
                try:
                    sess.close()
                except Exception:
                    pass
                _GLOBAL_SESSION = None
                _LAST_COOKIE_TIME = 0.0
        return _GLOBAL_SESSION

def _safe_nse_fetch(url: str, origin_url: str = NSE_OC_PAGE_URL, max_retries: int = 2) -> Optional[Dict[str, Any]]:
    """
    Fetches NSE JSON data with strict hardware-spaced rate limiting (10s gap, max 6 req/min)
    and immediate 120s backoff on Akamai 429/403 (never tight-loop retries against Akamai).
    """
    global _LAST_COOKIE_TIME, _GLOBAL_SESSION, _AKAMAI_BACKOFF_UNTIL

    if time.monotonic() < _AKAMAI_BACKOFF_UNTIL:
        logger.warning(f"[AKAMAI SHIELD] Backoff active ({_AKAMAI_BACKOFF_UNTIL - time.monotonic():.1f}s remaining). Bypassing live fetch to protect IP.")
        return None

    for attempt in range(max_retries):
        if time.monotonic() < _AKAMAI_BACKOFF_UNTIL:
            return None
        session = _get_active_session()
        if session is None:
            logger.warning("[AKAMAI SHIELD] Active NSE session unavailable (handshake failed/backoff). Bypassing fetch.")
            return None
        if not _acquire_nse_request_slot(timeout=120.0):
            logger.warning("[AKAMAI SHIELD] Rate limiter slot wait timed out. Live NSE fetch rejected.")
            return None
        if time.monotonic() < _AKAMAI_BACKOFF_UNTIL:
            return None

        headers = {
            'User-Agent': 'Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/120.0.0.0 Safari/537.36',
            'Accept': 'application/json, text/plain, */*',
            'Accept-Language': 'en-US,en;q=0.9',
            'Referer': origin_url,
            'Sec-Fetch-Dest': 'empty',
            'Sec-Fetch-Mode': 'cors',
            'Sec-Fetch-Site': 'same-origin',
        } if HAS_CURL_CFFI else {
            k: v for k, v in dict(session.headers).items()
            if k not in ('Sec-Fetch-User', 'Upgrade-Insecure-Requests')
        }
        if not HAS_CURL_CFFI:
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
                    with _NSE_RATE_LOCK:
                        _AKAMAI_BACKOFF_UNTIL = time.monotonic() + 120.0
                    with _SESSION_LOCK:
                        if _GLOBAL_SESSION is session:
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
                with _NSE_RATE_LOCK:
                    _AKAMAI_BACKOFF_UNTIL = time.monotonic() + 120.0
                with _SESSION_LOCK:
                    if _GLOBAL_SESSION is session:
                        _LAST_COOKIE_TIME = 0.0
                        _GLOBAL_SESSION = None
                return None  # Immediately fail-over to Bhavcopy cache; DO NOT retry!
            else:
                if attempt == max_retries - 1:
                    logger.warning(f"[NSE HTTP STATUS {resp.status_code}]: Exhausted retries.")
                    return None
                logger.warning(f"[NSE HTTP STATUS {resp.status_code}]: Retrying after cooldown...")
                time.sleep(1.0 * (attempt + 1))
        except Exception as e:
            logger.warning(f"[NSE FETCH EXCEPTION]: {e}")
            if attempt == max_retries - 1:
                return None
            time.sleep(1.0 * (attempt + 1))

    return None

def compute_true_vap_70(
    tp_arr: np.ndarray,
    vol_arr: np.ndarray,
    base_price: Optional[float] = None,
    lo_arr: Optional[np.ndarray] = None,
    hi_arr: Optional[np.ndarray] = None,
    n_target_bins: int = 24,
) -> Tuple[float, float, float]:
    """Adaptive-bin 70% Histogram Volume-at-Price (POC, VAH, VAL) distributing bar volume across [low, high] when supplied."""
    if len(tp_arr) == 0:
        return 0.0, 0.0, 0.0
    tp_f = np.asarray(tp_arr, dtype=float)
    vol_f = np.maximum(0.0, np.nan_to_num(np.asarray(vol_arr, dtype=float), nan=0.0, posinf=0.0, neginf=0.0))
    valid_mask = np.isfinite(tp_f) & (tp_f > 0.0) & (vol_f > 0.0)
    if not valid_mask.any():
        fin_mask = np.isfinite(tp_f) & (tp_f > 0.0)
        if not fin_mask.any():
            return 0.0, 0.0, 0.0
        fb = round(float(np.median(tp_f[fin_mask])), 2)
        return fb, fb, fb
    tp_f = tp_f[valid_mask]
    vol_f = vol_f[valid_mask]
    anchor = float(base_price) if (base_price is not None and np.isfinite(float(base_price)) and float(base_price) > 0.0) else float(tp_f[0])
    use_range = (lo_arr is not None and hi_arr is not None and len(lo_arr) == len(valid_mask) and len(hi_arr) == len(valid_mask))
    if use_range:
        lo_f = np.asarray(lo_arr, dtype=float)[valid_mask]
        hi_f = np.asarray(hi_arr, dtype=float)[valid_mask]
        lo_f = np.where(np.isfinite(lo_f) & (lo_f > 0.0), lo_f, tp_f)
        hi_f = np.where(np.isfinite(hi_f) & (hi_f >= lo_f), hi_f, lo_f)
        sess_span = max(float(np.max(hi_f)) - float(np.min(lo_f)), anchor * 0.002)
    else:
        lo_f = tp_f
        hi_f = tp_f
        sess_span = max(float(np.max(tp_f)) - float(np.min(tp_f)), anchor * 0.002)
    bin_sz = max(0.05, sess_span / float(max(12, int(n_target_bins))))
    hist_map: Dict[int, float] = {}
    tot_v = 0.0
    max_v = -1.0
    poc_key = int(round(float(tp_f[0]) / bin_sz))
    for l_i, h_i, wf_raw in zip(lo_f, hi_f, vol_f):
        wf = float(wf_raw)
        k_lo = int(np.floor(float(l_i) / bin_sz))
        k_hi = int(np.floor(float(h_i) / bin_sz))
        span_k = max(1, k_hi - k_lo + 1)
        share = wf / float(span_k)
        for bk in range(k_lo, k_hi + 1):
            nv = hist_map.get(bk, 0.0) + share
            hist_map[bk] = nv
            if nv > max_v:
                max_v = nv
                poc_key = bk
        tot_v += wf
    poc_k, vah_k, val_k = _expand_va_70_contiguous(hist_map, poc_key, tot_v)
    return round((poc_k + 0.5) * bin_sz, 2), round((vah_k + 1.0) * bin_sz, 2), round(val_k * bin_sz, 2)


def _expand_va_70_contiguous(hist: Dict[int, float], poc_key: int, tot_v: float) -> Tuple[int, int, int]:
    """Unified 70% Value Area expansion over contiguous integer bins (0.0 for empty gap bins, symmetric tie-break)."""
    if not hist or tot_v <= 0.0:
        return poc_key, poc_key, poc_key
    min_k = min(hist.keys())
    max_k = max(hist.keys())
    lo_k = hi_k = poc_key
    cum_v = float(hist.get(poc_key, 0.0))
    target_v = 0.70 * float(tot_v)
    while cum_v < target_v and (lo_k > min_k or hi_k < max_k):
        up_avail = hi_k < max_k
        dn_avail = lo_k > min_k
        vu = float(hist.get(hi_k + 1, 0.0)) if up_avail else -1.0
        vd = float(hist.get(lo_k - 1, 0.0)) if dn_avail else -1.0
        if up_avail and (not dn_avail or vu > vd):
            hi_k += 1
            cum_v += vu
        elif dn_avail and (not up_avail or vd > vu):
            lo_k -= 1
            cum_v += vd
        else:
            if up_avail:
                hi_k += 1
                cum_v += vu
            if cum_v < target_v and dn_avail:
                lo_k -= 1
                cum_v += vd
    return poc_key, hi_k, lo_k


def compute_developing_true_vap(df_day: pd.DataFrame, is_index: bool = False, has_real_vol: bool = True, n_target_bins: int = 24) -> Tuple[List[float], List[float], List[float]]:
    """
    Strictly causal bar-by-bar cumulative 70% Histogram (POC, VAH, VAL):
    distributes each bar's volume across [low, high] using an adaptive price-range bin size.
    """
    if df_day is None or df_day.empty:
        return [], [], []
    hi = pd.to_numeric(df_day['high'], errors='coerce').to_numpy(dtype=float)
    lo = pd.to_numeric(df_day['low'], errors='coerce').to_numpy(dtype=float)
    cl = pd.to_numeric(df_day['close'], errors='coerce').to_numpy(dtype=float)
    tp = (hi + lo + cl) / 3.0
    rng_fb = np.maximum(0.05, np.nan_to_num(hi - lo, nan=0.05, posinf=0.05, neginf=0.05))
    if is_index and has_real_vol and ('const_turnover' in df_day.columns):
        ct_clean = np.maximum(0.0, np.nan_to_num(df_day['const_turnover'].astype(float).to_numpy(), nan=0.0, posinf=0.0, neginf=0.0))
        vols = ct_clean if float(ct_clean.sum()) > 0.0 else rng_fb
    elif has_real_vol and 'volume' in df_day.columns:
        v_clean = np.maximum(0.0, np.nan_to_num(df_day['volume'].astype(float).to_numpy(), nan=0.0, posinf=0.0, neginf=0.0))
        vols = v_clean if float(v_clean.sum()) > 0.0 else rng_fb
    else:
        vols = rng_fb
    anchor = float(df_day['open'].astype(float).iloc[0])
    # Causal adaptive bin size (~24 bins per typical 0.6% index / 1.5% stock intraday swing)
    typical_swing_pct = 0.006 if is_index else 0.015
    bin_sz = max(0.05, round(max(1.0, anchor) * typical_swing_pct / float(max(12, int(n_target_bins))), 2))
    hist: Dict[int, float] = {}
    poc_l, vah_l, val_l = [], [], []
    tot_v = 0.0
    max_v = -1.0
    curr_poc = int(np.floor(anchor / bin_sz))
    for tp_i, l_i, h_i, w_i in zip(tp, lo, hi, vols):
        wf = float(w_i)
        if wf > 0.0 and np.isfinite(tp_i) and tp_i > 0.0 and np.isfinite(l_i) and np.isfinite(h_i) and h_i >= l_i:
            k_lo = int(np.floor(float(l_i) / bin_sz))
            k_hi = int(np.floor(float(h_i) / bin_sz))
            span_k = max(1, k_hi - k_lo + 1)
            share = wf / float(span_k)
            for bk in range(k_lo, k_hi + 1):
                nv = hist.get(bk, 0.0) + share
                hist[bk] = nv
                if nv > max_v:
                    max_v = nv
                    curr_poc = bk
            tot_v += wf
        if tot_v <= 0.0 or not hist:
            fb = round(float(tp_i), 2) if (np.isfinite(tp_i) and tp_i > 0.0) else round((curr_poc + 0.5) * bin_sz, 2)
            poc_l.append(fb)
            vah_l.append(fb)
            val_l.append(fb)
            continue
        p_k, h_k, l_k = _expand_va_70_contiguous(hist, curr_poc, tot_v)
        poc_l.append(round((p_k + 0.5) * bin_sz, 2))
        vah_l.append(round((h_k + 1.0) * bin_sz, 2))
        val_l.append(round(l_k * bin_sz, 2))
    return poc_l, vah_l, val_l


def compute_flow_ratio_1m(df_1m: pd.DataFrame, is_spot_index: bool = False) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Single source of truth for proportional 1m flow ratio in [-1, +1] (zero binary +0.05 == +50 tick distortion)."""
    c_1m = pd.to_numeric(df_1m['close'], errors='coerce')
    o_1m = pd.to_numeric(df_1m['open'], errors='coerce')
    h_1m = pd.to_numeric(df_1m['high'], errors='coerce')
    l_1m = pd.to_numeric(df_1m['low'], errors='coerce')
    prev_c1m = c_1m.groupby(df_1m.index.date).shift(1).fillna(o_1m) if hasattr(df_1m.index, 'date') else c_1m.shift(1).fillna(o_1m)
    ok = np.isfinite(c_1m) & np.isfinite(o_1m) & np.isfinite(h_1m) & np.isfinite(l_1m) & np.isfinite(prev_c1m)
    hi = np.where(ok, h_1m.to_numpy(dtype=float), 0.0)
    lo = np.where(ok, l_1m.to_numpy(dtype=float), 0.0)
    cl = np.where(ok, c_1m.to_numpy(dtype=float), 0.0)
    pr = np.where(ok, prev_c1m.to_numpy(dtype=float), 0.0)
    rng_1m = np.where(ok, np.maximum(0.01, hi - lo), 0.0)
    clv_1m = np.where(ok & (hi > lo), np.clip((2.0 * cl - (hi + lo)) / np.maximum(1e-6, hi - lo), -1.0, 1.0), 0.0)
    if is_spot_index:
        return clv_1m, clv_1m, rng_1m
    denom = np.maximum(np.maximum(1e-6, hi - lo), np.maximum(1e-6, np.abs(cl) * 0.0005))
    disp_ratio = np.where(ok, np.clip((cl - pr) / denom, -1.0, 1.0), 0.0)
    flow_1m = np.clip(0.40 * disp_ratio + 0.60 * clv_1m, -1.0, 1.0)
    return flow_1m, clv_1m, rng_1m


def detect_latest_corp_action_date(df: pd.DataFrame, gap_thresh: float = 0.18) -> Optional[datetime.date]:
    """Detects the most recent split / bonus / corporate-action date in an intraday or daily frame
    by scanning explicit `stock splits` > 0 AND consecutive session open-vs-prior-close jumps >= gap_thresh."""
    if df is None or df.empty or (not hasattr(df.index, 'date')):
        return None
    df = df.sort_index()
    corp_dates: List[datetime.date] = []
    cols_lower = {c.lower(): c for c in df.columns}
    if 'stock splits' in cols_lower:
        sp_s = pd.to_numeric(df[cols_lower['stock splits']], errors='coerce').fillna(0.0)
        nz_idx = sp_s[sp_s.abs() > 0.0].index
        if len(nz_idx) > 0:
            corp_dates.extend(list(set(nz_idx.date)))
    op_col = cols_lower.get('open')
    cl_col = cols_lower.get('close')
    if op_col and cl_col:
        sess_dates = sorted(list(set(df.index.date)))
        prev_close_val: Optional[float] = None
        for d_cur in sess_dates:
            g = df[df.index.date == d_cur]
            if g.empty:
                continue
            op_v = float(g[op_col].iloc[0])
            cl_v = float(g[cl_col].iloc[-1])
            if prev_close_val is not None and prev_close_val > 0.0 and op_v > 0.0 and np.isfinite(op_v) and np.isfinite(prev_close_val):
                if abs(op_v - prev_close_val) / prev_close_val >= gap_thresh:
                    corp_dates.append(d_cur)
            if cl_v > 0.0 and np.isfinite(cl_v):
                prev_close_val = cl_v
    return max(corp_dates) if corp_dates else None


def calculate_wilder_atr(df: pd.DataFrame, period: int = 14) -> float:
    """Computes true Wilder's 14-day ATR (drops row 0 missing overnight gap; requires >= period TR bars)."""
    if df is None or len(df) < max(2, period + 1):
        return 0.0
    if hasattr(df.index, 'has_duplicates') and df.index.has_duplicates:
        df = df[~df.index.duplicated(keep='last')]
    df = df.sort_index()
    h = pd.to_numeric(df['high'], errors='coerce')
    l = pd.to_numeric(df['low'], errors='coerce')
    c_prev = pd.to_numeric(df['close'], errors='coerce').shift(1)
    tr = pd.concat([h - l, (h - c_prev).abs(), (l - c_prev).abs()], axis=1).iloc[1:].max(axis=1).dropna()
    if tr.empty:
        return 0.0
    tr_vals = tr.to_numpy(dtype=float)
    tr_vals = tr_vals[np.isfinite(tr_vals) & (tr_vals >= 0.0)]
    if len(tr_vals) < period:
        return 0.0
    atr = float(np.mean(tr_vals[:period]))
    for x in tr_vals[period:]:
        atr = ((atr * (period - 1)) + float(x)) / float(period)
    return atr if (np.isfinite(atr) and atr > 0.0) else 0.0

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
    _EXCLUDED_IDX = {'NIFTY', 'BANKNIFTY', 'FINNIFTY', 'MIDCPNIFTY', 'NIFTYNXT50'}
    for s in all_raw_symbols:
        su = str(s).strip().upper().replace('.NS', '')
        if not su or su in _EXCLUDED_IDX or su.startswith('^') or su.startswith('NIFTY') or su.endswith('FPI'):
            continue
        yf_to_sym[f"{su}.NS"] = su
    if not yf_to_sym:
        return {}
    t_map: Dict[str, float] = {}
    try:
        ist_now_bt = get_ist_time()
        ist_today_bt = ist_now_bt.date()
        is_live_hrs_bt = (555 <= (ist_now_bt.hour * 60 + ist_now_bt.minute) <= 930)
        batch_b = _batch_yf_download(list(yf_to_sym.keys()), period='2d', interval='1d', chunk_size=55)
        for yf_t, clean_sym in yf_to_sym.items():
            sub = batch_b.get(yf_t)
            if sub is None or sub.empty or 'Close' not in sub.columns or 'Volume' not in sub.columns:
                continue
            pair_df = sub[['Close', 'Volume']].dropna()
            if pair_df.empty:
                continue
            if is_live_hrs_bt and hasattr(pair_df.index, 'date') and pair_df.index[-1].date() != ist_today_bt:
                continue
            val = float(pair_df['Close'].iloc[-1]) * float(pair_df['Volume'].iloc[-1])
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
                    for c in ['Open', 'High', 'Low', 'Close', 'Volume', 'Stock Splits']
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
        _req_ohlc = [c for c in ['Open', 'High', 'Low', 'Close'] if c in sub.columns]
        if len(_req_ohlc) < 4:
            return None
        sub = sub.dropna(subset=_req_ohlc).copy()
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
    _EXCLUDED_IDX = {'NIFTY', 'BANKNIFTY', 'FINNIFTY', 'MIDCPNIFTY', 'NIFTYNXT50'}
    for s in all_raw_symbols:
        su = str(s).strip().upper().replace('.NS', '')
        if not su or su in _EXCLUDED_IDX or su.startswith('^') or su.startswith('NIFTY') or su.endswith('FPI'):
            continue
        yf_to_sym[f"{su}.NS"] = su
    if not yf_to_sym:
        return {}, {}, {}, {}

    t15_map: Dict[str, float] = {}
    pct_map: Dict[str, float] = {}
    rng_map: Dict[str, float] = {}
    rv_map: Dict[str, float] = {}
    try:
        ist_today = get_ist_time().date()
        with _BULK_LOCK:
            bulk_snap = dict(_BULK_CACHE) if _BULK_CACHE else {}
        batch_map = _batch_yf_download(list(yf_to_sym.keys()), period='1d', interval='1m', chunk_size=55)
        _ist_today_s = str(ist_today)
        seen_1m_syms = set()
        for yf_t, clean_sym in yf_to_sym.items():
            try:
                sub = batch_map.get(yf_t)
                if sub is None or len(sub) < 3 or 'Volume' not in sub.columns:
                    continue
                if hasattr(sub.index, 'tz'):
                    sub = sub.copy()
                    sub.index = sub.index.tz_convert('Asia/Kolkata') if sub.index.tz is not None else sub.index.tz_localize('Asia/Kolkata')
                    try:
                        sub = sub.between_time('09:15', '15:29')
                    except Exception:
                        pass
                    if sub.index.has_duplicates:
                        sub = sub[~sub.index.duplicated(keep='last')]
                    sub = sub.sort_index()
                    # Pre-market/holiday guard: ignore stale prior-day session returned by period='1d'
                    if sub.empty or sub.index[-1].date() != ist_today:
                        continue
                    sub = sub[sub.index.date == ist_today]
                else:
                    if sub.index.has_duplicates:
                        sub = sub[~sub.index.duplicated(keep='last')]
                    sub = sub.sort_index()
                c_s_all = sub['Close'].dropna()
                if len(c_s_all) < 4:
                    continue
                # Drop still-forming latest 1m bar so intraday liquidity ranking matches closed-bar backtest parity
                _ist_now_1m = get_ist_time()
                _cur_1m_bucket = pd.Timestamp(_ist_now_1m.replace(second=0, microsecond=0))
                if _cur_1m_bucket.tzinfo is None and c_s_all.index.tz is not None:
                    _cur_1m_bucket = _cur_1m_bucket.tz_localize(c_s_all.index.tz)
                elif _cur_1m_bucket.tzinfo is not None and c_s_all.index.tz is not None:
                    _cur_1m_bucket = _cur_1m_bucket.tz_convert(c_s_all.index.tz)
                c_s = c_s_all.iloc[:-1] if (hasattr(c_s_all.index, 'date') and c_s_all.index[-1] >= _cur_1m_bucket) else c_s_all
                v_s = sub['Volume'].reindex(c_s.index).fillna(0.0).clip(lower=0.0)
                if len(c_s) < 3:
                    continue
                seen_1m_syms.add(clean_sym)
                # Wall-clock 15m window (not raw tail(15) rows which overstate on gapped 1m series!)
                _cut_15m = c_s.index[-1] - pd.Timedelta(minutes=14)
                _w15_c = c_s[c_s.index >= _cut_15m]
                _w15_v = v_s.reindex(_w15_c.index).fillna(0.0)
                t15_val = float((_w15_c * _w15_v).sum())
                if np.isfinite(t15_val) and t15_val > 0.0:
                    t15_map[clean_sym] = t15_val
                o_s = sub['Open'].reindex(c_s.index).dropna() if 'Open' in sub.columns else c_s
                op0 = float(o_s.iloc[0]) if not o_s.empty else float(c_s.iloc[0])
                _b_row = bulk_snap.get(clean_sym, {})
                _b_qdate = str(_b_row.get('quote_date') or '')
                if _b_qdate == _ist_today_s or (not _b_qdate and _b_row.get('quote_source') == 'nse_live'):
                    prev_c_bulk = float(_b_row.get('previous_close', 0.0) or 0.0)
                elif _b_qdate and _b_qdate < _ist_today_s:
                    # Lagged prior-day bar: its close IS yesterday's official close (preserves opening gap in ranking!)
                    prev_c_bulk = float(_b_row.get('close', 0.0) or 0.0)
                else:
                    prev_c_bulk = 0.0
                if prev_c_bulk > 0.0:
                    pct_map[clean_sym] = round(((float(c_s.iloc[-1]) - prev_c_bulk) / prev_c_bulk) * 100.0, 2)
                if op0 > 0.0 and 'High' in sub.columns and 'Low' in sub.columns:
                    hi_v = float(sub['High'].reindex(c_s.index).max())
                    lo_v = float(sub['Low'].reindex(c_s.index).min())
                    rng_map[clean_sym] = round(((hi_v - lo_v) / op0) * 100.0, 2)
                # Zero-safe median-to-median surge ratio strictly post-open (>=09:30, excludes 09:15-09:29 spike!)
                _v_nz = v_s.replace(0.0, np.nan)
                _post_open_cut = _v_nz.index[0].normalize() + pd.Timedelta(hours=9, minutes=30)
                _v_base_src = _v_nz[(_v_nz.index >= _post_open_cut) & (_v_nz.index < _cut_15m)].dropna()
                _v_cur = _w15_v.replace(0.0, np.nan).dropna()
                if len(_v_base_src) >= 5 and len(_v_cur) >= 3:
                    _b_med = float(_v_base_src.median())
                    _c_med = float(_v_cur.median())
                    if _b_med > 0.0 and _c_med > 0.0:
                        rv_map[clean_sym] = round(_c_med / _b_med, 2)
            except Exception as _sym_e:
                logger.debug(f"[INTRADAY 15M SKIP] {clean_sym}: {_sym_e}")
                continue

        # Preserve bulk-turnover visibility ONLY during live hours with same-day quote_date (never leak prior-day turnover!)
        _ist_now_obj = get_ist_time()
        _ist_cur_m = _ist_now_obj.hour * 60 + _ist_now_obj.minute
        if bulk_snap and t15_map and (570 <= _ist_cur_m <= 930) and len(t15_map) < len(yf_to_sym):
            _ist_today_str = str(ist_today)
            _turn_frac = min(1.0, 15.0 / float(max(15, _ist_cur_m - 555)))
            for clean_sym in yf_to_sym.values():
                if clean_sym not in t15_map and clean_sym not in seen_1m_syms:
                    b_q = bulk_snap.get(clean_sym, {})
                    if str(b_q.get('quote_date') or '') != _ist_today_str:
                        continue
                    b_turn = float(b_q.get('turnover', 0.0) or 0.0)
                    if b_turn > 0.0:
                        t15_map[clean_sym] = round(b_turn * _turn_frac, 2)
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
            if sub is None or sub.empty or 'Close' not in sub.columns:
                continue
            sub = sub.loc[sub['Close'].notna()]
            if sub.empty:
                continue
            if sub.index.has_duplicates:
                sub = sub[~sub.index.duplicated(keep='last')]
            sub = sub.sort_index()
            s_cl = sub['Close']
            last_p = float(s_cl.iloc[-1])
            if not np.isfinite(last_p) or last_p <= 0.0:
                continue
            prev_c = float(s_cl.iloc[-2]) if len(s_cl) >= 2 else last_p
            if not np.isfinite(prev_c) or prev_c <= 0.0:
                prev_c = last_p
            if len(s_cl) < 2 and s == 'MIDCPNIFTY':
                try:
                    df_mid_15 = yf.Ticker(yf_t).history(period='5d', interval='15m', auto_adjust=False)
                    if df_mid_15 is not None and not df_mid_15.empty:
                        df_mid_15.columns = [c.lower() for c in df_mid_15.columns]
                        if hasattr(df_mid_15.index, 'tz'):
                            df_mid_15.index = df_mid_15.index.tz_convert('Asia/Kolkata') if df_mid_15.index.tz is not None else df_mid_15.index.tz_localize('Asia/Kolkata')
                        d_cls = df_mid_15.groupby(df_mid_15.index.date)['close'].last().dropna()
                        if len(d_cls) >= 2:
                            prev_c = float(d_cls.iloc[-2])
                except Exception:
                    pass
            if last_p <= 0.0:
                continue
            last_row = sub.iloc[-1]
            op_p = float(last_row['Open']) if ('Open' in sub.columns and pd.notna(last_row.get('Open'))) else last_p
            hi_p = float(last_row['High']) if ('High' in sub.columns and pd.notna(last_row.get('High'))) else last_p
            lo_p = float(last_row['Low']) if ('Low' in sub.columns and pd.notna(last_row.get('Low'))) else last_p
            vol_v = float(last_row['Volume']) if ('Volume' in sub.columns and pd.notna(last_row.get('Volume'))) else 0.0
            pct_chg = round(((last_p - prev_c) / max(1.0, prev_c)) * 100.0, 2) if prev_c > 0.0 else 0.0
            _q_dt_str = str(sub.index[-1].date()) if hasattr(sub.index, 'date') else ''
            _is_today_q = (_q_dt_str == str(get_ist_time().date()))
            _is_split_b = bool((not result_map[s].get('is_index', False)) and prev_c > 0.0 and op_p > 0.0 and (abs(op_p - prev_c) / prev_c >= 0.18))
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
                'quote_date': _q_dt_str,
                'quote_ts': time.time() if _is_today_q else 0.0,
                'quote_source': 'yf_1d',
                'is_split_glitch': _is_split_b,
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

        _idx_default_lots = {'NIFTY': 65, 'BANKNIFTY': 30, 'FINNIFTY': 60, 'MIDCPNIFTY': 120, 'NIFTYNXT50': 25}
        # 1. Load official lot_size & step_size from local F&O universe cache
        fb_cache_p = os.path.join(SYSTEM_ROOT, "modules", "fno_universe_cache.json")
        if os.path.exists(fb_cache_p):
            try:
                with open(fb_cache_p, 'r', encoding='utf-8') as f:
                    u_list = json.load(f)
                    for item in u_list:
                        s = str((item.get('symbol') if isinstance(item, dict) else item) or '').strip().upper()
                        if s:
                            is_idx = s in ['NIFTY', 'BANKNIFTY', 'FINNIFTY', 'MIDCPNIFTY', 'NIFTYNXT50']
                            def_lot = _idx_default_lots.get(s, 65) if is_idx else 250
                            result_map[s] = {
                                'symbol': s,
                                'is_index': is_idx,
                                'lot_size': item.get('lot', def_lot) if isinstance(item, dict) else def_lot,
                                'step_size': item.get('step', 50.0 if is_idx else 10.0) if isinstance(item, dict) else 10.0
                            }
            except Exception:
                pass

        for idx_sym in ['NIFTY', 'BANKNIFTY', 'FINNIFTY', 'MIDCPNIFTY']:
            if idx_sym not in result_map:
                result_map[idx_sym] = {'symbol': idx_sym, 'is_index': True, 'lot_size': _idx_default_lots.get(idx_sym, 65), 'step_size': 100.0 if idx_sym == 'BANKNIFTY' else 50.0}

        # Preserve prior fresh nse_live index quotes on alternating 45s/60s cycles (avoid downgrading to lagged yf_1d!)
        if isinstance(_BULK_CACHE, dict) and (time.time() - _LAST_IDX_NSE_TIME < 60.0):
            for idx_sym in ['NIFTY', 'BANKNIFTY', 'FINNIFTY', 'MIDCPNIFTY']:
                prev_q = _BULK_CACHE.get(idx_sym)
                if isinstance(prev_q, dict) and prev_q.get('quote_source') == 'nse_live' and float(prev_q.get('live_spot', 0.0) or 0.0) > 0.0:
                    result_map[idx_sym].update(prev_q)

        # 2. Fetch live NSE Indices snapshot WITHOUT holding _BULK_LOCK during network/rate-limit sleep!
        _need_idx_fetch = False
        if (now - _LAST_IDX_NSE_TIME >= 60.0) and (time.monotonic() >= _AKAMAI_BACKOFF_UNTIL):
            _LAST_IDX_NSE_TIME = time.time()
            _need_idx_fetch = True

    idx_data = _safe_nse_fetch(NSE_INDICES_URL, origin_url=NSE_HOME_URL) if _need_idx_fetch else None
    with _BULK_LOCK:
        if idx_data and 'data' in idx_data:
            _idx_payload_date = ''
            _raw_idx_ts = str(idx_data.get('timestamp') or '').strip()
            for _itf in ('%d-%b-%Y %H:%M:%S', '%d-%b-%Y %H:%M', '%d-%b-%Y'):
                try:
                    _idx_payload_date = datetime.datetime.strptime(_raw_idx_ts, _itf).strftime('%Y-%m-%d')
                    break
                except Exception:
                    continue
            _ist_today_b = get_ist_time().strftime('%Y-%m-%d')
            _idx_is_today = bool(_idx_payload_date and _idx_payload_date == _ist_today_b)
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
                    open_p = clean_num(row.get('open', last_p), default=last_p)
                    high_p = clean_num(row.get('high', last_p), default=last_p)
                    low_p = clean_num(row.get('low', last_p), default=last_p)
                    prev_c = clean_num(row.get('previousClose', last_p), default=last_p)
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
                            'quote_source': 'nse_live' if _idx_is_today else 'nse_stale',
                            'quote_ts': time.time(),
                            'quote_date': _idx_payload_date,
                            'is_stale_quote': (not _idx_is_today)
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
        self._last_oc_fail: Dict[str, float] = {}
        self._shared_equity_expiries: Optional[List[str]] = None
        self._shared_equity_expiries_date: str = ""
        self._bad_shared_expiry_syms: set = set()
        self._atr_cache: Dict[str, float] = self._load_wilder_atr_cache()
        self._live_atr_cache: Dict[str, float] = {}
        self._live_atr_date: str = ""
        self._const_cache: Dict[str, Tuple[pd.DataFrame, float]] = {}
        self._oc_last_vol_file: str = os.path.join(CONFIG_DIR, "oc_vol_cache.json")
        self._oc_last_vol: Dict[Tuple[str, str, float, str], Tuple[float, float]] = {}
        self._oc_last_src_ts: Dict[Tuple[str, str], str] = {}
        self._oc_last_vol_date: str = ""
        self._load_oc_vol_cache()
        self._oi_spurts_cache: Optional[Dict[str, Any]] = None
        self._oi_spurts_ts: float = 0.0
        self._oi_spurts_prev_file: str = os.path.join(CONFIG_DIR, "oi_spurts_cache.json")
        self._oi_spurts_prev: Dict[str, Tuple[float, float, float]] = {}
        self._oi_spurts_prev_src_ts: str = ""
        self._oi_spurts_prev_date: str = ""
        self._load_oi_spurts_prev()

    def _load_oi_spurts_prev(self) -> None:
        today_s = get_ist_time().strftime('%Y-%m-%d')
        self._oi_spurts_prev_date = today_s
        if not os.path.exists(self._oi_spurts_prev_file):
            return
        try:
            with open(self._oi_spurts_prev_file, 'r', encoding='utf-8') as f:
                raw = json.load(f)
            if raw.get('date') != today_s or not isinstance(raw.get('items'), dict):
                return
            self._oi_spurts_prev_src_ts = str(raw.get('src_ts') or '')
            now_ep = time.time()
            loaded = {}
            for sym_k, vals in raw['items'].items():
                if isinstance(vals, list) and len(vals) == 3 and (now_ep - float(vals[0])) <= 1800.0:
                    loaded[str(sym_k).upper()] = (float(vals[0]), float(vals[1]), float(vals[2]))
            self._oi_spurts_prev = loaded
        except Exception:
            self._oi_spurts_prev = {}

    def _save_oi_spurts_prev(self) -> None:
        try:
            os.makedirs(CONFIG_DIR, exist_ok=True)
            now_ep = time.time()
            items = {
                k: [round(float(v[0]), 2), float(v[1]), float(v[2])]
                for k, v in self._oi_spurts_prev.items()
                if (now_ep - float(v[0])) <= 1800.0
            }
            tmp_p = f"{self._oi_spurts_prev_file}.tmp"
            with open(tmp_p, 'w', encoding='utf-8') as f:
                json.dump({'date': self._oi_spurts_prev_date, 'src_ts': self._oi_spurts_prev_src_ts, 'items': items}, f)
            os.replace(tmp_p, self._oi_spurts_prev_file)
        except Exception:
            pass

    def fetch_oi_spurts_snapshot(self, force_refresh: bool = False) -> Optional[Dict[str, Any]]:
        """
        True full-universe Derivatives-First discovery in just 2 rate-limited NSE calls (60s cached):
          1. live-analysis-oi-spurts-underlyings: ALL ~230 F&O symbols (latestOI, prevOI, changeInOI, avgInOI %, volume, futValue, optValue, premValue, underlyingValue).
          2. live-analysis-oi-spurts-contracts: 4 live buildup/unwinding buckets x 25 contracts (Rise-in-OI-Rise, Rise-in-OI-Slide, Slide-in-OI-Rise, Slide-in-OI-Slide).
        Computes intraday delta_oi & delta_vol velocity vs persisted prior snapshot.
        """
        now = time.time()
        if (not force_refresh) and self._oi_spurts_cache is not None and (now - self._oi_spurts_ts < 60.0):
            return self._oi_spurts_cache
        today_s = get_ist_time().strftime('%Y-%m-%d')
        if self._oi_spurts_prev_date != today_s:
            self._oi_spurts_prev = {}
            self._oi_spurts_prev_date = today_s

        u_resp = _safe_nse_fetch(NSE_OI_SPURTS_UNDERLYINGS_URL, origin_url=NSE_OI_SPURTS_PAGE_URL)
        if not isinstance(u_resp, dict) or not isinstance(u_resp.get('data'), list) or not u_resp['data']:
            return None
        c_resp = _safe_nse_fetch(NSE_OI_SPURTS_CONTRACTS_URL, origin_url=NSE_OI_SPURTS_PAGE_URL)

        underlyings: Dict[str, Dict[str, Any]] = {}
        now_ep = time.time()
        _u_src_ts = str(u_resp.get('timestamp') or '')
        _src_ts_advanced = bool(_u_src_ts and _u_src_ts != self._oi_spurts_prev_src_ts)
        _dirty_prev = False
        for row in u_resp['data']:
            sym = str(row.get('symbol') or '').strip().upper()
            if not sym:
                continue
            lat_oi = clean_num(row.get('latestOI', 0.0))
            prv_oi = clean_num(row.get('prevOI', 0.0))
            chg_oi = clean_num(row.get('changeInOI', 0.0))
            avg_in_oi = clean_num(row.get('avgInOI', 0.0))
            vol = clean_num(row.get('volume', 0.0))
            fut_val = clean_num(row.get('futValue', 0.0))
            opt_val = clean_num(row.get('optValue', 0.0))
            prem_val = clean_num(row.get('premValue', 0.0))
            uval = clean_num(row.get('underlyingValue', 0.0))

            prev_snap = self._oi_spurts_prev.get(sym)
            dt_s = (now_ep - prev_snap[0]) if prev_snap is not None else 0.0
            if prev_snap is not None and 20.0 <= dt_s <= 1800.0 and prev_snap[1] > 0.0 and vol >= prev_snap[2]:
                _dt_min = max(0.33, dt_s / 60.0)
                d_oi = lat_oi - prev_snap[1]
                d_oi_pct_rate = ((d_oi / prev_snap[1]) * 100.0) / _dt_min
                d_vol_rate = (vol - prev_snap[2]) / _dt_min
            else:
                d_oi = 0.0
                d_oi_pct_rate = 0.0
                d_vol_rate = 0.0
            # Advance baseline only when NSE timestamp/OI/vol actually moved (prevents stale poll wiping velocity!)
            _val_moved = (prev_snap is not None) and ((vol > prev_snap[2]) or (lat_oi != prev_snap[1]))
            if prev_snap is None or (dt_s >= 20.0 and vol >= prev_snap[2] and (_src_ts_advanced or _val_moved)):
                self._oi_spurts_prev[sym] = (now_ep, lat_oi, vol)
                _dirty_prev = True

            underlyings[sym] = {
                'symbol': sym,
                'latest_oi': lat_oi,
                'prev_oi': prv_oi,
                'change_in_oi': chg_oi,
                'avg_in_oi_pct': avg_in_oi,
                'volume': vol,
                'fut_value': fut_val,
                'opt_value': opt_val,
                'prem_value': prem_val,
                'underlying_value': uval,
                'intraday_d_oi': round(d_oi, 2),
                'intraday_d_oi_pct_per_min': round(d_oi_pct_rate, 4),
                'intraday_d_vol_per_min': round(d_vol_rate, 2),
                'contract_buckets': [],
                'bull_contract_hits': 0,
                'bear_contract_hits': 0,
                'bull_contract_vol': 0.0,
                'bear_contract_vol': 0.0,
            }
        if _dirty_prev or _src_ts_advanced:
            if _u_src_ts:
                self._oi_spurts_prev_src_ts = _u_src_ts
            self._save_oi_spurts_prev()

        # Map all 4 contract buildup/unwinding buckets onto their underlying symbols
        # RR: Rise-in-OI-Rise (Long Buildup), RS: Rise-in-OI-Slide (Short Buildup / Writing),
        # SR: Slide-in-OI-Rise (Short Covering), SS: Slide-in-OI-Slide (Long Unwinding)
        if isinstance(c_resp, dict) and isinstance(c_resp.get('data'), list):
            for entry in c_resp['data']:
                if not isinstance(entry, dict):
                    continue
                for bkt_name, rows in entry.items():
                    if not isinstance(rows, list):
                        continue
                    b_low = str(bkt_name).lower()
                    for cr in rows:
                        csym = str(cr.get('symbol') or '').strip().upper()
                        if csym not in underlyings:
                            continue
                        opt_tp = str(cr.get('optionType') or '').strip().upper()
                        inst_tp = str(cr.get('instrumentType') or '').strip().upper()
                        c_vol = clean_num(cr.get('volume', 0.0))
                        # Classify directional meaning of contract spurt for the underlying!
                        if 'FUT' in inst_tp or inst_tp in ('STF', 'IDF'):
                            if 'rise-in-oi-rise' in b_low:
                                bias = 'BULL'
                            elif 'rise-in-oi-slide' in b_low:
                                bias = 'BEAR'
                            elif 'slide-in-oi-rise' in b_low:
                                bias = 'BULL_WEAK'
                            else:
                                bias = 'BEAR_WEAK'
                        elif opt_tp == 'CALL' or opt_tp == 'CE':
                            if 'rise-in-oi-rise' in b_low or 'slide-in-oi-rise' in b_low:
                                bias = 'BULL'
                            else:
                                bias = 'BEAR'
                        elif opt_tp == 'PUT' or opt_tp == 'PE':
                            if 'rise-in-oi-slide' in b_low or 'slide-in-oi-slide' in b_low:
                                bias = 'BULL'
                            else:
                                bias = 'BEAR'
                        else:
                            bias = 'NEUTRAL'
                        _opt_lbl = opt_tp if opt_tp not in ('', '-') else 'FUT'
                        u_rec = underlyings[csym]
                        u_rec['contract_buckets'].append(f"{bkt_name}:{_opt_lbl}")
                        if bias == 'BULL':
                            u_rec['bull_contract_hits'] += 2
                            u_rec['bull_contract_vol'] += c_vol
                        elif bias == 'BULL_WEAK':
                            u_rec['bull_contract_hits'] += 1
                            u_rec['bull_contract_vol'] += c_vol * 0.5
                        elif bias == 'BEAR':
                            u_rec['bear_contract_hits'] += 2
                            u_rec['bear_contract_vol'] += c_vol
                        elif bias == 'BEAR_WEAK':
                            u_rec['bear_contract_hits'] += 1
                            u_rec['bear_contract_vol'] += c_vol * 0.5

        pkg = {
            'timestamp': str(u_resp.get('timestamp') or ''),
            'curr_trading_date': str(u_resp.get('currTradingDate') or ''),
            'prev_trading_date': str(u_resp.get('prevTradingDate') or ''),
            'underlyings': underlyings,
            'fetched_epoch': now_ep,
        }
        self._oi_spurts_cache = pkg
        self._oi_spurts_ts = now_ep
        return pkg

    def _load_oc_vol_cache(self) -> None:
        today_s = get_ist_time().strftime('%Y-%m-%d')
        self._oc_last_vol_date = today_s
        if not os.path.exists(self._oc_last_vol_file):
            return
        try:
            with open(self._oc_last_vol_file, 'r', encoding='utf-8') as f:
                raw = json.load(f)
            if raw.get('date') != today_s or not isinstance(raw.get('items'), dict):
                return
            now_ep = time.time()
            loaded = {}
            for k_str, val in raw['items'].items():
                parts = k_str.split('|')
                if len(parts) == 4 and isinstance(val, list) and len(val) == 2:
                    ts_v, vol_v = float(val[0]), float(val[1])
                    if (now_ep - ts_v) <= 600.0 and vol_v >= 0.0:
                        loaded[(parts[0], parts[1], float(parts[2]), parts[3])] = (ts_v, vol_v)
            self._oc_last_vol = loaded
        except Exception:
            self._oc_last_vol = {}

    def _save_oc_vol_cache(self) -> None:
        try:
            os.makedirs(CONFIG_DIR, exist_ok=True)
            now_ep = time.time()
            items = {
                f"{k[0]}|{k[1]}|{k[2]}|{k[3]}": [round(float(v[0]), 2), float(v[1])]
                for k, v in self._oc_last_vol.items()
                if (now_ep - float(v[0])) <= 600.0
            }
            tmp_p = f"{self._oc_last_vol_file}.tmp"
            with open(tmp_p, 'w', encoding='utf-8') as f:
                json.dump({'date': self._oc_last_vol_date, 'items': items}, f)
            os.replace(tmp_p, self._oc_last_vol_file)
        except Exception:
            pass

    def _load_wilder_atr_cache(self) -> Dict[str, float]:
        """Loads cached 14-day Wilder daily ATR values from JSON (offline backup only)."""
        if os.path.exists(ATR_CACHE_FILE):
            try:
                with open(ATR_CACHE_FILE, 'r', encoding='utf-8') as f:
                    data = json.load(f)
                    out_atr = {}
                    for k, v in data.items():
                        try:
                            val = float(v.get('atr_wilder_14', 0.0) if isinstance(v, dict) else v)
                            if np.isfinite(val) and val > 0.0:
                                out_atr[str(k).upper()] = val
                        except Exception:
                            continue
                    return out_atr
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
        today_str = get_ist_time().strftime('%Y-%m-%d')
        if self._live_atr_date != today_str:
            self._live_atr_cache = {}
            self._live_atr_date = today_str

        if sym_clean in self._live_atr_cache and self._live_atr_cache[sym_clean] > 0.0:
            return float(self._live_atr_cache[sym_clean])

        yf_sym = self._resolve_yf_symbol(sym_clean)
        try:
            t = yf.Ticker(yf_sym)
            df_d = t.history(period='3mo', interval='1d', auto_adjust=False)
            if df_d is None or len(df_d) < 5:
                # Some index tickers (e.g. NIFTY_MID_SELECT.NS) return incomplete daily bars on yfinance; aggregate completed 15m sessions cleanly.
                df_15m = t.history(period='1mo', interval='15m', auto_adjust=False)
                if df_15m is not None and not df_15m.empty:
                    df_15m.columns = [c.lower() for c in df_15m.columns]
                    if hasattr(df_15m.index, 'tz'):
                        df_15m.index = df_15m.index.tz_convert('Asia/Kolkata') if df_15m.index.tz is not None else df_15m.index.tz_localize('Asia/Kolkata')
                    df_d = df_15m.groupby(df_15m.index.date).agg({'high': 'max', 'low': 'min', 'close': 'last'}).dropna()
                    df_d.index = pd.to_datetime(df_d.index)
            if df_d is not None and len(df_d) >= 5:
                df_d.columns = [c.lower() for c in df_d.columns]
                if df_d.index.has_duplicates:
                    df_d = df_d[~df_d.index.duplicated(keep='last')]
                df_d = df_d.sort_index()
                last_d_date = str(df_d.index[-1].date()) if hasattr(df_d.index, 'date') else ''
                # Exclude partial today bar if prior completed sessions exist (matches backtest)
                completed_df = df_d.iloc[:-1] if (last_d_date == today_str and len(df_d) >= 2) else df_d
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
        if bulk_entry and bulk_entry.get('live_spot') and bulk_entry.get('quote_source') == 'nse_live' and (time.time() - float(bulk_entry.get('quote_ts', 0.0) or 0.0) < 60.0):
            return dict(bulk_entry)

        # Prefer fresh 1m-synced intraday bar close over lagged yf_1d daily bar fallback
        df = self.get_live_intraday_bars(sym_clean)
        _ist_today_str_q = str(get_ist_time().date())
        if df is not None and not df.empty and not bool(df.attrs.get('is_stale_lag', False)):
            last_b = df.iloc[-1]
            c = float(last_b['close'])
            o = float(df.iloc[0]['open'])
            if np.isfinite(c) and c > 0.0:
                if not (np.isfinite(o) and o > 0.0):
                    o = c
                prev_c = float(df.attrs.get('prior_close', o) or o)
                pct = round(((c - prev_c) / prev_c) * 100.0, 2) if (np.isfinite(prev_c) and prev_c > 0.0) else 0.0
                vol_sum = float(df['volume'].sum()) if 'volume' in df.columns else 0.0
                merged = dict(bulk_entry) if bulk_entry else {}
                _is_idx_q = sym_clean in ['NIFTY', 'BANKNIFTY', 'FINNIFTY', 'MIDCPNIFTY', 'NIFTYNXT50']
                _bar_turn = float((df['close'].astype(float) * df['volume'].astype(float)).sum()) if ('volume' in df.columns and vol_sum > 0.0 and not _is_idx_q) else 0.0
                _t_cr = round(float(df['const_turnover'].sum()) / 1e7, 2) if (_is_idx_q and 'const_turnover' in df.columns and float(df['const_turnover'].sum()) > 0.0) else (round(_bar_turn / 1e7, 2) if _bar_turn > 0.0 else float(merged.get('turnover_cr', 0.0) or 0.0))
                _q_ts_src = self._intraday_ts.get(sym_clean, time.time())
                merged.update({
                    'symbol': sym_clean,
                    'live_spot': c,
                    'close': c,
                    'open': o,
                    'high': float(df['high'].max()),
                    'low': float(df['low'].min()),
                    'previous_close': prev_c if (np.isfinite(prev_c) and prev_c > 0.0) else o,
                    'pct_change': pct,
                    'volume': vol_sum if vol_sum > 0.0 else float(merged.get('volume', 0.0) or 0.0),
                    'turnover': round(_t_cr * 1e7, 2),
                    'turnover_cr': _t_cr,
                    'quote_date': str(df.index[-1].date()) if hasattr(df.index, 'date') else _ist_today_str_q,
                    'quote_ts': _q_ts_src,
                    'quote_source': 'yf_1m_live',
                    'is_stale_quote': bool(df.attrs.get('is_stale_lag', False)),
                    'has_synthetic_forming_bar': bool(df.attrs.get('has_synthetic_forming_bar', False)),
                    'is_index': _is_idx_q
                })
                return merged

        if bulk_entry and bulk_entry.get('live_spot'):
            _be_out = dict(bulk_entry)
            _be_qd = str(_be_out.get('quote_date') or '')
            _be_out['is_stale_quote'] = bool((not _be_qd) or (_be_qd != _ist_today_str_q))
            return _be_out
        return None

    def _aggregate_constituent_flow(self, constituents: List[str], df_map: Dict[str, pd.DataFrame]) -> Optional[pd.DataFrame]:
        """Aggregates 1m OHLCV for index constituent stocks into 3m volume, rupee delta, and rupee turnover.
        Stamps agg_df.attrs['coverage_pct'] so partial downloads never poison the 75s constituent cache."""
        parts = []
        for s in constituents:
            ys = f"{s}.NS"
            sub = df_map.get(ys)
            if sub is None or sub.empty:
                continue
            try:
                sub = sub.copy()
                sub.columns = [c.lower() for c in sub.columns]
                sub = sub.dropna(subset=['open', 'high', 'low', 'close'])
                if sub.empty:
                    continue
                if sub.index.tz is not None:
                    sub.index = sub.index.tz_convert('Asia/Kolkata')
                else:
                    sub.index = sub.index.tz_localize('Asia/Kolkata')
                if sub.index.has_duplicates:
                    sub = sub[~sub.index.duplicated(keep='last')]
                sub = sub.sort_index()
                try:
                    sub = sub.between_time('09:15', '15:29')
                except Exception:
                    pass
                if sub.empty:
                    continue
                flow_1, _, _ = compute_flow_ratio_1m(sub, is_spot_index=False)
                c_1 = sub['close'].astype(float).clip(lower=0.0)
                v_1 = sub['volume'].astype(float).fillna(0.0).clip(lower=0.0) if 'volume' in sub.columns else pd.Series(0.0, index=sub.index)
                sub['volume'] = v_1
                sub['turn'] = c_1 * v_1
                sub['delta'] = flow_1 * sub['turn']
                day_res = []
                for _, s_day in sub.groupby(sub.index.date):
                    day_res.append(s_day[['volume', 'delta', 'turn']].resample('3min', label='left', closed='left').sum())
                if day_res:
                    parts.append(pd.concat(day_res))
            except Exception:
                continue
        if not parts:
            return None
        # Restrict ALL dates to constituents reporting fresh bars on latest session date (prevents 6-vs-10 RVOL collapse!)
        _max_part_dt = max(p.index.max().date() for p in parts if not p.empty)
        _fresh_parts = [p for p in parts if (not p.empty and p.index.max().date() == _max_part_dt)]
        agg_df = pd.concat(_fresh_parts).groupby(level=0).sum().sort_index()
        agg_df.attrs['coverage_pct'] = len(_fresh_parts) / float(max(1, len(constituents)))
        return agg_df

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
            df_1m = df_1m.dropna(subset=['open', 'high', 'low', 'close'])
            if df_1m.empty:
                return None
            if df_1m.index.tz is not None:
                df_1m.index = df_1m.index.tz_convert('Asia/Kolkata')
            else:
                df_1m.index = df_1m.index.tz_localize('Asia/Kolkata')
            if df_1m.index.has_duplicates:
                df_1m = df_1m[~df_1m.index.duplicated(keep='last')]
            df_1m = df_1m.sort_index()
            try:
                df_1m = df_1m.between_time('09:15', '15:29')
            except Exception:
                pass
            if df_1m.empty:
                return None

            if 'volume' not in df_1m.columns:
                df_1m['volume'] = 0.0
            flow_1m, clv_1m, rng_1m = compute_flow_ratio_1m(df_1m, is_spot_index=is_spot_index)
            df_1m['delta'] = (rng_1m * clv_1m) if is_spot_index else (df_1m['volume'].astype(float).fillna(0.0).to_numpy(dtype=float) * flow_1m)
            has_splits_col = ('stock splits' in df_1m.columns)

            _last_1m_ts = None
            resampled_days = []
            for _, s_df in df_1m.groupby(df_1m.index.date):
                if len(s_df) == 0:
                    continue
                _day_max = s_df.index.max()
                if _last_1m_ts is None or _day_max > _last_1m_ts:
                    _last_1m_ts = _day_max
                agg_spec = {
                    'open': 'first',
                    'high': 'max',
                    'low': 'min',
                    'close': 'last',
                    'volume': 'sum',
                    'delta': 'sum'
                }
                if has_splits_col:
                    agg_spec['stock splits'] = 'sum'
                d_3m = s_df.resample('3min', label='left', closed='left').agg(agg_spec).dropna(subset=['open', 'high', 'low', 'close'])
                if not d_3m.empty:
                    resampled_days.append(d_3m)

            if not resampled_days:
                return None

            df_all_3m = pd.concat(resampled_days).sort_index()
            has_real_idx_vol = False
            if is_spot_index:
                c_vols, c_deltas, c_turns = self._compute_index_constituent_3m_flow(sym_clean, df_all_3m.index)
                _latest_d_chk = df_all_3m.index[-1].date()
                _today_mask = (df_all_3m.index.date == _latest_d_chk)
                if c_vols is not None and float(c_vols[_today_mask].sum()) > 0.0:
                    has_real_idx_vol = True
                    df_all_3m['volume'] = c_vols.values
                    df_all_3m['const_delta'] = c_deltas.values
                    df_all_3m['const_turnover'] = c_turns.values

            latest_date = df_all_3m.index[-1].date()
            # Multi-day corporate-action / split isolation (fixes BOSCHLTD T+1..T+10 fake 90x-103x ORV & corrupted PDH/PDL/ADR!)
            corp_dt = None if is_spot_index else detect_latest_corp_action_date(df_all_3m, gap_thresh=0.18)
            prior_days_df = df_all_3m[df_all_3m.index.date < latest_date]
            if corp_dt is not None:
                prior_days_df = prior_days_df[prior_days_df.index.date >= corp_dt]

            slot_vol_map = {}
            if not prior_days_df.empty:
                prior_days_df = prior_days_df.copy()
                prior_days_df['time_slot'] = prior_days_df.index.strftime('%H:%M')
                slot_vol_map = prior_days_df.assign(_v_nz=prior_days_df['volume'].replace(0.0, np.nan)).groupby('time_slot')['_v_nz'].median().to_dict()

            df_today = df_all_3m[df_all_3m.index.date == latest_date].copy()
            if df_today.empty:
                return None

            df_today['time_slot'] = df_today.index.strftime('%H:%M')
            overall_prior_median = float(prior_days_df['volume'].replace(0.0, np.nan).median()) if not prior_days_df.empty else 0.0
            df_today['hist_slot_vol'] = df_today['time_slot'].map(slot_vol_map).fillna(overall_prior_median).fillna(0.0)
            if is_spot_index and has_real_idx_vol and ('const_turnover' in df_all_3m.columns):
                slot_turn_map = prior_days_df.assign(_t_nz=prior_days_df['const_turnover'].replace(0.0, np.nan)).groupby('time_slot')['_t_nz'].median().to_dict() if not prior_days_df.empty else {}
                overall_prior_turn_med = float(prior_days_df['const_turnover'].replace(0.0, np.nan).median()) if not prior_days_df.empty else 0.0
                df_today['hist_slot_turn'] = df_today['time_slot'].map(slot_turn_map).fillna(overall_prior_turn_med).fillna(0.0)

            rng_3m = np.maximum(0.01, df_today['high'] - df_today['low'])
            clv_3m = np.clip((2.0 * df_today['close'] - (df_today['high'] + df_today['low'])) / rng_3m, -1.0, 1.0)
            df_today['bar_delta_ratio'] = clv_3m.round(4)
            if is_spot_index:
                if has_real_idx_vol and ('const_delta' in df_today.columns) and ('const_turnover' in df_today.columns):
                    df_today['const_cvd'] = df_today['const_delta'].cumsum().round(2)
                    # Rupee-consistent index delta/CVD (never raw unweighted share count!)
                    df_today['bvc_est_delta'] = df_today['const_delta'].astype(float).round(2)
                    df_today.attrs['flow_source'] = 'const_rupee_1m_proxy'
                else:
                    df_today['bvc_est_delta'] = (rng_3m * clv_3m).round(2)
                    df_today.attrs['flow_source'] = 'ohlcv_range_clv_fallback'
                    logger.warning(f"[CONSTITUENT FLOW FALLBACK] {sym_clean}: constituent coverage <75% or empty; using OHLCV range*CLV proxy.")
            else:
                if ('delta' in df_today.columns) and float(df_today['volume'].astype(float).sum()) > 0.0:
                    df_today['bvc_est_delta'] = df_today['delta'].astype(float).round(2)
                    df_today.attrs['flow_source'] = 'ohlcv_1m_clv_proxy'
                else:
                    df_today['bvc_est_delta'] = (df_today['volume'] * clv_3m).round(2)
                    df_today.attrs['flow_source'] = 'ohlcv_3m_clv_proxy'
            df_today['cvd'] = df_today['bvc_est_delta'].cumsum().round(2)

            tp = (df_today['high'] + df_today['low'] + df_today['close']) / 3.0
            has_profile_vol = (not is_spot_index or has_real_idx_vol) and float(df_today['volume'].astype(float).sum()) > 0.0
            # For indices with real constituent turnover, weight VWAP/profile by rupee turnover (NOT raw share count!)
            if is_spot_index and has_real_idx_vol and ('const_turnover' in df_today.columns) and float(df_today['const_turnover'].astype(float).sum()) > 0.0:
                prof_w = np.maximum(0.0, df_today['const_turnover'].astype(float))
            else:
                prof_w = df_today['volume'].astype(float) if has_profile_vol else np.maximum(0.5, df_today['high'] - df_today['low'])
            cum_w = prof_w.cumsum().astype(float)
            cum_pw = (tp * prof_w).cumsum().astype(float)
            # Guard against cum_w < 1.0 or 0 volume (prevents bogus VWAP=0.00 / 0.5*tp / negative VAL)
            vwap = pd.Series(np.where(cum_w > 0.0, cum_pw / np.where(cum_w > 0.0, cum_w, 1.0), tp), index=df_today.index).ffill()
            df_today['vwap'] = vwap.round(2)
            df_today.attrs['has_real_vwap'] = bool(has_profile_vol)

            poc_list, vah_list, val_list = compute_developing_true_vap(df_today, is_index=is_spot_index, has_real_vol=has_profile_vol)
            dev_sq = (tp - vwap) ** 2
            cum_dev_w = (dev_sq * prof_w).cumsum().astype(float)
            variance = np.where(cum_w > 0.0, cum_dev_w / np.where(cum_w > 0.0, cum_w, 1.0), 0.0)
            std_dev = pd.Series(np.sqrt(np.maximum(0.0, variance)), index=df_today.index)
            if poc_list:
                # Unified 70% Histogram VAP across BOTH stocks and indices (POC always inside [VAL, VAH])
                df_today['poc'] = poc_list
                df_today['vah'] = vah_list
                df_today['val'] = val_list
            else:
                df_today['poc'] = vwap.round(2)
                df_today['vah'] = (vwap + 1.28 * std_dev).round(2)
                df_today['val'] = (vwap - 1.28 * std_dev).round(2)

            # Wall-Clock Live Forming-Bar Sync: ensure `df_today.index[-1]` is the forming bucket so `iloc[-2]` evaluates the just-closed bar!
            ist_now = get_ist_time()
            ist_m = ist_now.hour * 60 + ist_now.minute
            df_today.attrs['has_synthetic_forming_bar'] = False
            if latest_date == ist_now.date() and (558 <= ist_m < 930):
                cur_3m_dt = ist_now.replace(minute=(ist_now.minute // 3) * 3, second=0, microsecond=0)
                cur_3m_ts = pd.Timestamp(cur_3m_dt)
                if cur_3m_ts.tzinfo is None and df_today.index.tz is not None:
                    cur_3m_ts = cur_3m_ts.tz_localize(df_today.index.tz)
                elif cur_3m_ts.tzinfo is not None and df_today.index.tz is not None:
                    cur_3m_ts = cur_3m_ts.tz_convert(df_today.index.tz)
                last_bar_ts = df_today.index[-1]
                lag_secs = (cur_3m_ts - last_bar_ts).total_seconds()
                ist_now_ts = pd.Timestamp(ist_now)
                if ist_now_ts.tzinfo is None and df_today.index.tz is not None:
                    ist_now_ts = ist_now_ts.tz_localize(df_today.index.tz)
                elif ist_now_ts.tzinfo is not None and df_today.index.tz is not None:
                    ist_now_ts = ist_now_ts.tz_convert(df_today.index.tz)
                true_lag_secs = max(0.0, (ist_now_ts - (last_bar_ts + pd.Timedelta(seconds=180))).total_seconds())
                df_today.attrs['stale_lag_secs'] = round(true_lag_secs, 1)
                df_today.attrs['is_stale_lag'] = bool(true_lag_secs > 240.0)
                # Strict closing-1m & sub-bar integrity check (ALSO checks iloc[-2] when lag_secs == 0 so incomplete bars never repaint!)
                _eval_chk_ts = df_today.index[-2] if (lag_secs < 175.0 and len(df_today) >= 2) else last_bar_ts
                _eval_end_ts = _eval_chk_ts + pd.Timedelta(minutes=3)
                _eval_1m_sub = df_1m[(df_1m.index >= _eval_chk_ts) & (df_1m.index < _eval_end_ts)]
                _min_sub_req = 3 if is_spot_index else 2
                _closing_1m_arrived = (
                    (_last_1m_ts is not None)
                    and (len(_eval_1m_sub) >= _min_sub_req)
                    and ((not is_spot_index) or (_eval_1m_sub.index.max() >= (_eval_chk_ts + pd.Timedelta(minutes=2))))
                )
                if (175.0 <= lag_secs <= 185.0) and (true_lag_secs <= 240.0) and _closing_1m_arrived:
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
                    if 'const_delta' in last_row.index:
                        last_row['const_delta'] = 0.0
                    if 'const_turnover' in last_row.index:
                        last_row['const_turnover'] = 0.0
                    if 'hist_slot_turn' in last_row.index:
                        last_row['hist_slot_turn'] = 0.0
                    last_row['time_slot'] = cur_3m_ts.strftime('%H:%M')
                    df_today.loc[cur_3m_ts] = last_row
                    df_today.attrs['has_synthetic_forming_bar'] = True
                elif (lag_secs >= 175.0 and (not _closing_1m_arrived or lag_secs > 185.0)) or (lag_secs < 175.0 and len(df_today) >= 2 and not _closing_1m_arrived):
                    # Fail-closed whenever eval_bar is incomplete — even if Yahoo already sent forming bar tick (lag_secs == 0)!
                    df_today.attrs['is_stale_lag'] = True
            elif (558 <= ist_m < 930) and (latest_date < ist_now.date()):
                df_today.attrs['stale_lag_secs'] = 9999.0
                df_today.attrs['is_stale_lag'] = True

            if len(df_today) < 2:
                return None

            prior_close = float(prior_days_df['close'].iloc[-1]) if not prior_days_df.empty else None
            df_today.attrs['prior_close'] = prior_close
            _today_op0 = float(df_today['open'].iloc[0])
            df_today.attrs['is_split_glitch'] = bool(
                (not is_spot_index)
                and (
                    (corp_dt == latest_date)
                    or (prior_close is not None and prior_close > 0.0 and abs(_today_op0 - prior_close) / prior_close >= 0.18)
                )
            )

            if not prior_days_df.empty:
                prior_dates = sorted(list(set(prior_days_df.index.date)))
                prev_day_date = prior_dates[-1]
                prev_day_bars = prior_days_df[prior_days_df.index.date == prev_day_date]
                p3_bars = prior_days_df[np.isin(prior_days_df.index.date, prior_dates[-3:])]
                df_today.attrs['pdh'] = float(prev_day_bars['high'].max())
                df_today.attrs['pdl'] = float(prev_day_bars['low'].min())
                df_today.attrs['prior_3d_high'] = float(p3_bars['high'].max())
                df_today.attrs['prior_3d_low'] = float(p3_bars['low'].min())
                pb_tp = ((prev_day_bars['high'] + prev_day_bars['low'] + prev_day_bars['close']) / 3.0).astype(float).values
                pb_has_v = (not is_spot_index or has_real_idx_vol) and float(prev_day_bars['volume'].astype(float).sum()) > 0.0
                if is_spot_index and has_real_idx_vol and ('const_turnover' in prev_day_bars.columns) and float(prev_day_bars['const_turnover'].astype(float).sum()) > 0.0:
                    pb_w = np.maximum(1.0, prev_day_bars['const_turnover'].astype(float).values)
                else:
                    pb_w = prev_day_bars['volume'].astype(float).values if pb_has_v else np.maximum(0.5, (prev_day_bars['high'] - prev_day_bars['low']).astype(float).values)
                pd_poc, pd_vah, pd_val = compute_true_vap_70(
                    pb_tp,
                    pb_w,
                    base_price=float(prev_day_bars['open'].iloc[0]),
                    lo_arr=prev_day_bars['low'].astype(float).values,
                    hi_arr=prev_day_bars['high'].astype(float).values,
                )
                df_today.attrs['pd_poc'] = pd_poc
                df_today.attrs['pd_vah'] = pd_vah
                df_today.attrs['pd_val'] = pd_val
                adr_list = []
                for p_dt in prior_dates[-5:]:
                    p_df = prior_days_df[prior_days_df.index.date == p_dt]
                    if len(p_df) >= 5:
                        p_op = float(p_df['open'].iloc[0])
                        if p_op > 0.0:
                            adr_list.append(((float(p_df['high'].max()) - float(p_df['low'].min())) / p_op) * 100.0)
                df_today.attrs['adr_pct'] = round(float(np.median(adr_list)), 2) if adr_list else None
                # Robust per-slot median Opening 15m RVOL (blocks 1-bar block-deal spikes like 34.85x!)
                _cur_bucket_now = pd.Timestamp(ist_now.replace(minute=(ist_now.minute // 3) * 3, second=0, microsecond=0))
                if _cur_bucket_now.tzinfo is None and df_today.index.tz is not None:
                    _cur_bucket_now = _cur_bucket_now.tz_localize(df_today.index.tz)
                elif _cur_bucket_now.tzinfo is not None and df_today.index.tz is not None:
                    _cur_bucket_now = _cur_bucket_now.tz_convert(df_today.index.tz)
                _last_bar_is_forming = (latest_date == ist_now.date() and df_today.index[-1] >= _cur_bucket_now and len(df_today) >= 2)
                _or_closed = (
                    (latest_date < ist_now.date())
                    or (ist_m >= 570 and (not df_today.attrs.get('is_stale_lag', False)) and (_last_1m_ts is not None and _last_1m_ts >= _cur_bucket_now - pd.Timedelta(minutes=1)))
                )
                _rvol_src = df_today.iloc[:-1] if _last_bar_is_forming else df_today
                _t_mins = _rvol_src.index.hour * 60 + _rvol_src.index.minute
                _t_or = _rvol_src[(_t_mins >= 555) & (_t_mins < 570)] if _or_closed else _rvol_src.iloc[0:0]
                _t_or_map = _t_or.groupby(_t_or.index.strftime('%H:%M'))['volume'].sum().to_dict()
                _slot_ratios = []
                if sum(1 for v in _t_or_map.values() if float(v or 0.0) > 0.0) >= 4:
                    _p_or_all = prior_days_df[((prior_days_df.index.hour * 60 + prior_days_df.index.minute) >= 555) & ((prior_days_df.index.hour * 60 + prior_days_df.index.minute) < 570)].copy()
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
                if len(_slot_ratios) >= 4:
                    df_today.attrs['open_15m_rvol'] = round(float(np.median(_slot_ratios)), 2)
                else:
                    df_today.attrs['open_15m_rvol'] = None
            else:
                df_today.attrs['pdh'] = None
                df_today.attrs['pdl'] = None
                df_today.attrs['prior_3d_high'] = None
                df_today.attrs['prior_3d_low'] = None
                df_today.attrs['pd_poc'] = None
                df_today.attrs['pd_vah'] = None
                df_today.attrs['pd_val'] = None
                df_today.attrs['adr_pct'] = None
                df_today.attrs['open_15m_rvol'] = None

            if df_today.attrs.get('is_stale_lag', False):
                _lag_v = float(df_today.attrs.get('stale_lag_secs', 0.0) or 0.0)
                if _lag_v > 240.0:
                    print(f"[STALE BAR LAG]: {sym_clean} Yahoo 1m lagged by {_lag_v:.1f}s (>240s threshold).")
                else:
                    print(f"[INCOMPLETE 3M BAR]: {sym_clean} missing closing 1m sub-bar (lag={_lag_v:.1f}s).")
            return df_today
        except Exception as _be:
            print(f"[BAR BUILD ERROR]: {sym_clean}: {_be}")
            return None

    def prefetch_intraday_batch(self, symbols: List[str]) -> Dict[str, pd.DataFrame]:
        """
        Pre-fetches and caches session-isolated 3m bars for all requested symbols + index constituents
        in controlled chunked yf.download batches (eliminating concurrent yf.Ticker thread races).
        """
        now = time.time()
        clean_syms = list(dict.fromkeys([s.upper().replace('.NS', '').replace('^', '').strip() for s in symbols if s]))
        with _INTRADAY_CACHE_LOCK:
            needed_syms = [
                s for s in clean_syms
                if (s not in self._intraday_cache)
                or (not _same_3m_bucket(self._intraday_ts.get(s, 0.0), now))
                or ((now - self._intraday_ts.get(s, 0.0)) >= (8.0 if bool(self._intraday_cache[s].attrs.get('is_stale_lag', False)) else 60.0))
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

        # Populate index constituent flows from the exact same batch (require >=75% coverage to prevent RVOL/VWAP collapse!)
        _const_ts = time.time()
        for idx_s in idx_needed:
            agg_df = self._aggregate_constituent_flow(_INDEX_CONSTITUENTS[idx_s], batch_1m)
            if agg_df is not None and not agg_df.empty and float(agg_df.attrs.get('coverage_pct', 1.0)) >= 0.75:
                with _INTRADAY_CACHE_LOCK:
                    self._const_cache[idx_s] = (agg_df, _const_ts)

        # Build & cache all requested frames (thread-safe cache updates with 75s TTL)
        for s in needed_syms:
            tkr = self._resolve_yf_symbol(s)
            raw_1m = batch_1m.get(tkr)
            if raw_1m is None or len(raw_1m) < 10:
                df_built = self.get_live_intraday_bars(s)
            else:
                df_built = self._build_3m_bars_from_1m(s, raw_1m)
                if df_built is not None and not df_built.empty:
                    with _INTRADAY_CACHE_LOCK:
                        self._intraday_cache[s] = df_built
                        self._intraday_ts[s] = time.time()

        with _INTRADAY_CACHE_LOCK:
            return {s: self._intraday_cache[s] for s in clean_syms if s in self._intraday_cache}

    def get_live_intraday_bars(self, symbol: str) -> Optional[pd.DataFrame]:
        """
        Fetches session-isolated 3-minute bars with automatic backoff and 5d fallback:
        1. Reuses fresh (<75s) cached frame from prefetch_intraday_batch().
        2. On cache miss, tries period='7d' then period='5d' with backoff on empty Redis responses.
        """
        now = time.time()
        sym_clean = symbol.upper().replace('.NS', '').replace('^', '').strip()
        with _INTRADAY_CACHE_LOCK:
            if sym_clean in self._intraday_cache:
                _c_ts = self._intraday_ts.get(sym_clean, 0.0)
                _c_df = self._intraday_cache[sym_clean]
                _c_ttl = 8.0 if bool(_c_df.attrs.get('is_stale_lag', False)) else 60.0
                if _same_3m_bucket(_c_ts, now) and ((now - _c_ts) < _c_ttl):
                    return _c_df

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
            with _INTRADAY_CACHE_LOCK:
                self._intraday_cache[sym_clean] = df_today
                self._intraday_ts[sym_clean] = time.time()
            return df_today
        return None

    def _compute_index_constituent_3m_flow(self, sym_clean: str, target_index: pd.DatetimeIndex) -> Tuple[Optional[pd.Series], Optional[pd.Series], Optional[pd.Series]]:
        """
        Fetches real 5-day 1m bars for the underlying Index heavyweight constituent stocks
        to supply genuine traded volume, rupee turnover, and rupee-weighted CLV delta aligned to 3m bars.
        Zero Akamai impact (batch yfinance, 75s cached).
        """
        constituents = _INDEX_CONSTITUENTS.get(sym_clean)
        if not constituents or target_index is None or len(target_index) == 0:
            return None, None, None
        try:
            now_ts = time.time()
            with _INTRADAY_CACHE_LOCK:
                cached = self._const_cache.get(sym_clean)
            if cached is not None and _same_3m_bucket(cached[1], now_ts) and (now_ts - cached[1] < 60.0):
                df_agg = cached[0]
            else:
                yf_syms = [f"{s}.NS" for s in constituents]
                batch_c = _batch_yf_download(yf_syms, period='7d', interval='1m', chunk_size=15)
                missing_c = [t for t in yf_syms if t not in (batch_c or {})]
                if missing_c:
                    batch_c = dict(batch_c or {})
                    batch_c.update(_batch_yf_download(missing_c, period='5d', interval='1m', chunk_size=15))
                if not batch_c:
                    return None, None, None
                df_agg = self._aggregate_constituent_flow(constituents, batch_c)
                if df_agg is None or df_agg.empty:
                    return None, None, None
                if float(df_agg.attrs.get('coverage_pct', 1.0)) >= 0.75:
                    with _INTRADAY_CACHE_LOCK:
                        self._const_cache[sym_clean] = (df_agg, time.time())
                else:
                    return None, None, None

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

        url = NSE_FUT_DATA_URL.format(symbol=_url_quote(sym_clean, safe=''))
        resp = _safe_nse_fetch(url, origin_url=NSE_OC_PAGE_URL)
        if not resp or not isinstance(resp.get('data'), list):
            # Cooldown failed futures call for 60s (avoids hammering NextApi & eating Akamai budget!)
            self._last_fut_fetch[sym_clean] = now
            self._fut_cache[sym_clean] = None
            return None

        futs = [r for r in resp['data'] if ('FUT' in str(r.get('instrumentType', '')).upper() or str(r.get('instrumentType', '')).upper() in ('STF', 'IDF'))]
        opts = [r for r in resp['data'] if ('OPT' in str(r.get('instrumentType', '')).upper() or str(r.get('instrumentType', '')).upper() in ('STO', 'IDO'))]
        if not futs:
            self._last_fut_fetch[sym_clean] = now
            self._fut_cache[sym_clean] = None
            return None

        def _fut_exp_dt(r_d):
            _es = str(r_d.get('expiryDate', '')).strip()
            for _ffmt in ('%d-%b-%Y', '%d-%m-%Y'):
                try:
                    return datetime.datetime.strptime(_es, _ffmt).date()
                except Exception:
                    continue
            return datetime.date.min
        _today_ist_f = get_ist_time().date()
        futs_active = [r for r in futs if _fut_exp_dt(r) >= _today_ist_f]
        if not futs_active:
            self._last_fut_fetch[sym_clean] = time.time()
            self._fut_cache[sym_clean] = None
            return None
        futs_active.sort(key=_fut_exp_dt)
        front = futs_active[0]
        # Avoid expiry-roll fake short-covering/unwinding when front expiry is <= 1 day away and next expiry exists
        if len(futs_active) >= 2 and _trading_days_between(_today_ist_f, _fut_exp_dt(front)) <= 1:
            _next_fut = futs_active[1]
            if clean_num(_next_fut.get('openInterest', 0.0)) > clean_num(front.get('openInterest', 0.0)) * 0.50:
                front = _next_fut
        _f_p = 0.0
        for _fk in ('pchange', 'pChange', 'percentChange'):
            _fv = front.get(_fk)
            if _fv is not None and str(_fv).strip() not in ('', '-', 'None'):
                _f_p = _fv
                break
        # Use nearest active option expiry (captures weekly NIFTY/BANKNIFTY volume instead of monthly-only!)
        _opts_act = [o for o in opts if _fut_exp_dt(o) >= _today_ist_f]
        if _opts_act:
            _min_opt_exp = min(_fut_exp_dt(o) for o in _opts_act)
            opts_front = [o for o in _opts_act if _fut_exp_dt(o) == _min_opt_exp]
        else:
            opts_front = opts
        ce_vol = sum(clean_num(o.get('totalTradedVolume', 0.0)) for o in opts_front if str(o.get('optionType', '')).upper() in ('CE', 'CALL'))
        pe_vol = sum(clean_num(o.get('totalTradedVolume', 0.0)) for o in opts_front if str(o.get('optionType', '')).upper() in ('PE', 'PUT'))
        _post_ts = time.time()
        _resp_ts_str = str(resp.get('timestamp') or front.get('timestamp') or '')
        pkg = {
            'symbol': sym_clean,
            'expiry': front.get('expiryDate', ''),
            'fut_price': clean_num(front.get('lastPrice', 0.0)),
            'fut_pchange': clean_num(_f_p),
            'fut_oi': clean_num(front.get('openInterest', 0.0)),
            'fut_chg_oi': clean_num(front.get('changeinOpenInterest', 0.0)),
            'fut_vol': clean_num(front.get('totalTradedVolume', 0.0)),
            'fut_turnover_cr': round(clean_num(front.get('totalTurnover', 0.0)) / 1e7, 2),
            'opt_ce_vol': ce_vol,
            'opt_pe_vol': pe_vol,
            'src_timestamp': _resp_ts_str,
            'timestamp': _post_ts,
        }
        self._fut_cache[sym_clean] = pkg
        self._last_fut_fetch[sym_clean] = _post_ts
        return pkg

    def fetch_live_option_chain_data(self, symbol: str, target_expiry_hint: Optional[str] = None) -> Optional[Dict[str, Any]]:
        """
        Fetches live NSE Option Chain with rate-limited v3 endpoints and per-(symbol, expiry) caching.
        If target_expiry_hint (e.g. '26-Dec') is passed, allows 0-DTE lookup for open-position monitoring ONLY,
        honoring both 60s TTL and 15s failure cooldown (zero cache bypass / Akamai spam!).
        """
        now = time.time()
        sym_clean = symbol.upper().replace('.NS', '').replace('^', '').strip()
        hint_up = _expiry_key(target_expiry_hint) if target_expiry_hint else ""
        cache_key = f"{sym_clean}::{hint_up}" if hint_up else sym_clean
        if (now - self._last_oc_fetch.get(cache_key, 0.0) < 60.0) and (cache_key in self._oc_cache):
            return self._oc_cache[cache_key]
        if (now - self._last_oc_fail.get(cache_key, 0.0) < 15.0):
            return None

        is_idx = sym_clean in ['NIFTY', 'BANKNIFTY', 'FINNIFTY', 'MIDCPNIFTY', 'NIFTYNXT50']
        type_str = "Indices" if is_idx else "Equity"
        today_str = get_ist_time().strftime('%Y-%m-%d')

        with _OC_LOCK:
            if (time.time() - self._last_oc_fetch.get(cache_key, 0.0) < 60.0) and (cache_key in self._oc_cache):
                return self._oc_cache[cache_key]
            if (time.time() - self._last_oc_fail.get(cache_key, 0.0) < 15.0):
                return None

            if self._shared_equity_expiries_date != today_str:
                self._shared_equity_expiries = None
                self._shared_equity_expiries_date = today_str
                self._expiry_cache.clear()
                self._bad_shared_expiry_syms.clear()

            active_expiry = None
            expiry_dates = self._expiry_cache.get(sym_clean)
            if (not is_idx) and (not expiry_dates) and self._shared_equity_expiries and (sym_clean not in self._bad_shared_expiry_syms):
                expiry_dates = self._shared_equity_expiries
                self._expiry_cache[sym_clean] = expiry_dates
            if not expiry_dates:
                info_url = NSE_OC_INFO_URL.format(symbol=_url_quote(sym_clean, safe=''))
                info_data = _safe_nse_fetch(info_url, origin_url=NSE_OC_PAGE_URL)
                if info_data and info_data.get('expiryDates'):
                    expiry_dates = info_data['expiryDates']
                    self._expiry_cache[sym_clean] = expiry_dates
                    if not is_idx:
                        if sym_clean not in self._bad_shared_expiry_syms:
                            self._shared_equity_expiries = expiry_dates
                            self._shared_equity_expiries_date = today_str
                else:
                    self._last_oc_fail[cache_key] = time.time()
                    return None

            if hint_up:
                _matched = [e for e in expiry_dates if _expiry_matches_hint(e, hint_up)]
                if (not _matched) and (not is_idx) and (expiry_dates is self._shared_equity_expiries):
                    # Shared calendar didn't contain hinted expiry -> query symbol's own contract-info once before failing!
                    _own_info = _safe_nse_fetch(NSE_OC_INFO_URL.format(symbol=_url_quote(sym_clean, safe='')), origin_url=NSE_OC_PAGE_URL)
                    if _own_info and _own_info.get('expiryDates'):
                        expiry_dates = _own_info['expiryDates']
                        self._expiry_cache[sym_clean] = expiry_dates
                        _matched = [e for e in expiry_dates if _expiry_matches_hint(e, hint_up)]
                if not _matched:
                    # Strict Fail-Closed: never silently fetch default expiry for an unmatched hint!
                    self._last_oc_fail[cache_key] = time.time()
                    return None
                active_expiry = _matched[0]
            else:
                active_expiry = _select_non_zero_dte_expiry(expiry_dates)
            if not active_expiry:
                _was_shared = (not is_idx) and (expiry_dates is self._shared_equity_expiries)
                self._expiry_cache.pop(sym_clean, None)
                if _was_shared:
                    self._bad_shared_expiry_syms.add(sym_clean)
                    if len(self._bad_shared_expiry_syms) >= 3:
                        _dead_list = self._shared_equity_expiries
                        self._shared_equity_expiries = None
                        self._bad_shared_expiry_syms.clear()
                        for _ek in [k for k, v in list(self._expiry_cache.items()) if v is _dead_list]:
                            self._expiry_cache.pop(_ek, None)
                self._last_oc_fail[cache_key] = time.time()
                return None

            # Reuse already-cached default chain if active_expiry matches exactly
            if (sym_clean in self._oc_cache) and (time.time() - self._last_oc_fetch.get(sym_clean, 0.0) < 60.0):
                _def_exp = str(self._oc_cache[sym_clean].get('records', {}).get('selected_expiry', '')).upper()
                if active_expiry.upper() == _def_exp:
                    self._oc_cache[cache_key] = self._oc_cache[sym_clean]
                    self._last_oc_fetch[cache_key] = self._last_oc_fetch[sym_clean]
                    return self._oc_cache[sym_clean]

            data_url = NSE_OC_DATA_URL.format(
                type=_url_quote(type_str, safe=''),
                symbol=_url_quote(sym_clean, safe=''),
                expiry=_url_quote(str(active_expiry), safe='')
            )
            chain_resp = _safe_nse_fetch(data_url, origin_url=NSE_OC_PAGE_URL)

            if chain_resp:
                _cr_rec = chain_resp.get('records') or {}
                raw_data = chain_resp.get('data') or _cr_rec.get('data') or []
                if raw_data:
                    package = {
                        'records': {
                            'expiryDates': expiry_dates,
                            'selected_expiry': active_expiry,
                            'underlyingValue': clean_num(chain_resp.get('underlyingValue') or _cr_rec.get('underlyingValue', 0.0)),
                            'data': raw_data,
                            'strikePrices': chain_resp.get('strikePrices') or _cr_rec.get('strikePrices', []),
                            'timestamp': chain_resp.get('timestamp') or _cr_rec.get('timestamp', '')
                        }
                    }
                    _ts_ok = time.time()
                    self._oc_cache[cache_key] = package
                    self._last_oc_fetch[cache_key] = _ts_ok
                    if not hint_up:
                        self._oc_cache[sym_clean] = package
                        self._last_oc_fetch[sym_clean] = _ts_ok
                    return package
                else:
                    # Empty HTTP 200 payload indicates expiry mismatch for this symbol -> refresh own expiry list
                    if not hint_up:
                        _was_shared_e = (not is_idx) and (expiry_dates is self._shared_equity_expiries)
                        if _was_shared_e:
                            self._expiry_cache.pop(sym_clean, None)
                            self._bad_shared_expiry_syms.add(sym_clean)
                            if len(self._bad_shared_expiry_syms) >= 3:
                                _dead_list = self._shared_equity_expiries
                                self._shared_equity_expiries = None
                                self._bad_shared_expiry_syms.clear()
                                for _ek in [k for k, v in list(self._expiry_cache.items()) if v is _dead_list]:
                                    self._expiry_cache.pop(_ek, None)
                    self._last_oc_fail[cache_key] = time.time()
            else:
                # Transient network / Akamai 429 / backoff -> do NOT permanently blacklist healthy stock!
                self._last_oc_fail[cache_key] = time.time()

        return None

    def _eval_orderbook_pressure(self, atm_info: Dict[str, Any], direction: str, strike_band: Optional[List[Dict[str, Any]]] = None) -> Dict[str, Any]:
        """Evaluates real NSE L1/Total Order-Book depth (totalBuyQuantity vs totalSellQuantity) across ATM & near strikes."""
        p = 'ce_' if direction.upper() == 'CALL' else 'pe_'
        bid_qty = float(atm_info.get(f'{p}bid_qty', 0.0) or 0.0)
        ask_qty = float(atm_info.get(f'{p}ask_qty', 0.0) or 0.0)
        tot_buy = float(atm_info.get(f'{p}tot_buy', 0.0) or 0.0)
        tot_sell = float(atm_info.get(f'{p}tot_sell', 0.0) or 0.0)
        # Never divide by 1.0 when sell side is zero (kills frozen-book max +4.0 bonus bug!)
        ob_ratio = round(tot_buy / tot_sell, 2) if (tot_buy > 0.0 and tot_sell > 0.0) else 0.0
        band_buy = sum(float(x.get(f'{p}tot_buy', 0.0) or 0.0) for x in (strike_band or [atm_info]))
        band_sell = sum(float(x.get(f'{p}tot_sell', 0.0) or 0.0) for x in (strike_band or [atm_info]))
        band_ob_ratio = round(band_buy / band_sell, 2) if (band_buy > 0.0 and band_sell > 0.0) else 0.0
        use_r = band_ob_ratio if band_ob_ratio > 0.0 else ob_ratio
        if use_r >= 1.75:
            ob_bonus = 4.0
        elif use_r >= 1.40:
            ob_bonus = 3.0
        elif use_r >= 1.15:
            ob_bonus = 2.0
        else:
            ob_bonus = 0.0
        return {
            'bid_qty': bid_qty, 'ask_qty': ask_qty,
            'tot_buy': tot_buy, 'tot_sell': tot_sell,
            'ob_buy_ratio': ob_ratio, 'band_ob_ratio': band_ob_ratio,
            'ob_bonus': ob_bonus
        }

    def evaluate_futures_oi_confluence(self, symbol: str, direction: str = 'CALL', intraday_move_pct: Optional[float] = None) -> Dict[str, Any]:
        """
        Real NSE front-expiry Futures OI buildup / unwinding check (works for BOTH Indices and Stocks!).
        Calibrated to 133-day Bhavcopy study:
          - Fresh LONG_BUILDUP / SHORT_BUILDUP (with >=0.15% move & >=0.2% OI chg) drives strong score (6..13).
          - SHORT_COVERING / LONG_UNWINDING alone only scores modest (2..4) since unconfirmed covering often exhausts.
          - Option volume tilt bonus (+2) ONLY awarded when paired with confirmed fresh Futures OI buildup.
          - Opposing buildup >= +1.5% blocks entry (fut_hostile_block=True).
        """
        sym_clean = symbol.upper().replace('.NS', '').replace('^', '').strip()
        dir_u = direction.upper().strip()
        pkg = self.fetch_index_futures_flow(sym_clean)
        if not pkg:
            return {'available': False, 'fut_score': 0.0, 'fut_state': 'UNAVAILABLE', 'fut_hostile_block': False}
        _src_ts = str(pkg.get('src_timestamp') or '').strip()
        if not _src_ts:
            return {'available': False, 'fut_score': 0.0, 'fut_state': 'MISSING_TIMESTAMP', 'fut_hostile_block': False}
        _age_f = _get_oc_timestamp_age_secs({'timestamp': _src_ts})
        if _age_f is None or not _is_oc_timestamp_fresh({'timestamp': _src_ts}, max_age_secs=180.0):
            return {'available': False, 'fut_score': 0.0, 'fut_state': 'STALE_TIMESTAMP', 'fut_hostile_block': False}
        fut_oi = float(pkg.get('fut_oi', 0.0) or 0.0)
        fut_chg = float(pkg.get('fut_chg_oi', 0.0) or 0.0)
        raw_fut_pchg = float(pkg.get('fut_pchange', 0.0) or 0.0)
        # Prefer intraday move vs day_open when supplied (fixes gap-up-and-dump false LONG_BUILDUP!)
        fut_pchg = float(intraday_move_pct) if (intraday_move_pct is not None and np.isfinite(float(intraday_move_pct))) else raw_fut_pchg
        fut_vol = float(pkg.get('fut_vol', 0.0) or 0.0)
        fut_turn_cr = float(pkg.get('fut_turnover_cr', 0.0) or 0.0)
        opt_ce_v = float(pkg.get('opt_ce_vol', 0.0) or 0.0)
        opt_pe_v = float(pkg.get('opt_pe_vol', 0.0) or 0.0)
        fut_prev = fut_oi - fut_chg
        oi_chg_ratio = (fut_chg / fut_prev) if (fut_oi > 0.0 and fut_prev > 0.0) else 0.0

        # Require meaningful move (>=0.15%) & OI shift (>=0.20%) so +0.01% / +1 contract never scores free points!
        if fut_pchg >= 0.15 and oi_chg_ratio >= 0.002:
            fut_state = 'LONG_BUILDUP'
        elif fut_pchg >= 0.15 and oi_chg_ratio <= -0.002:
            fut_state = 'SHORT_COVERING'
        elif fut_pchg <= -0.15 and oi_chg_ratio >= 0.002:
            fut_state = 'SHORT_BUILDUP'
        elif fut_pchg <= -0.15 and oi_chg_ratio <= -0.002:
            fut_state = 'LONG_UNWINDING'
        else:
            fut_state = 'NEUTRAL'

        fut_score = 0.0
        hostile = False
        mag_pts = min(7.0, abs(oi_chg_ratio) / 0.025 * 7.0)
        if dir_u == 'CALL':
            if fut_state == 'LONG_BUILDUP':
                fut_score = 6.0 + mag_pts
                if opt_ce_v > 0.0 and opt_pe_v > 0.0 and (opt_ce_v / opt_pe_v) >= 1.15:
                    fut_score += 2.0
            elif fut_state == 'SHORT_COVERING':
                fut_score = 2.0 + min(2.0, mag_pts * 0.3)
            elif fut_state == 'SHORT_BUILDUP' and oi_chg_ratio >= 0.015:
                hostile = True
        else:
            if fut_state == 'SHORT_BUILDUP':
                fut_score = 6.0 + mag_pts
                if opt_pe_v > 0.0 and opt_ce_v > 0.0 and (opt_pe_v / opt_ce_v) >= 1.15:
                    fut_score += 2.0
            elif fut_state == 'LONG_UNWINDING':
                fut_score = 2.0 + min(2.0, mag_pts * 0.3)
            elif fut_state == 'LONG_BUILDUP' and oi_chg_ratio >= 0.015:
                hostile = True

        return {
            'available': True,
            'fut_state': fut_state,
            'fut_score': round(min(15.0, max(0.0, fut_score)), 2),
            'fut_hostile_block': hostile,
            'fut_oi': fut_oi,
            'fut_chg_oi': fut_chg,
            'fut_oi_chg_ratio': round(oi_chg_ratio, 4),
            'fut_pchange': round(fut_pchg, 2),
            'fut_vol': fut_vol,
            'fut_turnover_cr': fut_turn_cr,
            'opt_ce_vol': opt_ce_v,
            'opt_pe_vol': opt_pe_v,
        }

    def get_live_dual_oi_confluence(self, symbol: str, cur_spot_or_strike: float, direction: str = 'CALL', target_price: Optional[float] = None, is_index: bool = False, eval_mins: Optional[int] = None, is_extended_move: bool = False) -> Dict[str, Any]:
        """
        Pillar 4: Expiry-Filtered Symmetric -4 to +4 OI Engine.
        1. Filters strictly by _select_non_zero_dte_expiry(expiry_dates) (DTE >= 2).
        2. Requires at least 4 strikes below ATM (len(lower_4) == 4) and 4 strikes above ATM (len(upper_4) == 4),
           and includes near-ATM 1-strike ITM unwinding/writing flow (prevents ATM-boundary blindspot).
        3. Enforces symmetric Hard Vetoes on Call Resistance Walls, Put Support Walls, and stale OC (>180s).
        4. When is_extended_move=True, lagging same-side writer buildup (Put writing on rally tops /
           Call writing on drop bottoms) CANNOT pass alone — genuine opposing-side unwinding is mandatory!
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

        # 1. Live NSE Option Chain API (max_age=180s)
        dir_u = direction.upper().strip()
        if dir_u not in ('CALL', 'PUT'):
            return {'confluent': False, 'confluence': False, 'score': 0.0, 'reason': f'INVALID_DIRECTION_{dir_u}'}
        oi_source_age_secs: Optional[float] = None
        oc_data = self.fetch_live_option_chain_data(sym_clean)
        if oc_data and 'records' in oc_data:
            records = oc_data['records']
            expiry_dates = records.get('expiryDates', [])
            chain_items = records.get('data', [])
            rec_uval = clean_num(records.get('underlyingValue', 0.0))
            _ist_now_oc = get_ist_time()
            oi_source_age_secs = _get_oc_timestamp_age_secs(records)
            if not _is_oc_timestamp_fresh(records, max_age_secs=180.0):
                logger.warning(f"[OC STALE/EMPTY TIMESTAMP] {sym_clean}: '{records.get('timestamp')}' (age={oi_source_age_secs})")
                return {'confluent': False, 'confluence': False, 'score': 0.0, 'reason': 'STALE_NSE_OC_TIMESTAMP', 'oi_source_age_secs': round(oi_source_age_secs, 1) if oi_source_age_secs is not None else None}
            _today_oc_str = _ist_now_oc.strftime('%Y-%m-%d')
            if self._oc_last_vol_date != _today_oc_str:
                self._oc_last_vol = {}
                self._oc_last_src_ts = {}
                self._oc_last_vol_date = _today_oc_str
            _now_oc_ep = time.time()
            if expiry_dates and chain_items:
                active_expiry = records.get('selected_expiry') or _select_non_zero_dte_expiry(expiry_dates)
                if not active_expiry:
                    return {'confluent': False, 'confluence': False, 'score': 0.0, 'reason': 'NO_NON_ZERO_DTE_EXPIRY_FAIL_CLOSED'}
                act_exp_norm = str(active_expiry).strip().upper()
                _oc_src_ts_str = str(records.get('timestamp') or '').strip()
                _oc_ts_key = (sym_clean, act_exp_norm)
                _oc_ts_changed = bool(_oc_src_ts_str and _oc_src_ts_str != self._oc_last_src_ts.get(_oc_ts_key, ''))
                if rec_uval > 0.0:
                    nse_spot_val = rec_uval
                    ref_spot = rec_uval
                for item in chain_items:
                    ce = item.get('CE') or {}
                    pe = item.get('PE') or {}
                    if not ce and not pe:
                        continue
                    item_exp = item.get('expiryDate') or item.get('expiryDates') or ce.get('expiryDate') or pe.get('expiryDate')
                    if item_exp and _expiry_key(item_exp) != _expiry_key(active_expiry):
                        continue
                    stk = clean_num(item.get('strikePrice', 0.0))
                    if stk <= 0:
                        continue
                    if nse_spot_val <= 0.0:
                        nse_spot = clean_num(ce.get('underlyingValue') or pe.get('underlyingValue') or 0.0)
                        if nse_spot > 0.0:
                            nse_spot_val = nse_spot
                            ref_spot = nse_spot
                    _ce_vol_cur = clean_num(ce.get('totalTradedVolume', 0.0))
                    _pe_vol_cur = clean_num(pe.get('totalTradedVolume', 0.0))
                    _ck_ce = (sym_clean, act_exp_norm, float(stk), 'CE')
                    _ck_pe = (sym_clean, act_exp_norm, float(stk), 'PE')
                    _prev_ce_v = self._oc_last_vol.get(_ck_ce)
                    _prev_pe_v = self._oc_last_vol.get(_ck_pe)
                    _ce_dt = (_now_oc_ep - _prev_ce_v[0]) if _prev_ce_v is not None else 0.0
                    _pe_dt = (_now_oc_ep - _prev_pe_v[0]) if _prev_pe_v is not None else 0.0
                    _ce_ok_prev = (_prev_ce_v is not None and 15.0 <= _ce_dt <= 600.0 and _ce_vol_cur >= _prev_ce_v[1])
                    _pe_ok_prev = (_prev_pe_v is not None and 15.0 <= _pe_dt <= 600.0 and _pe_vol_cur >= _prev_pe_v[1])
                    _ce_vdiff = (_ce_vol_cur - _prev_ce_v[1]) if _ce_ok_prev else 0.0
                    _pe_vdiff = (_pe_vol_cur - _prev_pe_v[1]) if _pe_ok_prev else 0.0
                    _ce_vrate = (_ce_vdiff / max(0.25, _ce_dt / 60.0)) if _ce_ok_prev else 0.0
                    _pe_vrate = (_pe_vdiff / max(0.25, _pe_dt / 60.0)) if _pe_ok_prev else 0.0
                    # Only advance baseline timestamp when NSE timestamp advanced or volume grew (never wipe velocity on cached re-poll!)
                    if _prev_ce_v is None or (_ce_dt >= 15.0 and _ce_vol_cur >= _prev_ce_v[1] and (_oc_ts_changed or _ce_vol_cur > _prev_ce_v[1])):
                        self._oc_last_vol[_ck_ce] = (_now_oc_ep, _ce_vol_cur)
                    if _prev_pe_v is None or (_pe_dt >= 15.0 and _pe_vol_cur >= _prev_pe_v[1] and (_oc_ts_changed or _pe_vol_cur > _prev_pe_v[1])):
                        self._oc_last_vol[_ck_pe] = (_now_oc_ep, _pe_vol_cur)

                    strike_data[stk] = {
                        'strike': stk,
                        'ce_id': str(ce.get('identifier') or ''),
                        'pe_id': str(pe.get('identifier') or ''),
                        'ce_oi': clean_num(ce.get('openInterest', 0.0)),
                        'ce_chg_oi': clean_num(ce.get('changeinOpenInterest', 0.0)),
                        'ce_vol': _ce_vol_cur,
                        'ce_recent_vol_diff': round(_ce_vdiff, 2),
                        'ce_recent_vol_rate': round(_ce_vrate, 2),
                        'ce_ltp': clean_num(ce.get('lastPrice', 0.0)),
                        'ce_bid': clean_num(ce.get('buyPrice1') or ce.get('bidprice') or ce.get('bidPrice') or 0.0),
                        'ce_ask': clean_num(ce.get('sellPrice1') or ce.get('askPrice') or 0.0),
                        'ce_bid_qty': clean_num(ce.get('buyQuantity1') or ce.get('bidQty') or 0.0),
                        'ce_ask_qty': clean_num(ce.get('sellQuantity1') or ce.get('askQty') or 0.0),
                        'ce_tot_buy': clean_num(ce.get('totalBuyQuantity', 0.0)),
                        'ce_tot_sell': clean_num(ce.get('totalSellQuantity', 0.0)),
                        'ce_iv': clean_num(ce.get('impliedVolatility', 0.0)),
                        'pe_oi': clean_num(pe.get('openInterest', 0.0)),
                        'pe_chg_oi': clean_num(pe.get('changeinOpenInterest', 0.0)),
                        'pe_vol': _pe_vol_cur,
                        'pe_recent_vol_diff': round(_pe_vdiff, 2),
                        'pe_recent_vol_rate': round(_pe_vrate, 2),
                        'pe_ltp': clean_num(pe.get('lastPrice', 0.0)),
                        'pe_bid': clean_num(pe.get('buyPrice1') or pe.get('bidprice') or pe.get('bidPrice') or 0.0),
                        'pe_ask': clean_num(pe.get('sellPrice1') or pe.get('askPrice') or 0.0),
                        'pe_bid_qty': clean_num(pe.get('buyQuantity1') or pe.get('bidQty') or 0.0),
                        'pe_ask_qty': clean_num(pe.get('sellQuantity1') or pe.get('askQty') or 0.0),
                        'pe_tot_buy': clean_num(pe.get('totalBuyQuantity', 0.0)),
                        'pe_tot_sell': clean_num(pe.get('totalSellQuantity', 0.0)),
                        'pe_iv': clean_num(pe.get('impliedVolatility', 0.0)),
                    }
                if _oc_src_ts_str and strike_data:
                    self._oc_last_src_ts[_oc_ts_key] = _oc_src_ts_str

        # 2. Strict Fail-Closed Rule: Never generate live trading signals on offline stale Bhavcopy cache!
        if not strike_data:
            return {'confluent': False, 'confluence': False, 'score': 0.0, 'reason': 'LIVE_NSE_OPTION_CHAIN_UNAVAILABLE_FAIL_CLOSED'}
        self._save_oc_vol_cache()

        # 2B. Eval-Close vs Live NSE Spot Drift Guard (strictly aligned with Telegram ±0.25% idx / ±0.50% stk)
        if eval_spot_in > 0.0 and nse_spot_val > 0.0:
            _max_fav_chase = 0.0025 if is_index else 0.0050
            _max_adv_slip = 0.0025 if is_index else 0.0050
            if dir_u == 'CALL':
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
        if ref_spot > 0.0 and (abs(atm_strike - ref_spot) / ref_spot) > 0.08:
            return {'confluent': False, 'confluence': False, 'score': 0.0, 'reason': f'SPLIT_OR_STRIKE_MISMATCH (ATM {atm_strike} vs Spot {ref_spot:.2f})'}
        atm_idx = sorted_strikes.index(atm_strike)

        lower_4 = sorted_strikes[max(0, atm_idx - 4) : atm_idx]
        upper_4 = sorted_strikes[atm_idx + 1 : min(len(sorted_strikes), atm_idx + 5)]

        # Strict requirement: at least 4 strikes below and 4 strikes above ATM
        if len(lower_4) < 4 or len(upper_4) < 4:
            return {'confluent': False, 'confluence': False, 'score': 0.0, 'reason': 'ATM_AT_BOUNDARY_NEEDS_4_STRIKES_EACH_SIDE'}

        atm_info = strike_data[atm_strike]
        tot_upper_ce_oi = sum(strike_data[s]['ce_oi'] for s in upper_4)
        tot_upper_ce_chg = sum(strike_data[s]['ce_chg_oi'] for s in upper_4)

        tot_lower_pe_oi = sum(strike_data[s]['pe_oi'] for s in lower_4)
        tot_lower_pe_chg = sum(strike_data[s]['pe_chg_oi'] for s in lower_4)

        avg_pe_oi = np.mean([strike_data[s]['pe_oi'] for s in lower_4 + [atm_strike]])
        avg_ce_oi = np.mean([strike_data[s]['ce_oi'] for s in upper_4 + [atm_strike]])

        # Pure Ratio-Based Dual-Scale OI Thresholds (zero hardcoded contract clamps!)
        adj_steps = [
            sorted_strikes[i + 1] - sorted_strikes[i]
            for i in range(max(0, atm_idx - 2), min(len(sorted_strikes) - 1, atm_idx + 2))
            if (sorted_strikes[i + 1] - sorted_strikes[i]) > 0
        ]
        strike_step = float(np.median(adj_steps)) if adj_steps else (sorted_strikes[1] - sorted_strikes[0] if len(sorted_strikes) > 1 else 50.0)
        default_runway = (ref_spot * (0.0060 if 'BANK' in sym_clean else 0.0050)) if is_index else (ref_spot * 0.0135)
        runway_dist = abs(float(target_price) - ref_spot) if (target_price is not None and float(target_price) > 0.0 and abs(float(target_price) - ref_spot) > 0.0) else default_runway
        # Include ATM wall whenever strike is not clearly ITM (> 0.25 step past spot; fixes 0.1 pt exclusion bug!)
        _upper_pool = ([atm_strike] if atm_strike >= (ref_spot - 0.25 * strike_step) else []) + upper_4
        _lower_pool = lower_4 + ([atm_strike] if atm_strike <= (ref_spot + 0.25 * strike_step) else [])
        wall_upper = [s for s in _upper_pool if abs(s - ref_spot) <= max(runway_dist, 1.5 * strike_step)]
        wall_lower = [s for s in _lower_pool if abs(s - ref_spot) <= max(runway_dist, 1.5 * strike_step)]

        # Evaluation-time-scaled cumulative ratios (consistent across morning & afternoon!)
        if eval_mins is not None:
            _mins_from_open = max(15, min(375, int(eval_mins) - 555))
        else:
            _ist_oc_now = get_ist_time()
            _mins_from_open = max(15, min(375, (_ist_oc_now.hour * 60 + _ist_oc_now.minute) - 555))
        _time_frac = max(0.25, min(1.0, float(_mins_from_open) / 180.0))
        _min_unwind_ratio = 0.05 * _time_frac
        _min_write_ratio = 0.06 * _time_frac
        # Separate stock vs index Gamma/Panic Squeeze thresholds (monthly stock options turn over less than weekly indices!)
        _squeeze_vol_mult = max(0.75, round(1.80 * _time_frac, 2)) if is_index else max(0.25, round(0.70 * _time_frac, 2))
        _squeeze_oi_chg_min = (0.08 * _time_frac) if is_index else (0.04 * _time_frac)
        _build_wall_chg_ratio = 0.03 * _time_frac
        _opp_build_noise_floor = 0.005 * _time_frac

        # Relative two-sided ATM OI liquidity check (pure ratio, works for low-OI midcaps & high-OI indices alike!)
        _band_max_avg = max(float(avg_ce_oi or 0.0), float(avg_pe_oi or 0.0))
        if _band_max_avg <= 0.0 or min(float(atm_info.get('ce_oi', 0.0) or 0.0), float(atm_info.get('pe_oi', 0.0) or 0.0)) < 0.15 * _band_max_avg:
            return {'confluent': False, 'confluence': False, 'score': 0.0, 'reason': 'INSUFFICIENT_TWO_SIDED_ATM_OI'}

        # Time-scaled Straddle Pinning ratio guard (catches chop at 8%*time_frac instead of waiting for +25%!)
        _pin_ce_oi = float(atm_info.get('ce_oi', 0.0) or 0.0)
        _pin_pe_oi = float(atm_info.get('pe_oi', 0.0) or 0.0)
        _pin_ce_chg = float(atm_info.get('ce_chg_oi', 0.0) or 0.0)
        _pin_pe_chg = float(atm_info.get('pe_chg_oi', 0.0) or 0.0)
        _pin_prev_tot = max(0.0, (_pin_ce_oi - _pin_ce_chg) + (_pin_pe_oi - _pin_pe_chg))
        if _pin_ce_chg > 0.0 and _pin_pe_chg > 0.0 and _pin_prev_tot > 0.0:
            _pin_tot_chg = _pin_ce_chg + _pin_pe_chg
            if (_pin_tot_chg / _pin_prev_tot) >= (0.08 * _time_frac) and (abs(_pin_ce_chg - _pin_pe_chg) / _pin_tot_chg) < 0.15:
                return {'confluent': False, 'confluence': False, 'score': 0.0, 'reason': 'STRADDLE_PINNING_RATIO_TRAP'}

        if dir_u == 'CALL':
            # Unified Check 1 (Runway-Scoped Ratio Wall Gate)
            call_wall_detected = False
            wall_strike_hit = None
            for s in wall_upper:
                s_ce = float(strike_data[s]['ce_oi'] or 0.0)
                s_pe = float(strike_data[s]['pe_oi'] or 0.0)
                s_ce_chg = float(strike_data[s]['ce_chg_oi'] or 0.0)
                s_pe_chg = float(strike_data[s]['pe_chg_oi'] or 0.0)
                _oth_ce = [float(strike_data[x]['ce_oi'] or 0.0) for x in upper_4 + [atm_strike] if x != s]
                _avg_ce_ex = float(np.mean(_oth_ce)) if _oth_ce else float(avg_ce_oi or 1.0)
                _prev_s_ce = s_ce - s_ce_chg
                if _prev_s_ce <= 0.0:
                    continue
                is_active_building_wall = (
                    (s_ce_chg / _prev_s_ce) >= _build_wall_chg_ratio
                    and s_ce >= 1.50 * _avg_ce_ex
                    and (s_ce / max(1.0, s_pe)) >= 1.45
                    and s_ce_chg > 1.40 * max(0.0, s_pe_chg)
                )
                is_massive_static_wall = (
                    s_ce >= 1.90 * _avg_ce_ex
                    and (s_ce / max(1.0, s_pe)) >= 2.00
                    and (s_ce_chg > 0.0 or (s_ce_chg == 0.0 and s_pe_chg <= 0.0))
                )
                if is_active_building_wall or is_massive_static_wall:
                    call_wall_detected = True
                    wall_strike_hit = s
                    break
            if call_wall_detected:
                return {'confluent': False, 'confluence': False, 'score': 0.0, 'reason': f'CALL_RESISTANCE_WALL_AT_{int(wall_strike_hit)}'}

            # Include near-ATM 1-strike ITM so ITM Call unwinding & aggressive Put writing are NOT blindspots!
            _near_itm_c = lower_4[-1:]
            opp_oi = sum(float(strike_data[s]['ce_oi'] or 0.0) for s in _near_itm_c + [atm_strike] + upper_4)
            opp_chg = sum(float(strike_data[s]['ce_chg_oi'] or 0.0) for s in _near_itm_c + [atm_strike] + upper_4)
            sup_oi = sum(float(strike_data[s]['pe_oi'] or 0.0) for s in lower_4 + [atm_strike] + upper_4[:1])
            sup_chg = sum(float(strike_data[s]['pe_chg_oi'] or 0.0) for s in lower_4 + [atm_strike] + upper_4[:1])
            opp_prev = opp_oi - opp_chg
            sup_prev = sup_oi - sup_chg
            if opp_prev <= 0.0 or sup_prev <= 0.0:
                return {'confluent': False, 'confluence': False, 'score': 0.0, 'reason': 'INVALID_PRIOR_OI_FAIL_CLOSED'}
            _call_band_stks = [atm_strike] + upper_4[:2]
            opp_vol = sum(float(strike_data[s].get('ce_vol', 0.0) or 0.0) for s in _call_band_stks)
            _sym_pe_band_vol = sum(float(strike_data[s].get('pe_vol', 0.0) or 0.0) for s in _call_band_stks)
            _min_band_vol = 50.0 if is_index else 5.0
            if opp_vol < _min_band_vol:
                return {'confluent': False, 'confluence': False, 'score': 0.0, 'reason': f'LOW_CALL_OPTION_VOLUME ({int(opp_vol)} < {int(_min_band_vol)})'}

            unwind_ratio = (-opp_chg / opp_prev) if opp_chg < 0.0 else 0.0
            sup_write_ratio = (sup_chg / sup_prev) if sup_chg > 0.0 else 0.0
            pcr_chg_ratio = (sup_chg / opp_chg) if opp_chg > 0.0 else (9.99 if sup_chg > 0.0 else 1.0)
            vol_oi_ratio = round(opp_vol / opp_prev, 3)

            # Noise-guarded hostile Call writing veto (prevents +1 contract noise from killing valid rallies!)
            if (opp_chg / opp_prev) >= _opp_build_noise_floor and pcr_chg_ratio < 1.40:
                return {'confluent': False, 'confluence': False, 'score': 0.0, 'reason': f'UPPER_CALL_WRITING_RESISTANCE_BLOCKING_RUNWAY (PCR_chg={pcr_chg_ratio:.2f})'}

            is_gamma_squeeze = False
            for s in _call_band_stks:
                s_ce = float(strike_data[s]['ce_oi'] or 0.0)
                s_ce_vol = float(strike_data[s].get('ce_vol', 0.0) or 0.0)
                s_ce_chg = float(strike_data[s]['ce_chg_oi'] or 0.0)
                s_prev_ce = s_ce - s_ce_chg
                if s_prev_ce > 0.0 and s_prev_ce >= 0.25 * max(1.0, avg_ce_oi) and s_ce_chg < 0.0:
                    if (s_ce_vol / s_prev_ce) >= _squeeze_vol_mult and (abs(s_ce_chg) / s_prev_ce) >= _squeeze_oi_chg_min:
                        is_gamma_squeeze = True
                        break

            has_unwind = (unwind_ratio >= _min_unwind_ratio) or is_gamma_squeeze
            has_dominant_support = (sup_write_ratio >= _min_write_ratio) and ((opp_chg / opp_prev) < _opp_build_noise_floor or pcr_chg_ratio >= 1.50)
            if is_extended_move and (not has_unwind):
                return {'confluent': False, 'confluence': False, 'score': 0.0, 'reason': 'LAGGING_PUT_WRITING_ONLY_ON_EXTENDED_MOVE_BLOCKED', 'oi_source_age_secs': round(oi_source_age_secs, 1) if oi_source_age_secs is not None else None, 'oi_extended_mode': True}
            if not (has_unwind or has_dominant_support):
                return {'confluent': False, 'confluence': False, 'score': 0.0, 'reason': 'NO_INSTITUTIONAL_CALL_UNWINDING_FAIL'}

            _call_band_rows = [strike_data[s] for s in _call_band_stks]
            ob_metrics = self._eval_orderbook_pressure(atm_info, 'CALL', strike_band=_call_band_rows)
            # Symmetric 3-strike fresh option volume rate per min (normalizes mismatched poll intervals!)
            _dir_vdiff = sum(float(strike_data[s].get('ce_recent_vol_diff', 0.0) or 0.0) for s in _call_band_stks)
            _opp_vdiff = sum(float(strike_data[s].get('pe_recent_vol_diff', 0.0) or 0.0) for s in _call_band_stks)
            _dir_vrate = sum(float(strike_data[s].get('ce_recent_vol_rate', 0.0) or 0.0) for s in _call_band_stks)
            _opp_vrate = sum(float(strike_data[s].get('pe_recent_vol_rate', 0.0) or 0.0) for s in _call_band_stks)
            _tot_vrate = _dir_vrate + _opp_vrate
            _tot_vdiff = _dir_vdiff + _opp_vdiff
            _recent_vol_ratio = round(_dir_vrate / max(1.0, _opp_vrate), 2) if _tot_vrate > 0.0 else 0.0
            _recent_vol_bonus = 0.0
            if _tot_vrate > 0.0:
                _band_tot_vol = max(1.0, opp_vol + _sym_pe_band_vol)
                if (_tot_vdiff / _band_tot_vol) >= 0.002 and (_dir_vrate / _tot_vrate) < 0.25:
                    return {'confluent': False, 'confluence': False, 'score': 0.0, 'reason': f'RECENT_OPTION_FLOW_OPPOSING_CALL (CE_r={_dir_vrate:.1f}/m vs PE_r={_opp_vrate:.1f}/m)'}
                if _recent_vol_ratio >= 1.50:
                    _recent_vol_bonus = 4.0
                elif _recent_vol_ratio >= 1.15:
                    _recent_vol_bonus = 2.0

            # Wire vol_oi_ratio into scoring (0..3 pts; stock vs index scaled!)
            _voi_ref = 1.0 if is_index else 0.35
            _vol_oi_bonus = round(min(3.0, (vol_oi_ratio / _voi_ref) * 1.5), 2) if vol_oi_ratio >= (0.5 * _voi_ref) else 0.0

            score = 4.0
            if is_gamma_squeeze:
                score += 9.0
            elif has_unwind:
                score += min(7.0, 3.0 + (unwind_ratio / max(0.01, _min_unwind_ratio)) * 2.0)
            if has_dominant_support:
                score += min(5.0, 1.5 + min(3.5, max(0.0, pcr_chg_ratio - 1.0) * 1.4))
            if float(atm_info.get('pe_chg_oi', 0.0) or 0.0) > 0.0:
                score += 2.0
            score += _vol_oi_bonus
            score += ob_metrics['ob_bonus']
            score += _recent_vol_bonus
            score = round(min(30.0, max(4.0, score)), 2)

            return {
                'confluent': True,
                'confluence': True,
                'score': score,
                'reason': 'GAMMA_SQUEEZE_SHORT_COVERING_CONFIRMED' if is_gamma_squeeze else 'CLEAR_CALL_RUNWAY_AND_SUPPORT_WALL',
                'is_gamma_squeeze': is_gamma_squeeze,
                'vol_oi_ratio': vol_oi_ratio,
                'unwind_ratio': round(unwind_ratio, 4),
                'sup_write_ratio': round(sup_write_ratio, 4),
                'pcr_chg_ratio': round(pcr_chg_ratio, 2),
                'recent_vol_diff': round(_dir_vdiff, 2),
                'recent_opp_vol_diff': round(_opp_vdiff, 2),
                'recent_vol_ratio': _recent_vol_ratio,
                'oi_source_age_secs': round(oi_source_age_secs, 1) if oi_source_age_secs is not None else None,
                'oi_extended_mode': bool(is_extended_move),
                'atm_strike': atm_strike,
                'live_spot': ref_spot,
                'expiry_date': active_expiry,
                'atm_info': atm_info,
                'strike_data': strike_data,
                'sorted_strikes': sorted_strikes,
                'atm_ce_ltp': atm_info['ce_ltp'],
                'ob_metrics': ob_metrics,
                'live_chain_verified': True
            }

        else:  # PUT (100% symmetric pure ratios!)
            put_wall_detected = False
            wall_strike_hit = None
            for s in wall_lower:
                s_pe = float(strike_data[s]['pe_oi'] or 0.0)
                s_ce = float(strike_data[s]['ce_oi'] or 0.0)
                s_pe_chg = float(strike_data[s]['pe_chg_oi'] or 0.0)
                s_ce_chg = float(strike_data[s]['ce_chg_oi'] or 0.0)
                _oth_pe = [float(strike_data[x]['pe_oi'] or 0.0) for x in lower_4 + [atm_strike] if x != s]
                _avg_pe_ex = float(np.mean(_oth_pe)) if _oth_pe else float(avg_pe_oi or 1.0)
                _prev_s_pe = s_pe - s_pe_chg
                if _prev_s_pe <= 0.0:
                    continue
                is_active_building_wall = (
                    (s_pe_chg / _prev_s_pe) >= _build_wall_chg_ratio
                    and s_pe >= 1.50 * _avg_pe_ex
                    and (s_pe / max(1.0, s_ce)) >= 1.45
                    and s_pe_chg > 1.40 * max(0.0, s_ce_chg)
                )
                is_massive_static_wall = (
                    s_pe >= 1.90 * _avg_pe_ex
                    and (s_pe / max(1.0, s_ce)) >= 2.00
                    and (s_pe_chg > 0.0 or (s_pe_chg == 0.0 and s_ce_chg <= 0.0))
                )
                if is_active_building_wall or is_massive_static_wall:
                    put_wall_detected = True
                    wall_strike_hit = s
                    break
            if put_wall_detected:
                return {'confluent': False, 'confluence': False, 'score': 0.0, 'reason': f'PUT_SUPPORT_WALL_AT_{int(wall_strike_hit)}'}

            # Include near-ATM 1-strike ITM so ITM Put unwinding & aggressive Call writing are NOT blindspots!
            _near_itm_p = upper_4[:1]
            opp_oi = sum(float(strike_data[s]['pe_oi'] or 0.0) for s in lower_4 + [atm_strike] + _near_itm_p)
            opp_chg = sum(float(strike_data[s]['pe_chg_oi'] or 0.0) for s in lower_4 + [atm_strike] + _near_itm_p)
            sup_oi = sum(float(strike_data[s]['ce_oi'] or 0.0) for s in lower_4[-1:] + [atm_strike] + upper_4)
            sup_chg = sum(float(strike_data[s]['ce_chg_oi'] or 0.0) for s in lower_4[-1:] + [atm_strike] + upper_4)
            opp_prev = opp_oi - opp_chg
            sup_prev = sup_oi - sup_chg
            if opp_prev <= 0.0 or sup_prev <= 0.0:
                return {'confluent': False, 'confluence': False, 'score': 0.0, 'reason': 'INVALID_PRIOR_OI_FAIL_CLOSED'}
            _put_band_stks = [atm_strike] + lower_4[-2:]
            opp_vol = sum(float(strike_data[s].get('pe_vol', 0.0) or 0.0) for s in _put_band_stks)
            _sym_ce_band_vol = sum(float(strike_data[s].get('ce_vol', 0.0) or 0.0) for s in _put_band_stks)
            _min_band_vol = 50.0 if is_index else 5.0
            if opp_vol < _min_band_vol:
                return {'confluent': False, 'confluence': False, 'score': 0.0, 'reason': f'LOW_PUT_OPTION_VOLUME ({int(opp_vol)} < {int(_min_band_vol)})'}

            unwind_ratio = (-opp_chg / opp_prev) if opp_chg < 0.0 else 0.0
            sup_write_ratio = (sup_chg / sup_prev) if sup_chg > 0.0 else 0.0
            cpr_chg_ratio = (sup_chg / opp_chg) if opp_chg > 0.0 else (9.99 if sup_chg > 0.0 else 1.0)
            vol_oi_ratio = round(opp_vol / opp_prev, 3)

            if (opp_chg / opp_prev) >= _opp_build_noise_floor and cpr_chg_ratio < 1.40:
                return {'confluent': False, 'confluence': False, 'score': 0.0, 'reason': f'LOWER_PUT_WRITING_SUPPORT_BLOCKING_RUNWAY (CPR_chg={cpr_chg_ratio:.2f})'}

            is_panic_squeeze = False
            for s in _put_band_stks:
                s_pe = float(strike_data[s]['pe_oi'] or 0.0)
                s_pe_vol = float(strike_data[s].get('pe_vol', 0.0) or 0.0)
                s_pe_chg = float(strike_data[s]['pe_chg_oi'] or 0.0)
                s_prev_pe = s_pe - s_pe_chg
                if s_prev_pe > 0.0 and s_prev_pe >= 0.25 * max(1.0, avg_pe_oi) and s_pe_chg < 0.0:
                    if (s_pe_vol / s_prev_pe) >= _squeeze_vol_mult and (abs(s_pe_chg) / s_prev_pe) >= _squeeze_oi_chg_min:
                        is_panic_squeeze = True
                        break

            has_unwind = (unwind_ratio >= _min_unwind_ratio) or is_panic_squeeze
            has_dominant_resistance = (sup_write_ratio >= _min_write_ratio) and ((opp_chg / opp_prev) < _opp_build_noise_floor or cpr_chg_ratio >= 1.50)
            if is_extended_move and (not has_unwind):
                return {'confluent': False, 'confluence': False, 'score': 0.0, 'reason': 'LAGGING_CALL_WRITING_ONLY_ON_EXTENDED_MOVE_BLOCKED', 'oi_source_age_secs': round(oi_source_age_secs, 1) if oi_source_age_secs is not None else None, 'oi_extended_mode': True}
            if not (has_unwind or has_dominant_resistance):
                return {'confluent': False, 'confluence': False, 'score': 0.0, 'reason': 'NO_INSTITUTIONAL_PUT_UNWINDING_FAIL'}

            _put_band_rows = [strike_data[s] for s in _put_band_stks]
            ob_metrics = self._eval_orderbook_pressure(atm_info, 'PUT', strike_band=_put_band_rows)
            _dir_vdiff = sum(float(strike_data[s].get('pe_recent_vol_diff', 0.0) or 0.0) for s in _put_band_stks)
            _opp_vdiff = sum(float(strike_data[s].get('ce_recent_vol_diff', 0.0) or 0.0) for s in _put_band_stks)
            _dir_vrate = sum(float(strike_data[s].get('pe_recent_vol_rate', 0.0) or 0.0) for s in _put_band_stks)
            _opp_vrate = sum(float(strike_data[s].get('ce_recent_vol_rate', 0.0) or 0.0) for s in _put_band_stks)
            _tot_vrate = _dir_vrate + _opp_vrate
            _tot_vdiff = _dir_vdiff + _opp_vdiff
            _recent_vol_ratio = round(_dir_vrate / max(1.0, _opp_vrate), 2) if _tot_vrate > 0.0 else 0.0
            _recent_vol_bonus = 0.0
            if _tot_vrate > 0.0:
                _band_tot_vol = max(1.0, opp_vol + _sym_ce_band_vol)
                if (_tot_vdiff / _band_tot_vol) >= 0.002 and (_dir_vrate / _tot_vrate) < 0.25:
                    return {'confluent': False, 'confluence': False, 'score': 0.0, 'reason': f'RECENT_OPTION_FLOW_OPPOSING_PUT (PE_r={_dir_vrate:.1f}/m vs CE_r={_opp_vrate:.1f}/m)'}
                if _recent_vol_ratio >= 1.50:
                    _recent_vol_bonus = 4.0
                elif _recent_vol_ratio >= 1.15:
                    _recent_vol_bonus = 2.0

            _voi_ref = 1.0 if is_index else 0.35
            _vol_oi_bonus = round(min(3.0, (vol_oi_ratio / _voi_ref) * 1.5), 2) if vol_oi_ratio >= (0.5 * _voi_ref) else 0.0

            score = 4.0
            if is_panic_squeeze:
                score += 9.0
            elif has_unwind:
                score += min(7.0, 3.0 + (unwind_ratio / max(0.01, _min_unwind_ratio)) * 2.0)
            if has_dominant_resistance:
                score += min(5.0, 1.5 + min(3.5, max(0.0, cpr_chg_ratio - 1.0) * 1.4))
            if float(atm_info.get('ce_chg_oi', 0.0) or 0.0) > 0.0:
                score += 2.0
            score += _vol_oi_bonus
            score += ob_metrics['ob_bonus']
            score += _recent_vol_bonus
            score = round(min(30.0, max(4.0, score)), 2)

            return {
                'confluent': True,
                'confluence': True,
                'score': score,
                'reason': 'PANIC_SQUEEZE_LONG_UNWINDING_CONFIRMED' if is_panic_squeeze else 'CLEAR_PUT_RUNWAY_AND_RESISTANCE_WALL',
                'is_panic_squeeze': is_panic_squeeze,
                'vol_oi_ratio': vol_oi_ratio,
                'unwind_ratio': round(unwind_ratio, 4),
                'sup_write_ratio': round(sup_write_ratio, 4),
                'cpr_chg_ratio': round(cpr_chg_ratio, 2),
                'recent_vol_diff': round(_dir_vdiff, 2),
                'recent_opp_vol_diff': round(_opp_vdiff, 2),
                'recent_vol_ratio': _recent_vol_ratio,
                'oi_source_age_secs': round(oi_source_age_secs, 1) if oi_source_age_secs is not None else None,
                'oi_extended_mode': bool(is_extended_move),
                'atm_strike': atm_strike,
                'live_spot': ref_spot,
                'expiry_date': active_expiry,
                'atm_info': atm_info,
                'strike_data': strike_data,
                'sorted_strikes': sorted_strikes,
                'atm_pe_ltp': atm_info['pe_ltp'],
                'ob_metrics': ob_metrics,
                'live_chain_verified': True
            }

    def compute_option_pricing(self, spot_price: float, direction: str = 'CALL', symbol: str = '', target_price: Optional[float] = None, is_index: bool = False, daily_atr: float = 0.0, risk_pct: Optional[float] = None, eval_mins: Optional[int] = None, is_extended_move: bool = False, intraday_move_pct: Optional[float] = None) -> Dict[str, Any]:
        """
        Fail-Closed Real Option Pricing Engine (ITM Delta 0.65-0.70, DTE >= 2):
        - Completely zero synthetic fallbacks.
        - Strict liquidity gates: ratio premium floor, bid > 0, ask >= bid, vol > 0,
          spread <= 2.5% mid (idx) / 4.5% mid (stk), spread <= 15% of 1R, IV > 0, Theta/1R <= 12%/hr.
        - Executable ask price for entry and bid price for exit.
        """
        sym_clean = symbol.upper().replace('.NS', '').replace('^', '').strip()
        oi_res = self.get_live_dual_oi_confluence(sym_clean, spot_price, direction=direction, target_price=target_price, is_index=is_index, eval_mins=eval_mins, is_extended_move=is_extended_move)
        if not oi_res.get('confluent', False):
            return {
                'is_live_chain_verified': False,
                'is_liquid': False,
                'rejected_reason': f"OI_CONFLUENCE_FAILED: {oi_res.get('reason')}"
            }
        # Wire real live NSE front-expiry Futures OI buildup/unwinding confirmation (indices + stocks!)
        fut_res = self.evaluate_futures_oi_confluence(sym_clean, direction=direction, intraday_move_pct=intraday_move_pct)
        if fut_res.get('fut_hostile_block', False):
            return {
                'is_live_chain_verified': False,
                'is_liquid': False,
                'rejected_reason': f"HOSTILE_FUTURES_{fut_res.get('fut_state', 'OPPOSING')} ({fut_res.get('fut_oi_chg_ratio', 0.0)*100:+.2f}%)"
            }

        exp_str = str(oi_res.get('expiry_date', ''))
        try:
            exp_dt = datetime.datetime.strptime(_expiry_key(exp_str), '%d-%b-%Y')
            exp_tag = exp_dt.strftime('%d%b').upper()
        except Exception:
            return {
                'is_live_chain_verified': False,
                'is_liquid': False,
                'rejected_reason': f'INVALID_EXPIRY_DATE_FAIL_CLOSED ({exp_str})'
            }
        _ist_now_p = get_ist_time()
        dte_days = _trading_days_between(_ist_now_p.date(), exp_dt.date())
        if dte_days < 2:
            return {
                'is_live_chain_verified': False,
                'is_liquid': False,
                'rejected_reason': f'LOW_DTE_REJECTED (TradingDTE={dte_days} < 2)'
            }
        # Consistent fractional trading DTE (252 trading-day basis; eliminates weekend inflation!)
        dte_bs = compute_trading_dte_frac(_ist_now_p, exp_dt.date())

        true_atm_strike = float(oi_res.get('atm_strike', 0.0))
        ref_spot = float(oi_res.get('live_spot', spot_price) or spot_price)
        opt_type = 'CE' if direction.upper() == 'CALL' else 'PE'
        s_data_map = oi_res.get('strike_data') or {}
        sorted_stks = oi_res.get('sorted_strikes') or sorted(s_data_map.keys())
        pfx = 'ce_' if opt_type == 'CE' else 'pe_'
        max_spread_pct = 0.025 if is_index else 0.045
        min_prem_spot = 0.0020 if is_index else 0.0080
        min_sel_vol = 20.0 if is_index else 3.0

        # ITM Strike Selection targeting forward-adjusted Black-76 Delta ~0.65-0.70 (pure ratio checks!)
        target_delta = 0.675
        itm_cands = []
        if sorted_stks and true_atm_strike in sorted_stks:
            a_idx = sorted_stks.index(true_atm_strike)
            if opt_type == 'CE':
                raw_itm = [s for s in sorted_stks[max(0, a_idx - 6):a_idx] if s < ref_spot]
            else:
                raw_itm = [s for s in sorted_stks[a_idx + 1:min(len(sorted_stks), a_idx + 7)] if s > ref_spot]
            for stk_c in raw_itm:
                info_c = s_data_map.get(stk_c) or {}
                iv_c = float(info_c.get(f'{pfx}iv', 0.0) or 0.0)
                bid_c = float(info_c.get(f'{pfx}bid', 0.0) or 0.0)
                ask_c = float(info_c.get(f'{pfx}ask', 0.0) or 0.0)
                bq_c = float(info_c.get(f'{pfx}bid_qty', 0.0) or 0.0)
                aq_c = float(info_c.get(f'{pfx}ask_qty', 0.0) or 0.0)
                vol_c = float(info_c.get(f'{pfx}vol', 0.0) or 0.0)
                if bid_c <= 0.0 or ask_c < bid_c or bq_c <= 0.0 or aq_c <= 0.0 or vol_c < min_sel_vol or iv_c <= 0.0:
                    continue
                if (ask_c / max(1.0, ref_spot)) < min_prem_spot:
                    continue
                mid_c = max(1e-6, 0.5 * (bid_c + ask_c))
                if ((ask_c - bid_c) / mid_c) > max_spread_pct:
                    continue
                g_c = compute_bs_greeks(ref_spot, float(stk_c), dte_bs, iv_c, direction)
                d_c = g_c['delta']
                if 0.58 <= d_c <= 0.78:
                    itm_cands.append((abs(d_c - target_delta), float(stk_c), info_c, round(d_c, 3), g_c))
        if itm_cands:
            itm_cands.sort(key=lambda x: x[0])
            _, sel_strike, sel_info, sel_delta, sel_greeks = itm_cands[0]
        else:
            sel_strike = None
            sel_info = None
            sel_delta = target_delta
            sel_greeks = {'delta': target_delta, 'theta_per_day': 0.0, 'gamma': 0.0}
            if sorted_stks and true_atm_strike in sorted_stks:
                a_idx = sorted_stks.index(true_atm_strike)
                fb_idx = (a_idx - 1) if opt_type == 'CE' else (a_idx + 1)
                if 0 <= fb_idx < len(sorted_stks):
                    fb_stk = float(sorted_stks[fb_idx])
                    fb_inf = s_data_map.get(fb_stk) or {}
                    fb_iv = float(fb_inf.get(f'{pfx}iv', 0.0) or 0.0)
                    fb_bid = float(fb_inf.get(f'{pfx}bid', 0.0) or 0.0)
                    fb_ask = float(fb_inf.get(f'{pfx}ask', 0.0) or 0.0)
                    fb_bq = float(fb_inf.get(f'{pfx}bid_qty', 0.0) or 0.0)
                    fb_aq = float(fb_inf.get(f'{pfx}ask_qty', 0.0) or 0.0)
                    fb_vol = float(fb_inf.get(f'{pfx}vol', 0.0) or 0.0)
                    if fb_inf and fb_bid > 0.0 and fb_ask >= fb_bid and fb_bq > 0.0 and fb_aq > 0.0 and fb_vol >= min_sel_vol and fb_iv > 0.0:
                        fb_g = compute_bs_greeks(ref_spot, fb_stk, dte_bs, fb_iv, direction)
                        fb_d = fb_g['delta']
                        if 0.55 <= fb_d <= 0.85:
                            sel_strike = fb_stk
                            sel_info = fb_inf
                            sel_delta = round(fb_d, 3)
                            sel_greeks = fb_g
            if sel_strike is None or sel_info is None:
                return {
                    'is_live_chain_verified': False,
                    'is_liquid': False,
                    'rejected_reason': 'NO_LIQUID_ITM_DELTA_065_070_STRIKE'
                }

        atm_strike = sel_strike
        atm_info = sel_info
        ltp = float(atm_info.get(f'{pfx}ltp', 0.0))
        bid = float(atm_info.get(f'{pfx}bid', 0.0))
        ask = float(atm_info.get(f'{pfx}ask', 0.0))
        vol = float(atm_info.get(f'{pfx}vol', 0.0))
        iv = float(atm_info.get(f'{pfx}iv', 0.0))
        # Keep band OB metrics from OI scoring; read selected-strike touch qty directly (no discarded ob_bonus call!)
        ob_m = oi_res.get('ob_metrics') or {}
        _sel_bq = float(atm_info.get(f'{pfx}bid_qty', 0.0) or 0.0)
        _sel_aq = float(atm_info.get(f'{pfx}ask_qty', 0.0) or 0.0)
        _sel_tb = float(atm_info.get(f'{pfx}tot_buy', 0.0) or 0.0)
        _sel_ts = float(atm_info.get(f'{pfx}tot_sell', 0.0) or 0.0)
        _sel_ob_r = round(_sel_tb / _sel_ts, 2) if (_sel_tb > 0.0 and _sel_ts > 0.0) else 0.0

        # Strict fail-closed two-sided book validation (never bypass when bid_qty/ask_qty missing!)
        if ltp <= 0.0 or bid <= 0.0 or ask <= 0.0 or ask < bid or vol < min_sel_vol or _sel_bq <= 0.0 or _sel_aq <= 0.0:
            return {
                'is_live_chain_verified': False,
                'is_liquid': False,
                'rejected_reason': 'NO_LIVE_BID_ASK_LIQUIDITY_FAIL_CLOSED'
            }
        # Ratio-based premium floor (replaces raw Rs 12 / Rs 42 / Rs 140 magic numbers!)
        if (ask / max(1.0, ref_spot)) < min_prem_spot:
            return {
                'is_live_chain_verified': False,
                'is_liquid': False,
                'rejected_reason': f'PREM_TO_SPOT_TOO_LOW ({(ask / max(1.0, ref_spot))*100:.2f}% < {min_prem_spot*100:.2f}%)'
            }
        # No-Arbitrage Monotonicity Check: ITM option MUST NOT be cheaper than true ATM option
        _true_atm_info = oi_res.get('atm_info') or {}
        _true_atm_ltp = float(_true_atm_info.get(f'{pfx}ltp', 0.0) or 0.0)
        if sel_strike != true_atm_strike and _true_atm_ltp > 0.0 and ltp < (_true_atm_ltp * 0.98):
            return {
                'is_live_chain_verified': False,
                'is_liquid': False,
                'rejected_reason': f'STALE_NON_MONOTONIC_OPTION_CHAIN (ITM Rs {ltp:.2f} < ATM Rs {_true_atm_ltp:.2f})'
            }

        # Pure ratio Order Book Spread Gate computed against live mid
        mid_p = max(1e-6, 0.5 * (bid + ask))
        spread_abs = round(ask - bid, 2)
        spread_pct = round((spread_abs / mid_p) * 100.0, 2)
        if (spread_abs / mid_p) > max_spread_pct:
            return {
                'is_live_chain_verified': False,
                'is_liquid': False,
                'rejected_reason': f'WIDE_BID_ASK_SPREAD ({spread_pct:.2f}% > {max_spread_pct*100:.2f}%)'
            }
        # Stale / dislocated LTP vs live bid-ask mid sanity check
        if abs(ltp - mid_p) / mid_p > 0.30:
            return {
                'is_live_chain_verified': False,
                'is_liquid': False,
                'rejected_reason': f'LTP_MID_DIVERGENCE_FAIL_CLOSED (LTP Rs {ltp:.2f} vs Mid Rs {mid_p:.2f})'
            }

        # Hard outlier IV guard (FAIL-CLOSED when IV is missing/0.0 so crush risk is never skipped!)
        if iv <= 0.0:
            return {
                'is_live_chain_verified': False,
                'is_liquid': False,
                'rejected_reason': f'MISSING_IV_FAIL_CLOSED ({sym_clean} {opt_type} {atm_strike})'
            }
        max_iv_hard = 55.0 if is_index else 95.0
        if iv > max_iv_hard:
            return {
                'is_live_chain_verified': False,
                'is_liquid': False,
                'rejected_reason': f'HIGH_IV_CRUSH_RISK_FAIL_CLOSED (IV {iv:.1f}%)'
            }

        stk_str = f"{int(atm_strike)}" if atm_strike == int(atm_strike) else f"{atm_strike:.1f}"
        contract_name = f"{sym_clean}{exp_tag}{stk_str}{opt_type}"

        # Executable pricing: Entry at ask, monitoring at bid; pure ratio SL [8%, 22%] of ask!
        entry_p = ask
        eff_delta = float(sel_delta) if (0.50 <= float(sel_delta) <= 0.85) else target_delta
        if is_index:
            idx_sl_pct = 0.0030 if 'BANK' in sym_clean else 0.0025
            spot_opt_sl = round(eff_delta * idx_sl_pct * ref_spot, 2)
            sl_pts = _compute_index_option_sl_pts(sym_clean, entry_p, spot_opt_sl, eff_delta=eff_delta, ref_spot=ref_spot)
        else:
            spot_sl_pct = float(risk_pct) if (risk_pct is not None and 0.0050 <= float(risk_pct) <= 0.0100) else 0.0070
            raw_opt_sl = eff_delta * (spot_sl_pct * ref_spot)
            sl_pts = round(max(0.08 * entry_p, min(0.22 * entry_p, raw_opt_sl)), 2)

        # Pure ratio bid-cushion & spread/1R guards (replaces fixed bid - 0.5!)
        opt_sl = round(max(0.05, entry_p - sl_pts), 2)
        if opt_sl >= (bid * 0.985) or (spread_abs / max(1e-6, sl_pts)) > 0.15:
            return {
                'is_live_chain_verified': False,
                'is_liquid': False,
                'rejected_reason': f'SL_INSIDE_BID_ASK_SPREAD (SL Rs {opt_sl:.2f}, Bid Rs {bid:.2f}, Spread/1R {(spread_abs/max(1e-6, sl_pts))*100:.1f}%)'
            }
        # DTE-aware Theta-to-1R defense: 1 hour of Theta decay cannot exceed 12% of 1R!
        _theta_per_day = float(sel_greeks.get('theta_per_day', 0.0) or 0.0)
        _hourly_theta = _theta_per_day / 6.25
        if _hourly_theta > 0.0 and (_hourly_theta / max(1e-6, sl_pts)) > 0.12:
            return {
                'is_live_chain_verified': False,
                'is_liquid': False,
                'rejected_reason': f'THETA_TO_1R_TOO_HIGH ({(_hourly_theta/max(1e-6, sl_pts))*100:.1f}%/hr > 12%)'
            }
        risk_rs = round(max(0.05, entry_p - opt_sl), 2)
        eff_spot_sl_pct = (risk_rs / eff_delta) / max(1.0, ref_spot)
        _min_noise_sl_pct = 0.0018 if is_index else 0.0040
        if eff_spot_sl_pct < _min_noise_sl_pct:
            return {
                'is_live_chain_verified': False,
                'is_liquid': False,
                'rejected_reason': f'SL_TOO_TIGHT_NOISE_TRAP ({eff_spot_sl_pct*100:.3f}% < {_min_noise_sl_pct*100:.2f}% spot)'
            }
        sl_pts = risk_rs
        t1_pts = round(2.0 * risk_rs, 2)
        t2_pts = round(4.0 * risk_rs, 2)
        opt_t1 = round(entry_p + t1_pts, 2)
        opt_t2 = round(entry_p + t2_pts, 2)

        with _BULK_LOCK:
            _meta_lot_q = int(_BULK_CACHE[sym_clean].get('lot_size', 0) or 0) if (_BULK_CACHE and sym_clean in _BULK_CACHE) else 0
        return {
            'contract': contract_name,
            'nse_identifier': str(atm_info.get(f'{pfx}id', '') or ''),
            'symbol': sym_clean,
            'atm_strike': atm_strike,
            'true_atm_strike': true_atm_strike,
            'selected_strike': atm_strike,
            'delta': round(eff_delta, 3),
            'theta_per_day': round(_theta_per_day, 3),
            'gamma': round(float(sel_greeks.get('gamma', 0.0) or 0.0), 6),
            'eff_spot_sl_pct': round(eff_spot_sl_pct, 5),
            'quantity': _meta_lot_q if _meta_lot_q > 0 else None,
            'expiry_date': exp_str,
            'dte': dte_days,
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
            'oi_reason': str(oi_res.get('reason', '')),
            'is_gamma_squeeze': bool(oi_res.get('is_gamma_squeeze', False)),
            'is_panic_squeeze': bool(oi_res.get('is_panic_squeeze', False)),
            'vol_oi_ratio': float(oi_res.get('vol_oi_ratio', 0.0) or 0.0),
            'unwind_ratio': float(oi_res.get('unwind_ratio', 0.0) or 0.0),
            'sup_write_ratio': float(oi_res.get('sup_write_ratio', 0.0) or 0.0),
            'fut_score': float(fut_res.get('fut_score', 0.0)),
            'fut_state': str(fut_res.get('fut_state', 'UNAVAILABLE')),
            'fut_oi': float(fut_res.get('fut_oi', 0.0) or 0.0),
            'fut_chg_oi': float(fut_res.get('fut_chg_oi', 0.0) or 0.0),
            'fut_oi_chg_ratio': float(fut_res.get('fut_oi_chg_ratio', 0.0) or 0.0),
            'fut_pchange': float(fut_res.get('fut_pchange', 0.0) or 0.0),
            'fut_turnover_cr': float(fut_res.get('fut_turnover_cr', 0.0) or 0.0),
            'recent_vol_diff': float(oi_res.get('recent_vol_diff', 0.0) or 0.0),
            'recent_opp_vol_diff': float(oi_res.get('recent_opp_vol_diff', 0.0) or 0.0),
            'recent_vol_ratio': float(oi_res.get('recent_vol_ratio', 0.0) or 0.0),
            'band_ob_ratio': float(ob_m.get('band_ob_ratio', 0.0)),
            'oi_source_age_secs': oi_res.get('oi_source_age_secs'),
            'oi_extended_mode': bool(oi_res.get('oi_extended_mode', is_extended_move)),
            'ob_metrics': ob_m,
            'ob_buy_ratio': _sel_ob_r,
            'tot_buy_qty': _sel_tb,
            'tot_sell_qty': _sel_ts,
            'bid_qty': _sel_bq,
            'ask_qty': _sel_aq,
            'atm_info': oi_res.get('atm_info', atm_info),
            'selected_info': atm_info,
            'is_liquid': True,
            'is_live_chain_verified': True
        }

    def get_option_quote(self, symbol: str, contract_identifier: Optional[str] = None, strike: Optional[float] = None, side: str = 'CE') -> Optional[Dict[str, Any]]:
        """
        Retrieves real-time option quote strictly from live NSE Option Chain (Fail-Closed).
        """
        import re
        sym_clean = symbol.upper().replace('.NS', '').replace('^', '').strip()
        def _parse_contract_exp_hint(cid_raw: str) -> Tuple[Optional[str], Optional[Tuple[int, int]]]:
            c_up_h = str(cid_raw).upper()
            # 1. ISO YYYY-MM-DD first (preserve full year!)
            m_iso = re.search(r'(\d{4})-(\d{2})-(\d{2})', c_up_h)
            if m_iso:
                try:
                    dt_h = datetime.datetime(int(m_iso.group(1)), int(m_iso.group(2)), int(m_iso.group(3)))
                    return dt_h.strftime('%d-%b-%Y').upper(), m_iso.span()
                except ValueError:
                    return None, None
            # 2. DD-MMM[-20YY] or DDMMM[20YY] — require >=4 digits after inline year so 4-digit strikes like '2026CE' are NEVER eaten as a year!
            m_a = re.search(r'(\d{2})-?(JAN|FEB|MAR|APR|MAY|JUN|JUL|AUG|SEP|OCT|NOV|DEC)(?:-(20(?:2[4-9]|3[0-5]))|(20(?:2[4-9]|3[0-5]))(?=\d{4,}(?:CE|PE)$)|-\d{2}\b)?', c_up_h)
            if m_a:
                _yr_h = m_a.group(3) or m_a.group(4)
                if _yr_h:
                    return f"{m_a.group(1)}-{m_a.group(2).upper()}-{_yr_h}", m_a.span()
                return f"{m_a.group(1)}-{m_a.group(2).upper()}", m_a.span()
            # 3. DD-MM[-YYYY]
            m_n = re.search(r'(\d{2})-(\d{2})(?:-(20(?:2[4-9]|3[0-5]))|-\d{2}\b)?', c_up_h)
            if m_n:
                try:
                    _yr_n = int(m_n.group(3)) if m_n.group(3) else get_ist_time().year
                    try:
                        dt_h = datetime.datetime(_yr_n, int(m_n.group(2)), int(m_n.group(1)))
                    except ValueError:
                        dt_h = datetime.datetime(2028, int(m_n.group(2)), int(m_n.group(1)))
                    return (dt_h.strftime('%d-%b-%Y').upper() if m_n.group(3) else dt_h.strftime('%d-%b').upper()), m_n.span()
                except ValueError:
                    return None, None
            return None, None

        target_exp_hint = None
        _exp_span = None
        if contract_identifier:
            target_exp_hint, _exp_span = _parse_contract_exp_hint(str(contract_identifier))
            if not target_exp_hint:
                # Fail-closed: never silently query a default/wrong expiry for an unparsed contract identifier!
                return None
        oc_data = self.fetch_live_option_chain_data(sym_clean, target_expiry_hint=target_exp_hint)
        _oc_recs = (oc_data.get('records') or {}) if isinstance(oc_data, dict) else {}
        if not _is_oc_timestamp_fresh(_oc_recs, max_age_secs=300.0):
            return None
        _oc_rows = _oc_recs.get('data') or []
        if not _oc_rows:
            return None

        target_strike = float(strike) if strike is not None else None
        target_side = side.upper() if side else 'CE'

        if contract_identifier:
            c_str = str(contract_identifier).strip()
            for item in _oc_rows:
                item_strike = clean_num(item.get('strikePrice', 0.0))
                for s in ['CE', 'PE']:
                    side_dict = item.get(s)
                    if side_dict and side_dict.get('identifier') == c_str:
                        ltp = clean_num(side_dict.get('lastPrice', 0.0))
                        bid = clean_num(side_dict.get('buyPrice1') or side_dict.get('bidprice') or side_dict.get('bidPrice') or 0.0)
                        ask = clean_num(side_dict.get('sellPrice1') or side_dict.get('askPrice') or 0.0)
                        bid_qty = clean_num(side_dict.get('buyQuantity1') or side_dict.get('bidQty') or 0.0)
                        vol = int(clean_num(side_dict.get('totalTradedVolume', 0.0)))
                        return {
                            'contract': side_dict.get('identifier', c_str),
                            'symbol': sym_clean,
                            'strike': clean_num(side_dict.get('strikePrice', item_strike)),
                            'side': s,
                            'ltp': ltp,
                            'bid': bid,
                            'ask': ask,
                            'bid_qty': bid_qty,
                            'volume': vol,
                            'oi': int(clean_num(side_dict.get('openInterest', 0.0))),
                            'change_oi': int(clean_num(side_dict.get('changeinOpenInterest', 0.0))),
                            'iv': clean_num(side_dict.get('impliedVolatility', 0.0)),
                            'timestamp': time.time(),
                            'valid': (bid > 0 and ask >= bid and bid_qty > 0 and vol > 0)
                        }

            # Strip matched expiry substring BEFORE parsing strike (prevents year '2026' being misread as strike!)
            _c_for_stk = (c_str[:_exp_span[0]] + ' ' + c_str[_exp_span[1]:]).strip() if _exp_span else c_str
            m_after = re.search(r'(CE|PE)\s*(\d+(?:\.\d+)?)$', _c_for_stk, re.IGNORECASE)
            m_before = re.search(r'(\d+(?:\.\d+)?)\s*(CE|PE)$', _c_for_stk, re.IGNORECASE)
            if m_before:
                target_strike = float(m_before.group(1))
                target_side = m_before.group(2).upper()
            elif m_after:
                target_side = m_after.group(1).upper()
                target_strike = float(m_after.group(2))
            else:
                m_before_any = re.search(r'(\d+(?:\.\d+)?)\s*(CE|PE)', _c_for_stk, re.IGNORECASE)
                if m_before_any:
                    target_strike = float(m_before_any.group(1))
                    target_side = m_before_any.group(2).upper()

        if target_strike is None:
            return None

        target_exp_pat = target_exp_hint

        # Strict Fail-Closed: NEVER fall back to a different expiry's premium (check row expiryDates & selected_expiry!)
        require_exp = bool(target_exp_pat)
        _sel_exp_hdr = str(_oc_recs.get('selected_expiry', '') or '')
        for item in _oc_rows:
            item_strike = clean_num(item.get('strikePrice', 0.0))
            side_dict = item.get(target_side)
            if not side_dict:
                continue
            if require_exp:
                item_exp = str(side_dict.get('expiryDate') or item.get('expiryDate') or item.get('expiryDates') or _sel_exp_hdr or '')
                if not _expiry_matches_hint(item_exp, target_exp_pat):
                    continue
            row_strike = clean_num(side_dict.get('strikePrice', item_strike))
            if row_strike > 0.0 and abs(row_strike - target_strike) < 0.1:
                ltp = clean_num(side_dict.get('lastPrice', 0.0))
                bid = clean_num(side_dict.get('buyPrice1') or side_dict.get('bidprice') or side_dict.get('bidPrice') or 0.0)
                ask = clean_num(side_dict.get('sellPrice1') or side_dict.get('askPrice') or 0.0)
                bid_qty = clean_num(side_dict.get('buyQuantity1') or side_dict.get('bidQty') or 0.0)
                vol = int(clean_num(side_dict.get('totalTradedVolume', 0.0)))
                return {
                    'contract': side_dict.get('identifier', contract_identifier or f"{sym_clean}_{int(target_strike or 0)}_{target_side}"),
                    'symbol': sym_clean,
                    'strike': row_strike,
                    'side': target_side,
                    'ltp': ltp,
                    'bid': bid,
                    'ask': ask,
                    'bid_qty': bid_qty,
                    'volume': vol,
                    'oi': int(clean_num(side_dict.get('openInterest', 0.0))),
                    'change_oi': int(clean_num(side_dict.get('changeinOpenInterest', 0.0))),
                    'iv': clean_num(side_dict.get('impliedVolatility', 0.0)),
                    'timestamp': time.time(),
                    'valid': (bid > 0 and ask >= bid and bid_qty > 0 and vol > 0)
                }

        return None


# Global Aliases for seamless repository compatibility
LiveDataFeed = LiveMarketDataFeed
LiveMarketDataFeed = LiveDataFeed
