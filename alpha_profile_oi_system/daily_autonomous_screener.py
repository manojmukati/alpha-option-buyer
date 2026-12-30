# -*- coding: utf-8 -*-
"""
daily_autonomous_screener.py
============================
Clean Production CLI Wrapper for the Alpha 5-Pillar Institutional Engine.
All dead/duplicate legacy screener blocks have been removed so only one clean
production pipeline (alpha_5pillar_institutional_engine.py) executes everywhere.
"""

import os
import sys

CURRENT_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.dirname(CURRENT_DIR)
for p in [CURRENT_DIR, PROJECT_ROOT]:
    if p not in sys.path:
        sys.path.insert(0, p)

from alpha_profile_oi_system.alpha_5pillar_institutional_engine import (
    Alpha5PillarInstitutionalEngine,
    check_github_actions_concurrency_guard,
    is_in_active_trading_slab,
    get_ist_time,
)

if __name__ == '__main__':
    screener = Alpha5PillarInstitutionalEngine()
    if '--backtest' in sys.argv:
        screener.run_authoritative_5day_backtest()
    elif '--eod-audit' in sys.argv or '--send-journal' in sys.argv:
        screener.run_eod_analysis_and_dispatch()
    elif '--single-pass' in sys.argv:
        screener.run_screener(ignore_window=('--ignore-window' in sys.argv))
    elif '--slab-session' in sys.argv:
        if not check_github_actions_concurrency_guard():
            sys.exit(0)
        screener.run_live_slab_session(interval_seconds=180)
    else:
        if not check_github_actions_concurrency_guard():
            sys.exit(0)
        ist_now = get_ist_time()
        tot_m = ist_now.hour * 60 + ist_now.minute
        ignore_win = ('--ignore-window' in sys.argv)
        if ignore_win:
            screener.run_screener(ignore_window=True)
        elif ist_now.weekday() >= 5:
            print(f"[WEEKEND SKIP]: {ist_now.strftime('%A %d-%b-%Y')} is non-trading day.")
        elif is_in_active_trading_slab(ist_now) or (565 <= tot_m < 570) or (790 <= tot_m < 795):
            screener.run_live_slab_session(interval_seconds=180)
        else:
            if tot_m > 675:
                try:
                    screener.update_open_paper_trades(force_slab_close=True)
                except Exception as _ce:
                    print(f"[OUTSIDE WINDOW FORCE-CLOSE ERROR]: {_ce}")
            screener.run_screener(ignore_window=False)
