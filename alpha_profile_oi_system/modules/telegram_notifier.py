import datetime
import html
import re
import os
import sys
import json
import time
import requests

class TelegramNotifier:
    """
    Institutional Momentum Telegram Notification Engine.
    - 4-Minute Execution Buffer Pre-Alerts (T_sig)
    - Confirmed Entry Alerts (T_sig + 4 min) with Real NSE Strikes & Spot Targets (+100-150 Index, +30-60 Stocks)
    - Momentum Impulse & Stall Exit Alerts (12-26 Mins, No 60+m Stagnation)
    - Automated Failed Signal Post-Mortem Diagnostic Alerts
    """
    def __init__(self, config_path=None):
        if config_path is None:
            p1 = os.path.join(os.path.dirname(__file__), "..", "config", "telegram_config.json")
            
            config_path = p1
            
        self.config_path = config_path
        self.bot_token = ""
        self.owner_chat_id = ""
        self.group_chat_ids = []
        self.load_config()
        self.base_url = f"https://api.telegram.org/bot{self.bot_token}" if self.bot_token else ""

    def load_config(self):
        # 0. Securely load from git-ignored .env file if available (never hardcoded in code)
        repo_root = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
        env_candidates = [
            os.path.join(repo_root, ".env"),
            os.path.join(os.path.dirname(self.config_path), ".env"),
            ".env"
        ]
        for ep in env_candidates:
            if os.path.exists(ep):
                try:
                    with open(ep, "r", encoding="utf-8") as env_f:
                        for line in env_f:
                            line = line.strip()
                            if line and not line.startswith("#") and "=" in line:
                                k, v = line.split("=", 1)
                                k = k.strip()
                                v = v.strip().strip("'\"")
                                if k not in os.environ and v:
                                    os.environ[k] = v
                except Exception:
                    pass

        # 1. Read directly from GitHub Secrets / Environment variables
        env_token = os.environ.get('TELEGRAM_BOT_TOKEN', '').strip()
        env_owner = os.environ.get('TELEGRAM_CHAT_ID', '').strip()
        env_group = os.environ.get('TELEGRAM_GROUP_ID', '').strip()

        if env_token and env_token.lower() != 'none':
            self.bot_token = env_token
        if env_owner and env_owner.lower() != 'none':
            self.owner_chat_id = env_owner
        if env_group and env_group.lower() != 'none':
            self.group_chat_ids = list(dict.fromkeys([g.strip() for g in env_group.split(',') if g.strip() and g.strip().lower() != 'none']))

        # 2. Local config fallback (also loads group_chat_ids when env only sets token+owner!)
        if (not self.bot_token or not self.owner_chat_id or not self.group_chat_ids) and os.path.exists(self.config_path):
            try:
                with open(self.config_path, "r", encoding="utf-8") as f:
                    cfg = json.load(f) or {}
                    if isinstance(cfg, dict):
                        if not self.bot_token:
                            bt = str(cfg.get("bot_token") or "").strip()
                            if bt and bt.lower() != "none":
                                self.bot_token = bt
                        if not self.owner_chat_id:
                            oc = str(cfg.get("chat_id") or cfg.get("owner_chat_id") or "").strip()
                            if oc and oc.lower() != "none":
                                self.owner_chat_id = oc
                        if not self.group_chat_ids:
                            raw_grp = cfg.get("group_chat_ids") or []
                            grp = list(raw_grp) if isinstance(raw_grp, list) else ([raw_grp] if raw_grp else [])
                            for cid in (cfg.get("chat_ids") or []):
                                if cid is not None and str(cid).strip().startswith("-") and str(cid).strip() not in [str(g).strip() for g in grp]:
                                    grp.append(str(cid).strip())
                            self.group_chat_ids = list(dict.fromkeys([str(g).strip() for g in grp if g is not None and str(g).strip() and str(g).strip().lower() != "none"]))
            except Exception as e:
                self._safe_print(f"[TELEGRAM CONFIG ERROR]: {e}")
        self.base_url = f"https://api.telegram.org/bot{self.bot_token}" if self.bot_token else ""

    def is_configured(self):
        bt = str(getattr(self, 'bot_token', '') or '').strip()
        oc = str(getattr(self, 'owner_chat_id', '') or '').strip()
        return bool(bt and oc and bt != "YOUR_BOT_TOKEN_HERE" and bt.lower() != "none" and oc.lower() != "none")

    def _safe_print(self, msg):
        try:
            print(msg)
        except UnicodeEncodeError:
            print(msg.encode(sys.stdout.encoding or 'ascii', errors='replace').decode(sys.stdout.encoding or 'ascii'))

    def _is_spreadsheet_file(self, file_path):
        return str(file_path or "").lower().endswith(('.xlsx', '.xlsm', '.xlsb', '.xls', '.csv', '.ods', '.tsv'))

    def _send_document_to_chat(self, url, cid, file_path, caption="", max_attempts=2):
        cap_safe = str(caption or "")[:1024]
        cur_cap = cap_safe
        cur_mode = "HTML"
        res = {"ok": False}
        for attempt in range(1, max_attempts + 1):
            try:
                with open(file_path, "rb") as doc_f:
                    data = {"chat_id": cid, "caption": cur_cap}
                    if cur_mode:
                        data["parse_mode"] = cur_mode
                    resp = requests.post(url, data=data, files={"document": doc_f}, timeout=(5, 25))
                try:
                    res = resp.json()
                except Exception:
                    res = {"ok": False, "description": f"HTTP {resp.status_code}"}
                if res.get("ok"):
                    self._safe_print(f"[TELEGRAM DOCUMENT SUCCESS for {cid}]")
                    return res
                warn_desc = str(res.get("description", ""))
                if cur_mode and ("can't parse entities" in warn_desc.lower()):
                    cur_cap = html.unescape(re.sub(r"</?(?:b|i|code|pre|a|u|s|tg-spoiler)\b[^>]*>", "", cap_safe, flags=re.IGNORECASE))[:1024]
                    cur_mode = None
                    continue
                retry_after = (res.get("parameters") or {}).get("retry_after")
                if (resp.status_code == 429 or retry_after is not None) and attempt < max_attempts:
                    ra_val = float(retry_after) if retry_after is not None else 2.0
                    if ra_val > 15.0:
                        return res
                    time.sleep(max(1.0, ra_val + 0.3))
                    continue
                if resp.status_code >= 500 and attempt < max_attempts:
                    time.sleep(1.5 * attempt)
                    continue
                self._safe_print(f"[TELEGRAM DOCUMENT WARNING for {cid}]: {warn_desc or res}")
                return res
            except Exception as e:
                self._safe_print(f"[TELEGRAM ERROR send_document for {cid} (attempt {attempt}/{max_attempts})]: {e}")
                res = {"ok": False, "error": str(e)}
                if attempt < max_attempts:
                    time.sleep(1.5 * attempt)
        return res

    def send_document(self, file_path, caption="", send_to_group=False):
        if not self.is_configured():
            self._safe_print(f"[TELEGRAM SIMULATED DOCUMENT]: {file_path} | Caption: {caption}")
            return {"ok": True, "simulated": True}
        if not os.path.exists(file_path):
            self._safe_print(f"[TELEGRAM ERROR]: File {file_path} does not exist.")
            return {"ok": False, "reason": "file_not_found"}

        # Strict Security Mandate: Excel & CSV files contain private journal PnL and trade logs.
        # They must NEVER go to the Telegram group. Enforce owner-only dispatch for spreadsheets.
        if self._is_spreadsheet_file(file_path):
            send_to_group = False

        raw_recips = [self.owner_chat_id] + ([g for g in self.group_chat_ids if g] if send_to_group else [])
        all_recipients = list(dict.fromkeys([str(r) for r in raw_recips if r]))
        url = f"{self.base_url}/sendDocument"
        overall_ok = True
        res = {"ok": False}
        for idx_r, cid in enumerate(all_recipients):
            if idx_r > 0:
                time.sleep(0.35)
            cur_res = self._send_document_to_chat(url, cid, file_path, caption=caption, max_attempts=2)
            res = cur_res
            overall_ok = overall_ok and bool(cur_res.get("ok"))
        out = dict(res)
        out["ok"] = bool(overall_ok and bool(all_recipients))
        return out


    def send_document_to_group(self, file_path, caption=""):
        """Sends non-spreadsheet document to official Telegram group/channel(s)."""
        groups = list(dict.fromkeys([str(g) for g in (getattr(self, 'group_chat_ids', None) or []) if g]))
        if not self.is_configured() or not groups:
            return {"ok": False, "reason": "not_configured"}
        if not os.path.exists(file_path):
            return {"ok": False, "reason": "file_not_found"}
        # Security Mandate: spreadsheets contain private PnL and must NEVER go to group chats.
        if self._is_spreadsheet_file(file_path):
            return {"ok": False, "reason": "blocked_spreadsheet_group_security"}
        url = f"{self.base_url}/sendDocument"
        all_ok = True
        last_res = {"ok": False}
        for idx_g, target_group in enumerate(groups):
            if idx_g > 0:
                time.sleep(0.35)
            cur_res = self._send_document_to_chat(url, target_group, file_path, caption=caption, max_attempts=2)
            last_res = cur_res
            all_ok = all_ok and bool(cur_res.get("ok"))
        out = dict(last_res)
        out["ok"] = bool(all_ok)
        return out

    def send_document_to_owner_with_approval_prompt(self, file_path, caption=""):
        """Sends private journal/report strictly to the OWNER only. NEVER to group chat IDs."""
        if not self.is_configured():
            self._safe_print(f"[TELEGRAM SIMULATED OWNER DOCUMENT]: {file_path} | Caption: {caption}")
            return {"ok": True, "simulated": True}
        if not os.path.exists(file_path):
            self._safe_print(f"[TELEGRAM ERROR]: File {file_path} does not exist.")
            return {"ok": False, "reason": "file_not_found"}
        url = f"{self.base_url}/sendDocument"
        return self._send_document_to_chat(url, self.owner_chat_id, file_path, caption=caption, max_attempts=2)

    def _send_to_single_chat(self, url, cid, text, parse_mode="HTML", max_attempts=3):
        """Posts a message to a single Telegram chat ID with 429 retry_after, safe HTML fallback, and transient network retries."""
        res = {"ok": False}
        cur_text = str(text or "")[:4096]
        cur_mode = parse_mode
        for attempt in range(1, max_attempts + 1):
            try:
                payload = {"chat_id": cid, "text": cur_text}
                if cur_mode:
                    payload["parse_mode"] = cur_mode
                resp = requests.post(url, json=payload, timeout=(5, 10))
                try:
                    res = resp.json()
                except Exception:
                    res = {"ok": False, "description": f"HTTP {resp.status_code}"}
                if res.get("ok"):
                    # Use _safe_print so cp1252 consoles never throw after a successful HTTP send (prevents duplicate messages!)
                    self._safe_print(f"[TELEGRAM DISPATCH SUCCESS for {cid}]")
                    return res

                warn_desc = str(res.get("description", ""))
                if cur_mode and ("can't parse entities" in warn_desc.lower()):
                    cur_text = html.unescape(re.sub(r"</?(?:b|i|code|pre|a|u|s|tg-spoiler)\b[^>]*>", "", str(text or ""), flags=re.IGNORECASE))[:4096]
                    cur_mode = None
                    try:
                        fb_resp = requests.post(url, json={"chat_id": cid, "text": cur_text}, timeout=(5, 10))
                        try:
                            fb_res = fb_resp.json()
                        except Exception:
                            fb_res = {"ok": False, "description": f"HTTP {fb_resp.status_code}"}
                        if fb_res.get("ok"):
                            self._safe_print(f"[TELEGRAM DISPATCH SUCCESS (plain fallback) for {cid}]")
                        return fb_res
                    except Exception as _fb_e:
                        self._safe_print(f"[TELEGRAM PLAIN FALLBACK ERROR for {cid}]: {_fb_e}")
                        if attempt < max_attempts:
                            time.sleep(1.5 * attempt)
                            continue
                        return {"ok": False, "error": str(_fb_e)}

                retry_after = (res.get("parameters") or {}).get("retry_after")
                if resp.status_code == 429 or retry_after is not None or "too many requests" in warn_desc.lower():
                    ra_val = (float(retry_after) if retry_after is not None else 2.0) + 0.3
                    if ra_val > 15.0:
                        self._safe_print(f"[TELEGRAM 429 LONG COOLDOWN for {cid}]: retry_after={ra_val:.1f}s > 15s cap; failing fast.")
                        return res
                    if attempt < max_attempts:
                        wait_s = max(1.0, ra_val)
                        self._safe_print(f"[TELEGRAM 429 RATE LIMIT for {cid}]: sleeping {wait_s:.1f}s (attempt {attempt}/{max_attempts})")
                        time.sleep(wait_s)
                        continue
                elif resp.status_code >= 500 and attempt < max_attempts:
                    wait_s = 1.5 * attempt
                    self._safe_print(f"[TELEGRAM HTTP {resp.status_code} RETRY for {cid}]: sleeping {wait_s:.1f}s (attempt {attempt}/{max_attempts})")
                    time.sleep(wait_s)
                    continue

                self._safe_print(f"[TELEGRAM DISPATCH WARNING for {cid}]: {warn_desc or res}")
                return res
            except Exception as e:
                self._safe_print(f"[TELEGRAM ERROR for {cid} (attempt {attempt}/{max_attempts})]: {e}")
                if attempt < max_attempts:
                    time.sleep(1.5 * attempt)
        return res

    def send_broadcast_message(self, text, parse_mode="HTML", is_trade_signal=False):
        if not self.is_configured():
            self._safe_print("[TELEGRAM SIMULATED ALERT]:")
            self._safe_print(text)
            self._safe_print("-" * 50)
            return {"ok": True, "simulated": True, "owner_ok": True, "group_ok": True}

        # User Rule: Trade signals broadcast to Group AND Chatbot.
        # Routine status/heartbeats/scan updates go strictly to Chatbot ONLY (Never spam the group).
        if is_trade_signal:
            grp_dedup = list(dict.fromkeys([str(g) for g in self.group_chat_ids if g and str(g) != str(self.owner_chat_id)]))
            all_recipients = [str(self.owner_chat_id)] + grp_dedup
        else:
            all_recipients = [str(self.owner_chat_id)]

        url = f"{self.base_url}/sendMessage"
        owner_ok = False
        has_groups = is_trade_signal and (len(all_recipients) > 1)
        group_ok = (not has_groups)
        group_seen = False
        last_res = {"ok": False}

        for idx_r, cid in enumerate(all_recipients):
            if idx_r > 0:
                time.sleep(0.35)
            last_res = self._send_to_single_chat(url, cid, text, parse_mode=parse_mode, max_attempts=3)
            ok_now = bool(last_res.get("ok"))
            if str(cid) == str(self.owner_chat_id):
                owner_ok = ok_now
            else:
                group_ok = bool(ok_now) if (not group_seen) else (group_ok and ok_now)
                group_seen = True

        if is_trade_signal and has_groups and not group_ok:
            self._safe_print(f"[TELEGRAM GROUP ALERT FAILURE]: owner_ok={owner_ok}, group_ok={group_ok} after retries!")

        out = dict(last_res)
        out["owner_ok"] = owner_ok
        out["group_ok"] = group_ok
        out["ok"] = bool(owner_ok and group_ok)
        return out

    def send_pre_alert(self, signal):
        """Dispatched at T_sig: Gives human trader 4 full minutes to prepare."""
        sym = html.escape(str(signal.get("Symbol", "")))
        opt_type = html.escape(str(signal.get("Type", "CE")))
        contract = html.escape(str(signal.get("Strike_Contract", "")))
        spot_p = float(signal.get("Spot_Entry", signal.get("spot_price", 0)))
        alert_t = html.escape(str(signal.get("Alert_Time", "")))
        is_index = str(signal.get("Symbol", "")).upper() in ["NIFTY", "BANKNIFTY", "FINNIFTY", "MIDCPNIFTY"]
        spot_tgt_txt = "Dynamic 2R / 4R (per actual SL)"
        
        lines = [
            "🚨 <b>INSTITUTIONAL MOMENTUM PRE-ALERT (4-MIN BUFFER)</b>",
            "━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━",
            f"⚡ <b>SYMBOL:</b> <b>{sym}</b> ({opt_type})",
            f"🎯 <b>REAL NSE CONTRACT:</b> <code>{contract}</code>",
            f"📊 <b>BREAKOUT SPOT:</b> Rs. {spot_p:,.2f} (Confluence Confirmed)",
            f"⏰ <b>ALERT TIME:</b> <b>{alert_t}</b> (12-Hour IST)",
            f"🎯 <b>MANDATE SPOT MOVE:</b> <b>{spot_tgt_txt}</b>",
            "━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━",
            "⏳ <b>CONFIRMATION BUFFER WINDOW: 4 FULL MINUTES</b>",
            "• Human trader has 4 minutes to view alert & open broker terminal.",
            "• Entry will fill ONLY if breakout level sustains without collapsing.",
            "• Zero 2-minute trap risk: If price rejects during buffer, trade is ABORTED.",
            "━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━",
            "🛡️ <i>Confluence: RVOL ≥ 2.0x | CVD Trend Aligned | 35-Min Base Squeeze</i>"
        ]
        return self.send_broadcast_message("\n".join(lines), is_trade_signal=True)

    def send_trade_alert(self, trade):
        """Dispatched at T_sig + 4 min: Confirmed order fill."""
        raw_sym = str(trade.get("Symbol", trade.get("Stock_Index", "")))
        sym = html.escape(raw_sym)
        opt_type = html.escape(str(trade.get("Type", trade.get("Option_Action", "CE"))))
        contract = html.escape(str(trade.get("Strike_Contract", trade.get("Contract", ""))))
        spot_entry = float(trade.get("Spot_Entry", trade.get("Spot_Price", 0)))
        entry_t = html.escape(str(trade.get("Entry_Time", trade.get("Signal_Time_IST", ""))))
        buy_p = float(trade.get("Option_Buy_Price", trade.get("Entry_Price_INR", 0)))
        sl_p = float(trade.get("Stop_Loss_Price", trade.get("Stop_Loss_INR", 0)))
        tgt_p = float(trade.get("Target_Price", trade.get("Target_1_INR", 0)))
        lot_sz = int(trade.get("Lot_Size", trade.get("Quantity", 50)))
        lots = html.escape(str(trade.get("Lots", "1x")))
        
        is_index = raw_sym.upper() in ["NIFTY", "BANKNIFTY", "FINNIFTY", "MIDCPNIFTY"]
        risk_pts = round(buy_p - sl_p, 2)
        risk_disp = f"-{risk_pts:.2f} pts" if risk_pts >= 0 else f"+{abs(risk_pts):.2f} pts (locked)"
        tgt_pts = round(tgt_p - buy_p, 2)
        spot_tgt_txt = "Dynamic 2R / 4R (per actual SL)"
        
        lines = [
            "🟢 <b>CONFIRMED MOMENTUM OPTION BUY ORDER</b>",
            "━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━",
            f"📌 <b>CONTRACT:</b> <code>{contract}</code> (Real NSE Archive)",
            f"📍 <b>ENTRY TIME:</b> <b>{entry_t}</b> (12-Hour IST)",
            f"📈 <b>SPOT ENTRY:</b> Rs. {spot_entry:,.2f}",
            f"🎯 <b>SPOT TARGET MANDATE:</b> <b>{spot_tgt_txt}</b>",
            "━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━",
            f"💰 <b>OPTION BUY PRICE:</b> <b>Rs. {buy_p:,.2f}</b> (Real Traded LTP)",
            f"🛑 <b>STOP LOSS PRICE:</b> <b>Rs. {sl_p:,.2f}</b> ({risk_disp} | Strict Capital Defense)",
            f"🚀 <b>OPTION TARGET:</b> <b>Rs. {tgt_p:,.2f}</b> (+{tgt_pts:.2f} pts | Asymmetric 1R:2R:4R Payoff)",
            f"⏱️ <b>HOLDING RULE:</b> <b>45m Theta Timeout | 11:15 / 14:15 Slab Close</b>",
            f"📦 <b>LOT SIZING:</b> {lots} ({lot_sz} per lot)",
            "━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━",
            "⚡ <i>Fast Momentum Rule: Exit on target or 9 EMA momentum stall. Never hold drifting options.</i>"
        ]
        return self.send_broadcast_message("\n".join(lines), is_trade_signal=True)

    def send_exit_alert(self, trade):
        """Dispatched on trade close: Target, Momentum Stall, or SL."""
        contract = html.escape(str(trade.get("Strike_Contract", trade.get("Option_Contract", ""))))
        now_ist = datetime.datetime.now(datetime.timezone(datetime.timedelta(hours=5, minutes=30)))
        exit_t_raw = str(trade.get("Exit_Time") or now_ist.strftime("%I:%M:%S %p IST")).strip()
        exit_t = html.escape(exit_t_raw if "IST" in exit_t_raw.upper() else f"{exit_t_raw} IST")
        try:
            exit_p = float(str(trade.get("Option_Exit_Price", trade.get("Exit_Price_INR", 0)) or 0).replace(",", ""))
        except Exception:
            exit_p = 0.0
        net_pnl_raw = trade.get("Net_PnL", trade.get("Net_PnL_INR", "Rs. 0.00"))
        net_pnl_disp = str(net_pnl_raw).strip()
        if "INR" not in net_pnl_disp.upper():
            net_pnl_disp = f"{net_pnl_disp} INR"
        net_pnl = html.escape(net_pnl_disp)
        hold_m = html.escape(str(trade.get("Holding_Mins", trade.get("Holding_Minutes", "N/A"))))
        reason_raw = trade.get("Exit_Reason", trade.get("Outcome", "EXIT"))
        reason = html.escape(str(reason_raw))
        try:
            pts_cap = float(str(trade.get("Points_Captured", 0.0) or 0.0).replace(",", ""))
        except Exception:
            pts_cap = 0.0
        spot_move = html.escape(str(trade.get("Spot_Move") or f"{pts_cap:+.1f} pts"))
        opt_move = html.escape(str(trade.get("Option_Move_Pts") or f"{pts_cap:+.2f} pts"))
        opt_pct = html.escape(str(trade.get("Option_Move_Pct") or "N/A"))
        
        reason_u = str(reason_raw).upper()
        _m_pnl = re.search(r'([+-]?)\s*(?:rs\.?|inr)?\s*([+-]?[0-9,]+(?:\.[0-9]+)?)', str(net_pnl_raw), flags=re.IGNORECASE)
        if _m_pnl:
            _sign = '-' if ('-' in (_m_pnl.group(1) + _m_pnl.group(2))) else ''
            _val_s = _m_pnl.group(2).replace(',', '').lstrip('+-')
            try:
                pnl_positive = float(f"{_sign}{_val_s}") > 0.0
            except Exception:
                pnl_positive = pts_cap > 0.0
        else:
            pnl_positive = pts_cap > 0.0

        if "TARGET" in reason_u or "JACKPOT" in reason_u:
            header = "🎯 <b>MOMENTUM TARGET HIT — BIG WIN CAPTURED</b>"
        elif any(k in reason_u for k in ("T1_PROFIT", "PROFIT_LOCKED", "BREAKEVEN", "SHIELD")):
            header = "🛡️ <b>PROFIT SHIELD / TRAILING LOCK EXIT</b>" if pnl_positive else "🛡️ <b>BREAKEVEN / SHIELD EXIT</b>"
        elif "STALL" in reason_u or "TIMEOUT" in reason_u:
            header = "⚡ <b>MOMENTUM STALL EXIT — PROFIT SECURED</b>" if pnl_positive else "⚡ <b>TIME-STOP / STALL EXIT</b>"
        elif any(k in reason_u for k in ("EOD", "SQUAREOFF", "SLAB", "SLOT_END", "FORCE_CLOSE", "STALE_PRIOR_DAY")):
            header = "🔔 <b>SLAB / EOD SQUAREOFF EXIT — PROFIT BOOKED</b>" if pnl_positive else "🔔 <b>SLAB / EOD SQUAREOFF EXIT</b>"
        else:
            header = "🛑 <b>CAPITAL DEFENSE EXIT (SL TRIGGERED)</b>"
        
        lines = [
            header,
            "━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━",
            f"📌 <b>CONTRACT:</b> <code>{contract}</code>",
            f"⏰ <b>EXIT TIME:</b> <b>{exit_t}</b>",
            f"⏱️ <b>HOLD DURATION:</b> <b>{hold_m}</b>",
            f"📊 <b>UNDERLYING SPOT MOVE:</b> <b>{spot_move}</b>",
            f"💰 <b>OPTION EXIT PRICE:</b> Rs. {exit_p:,.2f}",
            f"📈 <b>OPTION PREMIUM MOVE:</b> <b>{opt_move}</b> ({opt_pct})",
            f"💵 <b>NET REALIZED P&L:</b> <b>{net_pnl}</b> (All Fees Deducted)",
            f"🏆 <b>EXIT REASON:</b> <code>{reason}</code>",
            "━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━"
        ]
        return self.send_broadcast_message("\n".join(lines), is_trade_signal=True)

    def send_failure_diagnostic_alert(self, trade, diagnosis):
        """Dispatched automatically when a trade hits SL."""
        sym = html.escape(str(trade.get("Symbol", trade.get("Stock_Index", ""))))
        contract = html.escape(str(trade.get("Strike_Contract", trade.get("Option_Contract", ""))))
        now_ist = datetime.datetime.now(datetime.timezone(datetime.timedelta(hours=5, minutes=30)))
        exit_t = html.escape(str(trade.get("Exit_Time") or now_ist.strftime("%I:%M:%S %p IST")))
        hold_m = html.escape(str(trade.get("Holding_Mins") or "N/A"))
        spot_move = html.escape(str(trade.get("Spot_Move") or "N/A"))
        opt_move = html.escape(str(trade.get("Option_Move_Pts") or "N/A"))
        net_pnl = html.escape(str(trade.get("Net_PnL") or "N/A"))
        
        flaw = html.escape(str(diagnosis.get("primary_flaw", "DELTA_ABSORPTION")))
        inst_reason = html.escape(str(diagnosis.get("institutional_reason", "Passive limit orders absorbed the breakout volume.")))
        action_taken = html.escape(str(diagnosis.get("defense_action", "Strict initial SL defended capital; zero theta decay allowed.")))
        
        lines = [
            "🔴 <b>FAILED SIGNAL POST-MORTEM & ROOT CAUSE ANALYSIS</b>",
            "━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━",
            f"⚠️ <b>FAILED TRADE:</b> {sym} | <code>{contract}</code>",
            f"🛑 <b>SL HIT AT:</b> <b>{exit_t}</b> (Duration: {hold_m})",
            f"📉 <b>ADVERSE SPOT MOVE:</b> {spot_move}",
            f"🔻 <b>OPTION SL LOSS:</b> {opt_move} | <b>Net PnL: {net_pnl}</b>",
            "━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━",
            "🔍 <b>DIAGNOSTIC ROOT CAUSE:</b>",
            f"• <b>PRIMARY FLAW:</b> <code>{flaw}</code>",
            f"• <b>INSTITUTIONAL INSIGHT:</b> {inst_reason}",
            f"• <b>DEFENSE MANDATE:</b> {action_taken}",
            "━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━",
            "🛡️ <i>No 60+ minute lingering allowed. Asymmetric payoff: 1 Win recovers 3-4 controlled losses!</i>"
        ]
        # User Rule: Post-mortem failure diagnostic goes STRICTLY to Chatbot ONLY (Never to Group).
        return self.send_broadcast_message("\n".join(lines), is_trade_signal=False)
