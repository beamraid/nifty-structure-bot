import os
from datetime import datetime
import pandas as pd
from bot_helpers import (
    IST, NIFTY_TOKEN, VIX_TOKEN, LOT_SIZE, INITIAL_CAPITAL, ANGEL_CLIENT_CODE,
    load_state, save_state, calculate_dynamic_lots,
    send_telegram, get_gemini_validation, connect_angel,
    fetch_ltp, fetch_candles, compute_levels_and_atr
)

NSE_HOLIDAYS = {
    "2026-01-26", "2026-03-03", "2026-03-26", "2026-03-31",
    "2026-04-03", "2026-04-14", "2026-05-01", "2026-05-28",
    "2026-06-26", "2026-09-14", "2026-10-02", "2026-10-20",
    "2026-11-10", "2026-11-24", "2026-12-25"
}

GITHUB_EVENT_NAME = os.environ.get("GITHUB_EVENT_NAME", "schedule")

def select_option_strike(spot, direction, now_ist):
    atm = round(spot / 50.0) * 50
    is_thursday = (now_ist.weekday() == 3)
    strike = (atm - 50 if is_thursday else atm) if direction == "CE" else (atm + 50 if is_thursday else atm)
    tag = "1-Strike ITM (Expiry)" if is_thursday else "ATM"
    return strike, tag

def manage_open_position(state, pos, nifty_ltp, now_ist, today_str):
    direction, entry_spot, sl_spot, tp_spot, lots = pos["direction"], pos["entry_spot"], pos["sl_spot"], pos["tp_spot"], pos["lots"]
    exit_reason = None
    if direction == "CE":
        if nifty_ltp <= sl_spot:
            exit_reason = "STOP_LOSS"
        elif nifty_ltp >= tp_spot:
            exit_reason = "TARGET_HIT"
    else:
        if nifty_ltp >= sl_spot:
            exit_reason = "STOP_LOSS"
        elif nifty_ltp <= tp_spot:
            exit_reason = "TARGET_HIT"
    if now_ist.hour == 15 and now_ist.minute >= 15 and not exit_reason:
        exit_reason = "EOD_SQUARE_OFF"
    if not exit_reason:
        return False
    delta = 0.65 if "ITM" in pos["strike_tag"] else 0.55
    spot_move = (nifty_ltp - entry_spot) if direction == "CE" else (entry_spot - nifty_ltp)
    net_pnl = round((spot_move * delta * lots * LOT_SIZE) - (60.0 * lots), 2)
    state["capital"] = round(state["capital"] + net_pnl, 2)
    state["peak_capital"] = max(state["peak_capital"], state["capital"])
    state["consecutive_losses"] = 0 if net_pnl > 0 else (state["consecutive_losses"] + 1)
    state["trade_history"].append({
        "date": today_str, "setup": pos["setup"], "direction": direction,
        "strike": pos["strike"], "lots": lots, "entry_spot": entry_spot,
        "exit_spot": nifty_ltp, "pnl": net_pnl, "reason": exit_reason
    })
    state["active_position"] = None
    exit_msg = (
        f"[PAPER EXIT - {exit_reason}]\n"
        f"- Contract: {pos['strike']} {direction} ({pos['strike_tag']})\n"
        f"- Spot: {entry_spot:.2f} -> {nifty_ltp:.2f}\n"
        f"- Net P&L: Rs.{net_pnl:+,.2f} ({lots} lots)\n"
        f"- Capital: Rs.{state['capital']:,.2f} | Loss Streak: {state['consecutive_losses']}"
    )
    send_telegram(exit_msg)
    return True

def evaluate_new_entry(state, nifty_ltp, vix_ltp, session_high, session_low, pdh, pdl, pdr_squeeze, atr_1h, now_ist):
    is_thursday = (now_ist.weekday() == 3)
    past_cutoff = is_thursday and (now_ist.hour > 14 or (now_ist.hour == 14 and now_ist.minute >= 15))
    past_eod_entry = (now_ist.hour > 15 or (now_ist.hour == 15 and now_ist.minute >= 0))
    if state["active_position"] or past_cutoff or past_eod_entry:
        return
    signal_dir, setup_name = None, None
    sweep_up = session_high - pdh
    if 5.0 <= sweep_up <= 45.0 and nifty_ltp <= (pdh - 15.0):
        signal_dir, setup_name = "PE", f"PDH Liquidity Trap (+{sweep_up:.1f} pt sweep)"
    sweep_down = pdl - session_low
    if not signal_dir and 5.0 <= sweep_down <= 45.0 and nifty_ltp >= (pdl + 15.0):
        signal_dir, setup_name = "CE", f"PDL Liquidity Trap (-{sweep_down:.1f} pt sweep)"
    if not signal_dir and vix_ltp >= 13.5 and (not pdr_squeeze or vix_ltp >= 15.0):
        if nifty_ltp >= (pdh + 25.0):
            signal_dir, setup_name = "CE", f"High-VIX Breakout (VIX {vix_ltp:.2f})"
        elif nifty_ltp <= (pdl - 25.0):
            signal_dir, setup_name = "PE", f"High-VIX Breakdown (VIX {vix_ltp:.2f})"
    if not signal_dir:
        return
    lots, throttle_note = calculate_dynamic_lots(state)
    strike, strike_tag = select_option_strike(nifty_ltp, signal_dir, now_ist)
    sl_spot = round(nifty_ltp - atr_1h, 2) if signal_dir == "CE" else round(nifty_ltp + atr_1h, 2)
    tp_spot = round(nifty_ltp + (atr_1h * 2.0), 2) if signal_dir == "CE" else round(nifty_ltp - (atr_1h * 2.0), 2)
    summary = (
        f"Setup: {setup_name} | Direction: {signal_dir} | Spot: {nifty_ltp:.2f}\n"
        f"PDH: {pdh:.2f}, PDL: {pdl:.2f}, VIX: {vix_ltp:.2f}, PDR Squeeze: {pdr_squeeze}\n"
        f"1H ATR SL: {atr_1h:.1f} pts (SL: {sl_spot}, TP: {tp_spot}) | Lots: {lots} ({throttle_note})"
    )
    ai_audit = get_gemini_validation(summary)
    state["active_position"] = {
        "entry_time": now_ist.strftime("%Y-%m-%d %H:%M"), "setup": setup_name,
        "direction": signal_dir, "strike": strike, "strike_tag": strike_tag,
        "lots": lots, "entry_spot": nifty_ltp, "sl_spot": sl_spot, "tp_spot": tp_spot
    }
    entry_msg = (
        f"[PAPER ENTRY SIGNAL - NO REAL ORDER]\n"
        f"- Setup: {setup_name}\n"
        f"- Action: BUY {strike} {signal_dir} ({strike_tag})\n"
        f"- Size: {lots} lots ({throttle_note})\n"
        f"- Nifty Spot: {nifty_ltp:.2f} | VIX: {vix_ltp:.2f}\n"
        f"- 1H ATR SL: {sl_spot:.2f} ({atr_1h:.1f} pts) | Target: {tp_spot:.2f}\n\n"
        f"[Gemini Audit]\n{ai_audit}"
    )
    send_telegram(entry_msg)

def send_daily_eod_summary(state, nifty_ltp, vix_ltp, pdh, pdl, today_str):
    history = state["trade_history"]
    todays_trades = [t for t in history if t.get("date") == today_str]
    day_pnl = round(sum(t["pnl"] for t in todays_trades), 2)
    total_trades = len(history)
    wins = sum(1 for t in history if t["pnl"] > 0)
    win_rate = (wins / total_trades * 100.0) if total_trades > 0 else 0.0
    total_roi = ((state["capital"] - INITIAL_CAPITAL) / INITIAL_CAPITAL) * 100.0
    lots, throttle_note = calculate_dynamic_lots(state)
    if todays_trades:
        lines = "\n".join(f"  * {t['strike']} {t['direction']} ({t['reason']}): Rs.{t['pnl']:+,.2f}" for t in todays_trades)
        activity_block = f"- Today's Trades ({len(todays_trades)}): Rs.{day_pnl:+,.2f}\n{lines}"
    else:
        activity_block = "- Today's Activity: 0 trades (Stayed idle - no valid trap/breakout)"
    summary_msg = (
        f"[DAILY EOD SCORECARD - DAY {state['days_elapsed']}/180]\n"
        f"- Date: {today_str} (Post-3:40 PM CAS Close)\n"
        f"- Nifty Official Close: {nifty_ltp:.2f} | VIX: {vix_ltp:.2f}\n"
        f"- Session Levels: PDH {pdh:.2f} | PDL {pdl:.2f}\n"
        f"{activity_block}\n"
        f"- Equity: Rs.{state['capital']:,.2f} ({total_roi:+.2f}% ROI)\n"
        f"- Stats: {total_trades} total trades | {win_rate:.1f}% win rate\n"
        f"- Next Day Sizing: {lots} lots ({throttle_note})"
    )
    send_telegram(summary_msg)
    state["last_summary_date"] = today_str

def run_agent():
    now_ist = datetime.now(IST)
    today_str = now_ist.strftime("%Y-%m-%d")
    is_manual_test = (GITHUB_EVENT_NAME == "workflow_dispatch")
    is_closed = (now_ist.weekday() >= 5) or (today_str in NSE_HOLIDAYS)
    market_open = now_ist.replace(hour=9, minute=15, second=0, microsecond=0)
    market_close = now_ist.replace(hour=16, minute=0, second=0, microsecond=0)
    in_hours = market_open <= now_ist <= market_close
    if (is_closed or not in_hours) and not is_manual_test:
        print(f"[{now_ist.strftime('%Y-%m-%d %H:%M IST')}] Market closed. Exiting cleanly.")
        return
    state = load_state()
    if state["last_run_date"] != today_str and not is_closed:
        state["days_elapsed"] += 1
        state["last_run_date"] = today_str
    smart_api = connect_angel()
    nifty_ltp = fetch_ltp(smart_api, "NIFTY", NIFTY_TOKEN)
    vix_ltp = fetch_ltp(smart_api, "INDIA VIX", VIX_TOKEN)
    pdh, pdl, pdc, pdr, pdr_squeeze, atr_1h = compute_levels_and_atr(smart_api)
    state["pdh"], state["pdl"], state["pdc"], state["atr_1h"], state["pdr_squeeze"] = pdh, pdl, pdc, atr_1h, pdr_squeeze
    intra_df = fetch_candles(smart_api, NIFTY_TOKEN, "FIVE_MINUTE", 2)
    today_candles = intra_df[intra_df["timestamp"].str.startswith(today_str)] if not intra_df.empty else pd.DataFrame()
    session_high = float(today_candles["high"].max()) if not today_candles.empty else nifty_ltp
    session_low = float(today_candles["low"].min()) if not today_candles.empty else nifty_ltp
    if is_manual_test and (is_closed or not in_hours):
        lots, throttle_status = calculate_dynamic_lots(state)
        diag_summary = (
            f"Spot: {nifty_ltp:.2f} | India VIX: {vix_ltp:.2f}\n"
            f"PDH: {pdh:.2f} | PDL: {pdl:.2f} | PDR: {pdr:.1f} pts (Squeeze: {pdr_squeeze})\n"
            f"1H ATR SL: {atr_1h:.1f} pts | Lots: {lots} ({throttle_status})\n"
            f"Day {state['days_elapsed']}/180 | Capital: Rs.{state['capital']:,.2f}"
        )
        ai_note = get_gemini_validation(diag_summary)
        msg = (
            f"[NIFTY 180D PAPER AGENT - MANUAL DIAGNOSTIC]\n"
            f"- Mode: 100% Read-Only Paper Test\n"
            f"- Nifty 50: {nifty_ltp:.2f} | VIX: {vix_ltp:.2f}\n"
            f"- Levels: PDH {pdh:.2f} | PDL {pdl:.2f} | PDR {pdr:.1f} pts\n"
            f"- 1H ATR Stop: {atr_1h:.1f} pts | Squeeze: {pdr_squeeze}\n"
            f"- Sizing: {lots} lots ({throttle_status})\n"
            f"- Equity: Rs.{state['capital']:,.2f} (Day {state['days_elapsed']}/180)\n\n"
            f"[Gemini Audit]\n{ai_note}"
        )
        print(msg)
        send_telegram(msg)
        save_state(state)
        smart_api.terminateSession(ANGEL_CLIENT_CODE)
        return
    pos = state.get("active_position")
    if pos:
        manage_open_position(state, pos, nifty_ltp, now_ist, today_str)
    evaluate_new_entry(state, nifty_ltp, vix_ltp, session_high, session_low, pdh, pdl, pdr_squeeze, atr_1h, now_ist)
