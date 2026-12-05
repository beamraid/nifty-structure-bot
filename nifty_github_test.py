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
    is_thu = (now_ist.weekday() == 3)
    strike = (atm - 50 if is_thu else atm) if direction == "CE" else (atm + 50 if is_thu else atm)
    return strike, ("1-Strike ITM (Expiry)" if is_thu else "ATM")

def manage_open_position(state, pos, nifty_ltp, now_ist, today_str):
    d, entry, sl, tp, lots = pos["direction"], pos["entry_spot"], pos["sl_spot"], pos["tp_spot"], pos["lots"]
    reason = None
    if d == "CE":
        reason = "STOP_LOSS" if nifty_ltp <= sl else ("TARGET_HIT" if nifty_ltp >= tp else None)
    else:
        reason = "STOP_LOSS" if nifty_ltp >= sl else ("TARGET_HIT" if nifty_ltp <= tp else None)
    if now_ist.hour == 15 and now_ist.minute >= 15 and not reason:
        reason = "EOD_SQUARE_OFF"
    if not reason:
        return False
    delta = 0.65 if "ITM" in pos["strike_tag"] else 0.55
    move = (nifty_ltp - entry) if d == "CE" else (entry - nifty_ltp)
    net_pnl = round((move * delta * lots * LOT_SIZE) - (60.0 * lots), 2)
    state["capital"] = round(state["capital"] + net_pnl, 2)
    state["peak_capital"] = max(state["peak_capital"], state["capital"])
    state["consecutive_losses"] = 0 if net_pnl > 0 else (state["consecutive_losses"] + 1)
    state["trade_history"].append({
        "date": today_str, "setup": pos["setup"], "direction": d, "strike": pos["strike"],
        "lots": lots, "entry_spot": entry, "exit_spot": nifty_ltp, "pnl": net_pnl, "reason": reason
    })
    state["active_position"] = None
    send_telegram(
        f"[PAPER EXIT - {reason}]\n"
        f"- Contract: {pos['strike']} {d} ({pos['strike_tag']})\n"
        f"- Spot: {entry:.2f} -> {nifty_ltp:.2f} | Net P&L: Rs.{net_pnl:+,.2f} ({lots} lots)\n"
        f"- Capital: Rs.{state['capital']:,.2f} | Loss Streak: {state['consecutive_losses']}"
    )
    return True

def evaluate_new_entry(state, nifty_ltp, vix_ltp, s_high, s_low, pdh, pdl, squeeze, atr_1h, now_ist):
    is_thu = (now_ist.weekday() == 3)
    past_cutoff = is_thu and (now_ist.hour > 14 or (now_ist.hour == 14 and now_ist.minute >= 15))
    if state["active_position"] or past_cutoff or now_ist.hour >= 15:
        return
    sig, setup = None, None
    if 5.0 <= (s_high - pdh) <= 45.0 and nifty_ltp <= (pdh - 15.0):
        sig, setup = "PE", f"PDH Liquidity Trap (+{s_high - pdh:.1f} pt sweep)"
    elif 5.0 <= (pdl - s_low) <= 45.0 and nifty_ltp >= (pdl + 15.0):
        sig, setup = "CE", f"PDL Liquidity Trap (-{pdl - s_low:.1f} pt sweep)"
    elif vix_ltp >= 13.5 and (not squeeze or vix_ltp >= 15.0):
        if nifty_ltp >= (pdh + 25.0):
            sig, setup = "CE", f"High-VIX Breakout (VIX {vix_ltp:.2f})"
        elif nifty_ltp <= (pdl - 25.0):
            sig, setup = "PE", f"High-VIX Breakdown (VIX {vix_ltp:.2f})"
    if not sig:
        return
    lots, note = calculate_dynamic_lots(state)
    strike, tag = select_option_strike(nifty_ltp, sig, now_ist)
    sl = round(nifty_ltp - atr_1h, 2) if sig == "CE" else round(nifty_ltp + atr_1h, 2)
    tp = round(nifty_ltp + (atr_1h * 2.0), 2) if sig == "CE" else round(nifty_ltp - (atr_1h * 2.0), 2)
    audit = get_gemini_validation(f"{setup} | {sig} @ {nifty_ltp:.2f} | PDH {pdh:.2f}, PDL {pdl:.2f}, VIX {vix_ltp:.2f}, SL {sl}, TP {tp}, Lots {lots}")
    state["active_position"] = {
        "entry_time": now_ist.strftime("%Y-%m-%d %H:%M"), "setup": setup, "direction": sig,
        "strike": strike, "strike_tag": tag, "lots": lots, "entry_spot": nifty_ltp, "sl_spot": sl, "tp_spot": tp
    }
    send_telegram(
        f"[PAPER ENTRY - NO REAL ORDER]\n- Setup: {setup}\n- Action: BUY {strike} {sig} ({tag}) | {lots} lots ({note})\n"
        f"- Spot: {nifty_ltp:.2f} | VIX: {vix_ltp:.2f} | SL: {sl:.2f} | TP: {tp:.2f}\n\n[Gemini Audit]\n{audit}"
    )

def send_daily_eod_summary(state, nifty_ltp, vix_ltp, pdh, pdl, today_str, now_ist):
    hist = state["trade_history"]
    todays = [t for t in hist if t.get("date") == today_str]
    day_pnl = round(sum(t["pnl"] for t in todays), 2)
    wins = sum(1 for t in hist if t["pnl"] > 0)
    wr = (wins / len(hist) * 100.0) if hist else 0.0
    roi = ((state["capital"] - INITIAL_CAPITAL) / INITIAL_CAPITAL) * 100.0
    lots, note = calculate_dynamic_lots(state)
    act = f"- Today ({len(todays)} trades): Rs.{day_pnl:+,.2f}" if todays else "- Today: 0 trades (Stayed idle)"
    send_telegram(
        f"[DAILY EOD SCORECARD - DAY {state['days_elapsed']}/180]\n- Date: {today_str} (Post-3:40 PM CAS Close)\n"
        f"- Close: {nifty_ltp:.2f} | VIX: {vix_ltp:.2f} | PDH {pdh:.2f} | PDL {pdl:.2f}\n{act}\n"
        f"- Equity: Rs.{state['capital']:,.2f} ({roi:+.2f}% ROI) | Win Rate: {wr:.1f}% ({len(hist)} trades)\n- Next Sizing: {lots} lots ({note})"
    )
    if now_ist.weekday() == 4:
        recent = hist[-15:]
        breakdown = ", ".join(f"{t['setup'].split('(')[0].strip()}:Rs.{t['pnl']:+.0f}" for t in recent) or "No trades executed yet"
        weekly_audit = get_gemini_validation(
            f"Weekly Strategy Self-Audit (Day {state['days_elapsed']}/180): Capital Rs.{state['capital']:,.2f} ({roi:+.2f}% ROI), "
            f"Win Rate {wr:.1f}% across {len(hist)} trades, Streak {state['consecutive_losses']}. Recent trades: {breakdown}. "
            f"Suggest if PDH/PDL trap (5-45pt sweep/15pt snap), VIX>=13.5, or 120pt PDR squeeze need adjustment."
        )
        send_telegram(f"[FRIDAY WEEKLY AI STRATEGY AUDIT - DAY {state['days_elapsed']}/180]\n{weekly_audit}")
    state["last_summary_date"] = today_str

def run_agent():
    now_ist = datetime.now(IST)
    today_str = now_ist.strftime("%Y-%m-%d")
    is_manual = (GITHUB_EVENT_NAME == "workflow_dispatch")
    is_closed = (now_ist.weekday() >= 5) or (today_str in NSE_HOLIDAYS)
    in_hours = now_ist.replace(hour=9, minute=15, second=0) <= now_ist <= now_ist.replace(hour=16, minute=0, second=0)
    if (is_closed or not in_hours) and not is_manual:
        print(f"[{now_ist.strftime('%Y-%m-%d %H:%M IST')}] Market closed. Exiting cleanly.")
        return
    state = load_state()
    if state["last_run_date"] != today_str and not is_closed:
        state["days_elapsed"] += 1
        state["last_run_date"] = today_str
    api = connect_angel()
    nifty_ltp = fetch_ltp(api, "NIFTY", NIFTY_TOKEN)
    vix_ltp = fetch_ltp(api, "INDIA VIX", VIX_TOKEN)
    pdh, pdl, pdc, pdr, squeeze, atr_1h = compute_levels_and_atr(api)
    state.update({"pdh": pdh, "pdl": pdl, "pdc": pdc, "atr_1h": atr_1h, "pdr_squeeze": squeeze})
    intra = fetch_candles(api, NIFTY_TOKEN, "FIVE_MINUTE", 2)
    tc = intra[intra["timestamp"].str.startswith(today_str)] if not intra.empty else pd.DataFrame()
    s_high = float(tc["high"].max()) if not tc.empty else nifty_ltp
    s_low = float(tc["low"].min()) if not tc.empty else nifty_ltp
    if is_manual and (is_closed or not in_hours):
        lots, status = calculate_dynamic_lots(state)
        audit = get_gemini_validation(f"Spot {nifty_ltp:.2f}, VIX {vix_ltp:.2f}, PDH {pdh:.2f}, PDL {pdl:.2f}, PDR {pdr:.1f}, ATR {atr_1h:.1f}, Lots {lots}")
        msg = (
            f"[NIFTY 180D PAPER AGENT - DIAGNOSTIC]\n- Nifty: {nifty_ltp:.2f} | VIX: {vix_ltp:.2f}\n"
            f"- PDH: {pdh:.2f} | PDL: {pdl:.2f} | PDR: {pdr:.1f} pts | Squeeze: {squeeze}\n"
            f"- 1H ATR SL: {atr_1h:.1f} pts | Sizing: {lots} lots ({status})\n"
            f"- Equity: Rs.{state['capital']:,.2f} (Day {state['days_elapsed']}/180)\n\n[Gemini Audit]\n{audit}"
        )
        print(msg)
        send_telegram(msg)
        save_state(state)
        api.terminateSession(ANGEL_CLIENT_CODE)
        return
    if state.get("active_position"):
        manage_open_position(state, state["active_position"], nifty_ltp, now_ist, today_str)
    evaluate_new_entry(state, nifty_ltp, vix_ltp, s_high, s_low, pdh, pdl, squeeze, atr_1h, now_ist)
    if (now_ist.hour == 15 and now_ist.minute >= 40) and state.get("last_summary_date") != today_str:
        send_daily_eod_summary(state, nifty_ltp, vix_ltp, pdh, pdl, today_str, now_ist)
    save_state(state)
    api.terminateSession(ANGEL_CLIENT_CODE)
    print(f"[{now_ist.strftime('%H:%M IST')}] Cycle complete. Spot={nifty_ltp}, VIX={vix_ltp}")

run_agent()
