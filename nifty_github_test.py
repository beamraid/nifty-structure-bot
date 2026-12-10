import os
import time
import pyotp
import requests
import pandas as pd
from SmartApi import SmartConnect
from bot_helpers import (
    now_ist,
    send_telegram_alert,
    load_state,
    save_state,
    compute_fno_charges,
    compute_institutional_levels,
    check_confluence_zone,
    select_liquid_deep_itm_option,
)

# ==========================================
# LOCKED SIZING & RISK CONSTANTS (UNCHANGED)
# ==========================================
LOT_SIZE = 65
CAPITAL_ALLOCATION_PCT = 0.85       # 85% max-lot conviction sizing
SOFT_CIRCUIT_BREAKER_PCT = -5.65    # Triggers at -5.65% so 15s slip lands at -6.0% net
VIX_MIN, VIX_MAX = 11.5, 16.5       # Optimal unidirectional expansion VIX band
MAX_ACTIVE_LOOP_SECONDS = 840       # 14-minute 15s real-time polling loop

def init_smart_api() -> SmartConnect:
    api_key = os.environ["ANGEL_API_KEY"]
    client_code = os.environ["ANGEL_CLIENT_CODE"]
    password = os.getenv("ANGEL_PIN") or os.getenv("ANGEL_PASSWORD") or os.environ["ANGEL_MPIN"]
    totp_secret = os.environ["ANGEL_TOTP_SECRET"]
    smart_api = SmartConnect(api_key=api_key)
    totp = pyotp.TOTP(totp_secret).now()
    session = smart_api.generateSession(client_code, password, totp)
    if not session.get("status"):
        raise RuntimeError(f"SmartAPI login failed: {session}")
    return smart_api

def fetch_scripmaster() -> pd.DataFrame:
    url = "".join(["https://", "margincalculator.", "angelbroking.com", "/OpenAPI_File/files/OpenAPIScripMaster.json"])

    resp = requests.get(url, timeout=20)
    resp.raise_for_status()
    return pd.DataFrame(resp.json())

def get_ltp(smart_api: SmartConnect, exchange: str, symbol: str, token: str) -> float:
    res = smart_api.ltpData(exchange, symbol, token)
    return float(res["data"]["ltp"])

def close_position(state: dict, exit_price: float, reason: str) -> dict:
    pos = state["active_position"]
    charges = compute_fno_charges(pos["entry_price"], exit_price, pos["qty"])
    rem_net = (exit_price - pos["entry_price"]) * pos["qty"] - charges
    total_net = round(pos.get("realized_partial_pnl", 0.0) + rem_net, 2)

    state["current_capital"] = round(state["current_capital"] + rem_net, 2)
    if state["current_capital"] > state["peak_capital"]:
        state["peak_capital"] = state["current_capital"]
    dd = ((state["peak_capital"] - state["current_capital"]) / state["peak_capital"]) * 100.0
    state["max_drawdown_pct"] = round(max(state["max_drawdown_pct"], dd), 2)
    state["loss_streak"] = 0 if total_net > 0 else state["loss_streak"] + 1

    record = {
        "date": now_ist().strftime("%Y-%m-%d"),
        "symbol": pos["symbol"],
        "direction": pos["direction"],
        "entry_price": pos["entry_price"],
        "exit_price": exit_price,
        "net_pnl": total_net,
        "reason": reason
    }
    state["trade_history"].append(record)
    state["active_position"] = None
    save_state(state)

    send_telegram_alert(
        f"POSITION CLOSED ({reason})\nSymbol: {pos['symbol']}\nExit: Rs {exit_price:.2f} | Net Trade P&L: Rs {total_net:+.2f}\n"
        f"Updated Capital: Rs {state['current_capital']:,.2f} | Max DD: {state['max_drawdown_pct']:.2f}%"
    )
    return state

def monitor_active_position_realtime(smart_api: SmartConnect, state: dict) -> dict:
    pos = state.get("active_position")
    if not pos:
        return state

    start_ts = time.time()
    while time.time() - start_ts < MAX_ACTIVE_LOOP_SECONDS:
        now = now_ist()
        pos = state.get("active_position")
        if not pos:
            break

        # 3:15 PM IST EOD Square-Off (2:15 PM on Thursdays)
        is_thursday = now.weekday() == 3
        cutoff_h, cutoff_m = (14, 15) if is_thursday else (15, 15)
        if (now.hour > cutoff_h) or (now.hour == cutoff_h and now.minute >= cutoff_m):
            opt_ltp = get_ltp(smart_api, "NFO", pos["symbol"], pos["token"])
            state = close_position(state, opt_ltp, "EOD_SESSION_SQUAREOFF")
            break

        opt_ltp = get_ltp(smart_api, "NFO", pos["symbol"], pos["token"])
        base_cap = pos["entry_capital"]
        est_charges = compute_fno_charges(pos["entry_price"], opt_ltp, pos["qty"])
        unrealized_net = (opt_ltp - pos["entry_price"]) * pos["qty"] - est_charges
        total_trade_net = pos.get("realized_partial_pnl", 0.0) + unrealized_net
        net_cap_pct = (total_trade_net / base_cap) * 100.0

        # 1. HARD CAPITAL CIRCUIT BREAKER (-5.65% trigger -> -6.0% net cap)
        if net_cap_pct <= SOFT_CIRCUIT_BREAKER_PCT:
            state = close_position(state, opt_ltp, f"CAPITAL_CIRCUIT_BREAKER ({net_cap_pct:.2f}%)")
            break

        # 2. TIERED CAPITAL PROFIT LOCKS (+3% / +8% / +15% / +25%)
        floor_pct = pos.get("locked_floor_pct")
        if net_cap_pct >= 25.0 and (floor_pct is None or floor_pct < 18.0):
            pos["locked_floor_pct"] = 18.0
            save_state(state)
            send_telegram_alert(f"PROFIT LOCK TIER 3 (+25% MTM)\nSymbol: {pos['symbol']}\nNew Capital Floor: +18.0%")
        elif net_cap_pct >= 15.0 and (floor_pct is None or floor_pct < 10.0):
            pos["locked_floor_pct"] = 10.0
            save_state(state)
            send_telegram_alert(f"PROFIT LOCK TIER 2 (+15% MTM)\nSymbol: {pos['symbol']}\nNew Capital Floor: +10.0%")
        elif net_cap_pct >= 8.0 and not pos.get("partial_booked", False):
            half_lots = pos["lots"] // 2
            if half_lots >= 1:
                book_qty = half_lots * LOT_SIZE
                part_charges = compute_fno_charges(pos["entry_price"], opt_ltp, book_qty)
                part_net = (opt_ltp - pos["entry_price"]) * book_qty - part_charges
                pos["realized_partial_pnl"] = round(pos.get("realized_partial_pnl", 0.0) + part_net, 2)
                pos["lots"] -= half_lots
                pos["qty"] -= book_qty
                state["current_capital"] = round(state["current_capital"] + part_net, 2)
            pos["partial_booked"] = True
            pos["locked_floor_pct"] = 2.5
            save_state(state)
            send_telegram_alert(
                f"TIER 1 PARTIAL BOOKED (+8.0% MTM)\nSymbol: {pos['symbol']} @ Rs {opt_ltp:.2f}\n"
                f"Remaining Qty: {pos['qty']} | Locked Floor: +2.5% Capital"
            )
        elif net_cap_pct >= 3.0 and floor_pct is None:
            pos["locked_floor_pct"] = 1.2
            save_state(state)
            send_telegram_alert(f"EARLY PROFIT FLOOR LOCKED (+3.0% MTM)\nSymbol: {pos['symbol']}\nGuaranteed Floor: +1.2% Capital")

        # 3. CHECK LOCKED PROFIT FLOOR BREACH
        active_floor = pos.get("locked_floor_pct")
        if active_floor is not None and net_cap_pct <= active_floor:
            state = close_position(state, opt_ltp, f"PROFIT_FLOOR_EXIT (+{active_floor:.1f}% Lock)")
            break

        time.sleep(15)
    return state
def main():
    now = now_ist()
    today_str = now.strftime("%Y-%m-%d")
    state = load_state()
    smart_api = init_smart_api()

    # 1. If already in a trade, enter 15s monitoring loop immediately
    if state.get("active_position"):
        monitor_active_position_realtime(smart_api, state)
        return

    # 2. Pre-Open MTF Institutional Cache (runs once per day)
    cache = state.get("daily_cache", {})
    if cache.get("date") != today_str:
        to_dt = now.strftime("%Y-%m-%d 15:30")
        from_dt = (now - pd.Timedelta(days=90)).strftime("%Y-%m-%d 09:15")
        hist = smart_api.getCandleData({
            "exchange": "NSE",
            "symboltoken": "99926000",
            "interval": "ONE_DAY",
            "fromdate": from_dt,
            "todate": to_dt
        })
        df = pd.DataFrame(hist["data"], columns=["timestamp", "open", "high", "low", "close", "volume"])
        levels = compute_institutional_levels(df)
        cache = {
            "date": today_str,
            "levels": levels,
            "ib_high": None,
            "ib_low": None,
            "breakout_seen": False,
            "breakout_dir": None,
            "retest_level": None,
            "pillars": [],
            "traded_today": False,
            "eod_sent": False
        }
        state["daily_cache"] = cache
        save_state(state)
        send_telegram_alert(
            f"PRE-OPEN HEARTBEAT ({today_str} | v3.5)\nCapital: Rs {state['current_capital']:,.2f}\n"
            f"20D POC: {levels['poc']} | VAH/VAL: {levels['vah']}/{levels['val']} | AVWAP: {levels['avwap']}\n"
            f"Compression Ratio: {levels['compression_ratio']} | W-Cam R3/S3: {levels['w_r3']}/{levels['w_s3']}"
        )

    # 3. 3:40 PM IST SEBI CAS Daily EOD Scorecard
    if (now.hour == 15 and now.minute >= 40) and not cache.get("eod_sent"):
        cache["eod_sent"] = True
        state["daily_cache"] = cache
        save_state(state)
        roi = ((state["current_capital"] - state["initial_capital"]) / state["initial_capital"]) * 100.0
        send_telegram_alert(
            f"SEBI CAS EOD SCORECARD ({today_str} | v3.5)\n"
            f"Capital: Rs {state['current_capital']:,.2f} ({roi:+.2f}% ROI)\n"
            f"Peak: Rs {state['peak_capital']:,.2f} | Max DD: {state['max_drawdown_pct']:.2f}%\n"
            f"Traded Today: {'Yes' if cache.get('traded_today') else 'No (Filtered)'}"
        )
        return

    # 4. Track 9:15 - 10:15 AM Initial Balance (IB) using ltpData only
    spot = get_ltp(smart_api, "NSE", "Nifty 50", "99926000")
    vix = get_ltp(smart_api, "NSE", "INDIA VIX", "99926017")

    if (now.hour == 9 and now.minute >= 15) or (now.hour == 10 and now.minute < 15):
        cache["ib_high"] = spot if cache["ib_high"] is None else max(cache["ib_high"], spot)
        cache["ib_low"] = spot if cache["ib_low"] is None else min(cache["ib_low"], spot)
        state["daily_cache"] = cache
        save_state(state)
        return

    # 5. Entry Window: 10:15 AM - 12:30 PM IST (Max 1 Trade/Day)
    in_entry_window = (now.hour == 10 and now.minute >= 15) or (now.hour == 11) or (now.hour == 12 and now.minute <= 30)
    if not in_entry_window or cache.get("traded_today") or cache["ib_high"] is None:
        return

    if not (VIX_MIN <= vix <= VIX_MAX):
        return

    levels = cache["levels"]
    ib_range = cache["ib_high"] - cache["ib_low"]
    if not (levels["compression_ratio"] < 0.88 or ib_range <= 115.0):
        return

    if not cache.get("breakout_seen"):
        if spot > cache["ib_high"] + 8.0:
            ok, pillars = check_confluence_zone(cache["ib_high"], levels, "LONG", tol=45.0)
            if ok:
                cache["breakout_seen"] = True
                cache["breakout_dir"] = "LONG"
                cache["retest_level"] = cache["ib_high"]
                cache["pillars"] = pillars
        elif spot < cache["ib_low"] - 8.0:
            ok, pillars = check_confluence_zone(cache["ib_low"], levels, "SHORT", tol=45.0)
            if ok:
                cache["breakout_seen"] = True
                cache["breakout_dir"] = "SHORT"
                cache["retest_level"] = cache["ib_low"]
                cache["pillars"] = pillars
        state["daily_cache"] = cache
        save_state(state)
        return

    b_dir = cache["breakout_dir"]
    retest_lvl = cache["retest_level"]
    retest_confirmed = (
        (b_dir == "LONG" and retest_lvl - 6.0 <= spot <= retest_lvl + 14.0) or
        (b_dir == "SHORT" and retest_lvl - 14.0 <= spot <= retest_lvl + 6.0)
    )
    if not retest_confirmed:
        return

    scrip_df = fetch_scripmaster()
    opt_type = "CE" if b_dir == "LONG" else "PE"
    contract = select_liquid_deep_itm_option(smart_api, scrip_df, spot, opt_type)
    if not contract:
        return

    alloc_budget = state["current_capital"] * CAPITAL_ALLOCATION_PCT
    lots = max(1, int(alloc_budget // (contract["ltp"] * LOT_SIZE)))
    qty = lots * LOT_SIZE

    state["active_position"] = {
        "symbol": contract["symbol"],
        "token": contract["token"],
        "direction": b_dir,
        "lots": lots,
        "qty": qty,
        "entry_price": contract["ltp"],
        "entry_spot": spot,
        "entry_capital": state["current_capital"],
        "realized_partial_pnl": 0.0,
        "partial_booked": False,
        "locked_floor_pct": None,
        "pillars": cache.get("pillars", [])
    }
    cache["traded_today"] = True
    state["daily_cache"] = cache
    save_state(state)

    send_telegram_alert(
        f"NEW ENTRY ({b_dir} | v3.5 Deep-ITM)\nContract: {contract['symbol']} (Exp: {contract['expiry']})\n"
        f"Lots: {lots} ({qty} qty) @ Rs {contract['ltp']:.2f} | Spread: {contract['spread_pct']}%\n"
        f"Spot: {spot:.2f} | VIX: {vix:.2f} | Pillars: {', '.join(cache.get('pillars', []))}\n"
        f"Risk Cap: -6.0% Capital (-Rs {state['current_capital'] * 0.06:,.2f}) | Zero Spot SL"
    )

    monitor_active_position_realtime(smart_api, state)

if __name__ == "__main__":
    main()

