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
    select_apex_options,
    compute_sharpe_t_stat,
)

# ==========================================
# v4.3 APEX ALL-WEATHER CONSTANTS (NO 0DTE)
# ==========================================
LOT_SIZE = 65
MAX_LOTS_PER_STRIKE = 25            # Freeze-limit cap per strike (50 lots across 2 strikes)
BASE_ALLOCATION_PCT = 0.95          # 95% deployment when DD < 18% and loss_streak < 2
SHIELD_ALLOCATION_PCT = 0.55        # Auto-downshifts to 55% Deep-ITM if DD >= 18%
VIX_MIN, VIX_MAX = 9.2, 18.5        # Full 4-regime VIX coverage (9.2-11.2 uses Deep-ITM)
MAX_TRADES_PER_DAY = 2              # Morning breakout/gap-and-go + Midday continuation
MAX_ACTIVE_LOOP_SECONDS = 885       # 14m45s 15s polling loop (~15s handoff gap)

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

def close_position(state: dict, exit_px1: float, exit_px2: float, reason: str) -> dict:
    pos = state["active_position"]
    c1 = compute_fno_charges(pos["entry_price"], exit_px1, pos["qty"])
    rem_net = (exit_px1 - pos["entry_price"]) * pos["qty"] - c1

    if pos.get("qty2", 0) > 0 and pos.get("token2"):
        c2 = compute_fno_charges(pos["entry_price2"], exit_px2, pos["qty2"])
        rem_net += (exit_px2 - pos["entry_price2"]) * pos["qty2"] - c2

    total_net = round(pos.get("realized_partial_pnl", 0.0) + rem_net, 2)

    state["current_capital"] = round(state["current_capital"] + rem_net, 2)
    if state["current_capital"] > state["peak_capital"]:
        state["peak_capital"] = state["current_capital"]
    dd = ((state["peak_capital"] - state["current_capital"]) / state["peak_capital"]) * 100.0
    state["max_drawdown_pct"] = round(max(state["max_drawdown_pct"], dd), 2)
    state["loss_streak"] = 0 if total_net > 0 else state["loss_streak"] + 1

    sym_label = pos["symbol"] if not pos.get("symbol2") else f"{pos['symbol']} + {pos['symbol2']}"
    record = {
        "date": now_ist().strftime("%Y-%m-%d"),
        "symbol": sym_label,
        "direction": pos["direction"],
        "regime": pos.get("regime", "APEX"),
        "entry_price": pos["entry_price"],
        "exit_price": exit_px1,
        "net_pnl": total_net,
        "reason": reason
    }
    state["trade_history"].append(record)
    state["active_position"] = None
    save_state(state)

    send_telegram_alert(
        f"POSITION CLOSED ({reason})\nContract: {sym_label}\nExit: Rs {exit_px1:.2f} | Net Trade P&L: Rs {total_net:+.2f}\n"
        f"Updated Capital: Rs {state['current_capital']:,.2f} | Max DD: {state['max_drawdown_pct']:.2f}%"
    )
    return state

def monitor_active_position_realtime(smart_api: SmartConnect, state: dict) -> dict:
    pos = state.get("active_position")
    if not pos:
        return state

    regime = pos.get("regime", "GAMMA_ATM")
    base_cb = -6.00 if regime in ("SHIELD_ITM", "LOW_VOL_ITM") else (-8.50 if regime == "GAMMA_ATM" else -10.50)
    entry_ts = pos.get("entry_epoch", time.time())
    start_ts = time.time()

    while time.time() - start_ts < MAX_ACTIVE_LOOP_SECONDS:
        now = now_ist()
        pos = state.get("active_position")
        if not pos:
            break

        has_leg2 = pos.get("qty2", 0) > 0 and bool(pos.get("token2"))

        # 3:15 PM IST Daily EOD Square-Off (all contracts 1-12 DTE; zero 0DTE)
        if (now.hour > 15) or (now.hour == 15 and now.minute >= 15):
            ltp1 = get_ltp(smart_api, "NFO", pos["symbol"], pos["token"])
            ltp2 = get_ltp(smart_api, "NFO", pos["symbol2"], pos["token2"]) if has_leg2 else 0.0
            state = close_position(state, ltp1, ltp2, "EOD_SESSION_SQUAREOFF")
            break

        ltp1 = get_ltp(smart_api, "NFO", pos["symbol"], pos["token"])
        ltp2 = get_ltp(smart_api, "NFO", pos["symbol2"], pos["token2"]) if has_leg2 else 0.0

        base_cap = pos["entry_capital"]
        c1 = compute_fno_charges(pos["entry_price"], ltp1, pos["qty"])
        unrealized_net = (ltp1 - pos["entry_price"]) * pos["qty"] - c1
        if has_leg2:
            c2 = compute_fno_charges(pos["entry_price2"], ltp2, pos["qty2"])
            unrealized_net += (ltp2 - pos["entry_price2"]) * pos["qty2"] - c2

        total_trade_net = pos.get("realized_partial_pnl", 0.0) + unrealized_net
        net_cap_pct = (total_trade_net / base_cap) * 100.0
        peak_mtm = max(pos.get("peak_mtm_pct", 0.0), net_cap_pct)
        pos["peak_mtm_pct"] = round(peak_mtm, 2)

        # 60-Minute Stagnation Guard: tightens stop by 25% if trade hasn't locked a floor in 60 mins
        elapsed_mins = (time.time() - entry_ts) / 60.0
        active_cb = (base_cb * 0.75) if (elapsed_mins >= 60.0 and pos.get("locked_floor_pct") is None) else base_cb

        # 1. REGIME & TIME-DECAY CIRCUIT BREAKER
        if net_cap_pct <= active_cb:
            state = close_position(state, ltp1, ltp2, f"CIRCUIT_BREAKER ({net_cap_pct:.2f}%)")
            break

        # 2. LOSS-PROOF PYRAMIDING (+15.0% MTM -> adds +50% lots up to freeze cap & locks +6.5% floor)
        if net_cap_pct >= 15.0 and not pos.get("pyramided", False) and regime not in ("SHIELD_ITM", "LOW_VOL_ITM"):
            add_lots = min(MAX_LOTS_PER_STRIKE - pos["lots"], max(1, pos["lots"] // 2))
            add_cost = add_lots * LOT_SIZE * ltp1
            if add_lots >= 1 and add_cost <= (state["current_capital"] + unrealized_net) * 0.45:
                old_qty = pos["qty"]
                add_qty = add_lots * LOT_SIZE
                new_qty = old_qty + add_qty
                avg_px = round(((pos["entry_price"] * old_qty) + (ltp1 * add_qty)) / new_qty, 2)
                pos["lots"] += add_lots
                pos["qty"] = new_qty
                pos["entry_price"] = avg_px
                pos["pyramided"] = True
                pos["locked_floor_pct"] = max(pos.get("locked_floor_pct") or 0.0, 6.5)
                save_state(state)
                send_telegram_alert(
                    f"PYRAMID ADD (+15.0% MTM)\nAdded {add_lots} lots @ Rs {ltp1:.2f} | New Avg: Rs {avg_px:.2f}\n"
                    f"Primary Qty: {new_qty} | Loss-Proof Floor Locked: +6.5% Capital"
                )

        # 3. CONTINUOUS PEAK-MTM RATCHET (>= +16% trails 60% of peak MTM & persists immediately)
        floor_pct = pos.get("locked_floor_pct")
        if peak_mtm >= 16.0:
            ratchet_floor = round(peak_mtm * 0.60, 2)
            if floor_pct is None or ratchet_floor > floor_pct:
                pos["locked_floor_pct"] = ratchet_floor
                floor_pct = ratchet_floor
                save_state(state)

        if net_cap_pct >= 95.0 and (floor_pct is None or floor_pct < 72.0):
            pos["locked_floor_pct"] = 72.0
            save_state(state)
            send_telegram_alert(f"PROFIT LOCK TIER 4 (+95% MTM)\nSymbol: {pos['symbol']}\nNew Floor: +72.0% Capital")
        elif net_cap_pct >= 55.0 and (floor_pct is None or floor_pct < 38.0):
            pos["locked_floor_pct"] = 38.0
            save_state(state)
            send_telegram_alert(f"PROFIT LOCK TIER 3 (+55% MTM)\nSymbol: {pos['symbol']}\nNew Floor: +38.0% Capital")
        elif net_cap_pct >= 28.0 and not pos.get("partial_booked", False):
            book_lots = max(1, int(pos["lots"] * 0.40))
            if pos["lots"] - book_lots >= 1:
                book_qty = book_lots * LOT_SIZE
                part_charges = compute_fno_charges(pos["entry_price"], ltp1, book_qty)
                part_net = (ltp1 - pos["entry_price"]) * book_qty - part_charges
                pos["realized_partial_pnl"] = round(pos.get("realized_partial_pnl", 0.0) + part_net, 2)
                pos["lots"] -= book_lots
                pos["qty"] -= book_qty
                state["current_capital"] = round(state["current_capital"] + part_net, 2)
            pos["partial_booked"] = True
            pos["locked_floor_pct"] = max(pos.get("locked_floor_pct") or 0.0, 16.8)
            save_state(state)
            send_telegram_alert(
                f"TIER 2 PARTIAL BOOKED (+28.0% MTM)\nSymbol: {pos['symbol']} @ Rs {ltp1:.2f}\n"
                f"Remaining Primary Qty: {pos['qty']} | Locked Floor: +{pos['locked_floor_pct']:.1f}% Capital"
            )
        elif net_cap_pct >= 10.0 and (floor_pct is None or floor_pct < 2.5):
            pos["locked_floor_pct"] = 2.5
            save_state(state)
            send_telegram_alert(f"EARLY PROFIT FLOOR LOCKED (+10.0% MTM)\nSymbol: {pos['symbol']}\nFloor: +2.5% Capital")

        # 4. CHECK LOCKED PROFIT FLOOR BREACH
        active_floor = pos.get("locked_floor_pct")
        if active_floor is not None and net_cap_pct <= active_floor:
            state = close_position(state, ltp1, ltp2, f"PROFIT_FLOOR_EXIT (+{active_floor:.1f}% Lock)")
            break

        time.sleep(15)
    return state
def main():
    now = now_ist()
    today_str = now.strftime("%Y-%m-%d")
    state = load_state()
    smart_api = init_smart_api()

    # 1. Resume 15s monitoring loop immediately if position is open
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
            "day_start_capital": state["current_capital"],
            "levels": levels,
            "ib_high": None,
            "ib_low": None,
            "pillars": [],
            "trades_today": 0,
            "last_entry_dir": None,
            "eod_sent": False
        }
        state["daily_cache"] = cache
        save_state(state)
        send_telegram_alert(
            f"PRE-OPEN HEARTBEAT ({today_str} | v4.3-Apex)\nCapital: Rs {state['current_capital']:,.2f}\n"
            f"20D POC: {levels['poc']} | VAH/VAL: {levels['vah']}/{levels['val']} | AVWAP: {levels['avwap']}\n"
            f"Compression: {levels['compression_ratio']} | W-Cam R3/S3: {levels['w_r3']}/{levels['w_s3']}"
        )

    # 3. 3:40 PM IST SEBI CAS Daily EOD Scorecard
    if (now.hour == 15 and now.minute >= 40) and not cache.get("eod_sent"):
        start_cap = cache.get("day_start_capital", state["current_capital"])
        day_ret_pct = ((state["current_capital"] - start_cap) / start_cap) * 100.0 if start_cap > 0 else 0.0
        returns_list = state.setdefault("daily_returns", [])
        returns_list.append(round(day_ret_pct, 4))

        cache["eod_sent"] = True
        state["daily_cache"] = cache
        save_state(state)

        stats = compute_sharpe_t_stat(returns_list)
        roi = ((state["current_capital"] - state["initial_capital"]) / state["initial_capital"]) * 100.0
        send_telegram_alert(
            f"SEBI CAS EOD SCORECARD ({today_str} | v4.3-Apex)\n"
            f"Capital: Rs {state['current_capital']:,.2f} ({roi:+.2f}% ROI)\n"
            f"Peak: Rs {state['peak_capital']:,.2f} | Max DD: {state['max_drawdown_pct']:.2f}%\n"
            f"Sharpe (Ann): {stats['sharpe_ann']} | t-Stat: {stats['t_stat']} [{stats['status']}]\n"
            f"Trades Today: {cache.get('trades_today', 0)}/{MAX_TRADES_PER_DAY}"
        )
        return

    # 4. Entry Window: 10:15 AM - 01:45 PM IST (Max 2 Trades/Day; >=90m runway before 3:15 PM)
    in_entry_window = (
        (now.hour == 10 and now.minute >= 15) or
        (11 <= now.hour <= 12) or
        (now.hour == 13 and now.minute <= 45)
    )
    if not in_entry_window or cache.get("trades_today", 0) >= MAX_TRADES_PER_DAY:
        return

    # 5. Fetch Exact 5-Minute Intraday Candles from 09:15 AM
    intra = smart_api.getCandleData({
        "exchange": "NSE",
        "symboltoken": "99926000",
        "interval": "FIVE_MINUTE",
        "fromdate": f"{today_str} 09:15",
        "todate": now.strftime("%Y-%m-%d %H:%M")
    })
    intra_rows = intra.get("data") or []
    if len(intra_rows) < 13:
        return

    idf = pd.DataFrame(intra_rows, columns=["timestamp", "open", "high", "low", "close", "volume"])
    levels = cache["levels"]

    # Gap-Exhaustion Filter: block entries if opening gap > 1.25 * ATR14
    today_open = float(idf["open"].iloc[0])
    prev_close = float(levels["prev_close"])
    atr14 = float(levels["atr14"])
    if abs(today_open - prev_close) > (1.25 * atr14):
        return

    ib_df = idf.iloc[:12]
    ib_high = float(ib_df["high"].max())
    ib_low = float(ib_df["low"].min())
    ib_range = ib_high - ib_low

    # Strict Dual-Compression Gate: compression_ratio < 0.90 AND ib_range <= 135 pts
    if not (levels["compression_ratio"] < 0.90 and ib_range <= 135.0):
        return

    post_ib = idf.iloc[12:]
    spot = get_ltp(smart_api, "NSE", "Nifty 50", "99926000")
    vix = get_ltp(smart_api, "NSE", "INDIA VIX", "99926017")
    if not (VIX_MIN <= vix <= VIX_MAX):
        return

    # Dual-Trigger Entry: (A) Clean Retest OR (B) 2-Bar Confirmed Gap-and-Go Momentum Hold
    b_dir, trigger_type, pillars = None, "", []
    prior_high_break = float(post_ib["high"].max()) > ib_high + 6.0
    prior_low_break = float(post_ib["low"].min()) < ib_low - 6.0

    last2 = post_ib.tail(2)
    two_bar_long = len(last2) == 2 and (last2["close"] > ib_high + max(15.0, 0.30 * ib_range)).all()
    two_bar_short = len(last2) == 2 and (last2["close"] < ib_low - max(15.0, 0.30 * ib_range)).all()

    if prior_high_break and (ib_high - 8.0 <= spot <= ib_high + 35.0):
        ok, p_list = check_confluence_zone(ib_high, levels, "LONG", tol=55.0)
        if ok:
            b_dir, trigger_type, pillars = "LONG", "RETEST", p_list
    elif two_bar_long and (spot > ib_high + 15.0):
        ok, p_list = check_confluence_zone(ib_high, levels, "LONG", tol=55.0)
        if ok:
            b_dir, trigger_type, pillars = "LONG", "2BAR_MOMENTUM", p_list
    elif prior_low_break and (ib_low - 35.0 <= spot <= ib_low + 8.0):
        ok, p_list = check_confluence_zone(ib_low, levels, "SHORT", tol=55.0)
        if ok:
            b_dir, trigger_type, pillars = "SHORT", "RETEST", p_list
    elif two_bar_short and (spot < ib_low - 15.0):
        ok, p_list = check_confluence_zone(ib_low, levels, "SHORT", tol=55.0)
        if ok:
            b_dir, trigger_type, pillars = "SHORT", "2BAR_MOMENTUM", p_list

    if not b_dir:
        return

    # Prevent duplicate Trade #2 re-entry on the same extended 2BAR_MOMENTUM leg
    if cache.get("trades_today", 0) >= 1 and trigger_type == "2BAR_MOMENTUM" and b_dir == cache.get("last_entry_dir"):
        return

    # 4-Regime Selector + Loss-Streak Guard
    cur_dd = ((state["peak_capital"] - state["current_capital"]) / state["peak_capital"]) * 100.0
    if cur_dd >= 18.0:
        regime, alloc_pct = "SHIELD_ITM", SHIELD_ALLOCATION_PCT
    elif vix < 11.2:
        regime, alloc_pct = "LOW_VOL_ITM", 0.75
    elif vix >= 13.5:
        regime, alloc_pct = "CONVEX_OTM", BASE_ALLOCATION_PCT
    else:
        regime, alloc_pct = "GAMMA_ATM", 0.85

    if state.get("loss_streak", 0) >= 2:
        alloc_pct = round(alloc_pct * 0.65, 2)

    scrip_df = fetch_scripmaster()
    opt_type = "CE" if b_dir == "LONG" else "PE"
    contracts = select_apex_options(smart_api, scrip_df, spot, opt_type, regime)
    if not contracts:
        return

    c1 = contracts[0]
    alloc_budget = state["current_capital"] * alloc_pct
    total_desired_lots = max(1, int(alloc_budget // (c1["ltp"] * LOT_SIZE)))

    # Dual-Strike Split Execution if total_desired_lots > 25 (freeze-limit protection)
    lots1 = min(MAX_LOTS_PER_STRIKE, total_desired_lots)
    qty1 = lots1 * LOT_SIZE
    rem_budget = max(0.0, alloc_budget - (qty1 * c1["ltp"]))

    lots2, qty2, c2 = 0, 0, None
    if total_desired_lots > MAX_LOTS_PER_STRIKE and len(contracts) > 1 and rem_budget > 0:
        c2 = contracts[1]
        lots2 = min(MAX_LOTS_PER_STRIKE, int(rem_budget // (c2["ltp"] * LOT_SIZE)))
        qty2 = lots2 * LOT_SIZE

    state["active_position"] = {
        "symbol": c1["symbol"],
        "token": c1["token"],
        "lots": lots1,
        "qty": qty1,
        "entry_price": c1["ltp"],
        "symbol2": c2["symbol"] if qty2 > 0 else None,
        "token2": c2["token"] if qty2 > 0 else None,
        "lots2": lots2,
        "qty2": qty2,
        "entry_price2": c2["ltp"] if qty2 > 0 else 0.0,
        "direction": b_dir,
        "regime": c1["regime"],
        "trigger": trigger_type,
        "entry_spot": spot,
        "entry_capital": state["current_capital"],
        "entry_epoch": time.time(),
        "peak_mtm_pct": 0.0,
        "realized_partial_pnl": 0.0,
        "partial_booked": False,
        "pyramided": False,
        "locked_floor_pct": None,
        "pillars": pillars
    }
    cache["ib_high"] = ib_high
    cache["ib_low"] = ib_low
    cache["trades_today"] = cache.get("trades_today", 0) + 1
    cache["last_entry_dir"] = b_dir
    state["daily_cache"] = cache
    save_state(state)

    leg2_msg = f"\nLeg 2 Split: {c2['symbol']} | {lots2} lots ({qty2} qty) @ Rs {c2['ltp']:.2f}" if qty2 > 0 else ""
    send_telegram_alert(
        f"NEW ENTRY ({b_dir} | v4.3-Apex {c1['regime']} [{trigger_type}] {c1['dte']}DTE)\n"
        f"Leg 1: {c1['symbol']} (Exp: {c1['expiry']}) | {lots1} lots ({qty1} qty) @ Rs {c1['ltp']:.2f} | Delta: {c1['delta']} | IV: {c1['iv_pct']}%"
        f"{leg2_msg}\n"
        f"Alloc: {int(alloc_pct*100)}% | Spot: {spot:.2f} | IB: {ib_low:.1f}-{ib_high:.1f} | VIX: {vix:.2f}\n"
        f"Pillars: {', '.join(pillars)}"
    )

    monitor_active_position_realtime(smart_api, state)

if __name__ == "__main__":
    main()
