import os
import json
import math
import time
import pandas as pd
import numpy as np
from datetime import datetime, time as dt_time
from bot_helpers import (
    AngelClient,
    IST,
    now_ist,
    is_trading_day,
    atomic_write_json,
    send_telegram,
    run_weekly_gemini_audit
)

STATE_FILE = "state.json"
MAX_LOTS_CAP = 10
SLIPPAGE_PCT = 0.004
WATCHDOG_BUFFER_PTS = 50.0
MAX_SYNTHETIC_1H_BARS = 120
R_MILESTONES = [1.0, 1.5, 2.0, 2.5, 3.0]
TRAIL_STEPS = [(1.0, 0.0, "Breakeven"), (1.5, 0.5, "+0.5R Lock"), (2.0, 1.0, "+1.0R Lock")]
ACTIVE_POLL_SECONDS = 15
MAX_ACTIVE_LOOP_SECONDS = 840


def load_state() -> dict:
    if not os.path.exists(STATE_FILE):
        raise FileNotFoundError("state.json not found in repository root.")
    with open(STATE_FILE, "r", encoding="utf-8") as f:
        return json.load(f)


def compute_camarilla_cpr(high: float, low: float, close: float) -> dict:
    rng = high - low
    pivot = (high + low + close) / 3.0
    bc = (high + low) / 2.0
    tc = (pivot - bc) + pivot
    return {
        "pivot": round(pivot, 2),
        "tc": round(max(tc, bc), 2),
        "bc": round(min(tc, bc), 2),
        "cam_r3": round(close + rng * 1.1 / 4.0, 2),
        "cam_r4": round(close + rng * 1.1 / 2.0, 2),
        "cam_s3": round(close - rng * 1.1 / 4.0, 2),
        "cam_s4": round(close - rng * 1.1 / 2.0, 2),
        "high": round(high, 2),
        "low": round(low, 2)
    }


def compute_mtf_and_elliott_levels(daily_df: pd.DataFrame) -> dict:
    df = daily_df.copy()
    today_str = now_ist().strftime("%Y-%m-%d")
    hist = df[df["timestamp"].dt.strftime("%Y-%m-%d") < today_str].reset_index(drop=True)
    if len(hist) < 65:
        hist = df.iloc[:-1].reset_index(drop=True)

    w_slice = hist.tail(5)
    m_slice = hist.tail(21)
    q_slice = hist.tail(63)

    weekly = compute_camarilla_cpr(w_slice["high"].max(), w_slice["low"].min(), w_slice["close"].iloc[-1])
    monthly = compute_camarilla_cpr(m_slice["high"].max(), m_slice["low"].min(), m_slice["close"].iloc[-1])
    quarterly = compute_camarilla_cpr(q_slice["high"].max(), q_slice["low"].min(), q_slice["close"].iloc[-1])

    zz_df = hist.tail(75).reset_index(drop=True)
    pivots = []
    trend = 0
    last_pivot_price = float(zz_df["close"].iloc[0])
    last_pivot_idx = 0

    for i in range(1, len(zz_df)):
        h = float(zz_df["high"].iloc[i])
        l = float(zz_df["low"].iloc[i])
        if trend >= 0:
            if h > last_pivot_price:
                last_pivot_price = h
                last_pivot_idx = i
            elif (last_pivot_price - l) / last_pivot_price >= 0.012:
                pivots.append(("HIGH", last_pivot_idx, last_pivot_price))
                trend = -1
                last_pivot_price = l
                last_pivot_idx = i
        if trend <= 0:
            if l < last_pivot_price:
                last_pivot_price = l
                last_pivot_idx = i
            elif (h - last_pivot_price) / last_pivot_price >= 0.012:
                pivots.append(("LOW", last_pivot_idx, last_pivot_price))
                trend = 1
                last_pivot_price = h
                last_pivot_idx = i

    fib_levels = []
    impulse_dir = "NEUTRAL"
    fib_ratios = [0.236, 0.382, 0.500, 0.618]
    if len(pivots) >= 2:
        p1_type, _, p1_val = pivots[-2]
        p2_type, _, p2_val = pivots[-1]
        leg = abs(p2_val - p1_val)
        if p1_type == "LOW" and p2_type == "HIGH":
            impulse_dir = "UP"
            for r in fib_ratios:
                fib_levels.append(round(p2_val - leg * r, 2))
        elif p1_type == "HIGH" and p2_type == "LOW":
            impulse_dir = "DOWN"
            for r in fib_ratios:
                fib_levels.append(round(p2_val + leg * r, 2))

    cam_shelves = [
        weekly["cam_s3"], weekly["cam_r3"], weekly["cam_s4"], weekly["cam_r4"],
        monthly["cam_s3"], monthly["cam_r3"], monthly["cam_s4"], monthly["cam_r4"],
        quarterly["cam_s3"], quarterly["cam_r3"], quarterly["pivot"], monthly["pivot"]
    ]

    confluence_zones = []
    for f in fib_levels:
        if any(abs(f - shelf) <= 150.0 for shelf in cam_shelves):
            confluence_zones.append(f)

    return {
        "weekly": weekly,
        "monthly": monthly,
        "quarterly": quarterly,
        "impulse_dir": impulse_dir,
        "fib_levels": fib_levels,
        "confluence_zones": confluence_zones
    }
def get_nse_hour_bucket(dt: datetime) -> str:
    mins_since_open = (dt.hour * 60 + dt.minute) - (9 * 60 + 15)
    bucket_idx = max(0, mins_since_open // 60)
    bucket_start_mins = (9 * 60 + 15) + bucket_idx * 60
    bh = bucket_start_mins // 60
    bm = bucket_start_mins % 60
    return f"{dt.strftime('%Y-%m-%d')} {bh:02d}:{bm:02d}"


def update_synthetic_1h_bars(state: dict, spot: float, now_dt: datetime) -> pd.DataFrame:
    bars = state.setdefault("synthetic_1h_bars", [])
    bucket_key = get_nse_hour_bucket(now_dt)

    if bars and bars[-1]["bucket"] == bucket_key:
        bars[-1]["high"] = round(max(bars[-1]["high"], spot), 2)
        bars[-1]["low"] = round(min(bars[-1]["low"], spot), 2)
        bars[-1]["close"] = round(spot, 2)
    else:
        bars.append({
            "bucket": bucket_key,
            "open": round(spot, 2),
            "high": round(spot, 2),
            "low": round(spot, 2),
            "close": round(spot, 2)
        })
        if len(bars) > MAX_SYNTHETIC_1H_BARS:
            state["synthetic_1h_bars"] = bars[-MAX_SYNTHETIC_1H_BARS:]
            bars = state["synthetic_1h_bars"]

    return pd.DataFrame(bars)


def compute_indicators(df: pd.DataFrame) -> dict:
    data = df.copy()
    prev_close = data["close"].shift(1)
    tr = pd.concat([
        data["high"] - data["low"],
        (data["high"] - prev_close).abs(),
        (data["low"] - prev_close).abs()
    ], axis=1).max(axis=1)
    data["atr14"] = tr.rolling(14).mean()
    data["ema9"] = data["close"].ewm(span=9, adjust=False).mean()

    delta = data["close"].diff()
    gain = delta.clip(lower=0).rolling(14).mean()
    loss = (-delta.clip(upper=0)).rolling(14).mean()
    rs = gain / loss.replace(0, np.nan)
    data["rsi14"] = 100.0 - (100.0 / (1.0 + rs))

    up_move = data["high"].diff()
    down_move = -data["low"].diff()
    plus_dm = np.where((up_move > down_move) & (up_move > 0), up_move, 0.0)
    minus_dm = np.where((down_move > up_move) & (down_move > 0), down_move, 0.0)
    atr_smooth = tr.rolling(14).mean().replace(0, np.nan)
    plus_di = 100.0 * pd.Series(plus_dm).rolling(14).mean() / atr_smooth
    minus_di = 100.0 * pd.Series(minus_dm).rolling(14).mean() / atr_smooth
    dx = 100.0 * (plus_di - minus_di).abs() / (plus_di + minus_di).replace(0, np.nan)
    data["adx14"] = dx.rolling(14).mean()

    recent4 = data.tail(4)
    total_range = recent4["high"].max() - recent4["low"].min()
    sum_bars = (recent4["high"] - recent4["low"]).sum()
    overlap_ratio = 1.0 - (total_range / sum_bars) if sum_bars > 0 else 1.0

    latest = data.iloc[-1]
    return {
        "bar_count": len(data),
        "atr14": float(latest["atr14"]) if not pd.isna(latest["atr14"]) else 30.0,
        "ema9": float(latest["ema9"]),
        "rsi14": float(latest["rsi14"]) if not pd.isna(latest["rsi14"]) else 50.0,
        "adx14": float(latest["adx14"]) if not pd.isna(latest["adx14"]) else 18.0,
        "overlap_ratio": float(max(0.0, min(1.0, overlap_ratio)))
    }


def is_spot_near_trigger_zone(spot: float, mtf: dict, buffer_pts: float = WATCHDOG_BUFFER_PTS) -> tuple[bool, str]:
    w_r3 = mtf["weekly"]["cam_r3"]
    w_s3 = mtf["weekly"]["cam_s3"]

    if spot >= (w_r3 - buffer_pts):
        return True, f"Near/above Weekly Cam R3 ({w_r3})"
    if spot <= (w_s3 + buffer_pts):
        return True, f"Near/below Weekly Cam S3 ({w_s3})"

    for cz in mtf.get("confluence_zones", []):
        if abs(spot - cz) <= (35.0 + buffer_pts):
            return True, f"Near Fib-Cam Confluence Zone ({cz})"

    return False, "No level breached"


def evaluate_risk_governor(state: dict) -> tuple:
    cap = state["current_capital"]
    peak = max(state["peak_capital"], cap)
    state["peak_capital"] = round(peak, 2)
    dd_pct = ((peak - cap) / peak) * 100.0 if peak > 0 else 0.0
    state["max_drawdown_pct"] = round(max(state.get("max_drawdown_pct", 0.0), dd_pct), 2)

    streak = state.get("loss_streak", 0)
    if dd_pct >= 15.0 or streak >= 3:
        state["risk_tier"] = "LOCKDOWN_1.5_PCT"
        return 0.015, "LOCKDOWN_1.5_PCT"
    elif dd_pct >= 10.0 or streak == 2:
        state["risk_tier"] = "CAUTION_3.0_PCT"
        return 0.030, "CAUTION_3.0_PCT"
    else:
        state["risk_tier"] = "BASE_5.2_PCT"
        return 0.052, "BASE_5.2_PCT"


def estimate_charges(buy_val: float, sell_val: float, num_orders: int = 2) -> float:
    brokerage = 20.0 * num_orders
    stt = sell_val * 0.001
    txn_charges = (buy_val + sell_val) * 0.00053
    sebi = (buy_val + sell_val) * 0.000001
    stamp = buy_val * 0.00003
    gst = 0.18 * (brokerage + txn_charges)
    return round(brokerage + stt + txn_charges + sebi + stamp + gst, 2)


def close_active_position(state: dict, exit_opt_ltp: float, spot_price: float, reason: str, now_dt: datetime) -> None:
    pos = state["active_position"]
    if not pos:
        return

    fill_exit = round(exit_opt_ltp * (1.0 - SLIPPAGE_PCT), 2)
    qty = pos["total_qty"]
    avg_entry = pos["avg_entry_price"]
    buy_val = avg_entry * qty
    sell_val = fill_exit * qty
    charges = estimate_charges(buy_val, sell_val, num_orders=pos.get("order_count", 2))
    net_pnl = round(sell_val - buy_val - charges, 2)

    state["current_capital"] = round(state["current_capital"] + net_pnl, 2)
    state["daily_stats"]["daily_pnl"] = round(state["daily_stats"]["daily_pnl"] + net_pnl, 2)

    if net_pnl < 0:
        state["loss_streak"] = state.get("loss_streak", 0) + 1
        state["last_loss_ts"] = now_dt.isoformat()
    else:
        state["loss_streak"] = 0

    evaluate_risk_governor(state)

    day_start = state["daily_stats"]["day_start_capital"]
    if state["daily_stats"]["daily_pnl"] <= -0.045 * day_start:
        state["daily_stats"]["daily_loss_lock"] = True

    trade_record = {
        "date": now_dt.strftime("%Y-%m-%d"),
        "engine": pos["engine"],
        "direction": pos["direction"],
        "symbol": pos["symbol"],
        "qty": qty,
        "pyramided": pos.get("pyramided", False),
        "entry_spot": pos["entry_spot"],
        "exit_spot": spot_price,
        "avg_entry_opt": avg_entry,
        "exit_opt": fill_exit,
        "net_pnl": net_pnl,
        "exit_reason": reason,
        "exit_time": now_dt.strftime("%H:%M IST")
    }
    state["trade_history"].append(trade_record)
    state["active_position"] = None

    send_telegram(
        f"EXIT [{pos['engine']}] {pos['symbol']}\n"
        f"Reason: {reason} | Exit Opt: Rs {fill_exit:.2f}\n"
        f"Net P&L: Rs {net_pnl:+,.2f} | Capital: Rs {state['current_capital']:,.2f}\n"
        f"Risk Tier: {state['risk_tier']} | Streak: {state['loss_streak']}"
    )
def format_levels_summary(mtf: dict) -> str:
    w = mtf["weekly"]
    m = mtf["monthly"]
    cz = mtf.get("confluence_zones", [])
    cz_str = ", ".join([str(x) for x in cz]) if cz else "None active"
    return (
        f"Weekly Cam R3/S3: {w['cam_r3']} / {w['cam_s3']}\n"
        f"Monthly Pivot / S3: {m['pivot']} / {m['cam_s3']}\n"
        f"Elliott Fib-Cam Confluence: {cz_str}"
    )


def monitor_active_position_realtime(client: AngelClient, state: dict, initial_spot: float) -> None:
    loop_start_ts = time.time()
    spot_close = initial_spot
    last_checked_summary = ""

    while True:
        pos = state.get("active_position")
        if not pos:
            break

        now_dt = now_ist()
        cur_time = now_dt.time()
        is_expiry_day = (now_dt.weekday() == 3)

        if time.time() - loop_start_ts > 1.0:
            try:
                spot_close = client.get_index_ltp("Nifty 50", AngelClient.NIFTY_SPOT_TOKEN)
            except Exception as e:
                print(f"[{now_dt.strftime('%H:%M:%S IST')}] Transient Spot LTP error ({e}); retrying in {ACTIVE_POLL_SECONDS}s...")
                if time.time() - loop_start_ts >= MAX_ACTIVE_LOOP_SECONDS:
                    break
                time.sleep(ACTIVE_POLL_SECONDS)
                continue

        df_1h = update_synthetic_1h_bars(state, spot_close, now_dt)
        ind_1h = compute_indicators(df_1h)

        try:
            cur_opt_ltp = client.get_option_ltp(pos["token"])
        except Exception as e:
            print(f"[{now_dt.strftime('%H:%M:%S IST')}] Transient Option LTP error ({e}); retrying in {ACTIVE_POLL_SECONDS}s...")
            if time.time() - loop_start_ts >= MAX_ACTIVE_LOOP_SECONDS:
                break
            time.sleep(ACTIVE_POLL_SECONDS)
            continue

        spot_move = (spot_close - pos["entry_spot"]) if pos["direction"] == "LONG" else (pos["entry_spot"] - spot_close)
        risk_pts = pos["stop_pts"]
        r_multiple = spot_move / risk_pts if risk_pts > 0 else 0.0
        state_changed = False

        if is_expiry_day and cur_time >= dt_time(14, 15):
            close_active_position(state, cur_opt_ltp, spot_close, "THURSDAY_215PM_CUTOFF", now_dt)
            state_changed = True
        elif cur_time >= dt_time(15, 15):
            close_active_position(state, cur_opt_ltp, spot_close, "EOD_315PM_SQUAREOFF", now_dt)
            state_changed = True
        elif (pos["direction"] == "LONG" and spot_close <= pos["stop_spot"]) or (
            pos["direction"] == "SHORT" and spot_close >= pos["stop_spot"]
        ):
            close_active_position(state, cur_opt_ltp, spot_close, "STOP_LOSS_HIT", now_dt)
            state_changed = True
        elif ind_1h["bar_count"] >= 9 and r_multiple >= 1.2 and (
            (pos["direction"] == "LONG" and spot_close < ind_1h["ema9"]) or
            (pos["direction"] == "SHORT" and spot_close > ind_1h["ema9"])
        ):
            close_active_position(state, cur_opt_ltp, spot_close, "1H_EMA9_TRAIL_EXIT", now_dt)
            state_changed = True
        else:
            prev_stop = pos["stop_spot"]
            trail_reasons = []

            if pos["engine"] == "ENGINE_A_WAVE_IMPULSE" and not pos.get("pyramided") and r_multiple >= 1.0:
                add_lots = max(1, pos["base_lots"] // 2)
                if pos["base_lots"] + add_lots <= MAX_LOTS_CAP:
                    add_qty = add_lots * pos["lot_size"]
                    fill_add = round(cur_opt_ltp * (1.0 + SLIPPAGE_PCT), 2)
                    old_cost = pos["avg_entry_price"] * pos["total_qty"]
                    new_cost = fill_add * add_qty
                    pos["total_qty"] += add_qty
                    pos["avg_entry_price"] = round((old_cost + new_cost) / pos["total_qty"], 2)
                    pos["pyramided"] = True
                    pos["order_count"] = pos.get("order_count", 2) + 1
                    pos["stop_spot"] = pos["entry_spot"]
                    send_telegram(
                        f"PYRAMID +50% [{pos['symbol']}] at +1R\n"
                        f"Added {add_lots} lots @ Rs {fill_add:.2f} | New Avg: Rs {pos['avg_entry_price']:.2f}\n"
                        f"Stop trailed to Breakeven ({pos['stop_spot']:.2f})"
                    )
                    prev_stop = pos["stop_spot"]
                    state_changed = True

            for trig_r, lock_r, label in TRAIL_STEPS:
                if r_multiple >= trig_r:
                    candidate_stop = round(
                        pos["entry_spot"] + lock_r * risk_pts if pos["direction"] == "LONG"
                        else pos["entry_spot"] - lock_r * risk_pts,
                        2
                    )
                    if (pos["direction"] == "LONG" and candidate_stop > pos["stop_spot"]) or (
                        pos["direction"] == "SHORT" and candidate_stop < pos["stop_spot"]
                    ):
                        pos["stop_spot"] = candidate_stop
                        trail_reasons.append(f"{label} @ +{trig_r:.1f}R")

            if pos["stop_spot"] != prev_stop:
                send_telegram(
                    f"TRAILING STOP UPDATED [{pos['engine']}] {pos['symbol']}\n"
                    f"New Spot Stop: {pos['stop_spot']:.2f} (Prev: {prev_stop:.2f})\n"
                    f"Trigger: {trail_reasons[-1]} | Live Spot: {spot_close:.2f} ({r_multiple:+.2f}R)"
                )
                state_changed = True

            notified = pos.setdefault("notified_r_milestones", [])
            newly_crossed = [m for m in R_MILESTONES if r_multiple >= m and m not in notified]
            if newly_crossed:
                notified.extend(newly_crossed)
                top_m = max(newly_crossed)
                unrealized_pnl = round((cur_opt_ltp - pos["avg_entry_price"]) * pos["total_qty"], 2)
                send_telegram(
                    f"MILESTONE +{top_m:.1f}R [{pos['engine']}] {pos['symbol']}\n"
                    f"Spot: {spot_close:.2f} (Entry: {pos['entry_spot']:.2f}) | Live R: {r_multiple:+.2f}R\n"
                    f"Opt LTP: Rs {cur_opt_ltp:.2f} (Avg: Rs {pos['avg_entry_price']:.2f}) | Qty: {pos['total_qty']}\n"
                    f"Unrealized MTM: Rs {unrealized_pnl:+,.2f} | Spot Stop: {pos['stop_spot']:.2f}"
                )
                state_changed = True

        last_checked_summary = (
            f"[{now_dt.strftime('%H:%M:%S IST')}] Live Poll: Spot {spot_close:.2f} | "
            f"Opt LTP {cur_opt_ltp:.2f} | R={r_multiple:+.2f}R"
        )

        if state_changed:
            print(last_checked_summary)
            atomic_write_json(STATE_FILE, state)

        if not state.get("active_position"):
            break

        if time.time() - loop_start_ts >= MAX_ACTIVE_LOOP_SECONDS:
            break

        time.sleep(ACTIVE_POLL_SECONDS)

    if last_checked_summary:
        print(f"Handoff Summary: {last_checked_summary}")
    atomic_write_json(STATE_FILE, state)
def run_agent() -> None:
    now_dt = now_ist()
    run_mode = os.environ.get("RUN_MODE", "run").strip().lower()
    state = load_state()

    if run_mode == "ping":
        client = AngelClient()
        client.login()
        live_spot = client.get_index_ltp("Nifty 50", AngelClient.NIFTY_SPOT_TOKEN)
        live_vix = client.get_index_ltp("INDIA VIX", AngelClient.INDIA_VIX_TOKEN)
        mtf = state.get("mtf_levels", {})
        levels_txt = format_levels_summary(mtf) if mtf else "MTF levels cached at pre-open."
        ping_msg = (
            f"SYSTEM PING OK — Nifty Agent (v2.4 Active-15s-ltpData)\n"
            f"Time: {now_dt.strftime('%Y-%m-%d %H:%M IST')}\n"
            f"Spot: {live_spot:.2f} | VIX: {live_vix:.2f} | Capital: Rs {state['current_capital']:,.2f}\n"
            f"{levels_txt}\n"
            f"Status: 15s Active-Trade Real-Time Loop armed."
        )
        send_telegram(ping_msg)
        print("Manual ping test sent to Telegram.")
        return

    if not is_trading_day(now_dt):
        print(f"[{now_dt.strftime('%Y-%m-%d %H:%M IST')}] Market closed (Weekend/NSE Holiday). Exiting cleanly.")
        return

    cur_time = now_dt.time()
    if cur_time < dt_time(9, 0) or cur_time > dt_time(16, 15):
        print(f"[{now_dt.strftime('%H:%M IST')}] Outside market/audit window. Exiting.")
        return

    today_str = now_dt.strftime("%Y-%m-%d")

    if state["daily_stats"].get("date") != today_str:
        state["day_count"] = state.get("day_count", 0) + 1
        state["daily_stats"] = {
            "date": today_str,
            "day_start_capital": state["current_capital"],
            "trades_taken": 0,
            "daily_pnl": 0.0,
            "daily_loss_lock": False,
            "preopen_heartbeat_sent": False,
            "eod_scorecard_sent": False,
            "weekly_audit_sent": False,
            "prev_close": None,
            "mtf_cached_today": False
        }
        state["last_loss_ts"] = None

    client = AngelClient()
    client.login()

    if not state.get("mtf_levels") or state["daily_stats"].get("prev_close") is None:
        daily_df = client.fetch_candles("NSE", AngelClient.NIFTY_SPOT_TOKEN, "ONE_DAY", 120)
        if daily_df.empty:
            send_telegram("WARNING: Angel One SmartAPI returned empty daily candle data. Run skipped safely.")
            atomic_write_json(STATE_FILE, state)
            return
        state["mtf_levels"] = compute_mtf_and_elliott_levels(daily_df)
        hist_daily = daily_df[daily_df["timestamp"].dt.strftime("%Y-%m-%d") < today_str]
        if not hist_daily.empty:
            state["daily_stats"]["prev_close"] = float(hist_daily["close"].iloc[-1])
        state["daily_stats"]["mtf_cached_today"] = True

    if cur_time >= dt_time(9, 1) and not state["daily_stats"].get("preopen_heartbeat_sent"):
        levels_txt = format_levels_summary(state["mtf_levels"])
        send_telegram(
            f"PRE-OPEN HEARTBEAT — Day {state['day_count']}/180 ({today_str})\n"
            f"Capital: Rs {state['current_capital']:,.2f} | Tier: {state['risk_tier']}\n"
            f"{levels_txt}\n"
            f"Pure-ltpData 1H Watchdog + 15s Active-Trade Guard armed."
        )
        state["daily_stats"]["preopen_heartbeat_sent"] = True

    if cur_time < dt_time(9, 15):
        atomic_write_json(STATE_FILE, state)
        return

    if cur_time >= dt_time(15, 40) and not state["daily_stats"].get("eod_scorecard_sent"):
        roi = ((state["current_capital"] - state["initial_capital"]) / state["initial_capital"]) * 100.0
        send_telegram(
            f"SEBI CAS EOD SCORECARD — Day {state['day_count']}/180 ({today_str})\n"
            f"Daily Net P&L: Rs {state['daily_stats']['daily_pnl']:+,.2f} ({state['daily_stats']['trades_taken']} trades)\n"
            f"Current Capital: Rs {state['current_capital']:,.2f} ({roi:+.2f}% ROI)\n"
            f"Peak: Rs {state['peak_capital']:,.2f} | Max DD: {state['max_drawdown_pct']:.2f}%\n"
            f"Active Tier: {state['risk_tier']}"
        )
        state["daily_stats"]["eod_scorecard_sent"] = True

    if now_dt.weekday() == 4 and cur_time >= dt_time(15, 45) and not state["daily_stats"].get("weekly_audit_sent"):
        audit_msg = run_weekly_gemini_audit(state)
        send_telegram(audit_msg)
        state["daily_stats"]["weekly_audit_sent"] = True

    if cur_time > dt_time(15, 30):
        atomic_write_json(STATE_FILE, state)
        return

    try:
        live_spot = client.get_index_ltp("Nifty 50", AngelClient.NIFTY_SPOT_TOKEN)
    except Exception as e:
        send_telegram(f"WARNING: Unable to fetch live Nifty 50 LTP ({e}). Run skipped safely.")
        atomic_write_json(STATE_FILE, state)
        return

    df_1h = update_synthetic_1h_bars(state, live_spot, now_dt)
    ind_1h = compute_indicators(df_1h)
    pos = state.get("active_position")
    near_zone, zone_reason = is_spot_near_trigger_zone(live_spot, state["mtf_levels"])

    if not pos and not near_zone:
        print(f"Watchdog Pass: Nifty Spot {live_spot:.2f} | {zone_reason} | 1H Bars Cached: {ind_1h['bar_count']}")
        atomic_write_json(STATE_FILE, state)
        return

    print(f"Watchdog Active: Nifty Spot {live_spot:.2f} | Active Pos: {bool(pos)} | {zone_reason}")

    if pos:
        monitor_active_position_realtime(client, state, live_spot)
        return

    latest_bar = df_1h.iloc[-1]
    spot_close = live_spot
    spot_high = float(latest_bar["high"])
    spot_low = float(latest_bar["low"])
    is_expiry_day = (now_dt.weekday() == 3)

    try:
        vix_val = client.get_index_ltp("INDIA VIX", AngelClient.INDIA_VIX_TOKEN)
    except Exception as e:
        send_telegram(f"WARNING: Unable to fetch live India VIX LTP ({e}). Run skipped safely.")
        atomic_write_json(STATE_FILE, state)
        return

    if state["daily_stats"].get("daily_loss_lock"):
        atomic_write_json(STATE_FILE, state)
        return

    if state["daily_stats"]["trades_taken"] >= 2:
        atomic_write_json(STATE_FILE, state)
        return

    if is_expiry_day and cur_time >= dt_time(14, 0):
        atomic_write_json(STATE_FILE, state)
        return

    if cur_time < dt_time(9, 30) or cur_time > dt_time(14, 45):
        atomic_write_json(STATE_FILE, state)
        return

    if state.get("last_loss_ts"):
        last_loss_dt = datetime.fromisoformat(state["last_loss_ts"])
        if (now_dt - last_loss_dt).total_seconds() < 1800:
            atomic_write_json(STATE_FILE, state)
            return

    prev_close = state["daily_stats"].get("prev_close")
    today_bars = df_1h[df_1h["bucket"].str.startswith(today_str)]
    if prev_close and not today_bars.empty:
        today_open = float(today_bars["open"].iloc[0])
        if abs(today_open - prev_close) / prev_close > 0.0125 and cur_time < dt_time(10, 0):
            atomic_write_json(STATE_FILE, state)
            return

    mtf = state["mtf_levels"]
    w_r3 = mtf["weekly"]["cam_r3"]
    w_s3 = mtf["weekly"]["cam_s3"]
    m_piv = mtf["monthly"]["pivot"]
    confluence_zones = mtf.get("confluence_zones", [])

    signal_dir = None
    engine_name = None

    if ind_1h["bar_count"] >= 15 and vix_val >= 13.5 and ind_1h["adx14"] > 22.0 and ind_1h["overlap_ratio"] < 0.60:
        if spot_close > w_r3 and spot_close > m_piv and ind_1h["rsi14"] > 60.0:
            signal_dir = "LONG"
            engine_name = "ENGINE_A_WAVE_IMPULSE"
        elif spot_close < w_s3 and spot_close < m_piv and ind_1h["rsi14"] < 40.0:
            signal_dir = "SHORT"
            engine_name = "ENGINE_A_WAVE_IMPULSE"

    if signal_dir is None and confluence_zones:
        for cz in confluence_zones:
            if spot_low <= cz + 35.0 and spot_close > w_s3 and spot_close > cz:
                signal_dir = "LONG"
                engine_name = "ENGINE_B_FIB_CAM_REVERSAL"
                break
            if spot_high >= cz - 35.0 and spot_close < w_r3 and spot_close < cz:
                signal_dir = "SHORT"
                engine_name = "ENGINE_B_FIB_CAM_REVERSAL"
                break

    if signal_dir is None:
        atomic_write_json(STATE_FILE, state)
        return

    try:
        contract = client.select_option_contract(spot_close, signal_dir, is_expiry_day)
    except Exception as e:
        print(f"Contract selection skipped: {e}")
        atomic_write_json(STATE_FILE, state)
        return

    if contract["ltp"] < 35.0 or (contract["spread"] > 2.5 and contract["spread"] > 0.015 * contract["ltp"]):
        print(f"Illiquid/wide spread on {contract['symbol']} (LTP {contract['ltp']}, Spread {contract['spread']}). Skipped.")
        atomic_write_json(STATE_FILE, state)
        return

    risk_pct, risk_tier = evaluate_risk_governor(state)
    risk_budget_inr = state["current_capital"] * risk_pct
    stop_pts = max(20.0, min(40.0, round(ind_1h["atr14"] * 0.75, 1)))
    delta_est = 0.62 if is_expiry_day else 0.52
    opt_risk_per_unit = stop_pts * delta_est
    lot_size = contract["lot_size"]

    raw_lots = math.floor(risk_budget_inr / (opt_risk_per_unit * lot_size))
    lots = max(1, min(MAX_LOTS_CAP, raw_lots))
    total_qty = lots * lot_size
    fill_entry = round(contract["ltp"] * (1.0 + SLIPPAGE_PCT), 2)

    stop_spot = round(spot_close - stop_pts, 2) if signal_dir == "LONG" else round(spot_close + stop_pts, 2)

    state["active_position"] = {
        "engine": engine_name,
        "direction": signal_dir,
        "symbol": contract["symbol"],
        "token": contract["token"],
        "lot_size": lot_size,
        "base_lots": lots,
        "total_qty": total_qty,
        "avg_entry_price": fill_entry,
        "entry_spot": spot_close,
        "stop_pts": stop_pts,
        "stop_spot": stop_spot,
        "pyramided": False,
        "notified_r_milestones": [],
        "order_count": 2,
        "entry_time": now_dt.strftime("%H:%M IST")
    }
    state["daily_stats"]["trades_taken"] += 1

    send_telegram(
        f"ENTRY [{engine_name}] {signal_dir} (15S_LIVE_GUARD)\n"
        f"Contract: {contract['symbol']} | Lots: {lots} ({total_qty} qty)\n"
        f"Fill Opt: Rs {fill_entry:.2f} | Spot: {spot_close:.2f}\n"
        f"Spot Stop: {stop_spot:.2f} (-{stop_pts} pts) | VIX: {vix_val:.2f}\n"
        f"Risk Tier: {risk_tier} ({risk_pct * 100:.1f}%)"
    )

    atomic_write_json(STATE_FILE, state)
    monitor_active_position_realtime(client, state, spot_close)


if __name__ == "__main__":
    run_agent()
        
