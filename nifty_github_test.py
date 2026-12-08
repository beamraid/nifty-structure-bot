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


def compute_1h_indicators(df_1h: pd.DataFrame) -> dict:
    df = df_1h.copy()
    prev_close = df["close"].shift(1)
    tr = pd.concat([
        df["high"] - df["low"],
        (df["high"] - prev_close).abs(),
        (df["low"] - prev_close).abs()
    ], axis=1).max(axis=1)
    df["atr14"] = tr.rolling(14).mean()
    df["ema9"] = df["close"].ewm(span=9, adjust=False).mean()

    delta = df["close"].diff()
    gain = delta.clip(lower=0).rolling(14).mean()
    loss = (-delta.clip(upper=0)).rolling(14).mean()
    rs = gain / loss.replace(0, np.nan)
    df["rsi14"] = 100.0 - (100.0 / (1.0 + rs))

    up_move = df["high"].diff()
    down_move = -df["low"].diff()
    plus_dm = np.where((up_move > down_move) & (up_move > 0), up_move, 0.0)
    minus_dm = np.where((down_move > up_move) & (down_move > 0), down_move, 0.0)
    atr_smooth = tr.rolling(14).mean().replace(0, np.nan)
    plus_di = 100.0 * pd.Series(plus_dm).rolling(14).mean() / atr_smooth
    minus_di = 100.0 * pd.Series(minus_dm).rolling(14).mean() / atr_smooth
    dx = 100.0 * (plus_di - minus_di).abs() / (plus_di + minus_di).replace(0, np.nan)
    df["adx14"] = dx.rolling(14).mean()

    recent4 = df.tail(4)
    total_range = recent4["high"].max() - recent4["low"].min()
    sum_bars = (recent4["high"] - recent4["low"]).sum()
    overlap_ratio = 1.0 - (total_range / sum_bars) if sum_bars > 0 else 1.0

    latest = df.iloc[-1]
    return {
        "atr14": float(latest["atr14"]) if not pd.isna(latest["atr14"]) else 30.0,
        "ema9": float(latest["ema9"]),
        "rsi14": float(latest["rsi14"]) if not pd.isna(latest["rsi14"]) else 50.0,
        "adx14": float(latest["adx14"]) if not pd.isna(latest["adx14"]) else 18.0,
        "overlap_ratio": float(max(0.0, min(1.0, overlap_ratio)))
    }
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


def run_agent() -> None:
    now_dt = now_ist()
    run_mode = os.environ.get("RUN_MODE", "run").strip().lower()
    state = load_state()

    if run_mode == "ping":
        client = AngelClient()
        client.login()
        daily_df = client.fetch_candles("NSE", AngelClient.NIFTY_SPOT_TOKEN, "ONE_DAY", 120)
        mtf = compute_mtf_and_elliott_levels(daily_df) if not daily_df.empty else {}
        levels_txt = format_levels_summary(mtf) if mtf else "MTF levels pending market data."
        ping_msg = (
            f"SYSTEM PING OK — Nifty Agent (v2.1 Wave-Liquidity)\n"
            f"Time: {now_dt.strftime('%Y-%m-%d %H:%M IST')}\n"
            f"Angel SmartAPI: Connected | Capital: Rs {state['current_capital']:,.2f}\n"
            f"{levels_txt}\n"
            f"Status: Armed for 9:02 AM IST Pre-Open Heartbeat."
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
            "prev_close": None
        }
        state["last_loss_ts"] = None

    client = AngelClient()
    client.login()

    if not state.get("mtf_levels") or state["daily_stats"].get("prev_close") is None or cur_time <= dt_time(9, 35):
        daily_df = client.fetch_candles("NSE", AngelClient.NIFTY_SPOT_TOKEN, "ONE_DAY", 120)
        if daily_df.empty:
            send_telegram("WARNING: Angel One SmartAPI returned empty daily candle data. Run skipped safely.")
            atomic_write_json(STATE_FILE, state)
            return
        state["mtf_levels"] = compute_mtf_and_elliott_levels(daily_df)
        hist_daily = daily_df[daily_df["timestamp"].dt.strftime("%Y-%m-%d") < today_str]
        if not hist_daily.empty:
            state["daily_stats"]["prev_close"] = float(hist_daily["close"].iloc[-1])

    if cur_time >= dt_time(9, 1) and not state["daily_stats"].get("preopen_heartbeat_sent"):
        levels_txt = format_levels_summary(state["mtf_levels"])
        send_telegram(
            f"PRE-OPEN HEARTBEAT — Day {state['day_count']}/180 ({today_str})\n"
            f"Capital: Rs {state['current_capital']:,.2f} | Tier: {state['risk_tier']}\n"
            f"{levels_txt}\n"
            f"Scanning active from 9:30 AM IST."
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

    df_1h = client.fetch_candles("NSE", AngelClient.NIFTY_SPOT_TOKEN, "ONE_HOUR", 15)
    df_15m = client.fetch_candles("NSE", AngelClient.NIFTY_SPOT_TOKEN, "FIFTEEN_MINUTE", 5)

    if df_1h.empty or df_15m.empty:
        send_telegram("WARNING: Angel One SmartAPI returned empty intraday Nifty candle data. Run skipped safely.")
        atomic_write_json(STATE_FILE, state)
        return

    vix_df = client.fetch_candles("NSE", AngelClient.INDIA_VIX_TOKEN, "FIFTEEN_MINUTE", 3)
    if not vix_df.empty:
        vix_val = float(vix_df["close"].iloc[-1])
    else:
        time.sleep(1.0)
        vix_ltp_res = client.smart_api.ltpData("NSE", "INDIA VIX", AngelClient.INDIA_VIX_TOKEN)
        if vix_ltp_res and vix_ltp_res.get("status") and vix_ltp_res.get("data"):
            vix_val = float(vix_ltp_res["data"]["ltp"])
        else:
            send_telegram("WARNING: Angel One SmartAPI returned empty India VIX data. Run skipped safely.")
            atomic_write_json(STATE_FILE, state)
            return

    latest_bar = df_15m.iloc[-1]
    bar_ts = latest_bar["timestamp"]
    if bar_ts.tzinfo is None:
        bar_ts = bar_ts.tz_localize(IST)
    age_mins = (now_dt - bar_ts).total_seconds() / 60.0
    if age_mins > 18.0:
        print(f"Stale 15m candle ({age_mins:.1f}m old). Waiting for fresh bar.")
        atomic_write_json(STATE_FILE, state)
        return

    bar_ts_str = bar_ts.isoformat()
    spot_close = float(latest_bar["close"])
    spot_high = float(latest_bar["high"])
    spot_low = float(latest_bar["low"])
    ind_1h = compute_1h_indicators(df_1h)
    is_expiry_day = (now_dt.weekday() == 3)

    pos = state.get("active_position")

    if pos:
        cur_opt_ltp = client.get_option_ltp(pos["token"])
        spot_move = (spot_close - pos["entry_spot"]) if pos["direction"] == "LONG" else (pos["entry_spot"] - spot_close)
        risk_pts = pos["stop_pts"]
        r_multiple = spot_move / risk_pts if risk_pts > 0 else 0.0

        if is_expiry_day and cur_time >= dt_time(14, 15):
            close_active_position(state, cur_opt_ltp, spot_close, "THURSDAY_215PM_CUTOFF", now_dt)
        elif cur_time >= dt_time(15, 15):
            close_active_position(state, cur_opt_ltp, spot_close, "EOD_315PM_SQUAREOFF", now_dt)
        elif (pos["direction"] == "LONG" and spot_close <= pos["stop_spot"]) or (
            pos["direction"] == "SHORT" and spot_close >= pos["stop_spot"]
        ):
            close_active_position(state, cur_opt_ltp, spot_close, "STOP_LOSS_HIT", now_dt)
        elif r_multiple >= 1.2 and (
            (pos["direction"] == "LONG" and spot_close < ind_1h["ema9"]) or
            (pos["direction"] == "SHORT" and spot_close > ind_1h["ema9"])
        ):
            close_active_position(state, cur_opt_ltp, spot_close, "1H_EMA9_TRAIL_EXIT", now_dt)
        else:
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

        state["last_processed_candle_ts"] = bar_ts_str
        atomic_write_json(STATE_FILE, state)
        return

    if state["last_processed_candle_ts"] == bar_ts_str:
        return

    state["last_processed_candle_ts"] = bar_ts_str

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
    today_15m = df_15m[df_15m["timestamp"].dt.strftime("%Y-%m-%d") == today_str]
    if prev_close and not today_15m.empty:
        today_open = float(today_15m["open"].iloc[0])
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

    if vix_val >= 13.5 and ind_1h["adx14"] > 22.0 and ind_1h["overlap_ratio"] < 0.60:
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
        "order_count": 2,
        "entry_time": now_dt.strftime("%H:%M IST")
    }
    state["daily_stats"]["trades_taken"] += 1

    send_telegram(
        f"ENTRY [{engine_name}] {signal_dir}\n"
        f"Contract: {contract['symbol']} | Lots: {lots} ({total_qty} qty)\n"
        f"Fill Opt: Rs {fill_entry:.2f} | Spot: {spot_close:.2f}\n"
        f"Spot Stop: {stop_spot:.2f} (-{stop_pts} pts) | VIX: {vix_val:.2f}\n"
        f"Risk Tier: {risk_tier} ({risk_pct * 100:.1f}%)"
    )

    atomic_write_json(STATE_FILE, state)


if __name__ == "__main__":
    run_agent()

