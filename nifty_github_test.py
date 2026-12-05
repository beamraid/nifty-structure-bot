import os
import json
import math
import pandas as pd
import numpy as np
from datetime import datetime, time as dt_time
from bot_helpers import (
    AngelClient,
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
    event_name = os.environ.get("GITHUB_EVENT_NAME", "").strip()
    state = load_state()

    # Manual workflow_dispatch test ping (works on weekends/off-hours without altering state)
    if event_name == "workflow_dispatch":
        client = AngelClient()
        client.login()
        daily_df = client.fetch_candles("NSE", AngelClient.NIFTY_SPOT_TOKEN, "ONE_DAY", 120)
        mtf = compute_mtf_and_elliott_levels(daily_df) if not daily_df.empty else {}
        levels_txt = format_levels_summary(mtf) if mtf else "MTF levels pending market data."

        send_telegram(
