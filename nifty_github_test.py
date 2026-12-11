import os
import sys
import time
import json
import math
import traceback
from datetime import datetime, timedelta, time as dt_time
from zoneinfo import ZoneInfo

import requests
import pyotp
import pandas as pd
import numpy as np
from SmartApi import SmartConnect

import bot_helpers as bh

IST = ZoneInfo("Asia/Kolkata")
VERSION = "v9.0-Hyper-Convexity"

NIFTY_TOKEN = "99926000"
BANKNIFTY_TOKEN = "99926009"
INDIAVIX_TOKEN = "99926017"

INITIAL_CAPITAL = 100000.00
DEFAULT_CURRENT_CAPITAL = 94800.00
DEFAULT_MAX_DD = 5.20
DEFAULT_LOSS_STREAK = 1

MAX_DURATION_SEC = 480.0
TICK_INTERVAL_SEC = 12.0
SKIP_TELEMETRY_SEC = 60.0

EOD_SQUAREOFF_TIME = dt_time(15, 15)
ENTRY_CUTOFF_TIME = dt_time(14, 35)
IB_LOCK_TIME = dt_time(10, 15)
MARKET_OPEN_TIME = dt_time(9, 15)
MARKET_CLOSE_TIME = dt_time(15, 30)
CAS_SCORECARD_TIME = dt_time(15, 40)


def log_info(msg: str) -> None:
    stamp = bh.now_ist().strftime("%Y-%m-%d %H:%M:%S IST")
    print(f"[{stamp}] [{VERSION}] {msg}", flush=True)


def init_smartapi() -> SmartConnect:
    api_key = os.getenv("ANGEL_API_KEY", "").strip()
    client_code = os.getenv("ANGEL_CLIENT_CODE", "").strip()
    password = os.getenv("ANGEL_PASSWORD", "").strip()
    totp_secret = os.getenv("ANGEL_TOTP_SECRET", "").strip()

    if not all([api_key, client_code, password, totp_secret]):
        raise RuntimeError("Missing Angel One SmartAPI environment credentials.")

    smart = SmartConnect(api_key=api_key)
    totp_code = pyotp.TOTP(totp_secret).now()
    session = smart.generateSession(client_code, password, totp_code)
    if not session or not session.get("status"):
        raise RuntimeError(f"SmartAPI login failed: {session}")

    log_info("SmartAPI session authenticated successfully.")
    return smart


def fetch_candles(
    smart: SmartConnect,
    exchange: str,
    symboltoken: str,
    interval: str,
    days_back: int = 5,
) -> pd.DataFrame:
    now = bh.now_ist()
    from_dt = (now - timedelta(days=days_back)).strftime("%Y-%m-%d 09:15")
    to_dt = now.strftime("%Y-%m-%d %H:%M")

    params = {
        "exchange": exchange,
        "symboltoken": str(symboltoken),
        "interval": interval,
        "fromdate": from_dt,
        "todate": to_dt,
    }
    time.sleep(0.45)
    resp = smart.getCandleData(params)
    if not resp or not resp.get("status") or not resp.get("data"):
        return pd.DataFrame()

    cols = ["timestamp", "open", "high", "low", "close", "volume"]
    df = pd.DataFrame(resp["data"], columns=cols)
    df["timestamp"] = pd.to_datetime(df["timestamp"])
    for col in ["open", "high", "low", "close", "volume"]:
        df[col] = pd.to_numeric(df[col], errors="coerce")
    df = df.dropna(subset=["open", "high", "low", "close"]).sort_values("timestamp").reset_index(drop=True)
    return df


def fetch_spot_ltp(smart: SmartConnect, exchange: str, symbol: str, token: str) -> float:
    time.sleep(0.35)
    res = smart.ltpData(exchange, symbol, str(token))
    if res and res.get("status") and res.get("data"):
        return float(res["data"]["ltp"])
    raise RuntimeError(f"Failed to fetch spot LTP for {symbol} ({token})")


def compute_session_metrics(df_5m: pd.DataFrame, df_bnf_5m: pd.DataFrame) -> dict:
    today_date = bh.now_ist().date()
    df_5m = df_5m.copy()
    df_5m["date"] = df_5m["timestamp"].dt.date
    df_5m["time"] = df_5m["timestamp"].dt.time

    # Technical indicators across multi-day 5m series
    df_5m["ema10"] = df_5m["close"].ewm(span=10, adjust=False).mean()
    df_5m["ema21"] = df_5m["close"].ewm(span=21, adjust=False).mean()
    tr = np.maximum(
        df_5m["high"] - df_5m["low"],
        np.maximum(
            abs(df_5m["high"] - df_5m["close"].shift(1)),
            abs(df_5m["low"] - df_5m["close"].shift(1)),
        ),
    )
    df_5m["atr14"] = tr.rolling(14, min_periods=1).mean()

    today_df = df_5m[df_5m["date"] == today_date].copy()
    if today_df.empty:
        return {}

    # Anchored VWAP (Volume-weighted or typical-price proxy for index)
    tp = (today_df["high"] + today_df["low"] + today_df["close"]) / 3.0
    vol = today_df["volume"].replace(0, np.nan).fillna(1.0)
    today_df["avwap"] = (tp * vol).cumsum() / vol.cumsum()

    # Initial Balance (09:15 to 10:15 IST)
    ib_df = today_df[(today_df["time"] >= MARKET_OPEN_TIME) & (today_df["time"] < IB_LOCK_TIME)]
    ib_locked = bh.now_ist().time() >= IB_LOCK_TIME and not ib_df.empty
    ib_high = float(ib_df["high"].max()) if not ib_df.empty else float(today_df["high"].max())
    ib_low = float(ib_df["low"].min()) if not ib_df.empty else float(today_df["low"].min())

    # Session POC & Value Area (70% volume/time distribution)
    price_bins = np.linspace(today_df["low"].min(), today_df["high"].max() + 0.05, 25)
    hist, edges = np.histogram(tp, bins=price_bins, weights=vol)
    poc_idx = int(np.argmax(hist))
    poc = float((edges[poc_idx] + edges[poc_idx + 1]) / 2.0)

    total_vol = float(hist.sum())
    sorted_idx = np.argsort(hist)[::-1]
    cum_vol = 0.0
    va_indices = []
    for idx in sorted_idx:
        cum_vol += float(hist[idx])
        va_indices.append(int(idx))
        if cum_vol >= 0.70 * total_vol:
            break
    vah = float(edges[max(va_indices) + 1])
    val = float(edges[min(va_indices)])

    # BankNifty IB Sync Check
    bnf_ib_high, bnf_ib_low, bnf_last = 0.0, 0.0, 0.0
    if not df_bnf_5m.empty:
        df_bnf_5m = df_bnf_5m.copy()
        df_bnf_5m["date"] = df_bnf_5m["timestamp"].dt.date
        df_bnf_5m["time"] = df_bnf_5m["timestamp"].dt.time
        bnf_today = df_bnf_5m[df_bnf_5m["date"] == today_date]
        bnf_ib = bnf_today[(bnf_today["time"] >= MARKET_OPEN_TIME) & (bnf_today["time"] < IB_LOCK_TIME)]
        if not bnf_ib.empty and not bnf_today.empty:
            bnf_ib_high = float(bnf_ib["high"].max())
            bnf_ib_low = float(bnf_ib["low"].min())
            bnf_last = float(bnf_today["close"].iloc[-1])

    last_row = today_df.iloc[-1]
    prev_row = today_df.iloc[-2] if len(today_df) >= 2 else last_row

    return {
        "spot": float(last_row["close"]),
        "prev_close": float(prev_row["close"]),
        "session_high": float(today_df["high"].max()),
        "session_low": float(today_df["low"].min()),
        "ib_locked": ib_locked,
        "ib_high": ib_high,
        "ib_low": ib_low,
        "ib_range": max(1.0, ib_high - ib_low),
        "avwap": float(last_row["avwap"]),
        "ema10": float(last_row["ema10"]),
        "ema21": float(last_row["ema21"]),
        "atr14": float(last_row["atr14"]),
        "poc": poc,
        "vah": vah,
        "val": val,
        "bnf_ib_high": bnf_ib_high,
        "bnf_ib_low": bnf_ib_low,
        "bnf_last": bnf_last,
        "today_df": today_df,
    }
def evaluate_three_engine_entries(metrics: dict, state: dict) -> dict:
    """
    3-Engine Entry Architecture:
      1. TIER1_SYNC  (100% Kelly Size): Nifty + BankNifty simultaneous IB breakout
      2. TIER2_SOLO  ( 75% Kelly Size): Decoupled Nifty IB + AVWAP/POC/EMA10 breakout
      3. TIER3_SWEEP ( 65% Kelly Size): Failed IB / VAL / VAH breakdown snapback
    """
    if not metrics or not metrics.get("ib_locked"):
        return {"signal": None, "reason": "WAITING_FOR_1015_IB_LOCK"}

    now_t = bh.now_ist().time()
    if now_t > ENTRY_CUTOFF_TIME:
        return {"signal": None, "reason": "PAST_1435_ENTRY_CUTOFF"}

    if state.get("trades_today", 0) >= 2:
        return {"signal": None, "reason": "MAX_DAILY_TRADES_REACHED"}

    spot = metrics["spot"]
    prev_close = metrics["prev_close"]
    ib_high = metrics["ib_high"]
    ib_low = metrics["ib_low"]
    avwap = metrics["avwap"]
    ema10 = metrics["ema10"]
    poc = metrics["poc"]
    vah = metrics["vah"]
    val = metrics["val"]
    atr = max(12.0, metrics["atr14"])
    buffer_pts = max(8.0, 0.15 * atr)

    bnf_last = metrics.get("bnf_last", 0.0)
    bnf_ib_h = metrics.get("bnf_ib_high", 0.0)
    bnf_ib_l = metrics.get("bnf_ib_low", 0.0)

    # Check institutional confluence via bot_helpers (v9.0)
    conf_bull = bh.check_institutional_confluence(
        spot=spot,
        direction="CE",
        avwap=avwap,
        poc=poc,
        vah=vah,
        val=val,
        ema10=ema10,
    )
    conf_bear = bh.check_institutional_confluence(
        spot=spot,
        direction="PE",
        avwap=avwap,
        poc=poc,
        vah=vah,
        val=val,
        ema10=ema10,
    )

    # ------------------------------------------------------------------
    # ENGINE 1: TIER1_SYNC (Nifty + BankNifty IB Sync -> 100% Size)
    # ------------------------------------------------------------------
    if bnf_last > 0 and bnf_ib_h > 0 and bnf_ib_l > 0:
        if spot > (ib_high + buffer_pts) and bnf_last > bnf_ib_h and conf_bull.get("aligned", True):
            return {
                "signal": "CE",
                "engine": "TIER1_SYNC",
                "size_mult": 1.00,
                "reason": f"SYNC_BULL_IB_BREAK (Nifty>{ib_high:.1f}, BNF>{bnf_ib_h:.1f})",
            }
        if spot < (ib_low - buffer_pts) and bnf_last < bnf_ib_l and conf_bear.get("aligned", True):
            return {
                "signal": "PE",
                "engine": "TIER1_SYNC",
                "size_mult": 1.00,
                "reason": f"SYNC_BEAR_IB_BREAK (Nifty<{ib_low:.1f}, BNF<{bnf_ib_l:.1f})",
            }

    # ------------------------------------------------------------------
    # ENGINE 2: TIER2_SOLO (Decoupled Nifty IB + AVWAP/POC/EMA10 -> 75% Size)
    # ------------------------------------------------------------------
    bull_trend_stack = spot > max(ib_high, avwap, ema10) and spot >= poc
    bear_trend_stack = spot < min(ib_low, avwap, ema10) and spot <= poc

    if bull_trend_stack and conf_bull.get("aligned", True):
        return {
            "signal": "CE",
            "engine": "TIER2_SOLO",
            "size_mult": 0.75,
            "reason": f"SOLO_BULL_EXPANSION (Spot>{ib_high:.1f}/AVWAP/EMA10/POC)",
        }
    if bear_trend_stack and conf_bear.get("aligned", True):
        return {
            "signal": "PE",
            "engine": "TIER2_SOLO",
            "size_mult": 0.75,
            "reason": f"SOLO_BEAR_EXPANSION (Spot<{ib_low:.1f}/AVWAP/EMA10/POC)",
        }

    # ------------------------------------------------------------------
    # ENGINE 3: TIER3_SWEEP (Failed IB / VAL / VAH Sweep Snapback -> 65% Size)
    # ------------------------------------------------------------------
    session_low = metrics["session_low"]
    session_high = metrics["session_high"]
    sweep_floor = min(ib_low, val)
    sweep_ceil = max(ib_high, vah)

    if session_low < (sweep_floor - buffer_pts) and prev_close <= sweep_floor and spot > (sweep_floor + 4.0):
        if spot >= ema10 or spot >= avwap:
            return {
                "signal": "CE",
                "engine": "TIER3_SWEEP",
                "size_mult": 0.65,
                "reason": f"BULL_FAILED_BREAKDOWN_SNAPBACK (Swept {session_low:.1f} < {sweep_floor:.1f})",
            }

    if session_high > (sweep_ceil + buffer_pts) and prev_close >= sweep_ceil and spot < (sweep_ceil - 4.0):
        if spot <= ema10 or spot <= avwap:
            return {
                "signal": "PE",
                "engine": "TIER3_SWEEP",
                "size_mult": 0.65,
                "reason": f"BEAR_FAILED_BREAKOUT_SNAPBACK (Swept {session_high:.1f} > {sweep_ceil:.1f})",
            }

    return {
        "signal": None,
        "reason": f"NO_SETUP (Spot={spot:.1f}, IB=[{ib_low:.1f}-{ib_high:.1f}], AVWAP={avwap:.1f}, POC={poc:.1f})",
    }


def fetch_option_ltp(smart: SmartConnect, symbol: str, token: str, fallback: float = 0.0) -> float:
    try:
        time.sleep(0.30)
        res = smart.ltpData("NFO", symbol, str(token))
        if res and res.get("status") and res.get("data"):
            ltp = float(res["data"]["ltp"])
            if ltp > 0:
                return ltp
    except Exception as exc:
        log_info(f"Option LTP fallback triggered for {symbol}: {exc}")
    return fallback


def compute_position_mtm(smart: SmartConnect, pos: dict) -> tuple[float, float, float]:
    """
    Returns (current_net_value, initial_net_cost, unrealized_pnl_pct).
    Handles both long-only and 1x2 phased backspread credit/debit structures.
    """
    current_val = 0.0
    for leg in pos.get("legs", []):
        ltp = fetch_option_ltp(smart, leg["symbol"], leg["token"], fallback=leg["last_ltp"])
        leg["last_ltp"] = ltp
        side_sign = 1.0 if leg["side"] == "BUY" else -1.0
        current_val += side_sign * ltp * leg["qty"]

    entry_cost = float(pos.get("net_debit_paid", 0.0))
    risk_basis = max(float(pos.get("max_risk_budget", 1.0)), abs(entry_cost), 500.0)
    unrealized_pnl = current_val - entry_cost
    pnl_pct = (unrealized_pnl / risk_basis) * 100.0
    return current_val, unrealized_pnl, pnl_pct


def execute_otm_pyramid_addon(
    smart: SmartConnect,
    scrip_df: pd.DataFrame,
    pos: dict,
    spot: float,
    stage: int,
    state: dict,
) -> bool:
    """
    Aggressive OTM Pyramiding:
      - Stage 1 (+18% gain): Add 1x OTM convex accelerator (+150/+200 pts OTM)
      - Stage 2 (+45% gain): Add 1x deeper OTM convex runner (+250/+300 pts OTM)
    """
    direction = pos["direction"]
    offset = 150 if stage == 1 else 250
    atm_strike = round(spot / 50.0) * 50
    target_strike = atm_strike + offset if direction == "CE" else atm_strike - offset

    opt_row = bh.find_nifty_option(scrip_df, target_strike, direction)
    if opt_row is None:
        log_info(f"Pyramid Stage {stage} skipped: OTM contract {target_strike}{direction} not found.")
        return False

    ltp = fetch_option_ltp(smart, opt_row["symbol"], opt_row["token"], fallback=0.0)
    if ltp <= 2.0:
        return False

    lot_size = int(opt_row.get("lotsize", 75))
    addon_cost = ltp * lot_size
    available_cash = float(state.get("current_capital", DEFAULT_CURRENT_CAPITAL))
    if addon_cost > available_cash * 0.20:
        log_info(f"Pyramid Stage {stage} skipped: cost Rs {addon_cost:.2f} exceeds 20% equity cap.")
        return False

    pos["legs"].append(
        {
            "symbol": opt_row["symbol"],
            "token": str(opt_row["token"]),
            "strike": target_strike,
            "opt_type": direction,
            "side": "BUY",
            "qty": lot_size,
            "entry_price": ltp,
            "last_ltp": ltp,
            "tag": f"PYRAMID_S{stage}",
        }
    )
    pos["net_debit_paid"] = float(pos.get("net_debit_paid", 0.0)) + addon_cost
    pos["pyramid_stage"] = stage
    log_info(f"PYRAMID STAGE {stage} EXECUTED: +1 Lot {opt_row['symbol']} @ Rs {ltp:.2f} (Cost Rs {addon_cost:.2f})")
    return True
def manage_active_position(
    smart: SmartConnect,
    scrip_df: pd.DataFrame,
    state: dict,
    metrics: dict,
) -> bool:
    """
    Manages active option position:
      - Stage 1 OTM Pyramid at +18% gain (locks +2% breakeven floor)
      - Stage 2 OTM Pyramid at +45% gain (locks +22% profit floor)
      - Ratcheting trailing stop & 03:15 PM IST hard EOD square-off
    Returns True if position was closed on this tick.
    """
    pos = state.get("open_position")
    if not pos:
        return False

    now_dt = bh.now_ist()
    now_t = now_dt.time()
    spot = metrics.get("spot", 0.0)

    current_val, unrealized_pnl, pnl_pct = compute_position_mtm(smart, pos)
    peak_pct = max(float(pos.get("peak_pnl_pct", 0.0)), pnl_pct)
    pos["peak_pnl_pct"] = peak_pct

    # Aggressive OTM Pyramiding (+18% Stage 1, +45% Stage 2)
    stage = int(pos.get("pyramid_stage", 0))
    if stage == 0 and pnl_pct >= 18.0 and now_t < dt_time(14, 45) and spot > 0:
        if execute_otm_pyramid_addon(smart, scrip_df, pos, spot, stage=1, state=state):
            pos["stop_floor_pct"] = 2.0
            bh.send_telegram(
                f"🚀 <b>PYRAMID STAGE 1 (+{pnl_pct:.1f}%)</b>\n"
                f"Engine: <code>{pos['engine']}</code> | Breakeven Floor Locked (+2.0%)"
            )
    elif stage == 1 and pnl_pct >= 45.0 and now_t < dt_time(14, 50) and spot > 0:
        if execute_otm_pyramid_addon(smart, scrip_df, pos, spot, stage=2, state=state):
            pos["stop_floor_pct"] = 22.0
            bh.send_telegram(
                f"🔥 <b>PYRAMID STAGE 2 (+{pnl_pct:.1f}%)</b>\n"
                f"Engine: <code>{pos['engine']}</code> | Profit Floor Locked (+22.0%)"
            )

    # Dynamic Ratcheting Trailing Stop
    stop_floor = float(pos.get("stop_floor_pct", -28.0))
    if peak_pct >= 30.0:
        stop_floor = max(stop_floor, peak_pct - 18.0)
    elif peak_pct >= 15.0:
        stop_floor = max(stop_floor, -5.0)
    pos["stop_floor_pct"] = stop_floor

    exit_reason = None
    if now_t >= EOD_SQUAREOFF_TIME:
        exit_reason = "EOD_1515_SQUAREOFF"
    elif pnl_pct <= stop_floor:
        exit_reason = f"TRAILING_STOP_HIT ({pnl_pct:.1f}% <= {stop_floor:.1f}%)"

    if not exit_reason:
        return False

    # Settle PnL into Reconciled Ledger
    realized_pnl = round(unrealized_pnl, 2)
    new_cap = round(float(state.get("current_capital", DEFAULT_CURRENT_CAPITAL)) + realized_pnl, 2)
    peak_cap = max(float(state.get("peak_capital", INITIAL_CAPITAL)), new_cap)
    dd_pct = round(((peak_cap - new_cap) / peak_cap) * 100.0, 2) if peak_cap > 0 else 0.0

    state["current_capital"] = new_cap
    state["peak_capital"] = peak_cap
    state["max_dd_pct"] = max(float(state.get("max_dd_pct", DEFAULT_MAX_DD)), dd_pct)
    state["daily_pnl"] = round(float(state.get("daily_pnl", 0.0)) + realized_pnl, 2)

    if realized_pnl < 0:
        state["loss_streak"] = int(state.get("loss_streak", 0)) + 1
    else:
        state["loss_streak"] = 0

    trade_record = {
        "date": now_dt.strftime("%Y-%m-%d"),
        "engine": pos["engine"],
        "direction": pos["direction"],
        "structure": pos.get("structure_name", "SINGLE_LEG"),
        "pyramid_stage": int(pos.get("pyramid_stage", 0)),
        "realized_pnl": realized_pnl,
        "pnl_pct": round(pnl_pct, 2),
        "exit_reason": exit_reason,
        "exit_time": now_dt.strftime("%H:%M:%S"),
    }
    state.setdefault("trade_history", []).append(trade_record)
    state["open_position"] = None

    emoji = "✅" if realized_pnl >= 0 else "🛑"
    bh.send_telegram(
        f"{emoji} <b>POSITION CLOSED [{VERSION}]</b>\n"
        f"Engine: <code>{pos['engine']}</code> ({pos['direction']})\n"
        f"Reason: <code>{exit_reason}</code>\n"
        f"Realized PnL: <b>Rs {realized_pnl:+,.2f}</b> ({pnl_pct:+.1f}%)\n"
        f"Capital: <b>Rs {new_cap:,.2f}</b> | Max DD: <b>{state['max_dd_pct']:.2f}%</b>"
    )
    log_info(f"Closed {pos['engine']} {pos['direction']} | PnL Rs {realized_pnl:+.2f} | {exit_reason}")
    return True


def open_convex_position(
    smart: SmartConnect,
    scrip_df: pd.DataFrame,
    metrics: dict,
    signal_info: dict,
    vix_ltp: float,
    state: dict,
) -> bool:
    direction = signal_info["signal"]
    engine = signal_info["engine"]
    size_mult = float(signal_info["size_mult"])
    spot = metrics["spot"]

    alloc = bh.calculate_convex_kelly_allocation(
        initial_capital=INITIAL_CAPITAL,
        current_capital=float(state.get("current_capital", DEFAULT_CURRENT_CAPITAL)),
        max_dd_pct=float(state.get("max_dd_pct", DEFAULT_MAX_DD)),
        loss_streak=int(state.get("loss_streak", DEFAULT_LOSS_STREAK)),
        cooldown_sessions_left=int(state.get("cooldown_sessions_left", 0)),
    )
    if alloc.get("halted"):
        log_info(f"Entry blocked by risk governor: {alloc.get('reason')}")
        return False

    risk_budget = round(float(alloc["risk_amount"]) * size_mult, 2)
    structure = bh.select_optimal_gamma_theta_structure(
        scrip_df=scrip_df,
        spot=spot,
        direction=direction,
        vix=vix_ltp,
        risk_budget=risk_budget,
        smart=smart,
    )
    if not structure or not structure.get("legs"):
        log_info(f"Entry skipped: No capital-fit structure found for budget Rs {risk_budget:.2f}.")
        return False

    net_debit = 0.0
    for leg in structure["legs"]:
        side_sign = 1.0 if leg["side"] == "BUY" else -1.0
        net_debit += side_sign * float(leg["entry_price"]) * int(leg["qty"])

    state["open_position"] = {
        "engine": engine,
        "direction": direction,
        "structure_name": structure.get("structure_name", "CONVEX_LEG"),
        "legs": structure["legs"],
        "net_debit_paid": round(net_debit, 2),
        "max_risk_budget": risk_budget,
        "pyramid_stage": 0,
        "peak_pnl_pct": 0.0,
        "stop_floor_pct": -28.0,
        "entry_time": bh.now_ist().strftime("%H:%M:%S"),
    }
    state["trades_today"] = int(state.get("trades_today", 0)) + 1

    legs_str = "\n".join(
        [f"• {l['side']} {l['qty']}x <code>{l['symbol']}</code> @ Rs {l['entry_price']:.2f}" for l in structure["legs"]]
    )
    bh.send_telegram(
        f"⚡ <b>NEW ENTRY [{VERSION}]</b>\n"
        f"Engine: <code>{engine}</code> ({int(size_mult * 100)}% Kelly)\n"
        f"Trigger: <code>{signal_info['reason']}</code>\n"
        f"Structure: <b>{structure.get('structure_name')}</b>\n"
        f"{legs_str}\n"
        f"Risk Budget: <b>Rs {risk_budget:,.2f}</b> | VIX: <b>{vix_ltp:.2f}</b>"
    )
    log_info(f"Opened {engine} {direction} | Structure={structure.get('structure_name')} | Budget=Rs {risk_budget:.2f}")
    return True
def run_post_market_reports(state: dict) -> None:
    """
    03:40 PM IST SEBI CAS Daily Scorecard + Friday Gemini Quant Audit.
    """
    now_dt = bh.now_ist()
    today_str = now_dt.strftime("%Y-%m-%d")

    if now_dt.time() >= CAS_SCORECARD_TIME and state.get("last_cas_date") != today_str:
        cur_cap = float(state.get("current_capital", DEFAULT_CURRENT_CAPITAL))
        net_ret_pct = ((cur_cap - INITIAL_CAPITAL) / INITIAL_CAPITAL) * 100.0
        daily_pnl = float(state.get("daily_pnl", 0.0))
        max_dd = float(state.get("max_dd_pct", DEFAULT_MAX_DD))

        cas_msg = (
            f"📊 <b>SEBI CAS DAILY SCORECARD ({today_str})</b>\n"
            f"System: <code>{VERSION}</code>\n"
            f"Today Realized PnL: <b>Rs {daily_pnl:+,.2f}</b>\n"
            f"Net Equity: <b>Rs {cur_cap:,.2f}</b> ({net_ret_pct:+.2f}%)\n"
            f"Max Drawdown: <b>{max_dd:.2f}%</b> | Loss Streak: <b>{state.get('loss_streak', 0)}</b>\n"
            f"Trades Today: <b>{state.get('trades_today', 0)}</b>"
        )
        bh.send_telegram(cas_msg)
        state["last_cas_date"] = today_str
        log_info("03:40 PM IST SEBI CAS Daily Scorecard dispatched.")

        # Friday Weekly Gemini Quant Audit (weekday() == 4)
        if now_dt.weekday() == 4 and state.get("last_weekly_audit_date") != today_str:
            audit_text = bh.generate_friday_gemini_quant_audit(state)
            bh.send_telegram(f"🧠 <b>FRIDAY GEMINI QUANT AUDIT</b>\n{audit_text}", parse_mode=None)
            state["last_weekly_audit_date"] = today_str
            log_info("Friday Gemini Quant Audit dispatched.")


def run_agent() -> None:
    start_ts = time.monotonic()
    last_telemetry_ts = 0.0

    state = bh.load_ledger_state(
        default_initial=INITIAL_CAPITAL,
        default_current=DEFAULT_CURRENT_CAPITAL,
        default_max_dd=DEFAULT_MAX_DD,
        default_loss_streak=DEFAULT_LOSS_STREAK,
    )

    now_dt = bh.now_ist()
    today_str = now_dt.strftime("%Y-%m-%d")
    if state.get("session_date") != today_str:
        state["session_date"] = today_str
        state["trades_today"] = 0
        state["daily_pnl"] = 0.0
        if int(state.get("cooldown_sessions_left", 0)) > 0:
            state["cooldown_sessions_left"] = max(0, int(state["cooldown_sessions_left"]) - 1)
        bh.save_ledger_state(state)

    if now_dt.weekday() >= 5 or bh.is_nse_holiday(now_dt.date()):
        log_info("Weekend or NSE Holiday detected. Skipping live session.")
        return

    smart = init_smartapi()
    scrip_df = bh.load_nifty_option_chain_master()

    while (time.monotonic() - start_ts) < MAX_DURATION_SEC:
        loop_dt = bh.now_ist()
        loop_t = loop_dt.time()

        if loop_t < MARKET_OPEN_TIME:
            if (time.monotonic() - last_telemetry_ts) >= SKIP_TELEMETRY_SEC:
                log_info("SKIP_TELEMETRY: Pre-market window (< 09:15 IST). Standing by.")
                last_telemetry_ts = time.monotonic()
            time.sleep(TICK_INTERVAL_SEC)
            continue

        if loop_t > MARKET_CLOSE_TIME:
            run_post_market_reports(state)
            bh.save_ledger_state(state)
            log_info("Post-market window (> 15:30 IST). Cron worker exiting cleanly.")
            break

        try:
            df_nifty = fetch_candles(smart, "NSE", NIFTY_TOKEN, "FIVE_MINUTE", days_back=4)
            df_bnf = fetch_candles(smart, "NSE", BANKNIFTY_TOKEN, "FIVE_MINUTE", days_back=2)
            vix_ltp = fetch_spot_ltp(smart, "NSE", "INDIA VIX", INDIAVIX_TOKEN)
            metrics = compute_session_metrics(df_nifty, df_bnf)

            if state.get("open_position"):
                manage_active_position(smart, scrip_df, state, metrics)
                bh.save_ledger_state(state)
            else:
                eval_res = evaluate_three_engine_entries(metrics, state)
                if eval_res.get("signal"):
                    if open_convex_position(smart, scrip_df, metrics, eval_res, vix_ltp, state):
                        bh.save_ledger_state(state)
                else:
                    if (time.monotonic() - last_telemetry_ts) >= SKIP_TELEMETRY_SEC:
                        log_info(f"SKIP_TELEMETRY | {eval_res.get('reason')} | VIX={vix_ltp:.2f}")
                        last_telemetry_ts = time.monotonic()

        except Exception as tick_err:
            log_info(f"Tick warning: {tick_err}\n{traceback.format_exc()}")

        time.sleep(TICK_INTERVAL_SEC)

    bh.save_ledger_state(state)
    log_info(f"480.0s cron cycle completed cleanly. Capital=Rs {state['current_capital']:,.2f}")


if __name__ == "__main__":
    run_agent()
