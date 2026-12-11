import os
import time
import traceback
from datetime import timedelta, time as dt_time

import pyotp
import pandas as pd
import numpy as np
from SmartApi import SmartConnect

import bot_helpers as bh

VERSION = "v9.0-Hyper-Convexity"

NIFTY_TOKEN = "99926000"
BANKNIFTY_TOKEN = "99926009"
INDIAVIX_TOKEN = "99926017"

MAX_DURATION_SEC = 480.0
TICK_INTERVAL_SEC = 12.0
SKIP_TELEMETRY_SEC = 60.0

MARKET_OPEN_TIME = dt_time(9, 15)
IB_LOCK_TIME = dt_time(10, 15)
ENTRY_CUTOFF_TIME = dt_time(14, 35)
EOD_SQUAREOFF_TIME = dt_time(15, 15)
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
    time.sleep(0.40)
    resp = smart.getCandleData(params)
    if not resp or not resp.get("status") or not resp.get("data"):
        return pd.DataFrame()

    cols = ["timestamp", "open", "high", "low", "close", "volume"]
    df = pd.DataFrame(resp["data"], columns=cols)
    df["timestamp"] = pd.to_datetime(df["timestamp"])
    for col in ["open", "high", "low", "close", "volume"]:
        df[col] = pd.to_numeric(df[col], errors="coerce")
    return df.dropna(subset=["open", "high", "low", "close"]).sort_values("timestamp").reset_index(drop=True)


def fetch_spot_ltp(smart: SmartConnect, exchange: str, symbol: str, token: str, fallback: float = 0.0) -> float:
    try:
        time.sleep(0.30)
        res = smart.ltpData(exchange, symbol, str(token))
        if res and res.get("status") and res.get("data"):
            val = float(res["data"]["ltp"])
            if val > 0:
                return val
    except Exception as exc:
        log_info(f"LTP warning for {symbol}: {exc}")
    return fallback


def build_session_context(df_daily: pd.DataFrame, df_5m: pd.DataFrame, df_bnf_5m: pd.DataFrame) -> dict:
    if df_5m.empty or df_daily.empty:
        return {}

    inst_levels = bh.compute_institutional_levels(df_daily)
    today_date = bh.now_ist().date()

    df_5m = df_5m.copy()
    df_5m["date"] = df_5m["timestamp"].dt.date
    df_5m["time"] = df_5m["timestamp"].dt.time
    df_5m["ema10_5m"] = df_5m["close"].ewm(span=10, adjust=False).mean()

    today_df = df_5m[df_5m["date"] == today_date].copy()
    if today_df.empty:
        return {}

    tp = (today_df["high"] + today_df["low"] + today_df["close"]) / 3.0
    vol = today_df["volume"].replace(0, np.nan).fillna(1.0)
    today_df["avwap_5m"] = (tp * vol).cumsum() / vol.cumsum()

    ib_df = today_df[(today_df["time"] >= MARKET_OPEN_TIME) & (today_df["time"] < IB_LOCK_TIME)]
    ib_locked = bh.now_ist().time() >= IB_LOCK_TIME and not ib_df.empty
    ib_high = float(ib_df["high"].max()) if not ib_df.empty else float(today_df["high"].max())
    ib_low = float(ib_df["low"].min()) if not ib_df.empty else float(today_df["low"].min())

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
        "avwap_5m": float(last_row["avwap_5m"]),
        "ema10_5m": float(last_row["ema10_5m"]),
        "bnf_ib_high": bnf_ib_high,
        "bnf_ib_low": bnf_ib_low,
        "bnf_last": bnf_last,
        "levels": inst_levels,
    }
def evaluate_three_engine_entries(ctx: dict, state: dict) -> dict:
    """
    3-Engine Entry Architecture:
      1. TIER1_SYNC  (100% Kelly Size): Nifty + BankNifty simultaneous IB breakout
      2. TIER2_SOLO  ( 75% Kelly Size): Decoupled Nifty IB + AVWAP/POC/EMA10 breakout
      3. TIER3_SWEEP ( 65% Kelly Size): Failed IB / VAL / VAH breakdown snapback
    """
    if not ctx or not ctx.get("ib_locked"):
        return {"signal": None, "reason": "WAITING_FOR_1015_IB_LOCK"}

    now_t = bh.now_ist().time()
    if now_t > ENTRY_CUTOFF_TIME:
        return {"signal": None, "reason": "PAST_1435_ENTRY_CUTOFF"}

    if int(state.get("trades_today", 0)) >= 2:
        return {"signal": None, "reason": "MAX_DAILY_TRADES_REACHED"}

    spot = ctx["spot"]
    prev_close = ctx["prev_close"]
    ib_high = ctx["ib_high"]
    ib_low = ctx["ib_low"]
    avwap = ctx["avwap_5m"]
    ema10 = ctx["ema10_5m"]
    levels = ctx.get("levels", {})
    poc = float(levels.get("poc", spot))
    vah = float(levels.get("vah", ib_high))
    val = float(levels.get("val", ib_low))

    buffer_pts = max(8.0, spot * 0.0004)
    bnf_last = ctx.get("bnf_last", 0.0)
    bnf_ib_h = ctx.get("bnf_ib_high", 0.0)
    bnf_ib_l = ctx.get("bnf_ib_low", 0.0)

    conf_bull = bh.check_institutional_confluence(spot, "BULLISH", levels)
    conf_bear = bh.check_institutional_confluence(spot, "BEARISH", levels)

    # ------------------------------------------------------------------
    # ENGINE 1: TIER1_SYNC (Nifty + BankNifty IB Sync -> 100% Size)
    # ------------------------------------------------------------------
    if bnf_last > 0 and bnf_ib_h > 0 and bnf_ib_l > 0:
        if spot > (ib_high + buffer_pts) and bnf_last > bnf_ib_h and conf_bull.get("passed"):
            return {
                "signal": "BULLISH",
                "engine": "TIER1_SYNC",
                "size_mult": 1.00,
                "reason": f"SYNC_BULL_IB (Nifty>{ib_high:.1f}, BNF>{bnf_ib_h:.1f}, Score={conf_bull['score']})",
            }
        if spot < (ib_low - buffer_pts) and bnf_last < bnf_ib_l and conf_bear.get("passed"):
            return {
                "signal": "BEARISH",
                "engine": "TIER1_SYNC",
                "size_mult": 1.00,
                "reason": f"SYNC_BEAR_IB (Nifty<{ib_low:.1f}, BNF<{bnf_ib_l:.1f}, Score={conf_bear['score']})",
            }

    # ------------------------------------------------------------------
    # ENGINE 2: TIER2_SOLO (Decoupled Nifty IB + AVWAP/POC/EMA10 -> 75% Size)
    # ------------------------------------------------------------------
    bull_stack = spot > max(ib_high + 4.0, avwap, ema10) and spot > poc
    bear_stack = spot < min(ib_low - 4.0, avwap, ema10) and spot < poc

    if bull_stack and conf_bull.get("passed"):
        return {
            "signal": "BULLISH",
            "engine": "TIER2_SOLO",
            "size_mult": 0.75,
            "reason": f"SOLO_BULL_EXPANSION (Spot>{ib_high:.1f}/AVWAP/EMA10/POC, Score={conf_bull['score']})",
        }
    if bear_stack and conf_bear.get("passed"):
        return {
            "signal": "BEARISH",
            "engine": "TIER2_SOLO",
            "size_mult": 0.75,
            "reason": f"SOLO_BEAR_EXPANSION (Spot<{ib_low:.1f}/AVWAP/EMA10/POC, Score={conf_bear['score']})",
        }

    # ------------------------------------------------------------------
    # ENGINE 3: TIER3_SWEEP (Failed IB / VAL / VAH Sweep Snapback -> 65% Size)
    # ------------------------------------------------------------------
    session_low = ctx["session_low"]
    session_high = ctx["session_high"]
    sweep_floor = min(ib_low, val)
    sweep_ceil = max(ib_high, vah)

    if session_low < (sweep_floor - buffer_pts) and prev_close <= sweep_floor and spot > (sweep_floor + 4.0):
        if (spot >= ema10 or spot >= avwap) and not conf_bull.get("blocked"):
            return {
                "signal": "BULLISH",
                "engine": "TIER3_SWEEP",
                "size_mult": 0.65,
                "reason": f"BULL_FAILED_BREAKDOWN_SNAPBACK (Low={session_low:.1f} < {sweep_floor:.1f})",
            }

    if session_high > (sweep_ceil + buffer_pts) and prev_close >= sweep_ceil and spot < (sweep_ceil - 4.0):
        if (spot <= ema10 or spot <= avwap) and not conf_bear.get("blocked"):
            return {
                "signal": "BEARISH",
                "engine": "TIER3_SWEEP",
                "size_mult": 0.65,
                "reason": f"BEAR_FAILED_BREAKOUT_SNAPBACK (High={session_high:.1f} > {sweep_ceil:.1f})",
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


def compute_active_mtm(smart: SmartConnect, pos: dict) -> tuple[float, float, float]:
    """
    Computes (gross_unrealized_pnl, est_charges, net_pnl_pct) across primary_leg,
    secondary_leg, and any OTM pyramid_legs using bh.compute_fno_charges.
    """
    lotsize = int(pos.get("lotsize", 75))
    gross_pnl = 0.0
    total_charges = 0.0

    legs_to_eval = []
    if pos.get("primary_leg") and int(pos["primary_leg"].get("lots", 0)) > 0:
        legs_to_eval.append(pos["primary_leg"])
    if pos.get("secondary_leg") and int(pos["secondary_leg"].get("lots", 0)) > 0:
        legs_to_eval.append(pos["secondary_leg"])
    for p_leg in pos.get("pyramid_legs", []):
        if int(p_leg.get("lots", 0)) > 0:
            legs_to_eval.append(p_leg)

    for leg in legs_to_eval:
        qty = int(leg["lots"]) * lotsize
        entry_px = float(leg["entry_ltp"])
        cur_px = fetch_option_ltp(smart, leg["symbol"], leg["token"], fallback=float(leg.get("last_ltp", entry_px)))
        leg["last_ltp"] = cur_px

        is_short = leg.get("side") == "SELL"
        if is_short:
            gross_pnl += (entry_px - cur_px) * qty
            total_charges += bh.compute_fno_charges(cur_px, entry_px, qty, is_short=True)
        else:
            gross_pnl += (cur_px - entry_px) * qty
            total_charges += bh.compute_fno_charges(entry_px, cur_px, qty, is_short=False)

    net_pnl = gross_pnl - total_charges
    risk_basis = max(float(pos.get("risk_budget_inr", 1.0)), float(pos.get("capital_deployed", 1.0)) * 0.25, 1000.0)
    net_pnl_pct = (net_pnl / risk_basis) * 100.0
    return round(gross_pnl, 2), round(total_charges, 2), round(net_pnl_pct, 2)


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
      - Stage 1 (+18% gain): Adds otm2 convex accelerator (+200 pts OTM)
      - Stage 2 (+45% gain): Adds otm3 deep-convexity runner (+300 pts OTM)
    """
    direction = pos["direction"]
    cands = bh.fetch_nifty_option_chain_candidates(scrip_df, spot, direction, bh.now_ist())
    target_key = "otm2" if stage == 1 else "otm3"
    cand = cands.get(target_key) or cands.get("otm1")
    if not cand:
        log_info(f"Pyramid Stage {stage} skipped: no OTM candidate found.")
        return False

    ltp = fetch_option_ltp(smart, cand["symbol"], cand["token"], fallback=0.0)
    if ltp < 6.0:
        return False

    lotsize = int(cand.get("lotsize", 75))
    cur_cap = float(state.get("current_capital", 94800.0))
    deployed = float(pos.get("capital_deployed", 0.0))
    free_cap = max(0.0, cur_cap - deployed)

    addon_cost = ltp * lotsize
    if addon_cost > free_cap or addon_cost > cur_cap * 0.18:
        log_info(f"Pyramid Stage {stage} skipped: addon cost Rs {addon_cost:.2f} exceeds free capital.")
        return False

    pos.setdefault("pyramid_legs", []).append(
        {
            **cand,
            "side": "BUY",
            "lots": 1,
            "entry_ltp": ltp,
            "last_ltp": ltp,
            "tag": f"PYRAMID_S{stage}",
        }
    )
    pos["capital_deployed"] = round(deployed + addon_cost, 2)
    pos["pyramid_stage"] = stage
    log_info(f"PYRAMID STAGE {stage}: +1 Lot {cand['symbol']} @ Rs {ltp:.2f} (Deployed Rs {pos['capital_deployed']:.2f})")
    return True
def open_convex_position(
    smart: SmartConnect,
    scrip_df: pd.DataFrame,
    ctx: dict,
    signal_info: dict,
    vix_ltp: float,
    state: dict,
) -> bool:
    alloc = bh.compute_dynamic_kelly_alloc(state)
    if alloc.get("circuit_breaker"):
        log_info("Entry blocked by dynamic Kelly circuit breaker / cooldown.")
        return False

    direction = signal_info["signal"]
    engine = signal_info["engine"]
    size_mult = float(signal_info["size_mult"])
    spot = ctx["spot"]

    cur_cap = float(state.get("current_capital", 94800.0))
    deployable_cap = round(cur_cap * float(alloc["alloc_frac"]) * size_mult, 2)
    risk_budget_inr = round(cur_cap * float(alloc["risk_budget_pct"]) * size_mult, 2)

    cands = bh.fetch_nifty_option_chain_candidates(scrip_df, spot, direction, bh.now_ist())
    if not cands:
        log_info("Entry skipped: Option chain candidates empty.")
        return False

    comp_ratio = float(ctx.get("levels", {}).get("compression_ratio", 1.0))
    regime_mode = "PHASED_BACKSPREAD" if (engine == "TIER1_SYNC" and comp_ratio <= 0.85 and vix_ltp <= 15.5) else "TREND_ACCEL"

    structure = bh.select_optimal_gamma_theta_structure(
        smart_api=smart,
        candidates=cands,
        spot=spot,
        vix=vix_ltp,
        direction=direction,
        deployable_capital=deployable_cap,
        risk_budget_inr=risk_budget_inr,
        regime_mode=regime_mode,
    )
    if not structure:
        log_info(f"Entry skipped: No capital-fit structure for deployable Rs {deployable_cap:.2f}.")
        return False

    p_leg = structure["primary_leg"]
    s_leg = structure["secondary_leg"]
    p_leg["last_ltp"] = p_leg["entry_ltp"]
    s_leg["last_ltp"] = s_leg["entry_ltp"]

    state["active_position"] = {
        **structure,
        "engine": engine,
        "trigger_reason": signal_info["reason"],
        "risk_budget_inr": risk_budget_inr,
        "pyramid_stage": 0,
        "pyramid_legs": [],
        "peak_pnl_pct": 0.0,
        "stop_floor_pct": -28.0,
        "entry_time": bh.now_ist().strftime("%H:%M:%S"),
    }
    state["trades_today"] = int(state.get("trades_today", 0)) + 1

    msg = (
        f"⚡ NEW ENTRY [{VERSION}]\n"
        f"Engine: {engine} ({int(size_mult * 100)}% Kelly)\n"
        f"Structure: {structure['structure_type']} ({direction})\n"
        f"Primary: {p_leg['side']} {p_leg['lots']}L {p_leg['symbol']} @ Rs {p_leg['entry_ltp']:.2f}\n"
        f"Secondary: {s_leg['side']} {s_leg['lots']}L {s_leg['symbol']} @ Rs {s_leg['entry_ltp']:.2f}\n"
        f"Deployed: Rs {structure['capital_deployed']:,.2f} | Risk Budget: Rs {risk_budget_inr:,.2f}"
    )
    bh.send_telegram_alert(msg)
    log_info(f"Opened {engine} {direction} | {structure['structure_type']} | Deployed Rs {structure['capital_deployed']:.2f}")
    return True


def manage_active_position(
    smart: SmartConnect,
    scrip_df: pd.DataFrame,
    state: dict,
    ctx: dict,
) -> bool:
    """
    Manages active position:
      - Stage 1 OTM Pyramid at +18% net PnL (locks +2% breakeven floor)
      - Stage 2 OTM Pyramid at +45% net PnL (locks +22% profit floor)
      - Ratcheting trailing stop & 03:15 PM IST hard EOD square-off
    """
    pos = state.get("active_position")
    if not pos:
        return False

    now_dt = bh.now_ist()
    now_t = now_dt.time()
    spot = ctx.get("spot", 0.0)

    gross_pnl, est_charges, net_pnl_pct = compute_active_mtm(smart, pos)
    net_pnl_inr = round(gross_pnl - est_charges, 2)
    peak_pct = max(float(pos.get("peak_pnl_pct", 0.0)), net_pnl_pct)
    pos["peak_pnl_pct"] = peak_pct

    # Aggressive OTM Pyramiding (+18% Stage 1, +45% Stage 2)
    stage = int(pos.get("pyramid_stage", 0))
    if stage == 0 and net_pnl_pct >= 18.0 and now_t < dt_time(14, 45) and spot > 0:
        if execute_otm_pyramid_addon(smart, scrip_df, pos, spot, stage=1, state=state):
            pos["stop_floor_pct"] = 2.0
            bh.send_telegram_alert(
                f"🚀 PYRAMID STAGE 1 (+{net_pnl_pct:.1f}%)\n"
                f"Engine: {pos['engine']} | Breakeven Floor Locked (+2.0%)"
            )
    elif stage == 1 and net_pnl_pct >= 45.0 and now_t < dt_time(14, 50) and spot > 0:
        if execute_otm_pyramid_addon(smart, scrip_df, pos, spot, stage=2, state=state):
            pos["stop_floor_pct"] = 22.0
            bh.send_telegram_alert(
                f"🔥 PYRAMID STAGE 2 (+{net_pnl_pct:.1f}%)\n"
                f"Engine: {pos['engine']} | Profit Floor Locked (+22.0%)"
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
    elif net_pnl_pct <= stop_floor:
        exit_reason = f"TRAILING_STOP_HIT ({net_pnl_pct:.1f}% <= {stop_floor:.1f}%)"

    if not exit_reason:
        return False

    # Settle Net PnL into Reconciled Ledger
    init_cap = float(state.get("initial_capital", 100000.0))
    prev_cap = float(state.get("current_capital", 94800.0))
    new_cap = round(prev_cap + net_pnl_inr, 2)
    peak_cap = max(float(state.get("peak_capital", init_cap)), new_cap)
    dd_pct = round(((peak_cap - new_cap) / peak_cap) * 100.0, 2) if peak_cap > 0 else 0.0

    state["current_capital"] = new_cap
    state["peak_capital"] = peak_cap
    state["max_drawdown_pct"] = max(float(state.get("max_drawdown_pct", 5.20)), dd_pct)
    state["daily_pnl_inr"] = round(float(state.get("daily_pnl_inr", 0.0)) + net_pnl_inr, 2)

    if net_pnl_inr < 0:
        state["loss_streak"] = int(state.get("loss_streak", 0)) + 1
    else:
        state["loss_streak"] = 0

    state.setdefault("trade_history", []).append(
        {
            "date": now_dt.strftime("%Y-%m-%d"),
            "engine": pos["engine"],
            "direction": pos["direction"],
            "structure": pos["structure_type"],
            "pyramid_stage": int(pos.get("pyramid_stage", 0)),
            "gross_pnl": gross_pnl,
            "charges": est_charges,
            "net_pnl": net_pnl_inr,
            "net_pnl_pct": net_pnl_pct,
            "exit_reason": exit_reason,
            "exit_time": now_dt.strftime("%H:%M:%S"),
        }
    )
    state["active_position"] = None

    emoji = "✅" if net_pnl_inr >= 0 else "🛑"
    bh.send_telegram_alert(
        f"{emoji} POSITION CLOSED [{VERSION}]\n"
        f"Engine: {pos['engine']} ({pos['direction']})\n"
        f"Reason: {exit_reason}\n"
        f"Gross: Rs {gross_pnl:+,.2f} | Charges: Rs {est_charges:,.2f}\n"
        f"Net PnL: Rs {net_pnl_inr:+,.2f} ({net_pnl_pct:+.1f}%)\n"
        f"Equity: Rs {new_cap:,.2f} | Max DD: {state['max_drawdown_pct']:.2f}%"
    )
    log_info(f"Closed {pos['engine']} | Net PnL Rs {net_pnl_inr:+.2f} | {exit_reason}")
    return True


def run_post_market_reports(state: dict) -> None:
    """
    03:40 PM IST SEBI CAS Daily Scorecard + Friday Gemini Quant Audit.
    """
    now_dt = bh.now_ist()
    today_str = now_dt.strftime("%Y-%m-%d")

    if now_dt.time() >= CAS_SCORECARD_TIME and state.get("last_cas_date") != today_str:
        init_cap = float(state.get("initial_capital", 100000.0))
        cur_cap = float(state.get("current_capital", 94800.0))
        daily_pnl = float(state.get("daily_pnl_inr", 0.0))
        daily_ret_pct = round((daily_pnl / max(cur_cap - daily_pnl, 1.0)) * 100.0, 3)

        daily_rets = state.setdefault("daily_returns", [-5.20, 0.0, 0.0, 0.0])
        daily_rets.append(daily_ret_pct)
        stats = bh.compute_sharpe_tstat(daily_rets)
        net_ret_pct = ((cur_cap - init_cap) / init_cap) * 100.0

        cas_msg = (
            f"📊 SEBI CAS DAILY SCORECARD ({today_str})\n"
            f"System: {VERSION} (Day {state.get('forward_test_day', 5)}/{state.get('total_forward_test_days', 180)})\n"
            f"Today Net PnL: Rs {daily_pnl:+,.2f} ({daily_ret_pct:+.2f}%)\n"
            f"Net Equity: Rs {cur_cap:,.2f} ({net_ret_pct:+.2f}%)\n"
            f"Max DD: {state.get('max_drawdown_pct', 5.20):.2f}% | Loss Streak: {state.get('loss_streak', 0)}\n"
            f"Ann. Sharpe: {stats['sharpe']} | t-stat: {stats['t_stat']}"
        )
        bh.send_telegram_alert(cas_msg)
        state["last_cas_date"] = today_str
        log_info("03:40 PM IST SEBI CAS Daily Scorecard dispatched.")

        # Friday Weekly Gemini Quant Audit (weekday() == 4)
        if now_dt.weekday() == 4 and state.get("last_weekly_audit_date") != today_str:
            recent_trades = state.get("trade_history", [])[-10:]
            payload = (
                f"Version: {VERSION}\n"
                f"Initial Capital: Rs {init_cap:,.2f} | Current Capital: Rs {cur_cap:,.2f}\n"
                f"Max Drawdown: {state.get('max_drawdown_pct', 5.20):.2f}% | Loss Streak: {state.get('loss_streak', 0)}\n"
                f"Sharpe Stats: {stats}\n"
                f"Recent Trades: {recent_trades}"
            )
            audit_text = bh.generate_gemini_audit(payload)
            bh.send_telegram_alert(f"🧠 FRIDAY GEMINI QUANT AUDIT\n{audit_text}")
            state["last_weekly_audit_date"] = today_str
            log_info("Friday Gemini Quant Audit dispatched.")


def run_agent() -> None:
    start_ts = time.monotonic()
    last_telemetry_ts = 0.0

    state = bh.load_state()
    now_dt = bh.now_ist()
    today_str = now_dt.strftime("%Y-%m-%d")

    if state.get("session_date") != today_str:
        state["session_date"] = today_str
        state["trades_today"] = 0
        state["daily_pnl_inr"] = 0.0
        state["halted_today"] = False
        if int(state.get("cooldown_sessions_left", 0)) > 0:
            state["cooldown_sessions_left"] = max(0, int(state["cooldown_sessions_left"]) - 1)
        bh.save_state(state)
    if now_dt.weekday() >= 5:
        log_info("Weekend detected. Skipping live session.")
        return

    # Pre-login post-market gate (> 15:30 IST): dispatches CAS Scorecard & Friday Audit immediately
    if now_dt.time() > MARKET_CLOSE_TIME:
        run_post_market_reports(state)
        bh.save_state(state)
        log_info("Post-market window (> 15:30 IST). Cron worker exiting cleanly.")
        return

    smart = init_smartapi()
    scrip_df = bh.fetch_scripmaster_df()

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
            bh.save_state(state)
            log_info("Post-market window (> 15:30 IST). Cron worker exiting cleanly.")
            break

        try:
            df_daily = fetch_candles(smart, "NSE", NIFTY_TOKEN, "ONE_DAY", days_back=75)
            df_nifty = fetch_candles(smart, "NSE", NIFTY_TOKEN, "FIVE_MINUTE", days_back=4)
            df_bnf = fetch_candles(smart, "NSE", BANKNIFTY_TOKEN, "FIVE_MINUTE", days_back=2)
            vix_ltp = fetch_spot_ltp(smart, "NSE", "INDIA VIX", INDIAVIX_TOKEN, fallback=14.0)
            ctx = build_session_context(df_daily, df_nifty, df_bnf)

            if state.get("active_position"):
                manage_active_position(smart, scrip_df, state, ctx)
                bh.save_state(state)
            else:
                eval_res = evaluate_three_engine_entries(ctx, state)
                if eval_res.get("signal"):
                    if open_convex_position(smart, scrip_df, ctx, eval_res, vix_ltp, state):
                        bh.save_state(state)
                else:
                    if (time.monotonic() - last_telemetry_ts) >= SKIP_TELEMETRY_SEC:
                        log_info(f"SKIP_TELEMETRY | {eval_res.get('reason')} | VIX={vix_ltp:.2f}")
                        last_telemetry_ts = time.monotonic()

        except Exception as tick_err:
            log_info(f"Tick warning: {tick_err}\n{traceback.format_exc()}")

        time.sleep(TICK_INTERVAL_SEC)

    bh.save_state(state)
    log_info(f"480.0s cron cycle completed cleanly. Capital=Rs {state['current_capital']:,.2f}")


if __name__ == "__main__":
    run_agent()

