import os
import json
import time
import math
import traceback
from datetime import datetime, timedelta, timezone

import numpy as np
import pandas as pd
import requests

from bot_helpers import (
    init_smartapi_session,
    fetch_index_candles,
    fetch_india_vix,
    compute_intraday_features,
    fetch_nifty_option_chain_candidates,
    fetch_option_ltp,
    compute_fno_charges,
    send_telegram_alert,
    run_gemini_strategy_audit,
)

# ==============================================================================
# v9.0-HYPER-CONVEXITY CONFIGURATION
# ==============================================================================
STRATEGY_VERSION = "v9.0-Hyper-Convexity"
STATE_FILE = "state.json"
IST = timezone(timedelta(hours=5, minutes=30))

INITIAL_CAPITAL = 100000.0
MAX_DEPLOYMENT_CAP = 5000000.0  # ₹50 Lakh liquidity ceiling
DEFAULT_LOT_SIZE = 65           # Active NSE Nifty 50 lot size

# Risk & Sizing Parameters
BASE_RISK_PCT = 0.045           # 4.5% baseline risk per trade
MIN_RISK_PCT = 0.035            # 3.5% defensive floor
MAX_RISK_PCT = 0.065            # 6.5% peak momentum cap
MAX_DAILY_TRADES = 3
MAX_DAILY_LOSS_PCT = 0.06       # 6.0% daily circuit breaker

TIER_RISK_MULTIPLIERS = {
    "TIER1_CONFLUENCE": 1.00,   # Nifty + BankNifty aligned breakout
    "TIER2_SOLO": 0.75,         # Decoupled Nifty breakout (AVWAP + POC + EMA10)
    "TIER3_SWEEP": 0.60,        # Failed IB / VAL breakdown snapback
}

# Convexity Pyramiding & Stop Parameters
PYRAMID_STAGE1_GAIN = 0.18      # +18% option gain -> add 50% lots, SL to +2%
PYRAMID_STAGE1_MULT = 0.50
PYRAMID_STAGE2_GAIN = 0.45      # +45% option gain -> add 35% lots, SL to +22%
PYRAMID_STAGE2_MULT = 0.35

INITIAL_SL_PCT = 0.22           # -22% hard option stop-loss
ATR_TRAIL_NORMAL = 1.60         # 1.6x 15m ATR equivalent when VIX <= 17
ATR_TRAIL_HIGH_VIX = 2.10       # 2.1x 15m ATR equivalent when VIX > 17
HIGH_VIX_THRESHOLD = 17.0


# ==============================================================================
# TIME & STATE MANAGEMENT
# ==============================================================================
def now_ist() -> datetime:
    return datetime.now(IST)


def load_state() -> dict:
    default_state = {
        "strategy_version": STRATEGY_VERSION,
        "start_date": now_ist().strftime("%Y-%m-%d"),
        "day_number": 1,
        "capital": INITIAL_CAPITAL,
        "peak_capital": INITIAL_CAPITAL,
        "daily_start_capital": INITIAL_CAPITAL,
        "last_trade_date": "",
        "trades_today": 0,
        "active_position": None,
        "trade_history": [],
        "daily_scorecards": [],
        "adaptive_buffer_pts": 8.0,
        "last_cas_date": "",
        "last_audit_date": "",
    }
    if not os.path.exists(STATE_FILE):
        return default_state

    with open(STATE_FILE, "r", encoding="utf-8") as f:
        state = json.load(f)

    for k, v in default_state.items():
        if k not in state:
            state[k] = v
    state["strategy_version"] = STRATEGY_VERSION

    # Ensure backward compatibility on any open position
    pos = state.get("active_position")
    if isinstance(pos, dict):
        pos.setdefault("entry_tier", "TIER1_CONFLUENCE")
        pos.setdefault("pyramid_stage", 0)
        pos.setdefault("initial_lots", pos.get("lots", 1))
        pos.setdefault("peak_pnl_pct", 0.0)

    return state


def save_state(state: dict) -> None:
    with open(STATE_FILE, "w", encoding="utf-8") as f:
        json.dump(state, f, indent=2)
# ==============================================================================
# v9.0 3-ENGINE SIGNAL ARCHITECTURE
# ==============================================================================
def evaluate_hyper_convexity_entry(
    nifty_feats: dict,
    bnf_feats: dict,
    vix_val: float,
    adaptive_buffer: float,
) -> dict | None:
    """
    Evaluates intraday price structure across three tiers:
      1. TIER1_CONFLUENCE: Nifty + BankNifty aligned structural breakout
      2. TIER2_SOLO: Decoupled Nifty breakout above AVWAP + POC + EMA10 (ADX > 21)
      3. TIER3_SWEEP: Failed IB / VAL liquidity sweep snapback
    Returns signal dict or None.
    """
    if not nifty_feats or not bnf_feats:
        return None

    spot = nifty_feats.get("close", 0.0)
    ema10 = nifty_feats.get("ema10", 0.0)
    ema21 = nifty_feats.get("ema21", 0.0)
    avwap = nifty_feats.get("avwap", 0.0)
    poc = nifty_feats.get("poc", 0.0)
    vah = nifty_feats.get("vah", 0.0)
    val = nifty_feats.get("val", 0.0)
    ib_high = nifty_feats.get("ib_high", 0.0)
    ib_low = nifty_feats.get("ib_low", 0.0)
    prev_low = nifty_feats.get("prev_low", 0.0)
    prev_high = nifty_feats.get("prev_high", 0.0)
    adx = nifty_feats.get("adx", 0.0)
    rsi = nifty_feats.get("rsi", 50.0)
    atr = nifty_feats.get("atr", 35.0)
    vol_ratio = nifty_feats.get("vol_ratio", 1.0)

    bnf_spot = bnf_feats.get("close", 0.0)
    bnf_ema10 = bnf_feats.get("ema10", 0.0)
    bnf_avwap = bnf_feats.get("avwap", 0.0)

    # Volatility sanity filter (avoid extreme illiquid spikes)
    if vix_val > 28.0 or spot <= 0:
        return None

    nifty_bull_stack = (spot > avwap + adaptive_buffer) and (spot > ema10 > ema21)
    nifty_bear_stack = (spot < avwap - adaptive_buffer) and (spot < ema10 < ema21)

    bnf_bull_aligned = (bnf_spot > bnf_avwap) and (bnf_spot > bnf_ema10)
    bnf_bear_aligned = (bnf_spot < bnf_avwap) and (bnf_spot < bnf_ema10)

    # --------------------------------------------------------------------------
    # ENGINE 1: TIER1_CONFLUENCE (Full 1.00x risk)
    # --------------------------------------------------------------------------
    if nifty_bull_stack and bnf_bull_aligned and spot > max(ib_high, vah) and 54 <= rsi <= 76:
        return {
            "direction": "CE",
            "tier": "TIER1_CONFLUENCE",
            "reason": f"Nifty+BNF Bull Breakout > IBH/VAH ({spot:.1f} > {max(ib_high, vah):.1f}, ADX {adx:.1f})",
            "atr": atr,
        }

    if nifty_bear_stack and bnf_bear_aligned and spot < min(ib_low, val) and 24 <= rsi <= 46:
        return {
            "direction": "PE",
            "tier": "TIER1_CONFLUENCE",
            "reason": f"Nifty+BNF Bear Breakdown < IBL/VAL ({spot:.1f} < {min(ib_low, val):.1f}, ADX {adx:.1f})",
            "atr": atr,
        }

    # --------------------------------------------------------------------------
    # ENGINE 2: TIER2_SOLO (Decoupled Nifty Momentum — 0.75x risk)
    # --------------------------------------------------------------------------
    if (
        nifty_bull_stack
        and spot > poc + adaptive_buffer
        and adx >= 21.0
        and vol_ratio >= 1.15
        and 56 <= rsi <= 78
    ):
        return {
            "direction": "CE",
            "tier": "TIER2_SOLO",
            "reason": f"Solo Nifty Bull Momentum > AVWAP+POC+EMA10 (ADX {adx:.1f}, Vol {vol_ratio:.2f}x)",
            "atr": atr,
        }

    if (
        nifty_bear_stack
        and spot < poc - adaptive_buffer
        and adx >= 21.0
        and vol_ratio >= 1.15
        and 22 <= rsi <= 44
    ):
        return {
            "direction": "PE",
            "tier": "TIER2_SOLO",
            "reason": f"Solo Nifty Bear Momentum < AVWAP+POC+EMA10 (ADX {adx:.1f}, Vol {vol_ratio:.2f}x)",
            "atr": atr,
        }

    # --------------------------------------------------------------------------
    # ENGINE 3: TIER3_SWEEP (Failed Breakdown / Breakout Snapback — 0.60x risk)
    # --------------------------------------------------------------------------
    sweep_bull = (
        prev_low < min(ib_low, val)
        and spot > max(ib_low, val) + (adaptive_buffer * 0.5)
        and spot > ema10
        and rsi >= 48
    )
    if sweep_bull:
        return {
            "direction": "CE",
            "tier": "TIER3_SWEEP",
            "reason": f"Bullish Liquidity Sweep Reclaim above IBL/VAL ({spot:.1f})",
            "atr": atr,
        }

    sweep_bear = (
        prev_high > max(ib_high, vah)
        and spot < min(ib_high, vah) - (adaptive_buffer * 0.5)
        and spot < ema10
        and rsi <= 52
    )
    if sweep_bear:
        return {
            "direction": "PE",
            "tier": "TIER3_SWEEP",
            "reason": f"Bearish Liquidity Sweep Rejection below IBH/VAH ({spot:.1f})",
            "atr": atr,
        }

    return None


# ==============================================================================
# DYNAMIC KELLY POSITION SIZING (65 LOT SIZE & ₹50L CAP)
# ==============================================================================
def compute_position_lots(
    capital: float,
    peak_capital: float,
    option_ltp: float,
    lot_size: int,
    tier: str,
) -> tuple[int, float]:
    """
    Computes integer option lots using equity-curve momentum risk scaling
    capped at MAX_DEPLOYMENT_CAP (₹50,00,000) and NSE lot size (65).
    """
    if option_ltp <= 5.0 or capital <= 5000.0:
        return 0, 0.0

    effective_lot = lot_size if lot_size > 0 else DEFAULT_LOT_SIZE
    deployable_cap = min(capital, MAX_DEPLOYMENT_CAP)

    # Scale risk between 3.5% (in drawdown) and 6.5% (at new equity highs)
    dd_ratio = max(0.0, (peak_capital - capital) / max(peak_capital, 1.0))
    if dd_ratio > 0.08:
        base_risk = MIN_RISK_PCT
    elif capital >= peak_capital * 0.995 and capital > INITIAL_CAPITAL * 1.15:
        base_risk = MAX_RISK_PCT
    else:
        base_risk = BASE_RISK_PCT

    tier_mult = TIER_RISK_MULTIPLIERS.get(tier, 0.75)
    target_risk_rupees = deployable_cap * base_risk * tier_mult

    # Risk per lot = option_ltp * effective_lot * INITIAL_SL_PCT
    risk_per_lot = option_ltp * effective_lot * INITIAL_SL_PCT
    raw_lots = int(math.floor(target_risk_rupees / max(risk_per_lot, 1.0)))

    # Hard notional cap so total premium deployed never exceeds 35% of deployable capital
    max_affordable_lots = int(math.floor((deployable_cap * 0.35) / (option_ltp * effective_lot)))
    final_lots = max(1, min(raw_lots, max_affordable_lots))

    # Ensure at least 1 lot is affordable within 50% of current capital
    if (option_ltp * effective_lot) > (capital * 0.50):
        return 0, 0.0

    return final_lots, round(base_risk * tier_mult * 100, 2)
# ==============================================================================
# PAPER EXECUTION, TWO-STAGE CONVEXITY PYRAMIDING & VIX-ADAPTIVE EXITS
# ==============================================================================
def open_paper_trade(
    state: dict,
    signal: dict,
    candidate: dict,
    option_ltp: float,
    spot: float,
    vix_val: float,
) -> dict:
    """Opens a read-only paper option trade with NSE 65-lot sizing and real charges."""
    lot_size = int(candidate.get("lotsize", DEFAULT_LOT_SIZE))
    lots, effective_risk_pct = compute_position_lots(
        capital=state["capital"],
        peak_capital=state["peak_capital"],
        option_ltp=option_ltp,
        lot_size=lot_size,
        tier=signal["tier"],
    )
    if lots <= 0:
        return state

    qty = lots * lot_size
    # Realistic 0.35% entry slippage simulation
    fill_price = round(option_ltp * 1.0035, 2)
    entry_charges = compute_fno_charges(buy_val=fill_price * qty, sell_val=0.0, qty=qty)

    sl_price = round(fill_price * (1.0 - INITIAL_SL_PCT), 2)
    position = {
        "symbol": candidate["symbol"],
        "token": candidate["token"],
        "strike": candidate["strike"],
        "option_type": signal["direction"],
        "entry_tier": signal["tier"],
        "reason": signal["reason"],
        "entry_time": now_ist().strftime("%H:%M:%S"),
        "entry_spot": round(spot, 2),
        "entry_vix": round(vix_val, 2),
        "entry_atr": round(signal.get("atr", 35.0), 2),
        "lot_size": lot_size,
        "initial_lots": lots,
        "lots": lots,
        "qty": qty,
        "avg_entry_price": fill_price,
        "sl_price": sl_price,
        "peak_price": fill_price,
        "peak_pnl_pct": 0.0,
        "pyramid_stage": 0,
        "charges_paid": round(entry_charges, 2),
    }

    state["active_position"] = position
    state["trades_today"] += 1

    msg = (
        f"🚀 *ENTRY [{STRATEGY_VERSION}]*\n"
        f"• *Tier:* `{signal['tier']}` (Risk `{effective_risk_pct}%`)\n"
        f"• *Contract:* `{position['symbol']}`\n"
        f"• *Lots/Qty:* `{lots}` lots (`{qty}` qty @ ₹{fill_price})\n"
        f"• *Initial SL:* ₹{sl_price} (`-{int(INITIAL_SL_PCT*100)}%`)\n"
        f"• *Spot / VIX:* `{spot:.1f}` / `{vix_val:.2f}`\n"
        f"• *Trigger:* {signal['reason']}"
    )
    send_telegram_alert(msg)
    return state


def close_paper_trade(
    state: dict,
    exit_ltp: float,
    exit_reason: str,
    spot: float,
) -> dict:
    """Closes active paper position, deducts exit F&O charges, and updates equity."""
    pos = state.get("active_position")
    if not pos:
        return state

    qty = pos["qty"]
    # Realistic 0.35% exit slippage simulation
    exit_fill = round(max(0.05, exit_ltp * 0.9965), 2)
    buy_val = pos["avg_entry_price"] * qty
    sell_val = exit_fill * qty

    total_charges = compute_fno_charges(buy_val=buy_val, sell_val=sell_val, qty=qty)
    gross_pnl = sell_val - buy_val
    net_pnl = round(gross_pnl - total_charges, 2)
    pnl_pct = round(((exit_fill - pos["avg_entry_price"]) / pos["avg_entry_price"]) * 100.0, 2)

    state["capital"] = round(state["capital"] + net_pnl, 2)
    if state["capital"] > state["peak_capital"]:
        state["peak_capital"] = state["capital"]

    trade_record = {
        "date": now_ist().strftime("%Y-%m-%d"),
        "day_number": state["day_number"],
        "symbol": pos["symbol"],
        "option_type": pos["option_type"],
        "entry_tier": pos["entry_tier"],
        "pyramid_stage": pos["pyramid_stage"],
        "entry_time": pos["entry_time"],
        "exit_time": now_ist().strftime("%H:%M:%S"),
        "lots": pos["lots"],
        "qty": qty,
        "avg_entry": pos["avg_entry_price"],
        "exit_price": exit_fill,
        "gross_pnl": round(gross_pnl, 2),
        "charges": round(total_charges, 2),
        "net_pnl": net_pnl,
        "pnl_pct": pnl_pct,
        "exit_reason": exit_reason,
        "capital_after": state["capital"],
    }
    state["trade_history"].append(trade_record)
    state["active_position"] = None

    # Adapt entry buffer slightly based on win/loss to prevent chop overtrading
    if net_pnl < 0:
        state["adaptive_buffer_pts"] = min(14.0, round(state["adaptive_buffer_pts"] + 1.0, 1))
    else:
        state["adaptive_buffer_pts"] = max(6.0, round(state["adaptive_buffer_pts"] - 0.5, 1))

    emoji = "✅" if net_pnl >= 0 else "🛑"
    msg = (
        f"{emoji} *EXIT [{STRATEGY_VERSION}]*\n"
        f"• *Contract:* `{pos['symbol']}` (`{pos['entry_tier']}` | Stage `{pos['pyramid_stage']}`)\n"
        f"• *Entry -> Exit:* ₹{pos['avg_entry_price']} -> ₹{exit_fill} (`{pnl_pct:+.2f}%`)\n"
        f"• *Net P&L:* `₹{net_pnl:+,.2f}` (Charges: ₹{total_charges:.2f})\n"
        f"• *Reason:* {exit_reason}\n"
        f"• *Updated Equity:* `₹{state['capital']:,.2f}`"
    )
    send_telegram_alert(msg)
    return state


def manage_active_position(
    state: dict,
    smart_api,
    spot: float,
    vix_val: float,
    current_atr: float,
    ist_now: datetime,
) -> dict:
    """
    Manages open trade:
      1. EOD 3:15 PM IST forced square-off
      2. Two-stage convexity pyramiding (+18% Stage 1, +45% Stage 2)
      3. VIX-adaptive ATR trailing stop & hard stop-loss check
    """
    pos = state.get("active_position")
    if not pos:
        return state

    live_ltp = fetch_option_ltp(smart_api, pos["symbol"], pos["token"])
    if live_ltp <= 0:
        return state

    # 1. Forced EOD Square-Off at or after 15:15 IST
    if (ist_now.hour == 15 and ist_now.minute >= 15) or ist_now.hour > 15:
        return close_paper_trade(state, live_ltp, "EOD 3:15 PM IST Square-Off", spot)

    # Update peak option price
    if live_ltp > pos["peak_price"]:
        pos["peak_price"] = live_ltp

    gain_from_entry = (live_ltp - pos["avg_entry_price"]) / pos["avg_entry_price"]
    pos["peak_pnl_pct"] = max(pos["peak_pnl_pct"], round(gain_from_entry * 100.0, 2))

    # 2. Two-Stage Convexity Pyramiding (only before 14:45 IST)
    before_pyramid_cutoff = (ist_now.hour < 14) or (ist_now.hour == 14 and ist_now.minute < 45)
    deployable_cap = min(state["capital"], MAX_DEPLOYMENT_CAP)

    if before_pyramid_cutoff and pos["pyramid_stage"] == 0 and gain_from_entry >= PYRAMID_STAGE1_GAIN:
        add_lots = max(1, int(math.floor(pos["initial_lots"] * PYRAMID_STAGE1_MULT)))
        add_cost = live_ltp * add_lots * pos["lot_size"]
        total_notional = (pos["avg_entry_price"] * pos["qty"]) + add_cost

        if total_notional <= deployable_cap * 0.55:
            add_fill = round(live_ltp * 1.0035, 2)
            new_qty = pos["qty"] + (add_lots * pos["lot_size"])
            weighted_avg = ((pos["avg_entry_price"] * pos["qty"]) + (add_fill * add_lots * pos["lot_size"])) / new_qty

            pos["lots"] += add_lots
            pos["qty"] = new_qty
            pos["avg_entry_price"] = round(weighted_avg, 2)
            pos["pyramid_stage"] = 1
            # Lock breakeven +2%
            pos["sl_price"] = max(pos["sl_price"], round(pos["avg_entry_price"] * 1.02, 2))

            send_telegram_alert(
                f"📈 *PYRAMID STAGE 1 (+18%)*\n"
                f"• Added `{add_lots}` lots @ ₹{add_fill} -> Total `{pos['lots']}` lots\n"
                f"• New Avg: ₹{pos['avg_entry_price']} | SL Ratcheted to ₹{pos['sl_price']}"
            )

    elif before_pyramid_cutoff and pos["pyramid_stage"] == 1 and gain_from_entry >= PYRAMID_STAGE2_GAIN:
        add_lots = max(1, int(math.floor(pos["initial_lots"] * PYRAMID_STAGE2_MULT)))
        add_cost = live_ltp * add_lots * pos["lot_size"]
        total_notional = (pos["avg_entry_price"] * pos["qty"]) + add_cost

        if total_notional <= deployable_cap * 0.70:
            add_fill = round(live_ltp * 1.0035, 2)
            new_qty = pos["qty"] + (add_lots * pos["lot_size"])
            weighted_avg = ((pos["avg_entry_price"] * pos["qty"]) + (add_fill * add_lots * pos["lot_size"])) / new_qty

            pos["lots"] += add_lots
            pos["qty"] = new_qty
            pos["avg_entry_price"] = round(weighted_avg, 2)
            pos["pyramid_stage"] = 2
            # Lock +22% minimum profit
            pos["sl_price"] = max(pos["sl_price"], round(pos["avg_entry_price"] * 1.22, 2))

            send_telegram_alert(
                f"🔥 *PYRAMID STAGE 2 (+45%)*\n"
                f"• Added `{add_lots}` lots @ ₹{add_fill} -> Total `{pos['lots']}` lots\n"
                f"• New Avg: ₹{pos['avg_entry_price']} | SL Locked at ₹{pos['sl_price']}"
            )

    # 3. VIX-Adaptive ATR Trailing Stop
    if gain_from_entry >= 0.12:
        atr_mult = ATR_TRAIL_HIGH_VIX if vix_val > HIGH_VIX_THRESHOLD else ATR_TRAIL_NORMAL
        # Translate 15m Nifty ATR (approx 0.52 delta) into option premium trail distance
        option_atr_trail = max(pos["avg_entry_price"] * 0.10, current_atr * 0.52 * atr_mult)
        dynamic_trail_sl = round(pos["peak_price"] - option_atr_trail, 2)
        if dynamic_trail_sl > pos["sl_price"]:
            pos["sl_price"] = dynamic_trail_sl

    # Check Stop-Loss Hit
    if live_ltp <= pos["sl_price"]:
        reason = "Trailing Profit Stop Hit" if pos["sl_price"] >= pos["avg_entry_price"] else "Hard Stop-Loss Hit"
        return close_paper_trade(state, live_ltp, reason, spot)

    state["active_position"] = pos
    return state
# ==============================================================================
# SCORECARD, WEEKLY GEMINI AUDIT & MAIN LOOP
# ==============================================================================
def maybe_send_daily_cas_scorecard(state: dict, ist_now: datetime, spot: float, vix_val: float) -> dict:
    """Sends post-3:40 PM IST SEBI Closing Auction Session (CAS) daily scorecard once per day."""
    today_str = ist_now.strftime("%Y-%m-%d")
    if state.get("last_cas_date") == today_str:
        return state

    is_after_cas = (ist_now.hour == 15 and ist_now.minute >= 40) or ist_now.hour > 15
    if not is_after_cas:
        return state

    day_pnl = round(state["capital"] - state["daily_start_capital"], 2)
    day_ret_pct = round((day_pnl / max(state["daily_start_capital"], 1.0)) * 100.0, 2)
    total_ret_pct = round(((state["capital"] - INITIAL_CAPITAL) / INITIAL_CAPITAL) * 100.0, 2)

    todays_trades = [t for t in state["trade_history"] if t.get("date") == today_str]
    wins = sum(1 for t in todays_trades if t["net_pnl"] > 0)

    tier_counts = {}
    for t in todays_trades:
        tier_name = t.get("entry_tier", "UNKNOWN")
        tier_counts[tier_name] = tier_counts.get(tier_name, 0) + 1

    tier_summary = ", ".join(f"{k}: {v}" for k, v in tier_counts.items()) if tier_counts else "None"

    scorecard_entry = {
        "date": today_str,
        "day_number": state["day_number"],
        "end_capital": state["capital"],
        "day_pnl": day_pnl,
        "day_ret_pct": day_ret_pct,
        "total_ret_pct": total_ret_pct,
        "trades": len(todays_trades),
        "wins": wins,
    }
    state["daily_scorecards"].append(scorecard_entry)
    state["last_cas_date"] = today_str

    msg = (
        f"📊 *SEBI CAS DAILY SCORECARD — Day {state['day_number']}/180*\n"
        f"• *Engine:* `{STRATEGY_VERSION}` (Lot Size: `{DEFAULT_LOT_SIZE}`)\n"
        f"• *Nifty Close / VIX:* `{spot:.1f}` / `{vix_val:.2f}`\n"
        f"• *Today's Trades:* `{len(todays_trades)}` (`{wins}` wins) | Tiers: `{tier_summary}`\n"
        f"• *Today's Net P&L:* `₹{day_pnl:+,.2f}` (`{day_ret_pct:+.2f}%`)\n"
        f"• *Cumulative Equity:* `₹{state['capital']:,.2f}` (`{total_ret_pct:+.2f}%`)\n"
        f"• *180D Target (`+500%`):* `₹6,00,000.00`"
    )
    send_telegram_alert(msg)
    return state


def maybe_run_weekly_gemini_audit(state: dict, ist_now: datetime) -> dict:
    """Runs automated Gemini strategy audit on Fridays at or after 3:45 PM IST."""
    today_str = ist_now.strftime("%Y-%m-%d")
    if ist_now.weekday() != 4:  # 4 = Friday
        return state
    if state.get("last_audit_date") == today_str:
        return state
    if not ((ist_now.hour == 15 and ist_now.minute >= 45) or ist_now.hour > 15):
        return state

    recent_trades = state["trade_history"][-25:]
    recent_days = state["daily_scorecards"][-5:]
    audit_payload = {
        "strategy": STRATEGY_VERSION,
        "day_number": state["day_number"],
        "capital": state["capital"],
        "peak_capital": state["peak_capital"],
        "adaptive_buffer_pts": state["adaptive_buffer_pts"],
        "recent_scorecards": recent_days,
        "recent_trades": recent_trades,
    }
    audit_text = run_gemini_strategy_audit(audit_payload)
    state["last_audit_date"] = today_str

    if audit_text:
        send_telegram_alert(
            f"🧠 *WEEKLY GEMINI STRATEGY AUDIT (Day {state['day_number']}/180)*\n\n{audit_text}"
        )
    return state


def run_bot() -> None:
    ist_now = now_ist()
    today_str = ist_now.strftime("%Y-%m-%d")
    run_mode = os.getenv("RUN_MODE", "SCHEDULED").upper()

    # Weekend guard (unless manually pinged)
    if ist_now.weekday() >= 5 and run_mode != "PING":
        print(f"[{ist_now}] Weekend — skipping silently.")
        return

    state = load_state()

    # Handle manual Telegram connectivity ping
    if run_mode == "PING":
        send_telegram_alert(
            f"🏓 *PING OK — {STRATEGY_VERSION}*\n"
            f"• *Time (IST):* `{ist_now.strftime('%Y-%m-%d %H:%M:%S')}`\n"
            f"• *Day:* `{state['day_number']}/180` | *Equity:* `₹{state['capital']:,.2f}`\n"
            f"• *Lot Size:* `{DEFAULT_LOT_SIZE}` | *Cap:* `₹{MAX_DEPLOYMENT_CAP:,.0f}`"
        )
        save_state(state)
        return

    # New trading day roll-forward
    if state.get("last_trade_date") != today_str:
        if state.get("last_trade_date"):
            state["day_number"] += 1
        state["last_trade_date"] = today_str
        state["daily_start_capital"] = state["capital"]
        state["trades_today"] = 0

    smart_api = init_smartapi_session()
    if not smart_api:
        print("SmartAPI login failed — aborting cycle safely.")
        save_state(state)
        return

    nifty_df = fetch_index_candles(smart_api, "NIFTY", interval="FIFTEEN_MINUTE")
    bnf_df = fetch_index_candles(smart_api, "BANKNIFTY", interval="FIFTEEN_MINUTE")
    if nifty_df is None or nifty_df.empty or bnf_df is None or bnf_df.empty:
        print("Holiday or market data unavailable — exiting cleanly.")
        save_state(state)
        return

    vix_val = fetch_india_vix(smart_api)
    nifty_feats = compute_intraday_features(nifty_df)
    bnf_feats = compute_intraday_features(bnf_df)
    spot = nifty_feats.get("close", 0.0)
    current_atr = nifty_feats.get("atr", 35.0)

    # 1. Manage any open position first
    if state.get("active_position"):
        state = manage_active_position(state, smart_api, spot, vix_val, current_atr, ist_now)

    # 2. Check for new entries between 09:30 IST and 14:40 IST
    in_entry_window = (
        (ist_now.hour == 9 and ist_now.minute >= 30)
        or (10 <= ist_now.hour <= 13)
        or (ist_now.hour == 14 and ist_now.minute <= 40)
    )
    daily_loss_hit = (state["daily_start_capital"] - state["capital"]) >= (
        state["daily_start_capital"] * MAX_DAILY_LOSS_PCT
    )

    if (
        not state.get("active_position")
        and in_entry_window
        and state["trades_today"] < MAX_DAILY_TRADES
        and not daily_loss_hit
    ):
        signal = evaluate_hyper_convexity_entry(
            nifty_feats=nifty_feats,
            bnf_feats=bnf_feats,
            vix_val=vix_val,
            adaptive_buffer=state.get("adaptive_buffer_pts", 8.0),
        )
        if signal:
            candidates = fetch_nifty_option_chain_candidates(
                smart_api=smart_api,
                spot_price=spot,
                option_type=signal["direction"],
            )
            if candidates:
                best_opt = candidates[0]
                opt_ltp = fetch_option_ltp(smart_api, best_opt["symbol"], best_opt["token"])
                if opt_ltp > 5.0:
                    state = open_paper_trade(state, signal, best_opt, opt_ltp, spot, vix_val)

    # 3. Post-Market SEBI CAS Daily Scorecard & Friday Gemini Audit
    state = maybe_send_daily_cas_scorecard(state, ist_now, spot, vix_val)
    state = maybe_run_weekly_gemini_audit(state, ist_now)

    save_state(state)


if __name__ == "__main__":
    try:
        run_bot()
    except Exception as exc:
        err_trace = traceback.format_exc()
        print(err_trace)
        send_telegram_alert(f"⚠️ *BOT RUNTIME ERROR [{STRATEGY_VERSION}]*\n`{exc}`")
        raise

