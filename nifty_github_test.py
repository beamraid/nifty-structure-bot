import os
import traceback
from datetime import timedelta
import pandas as pd
import pyotp
from SmartApi import SmartConnect

from bot_helpers import (
    now_ist,
    send_telegram_alert,
    load_state,
    save_state,
    compute_fno_charges,
    compute_dynamic_kelly_alloc,
    compute_institutional_levels,
    fetch_scripmaster_df,
    fetch_nifty_option_chain_candidates,
    select_optimal_gamma_theta_structure,
    check_institutional_confluence,
    compute_sharpe_tstat,
    generate_gemini_audit,
)

# ==============================================================================
# v9.0-HYPER-CONVEXITY LIVE ENGINE CONSTANTS
# ==============================================================================
STRATEGY_VERSION = "v9.0-Hyper-Convexity"
MAX_DEPLOYMENT_CAP = 5000000.0
DEFAULT_LOT_SIZE = 65

NIFTY_TOKEN = "99926000"
BANKNIFTY_TOKEN = "99926009"
INDIA_VIX_TOKEN = "99926017"

TIER_RISK_MULTIPLIERS = {
    "TIER1_CONFLUENCE": 1.00,
    "TIER2_SOLO": 0.75,
    "TIER3_SWEEP": 0.60,
}

# ==============================================================================
# ANGEL ONE SMARTAPI SESSION & MARKET DATA
# ==============================================================================
def connect_smartapi() -> SmartConnect | None:
    api_key = os.getenv("ANGEL_API_KEY", "").strip()
    client_code = os.getenv("ANGEL_CLIENT_CODE", "").strip()
    mpin = os.getenv("ANGEL_MPIN", "").strip()
    totp_secret = os.getenv("ANGEL_TOTP_SECRET", "").strip()

    if not all([api_key, client_code, mpin, totp_secret]):
        print("[SMARTAPI] Missing credentials in environment.")
        return None

    try:
        obj = SmartConnect(api_key=api_key)
        totp = pyotp.TOTP(totp_secret).now()
        session = obj.generateSession(client_code, mpin, totp)
        if not session or not session.get("status"):
            print(f"[SMARTAPI] Login rejected: {session}")
            return None
        return obj
    except Exception as e:
        print(f"[SMARTAPI_ERR] {e}")
        return None

def fetch_candles(smart_api: SmartConnect, token: str, interval: str, days_back: int) -> pd.DataFrame:
    ist_now = now_ist()
    from_dt = (ist_now - timedelta(days=days_back)).strftime("%Y-%m-%d 09:15")
    to_dt = ist_now.strftime("%Y-%m-%d %H:%M")
    params = {
        "exchange": "NSE",
        "symboltoken": token,
        "interval": interval,
        "fromdate": from_dt,
        "todate": to_dt,
    }
    try:
        resp = smart_api.getCandleData(params)
        if not resp or not resp.get("status") or not resp.get("data"):
            return pd.DataFrame()
        cols = ["timestamp", "open", "high", "low", "close", "volume"]
        df = pd.DataFrame(resp["data"], columns=cols)
        for c in ("open", "high", "low", "close", "volume"):
            df[c] = pd.to_numeric(df[c], errors="coerce")
        return df.dropna(subset=["close"]).reset_index(drop=True)
    except Exception as e:
        print(f"[CANDLE_ERR] token={token} interval={interval} err={e}")
        return pd.DataFrame()

def fetch_india_vix(smart_api: SmartConnect) -> float:
    try:
        resp = smart_api.getMarketData("LTP", {"NSE": [INDIA_VIX_TOKEN]})
        fetched = resp.get("data", {}).get("fetched", []) if resp else []
        if fetched:
            return float(fetched[0]["ltp"])
    except Exception as e:
        print(f"[VIX_ERR] {e}")
    return 14.5
# ==============================================================================
# v9.0 3-ENGINE SIGNAL DETECTOR (TIER 1 CONFLUENCE / TIER 2 SOLO / TIER 3 SWEEP)
# ==============================================================================
def evaluate_v9_entry_signal(
    nifty_15m: pd.DataFrame,
    bnf_15m: pd.DataFrame,
    levels: dict,
    vix: float,
) -> dict | None:
    if len(nifty_15m) < 15 or len(bnf_15m) < 15 or vix > 28.0:
        return None

    n_close = float(nifty_15m["close"].iloc[-1])
    n_prev_low = float(nifty_15m["low"].iloc[-2])
    n_prev_high = float(nifty_15m["high"].iloc[-2])
    n_ema10 = float(nifty_15m["close"].ewm(span=10, adjust=False).mean().iloc[-1])
    n_ema21 = float(nifty_15m["close"].ewm(span=21, adjust=False).mean().iloc[-1])

    b_close = float(bnf_15m["close"].iloc[-1])
    b_ema10 = float(bnf_15m["close"].ewm(span=10, adjust=False).mean().iloc[-1])

    # Intraday Initial Balance (first 4 x 15m bars of today)
    today_str = now_ist().strftime("%Y-%m-%d")
    today_bars = nifty_15m[nifty_15m["timestamp"].astype(str).str.startswith(today_str)]
    ib_bars = today_bars.head(4) if len(today_bars) >= 4 else nifty_15m.tail(4)
    ib_high = float(ib_bars["high"].max())
    ib_low = float(ib_bars["low"].min())

    avwap = float(levels.get("avwap", n_close))
    poc = float(levels.get("poc", n_close))
    vah = float(levels.get("vah", ib_high))
    val = float(levels.get("val", ib_low))

    bull_conf = check_institutional_confluence(n_close, "BULLISH", levels)
    bear_conf = check_institutional_confluence(n_close, "BEARISH", levels)

    # TIER 1: Nifty + BankNifty aligned structural breakout (1.00x risk)
    if n_close > max(ib_high, vah) and n_close > n_ema10 > n_ema21 and b_close > b_ema10 and bull_conf["passed"]:
        return {
            "direction": "BULLISH",
            "tier": "TIER1_CONFLUENCE",
            "regime_mode": "PHASED_BACKSPREAD" if levels.get("compression_ratio", 1.0) < 0.85 else "TREND_ACCEL",
            "reason": f"Tier-1 Nifty+BNF Bull Breakout > IBH/VAH ({n_close:.1f}) | {', '.join(bull_conf['matched_levels'][:3])}",
        }

    if n_close < min(ib_low, val) and n_close < n_ema10 < n_ema21 and b_close < b_ema10 and bear_conf["passed"]:
        return {
            "direction": "BEARISH",
            "tier": "TIER1_CONFLUENCE",
            "regime_mode": "PHASED_BACKSPREAD" if levels.get("compression_ratio", 1.0) < 0.85 else "TREND_ACCEL",
            "reason": f"Tier-1 Nifty+BNF Bear Breakdown < IBL/VAL ({n_close:.1f}) | {', '.join(bear_conf['matched_levels'][:3])}",
        }

    # TIER 2: Decoupled Solo Nifty Momentum above AVWAP + POC + EMA10 (0.75x risk)
    if n_close > avwap and n_close > poc and n_close > n_ema10 > n_ema21 and not bull_conf["blocked"]:
        return {
            "direction": "BULLISH",
            "tier": "TIER2_SOLO",
            "regime_mode": "TREND_ACCEL",
            "reason": f"Tier-2 Solo Nifty Bull > AVWAP({avwap})+POC({poc})+EMA10",
        }

    if n_close < avwap and n_close < poc and n_close < n_ema10 < n_ema21 and not bear_conf["blocked"]:
        return {
            "direction": "BEARISH",
            "tier": "TIER2_SOLO",
            "regime_mode": "TREND_ACCEL",
            "reason": f"Tier-2 Solo Nifty Bear < AVWAP({avwap})+POC({poc})+EMA10",
        }

    # TIER 3: Failed IB/VAL or IB/VAH Liquidity Sweep Snapback (0.60x risk)
    if n_prev_low < min(ib_low, val) and n_close > max(ib_low, val) and n_close > n_ema10 and not bull_conf["blocked"]:
        return {
            "direction": "BULLISH",
            "tier": "TIER3_SWEEP",
            "regime_mode": "TREND_ACCEL",
            "reason": f"Tier-3 Bullish Liquidity Sweep Reclaim > IBL/VAL ({n_close:.1f})",
        }

    if n_prev_high > max(ib_high, vah) and n_close < min(ib_high, vah) and n_close < n_ema10 and not bear_conf["blocked"]:
        return {
            "direction": "BEARISH",
            "tier": "TIER3_SWEEP",
            "regime_mode": "TREND_ACCEL",
            "reason": f"Tier-3 Bearish Liquidity Sweep Rejection < IBH/VAH ({n_close:.1f})",
        }

    return None
# ==============================================================================
# MULTI-LEG GAMMA/THETA ENTRY, TWO-STAGE PYRAMIDING & VIX-ADAPTIVE EXITS
# ==============================================================================
def _fetch_leg_ltps(smart_api: SmartConnect, tokens: list[str]) -> dict[str, float]:
    clean_tokens = [t for t in tokens if t]
    if not clean_tokens:
        return {}
    try:
        resp = smart_api.getMarketData("LTP", {"NFO": clean_tokens})
        fetched = resp.get("data", {}).get("fetched", []) if resp else []
        return {str(item["symbolToken"]): float(item["ltp"]) for item in fetched}
    except Exception as e:
        print(f"[LEG_LTP_ERR] {e}")
        return {}

def _compute_structure_spread_value(pos: dict, ltps: dict[str, float]) -> float | None:
    p_leg = pos["primary_leg"]
    s_leg = pos.get("secondary_leg", {})
    p_ltp = ltps.get(str(p_leg["token"]))
    if p_ltp is None or p_ltp <= 0:
        return None

    if pos["structure_type"] == "PHASED_1X2_BACKSPREAD":
        s_ltp = ltps.get(str(s_leg.get("token")))
        if s_ltp is None:
            return None
        return round(max((2.0 * p_ltp) - s_ltp, 0.5), 2)

    if int(pos.get("secondary_lots", 0)) > 0 and s_leg.get("token"):
        s_ltp = ltps.get(str(s_leg["token"]), 0.0)
        return round(p_ltp + s_ltp, 2)

    return round(p_ltp, 2)

def open_v9_position(state: dict, smart_api: SmartConnect, signal: dict, spot: float, vix: float) -> dict:
    kelly = compute_dynamic_kelly_alloc(state)
    if kelly.get("circuit_breaker") or kelly.get("alloc_frac", 0.0) <= 0:
        return state

    cur_cap = float(state.get("current_capital", 100000.0))
    deployable_cap = min(cur_cap, MAX_DEPLOYMENT_CAP) * kelly["alloc_frac"]
    tier_mult = TIER_RISK_MULTIPLIERS.get(signal["tier"], 0.75)
    risk_budget_inr = deployable_cap * kelly["risk_budget_pct"] * tier_mult

    scrip_df = fetch_scripmaster_df()
    ist_now = now_ist()
    candidates = fetch_nifty_option_chain_candidates(scrip_df, spot, signal["direction"], ist_now)
    if not candidates:
        return state

    struct = select_optimal_gamma_theta_structure(
        smart_api=smart_api,
        candidates=candidates,
        spot=spot,
        vix=vix,
        direction=signal["direction"],
        deployable_capital=deployable_cap,
        risk_budget_inr=risk_budget_inr,
        regime_mode=signal["regime_mode"],
    )
    if not struct:
        return state

    entry_price = float(struct["entry_price"])
    sl_price = round(entry_price * 0.78, 2)
    struct.update({
        "entry_tier": signal["tier"],
        "reason": signal["reason"],
        "entry_time": ist_now.strftime("%H:%M:%S IST"),
        "entry_spot": round(spot, 2),
        "entry_vix": round(vix, 2),
        "sl_price": sl_price,
        "peak_price": entry_price,
        "pyramid_stage": 0,
        "initial_primary_lots": int(struct["primary_lots"]),
        "initial_secondary_lots": int(struct["secondary_lots"]),
    })
    state["active_position"] = struct

    p_sym = struct["primary_leg"]["symbol"]
    s_sym = struct["secondary_leg"]["symbol"] if struct.get("secondary_lots", 0) > 0 else "None"
    send_telegram_alert(
        f"ENTRY [{STRATEGY_VERSION}] - Day {state.get('forward_test_day', 5)}/180\n"
        f"Tier: {signal['tier']} | Structure: {struct['structure_type']}\n"
        f"Primary: {p_sym} ({struct['primary_lots']} lots) | Secondary: {s_sym} ({struct['secondary_lots']} lots)\n"
        f"Entry Spread: Rs.{entry_price:.2f} | Hard SL: Rs.{sl_price:.2f} | Cap Deployed: Rs.{struct['capital_deployed']:,.2f}\n"
        f"Trigger: {signal['reason']}"
    )
    return state

def close_v9_position(state: dict, exit_price: float, reason: str, spot: float) -> dict:
    pos = state.get("active_position")
    if not pos:
        return state

    lotsize = int(pos.get("lotsize", DEFAULT_LOT_SIZE))
    p_lots = int(pos.get("primary_lots", 1))
    s_lots = int(pos.get("secondary_lots", 0))
    total_qty = (p_lots + s_lots) * lotsize

    entry_price = float(pos["entry_price"])
    unit_lots = max(1, int(pos.get("short_lots", 0)) if pos["structure_type"] == "PHASED_1X2_BACKSPREAD" else p_lots)
    unit_qty = unit_lots * lotsize

    gross_pnl = (exit_price - entry_price) * unit_qty
    charges = compute_fno_charges(
        buy_price=entry_price,
        sell_price=exit_price,
        qty=total_qty,
        is_short=(pos["structure_type"] == "PHASED_1X2_BACKSPREAD"),
    )
    net_pnl = round(gross_pnl - charges, 2)
    pnl_pct = round(((exit_price - entry_price) / max(entry_price, 0.05)) * 100.0, 2)

    cur_cap = round(float(state.get("current_capital", 100000.0)) + net_pnl, 2)
    peak_cap = max(float(state.get("peak_capital", 100000.0)), cur_cap)
    dd_pct = round(((peak_cap - cur_cap) / max(peak_cap, 1.0)) * 100.0, 2)

    state["current_capital"] = cur_cap
    state["peak_capital"] = peak_cap
    state["max_drawdown_pct"] = max(float(state.get("max_drawdown_pct", 0.0)), dd_pct)
    state["daily_pnl_inr"] = round(float(state.get("daily_pnl_inr", 0.0)) + net_pnl, 2)
    state["loss_streak"] = 0 if net_pnl > 0 else int(state.get("loss_streak", 0)) + 1

    if state["daily_pnl_inr"] <= -(float(state.get("initial_capital", 100000.0)) * 0.06):
        state["halted_today"] = True

    state.setdefault("trade_history", []).append({
        "date": now_ist().strftime("%Y-%m-%d"),
        "day": state.get("forward_test_day", 5),
        "tier": pos.get("entry_tier", "TIER1_CONFLUENCE"),
        "structure": pos["structure_type"],
        "direction": pos["direction"],
        "entry_price": entry_price,
        "exit_price": exit_price,
        "pyramid_stage": pos.get("pyramid_stage", 0),
        "gross_pnl": round(gross_pnl, 2),
        "charges": charges,
        "net_pnl": net_pnl,
        "pnl_pct": pnl_pct,
        "exit_reason": reason,
        "capital_after": cur_cap,
    })
    state["active_position"] = None

    send_telegram_alert(
        f"EXIT [{STRATEGY_VERSION}] - Day {state.get('forward_test_day', 5)}/180\n"
        f"Structure: {pos['structure_type']} ({pos.get('entry_tier')}) | Stage: {pos.get('pyramid_stage', 0)}\n"
        f"Spread: Rs.{entry_price:.2f} -> Rs.{exit_price:.2f} ({pnl_pct:+.2f}%)\n"
        f"Net P&L: Rs.{net_pnl:+,.2f} (Charges: Rs.{charges:.2f}) | Reason: {reason}\n"
        f"Equity: Rs.{cur_cap:,.2f} | Max DD: {state['max_drawdown_pct']:.2f}%"
    )
    return state

def manage_v9_position(state: dict, smart_api: SmartConnect, spot: float, vix: float, atr14: float) -> dict:
    pos = state.get("active_position")
    if not pos:
        return state

    ist_now = now_ist()
    tokens = [pos["primary_leg"]["token"]]
    if pos.get("secondary_leg", {}).get("token"):
        tokens.append(pos["secondary_leg"]["token"])

    ltps = _fetch_leg_ltps(smart_api, tokens)
    cur_spread = _compute_structure_spread_value(pos, ltps)
    if cur_spread is None:
        return state

    # 1. Mandatory 3:15 PM IST EOD Square-Off
    if (ist_now.hour == 15 and ist_now.minute >= 15) or ist_now.hour > 15:
        return close_v9_position(state, cur_spread, "EOD 15:15 IST Square-Off", spot)

    if cur_spread > float(pos["peak_price"]):
        pos["peak_price"] = cur_spread

    entry_price = float(pos["entry_price"])
    gain_pct = (cur_spread - entry_price) / max(entry_price, 0.05)

    # 2. Two-Stage Convexity Pyramiding (+18% Stage 1, +45% Stage 2) before 14:45 IST
    before_cutoff = (ist_now.hour < 14) or (ist_now.hour == 14 and ist_now.minute < 45)
    if before_cutoff and pos["structure_type"] == "TREND_ACCEL_ATM_OTM":
        if pos.get("pyramid_stage", 0) == 0 and gain_pct >= 0.18:
            add_p = max(1, int(math.floor(pos["initial_primary_lots"] * 0.50)))
            add_s = max(1, int(math.floor(pos["initial_secondary_lots"] * 0.50))) if pos["initial_secondary_lots"] > 0 else 0
            old_u = pos["primary_lots"]
            new_u = old_u + add_p
            pos["entry_price"] = round(((entry_price * old_u) + (cur_spread * add_p)) / new_u, 2)
            pos["primary_lots"] = new_u
            pos["secondary_lots"] += add_s
            pos["long_lots"] = pos["primary_lots"] + pos["secondary_lots"]
            pos["pyramid_stage"] = 1
            pos["sl_price"] = max(float(pos["sl_price"]), round(pos["entry_price"] * 1.02, 2))
            send_telegram_alert(
                f"PYRAMID STAGE 1 (+18%) [{STRATEGY_VERSION}]\n"
                f"Added +{add_p} primary lots | New Avg: Rs.{pos['entry_price']:.2f} | SL Locked: Rs.{pos['sl_price']:.2f}"
            )
        elif pos.get("pyramid_stage", 0) == 1 and gain_pct >= 0.45:
            add_p = max(1, int(math.floor(pos["initial_primary_lots"] * 0.35)))
            add_s = max(1, int(math.floor(pos["initial_secondary_lots"] * 0.35))) if pos["initial_secondary_lots"] > 0 else 0
            old_u = pos["primary_lots"]
            new_u = old_u + add_p
            pos["entry_price"] = round(((entry_price * old_u) + (cur_spread * add_p)) / new_u, 2)
            pos["primary_lots"] = new_u
            pos["secondary_lots"] += add_s
            pos["long_lots"] = pos["primary_lots"] + pos["secondary_lots"]
            pos["pyramid_stage"] = 2
            pos["sl_price"] = max(float(pos["sl_price"]), round(pos["entry_price"] * 1.22, 2))
            send_telegram_alert(
                f"PYRAMID STAGE 2 (+45%) [{STRATEGY_VERSION}]\n"
                f"Added +{add_p} primary lots | New Avg: Rs.{pos['entry_price']:.2f} | SL Locked: Rs.{pos['sl_price']:.2f}"
            )

    # 3. VIX-Adaptive ATR Trailing Stop
    if gain_pct >= 0.12:
        atr_mult = 2.10 if vix > 17.0 else 1.60
        trail_dist = max(entry_price * 0.10, (atr14 / 6.0) * 0.55 * atr_mult)
        trail_sl = round(float(pos["peak_price"]) - trail_dist, 2)
        if trail_sl > float(pos["sl_price"]):
            pos["sl_price"] = trail_sl

    if cur_spread <= float(pos["sl_price"]):
        reason = "Trailing Profit Stop Hit" if float(pos["sl_price"]) >= float(pos["entry_price"]) else "Hard Stop-Loss Hit"
        return close_v9_position(state, cur_spread, reason, spot)

    state["active_position"] = pos
    return state

# ==============================================================================
# SEBI CAS DAILY SCORECARD, WEEKLY GEMINI AUDIT & MAIN LOOP
# ==============================================================================
def maybe_send_cas_scorecard(state: dict, spot: float, vix: float) -> dict:
    ist_now = now_ist()
    today_str = ist_now.strftime("%Y-%m-%d")
    if state.get("last_cas_date") == today_str:
        return state
    if not ((ist_now.hour == 15 and ist_now.minute >= 40) or ist_now.hour > 15):
        return state

    init_cap = float(state.get("initial_capital", 100000.0))
    cur_cap = float(state.get("current_capital", init_cap))
    day_pnl = float(state.get("daily_pnl_inr", 0.0))
    prev_cap = max(cur_cap - day_pnl, 1.0)
    day_ret_pct = round((day_pnl / prev_cap) * 100.0, 2)
    cum_ret_pct = round(((cur_cap - init_cap) / init_cap) * 100.0, 2)

    state.setdefault("daily_returns", []).append(day_ret_pct)
    stats = compute_sharpe_tstat(state["daily_returns"])
    state["last_cas_date"] = today_str

    todays_trades = [t for t in state.get("trade_history", []) if t.get("date") == today_str]
    wins = sum(1 for t in todays_trades if float(t.get("net_pnl", 0.0)) > 0)

    msg = (
        f"SEBI CAS DAILY SCORECARD - Day {state.get('forward_test_day', 5)}/180\n"
        f"Engine: {STRATEGY_VERSION} (Lot Size: {DEFAULT_LOT_SIZE})\n"
        f"Nifty Close / VIX: {spot:.1f} / {vix:.2f}\n"
        f"Today's Trades: {len(todays_trades)} ({wins} wins) | Day P&L: Rs.{day_pnl:+,.2f} ({day_ret_pct:+.2f}%)\n"
        f"Cumulative Equity: Rs.{cur_cap:,.2f} ({cum_ret_pct:+.2f}%) | Max DD: {state.get('max_drawdown_pct', 0.0):.2f}%\n"
        f"Ann. Sharpe: {stats['sharpe']} | t-stat: {stats['t_stat']} | Target (+500%): Rs.6,00,000"
    )
    send_telegram_alert(msg)
    return state

def maybe_run_friday_gemini_audit(state: dict) -> dict:
    ist_now = now_ist()
    today_str = ist_now.strftime("%Y-%m-%d")
    if ist_now.weekday() != 4:
        return state
    if state.get("last_audit_date") == today_str:
        return state
    if not ((ist_now.hour == 15 and ist_now.minute >= 45) or ist_now.hour > 15):
        return state

    stats = compute_sharpe_tstat(state.get("daily_returns", []))
    payload = (
        f"Strategy: {STRATEGY_VERSION} | Day: {state.get('forward_test_day', 5)}/180\n"
        f"Equity: Rs.{state.get('current_capital', 100000.0):,.2f} | Peak: Rs.{state.get('peak_capital', 100000.0):,.2f}\n"
        f"Max DD: {state.get('max_drawdown_pct', 0.0):.2f}% | Loss Streak: {state.get('loss_streak', 0)}\n"
        f"Sharpe: {stats['sharpe']} | t-stat: {stats['t_stat']} | Recent Trades: {state.get('trade_history', [])[-10:]}"
    )
    audit_text = generate_gemini_audit(payload)
    state["last_audit_date"] = today_str
    send_telegram_alert(f"WEEKLY GEMINI STRATEGY AUDIT (Day {state.get('forward_test_day', 5)}/180)\n\n{audit_text}")
    return state

def run_bot() -> None:
    ist_now = now_ist()
    today_str = ist_now.strftime("%Y-%m-%d")
    run_mode = os.getenv("RUN_MODE", "SCHEDULED").strip().upper()

    if ist_now.weekday() >= 5 and run_mode != "PING":
        print(f"[{ist_now}] Weekend — skipping silently.")
        return

    state = load_state()

    if run_mode == "PING":
        send_telegram_alert(
            f"PING OK - {STRATEGY_VERSION}\n"
            f"Day: {state.get('forward_test_day', 5)}/180 | Equity: Rs.{state.get('current_capital', 94800.0):,.2f}\n"
            f"Lot Size: {DEFAULT_LOT_SIZE} | Max Cap: Rs.{MAX_DEPLOYMENT_CAP:,.0f}"
        )
        save_state(state)
        return

    # Roll forward new trading session
    cache = state.setdefault("daily_cache", {})
    if cache.get("active_date") != today_str:
        if cache.get("active_date"):
            state["forward_test_day"] = int(state.get("forward_test_day", 5)) + 1
        cache["active_date"] = today_str
        cache["trades_today"] = 0
        state["daily_pnl_inr"] = 0.0
        state["halted_today"] = False
        if int(state.get("cooldown_sessions_left", 0)) > 0:
            state["cooldown_sessions_left"] = int(state["cooldown_sessions_left"]) - 1

    smart_api = connect_smartapi()
    if not smart_api:
        save_state(state)
        return

    nifty_daily = fetch_candles(smart_api, NIFTY_TOKEN, "ONE_DAY", 90)
    nifty_15m = fetch_candles(smart_api, NIFTY_TOKEN, "FIFTEEN_MINUTE", 5)
    bnf_15m = fetch_candles(smart_api, BANKNIFTY_TOKEN, "FIFTEEN_MINUTE", 5)

    if nifty_daily.empty or nifty_15m.empty or bnf_15m.empty:
        print("[MARKET] Holiday or candle data unavailable — exiting cleanly.")
        save_state(state)
        return

    vix = fetch_india_vix(smart_api)
    levels = compute_institutional_levels(nifty_daily)
    spot = float(nifty_15m["close"].iloc[-1])
    atr14 = float(levels.get("atr14", 150.0))

    # 1. Manage existing open position
    if state.get("active_position"):
        state = manage_v9_position(state, smart_api, spot, vix, atr14)

    # 2. Evaluate new v9.0 entry between 09:30 IST and 14:40 IST
    in_entry_window = (
        (ist_now.hour == 9 and ist_now.minute >= 30)
        or (10 <= ist_now.hour <= 13)
        or (ist_now.hour == 14 and ist_now.minute <= 40)
    )
    if (
        not state.get("active_position")
        and in_entry_window
        and not state.get("halted_today", False)
        and int(state.get("cooldown_sessions_left", 0)) == 0
        and int(cache.get("trades_today", 0)) < 3
    ):
        signal = evaluate_v9_entry_signal(nifty_15m, bnf_15m, levels, vix)
        if signal:
            state = open_v9_position(state, smart_api, signal, spot, vix)
            if state.get("active_position"):
                cache["trades_today"] = int(cache.get("trades_today", 0)) + 1

    # 3. Post-Market CAS Scorecard & Friday Gemini Audit
    state = maybe_send_cas_scorecard(state, spot, vix)
    state = maybe_run_friday_gemini_audit(state)

    save_state(state)

if __name__ == "__main__":
    try:
        run_bot()
    except Exception as exc:
        err_trace = traceback.format_exc()
        print(err_trace)
        send_telegram_alert(f"BOT RUNTIME ERROR [{STRATEGY_VERSION}]\n{exc}")
        raise

