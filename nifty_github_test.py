import os
import math
import time
import random
import traceback
from datetime import timedelta
import numpy as np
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
# v11.0-APEX-MANIFOLD LIVE ENGINE CONSTANTS (NSE LOT SIZE = 65 | Rs.50L CAP)
# ==============================================================================
STRATEGY_VERSION = "v11.0-Apex-Manifold"
MAX_DEPLOYMENT_CAP = 5000000.0
DEFAULT_LOT_SIZE = 65

NIFTY_TOKEN = "99926000"
BANKNIFTY_TOKEN = "99926009"
INDIA_VIX_TOKEN = "99926017"

BAYESIAN_PRIORS = {
    "TIER1_CONFLUENCE": {"alpha": 14.0, "beta": 10.0, "payoff_b": 1.65, "base_mult": 1.00},
    "TIER2_SOLO":       {"alpha": 12.0, "beta": 11.0, "payoff_b": 1.50, "base_mult": 0.80},
    "TIER3_SWEEP":      {"alpha": 11.0, "beta": 11.0, "payoff_b": 1.45, "base_mult": 0.65},
}

# ==============================================================================
# ANGEL ONE SMARTAPI SESSION & RATE-LIMIT-SAFE MARKET DATA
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
        time.sleep(1.0)
        return obj
    except Exception as e:
        print(f"[SMARTAPI_ERR] {e}")
        return None
def fetch_candles(smart_api: SmartConnect, token: str, interval: str, days_back: int, max_retries: int = 4) -> pd.DataFrame:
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

    for attempt in range(1, max_retries + 1):
        time.sleep(1.2 + random.uniform(0.2, 0.6))
        try:
            resp = smart_api.getCandleData(params)
            if resp and resp.get("status") and resp.get("data"):
                cols = ["timestamp", "open", "high", "low", "close", "volume"]
                df = pd.DataFrame(resp["data"], columns=cols)
                for c in ("open", "high", "low", "close", "volume"):
                    df[c] = pd.to_numeric(df[c], errors="coerce")
                return df.dropna(subset=["close"]).reset_index(drop=True)
            print(f"[CANDLE_RETRY {attempt}/{max_retries}] token={token} interval={interval} resp={resp}")
        except Exception as e:
            print(f"[CANDLE_ERR {attempt}/{max_retries}] token={token} interval={interval} err={e}")

        if attempt < max_retries:
            backoff = (2.5 * (2 ** (attempt - 1))) + random.uniform(0.3, 0.9)
            time.sleep(backoff)

    return pd.DataFrame()

def fetch_nse_index_ltps(smart_api: SmartConnect, max_retries: int = 3) -> dict[str, float]:
    """Fetch Nifty 50, Bank Nifty, and India VIX in a single MarketData LTP call."""
    tokens = [NIFTY_TOKEN, BANKNIFTY_TOKEN, INDIA_VIX_TOKEN]
    for attempt in range(1, max_retries + 1):
        time.sleep(0.6 + random.uniform(0.1, 0.3))
        try:
            resp = smart_api.getMarketData("LTP", {"NSE": tokens})
            fetched = resp.get("data", {}).get("fetched", []) if resp else []
            if fetched:
                return {str(item["symbolToken"]): float(item["ltp"]) for item in fetched}
        except Exception as e:
            print(f"[INDEX_LTP_ERR {attempt}/{max_retries}] {e}")
        if attempt < max_retries:
            time.sleep(1.5 * attempt)
    return {}

def fetch_india_vix(smart_api: SmartConnect) -> float:
    ltps = fetch_nse_index_ltps(smart_api)
    return ltps.get(INDIA_VIX_TOKEN, 14.5)
# ==============================================================================
# v11.0 PURE-NUMPY MATHEMATICAL STATE ESTIMATORS
# ==============================================================================
def run_kalman_filter_2d(prices: np.ndarray) -> tuple[float, float]:
    """2D state-space Kalman Filter tracking latent price x_hat and velocity v_hat."""
    if len(prices) < 3:
        return float(prices[-1]), 0.0

    x = np.array([float(prices[0]), 0.0], dtype=float)
    F = np.array([[1.0, 1.0], [0.0, 0.92]], dtype=float)
    H = np.array([[1.0, 0.0]], dtype=float)
    P = np.eye(2) * 10.0
    Q = np.array([[1.5, 0.0], [0.0, 0.35]], dtype=float)
    R = np.array([[18.0]], dtype=float)

    for z in prices[1:]:
        x_pred = F @ x
        P_pred = F @ P @ F.T + Q
        y = float(z) - float((H @ x_pred)[0])
        S = float((H @ P_pred @ H.T + R)[0, 0])
        K = (P_pred @ H.T) / max(S, 1e-6)
        x = x_pred + K.flatten() * y
        P = (np.eye(2) - K @ H) @ P_pred

    return round(float(x[0]), 2), round(float(x[1]), 4)

def forecast_garch_11_annual_vol(closes: np.ndarray) -> float:
    """GARCH(1,1) conditional variance forecast converted to annualized % volatility."""
    if len(closes) < 20:
        return 14.5

    rets = np.diff(np.log(np.maximum(closes, 1.0))) * 100.0
    var_uncond = max(float(np.var(rets)), 1e-4)
    omega = 0.05 * var_uncond
    alpha = 0.12
    beta = 0.83

    sigma2 = var_uncond
    for r in rets:
        sigma2 = omega + alpha * (r * r) + beta * sigma2

    ann_vol = math.sqrt(max(sigma2, 1e-6) * 6300.0)
    return round(float(np.clip(ann_vol, 6.0, 65.0)), 2)

def compute_hmm_regime_probs(closes: np.ndarray, garch_vol: float) -> dict[str, float]:
    """3-State Hidden Markov Model forward filter: State 0=Trend, 1=Chop, 2=Panic."""
    if len(closes) < 15:
        return {"trend": 0.45, "chop": 0.45, "panic": 0.10}

    rets = np.diff(closes) / np.maximum(closes[:-1], 1.0)
    A = np.array([
        [0.82, 0.14, 0.04],
        [0.16, 0.80, 0.04],
        [0.12, 0.18, 0.70],
    ], dtype=float)

    pi = np.array([0.40, 0.50, 0.10], dtype=float)
    vol_scale = max(garch_vol / 100.0 / math.sqrt(6300.0), 0.0008)

    for r in rets[-25:]:
        z = abs(r) / vol_scale
        lik_trend = math.exp(-0.5 * ((z - 1.35) / 0.75) ** 2) + 1e-4
        lik_chop = math.exp(-0.5 * ((z - 0.35) / 0.45) ** 2) + 1e-4
        lik_panic = math.exp(-0.5 * ((z - 2.60) / 0.95) ** 2) + 1e-4
        B = np.array([lik_trend, lik_chop, lik_panic], dtype=float)
        pi = (pi @ A) * B
        pi /= max(float(np.sum(pi)), 1e-9)

    return {
        "trend": round(float(pi[0]), 3),
        "chop": round(float(pi[1]), 3),
        "panic": round(float(pi[2]), 3),
    }

def compute_ou_zscore(closes: np.ndarray, anchor_mean: float) -> float:
    """Ornstein-Uhlenbeck mean-reversion z-score around institutional anchor."""
    if len(closes) < 12:
        return 0.0
    window = closes[-20:]
    std_eq = max(float(np.std(window)), 5.0)
    return round((float(closes[-1]) - anchor_mean) / std_eq, 3)
def compute_hawkes_intensity(df_15m: pd.DataFrame) -> float:
    """Hawkes self-exciting order-flow intensity lambda(t) from range/volume shocks."""
    if len(df_15m) < 10:
        return 1.0

    recent = df_15m.tail(16).reset_index(drop=True)
    ranges = (recent["high"] - recent["low"]).to_numpy(dtype=float)
    med_range = max(float(np.median(ranges)), 1.0)
    shocks = np.where(ranges > 1.45 * med_range, ranges / med_range, 0.0)

    mu = 0.85
    alpha = 0.42
    beta = 0.35
    n = len(shocks)
    intensity = mu
    for i in range(n - 1):
        if shocks[i] > 0:
            dt = (n - 1) - i
            intensity += alpha * shocks[i] * math.exp(-beta * dt)

    return round(float(intensity), 3)

def get_bayesian_tier_multiplier(state: dict, tier: str) -> tuple[float, float]:
    """Updates Beta-Binomial posterior win probability from live trade_history."""
    prior = BAYESIAN_PRIORS.get(tier, BAYESIAN_PRIORS["TIER2_SOLO"])
    alpha = prior["alpha"]
    beta = prior["beta"]
    b = prior["payoff_b"]

    for t in state.get("trade_history", []):
        if t.get("tier") == tier:
            if float(t.get("net_pnl", 0.0)) > 0:
                alpha += 1.0
            else:
                beta += 1.0

    post_p = alpha / (alpha + beta)
    prior_p = prior["alpha"] / (prior["alpha"] + prior["beta"])
    kelly_edge = max(0.05, post_p - ((1.0 - post_p) / b))
    prior_edge = max(0.05, prior_p - ((1.0 - prior_p) / b))

    adaptive_mult = prior["base_mult"] * float(np.clip(kelly_edge / prior_edge, 0.65, 1.35))
    return round(post_p, 3), round(adaptive_mult, 3)

# ==============================================================================
# v11.0 3-TIER MANIFOLD ENTRY & VRP STRUCTURE SELECTOR
# ==============================================================================
def evaluate_v11_manifold_signal(
    nifty_15m: pd.DataFrame,
    bnf_15m: pd.DataFrame,
    levels: dict,
    vix: float,
) -> dict | None:
    if len(nifty_15m) < 20 or len(bnf_15m) < 15 or vix > 28.0:
        return None

    n_closes = nifty_15m["close"].to_numpy(dtype=float)
    b_closes = bnf_15m["close"].to_numpy(dtype=float)

    n_spot = float(n_closes[-1])
    n_prev_low = float(nifty_15m["low"].iloc[-2])
    n_prev_high = float(nifty_15m["high"].iloc[-2])

    k_price, k_vel = run_kalman_filter_2d(n_closes[-30:])
    b_k_price, b_k_vel = run_kalman_filter_2d(b_closes[-30:])
    garch_vol = forecast_garch_11_annual_vol(n_closes[-60:])
    hmm = compute_hmm_regime_probs(n_closes[-40:], garch_vol)
    hawkes = compute_hawkes_intensity(nifty_15m)

    vrp = round(vix - garch_vol, 2)
    regime_mode = "PHASED_BACKSPREAD" if vrp <= -1.2 else "TREND_ACCEL"

    today_str = now_ist().strftime("%Y-%m-%d")
    today_bars = nifty_15m[nifty_15m["timestamp"].astype(str).str.startswith(today_str)]
    ib_bars = today_bars.head(4) if len(today_bars) >= 4 else nifty_15m.tail(4)
    ib_high = float(ib_bars["high"].max())
    ib_low = float(ib_bars["low"].min())

    avwap = float(levels.get("avwap", n_spot))
    poc = float(levels.get("poc", n_spot))
    vah = float(levels.get("vah", ib_high))
    val = float(levels.get("val", ib_low))
    ou_z = compute_ou_zscore(n_closes, poc)

    bull_conf = check_institutional_confluence(n_spot, "BULLISH", levels)
    bear_conf = check_institutional_confluence(n_spot, "BEARISH", levels)
    # TIER 1: Kalman + BNF Aligned Breakout + Non-Chop HMM
    if (
        n_spot > max(ib_high, vah)
        and k_vel > 1.2
        and b_k_vel > 0.0
        and float(b_closes[-1]) > b_k_price
        and hmm["chop"] < 0.52
        and bull_conf["passed"]
    ):
        return {
            "direction": "BULLISH",
            "tier": "TIER1_CONFLUENCE",
            "regime_mode": regime_mode,
            "k_vel": k_vel,
            "hmm": hmm,
            "hawkes": hawkes,
            "vrp": vrp,
            "reason": f"T1 Kalman+BNF Bull (vel={k_vel:+.1f}, HMM_T={hmm['trend']:.2f}, Hawkes={hawkes:.2f}, VRP={vrp:+.1f})",
        }

    if (
        n_spot < min(ib_low, val)
        and k_vel < -1.2
        and b_k_vel < 0.0
        and float(b_closes[-1]) < b_k_price
        and hmm["chop"] < 0.52
        and bear_conf["passed"]
    ):
        return {
            "direction": "BEARISH",
            "tier": "TIER1_CONFLUENCE",
            "regime_mode": regime_mode,
            "k_vel": k_vel,
            "hmm": hmm,
            "hawkes": hawkes,
            "vrp": vrp,
            "reason": f"T1 Kalman+BNF Bear (vel={k_vel:+.1f}, HMM_T={hmm['trend']:.2f}, Hawkes={hawkes:.2f}, VRP={vrp:+.1f})",
        }

    # TIER 2: Decoupled Solo Nifty Momentum
    if (
        n_spot > max(avwap, poc, k_price)
        and k_vel > 1.5
        and hmm["chop"] <= 0.50
        and vrp <= 3.5
        and not bull_conf["blocked"]
    ):
        return {
            "direction": "BULLISH",
            "tier": "TIER2_SOLO",
            "regime_mode": "TREND_ACCEL",
            "k_vel": k_vel,
            "hmm": hmm,
            "hawkes": hawkes,
            "vrp": vrp,
            "reason": f"T2 Solo Kalman Bull > AVWAP+POC (vel={k_vel:+.1f}, HMM_C={hmm['chop']:.2f}, GARCH={garch_vol:.1f})",
        }

    if (
        n_spot < min(avwap, poc, k_price)
        and k_vel < -1.5
        and hmm["chop"] <= 0.50
        and vrp <= 3.5
        and not bear_conf["blocked"]
    ):
        return {
            "direction": "BEARISH",
            "tier": "TIER2_SOLO",
            "regime_mode": "TREND_ACCEL",
            "k_vel": k_vel,
            "hmm": hmm,
            "hawkes": hawkes,
            "vrp": vrp,
            "reason": f"T2 Solo Kalman Bear < AVWAP+POC (vel={k_vel:+.1f}, HMM_C={hmm['chop']:.2f}, GARCH={garch_vol:.1f})",
        }

    # TIER 3: Ornstein-Uhlenbeck Statistical Sweep Snapback
    if n_prev_low < min(ib_low, val) and n_spot > max(ib_low, val) and k_vel > 0.4 and ou_z > -2.4 and not bull_conf["blocked"]:
        return {
            "direction": "BULLISH",
            "tier": "TIER3_SWEEP",
            "regime_mode": "TREND_ACCEL",
            "k_vel": k_vel,
            "hmm": hmm,
            "hawkes": hawkes,
            "vrp": vrp,
            "reason": f"T3 OU-Sweep Bull Reclaim (OU_Z={ou_z:+.2f}, vel={k_vel:+.1f})",
        }

    if n_prev_high > max(ib_high, vah) and n_spot < min(ib_high, vah) and k_vel < -0.4 and ou_z < 2.4 and not bear_conf["blocked"]:
        return {
            "direction": "BEARISH",
            "tier": "TIER3_SWEEP",
            "regime_mode": "TREND_ACCEL",
            "k_vel": k_vel,
            "hmm": hmm,
            "hawkes": hawkes,
            "vrp": vrp,
            "reason": f"T3 OU-Sweep Bear Rejection (OU_Z={ou_z:+.2f}, vel={k_vel:+.1f})",
        }

    return None

# ==============================================================================
# v11.0 POSITION OPENING, VALUATION & CLOSING ENGINE
# ==============================================================================
def _fetch_leg_ltps(smart_api: SmartConnect, tokens: list[str], max_retries: int = 3) -> dict[str, float]:
    clean_tokens = [t for t in tokens if t]
    if not clean_tokens:
        return {}
    for attempt in range(1, max_retries + 1):
        time.sleep(0.55 + random.uniform(0.05, 0.25))
        try:
            resp = smart_api.getMarketData("LTP", {"NFO": clean_tokens})
            fetched = resp.get("data", {}).get("fetched", []) if resp else []
            if fetched:
                return {str(item["symbolToken"]): float(item["ltp"]) for item in fetched}
        except Exception as e:
            print(f"[LEG_LTP_ERR {attempt}/{max_retries}] {e}")
        if attempt < max_retries:
            time.sleep(1.2 * attempt)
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

def open_v11_position(state: dict, smart_api: SmartConnect, signal: dict, spot: float, vix: float) -> dict:
    kelly = compute_dynamic_kelly_alloc(state)
    if kelly.get("circuit_breaker") or kelly.get("alloc_frac", 0.0) <= 0:
        return state

    post_p, bayes_mult = get_bayesian_tier_multiplier(state, signal["tier"])
    hmm_conf_scale = float(np.clip(0.75 + 0.45 * signal["hmm"]["trend"], 0.70, 1.15))

    cur_cap = float(state.get("current_capital", 100000.0))
    deployable_cap = min(cur_cap, MAX_DEPLOYMENT_CAP) * kelly["alloc_frac"]
    risk_budget_inr = deployable_cap * kelly["risk_budget_pct"] * bayes_mult * hmm_conf_scale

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
        "bayes_post_p": post_p,
        "hawkes_intensity": signal["hawkes"],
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
        f"ENTRY [{STRATEGY_VERSION}] - Day {state.get('forward_test_day', 6)}/180\n"
        f"Tier: {signal['tier']} (Bayes P={post_p:.2f}) | Structure: {struct['structure_type']}\n"
        f"Primary: {p_sym} ({struct['primary_lots']} lots) | Secondary: {s_sym} ({struct['secondary_lots']} lots)\n"
        f"Spread: Rs.{entry_price:.2f} | Hard SL: Rs.{sl_price:.2f} | Cap: Rs.{struct['capital_deployed']:,.2f}\n"
        f"Signal: {signal['reason']}"
    )
    return state

def close_v11_position(state: dict, exit_price: float, reason: str, spot: float) -> dict:
    pos = state.get("active_position")
    if not pos:
        return state

    lotsize = int(pos.get("lotsize", DEFAULT_LOT_SIZE))
    p_lots = int(pos.get("primary_lots", 1))
    entry_price = float(pos["entry_price"])

    unit_lots = max(1, int(pos.get("short_lots", 0)) if pos["structure_type"] == "PHASED_1X2_BACKSPREAD" else p_lots)
    unit_qty = unit_lots * lotsize

    gross_pnl = (exit_price - entry_price) * unit_qty
    charges = compute_fno_charges(
        buy_price=entry_price,
        sell_price=exit_price,
        qty=unit_qty,
        is_short=(pos["structure_type"] == "PHASED_1X2_BACKSPREAD"),
    )
    net_pnl = round(gross_pnl - charges, 2)
    pnl_pct = round(((exit_price - entry_price) / max(entry_price, 0.05)) * 100.0, 2)

    cur_cap = round(float(state.get("current_capital", 100000.0)) + net_pnl, 2)
    peak_cap = max(float(state.get("peak_capital", cur_cap)), cur_cap)
    dd_pct = round(((peak_cap - cur_cap) / max(peak_cap, 1.0)) * 100.0, 2)
    max_dd = max(float(state.get("max_drawdown_pct", 0.0)), dd_pct)

    state["current_capital"] = cur_cap
    state["peak_capital"] = peak_cap
    state["max_drawdown_pct"] = max_dd
    state["daily_pnl"] = round(float(state.get("daily_pnl", 0.0)) + net_pnl, 2)
    state.setdefault("trade_history", []).append({
        "day": state.get("forward_test_day", 6),
        "tier": pos.get("entry_tier", "TIER2_SOLO"),
        "structure": pos.get("structure_type", "TREND_ACCEL_ATM_OTM"),
        "entry_price": entry_price,
        "exit_price": exit_price,
        "net_pnl": net_pnl,
        "pnl_pct": pnl_pct,
        "reason": reason,
        "exit_time": now_ist().strftime("%H:%M:%S IST"),
    })
    state["active_position"] = None

    send_telegram_alert(
        f"EXIT [{STRATEGY_VERSION}] - Day {state.get('forward_test_day', 6)}/180\n"
        f"Reason: {reason} | Spot: {spot:.2f}\n"
        f"Entry: Rs.{entry_price:.2f} -> Exit: Rs.{exit_price:.2f} ({pnl_pct:+.2f}%)\n"
        f"Net PnL: Rs.{net_pnl:+,.2f} | Equity: Rs.{cur_cap:,.2f} (Max DD: {max_dd:.2f}%)"
    )
    return state

def manage_v11_position(
    state: dict,
    smart_api: SmartConnect,
    spot: float,
    vix: float,
    atr14: float,
    k_vel: float,
) -> dict:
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

    if (ist_now.hour == 15 and ist_now.minute >= 15) or ist_now.hour > 15:
        return close_v11_position(state, cur_spread, "EOD 15:15 IST Square-Off", spot)

    if cur_spread > float(pos["peak_price"]):
        pos["peak_price"] = cur_spread

    entry_price = float(pos["entry_price"])
    gain_pct = (cur_spread - entry_price) / max(entry_price, 0.05)

    after_theta_inflection = (ist_now.hour == 13 and ist_now.minute >= 45) or ist_now.hour >= 14
    directional_vel = k_vel if pos["direction"] == "BULLISH" else -k_vel
    if after_theta_inflection and 0.04 <= gain_pct <= 0.14 and directional_vel < 0.25:
        return close_v11_position(state, cur_spread, "HJB Theta-Burn Optimal Exit (Drift Stalled)", spot)

    before_cutoff = (ist_now.hour < 14) or (ist_now.hour == 14 and ist_now.minute < 45)
    if before_cutoff and pos["structure_type"] == "TREND_ACCEL_ATM_OTM":
        if pos.get("pyramid_stage", 0) == 0 and gain_pct >= 0.18:
            add_p = max(1, int(math.floor(pos["initial_primary_lots"] * 0.50)))
            add_s = add_p if pos["initial_secondary_lots"] > 0 else 0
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
            add_s = add_p if pos["initial_secondary_lots"] > 0 else 0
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

    if gain_pct >= 0.12:
        atr_mult = 2.10 if vix > 17.0 else 1.60
        trail_dist = max(entry_price * 0.10, (atr14 / 6.0) * 0.55 * atr_mult)
        trail_sl = round(float(pos["peak_price"]) - trail_dist, 2)
        if trail_sl > float(pos["sl_price"]):
            pos["sl_price"] = trail_sl

    if cur_spread <= float(pos["sl_price"]):
        reason = "Trailing Profit Stop Hit" if float(pos["sl_price"]) >= float(pos["entry_price"]) else "Hard Stop-Loss Hit"
        return close_v11_position(state, cur_spread, reason, spot)

    state["active_position"] = pos
    return state

def main() -> None:
    run_mode = os.getenv("RUN_MODE", "SCHEDULED").strip().upper()
    ist_now = now_ist()
    today_str = ist_now.strftime("%Y-%m-%d")
    state = load_state()

    if state.get("last_session_date") != today_str and ist_now.weekday() < 5:
        state["last_session_date"] = today_str
        state["forward_test_day"] = int(state.get("forward_test_day", 5)) + 1
        state["daily_pnl"] = 0.0
        state["scorecard_sent_date"] = ""
        state["audit_sent_date"] = ""

    day_num = int(state.get("forward_test_day", 6))
    cur_cap = float(state.get("current_capital", 94800.0))
    print(f"[{STRATEGY_VERSION}] Mode={run_mode} | Time={ist_now.strftime('%Y-%m-%d %H:%M:%S IST')} | Day={day_num}/180 | Equity=Rs.{cur_cap:,.2f}")

    if run_mode == "PING":
        smart_api = connect_smartapi()
        vix = fetch_india_vix(smart_api) if smart_api else 0.0
        send_telegram_alert(
            f"PING OK - {STRATEGY_VERSION}\n"
            f"Day: {day_num}/180 | Equity: Rs.{cur_cap:,.2f}\n"
            f"Lot Size: {DEFAULT_LOT_SIZE} | Max Cap: Rs.{MAX_DEPLOYMENT_CAP:,.0f} | VIX: {vix:.2f}\n"
            f"[Executed: {ist_now.strftime('%H:%M:%S IST')}]"
        )
        save_state(state)
        return

    if ist_now.weekday() >= 5:
        print("[SKIP] Weekend - NSE closed.")
        return

    mins_now = ist_now.hour * 60 + ist_now.minute
    if mins_now < (9 * 60 + 15) or mins_now > (16 * 60 + 5):
        print("[SKIP] Outside NSE session window (09:15 - 16:05 IST).")
        return

    smart_api = connect_smartapi()
    if not smart_api:
        print("[ERROR] SmartAPI connection failed.")
        return

    if mins_now >= (15 * 60 + 40):
        if state.get("scorecard_sent_date") != today_str:
            stats = compute_sharpe_tstat(state.get("trade_history", []))
            send_telegram_alert(
                f"DAILY SCORECARD [{STRATEGY_VERSION}] - Day {day_num}/180\n"
                f"Daily PnL: Rs.{float(state.get('daily_pnl', 0.0)):+,.2f} | Equity: Rs.{cur_cap:,.2f}\n"
                f"Max DD: {float(state.get('max_drawdown_pct', 0.0)):.2f}% | Sharpe: {stats.get('sharpe', 0.0):.2f} (t={stats.get('t_stat', 0.0):.2f})"
            )
            state["scorecard_sent_date"] = today_str

        if ist_now.weekday() == 4 and mins_now >= (15 * 60 + 45) and state.get("audit_sent_date") != today_str:
            audit_text = generate_gemini_audit(state)
            if audit_text:
                send_telegram_alert(f"WEEKLY GEMINI AUDIT [{STRATEGY_VERSION}]\n{audit_text}")
            state["audit_sent_date"] = today_str

        save_state(state)
        return

    idx_ltps = fetch_nse_index_ltps(smart_api)
    vix = idx_ltps.get(INDIA_VIX_TOKEN, 14.5)
    bnf_live = idx_ltps.get(BANKNIFTY_TOKEN, 0.0)

    nifty_15m = fetch_candles(smart_api, NIFTY_TOKEN, "FIFTEEN_MINUTE", days_back=5)
    if nifty_15m.empty:
        print("[WARN] Empty Nifty 15m candle response from SmartAPI.")
        save_state(state)
        return

    bnf_15m = fetch_candles(smart_api, BANKNIFTY_TOKEN, "FIFTEEN_MINUTE", days_back=5, max_retries=2)
    if bnf_15m.empty and bnf_live > 0:
        print(f"[INFO] Using flat BNF LTP fallback ({bnf_live:.2f}) due to Historical API throttle.")
        bnf_15m = pd.DataFrame({
            "timestamp": nifty_15m["timestamp"].tail(20),
            "open": bnf_live,
            "high": bnf_live,
            "low": bnf_live,
            "close": bnf_live,
            "volume": 0.0,
        })

    n_closes = nifty_15m["close"].to_numpy(dtype=float)
    spot = idx_ltps.get(NIFTY_TOKEN, float(n_closes[-1]))
    _, k_vel = run_kalman_filter_2d(n_closes[-30:])
    atr14 = float((nifty_15m["high"] - nifty_15m["low"]).tail(14).mean())
    levels = compute_institutional_levels(nifty_15m)

    print(f"[TICK] Nifty={spot:.2f} | VIX={vix:.2f} | K_Vel={k_vel:+.3f} | ATR14={atr14:.2f}")

    if state.get("active_position"):
        state = manage_v11_position(state, smart_api, spot, vix, atr14, k_vel)
    else:
        if mins_now < (14 * 60 + 45):
            signal = evaluate_v11_manifold_signal(nifty_15m, bnf_15m, levels, vix)
            if signal:
                print(f"[SIGNAL] {signal['reason']}")
                state = open_v11_position(state, smart_api, signal, spot, vix)
            else:
                print("[HOLD] No v11.0 manifold entry signal.")

    save_state(state)

if __name__ == "__main__":
    try:
        main()
    except Exception as exc:
        print(f"[FATAL] {exc}")
        traceback.print_exc()
        send_telegram_alert(f"ERROR [{STRATEGY_VERSION}]: {exc}")
        raise


