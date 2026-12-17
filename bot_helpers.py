"""Helper utilities for Nifty 50 v11.1-Apex-Manifold paper forward testing."""

from datetime import datetime, timedelta, timezone
import json
import math
import os
import numpy as np
import pandas as pd
import requests

IST = timezone(timedelta(hours=5, minutes=30))
LOT_SIZE = 65
HARD_DEPLOYMENT_CAP = 5000000.0
MAX_LOTS_CAP = 25

SCRIPMASTER_URL = (
    "https://"
    + ".".join(["margincalculator", "angelbroking", "com"])
    + "/OpenAPI_File/files/OpenAPIScripMaster.json"
)
TELEGRAM_API_BASE = "https://" + ".".join(["api", "telegram", "org"])
GEMINI_API_BASE = "https://" + ".".join(
    ["generativelanguage", "googleapis", "com"]
)
GEMINI_MODEL_CHAIN = (
    "gemini-3.5-flash-lite",
    "gemini-2.5-flash",
    "gemini-2.0-flash",
)


def telegram_send_url(token: str) -> str:
    return f"{TELEGRAM_API_BASE}/bot{token}/sendMessage"


def gemini_generate_url(model: str, api_key: str) -> str:
    return f"{GEMINI_API_BASE}/v1beta/models/{model}:generateContent?key={api_key}"


def send_telegram_alert(text: str) -> bool:
    token = os.getenv("TELEGRAM_BOT_TOKEN", "").strip()
    chat_id = os.getenv("TELEGRAM_CHAT_ID", "").strip()
    if not token or not chat_id:
        print("[TG WARN] Missing TELEGRAM_BOT_TOKEN or TELEGRAM_CHAT_ID")
        return False
    resp = requests.post(
        telegram_send_url(token),
        json={"chat_id": chat_id, "text": text[:4000]},
        timeout=15,
    )
    if resp.status_code != 200:
        print(f"[TG WARN] HTTP {resp.status_code}: {resp.text[:200]}")
        return False
    print(f"[TG OK] Sent ({len(text)} chars)")
    return True


def fetch_scripmaster_df() -> pd.DataFrame:
    resp = requests.get(SCRIPMASTER_URL, timeout=30)
    resp.raise_for_status()
    df = pd.DataFrame(resp.json())
    return df[(df["exch_seg"] == "NFO") & (df["name"] == "NIFTY")].copy()
def compute_dynamic_kelly_alloc(state: dict) -> dict:
    """Caps warm-up (<15 trades) at 2.5% risk and applies DD + streak brakes."""
    current_cap = float(state.get("current_capital", 100000.0))
    peak_cap = max(float(state.get("peak_capital", current_cap)), current_cap, 1.0)
    live_dd_pct = max(
        float(state.get("max_drawdown_pct", 0.0)),
        ((peak_cap - current_cap) / peak_cap) * 100.0,
    )
    if live_dd_pct >= 18.0:
        return {
            "circuit_breaker_triggered": True,
            "risk_pct": 0.0,
            "max_alloc_pct": 0.0,
            "dd_pct": round(live_dd_pct, 2),
        }

    history = state.get("trade_history", []) or []
    completed = len(history)
    if completed < 15:
        risk_pct = 0.025
        max_alloc_pct = 0.65
    else:
        wins = [
            float(t.get("net_pnl", 0.0))
            for t in history
            if float(t.get("net_pnl", 0.0)) > 0
        ]
        losses = [
            abs(float(t.get("net_pnl", 0.0)))
            for t in history
            if float(t.get("net_pnl", 0.0)) <= 0
        ]
        win_rate = len(wins) / completed
        avg_win = float(np.mean(wins)) if wins else 1.0
        avg_loss = float(np.mean(losses)) if losses else 1.0
        payoff = max(avg_win / max(avg_loss, 1e-6), 0.1)
        raw_kelly = max(0.0, win_rate - ((1.0 - win_rate) / payoff))
        risk_pct = min(0.04, max(0.01, 0.35 * raw_kelly))
        max_alloc_pct = 0.75

    if live_dd_pct >= 12.0:
        risk_pct *= 0.55
        max_alloc_pct *= 0.70
    elif live_dd_pct >= 7.5:
        risk_pct *= 0.75
        max_alloc_pct *= 0.85

    if int(state.get("loss_streak", 0)) >= 2:
        risk_pct *= 0.65
        max_alloc_pct *= 0.80

    return {
        "circuit_breaker_triggered": False,
        "risk_pct": round(min(risk_pct, 0.025 if completed < 15 else 0.04), 5),
        "max_alloc_pct": round(min(max_alloc_pct, 0.65 if completed < 15 else 0.75), 4),
        "dd_pct": round(live_dd_pct, 2),
    }


def check_institutional_confluence(
    direction: str,
    tier: str,
    nifty_k_vel: float,
    bnf_k_vel: float,
    bnf_live: float,
    bnf_open: float,
    vix_live: float = 14.0,
) -> bool:
    """Universal Bank Nifty confirmation across all tiers with open-diff fallback."""
    if vix_live >= 32.0:
        return False
    want = direction.upper()
    if want == "CALL" and nifty_k_vel <= 0.0:
        return False
    if want == "PUT" and nifty_k_vel >= 0.0:
        return False

    bnf_signal = bnf_k_vel if abs(bnf_k_vel) > 1e-9 else (bnf_live - bnf_open)
    if want == "CALL":
        return bnf_signal > 0.0
    if want == "PUT":
        return bnf_signal < 0.0
    return False


def is_unconfirmed_boundary_chase(
    spot: float,
    last_close: float,
    direction: str,
    floor_15d: float,
    ceil_15d: float,
    buffer_pts: float = 25.0,
) -> bool:
    """Blocks chasing within 25 pts of a 15-session boundary without a confirmed close outside."""
    want = direction.upper()
    if want == "PUT" and floor_15d > 0:
        near_floor = abs(spot - floor_15d) <= buffer_pts or (
            floor_15d <= spot <= floor_15d + buffer_pts
        )
        confirmed_break = last_close < floor_15d
        return near_floor and not confirmed_break
    if want == "CALL" and ceil_15d > 0:
        near_ceil = abs(ceil_15d - spot) <= buffer_pts or (
            ceil_15d - buffer_pts <= spot <= ceil_15d
        )
        confirmed_break = last_close > ceil_15d
        return near_ceil and not confirmed_break
    return False
def _pick_nearest_expiry(scrip_df: pd.DataFrame, now_dt: datetime):
    today = now_dt.date()
    expiries = sorted(
        {
            datetime.strptime(str(x), "%d%b%Y").date()
            for x in scrip_df["expiry"].dropna().unique()
            if datetime.strptime(str(x), "%d%b%Y").date() >= today
        }
    )
    return expiries[0].strftime("%d%b%Y").upper() if expiries else None


def _lookup_option_row(
    scrip_df: pd.DataFrame, expiry: str, strike_pts: int, opt_type: str
):
    target_strike = float(strike_pts) * 100.0
    sub = scrip_df[
        (scrip_df["expiry"] == expiry)
        & (scrip_df["symbol"].str.endswith(opt_type))
        & ((scrip_df["strike"].astype(float) - target_strike).abs() < 1.0)
    ]
    return sub.iloc[0] if not sub.empty else None


def _fetch_nfo_ltp(smart_api, symbol: str, token: str) -> float:
    data = smart_api.ltpData("NFO", symbol, str(token))
    return float(data["data"]["ltp"])


def select_optimal_gamma_theta_structure(
    smart_api,
    scrip_df: pd.DataFrame,
    spot: float,
    direction: str,
    regime_mode: str,
    state: dict,
    alloc: dict,
    tier_mult: float = 1.0,
    now_dt: datetime = None,
) -> dict:
    """Constructs a VERTICAL_DEBIT_SPREAD (0/-1 ITM long, +3 OTM short, max 25 lots)."""
    now_dt = now_dt or datetime.now(IST)
    expiry = _pick_nearest_expiry(scrip_df, now_dt)
    if not expiry:
        return {}

    step = 50
    atm = int(round(spot / step) * step)
    itm_steps = -1 if regime_mode == "TREND_ACCEL" else 0
    if direction.upper() == "CALL":
        opt_type = "CE"
        long_strike = atm + itm_steps * step
        short_strike = atm + 3 * step
    else:
        opt_type = "PE"
        long_strike = atm - itm_steps * step
        short_strike = atm - 3 * step

    long_row = _lookup_option_row(scrip_df, expiry, long_strike, opt_type)
    short_row = _lookup_option_row(scrip_df, expiry, short_strike, opt_type)
    if long_row is None or short_row is None:
        return {}

    long_ltp = _fetch_nfo_ltp(smart_api, long_row["symbol"], long_row["token"])
    short_ltp = _fetch_nfo_ltp(smart_api, short_row["symbol"], short_row["token"])
    net_debit = max(round(long_ltp - short_ltp, 2), 1.0)

    capital = min(float(state.get("current_capital", 100000.0)), HARD_DEPLOYMENT_CAP)
    risk_budget = capital * float(alloc.get("risk_pct", 0.025)) * float(tier_mult)
    alloc_budget = capital * float(alloc.get("max_alloc_pct", 0.65))
    per_lot_cost = net_debit * LOT_SIZE
    per_lot_risk = max(per_lot_cost * 0.30, 1.0)
    lots = int(min(risk_budget / per_lot_risk, alloc_budget / max(per_lot_cost, 1.0)))
    lots = max(1, min(lots, MAX_LOTS_CAP))

    return {
        "structure_type": "VERTICAL_DEBIT_SPREAD",
        "expiry": expiry,
        "opt_type": opt_type,
        "long_symbol": long_row["symbol"],
        "long_token": str(long_row["token"]),
        "long_strike": long_strike,
        "short_symbol": short_row["symbol"],
        "short_token": str(short_row["token"]),
        "short_strike": short_strike,
        "entry_price": net_debit,
        "orig_debit": net_debit,
        "lots": lots,
        "qty": lots * LOT_SIZE,
    }


def compute_sharpe_tstat(daily_returns: list) -> dict:
    if len(daily_returns) < 2:
        return {"sharpe": 0.0, "t_stat": 0.0}
    arr = np.asarray(daily_returns, dtype=float)
    std = float(np.std(arr, ddof=1))
    if std <= 1e-12:
        return {"sharpe": 0.0, "t_stat": 0.0}
    mean = float(np.mean(arr))
    sharpe = (mean / std) * math.sqrt(252.0)
    t_stat = (mean / std) * math.sqrt(len(arr))
    return {"sharpe": round(sharpe, 2), "t_stat": round(t_stat, 2)}


def generate_gemini_audit(payload: dict) -> str:
    api_key = os.getenv("GEMINI_API_KEY", "").strip()
    if not api_key:
        return "GEMINI_API_KEY missing; skipped automated audit."
    prompt = (
        "Provide a concise quantitative audit (under 180 words) of this NSE Nifty 50 "
        "read-only paper forward test, noting the Day 10 cutover from v11.0 to v11.1:\n"
        + json.dumps(payload, default=str)
    )
    for model in GEMINI_MODEL_CHAIN:
        try:
            resp = requests.post(
                gemini_generate_url(model, api_key),
                json={"contents": [{"parts": [{"text": prompt}]}]},
                timeout=25,
            )
            if resp.status_code == 200:
                data = resp.json()
                return data["candidates"][0]["content"]["parts"][0]["text"].strip()
        except Exception as exc:
            print(f"[GEMINI WARN] {model} failed: {exc}")
    return "All Gemini audit models failed; review logs manually."
