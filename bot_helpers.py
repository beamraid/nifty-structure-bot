import os
import json
import math
import datetime
from typing import Optional
from zoneinfo import ZoneInfo
import requests
import pandas as pd
import numpy as np

IST = ZoneInfo("Asia/Kolkata")
STATE_FILE = "state.json"

SCRIPMASTER_URL = "https://angelbroking.com"


def now_ist() -> datetime.datetime:
    return datetime.datetime.now(IST)


def send_telegram_alert(message: str) -> None:
    token = os.getenv("TELEGRAM_BOT_TOKEN", "").strip()
    chat_id = os.getenv("TELEGRAM_CHAT_ID", "").strip()
    if not token or not chat_id:
        print(f"[TELEGRAM_SKIPPED] {message}")
        return
    stamp = now_ist().strftime("%H:%M:%S IST")
    full_msg = f"{message}\n\n[Executed: {stamp}]"
    url = f"https://telegram.org{token}/sendMessage"
    try:
        resp = requests.post(url, json={"chat_id": chat_id, "text": full_msg}, timeout=10)
        if not resp.ok:
            print(f"[TELEGRAM_HTTP_ERR] {resp.status_code}: {resp.text}")
    except Exception as e:
        print(f"[TELEGRAM_ERR] {e}")


def load_state() -> dict:
    if os.path.exists(STATE_FILE):
        with open(STATE_FILE, "r", encoding="utf-8") as f:
            st = json.load(f)
            st["strategy_version"] = "v9.0-Hyper-Convexity"
            st.setdefault("daily_returns", [-5.20, 0.0, 0.0, 0.0])
            st.setdefault("last_cas_date", "2026-12-10")
            st.setdefault("daily_pnl_inr", 0.0)
            st.setdefault("halted_today", False)
            st.setdefault("cooldown_sessions_left", 0)
            return st
    return {
        "strategy_version": "v9.0-Hyper-Convexity",
        "agent_mode": "READ_ONLY_PAPER_FORWARD_TEST_180D",
        "forward_test_day": 5,
        "total_forward_test_days": 180,
        "initial_capital": 100000.00,
        "current_capital": 94800.00,
        "peak_capital": 100000.00,
        "max_drawdown_pct": 5.20,
        "loss_streak": 1,
        "cooldown_sessions_left": 0,
        "daily_returns": [-5.20, 0.0, 0.0, 0.0],
        "last_cas_date": "2026-12-10",
        "daily_pnl_inr": 0.0,
        "halted_today": False,
        "active_position": None,
        "daily_cache": {},
        "trade_history": [],
    }


def save_state(state: dict) -> None:
    state["last_updated_ist"] = now_ist().strftime("%Y-%m-%d %H:%M:%S IST")
    tmp_file = f"{STATE_FILE}.tmp"
    with open(tmp_file, "w", encoding="utf-8") as f:
        json.dump(state, f, indent=2)
    os.replace(tmp_file, STATE_FILE)


def compute_fno_charges(buy_price: float, sell_price: float, qty: int, is_short: bool = False) -> float:
    buy_val = buy_price * qty
    sell_val = sell_price * qty
    turnover = buy_val + sell_val
    brokerage = 40.0
    stt = sell_val * 0.001
    exch_txn = turnover * 0.0003503
    sebi = turnover * 0.000001
    stamp = (sell_val if is_short else buy_val) * 0.00003
    gst = 0.18 * (brokerage + exch_txn + sebi)
    lots = max(1, qty // 75)
    slippage = qty * (0.15 + 0.01 * min(lots, 25))
    return round(brokerage + stt + exch_txn + sebi + stamp + gst + slippage, 2)


def compute_dynamic_kelly_alloc(state: dict) -> dict:
    init_cap = float(state.get("initial_capital", 100000.0))
    peak = max(float(state.get("peak_capital", init_cap)), init_cap)
    cur = float(state.get("current_capital", init_cap))
    cur_dd = ((peak - cur) / peak) * 100.0
    principal_dd = max(0.0, ((init_cap - cur) / init_cap) * 100.0)

    if state.get("halted_today", False) or int(state.get("cooldown_sessions_left", 0)) > 0:
        return {"alloc_frac": 0.0, "risk_budget_pct": 0.0, "circuit_breaker": True}

    if cur_dd >= 18.0:
        state["cooldown_sessions_left"] = 2
        state["halted_today"] = True
        return {"alloc_frac": 0.0, "risk_budget_pct": 0.0, "circuit_breaker": True}

    hist = state.get("trade_history", [])
    if len(hist) < 8:
        base_alloc = 0.92 if cur < 110000.0 else 0.96
    else:
        recent = hist[-25:]
        wins = [t["net_pnl"] for t in recent if t["net_pnl"] > 0]
        losses = [abs(t["net_pnl"]) for t in recent if t["net_pnl"] < 0]
        if not wins or not losses:
            base_alloc = 0.92
        else:
            p = len(wins) / len(recent)
            b = (sum(wins) / len(wins)) / (sum(losses) / len(losses))
            kelly = max(0.35, p - ((1.0 - p) / max(0.5, b)))
            base_alloc = min(0.98, max(0.80, round(0.60 * kelly + 0.50, 2)))

    if principal_dd >= 12.0 or cur_dd >= 12.0:
        risk_pct = 0.025
        base_alloc = min(base_alloc, 0.65)
    elif principal_dd >= 7.5 or cur_dd >= 7.5:
        risk_pct = 0.040
        base_alloc = min(base_alloc, 0.82)
    elif cur <= init_cap * 1.15:
        risk_pct = 0.065
    else:
        house_profit_ratio = (cur - init_cap) / init_cap
        house_bonus = min(0.055, house_profit_ratio * 0.035)
        risk_pct = round(0.065 + house_bonus, 4)
        base_alloc = 0.98

    if int(state.get("loss_streak", 0)) >= 2:
        risk_pct = round(risk_pct * 0.65, 4)
        base_alloc = round(base_alloc * 0.80, 2)

    return {
        "alloc_frac": base_alloc,
        "risk_budget_pct": risk_pct,
        "circuit_breaker": False,
    }


def compute_institutional_levels(df: pd.DataFrame) -> dict:
    df = df.copy().sort_values("timestamp").reset_index(drop=True)
    today_prefix = now_ist().strftime("%Y-%m-%d")
    past_df = df[~df["timestamp"].astype(str).str.startswith(today_prefix)]
    if not past_df.empty:
        df = past_df.reset_index(drop=True)

    high_low = df["high"] - df["low"]
    high_close = (df["high"] - df["close"].shift(1)).abs()
    low_close = (df["low"] - df["close"].shift(1)).abs()
    tr = pd.concat([high_low, high_close, low_close], axis=1).max(axis=1)
    atr5 = float(tr.rolling(5).mean().iloc[-1])
    atr14 = float(tr.rolling(14).mean().iloc[-1])
    compression_ratio = round(atr5 / atr14, 3) if atr14 > 0 else 1.0
    ema10 = float(df["close"].ewm(span=10, adjust=False).mean().iloc[-1])

    recent_20 = df.tail(20)
    price_min, price_max = float(recent_20["low"].min()), float(recent_20["high"].max())
    bins = np.linspace(price_min, price_max, 41)
    hist_vols = np.zeros(len(bins) - 1)
    for _, row in recent_20.iterrows():
        vol = row["volume"] if row["volume"] > 0 else (row["high"] - row["low"]) * 100.0
        mask = (bins[:-1] <= row["high"]) & (bins[1:] >= row["low"])
        if mask.any():
            hist_vols[mask] += vol / mask.sum()
            "capital_deployed": cap_deployed,
        }

    chosen_leg = atm if (atm_ltp * lotsize) <= deployable_capital else best_otm
    chosen_ltp = atm_ltp if chosen_leg is atm else best_otm_ltp
    single_cost = chosen_ltp * lotsize
    if single_cost <= 0 or deployable_capital < single_cost:
        return None

    lots_by_cap = int(deployable_capital // single_cost)
    lots_by_risk = max(1, int(risk_budget_inr // max(single_cost * 0.22, 1.0)))
    lots = max(1, min(25, lots_by_cap, lots_by_risk))
    cap_deployed = round(lots * single_cost, 2)
    return {
        "structure_type": "TREND_ACCEL_ATM_OTM",
        "direction": direction,
        "dte": dte,
        "lotsize": lotsize,
        "primary_leg": {**chosen_leg, "side": "BUY", "lots": lots, "entry_ltp": chosen_ltp},
        "secondary_leg": {**best_otm, "side": "BUY", "lots": 0, "entry_ltp": best_otm_ltp},
        "long_lots": lots,
        "short_lots": 0,
        "primary_lots": lots,
        "secondary_lots": 0,
        "entry_price": round(chosen_ltp, 2),
        "capital_deployed": cap_deployed,
    }
def check_institutional_confluence(spot: float, direction: str, levels: dict) -> dict:
    if not levels:
        return {"passed": False, "score": 0, "matched_levels": list(), "blocked": False}

    band = spot * 0.0038
    level_map = {
        "EMA10": levels.get("ema10"),
        "VAH": levels.get("vah"),
        "POC": levels.get("poc"),
        "VAL": levels.get("val"),
        "AVWAP": levels.get("avwap"),
        "W_R3": levels.get("w_r3"),
        "W_R4": levels.get("w_r4"),
        "W_S3": levels.get("w_s3"),
        "W_S4": levels.get("w_s4"),
        "M_R3": levels.get("m_r3"),
        "M_S3": levels.get("m_s3"),
    }
    for idx, fib in enumerate(levels.get("fib_levels", list())):
        level_map[f"FIB_{idx + 1}"] = fib

    matched = list()
    for name, val in level_map.items():
        if val is None:
            continue
        if abs(spot - val) <= band:
            if direction == "BULLISH" and spot >= val - (band * 0.35):
                matched.append(f"{name}({val})")
            elif direction == "BEARISH" and spot <= val + (band * 0.35):
                matched.append(f"{name}({val})")

    if direction == "BULLISH":
        if levels.get("ema10") and levels.get("avwap") and spot > levels["ema10"] and spot > levels["avwap"]:
            matched.append("BULL_EMA_AVWAP_EXPANSION")
        if levels.get("poc") and spot > levels["poc"]:
            matched.append("ABOVE_POC")
    elif direction == "BEARISH":
        if levels.get("ema10") and levels.get("avwap") and spot < levels["ema10"] and spot < levels["avwap"]:
            matched.append("BEAR_EMA_AVWAP_EXPANSION")
        if levels.get("poc") and spot < levels["poc"]:
            matched.append("BELOW_POC")

    atr14 = max(levels.get("atr14", 150.0), 80.0)
    min_runway = 0.35 * atr14
    blocked = False
    if direction == "BULLISH":
        for b in (levels.get("w_r4"), levels.get("m_r3")):
            if b and 0 < (b - spot) < min_runway:
                blocked = True
    else:
        for b in (levels.get("w_s4"), levels.get("m_s3")):
            if b and 0 < (spot - b) < min_runway:
                blocked = True

    return {
        "passed": (len(matched) >= 2) and (not blocked),
        "score": len(matched),
        "matched_levels": matched,
        "blocked": blocked,
    }


def compute_sharpe_tstat(daily_returns: list) -> dict:
    arr = np.array([float(x) for x in daily_returns], dtype=float)
    n = len(arr)
    if n < 2:
        val = float(arr.item(0)) if n == 1 else 0.0
        return {"days": n, "mean_ret": round(val, 3), "sharpe": 0.0, "t_stat": 0.0}

    mean_r = float(np.mean(arr))
    std_r = float(np.std(arr, ddof=1))
    if std_r < 1e-8:
        return {"days": n, "mean_ret": round(mean_r, 3), "sharpe": 0.0, "t_stat": 0.0}

    daily_sharpe = mean_r / std_r
    ann_sharpe = daily_sharpe * math.sqrt(252.0)
    t_stat = daily_sharpe * math.sqrt(n)
    return {
        "days": n,
        "mean_ret": round(mean_r, 3),
        "sharpe": round(ann_sharpe, 2),
        "t_stat": round(t_stat, 2),
    }


def generate_gemini_audit(summary_payload: str) -> str:
    api_key = os.getenv("GEMINI_API_KEY", "").strip()
    if not api_key:
        return "Gemini Audit: API key not configured; quantitative ledger metrics logged."

    prompt = (
        "You are a quantitative NSE Nifty F&O risk auditor reviewing v9.0-Hyper-Convexity. "
        "Provide 3 crisp, plain-text bullet points (no markdown asterisks) evaluating: "
        "(1) Capital preservation & drawdown shield, (2) Gamma/|Theta| convexity & execution slippage, "
        "and (3) Specific parameter discipline for the next session.\n\n"
        f"LEDGER SNAPSHOT:\n{summary_payload}"
    )
    try:
        from google import genai
        client = genai.Client(api_key=api_key)
        resp = client.models.generate_content(
            model="gemini-3.5-flash-lite",
            contents=prompt,
        )
        if resp and resp.text:
            return resp.text.strip()
        return "Gemini Audit: Empty response."
    except Exception as e:
        return f"Gemini Audit Error: {e}"
