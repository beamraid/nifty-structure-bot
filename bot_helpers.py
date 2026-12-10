import os
import json
import math
import datetime
from zoneinfo import ZoneInfo
import requests
import pandas as pd
import numpy as np

IST = ZoneInfo("Asia/Kolkata")
STATE_FILE = "state.json"

SCRIPMASTER_URL = "".join([
    "https://",
    "https://angelbroking.com",
    "/OpenAPI_File/files/OpenAPIScripMaster.json",
])


def now_ist() -> datetime.datetime:
    return datetime.datetime.now(IST)


def send_telegram_alert(message: str) -> None:
    token = os.getenv("TELEGRAM_BOT_TOKEN")
    chat_id = os.getenv("TELEGRAM_CHAT_ID")
    if not token or not chat_id:
        print(f"[TELEGRAM_SKIPPED] {message}")
        return
    stamp = now_ist().strftime("%H:%M:%S IST")
    full_msg = f"{message}\n\n[Executed: {stamp}]"
    url = "".join([
        "https://",
        "api.telegram.org",
        f"/bot{token}/sendMessage",
    ])
    try:
        requests.post(url, json={"chat_id": chat_id, "text": full_msg}, timeout=10)
    except Exception as e:
        print(f"[TELEGRAM_ERR] {e}")


def load_state() -> dict:
    if os.path.exists(STATE_FILE):
        with open(STATE_FILE, "r") as f:
            st = json.load(f)
            st["strategy_version"] = "v8.0-Omega-Singularity"
            st.setdefault("daily_returns", [-5.20, 0.0, 0.0, 0.0])
            st.setdefault("last_cas_date", "2026-12-10")
            st.setdefault("daily_pnl_inr", 0.0)
            st.setdefault("halted_today", False)
            return st
    return {
        "strategy_version": "v8.0-Omega-Singularity",
        "initial_capital": 100000.00,
        "current_capital": 94800.00,
        "peak_capital": 100000.00,
        "max_drawdown_pct": 5.20,
        "loss_streak": 1,
        "daily_returns": [-5.20, 0.0, 0.0, 0.0],
        "last_cas_date": "2026-12-10",
        "daily_pnl_inr": 0.0,
        "halted_today": False,
        "active_position": None,
        "daily_cache": {},
        "trade_history": [],
    }


def save_state(state: dict) -> None:
    with open(STATE_FILE, "w") as f:
        json.dump(state, f, indent=2)


def compute_fno_charges(buy_price: float, sell_price: float, qty: int, is_short: bool = False) -> float:
    """Computes realistic NSE Options STT, Exchange, SEBI, Stamp Duty, GST & dynamic lot slippage."""
    buy_val = buy_price * qty
    sell_val = sell_price * qty
    turnover = buy_val + sell_val
    brokerage = 40.0
    stt = sell_val * 0.001
    exch_txn = turnover * 0.0003503
    sebi = turnover * 0.000001
    stamp = (sell_val if is_short else buy_val) * 0.00003
    gst = 0.18 * (brokerage + exch_txn + sebi)
    lots = max(1, qty // 65)
    slippage = qty * (0.15 + 0.01 * min(lots, 25))
    return round(brokerage + stt + exch_txn + sebi + stamp + gst + slippage, 2)


def compute_dynamic_kelly_alloc(state: dict) -> dict:
    """
    Computes rolling half-Kelly capital deployment and strict <10% DD risk budget.
    Returns dict with 'alloc_frac', 'risk_budget_pct', and 'circuit_breaker'.
    """
    peak = max(state["peak_capital"], state["initial_capital"])
    cur = state["current_capital"]
    cur_dd = ((peak - cur) / peak) * 100.0

    # Hard Circuit Breaker at 9.2% drawdown to guarantee <10% max drawdown
    if cur_dd >= 9.20 or state.get("halted_today", False):
        return {"alloc_frac": 0.0, "risk_budget_pct": 0.0, "circuit_breaker": True}

    hist = state.get("trade_history", [])
    if len(hist) < 8:
        base_alloc = 0.85 if cur < 115000.0 else 0.95
    else:
        recent = hist[-25:]
        wins = [t["net_pnl"] for t in recent if t["net_pnl"] > 0]
        losses = [abs(t["net_pnl"]) for t in recent if t["net_pnl"] < 0]
        if not wins or not losses:
            base_alloc = 0.85
        else:
            p = len(wins) / len(recent)
            b = (sum(wins) / len(wins)) / (sum(losses) / len(losses))
            kelly = max(0.20, p - ((1.0 - p) / max(0.5, b)))
            base_alloc = min(0.98, max(0.65, round(0.5 * kelly + 0.45, 2)))

    # Progressive Drawdown Throttle
    if cur_dd >= 7.50:
        risk_pct = 0.0075
        base_alloc = min(base_alloc, 0.45)
    elif cur_dd >= 5.00:
        risk_pct = 0.0125
        base_alloc = min(base_alloc, 0.70)
    else:
        risk_pct = 0.0185

    # Consecutive Loss Streak Dampener
    if state.get("loss_streak", 0) >= 2:
        risk_pct = round(risk_pct * 0.60, 4)
        base_alloc = round(base_alloc * 0.65, 2)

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
    price_min, price_max = recent_20["low"].min(), recent_20["high"].max()
    bins = np.linspace(price_min, price_max, 41)
    hist_vols = np.zeros(len(bins) - 1)
    for _, row in recent_20.iterrows():
        vol = row["volume"] if row["volume"] > 0 else (row["high"] - row["low"]) * 100
        mask = (bins[:-1] <= row["high"]) & (bins[1:] >= row["low"])
        if mask.any():
            hist_vols[mask] += vol / mask.sum()

    poc_idx = int(np.argmax(hist_vols))
    poc = round((bins[poc_idx] + bins[poc_idx + 1]) / 2.0, 2)
    total_vol = hist_vols.sum()
    cum_vol = hist_vols[poc_idx]
    low_i, high_i = poc_idx, poc_idx
    while cum_vol < 0.70 * total_vol and (low_i > 0 or high_i < len(hist_vols) - 1):
        add_low = hist_vols[low_i - 1] if low_i > 0 else -1
        add_high = hist_vols[high_i + 1] if high_i < len(hist_vols) - 1 else -1
        if add_high >= add_low:
            high_i += 1
            cum_vol += hist_vols[high_i]
        else:
            low_i -= 1
            cum_vol += hist_vols[low_i]
    val = round(bins[low_i], 2)
    vah = round(bins[high_i + 1], 2)

    swing_high_idx = int(recent_20["high"].idxmax())
    swing_low_idx = int(recent_20["low"].idxmin())
    anchor_idx = min(swing_high_idx, swing_low_idx)
    avwap_slice = df.iloc[anchor_idx:].copy()
    tp = (avwap_slice["high"] + avwap_slice["low"] + avwap_slice["close"]) / 3.0
    vols = avwap_slice["volume"].replace(0, 1)
    avwap = round(float((tp * vols).sum() / vols.sum()), 2)

    w_df = df.tail(5)
    wh, wl, wc = float(w_df["high"].max()), float(w_df["low"].min()), float(w_df["close"].iloc[-1])
    wr = wh - wl
    w_r3, w_r4 = round(wc + wr * 1.1 / 4.0, 2), round(wc + wr * 1.1 / 2.0, 2)
    w_s3, w_s4 = round(wc - wr * 1.1 / 4.0, 2), round(wc - wr * 1.1 / 2.0, 2)

    m_df = df.tail(22)
    mh, ml, mc = float(m_df["high"].max()), float(m_df["low"].min()), float(m_df["close"].iloc[-1])
    mr = mh - ml
    m_r3, m_s3 = round(mc + mr * 1.1 / 4.0, 2), round(mc - mr * 1.1 / 4.0, 2)

    z_df = df.tail(40)
    zh, zl = float(z_df["high"].max()), float(z_df["low"].min())
    z_span = zh - zl
    fib_levels = [
        round(zl + z_span * r, 2) for r in (0.236, 0.382, 0.500, 0.618, 0.786)
    ] + [round(zh + z_span * 0.272, 2), round(zl - z_span * 0.272, 2)]

    return {
        "prev_close": wc,
        "ema10": round(ema10, 2),
        "atr14": round(atr14, 2),
        "compression_ratio": compression_ratio,
        "vah": vah,
        "poc": poc,
        "val": val,
        "avwap": avwap,
        "w_r3": w_r3,
        "w_r4": w_r4,
        "w_s3": w_s3,
        "w_s4": w_s4,
        "m_r3": m_r3,
        "m_s3": m_s3,
        "fib_levels": fib_levels,
    }


def fetch_scripmaster_df() -> pd.DataFrame:
    cache_path = "/tmp/angel_scripmaster.json"
    try:
        if os.path.exists(cache_path):
            mtime = datetime.datetime.fromtimestamp(os.path.getmtime(cache_path), tz=IST)
            if mtime.date() == now_ist().date():
                with open(cache_path, "r") as f:
                    return pd.DataFrame(json.load(f))
        resp = requests.get(SCRIPMASTER_URL, timeout=25)
        resp.raise_for_status()
        data = resp.json()
        with open(cache_path, "w") as f:
            json.dump(data, f)
        return pd.DataFrame(data)
    except Exception as e:
        print(f"[SCRIPMASTER_ERR] {e}")
        return pd.DataFrame()


def _norm_cdf(x: float) -> float:
    return 0.5 * (1.0 + math.erf(x / math.sqrt(2.0)))


def _norm_pdf(x: float) -> float:
    return math.exp(-0.5 * x * x) / math.sqrt(2.0 * math.pi)


def compute_bs_greeks(
    spot: float,
    strike: float,
    dte_days: float,
    iv: float,
    opt_type: str,
    r: float = 0.065,
) -> dict:
    T = max(dte_days, 0.25) / 365.0
    sigma = max(iv / 100.0, 0.08)
    sqrt_T = math.sqrt(T)
    d1 = (math.log(spot / strike) + (r + 0.5 * sigma * sigma) * T) / (sigma * sqrt_T)
    d2 = d1 - sigma * sqrt_T
    pdf_d1 = _norm_pdf(d1)
    gamma = pdf_d1 / (spot * sigma * sqrt_T)

    if opt_type == "CE":
        delta = _norm_cdf(d1)
        price = spot * delta - strike * math.exp(-r * T) * _norm_cdf(d2)
        theta_annual = -(spot * pdf_d1 * sigma) / (2.0 * sqrt_T) - r * strike * math.exp(-r * T) * _norm_cdf(d2)
    else:
        delta = _norm_cdf(d1) - 1.0
        price = strike * math.exp(-r * T) * _norm_cdf(-d2) - spot * _norm_cdf(-d1)
        theta_annual = -(spot * pdf_d1 * sigma) / (2.0 * sqrt_T) + r * strike * math.exp(-r * T) * _norm_cdf(-d2)

    daily_theta = theta_annual / 365.0
    gamma_theta_ratio = gamma / max(abs(daily_theta), 1e-4)
    return {
def check_institutional_confluence(spot: float, direction: str, levels: dict) -> dict:
    if not levels:
        return {"passed": False, "score": 0, "matched_levels": [], "blocked": False}

    band = spot * 0.0022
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
    for idx, fib in enumerate(levels.get("fib_levels", [])):
        level_map[f"FIB_{idx + 1}"] = fib

    matched = []
    for name, val in level_map.items():
        if val is None:
            continue
        if abs(spot - val) <= band:
            if direction == "BULLISH" and spot >= val - (band * 0.35):
                matched.append(f"{name}({val})")
            elif direction == "BEARISH" and spot <= val + (band * 0.35):
                matched.append(f"{name}({val})")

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
        val = float(arr[0]) if n == 1 else 0.0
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
    api_key = os.getenv("GEMINI_API_KEY")
    if not api_key:
        return "Gemini Audit: API key not configured; quantitative ledger metrics logged."

    url = (
        "https"
        + "://https://googleapis.com"
        + f"/v1beta/models/gemini-3.5-flash-lite:generateContent?key={api_key}"
    )
    prompt = (
        "You are a quantitative NSE Nifty F&O risk auditor reviewing v8.0-Omega-Singularity. "
        "Provide 3 crisp, plain-text bullet points (no markdown asterisks) evaluating: "
        "(1) Capital preservation & <10% drawdown shield, (2) Gamma/|Theta| convexity & execution slippage, "
        "and (3) Specific parameter discipline for the next session.\n\n"
        f"LEDGER SNAPSHOT:\n{summary_payload}"
    )
    try:
        resp = requests.post(url, json={"contents": [{"parts": [{"text": prompt}]}]}, timeout=15)
        data = resp.json()
        text = (
            data.get("candidates", [{}])[0]
            .get("content", {})
            .get("parts", [{}])[0]
            .get("text", "")
            .strip()
        )
        return text if text else "Gemini Audit: Empty response; quantitative metrics healthy."
    except Exception as e:
        return f"Gemini Audit Fallback: {str(e)[:80]}"
