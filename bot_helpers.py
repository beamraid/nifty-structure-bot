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
    url = "".join(["https://", "api.telegram.org", "/bot", token, "/sendMessage"])
    try:
        requests.post(url, json={"chat_id": chat_id, "text": full_msg}, timeout=10)
    except Exception as e:
        print(f"[TELEGRAM_ERR] {e}")

def load_state() -> dict:
    if os.path.exists(STATE_FILE):
        with open(STATE_FILE, "r") as f:
            st = json.load(f)
            st["strategy_version"] = "v4.3-Apex-AllWeather"
            st.setdefault("daily_returns", [-5.20, 0.0, 0.0, 0.0])
            return st
    return {
        "strategy_version": "v4.3-Apex-AllWeather",
        "initial_capital": 100000.00,
        "current_capital": 94800.00,
        "peak_capital": 100000.00,
        "max_drawdown_pct": 5.20,
        "loss_streak": 1,
        "daily_returns": [-5.20, 0.0, 0.0, 0.0],
        "active_position": None,
        "daily_cache": {},
        "trade_history": []
    }

def save_state(state: dict) -> None:
    with open(STATE_FILE, "w") as f:
        json.dump(state, f, indent=2)

def compute_fno_charges(buy_price: float, sell_price: float, qty: int) -> float:
    """Computes realistic NSE Options STT, Exchange, SEBI, Stamp Duty, GST & dynamic lot slippage."""
    buy_val = buy_price * qty
    sell_val = sell_price * qty
    turnover = buy_val + sell_val
    brokerage = 40.0
    stt = sell_val * 0.001
    exch_txn = turnover * 0.0003503
    sebi = turnover * 0.000001
    stamp = buy_val * 0.00003
    gst = 0.18 * (brokerage + exch_txn + sebi)
    lots = max(1, qty // 65)
    slippage = qty * (0.15 + 0.01 * min(lots, 25))
    return round(brokerage + stt + exch_txn + sebi + stamp + gst + slippage, 2)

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
        "fib_levels": fib_levels
    }
def check_confluence_zone(spot: float, levels: dict, direction: str, tol: float = 55.0) -> tuple:
    matched = []
    if any(abs(spot - f) <= tol for f in levels.get("fib_levels", [])):
        matched.append("HTF_FIB")
    cams = [levels["w_r3"], levels["w_r4"], levels["w_s3"], levels["w_s4"], levels["m_r3"], levels["m_s3"]]
    if any(abs(spot - c) <= tol for c in cams):
        matched.append("CAMARILLA_1M_1W")
    auction = [levels["vah"], levels["poc"], levels["val"], levels["avwap"]]
    if any(abs(spot - a) <= tol for a in auction):
        matched.append("VA_AVWAP")

    if direction == "LONG":
        aligned = spot > levels["poc"] or spot > levels["avwap"]
    else:
        aligned = spot < levels["poc"] or spot < levels["avwap"]
    return (len(matched) >= 2 and aligned), matched

def _norm_cdf(x: float) -> float:
    return 0.5 * (1.0 + math.erf(x / math.sqrt(2.0)))

def black_scholes_price_and_delta(S: float, K: float, T: float, r: float, sigma: float, option_type: str) -> tuple:
    if T <= 0 or sigma <= 0 or S <= 0 or K <= 0:
        intrinsic = max(0.0, S - K) if option_type == "CE" else max(0.0, K - S)
        delta = (1.0 if S > K else 0.0) if option_type == "CE" else (-1.0 if S < K else 0.0)
        return intrinsic, delta
    d1 = (math.log(S / K) + (r + 0.5 * sigma ** 2) * T) / (sigma * math.sqrt(T))
    d2 = d1 - sigma * math.sqrt(T)
    if option_type == "CE":
        return S * _norm_cdf(d1) - K * math.exp(-r * T) * _norm_cdf(d2), _norm_cdf(d1)
    return K * math.exp(-r * T) * _norm_cdf(-d2) - S * _norm_cdf(-d1), _norm_cdf(d1) - 1.0

def implied_vol_and_delta(market_price: float, S: float, K: float, T: float, option_type: str, r: float = 0.065) -> tuple:
    low, high = 0.05, 1.50
    for _ in range(40):
        mid = 0.5 * (low + high)
        est_price, _ = black_scholes_price_and_delta(S, K, T, r, mid, option_type)
        if est_price < market_price:
            low = mid
        else:
            high = mid
    iv = 0.5 * (low + high)
    _, delta = black_scholes_price_and_delta(S, K, T, r, iv, option_type)
    return round(iv * 100.0, 2), round(abs(delta), 3)

def compute_sharpe_t_stat(daily_returns: list) -> dict:
    n = len(daily_returns)
    if n < 5:
        return {"n": n, "sharpe_ann": 0.0, "t_stat": 0.0, "status": f"Warming up ({n}/5d)"}
    arr = np.array(daily_returns, dtype=float)
    std = float(np.std(arr, ddof=1))
    if std == 0:
        return {"n": n, "sharpe_ann": 0.0, "t_stat": 0.0, "status": "Zero variance"}
    mean_ret = float(np.mean(arr))
    sharpe_daily = mean_ret / std
    sharpe_ann = round(sharpe_daily * math.sqrt(252), 2)
    t_stat = round(sharpe_daily * math.sqrt(n), 2)
    status = "STATISTICALLY REAL (t>=2.0)" if t_stat >= 2.0 else "BUILDING SAMPLE (Need t>=2.0)"
    return {"n": n, "sharpe_ann": sharpe_ann, "t_stat": t_stat, "status": status}

def select_apex_options(smart_api, scrip_df: pd.DataFrame, spot: float, option_type: str, regime: str) -> list:
    """
    4-Regime Apex Option Selector (Strictly 1 <= DTE <= 12; ZERO 0DTE):
      - 'CONVEX_OTM' : 50-pt OTM (|Delta| 0.35-0.50) on 2-7 DTE when VIX 13.5-18.5
      - 'GAMMA_ATM'  : ATM strike (|Delta| 0.46-0.62) on 1-DTE or VIX 11.2-13.5
      - 'LOW_VOL_ITM': Deep-ITM 200-350 pts (|Delta| >= 0.70) when VIX 9.2-11.2
      - 'SHIELD_ITM' : Deep-ITM 200-350 pts (|Delta| >= 0.70) when Drawdown >= 18%
    Returns up to 2 qualified contracts to support dual-strike freeze-limit splitting (>25 lots).
    """
    today = now_ist().date()
    nifty_opts = scrip_df[
        (scrip_df["name"] == "NIFTY") &
        (scrip_df["instrumenttype"] == "OPTIDX") &
        (scrip_df["symbol"].str.endswith(option_type))
    ].copy()
    nifty_opts["exp_date"] = pd.to_datetime(nifty_opts["expiry"], format="%d%b%Y").dt.date
    nifty_opts["dte"] = (nifty_opts["exp_date"] - today).apply(lambda d: d.days)

    is_itm_regime = regime in ("SHIELD_ITM", "LOW_VOL_ITM")
    min_dte = 5 if is_itm_regime else 1
    max_dte = 12 if is_itm_regime else 7

    target_opts = nifty_opts[(nifty_opts["dte"] >= min_dte) & (nifty_opts["dte"] <= max_dte)]
    if target_opts.empty:
        target_opts = nifty_opts[nifty_opts["dte"] >= 1]
    if target_opts.empty:
        return []

    chosen_exp = target_opts["exp_date"].min()
    dte_days = max(1, (chosen_exp - today).days)
    T_years = dte_days / 365.0

    if dte_days == 1 and regime == "CONVEX_OTM":
        regime = "GAMMA_ATM"

    chain = target_opts[target_opts["exp_date"] == chosen_exp].copy()
    chain["strike_num"] = chain["strike"].astype(float) / 100.0

    if is_itm_regime:
        if option_type == "CE":
            cands = chain[(chain["strike_num"] <= spot - 200) & (chain["strike_num"] >= spot - 350)].sort_values("strike_num", ascending=False)
        else:
            cands = chain[(chain["strike_num"] >= spot + 200) & (chain["strike_num"] <= spot + 350)].sort_values("strike_num", ascending=True)
        d_min, d_max, p_min, p_max, min_oi, max_sp = 0.70, 0.92, 140.0, 600.0, 50000, 0.65
    elif regime == "CONVEX_OTM":
        target_k = spot + 50.0 if option_type == "CE" else spot - 50.0
        cands = chain[(chain["strike_num"] - target_k).abs() <= 60.0].copy()
        cands["dist"] = (cands["strike_num"] - target_k).abs()
        cands = cands.sort_values("dist", ascending=True)
        d_min, d_max, p_min, p_max, min_oi, max_sp = 0.35, 0.50, 35.0, 220.0, 100000, 0.80
    else:
        cands = chain[(chain["strike_num"] - spot).abs() <= 55.0].copy()
        cands["dist"] = (cands["strike_num"] - spot).abs()
        cands = cands.sort_values("dist", ascending=True)
        d_min, d_max, p_min, p_max, min_oi, max_sp = 0.46, 0.62, 55.0, 280.0, 100000, 0.75

    cands = cands.head(4)
    if cands.empty:
        return []

    token_map = {str(r["token"]): r for _, r in cands.iterrows()}
    try:
        q = smart_api.getMarketData("FULL", {"NFO": list(token_map.keys())})
        fetched_list = q.get("data", {}).get("fetched", [])
    except Exception:
        return []

    quote_by_tok = {str(item.get("symbolToken")): item for item in fetched_list}
    qualified = []
    for tok, row in token_map.items():
        item = quote_by_tok.get(tok)
        if not item:
            continue
        ltp = float(item.get("ltp", 0))
        oi = int(item.get("opnInterest", 0))
        depth = item.get("depth", {})
        buy_list = depth.get("buy") or [{}]
        sell_list = depth.get("sell") or [{}]
        best_bid = float(buy_list[0].get("price", ltp))
        best_ask = float(sell_list[0].get("price", ltp))
        spread_pct = ((best_ask - best_bid) / ltp * 100.0) if ltp > 0 else 99.0
        entry_px = best_ask if best_ask > 0 else ltp

        if p_min <= entry_px <= p_max and oi >= min_oi and spread_pct <= max_sp:
            iv_pct, abs_delta = implied_vol_and_delta(entry_px, spot, row["strike_num"], T_years, option_type)
            if d_min <= abs_delta <= d_max:
                qualified.append({
                    "symbol": row["symbol"],
                    "token": tok,
                    "strike": row["strike_num"],
                    "expiry": str(chosen_exp),
                    "dte": dte_days,
                    "regime": regime,
                    "ltp": entry_px,
                    "spread_pct": round(spread_pct, 3),
                    "oi": oi,
                    "iv_pct": iv_pct,
                    "delta": abs_delta
                })
                if len(qualified) == 2:
                    break
    return qualified
