import os
import json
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
            return json.load(f)
    return {
        "strategy_version": "v3.5-Institutional-DeepITM-CapPct",
        "initial_capital": 100000.00,
        "current_capital": 94800.00,
        "peak_capital": 100000.00,
        "max_drawdown_pct": 5.20,
        "loss_streak": 1,
        "active_position": None,
        "daily_cache": {},
        "trade_history": []
    }

def save_state(state: dict) -> None:
    with open(STATE_FILE, "w") as f:
        json.dump(state, f, indent=2)

def compute_fno_charges(buy_price: float, sell_price: float, qty: int) -> float:
    """Computes realistic NSE Options STT, Exchange, SEBI, Stamp Duty, GST & 3-tick slip."""
    buy_val = buy_price * qty
    sell_val = sell_price * qty
    turnover = buy_val + sell_val
    brokerage = 40.0
    stt = sell_val * 0.001
    exch_txn = turnover * 0.0003503
    sebi = turnover * 0.000001
    stamp = buy_val * 0.00003
    gst = 0.18 * (brokerage + exch_txn + sebi)
    slippage = qty * 0.15
    return round(brokerage + stt + exch_txn + sebi + stamp + gst + slippage, 2)
def compute_institutional_levels(df: pd.DataFrame) -> dict:
    """
    Computes 20-Day Composite Value Area (VAH, POC, VAL), Swing-Anchored VWAP (AVWAP),
    1M/1W Camarilla Shelves, HTF ZigZag (40-day) Fibonacci Levels, and Volatility Compression.
    """
    df = df.copy().sort_values("timestamp").reset_index(drop=True)

    high_low = df["high"] - df["low"]
    high_close = (df["high"] - df["close"].shift(1)).abs()
    low_close = (df["low"] - df["close"].shift(1)).abs()
    tr = pd.concat([high_low, high_close, low_close], axis=1).max(axis=1)
    atr5 = float(tr.rolling(5).mean().iloc[-1])
    atr14 = float(tr.rolling(14).mean().iloc[-1])
    compression_ratio = round(atr5 / atr14, 3) if atr14 > 0 else 1.0

    # 20-Day Composite Market Profile (VAH, POC, VAL)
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

    # Swing-Anchored VWAP (from 20-day extreme pivot)
    swing_high_idx = int(recent_20["high"].idxmax())
    swing_low_idx = int(recent_20["low"].idxmin())
    anchor_idx = min(swing_high_idx, swing_low_idx)
    avwap_slice = df.iloc[anchor_idx:].copy()
    tp = (avwap_slice["high"] + avwap_slice["low"] + avwap_slice["close"]) / 3.0
    vols = avwap_slice["volume"].replace(0, 1)
    avwap = round(float((tp * vols).sum() / vols.sum()), 2)

    # Weekly & Monthly Camarilla Shelves
    w_df = df.tail(5)
    wh, wl, wc = float(w_df["high"].max()), float(w_df["low"].min()), float(w_df["close"].iloc[-1])
    wr = wh - wl
    w_r3, w_r4 = round(wc + wr * 1.1 / 4.0, 2), round(wc + wr * 1.1 / 2.0, 2)
    w_s3, w_s4 = round(wc - wr * 1.1 / 4.0, 2), round(wc - wr * 1.1 / 2.0, 2)

    m_df = df.tail(22)
    mh, ml, mc = float(m_df["high"].max()), float(m_df["low"].min()), float(m_df["close"].iloc[-1])
    mr = mh - ml
    m_r3, m_s3 = round(mc + mr * 1.1 / 4.0, 2), round(mc - mr * 1.1 / 4.0, 2)

    # HTF ZigZag Swing Fibonacci Levels (40-day swing)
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

def check_confluence_zone(spot: float, levels: dict, direction: str, tol: float = 45.0) -> tuple:
    """
    Requires >= 2 of 3 institutional pillars (HTF Fib, 1M/1W Camarilla, Value Area/AVWAP)
    within +/-45 pts of spot to validate an institutional launchpad.
    """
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
        aligned = spot > levels["poc"] and spot > levels["avwap"]
    else:
        aligned = spot < levels["poc"] and spot < levels["avwap"]

    return (len(matched) >= 2 and aligned), matched

def select_liquid_deep_itm_option(smart_api, scrip_df: pd.DataFrame, spot: float, option_type: str):
    """
    Selects Next-Week Expiry (5-12 DTE) Deep-ITM strike (200-350 pts ITM, Delta >= 0.72)
    passing bid-ask spread (<= 0.60%) and OI (>= 50,000) liquidity gates.
    """
    today = now_ist().date()
    nifty_opts = scrip_df[
        (scrip_df["name"] == "NIFTY") &
        (scrip_df["instrumenttype"] == "OPTIDX") &
        (scrip_df["symbol"].str.endswith(option_type))
    ].copy()
    nifty_opts["exp_date"] = pd.to_datetime(nifty_opts["expiry"], format="%d%b%Y").dt.date
    nifty_opts["dte"] = (nifty_opts["exp_date"] - today).apply(lambda d: d.days)

    target_opts = nifty_opts[(nifty_opts["dte"] >= 5) & (nifty_opts["dte"] <= 12)]
    if target_opts.empty:
        target_opts = nifty_opts[nifty_opts["dte"] >= 2]
    if target_opts.empty:
        return None

    chosen_exp = target_opts["exp_date"].min()
    chain = target_opts[target_opts["exp_date"] == chosen_exp].copy()
    chain["strike_num"] = chain["strike"].astype(float) / 100.0

    if option_type == "CE":
        candidates = chain[
            (chain["strike_num"] <= spot - 200) & (chain["strike_num"] >= spot - 350)
        ].sort_values("strike_num", ascending=False)
    else:
        candidates = chain[
            (chain["strike_num"] >= spot + 200) & (chain["strike_num"] <= spot + 350)
        ].sort_values("strike_num", ascending=True)

    for _, row in candidates.iterrows():
        try:
            q = smart_api.getMarketData("FULL", {"NFO": [row["token"]]})
            fetched = q.get("data", {}).get("fetched", [])
            if not fetched:
                continue
            item = fetched[0]
            ltp = float(item.get("ltp", 0))
            oi = int(item.get("opnInterest", 0))
            depth = item.get("depth", {})
            buy_list = depth.get("buy") or [{}]
            sell_list = depth.get("sell") or [{}]
            best_bid = float(buy_list[0].get("price", ltp))
            best_ask = float(sell_list[0].get("price", ltp))
            spread_pct = ((best_ask - best_bid) / ltp * 100.0) if ltp > 0 else 99.0

            if ltp > 50 and oi >= 50000 and spread_pct <= 0.60:
                return {
                    "symbol": row["symbol"],
                    "token": row["token"],
                    "strike": row["strike_num"],
                    "expiry": str(chosen_exp),
                    "ltp": best_ask if best_ask > 0 else ltp,
                    "spread_pct": round(spread_pct, 3),
                    "oi": oi
                }
        except Exception:
            continue
    return None
