import os
import json
import math
import time
import random
import datetime
from typing import Optional
from zoneinfo import ZoneInfo
import requests
import pandas as pd
import numpy as np

IST = ZoneInfo("Asia/Kolkata")
STATE_FILE = "state.json"

SCRIP_HOST = ".".join(["margincalculator", "angelbroking", "com"])
SCRIPMASTER_URL = f"https://{SCRIP_HOST}/OpenAPI_File/files/OpenAPIScripMaster.json"

TG_HOST = ".".join(["api", "telegram", "org"])
TG_BASE_URL = f"https://{TG_HOST}"

def now_ist() -> datetime.datetime:
    return datetime.datetime.now(IST)

def send_telegram_alert(message: str) -> None:
    token = os.getenv("TELEGRAM_BOT_TOKEN", "").strip()
    chat_id = os.getenv("TELEGRAM_CHAT_ID", "").strip()
    if not token or not chat_id:
        print(f"[TELEGRAM_RESP] status=SKIPPED reason=missing_credentials msg={message[:120]}")
        return
    stamp = now_ist().strftime("%H:%M:%S IST")
    full_msg = f"{message}\n\n[Executed: {stamp}]"
    endpoint = f"{TG_BASE_URL}/bot{token}/sendMessage"
    try:
        resp = requests.post(
            endpoint,
            json={"chat_id": chat_id, "text": full_msg, "disable_web_page_preview": True},
            timeout=10,
        )
        print(f"[TELEGRAM_RESP] status={resp.status_code} body={resp.text[:250]}")
    except Exception as e:
        print(f"[TELEGRAM_RESP] status=EXCEPTION error={e}")

def load_state() -> dict:
    if os.path.exists(STATE_FILE):
        with open(STATE_FILE, "r", encoding="utf-8") as f:
            st = json.load(f)
            st["strategy_version"] = "v11.0-Apex-Manifold"
            st.setdefault("daily_returns", [-5.20, 0.0, 0.0, 0.0, 0.0])
            st.setdefault("last_cas_date", "2026-12-11")
            st.setdefault("daily_pnl_inr", 0.0)
            st.setdefault("halted_today", False)
            st.setdefault("cooldown_sessions_left", 0)
            return st
    return {
        "strategy_version": "v11.0-Apex-Manifold",
        "agent_mode": "READ_ONLY_PAPER_FORWARD_TEST_180D",
        "forward_test_day": 6,
        "total_forward_test_days": 180,
        "initial_capital": 100000.00,
        "current_capital": 94800.00,
        "peak_capital": 100000.00,
        "max_drawdown_pct": 5.20,
        "loss_streak": 1,
        "cooldown_sessions_left": 0,
        "daily_returns": [-5.20, 0.0, 0.0, 0.0, 0.0],
        "last_cas_date": "2026-12-11",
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
    lots = max(1, qty // 65)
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

    poc_idx = int(np.argmax(hist_vols))
    poc = round((bins[poc_idx] + bins[poc_idx + 1]) / 2.0, 2)
    total_vol = hist_vols.sum()
    cum_vol = hist_vols[poc_idx]
    low_i, high_i = poc_idx, poc_idx
    while cum_vol < 0.70 * total_vol and (low_i > 0 or high_i < len(hist_vols) - 1):
        add_low = hist_vols[low_i - 1] if low_i > 0 else -1.0
        add_high = hist_vols[high_i + 1] if high_i < len(hist_vols) - 1 else -1.0
        if add_high >= add_low:
            high_i += 1
            cum_vol += hist_vols[high_i]
        else:
            low_i -= 1
            cum_vol += hist_vols[low_i]
    val = round(float(bins[low_i]), 2)
    vah = round(float(bins[high_i + 1]), 2)

    swing_high_idx = int(recent_20["high"].idxmax())
    swing_low_idx = int(recent_20["low"].idxmin())
    anchor_idx = min(swing_high_idx, swing_low_idx)
    avwap_slice = df.iloc[anchor_idx:].copy()
    tp = (avwap_slice["high"] + avwap_slice["low"] + avwap_slice["close"]) / 3.0
    vols = avwap_slice["volume"].replace(0, 1.0)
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
                with open(cache_path, "r", encoding="utf-8") as f:
                    return pd.DataFrame(json.load(f))
        resp = requests.get(SCRIPMASTER_URL, timeout=25)
        resp.raise_for_status()
        data = resp.json()
        with open(cache_path, "w", encoding="utf-8") as f:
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
        "price": round(price, 2),
        "delta": round(delta, 4),
        "gamma": round(gamma, 6),
        "daily_theta": round(daily_theta, 3),
        "gamma_theta_ratio": round(gamma_theta_ratio, 4),
    }

def fetch_nifty_option_chain_candidates(
    scrip_df: pd.DataFrame, spot: float, direction: str, now_dt: datetime.datetime
) -> dict:
    if scrip_df is None or scrip_df.empty:
        return {}

    opt_type = "CE" if direction == "BULLISH" else "PE"
    df = scrip_df[
        (scrip_df["exch_seg"] == "NFO")
        & (scrip_df["name"] == "NIFTY")
        & (scrip_df["instrumenttype"] == "OPTIDX")
        & (scrip_df["symbol"].str.endswith(opt_type))
    ].copy()

    if df.empty:
        return {}

    df["strike_val"] = pd.to_numeric(df["strike"], errors="coerce") / 100.0
    df["lotsize"] = pd.to_numeric(df["lotsize"], errors="coerce").fillna(65).astype(int)
    df["expiry_dt"] = pd.to_datetime(df["expiry"], format="%d%b%Y", errors="coerce")
    df = df.dropna(subset=["strike_val", "expiry_dt"])

    today_date = now_dt.date()
    df["dte"] = (df["expiry_dt"].dt.date - today_date).apply(lambda d: d.days)
    valid = df[(df["dte"] >= 1) & (df["dte"] <= 12)]
    if valid.empty:
        return {}

    target_dte = int(valid["dte"].min())
    chain = valid[valid["dte"] == target_dte].copy()

    atm_strike = round(spot / 50.0) * 50.0
    step = 50.0 if direction == "BULLISH" else -50.0

    cands = {}
    for label, offset in [("atm", 0), ("otm1", 2), ("otm2", 4), ("otm3", 6)]:
        k = atm_strike + (offset * step)
        match = chain[np.isclose(chain["strike_val"], k)]
        if not match.empty:
            row = match.iloc[0]
            cands[label] = {
                "token": str(row["token"]),
                "symbol": str(row["symbol"]),
                "strike": float(row["strike_val"]),
                "lotsize": int(row["lotsize"]),
                "dte": target_dte,
            }
    return cands
def select_optimal_gamma_theta_structure(
    smart_api,
    candidates: dict,
    spot: float,
    vix: float,
    direction: str,
    deployable_capital: float,
    risk_budget_inr: float,
    regime_mode: str,
) -> Optional[dict]:
    if not candidates or "atm" not in candidates or "otm2" not in candidates:
        return None

    tokens = [v["token"] for v in candidates.values()]
    ltps = {}
    for attempt in range(1, 4):
        time.sleep(0.55 + random.uniform(0.05, 0.25))
        try:
            resp = smart_api.getMarketData("LTP", {"NFO": tokens})
            if resp and resp.get("status") and resp.get("data", {}).get("fetched"):
                for item in resp["data"]["fetched"]:
                    ltps[str(item["symbolToken"])] = float(item["ltp"])
                break
        except Exception as e:
            print(f"[CHAIN_LTP_ERR {attempt}/3] {e}")
            if attempt < 3:
                time.sleep(1.2 * attempt)
    if not ltps:
        return None

    atm = candidates["atm"]
    otm1 = candidates.get("otm1", candidates["otm2"])
    otm2 = candidates["otm2"]
    otm3 = candidates.get("otm3", otm2)

    atm_ltp = ltps.get(atm["token"], 0.0)
    otm2_ltp = ltps.get(otm2["token"], 0.0)
    lotsize = atm["lotsize"]
    dte = atm["dte"]
    opt_type = "CE" if direction == "BULLISH" else "PE"

    best_otm = otm1
    best_score = -1.0
    for cand in (otm1, otm2, otm3):
        c_ltp = ltps.get(cand["token"], 0.0)
        if c_ltp >= 8.0:
            greeks = compute_bs_greeks(spot, cand["strike"], float(dte), vix, opt_type)
            score = greeks["gamma_theta_ratio"] / c_ltp
            if score > best_score:
                best_score = score
                best_otm = cand
    best_otm_ltp = ltps.get(best_otm["token"], 0.0)

    if atm_ltp <= 15.0 or best_otm_ltp <= 8.0:
        return None

    if regime_mode == "PHASED_BACKSPREAD" and otm2_ltp > 6.0 and (2.0 * otm2_ltp) <= (atm_ltp * 1.15):
        margin_per_combo = 38000.0
        max_combos = min(25, int(deployable_capital // margin_per_combo))
        if max_combos >= 1:
            short_lots = max_combos
            long_lots = min(50, max_combos * 2)
            net_entry = round(max((2.0 * otm2_ltp) - atm_ltp, 5.0), 2)
            cap_deployed = round(short_lots * margin_per_combo, 2)
            return {
                "structure_type": "PHASED_1X2_BACKSPREAD",
                "direction": direction,
                "dte": dte,
                "lotsize": lotsize,
                "primary_leg": {**otm2, "side": "BUY", "lots": long_lots, "entry_ltp": otm2_ltp},
                "secondary_leg": {**atm, "side": "SELL", "lots": short_lots, "entry_ltp": atm_ltp},
                "long_lots": long_lots,
                "short_lots": short_lots,
                "primary_lots": long_lots,
                "secondary_lots": short_lots,
                "entry_price": net_entry,
                "capital_deployed": cap_deployed,
            }

    combo_cost_per_lot = (atm_ltp + best_otm_ltp) * lotsize
    if combo_cost_per_lot > 0 and deployable_capital >= combo_cost_per_lot:
        lots_by_cap = int(deployable_capital // combo_cost_per_lot)
        lots_by_risk = max(1, int(risk_budget_inr // max(combo_cost_per_lot * 0.22, 1.0)))
        lots = max(1, min(25, lots_by_cap, lots_by_risk))
        cap_deployed = round(lots * combo_cost_per_lot, 2)
        return {
            "structure_type": "TREND_ACCEL_ATM_OTM",
            "direction": direction,
            "dte": dte,
            "lotsize": lotsize,
            "primary_leg": {**atm, "side": "BUY", "lots": lots, "entry_ltp": atm_ltp},
            "secondary_leg": {**best_otm, "side": "BUY", "lots": lots, "entry_ltp": best_otm_ltp},
            "long_lots": lots * 2,
            "short_lots": 0,
            "primary_lots": lots,
            "secondary_lots": lots,
            "entry_price": round(atm_ltp + best_otm_ltp, 2),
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

def compute_sharpe_tstat(records: list) -> dict:
    if not records:
        return {"days": 0, "mean_ret": 0.0, "sharpe": 0.0, "t_stat": 0.0}

    if isinstance(records[0], dict):
        vals = [float(t.get("pnl_pct", 0.0)) for t in records]
    else:
        vals = [float(x) for x in records]

    arr = np.array(vals, dtype=float)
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

def generate_gemini_audit(summary_payload) -> str:
    api_key = os.getenv("GEMINI_API_KEY", "").strip()
    if not api_key:
        return "Gemini Audit: API key not configured; quantitative ledger metrics logged."

    if isinstance(summary_payload, dict):
        snapshot_text = json.dumps(
            {
                "day": summary_payload.get("forward_test_day"),
                "current_capital": summary_payload.get("current_capital"),
                "peak_capital": summary_payload.get("peak_capital"),
                "max_drawdown_pct": summary_payload.get("max_drawdown_pct"),
                "recent_trades": summary_payload.get("trade_history", [])[-15:],
            },
            indent=2,
        )
    else:
        snapshot_text = str(summary_payload)

    prompt = (
        "You are a quantitative NSE Nifty F&O risk auditor reviewing v11.0-Apex-Manifold. "
        "Provide 3 crisp, plain-text bullet points (no markdown asterisks) evaluating: "
        "(1) Capital preservation & drawdown shield, (2) Gamma/|Theta| convexity & execution slippage, "
        "and (3) Specific parameter discipline for the next session.\n\n"
        f"LEDGER SNAPSHOT:\n{snapshot_text}"
    )
        try:
        from google import genai
        client = genai.Client(api_key=api_key)
        for model_name in ("gemini-3.5-flash-lite", "gemini-2.5-flash", "gemini-2.0-flash"):
            for attempt in range(2):
                try:
                    resp = client.models.generate_content(
                        model=model_name,
                        contents=prompt,
                    )
                    if resp and resp.text:
                        return resp.text.strip()
                except Exception as inner_e:
                    if "503" in str(inner_e) or "429" in str(inner_e):
                        time.sleep(2.0)
                        continue
                    break
        return "Gemini Audit: Models temporarily busy; quantitative ledger metrics logged."
    except Exception as e:
        return f"Gemini Audit Error: {e}"
