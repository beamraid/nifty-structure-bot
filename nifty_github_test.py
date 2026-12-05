import os
import json
import pyotp
import requests
import numpy as np
import pandas as pd
from datetime import datetime, timedelta
import pytz
from SmartApi import SmartConnect
from google import genai
from google.genai import types

# ==========================================
# CONFIGURATION & CONSTANTS
# ==========================================
IST = pytz.timezone("Asia/Kolkata")
STATE_FILE = "state.json"

NIFTY_TOKEN = "99926000"    # NSE Nifty 50 Index
VIX_TOKEN = "99926017"      # NSE India VIX
LOT_SIZE = 75               # Nifty 50 standard lot size
INITIAL_CAPITAL = 100000.0  # ₹1,00,000 simulated base

# NSE 2026 Market Holidays (YYYY-MM-DD)
NSE_HOLIDAYS = {
    "2026-01-26", "2026-03-03", "2026-03-26", "2026-03-31",
    "2026-04-03", "2026-04-14", "2026-05-01", "2026-05-28",
    "2026-06-26", "2026-09-14", "2026-10-02", "2026-10-20",
    "2026-11-10", "2026-11-24", "2026-12-25"
}

# Environment Variables (GitHub Secrets)
GEMINI_API_KEY = os.environ.get("GEMINI_API_KEY", "").strip()
TG_TOKEN = os.environ.get("TELEGRAM_BOT_TOKEN", "").strip()
TG_CHAT_ID = os.environ.get("TELEGRAM_CHAT_ID", "").strip()
ANGEL_API_KEY = os.environ.get("ANGEL_API_KEY", "").strip()
ANGEL_CLIENT_CODE = os.environ.get("ANGEL_CLIENT_CODE", "").strip()
ANGEL_MPIN = os.environ.get("ANGEL_MPIN", "").strip()
ANGEL_TOTP_SECRET = os.environ.get("ANGEL_TOTP_SECRET", "").strip()
GITHUB_EVENT_NAME = os.environ.get("GITHUB_EVENT_NAME", "schedule")


# ==========================================
# STATE MANAGEMENT & MONTE CARLO THROTTLE
# ==========================================
def load_state():
    if os.path.exists(STATE_FILE):
        with open(STATE_FILE, "r") as f:
            return json.load(f)
    return {
        "start_date": datetime.now(IST).strftime("%Y-%m-%d"),
        "days_elapsed": 0,
        "last_run_date": "",
        "capital": INITIAL_CAPITAL,
        "peak_capital": INITIAL_CAPITAL,
        "consecutive_losses": 0,
        "base_lots": 2,
        "active_position": None,
        "trade_history": [],
        "pdh": None,
        "pdl": None,
        "pdc": None,
        "atr_1h": 25.0,
        "pdr_squeeze": False
    }


def save_state(state):
    with open(STATE_FILE, "w") as f:
        json.dump(state, f, indent=2)


def calculate_dynamic_lots(state):
    """Monte Carlo drawdown & 3-loss streak lot throttling."""
    capital = state["capital"]
    peak = max(state["peak_capital"], capital)
    drawdown_pct = ((peak - capital) / peak) * 100.0 if peak > 0 else 0.0

    history = state["trade_history"]
    if len(history) >= 10:
        pnls = [t["pnl"] for t in history[-30:]]
        sim_paths = np.random.choice(pnls, size=(500, 20), replace=True)
        sim_equity = capital + np.cumsum(sim_paths, axis=1)
        ruin_prob = float(np.mean(np.min(sim_equity, axis=1) < (INITIAL_CAPITAL * 0.75)) * 100.0)
    else:
        ruin_prob = 0.0

    if state["consecutive_losses"] >= 3 or drawdown_pct >= 12.0 or ruin_prob >= 15.0:
        return 1, f"THROTTLED (Streak:{state['consecutive_losses']}, DD:{drawdown_pct:.1f}%, MC_Risk:{ruin_prob:.1f}%)"
    elif drawdown_pct >= 6.0:
        return 1, f"DEFENSIVE (DD:{drawdown_pct:.1f}%)"
    return state["base_lots"], f"NORMAL (DD:{drawdown_pct:.1f}%, MC_Risk:{ruin_prob:.1f}%)"


# ==========================================
# TELEGRAM & GEMINI HELPERS
# ==========================================
def send_telegram(message):
    if not TG_TOKEN or not TG_CHAT_ID:
        print("Telegram credentials missing; skipping alert.")
        return
    url = f"https://telegram.org{TG_TOKEN}/sendMessage"
    payload = {
        "chat_id": TG_CHAT_ID,
        "text": message,
        "parse_mode": "Markdown"
    }
    try:
        r = requests.post(url, json=payload, timeout=15)
        if not r.ok:
            print(f"Telegram API error: {r.text}")
    except Exception as e:
        print(f"Telegram send exception: {e}")


def get_gemini_validation(context_summary):
    """Uses Gemini Flash via google-genai SDK to audit trade setup."""
    if not GEMINI_API_KEY:
        return "Gemini key missing; rule-based signal approved."
    try:
        client = genai.Client(api_key=GEMINI_API_KEY)
        prompt = (
            "You are a quantitative Nifty 50 options risk auditor. "
            "Review this intraday paper-trade snapshot in 3 concise bullet points "
            "(Setup Quality, Trap/Breakout Alignment, Key Risk):\n\n"
            f"{context_summary}"
        )
        response = client.models.generate_content(
            model="gemini-2.5-flash",
            contents=prompt,
            config=types.GenerateContentConfig(
                temperature=0.2,
                max_output_tokens=220
            )
        )
        return response.text.strip()
    except Exception as e:
        return f"Gemini audit unavailable ({e}); proceeding on deterministic rules."


# ==========================================
# ANGEL ONE SMARTAPI DATA ENGINE (READ-ONLY)
# ==========================================
def connect_angel():
    smart_api = SmartConnect(api_key=ANGEL_API_KEY)
    totp = pyotp.TOTP(ANGEL_TOTP_SECRET).now()
    session = smart_api.generateSession(ANGEL_CLIENT_CODE, ANGEL_MPIN, totp)
    if not session.get("status"):
        raise RuntimeError(f"Angel One login failed: {session}")
    return smart_api


def fetch_ltp(smart_api, symbol, token):
    res = smart_api.ltpData("NSE", symbol, token)
    if not res or not res.get("status"):
        raise RuntimeError(f"LTP fetch failed for {symbol}: {res}")
    return float(res["data"]["ltp"])


def fetch_candles(smart_api, token, interval, days_back):
    now = datetime.now(IST)
    from_dt = (now - timedelta(days=days_back)).strftime("%Y-%m-%d 09:15")
    to_dt = now.strftime("%Y-%m-%d %H:%M")
    params = {
        "exchange": "NSE",
        "symboltoken": token,
        "interval": interval,
        "fromdate": from_dt,
        "todate": to_dt
    }
    res = smart_api.getCandleData(params)
    if not res or not res.get("status") or not res.get("data"):
        return pd.DataFrame()
    df = pd.DataFrame(res["data"], columns=["timestamp", "open", "high", "low", "close", "volume"])
    for col in ["open", "high", "low", "close"]:
        df[col] = df[col].astype(float)
    return df


def compute_levels_and_atr(smart_api):
    daily_df = fetch_candles(smart_api, NIFTY_TOKEN, "ONE_DAY", 10)
    if len(daily_df) < 2:
        raise RuntimeError("Insufficient daily candles to compute PDH/PDL.")

    today_str = datetime.now(IST).strftime("%Y-%m-%d")
    last_row_date = str(daily_df.iloc[-1]["timestamp"])[:10]
    prev_day = daily_df.iloc[-2] if last_row_date == today_str else daily_df.iloc[-1]

    pdh = float(prev_day["high"])
    pdl = float(prev_day["low"])
    pdc = float(prev_day["close"])
    pdr = pdh - pdl
    pdr_squeeze = pdr <= 120.0

    hourly_df = fetch_candles(smart_api, NIFTY_TOKEN, "ONE_HOUR", 10)
    if len(hourly_df) >= 15:
        high = hourly_df["high"]
        low = hourly_df["low"]
        prev_close = hourly_df["close"].shift(1)
        tr = pd.concat([
            high - low,
            (high - prev_close).abs(),
            (low - prev_close).abs()
        ], axis=1).max(axis=1)
        raw_atr = float(tr.rolling(14).mean().iloc[-1])
        atr_1h = max(20.0, min(40.0, round(raw_atr, 2)))
    else:
        atr_1h = 25.0

    return pdh, pdl, pdc, pdr, pdr_squeeze, atr_1h


# ==========================================
# STRIKE SELECTION & PAPER EXECUTION
# ==========================================
def select_option_strike(spot, direction, now_ist):
    """Thursday expiry: 1-strike ITM shift; other days: ATM."""
    atm = round(spot / 50.0) * 50
    is_thursday = (now_ist.weekday() == 3)
    if direction == "CE":
        strike = atm - 50 if is_thursday else atm
    else:
        strike = atm + 50 if is_thursday else atm
    tag = "1-Strike ITM (Expiry)" if is_thursday else "ATM"
    return strike, tag


def run_agent():
    now_ist = datetime.now(IST)
    today_str = now_ist.strftime("%Y-%m-%d")
    is_manual_test = (GITHUB_EVENT_NAME == "workflow_dispatch")

    # 1. Market Holiday & Weekend Gate
    is_closed = (now_ist.weekday() >= 5) or (today_str in NSE_HOLIDAYS)
    market_open_time = now_ist.replace(hour=9, minute=15, second=0, microsecond=0)
    market_close_time = now_ist.replace(hour=15, minute=30, second=0, microsecond=0)
    in_hours = market_open_time <= now_ist <= market_close_time

    if (is_closed or not in_hours) and not is_manual_test:
        print(f"[{now_ist.strftime('%Y-%m-%d %H:%M IST')}] Market closed. Exiting cleanly.")
        return

    state = load_state()

    # Track 180-day forward test counter on new trading days
    if state["last_run_date"] != today_str and not is_closed:
        state["days_elapsed"] += 1
        state["last_run_date"] = today_str

    # 2. Connect & Fetch Live Market Snapshot (100% Read-Only)
    smart_api = connect_angel()
    nifty_ltp = fetch_ltp(smart_api, "NIFTY", NIFTY_TOKEN)
    vix_ltp = fetch_ltp(smart_api, "INDIA VIX", VIX_TOKEN)
    pdh, pdl, pdc, pdr, pdr_squeeze, atr_1h = compute_levels_and_atr(smart_api)

    state["pdh"] = pdh
    state["pdl"] = pdl
    state["pdc"] = pdc
    state["atr_1h"] = atr_1h
    state["pdr_squeeze"] = pdr_squeeze

    # Fetch recent 5-min intraday candles to detect 5-45 pt sweeps
    intra_df = fetch_candles(smart_api, NIFTY_TOKEN, "FIVE_MINUTE", 2)
    today_candles = intra_df[intra_df["timestamp"].str.startswith(today_str)] if not intra_df.empty else pd.DataFrame()

    session_high = float(today_candles["high"].max()) if not today_candles.empty else nifty_ltp
    session_low = float(today_candles["low"].min()) if not today_candles.empty else nifty_ltp

    # Manual workflow_dispatch diagnostic run (when market is closed)
    if is_manual_test and (is_closed or not in_hours):
        lots, throttle_status = calculate_dynamic_lots(state)
