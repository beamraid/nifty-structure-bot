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

IST = pytz.timezone("Asia/Kolkata")
STATE_FILE = "state.json"

NIFTY_TOKEN = "99926000"
VIX_TOKEN = "99926017"
LOT_SIZE = 75
INITIAL_CAPITAL = 100000.0

NSE_HOLIDAYS = {
    "2026-01-26", "2026-03-03", "2026-03-26", "2026-03-31",
    "2026-04-03", "2026-04-14", "2026-05-01", "2026-05-28",
    "2026-06-26", "2026-09-14", "2026-10-02", "2026-10-20",
    "2026-11-10", "2026-11-24", "2026-12-25"
}

GEMINI_API_KEY = os.environ.get("GEMINI_API_KEY", "").strip()
TG_TOKEN = os.environ.get("TELEGRAM_BOT_TOKEN", "").strip()
TG_CHAT_ID = os.environ.get("TELEGRAM_CHAT_ID", "").strip()
ANGEL_API_KEY = os.environ.get("ANGEL_API_KEY", "").strip()
ANGEL_CLIENT_CODE = os.environ.get("ANGEL_CLIENT_CODE", "").strip()
ANGEL_MPIN = os.environ.get("ANGEL_MPIN", "").strip()
ANGEL_TOTP_SECRET = os.environ.get("ANGEL_TOTP_SECRET", "").strip()
GITHUB_EVENT_NAME = os.environ.get("GITHUB_EVENT_NAME", "schedule")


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


def send_telegram(message):
    if not TG_TOKEN or not TG_CHAT_ID:
        print("Telegram credentials missing; skipping alert.")
        return
    host = "".join(["api", ".", "telegram", ".", "org"])
    url = f"https://{host}/bot{TG_TOKEN}/sendMessage"
    payload = {
        "chat_id": TG_CHAT_ID,
        "text": message,
        "parse_mode": "Markdown"
    }
    try:
        r = requests.post(url, json=payload, timeout=15)
        if not r.ok:
            print(f"Telegram API error ({r.status_code}): {r.text}")
        else:
            print("Telegram alert sent successfully.")
    except Exception as e:
        print(f"Telegram send exception: {e}")


def get_gemini_validation(context_summary):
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


def select_option_strike(spot, direction, now_ist):
    atm = round(spot / 50.0) * 50
    is_thursday = (now_ist.weekday() == 3)
    if direction == "CE":
        strike = atm - 50 if is_thursday else atm
    else:
        strike = atm + 50 if is_thursday else atm
    tag = "1-Strike ITM (Expiry)" if is_thursday else "ATM"
    return strike, tag


def manage_open_position(state, pos, nifty_ltp, now_ist, today_str):
    direction = pos["direction"]
    entry_spot = pos["entry_spot"]
    sl_spot = pos["sl_spot"]
    tp_spot = pos["tp_spot"]
    lots = pos["lots"]
    exit_reason = None
    if direction == "CE":
        if nifty_ltp <= sl_spot:
            exit_reason = "STOP_LOSS"
        elif nifty_ltp >= tp_spot:
            exit_reason = "TARGET_HIT"
    else:
        if nifty_ltp >= sl_spot:
            exit_reason = "STOP_LOSS"
        elif nifty_ltp <= tp_spot:
            exit_reason = "TARGET_HIT"
    if now_ist.hour == 15 and now_ist.minute >= 15 and not exit_reason:
        exit_reason = "EOD_SQUARE_OFF"
    if not exit_reason:
        return False
    delta = 0.65 if "ITM" in pos["strike_tag"] else 0.55
    spot_move = (nifty_ltp - entry_spot) if direction == "CE" else (entry_spot - nifty_ltp)
    gross_pnl = spot_move * delta * lots * LOT_SIZE
    slippage_charges = 60.0 * lots
    net_pnl = round(gross_pnl - slippage_charges, 2)
    state["capital"] = round(state["capital"] + net_pnl, 2)
    state["peak_capital"] = max(state["peak_capital"], state["capital"])
    state["consecutive_losses"] = 0 if net_pnl > 0 else (state["consecutive_losses"] + 1)
    state["trade_history"].append({
        "date": today_str,
        "setup": pos["setup"],
        "direction": direction,
        "strike": pos["strike"],
        "lots": lots,
        "entry_spot": entry_spot,
        "exit_spot": nifty_ltp,
        "pnl": net_pnl,
        "reason": exit_reason
    })
    state["active_position"] = None
    exit_msg = (
        f"🏁 *PAPER EXIT ({exit_reason})*\n"
        f"• *Contract:* `{pos['strike']} {direction}` ({pos['strike_tag']})\n"
        f"• *Spot:* `{entry_spot:.2f}` -> `{nifty_ltp:.2f}`\n"
        f"• *Net P&L:* `₹{net_pnl:+,.2f}` ({lots} lots)\n"
        f"• *Capital:* `₹{state['capital']:,.2f}` | *Loss Streak:* `{state['consecutive_losses']}`"
    )
    send_telegram(exit_msg)
    return True


def evaluate_new_entry(state, nifty_ltp, vix_ltp, session_high, session_low, pdh, pdl, pdr_squeeze, atr_1h, now_ist):
    is_thursday = (now_ist.weekday() == 3)
    past_cutoff = is_thursday and (now_ist.hour > 14 or (now_ist.hour == 14 and now_ist.minute >= 15))
    if state["active_position"] or past_cutoff:
        return
    signal_dir = None
    setup_name = None
    sweep_up = session_high - pdh
    if 5.0 <= sweep_up <= 45.0 and nifty_ltp <= (pdh - 15.0):
        signal_dir = "PE"
        setup_name = f"PDH Liquidity Trap (+{sweep_up:.1f} pt sweep)"
    sweep_down = pdl - session_low
    if not signal_dir and 5.0 <= sweep_down <= 45.0 and nifty_ltp >= (pdl + 15.0):
        signal_dir = "CE"
        setup_name = f"PDL Liquidity Trap (-{sweep_down:.1f} pt sweep)"
    if not signal_dir and vix_ltp >= 13.5 and (not pdr_squeeze or vix_ltp >= 15.0):
