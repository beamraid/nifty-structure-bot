import os
import json
import time
import requests
import pyotp
import pandas as pd
from datetime import datetime, timedelta, timezone
from SmartApi import SmartConnect

try:
    from google import genai
except ImportError:
    genai = None

IST = timezone(timedelta(hours=5, minutes=30))

NSE_HOLIDAYS = {
    # Remainder of 2026
    "2026-12-25",
    # 2027 NSE Weekday Holidays (Provisional until official Dec 2026 NSE Circular)
    "2027-01-26",
    "2027-03-10",
    "2027-03-22",
    "2027-03-26",
    "2027-04-14",
    "2027-04-15",
    "2027-04-19",
    "2027-05-17",
    "2027-06-15",
    "2027-06-16",
    "2027-10-29",
}


def now_ist() -> datetime:
    return datetime.now(IST)


def is_trading_day(dt: datetime = None) -> bool:
    dt = dt or now_ist()
    if dt.weekday() >= 5:
        return False
    if dt.strftime("%Y-%m-%d") in NSE_HOLIDAYS:
        return False
    return True


def atomic_write_json(filepath: str, data: dict) -> None:
    tmp_path = f"{filepath}.tmp"
    with open(tmp_path, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=2)
    os.replace(tmp_path, filepath)


def send_telegram(message: str) -> None:
    token = os.environ.get("TELEGRAM_BOT_TOKEN", "").strip()
    chat_id = os.environ.get("TELEGRAM_CHAT_ID", "").strip()
    if not token or not chat_id:
        print("Telegram credentials missing; skipping alert.")
        return

    exec_stamp = f"\n\n[Executed: {now_ist().strftime('%H:%M:%S')} IST]"
    full_message = f"{message.strip()}{exec_stamp}"

    tg_host = "api.telegram.org"
    url = f"https://{tg_host}/bot{token}/sendMessage"
    payload = {
        "chat_id": chat_id,
        "text": full_message[:4000],
        "disable_web_page_preview": True
    }
    for attempt in range(3):
        try:
            resp = requests.post(url, json=payload, timeout=12)
            if resp.status_code == 200:
                return
            print(f"Telegram HTTP {resp.status_code}: {resp.text}")
        except Exception as e:
            print(f"Telegram error (attempt {attempt + 1}): {e}")
        time.sleep(2)


class AngelClient:
    NIFTY_SPOT_TOKEN = "99926000"
    INDIA_VIX_TOKEN = "99926017"

    def __init__(self):
        self.api_key = os.environ["ANGEL_API_KEY"].strip()
        self.client_code = os.environ["ANGEL_CLIENT_CODE"].strip()
        self.mpin = os.environ["ANGEL_MPIN"].strip()
        self.totp_secret = os.environ["ANGEL_TOTP_SECRET"].strip()
        self.smart_api = SmartConnect(api_key=self.api_key)
        self._scrip_df = None

    def login(self) -> None:
        for attempt in range(3):
            try:
                totp = pyotp.TOTP(self.totp_secret).now()
                session = self.smart_api.generateSession(self.client_code, self.mpin, totp)
                if session and session.get("status"):
                    return
                raise RuntimeError(f"Angel login failed: {session}")
            except Exception as e:
                if attempt == 2:
                    raise
                print(f"Login retry {attempt + 1} after error: {e}")
                time.sleep(5)

    def fetch_candles(self, exchange: str, token: str, interval: str, days_back: int) -> pd.DataFrame:
        to_dt = now_ist()
        from_dt = to_dt - timedelta(days=days_back)
        params = {
            "exchange": exchange,
            "symboltoken": token,
            "interval": interval,
            "fromdate": from_dt.strftime("%Y-%m-%d 09:15"),
            "todate": to_dt.strftime("%Y-%m-%d %H:%M")
        }
        for attempt in range(4):
            try:
                time.sleep(1.5)
                res = self.smart_api.getCandleData(params)
                if res and res.get("status") and res.get("data"):
                    df = pd.DataFrame(
                        res["data"],
                        columns=["timestamp", "open", "high", "low", "close", "volume"]
                    )
                    df["timestamp"] = pd.to_datetime(df["timestamp"])
                    for col in ["open", "high", "low", "close", "volume"]:
                        df[col] = pd.to_numeric(df[col], errors="coerce")
                    return df.dropna(subset=["open", "high", "low", "close"]).reset_index(drop=True)
                err_msg = res.get("message", "Empty data") if isinstance(res, dict) else str(res)
                print(f"Candle fetch empty/blocked (attempt {attempt + 1}/4) [{interval}]: {err_msg}")
            except Exception as e:
                print(f"Candle fetch retry {attempt + 1}/4 ({interval}): {e}")

            if attempt < 3:
                time.sleep(3 * (attempt + 1))
        return pd.DataFrame()
    def load_scrip_master(self) -> pd.DataFrame:
        if self._scrip_df is not None:
            return self._scrip_df
        scrip_host = ".".join(["margincalculator", "angelbroking", "com"])
        url = f"https://{scrip_host}/OpenAPI_File/files/OpenAPIScripMaster.json"
        resp = requests.get(url, timeout=25)
        resp.raise_for_status()
        df = pd.DataFrame(resp.json())
        nifty_opts = df[
            (df["exch_seg"] == "NFO") &
            (df["name"] == "NIFTY") &
            (df["instrumenttype"] == "OPTIDX")
        ].copy()
        nifty_opts["strike_num"] = pd.to_numeric(nifty_opts["strike"], errors="coerce") / 100.0
        nifty_opts["expiry_dt"] = pd.to_datetime(nifty_opts["expiry"], format="%d%b%Y", errors="coerce")
        nifty_opts["lotsize_num"] = pd.to_numeric(nifty_opts["lotsize"], errors="coerce").fillna(65).astype(int)
        self._scrip_df = nifty_opts.dropna(subset=["strike_num", "expiry_dt"])
        return self._scrip_df

    def select_option_contract(self, spot_price: float, direction: str, is_expiry_day: bool) -> dict:
        opts = self.load_scrip_master()
        today_date = pd.Timestamp(now_ist().date())
        valid_expiries = sorted(opts[opts["expiry_dt"] >= today_date]["expiry_dt"].unique())
        if not valid_expiries:
            raise RuntimeError("No active NIFTY weekly expiries found in ScripMaster.")

        target_expiry = valid_expiries[0]
        atm_strike = round(spot_price / 50.0) * 50.0

        if direction == "LONG":
            opt_type = "CE"
            strike = atm_strike - 50.0 if is_expiry_day else atm_strike
        else:
            opt_type = "PE"
            strike = atm_strike + 50.0 if is_expiry_day else atm_strike

        match = opts[
            (opts["expiry_dt"] == target_expiry) &
            (opts["strike_num"] == strike) &
            (opts["symbol"].str.endswith(opt_type))
        ]
        if match.empty:
            raise RuntimeError(f"Contract not found for NIFTY {strike} {opt_type} ({target_expiry.date()})")

        row = match.iloc[0]
        token = str(row["token"])
        symbol = str(row["symbol"])
        lot_size = int(row["lotsize_num"])

        time.sleep(1.0)
        quote = self.smart_api.getMarketData("FULL", {"NFO": [token]})
        fetched = quote.get("data", {}).get("fetched", [])
        if not fetched:
            raise RuntimeError(f"No live market quote returned for {symbol}")

        q = fetched[0]
        ltp = float(q.get("ltp", 0.0))
        depth = q.get("depth", {})
        best_bid = float(depth.get("buy", [{}])[0].get("price", ltp))
        best_ask = float(depth.get("sell", [{}])[0].get("price", ltp))
        spread = max(0.0, best_ask - best_bid)

        return {
            "token": token,
            "symbol": symbol,
            "strike": strike,
            "opt_type": opt_type,
            "expiry": target_expiry.strftime("%Y-%m-%d"),
            "lot_size": lot_size,
            "ltp": ltp,
            "bid": best_bid,
            "ask": best_ask,
            "spread": spread
        }

    def get_option_ltp(self, token: str) -> float:
        time.sleep(1.0)
        res = self.smart_api.ltpData("NFO", "", token)
        if res and res.get("status") and res.get("data"):
            return float(res["data"]["ltp"])
        raise RuntimeError(f"Failed to fetch LTP for option token {token}")
