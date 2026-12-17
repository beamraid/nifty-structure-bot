from __future__ import annotations

import math
import os
from typing import Any
from zoneinfo import ZoneInfo

import pandas as pd
import requests

IST = ZoneInfo("Asia/Kolkata")
STATE_FILE = "state.json"
SCRIPMASTER_URL = "https://angelbroking.com"
NIFTY_LOT_SIZE = 65
HARD_MAX_DEPLOYMENT = 5_000_000.0
STRIKE_STEP = 50


def send_telegram_alert(message: str) -> bool:
  token = os.getenv("TELEGRAM_BOT_TOKEN", "").strip()
  chat_id = os.getenv("TELEGRAM_CHAT_ID", "").strip()
  if not token or not chat_id:
    return False
  url = f"https://telegram.org{token}/sendMessage"
  try:
    resp = requests.post(
        url, json={"chat_id": chat_id, "text": message}, timeout=10
    )
    return resp.status_code == 200
  except requests.RequestException:
    return False


def compute_fno_charges(turnover: float, is_sell_leg: bool = False) -> float:
  """Statutory Indian F&O charges + conservative tiered slippage estimate."""
  brokerage = 20.0
  stt = turnover * (0.001 if is_sell_leg else 0.0)
  exchange_txn = turnover * 0.0003503
  sebi = turnover * 0.000001
  stamp = turnover * (0.0 if is_sell_leg else 0.00003)
  gst = 0.18 * (brokerage + exchange_txn + sebi)
  slippage = max(18.0, turnover * 0.0006)
  return round(brokerage + stt + exchange_txn + sebi + stamp + gst + slippage, 2)


def compute_dynamic_kelly_alloc(state: dict[str, Any]) -> dict[str, float | bool]:
  """v11.1 sizing: caps warm-up (<15 completed trades) risk at 2.5%."""
  max_dd = float(state.get("max_drawdown_pct", 0.0))
  loss_streak = int(state.get("loss_streak", 0))
  total_trades = int(
      state.get("total_trades", len(state.get("trade_history", [])))
  )

  if max_dd >= 18.0:
    return {"halted": True, "risk_pct": 0.0, "max_alloc_pct": 0.0}

  if total_trades < 15:
    risk_pct = 0.025
    max_alloc_pct = 0.65
  elif max_dd >= 12.0:
    risk_pct = 0.030
    max_alloc_pct = 0.72
  elif max_dd >= 7.5:
    risk_pct = 0.040
    max_alloc_pct = 0.82
  else:
    risk_pct = 0.065
    max_alloc_pct = 0.92

  if loss_streak >= 2:
    risk_pct *= 0.65
    max_alloc_pct *= 0.80

  return {
      "halted": False,
      "risk_pct": round(risk_pct, 4),
      "max_alloc_pct": round(max_alloc_pct, 4),
  }
def compute_institutional_levels(df: pd.DataFrame) -> dict[str, float]:
  """Volume Profile (POC/VAH/VAL), session AVWAP, and rolling ATR14."""
  typical = (df["high"] + df["low"] + df["close"]) / 3.0
  vol = df["volume"].replace(0, 1.0)
  avwap = float((typical * vol).sum() / vol.sum())

  bins = pd.cut(typical, bins=24)
  vp = df.groupby(bins, observed=False)["volume"].sum()
  poc_bin = vp.idxmax()
  poc = float((poc_bin.left + poc_bin.right) / 2.0)

  total_vol = float(vp.sum())
  sorted_vp = vp.sort_values(ascending=False)
  cum = sorted_vp.cumsum()
  va_bins = sorted_vp[cum <= total_vol * 0.70].index
  vah = float(max(b.right for b in va_bins)) if len(va_bins) else poc
  val = float(min(b.left for b in va_bins)) if len(va_bins) else poc

  prev_close = df["close"].shift(1).fillna(df["close"])
  tr = pd.concat(
      [
          df["high"] - df["low"],
          (df["high"] - prev_close).abs(),
          (df["low"] - prev_close).abs(),
      ],
      axis=1,
  ).max(axis=1)
  atr14 = float(tr.rolling(14, min_periods=1).mean().iloc[-1])

  return {
      "avwap": avwap,
      "poc": poc,
      "vah": vah,
      "val": val,
      "atr14": max(atr14, 8.0),
  }


def is_unconfirmed_boundary_chase(
    direction: str,
    spot: float,
    bar_close: float,
    daily_df: pd.DataFrame | None,
    lookback: int = 15,
    buffer_pts: float = 25.0,
) -> bool:
  """Blocks chasing into a multi-session floor/ceiling without a confirmed close outside it."""
  if daily_df is None or daily_df.empty:
    return False
  window = daily_df.tail(lookback)
  floor_px = float(window["low"].min())
  ceil_px = float(window["high"].max())

  if direction == "BEAR" and (floor_px - buffer_pts) <= spot <= (floor_px + buffer_pts):
    return bar_close >= floor_px
  if direction == "BULL" and (ceil_px - buffer_pts) <= spot <= (ceil_px + buffer_pts):
    return bar_close <= ceil_px
  return False


def fetch_scripmaster_df(timeout: int = 20) -> pd.DataFrame:
  resp = requests.get(SCRIPMASTER_URL, timeout=timeout)
  resp.raise_for_status()
  df = pd.DataFrame(resp.json())
  return df[
      (df["exch_seg"] == "NFO")
      & (df["name"] == "NIFTY")
      & (df["instrumenttype"] == "OPTIDX")
  ].copy()


def _norm_cdf(x: float) -> float:
  return 0.5 * (1.0 + math.erf(x / math.sqrt(2.0)))


def compute_bs_greeks(
    spot: float, strike: float, t_years: float, iv: float, opt_type: str
) -> dict[str, float]:
  t = max(t_years, 1e-4)
  sigma = max(iv, 0.05)
  r = 0.065
  d1 = (math.log(spot / strike) + (r + 0.5 * sigma * sigma) * t) / (
      sigma * math.sqrt(t)
  )
  d2 = d1 - sigma * math.sqrt(t)
  pdf = math.exp(-0.5 * d1 * d1) / math.sqrt(2.0 * math.pi)
  if opt_type.upper() == "CE":
    delta = _norm_cdf(d1)
    theta = (
        -(spot * pdf * sigma) / (2.0 * math.sqrt(t))
        - r * strike * math.exp(-r * t) * _norm_cdf(d2)
    ) / 365.0
  else:
    delta = _norm_cdf(d1) - 1.0
    theta = (
        -(spot * pdf * sigma) / (2.0 * math.sqrt(t))
        + r * strike * math.exp(-r * t) * _norm_cdf(-d2)
    ) / 365.0
  gamma = pdf / (spot * sigma * math.sqrt(t))
  return {"delta": delta, "gamma": gamma, "theta": theta}
def select_optimal_gamma_theta_structure(
    spot: float,
    direction: str,
    chain_by_strike: dict[tuple[int, str], dict[str, Any]],
    capital: float,
    alloc: dict[str, float | bool],
) -> dict[str, Any] | None:
  """Builds a vertical debit spread: buy 0/-1 ITM step, sell +3 OTM steps."""
  opt_type = "CE" if direction == "BULL" else "PE"
  atm = int(round(spot / STRIKE_STEP) * STRIKE_STEP)

  if direction == "BULL":
    long_strike = atm - STRIKE_STEP
    short_strike = atm + (3 * STRIKE_STEP)
  else:
    long_strike = atm + STRIKE_STEP
    short_strike = atm - (3 * STRIKE_STEP)

  long_leg = chain_by_strike.get((long_strike, opt_type))
  short_leg = chain_by_strike.get((short_strike, opt_type))
  if not long_leg or not short_leg:
    long_strike = atm
    long_leg = chain_by_strike.get((long_strike, opt_type))
  if not long_leg or not short_leg:
    return None

  long_ltp = float(long_leg["ltp"])
  short_ltp = float(short_leg["ltp"])
  net_debit = round(long_ltp - short_ltp, 2)
  if net_debit <= 15.0:
    return None

  cost_per_lot = net_debit * NIFTY_LOT_SIZE
  max_deploy = min(capital * float(alloc["max_alloc_pct"]), HARD_MAX_DEPLOYMENT)
  lots = max(1, min(25, int(max_deploy // cost_per_lot)))

  return {
      "structure": "VERTICAL_DEBIT_SPREAD",
      "direction": direction,
      "opt_type": opt_type,
      "lots": lots,
      "qty": lots * NIFTY_LOT_SIZE,
      "long_symbol": long_leg["symbol"],
      "long_strike": long_strike,
      "long_entry_ltp": long_ltp,
      "short_symbol": short_leg["symbol"],
      "short_strike": short_strike,
      "short_entry_ltp": short_ltp,
      "net_debit": net_debit,
      "capital_used": round(cost_per_lot * lots, 2),
  }


def check_institutional_confluence(
    direction: str,
    bnf_k_vel: float,
    bnf_live: float,
    bnf_open: float,
) -> bool:
  """Universal BNF confirmation across all tiers with intraday open fallback."""
  bnf_signal = bnf_k_vel if abs(bnf_k_vel) > 1e-6 else (bnf_live - bnf_open)
  return bnf_signal > 0.0 if direction == "BULL" else bnf_signal < 0.0


def compute_sharpe_tstat(daily_returns: list[float]) -> tuple[float, float]:
  non_zero = [r for r in daily_returns if abs(r) > 1e-9]
  if len(non_zero) < 2:
    return 0.0, 0.0
  mean_r = sum(non_zero) / len(non_zero)
  var_r = sum((r - mean_r) ** 2 for r in non_zero) / (len(non_zero) - 1)
  std_r = math.sqrt(max(var_r, 1e-12))
  sharpe = (mean_r / std_r) * math.sqrt(252.0)
  t_stat = (mean_r / std_r) * math.sqrt(len(non_zero))
  return round(sharpe, 2), round(t_stat, 2)


def generate_gemini_audit(summary_payload: str) -> str:
  api_key = os.getenv("GEMINI_API_KEY", "").strip()
  if not api_key:
    return "Gemini API key not configured; skipped automated audit."
  for model in ("gemini-3.5-flash-lite", "gemini-2.5-flash", "gemini-2.0-flash"):
    url = (
        f"https://googleapis.com"
        f"{model}:generateContent?key={api_key}"
    )
    try:
      resp = requests.post(
          url,
          json={"contents": [{"parts": [{"text": summary_payload}]}]},
          timeout=20,
      )
      if resp.status_code == 200:
        return resp.json()["candidates"][0]["content"]["parts"][0]["text"]
    except requests.RequestException:
      continue
  return "Weekly Gemini audit unavailable across fallback models."
