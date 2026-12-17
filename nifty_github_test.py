from __future__ import annotations

import json
from datetime import datetime, time, timedelta
from typing import Any

import pandas as pd

from bot_helpers import (
    IST,
    NIFTY_LOT_SIZE,
    STATE_FILE,
    check_institutional_confluence,
    compute_dynamic_kelly_alloc,
    compute_fno_charges,
    compute_institutional_levels,
    compute_sharpe_tstat,
    generate_gemini_audit,
    is_unconfirmed_boundary_chase,
    select_optimal_gamma_theta_structure,
    send_telegram_alert,
)

NIFTY_TOKEN = "99926000"
BNF_TOKEN = "99926009"
VIX_TOKEN = "99926017"

ENTRY_START_IST = time(9, 45)
ENTRY_CUTOFF_IST = time(14, 45)
HJB_EXIT_IST = time(13, 45)
EOD_SQUAREOFF_IST = time(15, 15)
REENTRY_COOLDOWN_MIN = 30
HJB_MIN_HOLD_MIN = 75
MAX_AVWAP_STRETCH_ATR = 1.8


def run_kalman_filter_2d(df: pd.DataFrame, atr14: float) -> dict[str, float]:
  """2D Kalman filter with opening gap damping and ATR14 normalization."""
  closes = df["close"].astype(float).tolist()
  opens = df["open"].astype(float).tolist()
  if len(closes) < 3:
    return {"level": closes[-1], "vel_norm": 0.0}

  series = [opens[0]]
  for i in range(1, len(closes)):
    delta = closes[i] - closes[i - 1]
    if i == 1 and abs(delta) > 0.35 * atr14:
      delta = (0.35 * atr14) if delta > 0 else (-0.35 * atr14)
    series.append(series[-1] + delta)

  x, v = series[0], 0.0
  alpha, beta = 0.32, 0.08
  for price in series[1:]:
    x_pred = x + v
    residual = price - x_pred
    x = x_pred + alpha * residual
    v = v + beta * residual

  vel_norm = v / max(atr14, 8.0)
  return {"level": round(x, 2), "vel_norm": round(vel_norm, 3)}


def detect_midday_coil_breakout(df: pd.DataFrame, atr14: float) -> str | None:
  """Rolling 6-bar compression breakout when wide opening IB locks out TIER1."""
  if len(df) < 7:
    return None
  coil = df.iloc[-7:-1]
  coil_high = float(coil["high"].max())
  coil_low = float(coil["low"].min())
  last_close = float(df["close"].iloc[-1])

  if (coil_high - coil_low) < 0.65 * atr14:
    if last_close > coil_high:
      return "BULL"
    if last_close < coil_low:
      return "BEAR"
  return None


def _in_reentry_cooldown(
    state: dict[str, Any], direction: str, now_ist: datetime
) -> bool:
  last_dir = state.get("last_profit_stop_dir")
  last_ts_str = state.get("last_profit_stop_ist")
  if last_dir != direction or not last_ts_str:
    return False
  last_ts = datetime.fromisoformat(last_ts_str)
  return (now_ist - last_ts) < timedelta(minutes=REENTRY_COOLDOWN_MIN)
def evaluate_v11_manifold_signal(
    now_ist: datetime,
    nifty_df: pd.DataFrame,
    bnf_live: float,
    bnf_open: float,
    bnf_k_vel: float,
    hmm_trend_prob: float,
    hawkes_intensity: float,
    state: dict[str, Any],
    daily_df: pd.DataFrame | None = None,
) -> dict[str, Any] | None:
  now_t = now_ist.time()
  if now_t < ENTRY_START_IST or now_t >= ENTRY_CUTOFF_IST:
    return None

  levels = compute_institutional_levels(nifty_df)
  atr14 = levels["atr14"]
  kf = run_kalman_filter_2d(nifty_df, atr14)
  spot = float(nifty_df["close"].iloc[-1])
  vel = kf["vel_norm"]

  direction: str | None = None
  tier: str | None = None

  if hmm_trend_prob >= 0.55 and hawkes_intensity >= 0.70 and abs(vel) >= 0.18:
    direction = "BULL" if vel > 0 else "BEAR"
    tier = "TIER1_CONFLUENCE"
  elif abs(vel) >= 0.30 and (
      (vel > 0 and spot > max(levels["avwap"], levels["poc"]))
      or (vel < 0 and spot < min(levels["avwap"], levels["poc"]))
  ):
    direction = "BULL" if vel > 0 else "BEAR"
    tier = "TIER2_SOLO"
  else:
    coil_dir = detect_midday_coil_breakout(nifty_df, atr14)
    if coil_dir:
      direction = coil_dir
      tier = "TIER3_COIL_BREAKOUT"

  if not direction or not tier:
    return None

  if not check_institutional_confluence(direction, bnf_k_vel, bnf_live, bnf_open):
    return None

  if _in_reentry_cooldown(state, direction, now_ist):
    return None

  avwap_dist_atr = (spot - levels["avwap"]) / max(atr14, 8.0)
  if (direction == "BEAR" and avwap_dist_atr < -MAX_AVWAP_STRETCH_ATR) or (
      direction == "BULL" and avwap_dist_atr > MAX_AVWAP_STRETCH_ATR
  ):
    return None

  if is_unconfirmed_boundary_chase(
      direction=direction,
      spot=spot,
      bar_close=spot,
      daily_df=daily_df,
  ):
    return None

  spot_sl = (
      round(spot - 1.35 * atr14, 2)
      if direction == "BULL"
      else round(spot + 1.35 * atr14, 2)
  )
  return {
      "tier": tier,
      "direction": direction,
      "entry_spot": spot,
      "spot_sl": spot_sl,
      "atr14": atr14,
      "vel_norm": vel,
      "hmm_trend_prob": round(hmm_trend_prob, 2),
      "hawkes": round(hawkes_intensity, 2),
  }
def manage_v11_position(
    now_ist: datetime,
    pos: dict[str, Any],
    spot: float,
    current_net_debit: float,
    atr_spread: float,
    state: dict[str, Any],
) -> dict[str, Any]:
  """Manages vertical debit spread stops, Stage 1 pyramid, HJB hold grace, and EOD exit."""
  entry_time = datetime.fromisoformat(pos["entry_time_ist"])
  hold_min = (now_ist - entry_time).total_seconds() / 60.0
  avg_debit = float(pos["avg_debit"])
  orig_debit = float(pos["orig_debit"])
  direction = pos["direction"]
  pnl_pct = (current_net_debit - avg_debit) / max(avg_debit, 1e-6)

  if not pos.get("stage1_done") and pnl_pct >= 0.18:
    new_avg = round((avg_debit + current_net_debit) / 2.0, 2)
    safe_sl = round(min(orig_debit, new_avg - 0.75 * max(atr_spread, 8.0)), 2)
    pos["lots"] = int(pos["lots"]) + 1
    pos["qty"] = int(pos["lots"]) * NIFTY_LOT_SIZE
    pos["avg_debit"] = new_avg
    pos["option_sl"] = safe_sl
    pos["stage1_done"] = True
    send_telegram_alert(
        f"PYRAMID STAGE 1 (+18%) [v11.1-Apex-Manifold]\n"
        f"Added +1 vertical spread lot | New Avg: Rs.{new_avg:.2f} | "
        f"SL Anchored: Rs.{safe_sl:.2f}"
    )

  exit_reason: str | None = None
  if now_ist.time() >= EOD_SQUAREOFF_IST:
    exit_reason = "EOD 15:15 IST Square-Off"
  elif (direction == "BULL" and spot <= float(pos["spot_sl"])) or (
      direction == "BEAR" and spot >= float(pos["spot_sl"])
  ):
    exit_reason = "Spot Structure SL Hit"
  elif current_net_debit <= avg_debit * 0.70:
    exit_reason = "Catastrophe Option SL (-30%) Hit"
  elif pos.get("option_sl") and current_net_debit <= float(pos["option_sl"]):
    exit_reason = "Trailing Profit Stop Hit"
    state["last_profit_stop_dir"] = direction
    state["last_profit_stop_ist"] = now_ist.isoformat()
  elif now_ist.time() >= HJB_EXIT_IST and hold_min >= HJB_MIN_HOLD_MIN and pnl_pct < 0.08:
    exit_reason = "HJB 13:45 IST Time Decay Exit"

  if not exit_reason:
    return {"action": "HOLD", "position": pos}

  qty = int(pos["qty"])
  gross_pnl = (current_net_debit - avg_debit) * qty
  charges = compute_fno_charges(
      avg_debit * qty, is_sell_leg=False
  ) + compute_fno_charges(current_net_debit * qty, is_sell_leg=True)
  net_pnl = round(gross_pnl - charges, 2)
  return {
      "action": "EXIT",
      "reason": exit_reason,
      "gross_pnl": round(gross_pnl, 2),
      "charges": charges,
      "net_pnl": net_pnl,
  }


def load_state() -> dict[str, Any]:
  with open(STATE_FILE, "r", encoding="utf-8") as fh:
    return json.load(fh)


def save_state(state: dict[str, Any]) -> None:
  state["last_updated_ist"] = datetime.now(IST).isoformat()
  with open(STATE_FILE, "w", encoding="utf-8") as fh:
    json.dump(state, fh, indent=2)
def apply_exit_to_state(
    state: dict[str, Any], exit_result: dict[str, Any]
) -> dict[str, Any]:
  """Updates equity, drawdown, loss_streak, and warm-up trade count after an EXIT."""
  net_pnl = float(exit_result["net_pnl"])
  new_cap = round(float(state["current_capital"]) + net_pnl, 2)
  peak = max(float(state.get("peak_capital", new_cap)), new_cap)
  dd_pct = round(((peak - new_cap) / max(peak, 1e-6)) * 100.0, 2)

  state["current_capital"] = new_cap
  state["peak_capital"] = peak
  state["max_drawdown_pct"] = max(
      float(state.get("max_drawdown_pct", 0.0)), dd_pct
  )
  state["loss_streak"] = (
      0 if net_pnl > 0 else int(state.get("loss_streak", 0)) + 1
  )
  state["total_trades"] = int(state.get("total_trades", 0)) + 1
  state["active_position"] = None
  return state
