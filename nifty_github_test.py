"""Nifty 50 180-Day Read-Only Paper Forward-Testing Engine (v11.1-Apex-Manifold)."""

from datetime import datetime, timedelta
import json
import math
import os
import time
import numpy as np
import pandas as pd
import pyotp
from SmartApi import SmartConnect

from bot_helpers import (
    IST,
    LOT_SIZE,
    MAX_LOTS_CAP,
    check_institutional_confluence,
    compute_dynamic_kelly_alloc,
    compute_sharpe_tstat,
    fetch_scripmaster_df,
    generate_gemini_audit,
    is_unconfirmed_boundary_chase,
    select_optimal_gamma_theta_structure,
    send_telegram_alert,
)

NIFTY_TOKEN = "99926000"
BANKNIFTY_TOKEN = "99926009"
INDIA_VIX_TOKEN = "99926017"

ENTRY_START_IST = 945
ENTRY_CUTOFF_IST = 1445
HJB_EXIT_IST = 1345
HJB_MIN_HOLD_MIN = 75
EOD_SQUAREOFF_IST = 1515
REENTRY_COOLDOWN_MIN = 30
MAX_AVWAP_STRETCH_ATR = 1.8
STATE_FILE = "state.json"


def now_ist() -> datetime:
    return datetime.now(IST)


def _hhmm_int(dt_obj: datetime) -> int:
    return dt_obj.hour * 100 + dt_obj.minute


def _minutes_since(iso_ts: str, now_dt: datetime) -> float:
    if not iso_ts:
        return 9999.0
    try:
        prev = datetime.fromisoformat(iso_ts)
        if prev.tzinfo is None:
            prev = prev.replace(tzinfo=IST)
        return max(0.0, (now_dt - prev).total_seconds() / 60.0)
    except Exception:
        return 9999.0


def load_state() -> dict:
    with open(STATE_FILE, "r", encoding="utf-8") as f:
        return json.load(f)


def save_state(state: dict) -> None:
    state["last_updated_ist"] = now_ist().isoformat()
    with open(STATE_FILE, "w", encoding="utf-8") as f:
        json.dump(state, f, indent=2)


def connect_smartapi() -> SmartConnect:
    api_key = os.environ["ANGEL_API_KEY"].strip()
    client_code = os.environ["ANGEL_CLIENT_CODE"].strip()
    pin = os.environ["ANGEL_PIN"].strip()
    totp_secret = os.environ["ANGEL_TOTP_SECRET"].strip()
    smart = SmartConnect(api_key=api_key)
    totp = pyotp.TOTP(totp_secret).now()
    session = smart.generateSession(client_code, pin, totp)
    if not session.get("status"):
        raise RuntimeError(f"SmartAPI login failed: {session}")
    return smart


def fetch_nse_index_ltps(smart_api: SmartConnect) -> dict:
    tokens = [NIFTY_TOKEN, BANKNIFTY_TOKEN, INDIA_VIX_TOKEN]
    res = smart_api.getMarketData("LTP", {"NSE": tokens})
    out = {}
    for row in res.get("data", {}).get("fetched", []):
        out[str(row["symbolToken"])] = float(row["ltp"])
    for tok in tokens:
        if tok not in out:
            raise RuntimeError(f"Missing index LTP for token {tok}")
    return out


def fetch_candles(
    smart_api: SmartConnect,
    symbol_token: str,
    interval: str = "FIFTEEN_MINUTE",
    days_back: int = 20,
    max_retries: int = 4,
) -> pd.DataFrame:
    end_dt = now_ist()
    start_dt = end_dt - timedelta(days=days_back)
    params = {
        "exchange": "NSE",
        "symboltoken": str(symbol_token),
        "interval": interval,
        "fromdate": start_dt.strftime("%Y-%m-%d 09:15"),
        "todate": end_dt.strftime("%Y-%m-%d %H:%M"),
    }
    for attempt in range(max_retries):
        try:
            resp = smart_api.getCandleData(params)
            rows = resp.get("data") if isinstance(resp, dict) else None
            if rows:
                df = pd.DataFrame(
                    rows,
                    columns=["timestamp", "open", "high", "low", "close", "volume"],
                )
                df["timestamp"] = pd.to_datetime(df["timestamp"])
                for col in ("open", "high", "low", "close", "volume"):
                    df[col] = df[col].astype(float)
                return df
        except Exception as exc:
            print(f"[CANDLE RETRY {attempt + 1}] token={symbol_token}: {exc}")
        time.sleep(1.5 * (attempt + 1))
    return pd.DataFrame()
def _build_flat_bnf_fallback(
    nifty_df: pd.DataFrame, bnf_live: float, bnf_open: float
) -> pd.DataFrame:
    n = min(len(nifty_df), 20)
    closes = [bnf_open] * max(0, n - 1) + [bnf_live]
    return pd.DataFrame(
        {
            "timestamp": nifty_df["timestamp"].iloc[-n:].values,
            "open": [bnf_open] * n,
            "high": [max(bnf_open, bnf_live)] * n,
            "low": [min(bnf_open, bnf_live)] * n,
            "close": closes,
            "volume": [0.0] * n,
        }
    )


def compute_institutional_levels(df: pd.DataFrame) -> dict:
    high = df["high"].astype(float)
    low = df["low"].astype(float)
    close = df["close"].astype(float)
    prev_close = close.shift(1).fillna(close)
    tr = pd.concat(
        [(high - low), (high - prev_close).abs(), (low - prev_close).abs()],
        axis=1,
    ).max(axis=1)
    atr14 = float(tr.rolling(14, min_periods=1).mean().iloc[-1])
    atr14 = max(atr14, 10.0)

    typical = (high + low + close) / 3.0
    vol = df["volume"].replace(0.0, 1.0)
    avwap = float((typical * vol).tail(25).sum() / vol.tail(25).sum())

    tail_15d = df.tail(375)
    floor_15d = float(tail_15d["low"].min())
    ceil_15d = float(tail_15d["high"].max())
    poc = float(close.tail(75).median())
    return {
        "atr14": round(atr14, 2),
        "avwap": round(avwap, 2),
        "floor_15d": round(floor_15d, 2),
        "ceil_15d": round(ceil_15d, 2),
        "poc": round(poc, 2),
    }


def run_kalman_filter_2d(df: pd.DataFrame, atr14: float = 40.0) -> tuple:
    """Damps opening gap jump (max 0.35 * ATR14) and normalizes velocity by ATR14."""
    closes = df["close"].astype(float).values.copy()
    if len(closes) == 0:
        return 0.0, 0.0
    if len(closes) >= 2:
        max_gap = 0.35 * max(float(atr14), 1.0)
        delta = closes[1] - closes[0]
        if abs(delta) > max_gap:
            shift = delta - math.copysign(max_gap, delta)
            closes[1:] = closes[1:] - shift

    x = np.array([[closes[0]], [0.0]], dtype=float)
    P = np.eye(2) * 10.0
    F = np.array([[1.0, 1.0], [0.0, 0.85]], dtype=float)
    H = np.array([[1.0, 0.0]], dtype=float)
    Q = np.array([[0.25, 0.0], [0.0, 0.15]], dtype=float)
    R = np.array([[4.0]], dtype=float)

    for z_val in closes[1:]:
        x = F @ x
        P = F @ P @ F.T + Q
        y = np.array([[float(z_val)]]) - (H @ x)
        S = H @ P @ H.T + R
        K = P @ H.T @ np.linalg.inv(S)
        x = x + K @ y
        P = (np.eye(2) - K @ H) @ P

    norm_vel = float(x[1, 0]) / max(float(atr14), 1.0)
    return float(x[0, 0]), round(norm_vel, 4)


def detect_midday_coil_breakout(df: pd.DataFrame, atr14: float):
    """Detects a rolling 6-bar coil (range < 0.65 * ATR14) followed by breakout."""
    if len(df) < 7 or atr14 <= 0:
        return None
    coil = df.iloc[-7:-1]
    coil_high = float(coil["high"].max())
    coil_low = float(coil["low"].min())
    if (coil_high - coil_low) >= 0.65 * atr14:
        return None
    last_close = float(df["close"].iloc[-1])
    if last_close > coil_high:
        return "CALL"
    if last_close < coil_low:
        return "PUT"
    return None
def evaluate_v11_manifold_signal(
    state: dict,
    nifty_df: pd.DataFrame,
    bnf_df: pd.DataFrame,
    nifty_live: float,
    bnf_live: float,
    bnf_open: float,
    vix_live: float,
    k_vel: float,
    levels: dict,
) -> dict:
    atr14 = max(float(levels["atr14"]), 1.0)
    if abs(nifty_live - float(levels["avwap"])) > MAX_AVWAP_STRETCH_ATR * atr14:
        return {}

    _, bnf_k_vel = run_kalman_filter_2d(bnf_df, atr14=max(atr14 * 2.1, 20.0))
    coil_dir = detect_midday_coil_breakout(nifty_df, atr14)

    direction = None
    tier = None
    tier_mult = 1.0
    regime_mode = "NORMAL"

    if abs(k_vel) >= 0.45:
        direction = "CALL" if k_vel > 0 else "PUT"
        tier = "TIER1_CONFLUENCE" if abs(k_vel) >= 0.75 else "TIER2_SOLO"
        tier_mult = 1.0 if tier == "TIER1_CONFLUENCE" else 0.75
        regime_mode = "TREND_ACCEL" if abs(k_vel) >= 0.75 else "NORMAL"
    elif coil_dir:
        direction = coil_dir
        tier = "TIER2_SOLO"
        tier_mult = 0.75

    if not direction:
        return {}
    if not check_institutional_confluence(
        direction=direction,
        tier=tier,
        nifty_k_vel=k_vel,
        bnf_k_vel=bnf_k_vel,
        bnf_live=bnf_live,
        bnf_open=bnf_open,
        vix_live=vix_live,
    ):
        return {}

    last_close = float(nifty_df["close"].iloc[-1])
    if is_unconfirmed_boundary_chase(
        spot=nifty_live,
        last_close=last_close,
        direction=direction,
        floor_15d=levels["floor_15d"],
        ceil_15d=levels["ceil_15d"],
    ):
        return {}

    return {
        "direction": direction,
        "tier": tier,
        "tier_mult": tier_mult,
        "regime_mode": regime_mode,
    }


def _live_spread_value(smart_api: SmartConnect, pos: dict) -> float:
    l_data = smart_api.ltpData("NFO", pos["long_symbol"], pos["long_token"])
    s_data = smart_api.ltpData("NFO", pos["short_symbol"], pos["short_token"])
    return max(
        round(float(l_data["data"]["ltp"]) - float(s_data["data"]["ltp"]), 2),
        0.05,
    )


def manage_v11_position(
    smart_api: SmartConnect,
    state: dict,
    nifty_live: float,
    levels: dict,
    now_dt: datetime,
) -> dict:
    pos = state["active_position"]
    hhmm = _hhmm_int(now_dt)
    mark = _live_spread_value(smart_api, pos)
    avg_entry = float(pos["entry_price"])
    orig_debit = float(pos.get("orig_debit", avg_entry))
    pnl_pct = (mark - avg_entry) / max(avg_entry, 0.01)
    held_min = _minutes_since(pos.get("entry_iso", ""), now_dt)
    atr14 = float(pos.get("entry_atr14", levels["atr14"]))
    atr_spread = max(0.45 * atr14, 4.0)

    # Stage 1 (+18%): add +1 vertical spread lot and anchor SL safely below avg
    if int(pos.get("stage", 0)) == 0 and pnl_pct >= 0.18 and pos["lots"] < MAX_LOTS_CAP:
        old_lots = int(pos["lots"])
        new_lots = old_lots + 1
        new_avg = round((old_lots * avg_entry + mark) / new_lots, 2)
        pos["lots"] = new_lots
        pos["qty"] = new_lots * LOT_SIZE
        pos["entry_price"] = new_avg
        pos["stage"] = 1
        pos["anchored_sl"] = round(min(orig_debit, new_avg - 0.75 * atr_spread), 2)
        avg_entry = new_avg

    reason = None
    if hhmm >= EOD_SQUAREOFF_IST:
        reason = "EOD_SQUAREOFF_1515"
    elif pnl_pct <= -0.30:
        reason = "CATASTROPHE_CAP_30PCT"
    elif pos.get("anchored_sl") is not None and mark <= float(pos["anchored_sl"]):
        reason = "STAGE1_ANCHORED_TRAIL_STOP"
    elif pos["direction"] == "CALL" and nifty_live <= float(pos["entry_spot"]) - 1.35 * atr14:
        reason = "SPOT_STRUCTURE_SL"
    elif pos["direction"] == "PUT" and nifty_live >= float(pos["entry_spot"]) + 1.35 * atr14:
        reason = "SPOT_STRUCTURE_SL"
    elif hhmm >= HJB_EXIT_IST and held_min >= HJB_MIN_HOLD_MIN and pnl_pct <= 0.05:
        reason = "HJB_TIME_DECAY_EXIT"

    if not reason:
        return {}

    gross_pnl = (mark - avg_entry) * int(pos["qty"])
    charges = 40.0 * max(1, int(pos["lots"]))
    return {
        "reason": reason,
        "direction": pos["direction"],
        "exit_price": mark,
        "net_pnl": round(gross_pnl - charges, 2),
    }


def apply_exit_to_state(state: dict, exit_event: dict, now_dt: datetime) -> None:
    net_pnl = float(exit_event["net_pnl"])
    new_cap = round(float(state["current_capital"]) + net_pnl, 2)
    peak = max(float(state.get("peak_capital", new_cap)), new_cap)
    dd_pct = round(((peak - new_cap) / max(peak, 1.0)) * 100.0, 2)

    state["current_capital"] = new_cap
    state["peak_capital"] = peak
    state["max_drawdown_pct"] = max(float(state.get("max_drawdown_pct", 0.0)), dd_pct)
    state["loss_streak"] = 0 if net_pnl > 0 else int(state.get("loss_streak", 0)) + 1
    state["last_exit_direction"] = exit_event["direction"]
    state["last_exit_iso"] = now_dt.isoformat()
    state["active_position"] = None
    state.setdefault("trade_history", []).append(
        {
            "date": now_dt.strftime("%Y-%m-%d"),
            "direction": exit_event["direction"],
            "reason": exit_event["reason"],
            "net_pnl": net_pnl,
        }
    )
def run_agent() -> None:
    now_dt = now_ist()
    today_str = now_dt.strftime("%Y-%m-%d")
    hhmm = _hhmm_int(now_dt)

    state = load_state()
    state["strategy_version"] = "v11.1-Apex-Manifold"

    if today_str in globals().get("NSE_HOLIDAYS", set()) or now_dt.weekday() >= 5:
        print(f"[SKIP] Non-trading session: {today_str}")
        return

    if state.get("last_session_date") != today_str:
        state["last_session_date"] = today_str
        state["forward_test_day"] = int(state.get("forward_test_day", 0)) + 1
        state["halted_today"] = False
        state["bnf_open"] = None
        state["session_start_capital"] = float(state.get("current_capital", 100000.0))
        cd = int(state.get("cooldown_sessions_left", 0))
        if cd > 0:
            state["cooldown_sessions_left"] = cd - 1
        save_state(state)

    smart_api = connect_smartapi()
    ltps = fetch_nse_index_ltps(smart_api)
    nifty_live = float(ltps[NIFTY_TOKEN])
    bnf_live = float(ltps[BANKNIFTY_TOKEN])
    vix_live = float(ltps[INDIA_VIX_TOKEN])

    if not state.get("bnf_open") and hhmm >= 915:
        state["bnf_open"] = bnf_live
    bnf_open = float(state.get("bnf_open") or bnf_live)

    nifty_15m = fetch_candles(smart_api, NIFTY_TOKEN, "FIFTEEN_MINUTE", max_retries=4)
    if nifty_15m.empty:
        print("[WARN] Nifty 15m candles unavailable; saving state and exiting cleanly.")
        save_state(state)
        return

    bnf_15m = fetch_candles(smart_api, BANKNIFTY_TOKEN, "FIFTEEN_MINUTE", max_retries=2)
    if bnf_15m.empty:
        bnf_15m = _build_flat_bnf_fallback(nifty_15m, bnf_live, bnf_open)

    levels = compute_institutional_levels(nifty_15m)
    _, k_vel = run_kalman_filter_2d(nifty_15m, atr14=levels["atr14"])

    print(
        f"[TICK] {state['strategy_version']} Day {state['forward_test_day']}/180 | "
        f"Nifty={nifty_live:.2f} | BNF={bnf_live:.2f} (open={bnf_open:.2f}) | "
        f"VIX={vix_live:.2f} | K_Vel={k_vel:.3f} | ATR14={levels['atr14']:.2f}"
    )

    if state.get("active_position"):
        exit_event = manage_v11_position(smart_api, state, nifty_live, levels, now_dt)
        if exit_event:
            apply_exit_to_state(state, exit_event, now_dt)
            send_telegram_alert(
                f"[EXIT {state['strategy_version']}] {exit_event['reason']} | "
                f"Net PnL: Rs.{exit_event['net_pnl']:+,.2f} | "
                f"Equity: Rs.{state['current_capital']:,.2f} | "
                f"Max DD: {state['max_drawdown_pct']:.2f}%"
            )
    elif (
        not state.get("halted_today")
        and int(state.get("cooldown_sessions_left", 0)) == 0
        and ENTRY_START_IST <= hhmm < ENTRY_CUTOFF_IST
    ):
        alloc = compute_dynamic_kelly_alloc(state)
        if not alloc.get("circuit_breaker_triggered"):
            sig = evaluate_v11_manifold_signal(
                state=state,
                nifty_df=nifty_15m,
                bnf_df=bnf_15m,
                nifty_live=nifty_live,
                bnf_live=bnf_live,
                bnf_open=bnf_open,
                vix_live=vix_live,
                k_vel=k_vel,
                levels=levels,
            )
            if sig:
                same_dir = sig["direction"] == state.get("last_exit_direction")
                elapsed = _minutes_since(state.get("last_exit_iso", ""), now_dt)
                if same_dir and elapsed < REENTRY_COOLDOWN_MIN:
                    print(
                        f"[COOLDOWN] Blocked {sig['direction']} re-entry "
                        f"({elapsed:.1f}m < {REENTRY_COOLDOWN_MIN}m)"
                    )
                else:
                    scrip_df = fetch_scripmaster_df()
                    struct = select_optimal_gamma_theta_structure(
                        smart_api=smart_api,
                        scrip_df=scrip_df,
                        spot=nifty_live,
                        direction=sig["direction"],
                        regime_mode=sig["regime_mode"],
                        state=state,
                        alloc=alloc,
                        tier_mult=sig["tier_mult"],
                        now_dt=now_dt,
                    )
                    if struct:
                        state["active_position"] = {
                            **struct,
                            "tier": sig["tier"],
                            "direction": sig["direction"],
                            "entry_spot": nifty_live,
                            "entry_atr14": levels["atr14"],
                            "entry_iso": now_dt.isoformat(),
                            "stage": 0,
                        }
                        send_telegram_alert(
                            f"[ENTRY {state['strategy_version']}] {sig['tier']} "
                            f"{sig['direction']} | {struct['structure_type']} | "
                            f"Spot: {nifty_live:.2f} | Debit: Rs.{struct['entry_price']:.2f} | "
                            f"Lots: {struct['lots']}"
                        )

    if hhmm >= 1540 and state.get("scorecard_sent_date") != today_str:
        start_cap = float(state.get("session_start_capital", state["current_capital"]))
        day_pnl = float(state["current_capital"]) - start_cap
        day_ret_pct = (day_pnl / start_cap * 100.0) if start_cap > 0 else 0.0
        state.setdefault("daily_returns", []).append(round(day_ret_pct, 4))
        stats = compute_sharpe_tstat(state["daily_returns"])
        state["scorecard_sent_date"] = today_str
        send_telegram_alert(
            f"SEBI CAS EOD SCORECARD — Day {state['forward_test_day']}/180 ({today_str})\n"
            f"Version: {state['strategy_version']}\n"
            f"Daily Net PnL: Rs.{day_pnl:+,.2f} ({day_ret_pct:+.2f}%)\n"
            f"Current Capital: Rs.{state['current_capital']:,.2f} | "
            f"Max DD: {state['max_drawdown_pct']:.2f}%\n"
            f"Rolling Sharpe: {stats['sharpe']:.2f} (t={stats['t_stat']:.2f})"
        )

    if now_dt.weekday() == 4 and hhmm >= 1545 and state.get("audit_sent_date") != today_str:
        audit_payload = {
            "version_history": "Days 1-9: v11.0-Apex-Manifold | Day 10+: v11.1-Apex-Manifold",
            "forward_test_day": state["forward_test_day"],
            "initial_capital": state["initial_capital"],
            "current_capital": state["current_capital"],
            "max_drawdown_pct": state["max_drawdown_pct"],
            "loss_streak": state["loss_streak"],
            "daily_returns": state.get("daily_returns", []),
            "recent_trades": state.get("trade_history", [])[-10:],
        }
        audit_text = generate_gemini_audit(audit_payload)
        state["audit_sent_date"] = today_str
        send_telegram_alert(f"WEEKLY GEMINI AUDIT ({today_str})\n{audit_text}")

    save_state(state)


if __name__ == "__main__":
    run_agent()
