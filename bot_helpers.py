import os
import time
import datetime
import pyotp
import pandas as pd
from SmartApi import SmartConnect

from bot_helpers import (
    IST,
    now_ist,
    send_telegram_alert,
    load_state,
    save_state,
    compute_fno_charges,
    compute_dynamic_kelly_alloc,
    compute_institutional_levels,
    fetch_scripmaster_df,
    fetch_nifty_option_chain_candidates,
    select_optimal_gamma_theta_structure,
    check_institutional_confluence,
    compute_sharpe_tstat,
    generate_gemini_audit,
)

# Angel One SmartAPI Index Tokens (NSE)
NIFTY_TOKEN = "99926000"
BANKNIFTY_TOKEN = "99926009"
INDIAVIX_TOKEN = "99926017"

# NSE Holidays 2026 (Trading Holidays)
NSE_HOLIDAYS_2026 = {
    "2026-01-26", "2026-02-26", "2026-03-03", "2026-03-26",
    "2026-03-31", "2026-04-03", "2026-04-14", "2026-05-01",
    "2026-05-28", "2026-06-26", "2026-09-14", "2026-10-02",
    "2026-10-20", "2026-11-10", "2026-11-24", "2026-12-25",
}


def init_smartapi() -> SmartConnect:
    api_key = os.getenv("ANGEL_API_KEY", "").strip()
    client_code = os.getenv("ANGEL_CLIENT_CODE", "").strip()
    password = os.getenv("ANGEL_PASSWORD", "").strip()
    totp_secret = os.getenv("ANGEL_TOTP_SECRET", "").strip()

    if not all([api_key, client_code, password, totp_secret]):
        raise RuntimeError("Missing Angel One SmartAPI credentials in environment secrets.")

    smart = SmartConnect(api_key=api_key)
    totp_code = pyotp.TOTP(totp_secret).now()
    session = smart.generateSession(client_code, password, totp_code)
    if not session or not session.get("status"):
        raise RuntimeError(f"SmartAPI login failed: {session}")
    return smart


def fetch_candles(smart: SmartConnect, exchange: str, token: str, interval: str, from_dt: str, to_dt: str) -> pd.DataFrame:
    params = {
        "exchange": exchange,
        "symboltoken": token,
        "interval": interval,
        "fromdate": from_dt,
        "todate": to_dt,
    }
    try:
        resp = smart.getCandleData(params)
        if resp and resp.get("status") and resp.get("data"):
            cols = ["timestamp", "open", "high", "low", "close", "volume"]
            df = pd.DataFrame(resp["data"], columns=cols)
            for c in ["open", "high", "low", "close", "volume"]:
                df[c] = pd.to_numeric(df[c], errors="coerce")
            return df.dropna(subset=["close"]).reset_index(drop=True)
    except Exception as e:
        print(f"[CANDLE_ERR_{token}] {e}")
    return pd.DataFrame()


def fetch_live_index_ltps(smart: SmartConnect) -> dict:
    """Fetches real-time LTP for Nifty 50, Bank Nifty (99926009), and India VIX (99926017)."""
    out = {"nifty": 0.0, "banknifty": 0.0, "vix": 0.0}
    try:
        resp = smart.getMarketData("LTP", {"NSE": [NIFTY_TOKEN, BANKNIFTY_TOKEN, INDIAVIX_TOKEN]})
        if resp and resp.get("status") and resp.get("data", {}).get("fetched"):
            for item in resp["data"]["fetched"]:
                tok = str(item["symbolToken"])
                ltp = float(item["ltp"])
                if tok == NIFTY_TOKEN:
                    out["nifty"] = ltp
                elif tok == BANKNIFTY_TOKEN:
                    out["banknifty"] = ltp
                elif tok == INDIAVIX_TOKEN:
                    out["vix"] = ltp
    except Exception as e:
        print(f"[IDX_LTP_ERR] {e}")
    return out


def prepare_daily_context(smart: SmartConnect, state: dict, today_str: str) -> dict:
    """Computes and caches institutional levels + 09:15-09:45 Initial Balance (IB) for Nifty & Bank Nifty."""
    cache = state.get("daily_cache", {})
    if cache.get("date") != today_str:
        cache = {
            "date": today_str,
            "levels": {},
            "nifty_ib_high": None,
            "nifty_ib_low": None,
            "bnf_ib_high": None,
            "bnf_ib_low": None,
            "vix_history": [],
            "trades_today": 0,
            "eod_done": False,
            "cas_done": False,
        }
        state["daily_pnl_inr"] = 0.0
        state["halted_today"] = False

    now = now_ist()
    if not cache.get("levels"):
        from_daily = (now - datetime.timedelta(days=90)).strftime("%Y-%m-%d 09:15")
        to_daily = now.strftime("%Y-%m-%d %H:%M")
        df_daily = fetch_candles(smart, "NSE", NIFTY_TOKEN, "ONE_DAY", from_daily, to_daily)
        if len(df_daily) >= 20:
            cache["levels"] = compute_institutional_levels(df_daily)

    # Capture Initial Balance (09:15 - 09:45 IST) once clock passes 09:45 IST
    if (now.hour > 9 or (now.hour == 9 and now.minute >= 45)) and cache.get("nifty_ib_high") is None:
        ib_from = f"{today_str} 09:15"
        ib_to = f"{today_str} 09:45"
        df_n = fetch_candles(smart, "NSE", NIFTY_TOKEN, "FIVE_MINUTE", ib_from, ib_to)
        df_b = fetch_candles(smart, "NSE", BANKNIFTY_TOKEN, "FIVE_MINUTE", ib_from, ib_to)
        if not df_n.empty and not df_b.empty:
            cache["nifty_ib_high"] = round(float(df_n["high"].max()), 2)
            cache["nifty_ib_low"] = round(float(df_n["low"].min()), 2)
            cache["bnf_ib_high"] = round(float(df_b["high"].max()), 2)
            cache["bnf_ib_low"] = round(float(df_b["low"].min()), 2)

    state["daily_cache"] = cache
    return cache


def evaluate_omega_entry_signal(
    nifty_spot: float,
    bnf_spot: float,
    vix: float,
    cache: dict,
) -> dict:
    """
    Triple-Filter High-Conviction Entry Engine:
      1. Synchronized Nifty + Bank Nifty (99926009) Initial Balance (IB) breakout.
      2. Live Intraday India VIX (99926017) compression-to-expansion slope validation.
      3. Multi-layer institutional level confluence (>= 2 levels aligned with clear ATR runway).
    """
    n_ib_h = cache.get("nifty_ib_high")
    n_ib_l = cache.get("nifty_ib_low")
    b_ib_h = cache.get("bnf_ib_high")
    b_ib_l = cache.get("bnf_ib_low")
    levels = cache.get("levels", {})

    if None in (n_ib_h, n_ib_l, b_ib_h, b_ib_l) or not levels:
        return {"signal": None, "reason": "Awaiting IB & levels"}

    # Buffer: 0.06% beyond IB extremes to avoid tick-noise fakeouts
    n_buf = nifty_spot * 0.0006
    b_buf = bnf_spot * 0.0006

    direction = None
    if nifty_spot > (n_ib_h + n_buf) and bnf_spot > (b_ib_h + b_buf):
        direction = "BULLISH"
    elif nifty_spot < (n_ib_l - n_buf) and bnf_spot < (b_ib_l - b_buf):
        direction = "BEARISH"

    if not direction:
        return {"signal": None, "reason": "No Nifty+BNF IB sync breakout"}

    # India VIX intraday compression slope & regime selection
    vix_hist = cache.get("vix_history", [])
    vix_slope = 0.0
    if len(vix_hist) >= 4:
        vix_slope = round(vix - float(vix_hist[-4]), 3)

    comp_ratio = float(levels.get("compression_ratio", 1.0))
    # Reject extreme VIX crush on breakout unless prior volatility compression (ATR5/ATR14 < 0.85) is releasing
    if vix_slope < -0.35 and comp_ratio > 0.85:
        return {"signal": None, "reason": f"VIX collapsing ({vix_slope}) without prior compression"}

    confluence = check_institutional_confluence(nifty_spot, direction, levels)
    if not confluence.get("passed"):
        return {
            "signal": None,
            "reason": f"Confluence insufficient (score={confluence.get('score')}, blocked={confluence.get('blocked')})",
        }

    # Select structure mode: Phased 1x2 Backspread when VIX > 15.0 or compressed coil expands
    regime_mode = "PHASED_BACKSPREAD" if (vix > 15.0 or comp_ratio < 0.80) else "TREND_ACCEL"

    return {
        "signal": direction,
        "regime_mode": regime_mode,
        "vix_slope": vix_slope,
        "comp_ratio": comp_ratio,
        "matched_levels": confluence.get("matched_levels", []),
    }
def fetch_position_ltps(smart: SmartConnect, pos: dict) -> dict:
    tokens = []
    if pos.get("primary_leg"):
        tokens.append(pos["primary_leg"]["token"])
    if pos.get("secondary_leg"):
        tokens.append(pos["secondary_leg"]["token"])
    if pos.get("hedge_short_leg"):
        tokens.append(pos["hedge_short_leg"]["token"])

    ltps = {}
    if not tokens:
        return ltps
    try:
        resp = smart.getMarketData("LTP", {"NFO": list(set(tokens))})
        if resp and resp.get("status") and resp.get("data", {}).get("fetched"):
            for item in resp["data"]["fetched"]:
                ltps[str(item["symbolToken"])] = float(item["ltp"])
    except Exception as e:
        print(f"[POS_LTP_ERR] {e}")
    return ltps


def evaluate_mark_to_market(pos: dict, ltps: dict) -> dict:
    lot_size = int(pos.get("lot_size", 65))
    stype = pos.get("structure_type", "SINGLE_CONVEX_BUY")

    if stype == "PHASED_1X2_BACKSPREAD":
        l_leg = pos["primary_leg"]
        s_leg = pos["hedge_short_leg"]
        l_cur = ltps.get(l_leg["token"], l_leg["ltp"])
        s_cur = ltps.get(s_leg["token"], s_leg["ltp"])
        l_qty = int(pos["long_lots"]) * lot_size
        s_qty = int(pos["short_lots"]) * lot_size

        gross_l = (l_cur - l_leg["ltp"]) * l_qty
        gross_s = (s_leg["ltp"] - s_cur) * s_qty
        chg_l = compute_fno_charges(l_leg["ltp"], l_cur, l_qty, is_short=False)
        chg_s = compute_fno_charges(s_cur, s_leg["ltp"], s_qty, is_short=True)

        gross_pnl = gross_l + gross_s
        charges = chg_l + chg_s
        net_pnl = gross_pnl - charges
        base_cost = max(float(pos.get("capital_deployed", 1.0)), 1.0)
        return {
            "gross_pnl": round(gross_pnl, 2),
            "charges": round(charges, 2),
            "net_pnl": round(net_pnl, 2),
            "ret_pct": round((net_pnl / base_cost) * 100.0, 2),
            "cur_primary_ltp": l_cur,
        }

    p_leg = pos["primary_leg"]
    p_cur = ltps.get(p_leg["token"], p_leg["ltp"])
    p_qty = int(pos["primary_lots"]) * lot_size
    gross_p = (p_cur - p_leg["ltp"]) * p_qty
    chg_p = compute_fno_charges(p_leg["ltp"], p_cur, p_qty, is_short=False)

    gross_s, chg_s = 0.0, 0.0
    s_leg = pos.get("secondary_leg")
    s_lots = int(pos.get("secondary_lots", 0))
    if s_leg and s_lots > 0:
        s_cur = ltps.get(s_leg["token"], s_leg["ltp"])
        s_qty = s_lots * lot_size
        gross_s = (s_cur - s_leg["ltp"]) * s_qty
        chg_s = compute_fno_charges(s_leg["ltp"], s_cur, s_qty, is_short=False)

    gross_pnl = gross_p + gross_s
    charges = chg_p + chg_s
    net_pnl = gross_pnl - charges
    base_cost = max(float(pos.get("capital_deployed", 1.0)), 1.0)
    return {
        "gross_pnl": round(gross_pnl, 2),
        "charges": round(charges, 2),
        "net_pnl": round(net_pnl, 2),
        "ret_pct": round((net_pnl / base_cost) * 100.0, 2),
        "cur_primary_ltp": p_cur,
    }


def close_active_position(state: dict, mtm: dict, reason: str, now_dt: datetime.datetime) -> None:
    pos = state.get("active_position")
    if not pos:
        return

    net_pnl = float(mtm["net_pnl"])
    state["current_capital"] = round(state["current_capital"] + net_pnl, 2)
    state["daily_pnl_inr"] = round(state.get("daily_pnl_inr", 0.0) + net_pnl, 2)

    if state["current_capital"] > state["peak_capital"]:
        state["peak_capital"] = state["current_capital"]

    dd_pct = ((state["peak_capital"] - state["current_capital"]) / state["peak_capital"]) * 100.0
    if dd_pct > state.get("max_drawdown_pct", 0.0):
        state["max_drawdown_pct"] = round(dd_pct, 2)

    if net_pnl > 0:
        state["loss_streak"] = 0
    else:
        state["loss_streak"] = int(state.get("loss_streak", 0)) + 1

    if state["daily_pnl_inr"] <= -(0.0175 * state["current_capital"]):
        state["halted_today"] = True

    trade_rec = {
        "date": now_dt.strftime("%Y-%m-%d"),
        "exit_time": now_dt.strftime("%H:%M:%S"),
        "structure": pos.get("structure_type"),
        "direction": pos.get("direction"),
        "symbol": pos["primary_leg"]["symbol"],
        "net_pnl": net_pnl,
        "charges": mtm["charges"],
        "ret_pct": mtm["ret_pct"],
        "reason": reason,
    }
    state.setdefault("trade_history", []).append(trade_rec)
    state["active_position"] = None
    save_state(state)

    roi_pct = ((state["current_capital"] - state["initial_capital"]) / state["initial_capital"]) * 100.0
    msg = (
        f"EXIT [{reason}] | {trade_rec['symbol']} ({trade_rec['direction']})\n"
        f"Net P&L: Rs {net_pnl:+,.2f} ({mtm['ret_pct']:+.2f}%) | Charges: Rs {mtm['charges']:,.2f}\n"
        f"Equity: Rs {state['current_capital']:,.2f} (ROI: {roi_pct:+.2f}% | MaxDD: {state['max_drawdown_pct']:.2f}%)"
    )
    send_telegram_alert(msg)


def manage_active_position(smart: SmartConnect, state: dict, now_dt: datetime.datetime) -> None:
    pos = state.get("active_position")
    if not pos:
        return

    ltps = fetch_position_ltps(smart, pos)
    if not ltps:
        return

    mtm = evaluate_mark_to_market(pos, ltps)
    ret_pct = mtm["ret_pct"]
    peak_ret = max(float(pos.get("peak_ret_pct", 0.0)), ret_pct)
    pos["peak_ret_pct"] = peak_ret

    if now_dt.hour > 15 or (now_dt.hour == 15 and now_dt.minute >= 15):
        close_active_position(state, mtm, "EOD_1515_SQUAREOFF", now_dt)
        return

    stop_floor = float(pos.get("stop_floor_pct", -24.0))
    if peak_ret >= 55.0:
        stop_floor = max(stop_floor, round(peak_ret * 0.65, 2))
    elif peak_ret >= 28.0:
        stop_floor = max(stop_floor, 4.0)
    pos["stop_floor_pct"] = stop_floor

    if ret_pct <= stop_floor:
        close_active_position(state, mtm, f"STOP_TRIGGERED({stop_floor:+.1f}%)", now_dt)
        return

    entry_ts = datetime.datetime.fromisoformat(pos["entry_time"])
    elapsed_mins = (now_dt - entry_ts).total_seconds() / 60.0
    if elapsed_mins >= 35.0 and peak_ret < 12.0 and ret_pct < 10.0:
        close_active_position(state, mtm, "35M_STAGNATION_SCRATCH", now_dt)
        return

    stype = pos.get("structure_type")
    pyr_stage = int(pos.get("pyramid_stage", 0))
    cur_p_ltp = mtm["cur_primary_ltp"]
    lot_size = int(pos.get("lot_size", 65))

    if stype in ("SINGLE_CONVEX_BUY", "DUAL_STRIKE_CONVEX_BUY") and now_dt.hour < 14:
        if pyr_stage == 0 and ret_pct >= 28.0:
            cur_lots = int(pos["primary_lots"])
            add_lots = min(max(1, cur_lots // 2), 25 - cur_lots)
            if add_lots >= 1:
                old_avg = float(pos["primary_leg"]["ltp"])
                new_lots = cur_lots + add_lots
                new_avg = round(((cur_lots * old_avg) + (add_lots * cur_p_ltp)) / new_lots, 2)
                pos["primary_leg"]["ltp"] = new_avg
                pos["primary_lots"] = new_lots
                pos["capital_deployed"] = round(pos["capital_deployed"] + (add_lots * cur_p_ltp * lot_size), 2)
                pos["pyramid_stage"] = 1
                pos["stop_floor_pct"] = 4.0
                send_telegram_alert(
                    f"PYRAMID STAGE-1 (+{add_lots} lots) | {pos['primary_leg']['symbol']}\n"
                    f"Unrealized: {ret_pct:+.2f}% | New Avg: {new_avg} | SL trailed to +4.0%"
                )

        elif pyr_stage == 1 and ret_pct >= 55.0:
            cur_lots = int(pos["primary_lots"])
            add_lots = min(max(1, cur_lots // 3), 25 - cur_lots)
            if add_lots >= 1:
                old_avg = float(pos["primary_leg"]["ltp"])
                new_lots = cur_lots + add_lots
                new_avg = round(((cur_lots * old_avg) + (add_lots * cur_p_ltp)) / new_lots, 2)
                pos["primary_leg"]["ltp"] = new_avg
                pos["primary_lots"] = new_lots
                pos["capital_deployed"] = round(pos["capital_deployed"] + (add_lots * cur_p_ltp * lot_size), 2)
                pos["pyramid_stage"] = 2
                pos["stop_floor_pct"] = round(peak_ret * 0.65, 2)
                send_telegram_alert(
                    f"PYRAMID STAGE-2 (+{add_lots} lots) | {pos['primary_leg']['symbol']}\n"
                    f"Unrealized: {ret_pct:+.2f}% | New Avg: {new_avg} | SL trailed to {pos['stop_floor_pct']:+.1f}%"
                )

    save_state(state)


def emit_sebi_cas_scorecard(state: dict, now_dt: datetime.datetime) -> None:
    cache = state.get("daily_cache", {})
    if cache.get("cas_done"):
        return

    day_ret_pct = round((state.get("daily_pnl_inr", 0.0) / max(state["current_capital"], 1.0)) * 100.0, 2)
    state.setdefault("daily_returns", []).append(day_ret_pct)
    stats = compute_sharpe_tstat(state["daily_returns"])

    init_cap = state["initial_capital"]
    cur_cap = state["current_capital"]
    roi_pct = ((cur_cap - init_cap) / init_cap) * 100.0
    day_num = stats["days"]

    summary = (
        f"SEBI CAS SCORECARD | Day {day_num}/180 ({now_dt.strftime('%d %b %Y')})\n"
        f"Strategy: {state['strategy_version']}\n"
        f"Start Cap: Rs {init_cap:,.2f} | Current Cap: Rs {cur_cap:,.2f}\n"
        f"Today P&L: Rs {state.get('daily_pnl_inr', 0.0):+,.2f} ({day_ret_pct:+.2f}%)\n"
        f"Cumulative ROI: {roi_pct:+.2f}% | Max Drawdown: {state['max_drawdown_pct']:.2f}% (<10% Limit)\n"
        f"Trades Today: {cache.get('trades_today', 0)} | Loss Streak: {state.get('loss_streak', 0)}\n"
        f"qtmath Ann. Sharpe: {stats['sharpe']} | Sharpe t-stat: {stats['t_stat']}"
    )

    if now_dt.weekday() == 4 or (day_num % 5 == 0):
        audit_notes = generate_gemini_audit(summary)
        summary = f"{summary}\n\nAI RISK AUDIT:\n{audit_notes}"

    send_telegram_alert(summary)
    cache["cas_done"] = True
    state["daily_cache"] = cache
    save_state(state)


def run_omega_loop() -> None:
    now = now_ist()
    today_str = now.strftime("%Y-%m-%d")

    if now.weekday() >= 5 or today_str in NSE_HOLIDAYS_2026:
        print(f"[HOLIDAY_OR_WEEKEND] Skipping execution on {today_str}")
        return

