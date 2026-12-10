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

NIFTY_TOKEN = "99926000"
BANKNIFTY_TOKEN = "99926009"
INDIAVIX_TOKEN = "99926017"

NSE_HOLIDAYS_2026 = {
    "2026-01-26", "2026-02-26", "2026-03-03", "2026-03-26",
    "2026-03-31", "2026-04-03", "2026-04-14", "2026-05-01",
    "2026-05-28", "2026-06-26", "2026-09-14", "2026-10-02",
    "2026-10-20", "2026-11-10", "2026-11-24", "2026-12-25",
}


def init_smartapi() -> SmartConnect:
    api_key = os.getenv("ANGEL_API_KEY", "").strip()
    client_code = os.getenv("ANGEL_CLIENT_CODE", "").strip()
    mpin = (os.getenv("ANGEL_MPIN") or os.getenv("ANGEL_PASSWORD") or "").strip()
    totp_secret = os.getenv("ANGEL_TOTP_SECRET", "").strip()

    if not all([api_key, client_code, mpin, totp_secret]):
        raise RuntimeError("Missing Angel One SmartAPI credentials in environment secrets.")

    smart = SmartConnect(api_key=api_key)
    totp_code = pyotp.TOTP(totp_secret).now()
    session = smart.generateSession(client_code, mpin, totp_code)
    if not session or not session.get("status"):
        raise RuntimeError(f"SmartAPI login failed: {session}")
    return smart


def fetch_candles(
    smart: SmartConnect, exchange: str, token: str, interval: str, from_dt: str, to_dt: str
) -> pd.DataFrame:
    params = {
        "exchange": exchange,
        "symboltoken": token,
        "interval": interval,
        "fromdate": from_dt,
        "todate": to_dt,
    }
    for attempt in range(3):
        try:
            resp = smart.getCandleData(params)
            if resp and resp.get("status") and resp.get("data"):
                cols = ["timestamp", "open", "high", "low", "close", "volume"]
                df = pd.DataFrame(resp["data"], columns=cols)
                for c in ["open", "high", "low", "close", "volume"]:
                    df[c] = pd.to_numeric(df[c], errors="coerce")
                return df.dropna(subset=["close"]).reset_index(drop=True)
        except Exception as e:
            print(f"[CANDLE_ERR_{token}_TRY_{attempt + 1}] {e}")
        time.sleep(0.5)
    return pd.DataFrame()


def fetch_live_index_ltps(smart: SmartConnect) -> dict:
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
    cache = state.get("daily_cache", {})
    if cache.get("date") != today_str:
        state["forward_test_day"] = int(state.get("forward_test_day", 0)) + 1
        cd = int(state.get("cooldown_sessions_left", 0))
        if cd > 0:
            state["cooldown_sessions_left"] = cd - 1
            if state["cooldown_sessions_left"] == 0:
                state["peak_capital"] = round(float(state["current_capital"]) * 1.06, 2)

        cache = {
            "date": today_str,
            "levels": {},
            "nifty_ib_high": None,
            "nifty_ib_low": None,
            "bnf_ib_high": None,
            "bnf_ib_low": None,
            "vix_history": list(),
            "trades_today": 0,
            "preopen_done": False,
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
    n_ib_h = cache.get("nifty_ib_high")
    n_ib_l = cache.get("nifty_ib_low")
    b_ib_h = cache.get("bnf_ib_high")
    b_ib_l = cache.get("bnf_ib_low")
    levels = cache.get("levels", {})

    if None in (n_ib_h, n_ib_l, b_ib_h, b_ib_l) or not levels:
        return {"signal": None, "reason": "Awaiting IB & levels"}

    n_buf = nifty_spot * 0.0005
    b_buf = bnf_spot * 0.0005

    direction = None
    if nifty_spot > (n_ib_h + n_buf) and bnf_spot > (b_ib_h + b_buf):
        direction = "BULLISH"
    elif nifty_spot < (n_ib_l - n_buf) and bnf_spot < (b_ib_l - b_buf):
        direction = "BEARISH"

    if not direction:
        return {"signal": None, "reason": "No Nifty+BNF IB sync breakout"}

    vix_hist = cache.get("vix_history", list())
    vix_slope = 0.0
    if len(vix_hist) >= 4:
        vix_slope = round(vix - float(vix_hist[-4]), 3)

    comp_ratio = float(levels.get("compression_ratio", 1.0))
    if vix_slope < -0.35 and comp_ratio > 0.85:
        return {"signal": None, "reason": f"VIX collapsing ({vix_slope}) without prior compression"}

    confluence = check_institutional_confluence(nifty_spot, direction, levels)
    if not confluence.get("passed"):
        return {
            "signal": None,
            "reason": f"Confluence insufficient (score={confluence.get('score')}, blocked={confluence.get('blocked')})",
        }

    regime_mode = "PHASED_BACKSPREAD" if (vix > 15.0 or comp_ratio < 0.80) else "TREND_ACCEL"

    return {
        "signal": direction,
        "regime_mode": regime_mode,
        "vix_slope": vix_slope,
        "comp_ratio": comp_ratio,
        "matched_levels": confluence.get("matched_levels", list()),
    }


def fetch_position_ltps(smart: SmartConnect, pos: dict) -> dict:
    tokens = [pos["primary_leg"]["token"]]
    if pos.get("secondary_leg"):
        tokens.append(pos["secondary_leg"]["token"])
    out = {}
    try:
        resp = smart.getMarketData("LTP", {"NFO": tokens})
        if resp and resp.get("status") and resp.get("data", {}).get("fetched"):
            for item in resp["data"]["fetched"]:
                out[str(item["symbolToken"])] = float(item["ltp"])
    except Exception as e:
        print(f"[POS_LTP_ERR] {e}")
    return out


def evaluate_mark_to_market(pos: dict, ltps: dict) -> dict:
    lotsize = int(pos["lotsize"])
    p_leg = pos["primary_leg"]
    s_leg = pos.get("secondary_leg")

    p_curr = ltps.get(p_leg["token"], p_leg["entry_ltp"])
    p_qty = p_leg["lots"] * lotsize
    if p_leg["side"] == "BUY":
        gross_pnl = (p_curr - p_leg["entry_ltp"]) * p_qty
        charges = compute_fno_charges(p_leg["entry_ltp"], p_curr, p_qty, is_short=False)
    else:
        gross_pnl = (p_leg["entry_ltp"] - p_curr) * p_qty
        charges = compute_fno_charges(p_curr, p_leg["entry_ltp"], p_qty, is_short=True)

    if s_leg:
        s_curr = ltps.get(s_leg["token"], s_leg["entry_ltp"])
        s_qty = s_leg["lots"] * lotsize
        if s_leg["side"] == "BUY":
            gross_pnl += (s_curr - s_leg["entry_ltp"]) * s_qty
            charges += compute_fno_charges(s_leg["entry_ltp"], s_curr, s_qty, is_short=False)
        else:
            gross_pnl += (s_leg["entry_ltp"] - s_curr) * s_qty
            charges += compute_fno_charges(s_curr, s_leg["entry_ltp"], s_qty, is_short=True)

    net_pnl = round(gross_pnl - charges, 2)
    cap_dep = max(float(pos["capital_deployed"]), 1.0)
    ret_pct = round((net_pnl / cap_dep) * 100.0, 2)

    return {
        "gross_pnl": round(gross_pnl, 2),
        "charges": round(charges, 2),
        "net_pnl": net_pnl,
        "ret_pct": ret_pct,
    }


def close_active_position(state: dict, mtm: dict, reason: str, now_dt: datetime.datetime) -> None:
    pos = state.get("active_position")
    if not pos:
        return

    net_pnl = mtm["net_pnl"]
    state["current_capital"] = round(float(state["current_capital"]) + net_pnl, 2)
    state["daily_pnl_inr"] = round(float(state.get("daily_pnl_inr", 0.0)) + net_pnl, 2)

    if net_pnl > 0:
        state["loss_streak"] = 0
    else:
        state["loss_streak"] = int(state.get("loss_streak", 0)) + 1

    if state["current_capital"] > float(state["peak_capital"]):
        state["peak_capital"] = state["current_capital"]

    dd_pct = ((state["peak_capital"] - state["current_capital"]) / state["peak_capital"]) * 100.0
    state["max_drawdown_pct"] = round(max(float(state.get("max_drawdown_pct", 0.0)), dd_pct), 2)

    if dd_pct >= 8.80:
        state["cooldown_sessions_left"] = 3
        state["halted_today"] = True
    elif state["daily_pnl_inr"] <= -(state["current_capital"] * 0.035):
        state["halted_today"] = True

    record = {
        "date": now_dt.strftime("%Y-%m-%d"),
        "structure": pos["structure_type"],
        "direction": pos["direction"],
        "symbol": pos["primary_leg"]["symbol"],
        "entry_time": pos["entry_time"],
        "exit_time": now_dt.isoformat(),
        "reason": reason,
        "capital_deployed": pos["capital_deployed"],
        "gross_pnl": mtm["gross_pnl"],
        "charges": mtm["charges"],
        "net_pnl": net_pnl,
        "ret_pct": mtm["ret_pct"],
        "peak_ret_pct": pos.get("peak_ret_pct", 0.0),
        "pyramid_stage": pos.get("pyramid_stage", 0),
    }
    state.setdefault("trade_history", list()).append(record)
    state["active_position"] = None
    save_state(state)

    send_telegram_alert(
        f"EXIT [{reason}] | {pos['structure_type']} ({pos['direction']})\n"
        f"Contract: {pos['primary_leg']['symbol']}\n"
        f"Net PnL: Rs {net_pnl:+,.2f} ({mtm['ret_pct']:+.2f}%) | Charges: Rs {mtm['charges']:.2f}\n"
        f"Peak Run-up: {pos.get('peak_ret_pct', 0.0):+.2f}% | Pyramid Stage: {pos.get('pyramid_stage', 0)}\n"
        f"Capital: Rs {state['current_capital']:,.2f} (Max DD: {state['max_drawdown_pct']:.2f}%)"
    )

def manage_active_position(smart: SmartConnect, state: dict, now_dt: datetime.datetime) -> None:
    pos = state.get("active_position")
    if not pos:
        return

    ltps = fetch_position_ltps(smart, pos)
    if not ltps:
        return

    mtm = evaluate_mark_to_market(pos, ltps)
    ret = mtm["ret_pct"]
    peak = max(float(pos.get("peak_ret_pct", 0.0)), ret)
    pos["peak_ret_pct"] = peak

    m_now = now_dt.hour * 60 + now_dt.minute
    stage = int(pos.get("pyramid_stage", 0))

    if pos["structure_type"] == "TREND_ACCEL_ATM_OTM" and pos.get("secondary_leg"):
        s_leg = pos["secondary_leg"]
        s_curr = ltps.get(s_leg["token"], 0.0)
        add_lots = max(1, int(pos["primary_lots"]))
        add_cost = s_curr * add_lots * int(pos["lotsize"])

        if stage == 0 and ret >= 20.0 and m_now <= (13 * 60 + 45):
            if s_curr > 0 and add_cost <= (mtm["net_pnl"] * 0.65) and (s_leg["lots"] + add_lots) <= 45:
                old_lots = int(s_leg["lots"])
                new_lots = old_lots + add_lots
                s_leg["entry_ltp"] = round(((s_leg["entry_ltp"] * old_lots) + (s_curr * add_lots)) / new_lots, 2)
                s_leg["lots"] = new_lots
                pos["secondary_lots"] = new_lots
                pos["long_lots"] = int(pos["primary_lots"]) + new_lots
                pos["capital_deployed"] = round(float(pos["capital_deployed"]) + add_cost, 2)
                pos["pyramid_stage"] = 1
                pos["stop_floor_pct"] = max(float(pos.get("stop_floor_pct", -24.0)), 5.5)
                save_state(state)
                send_telegram_alert(
                    f"PYRAMID STAGE 1 | {pos['direction']}\n"
                    f"Added +{add_lots}L OTM Runner ({s_leg['symbol']}) @ {s_curr}\n"
                    f"Profit Floor Locked: +{pos['stop_floor_pct']:.1f}% | Deployed: Rs {pos['capital_deployed']:,.2f}"
                )
                return

        elif stage == 1 and ret >= 55.0 and m_now <= (14 * 60 + 15):
            if s_curr > 0 and add_cost <= (mtm["net_pnl"] * 0.45) and (s_leg["lots"] + add_lots) <= 55:
                old_lots = int(s_leg["lots"])
                new_lots = old_lots + add_lots
                s_leg["entry_ltp"] = round(((s_leg["entry_ltp"] * old_lots) + (s_curr * add_lots)) / new_lots, 2)
                s_leg["lots"] = new_lots
                pos["secondary_lots"] = new_lots
                pos["long_lots"] = int(pos["primary_lots"]) + new_lots
                pos["capital_deployed"] = round(float(pos["capital_deployed"]) + add_cost, 2)
                pos["pyramid_stage"] = 2
                pos["stop_floor_pct"] = max(float(pos.get("stop_floor_pct", 5.5)), 26.0)
                save_state(state)
                send_telegram_alert(
                    f"PYRAMID STAGE 2 | {pos['direction']}\n"
                    f"Added +{add_lots}L OTM Runner ({s_leg['symbol']}) @ {s_curr}\n"
                    f"Profit Floor Locked: +{pos['stop_floor_pct']:.1f}% | Deployed: Rs {pos['capital_deployed']:,.2f}"
                )
                return

    floor = float(pos.get("stop_floor_pct", -24.0))
    if peak >= 120.0:
        floor = max(floor, peak * 0.76)
    elif peak >= 60.0:
        floor = max(floor, peak * 0.66)
    elif peak >= 30.0:
        floor = max(floor, 12.0)
    elif peak >= 18.0:
        floor = max(floor, 2.5)
    pos["stop_floor_pct"] = round(floor, 2)

    if ret <= floor:
        reason = "TRAILING_PROFIT_LOCK" if floor > 0 else "INITIAL_STOP_LOSS"
        close_active_position(state, mtm, reason, now_dt)


def emit_sebi_cas_scorecard(state: dict, now_dt: datetime.datetime) -> None:
    today_str = now_dt.strftime("%Y-%m-%d")
    cache = state.get("daily_cache", {})
    if cache.get("cas_done") or state.get("last_cas_date") == today_str:
        return

    init_cap = float(state.get("initial_capital", 100000.0))
    curr_cap = float(state.get("current_capital", init_cap))
    daily_pnl = float(state.get("daily_pnl_inr", 0.0))
    prev_cap = max(curr_cap - daily_pnl, 1.0)
    day_ret_pct = round((daily_pnl / prev_cap) * 100.0, 2)

    state.setdefault("daily_returns", list()).append(day_ret_pct)
    total_ret_pct = round(((curr_cap - init_cap) / init_cap) * 100.0, 2)
    stats = compute_sharpe_tstat(state["daily_returns"])

    msg = (
        f"SEBI CAS SCORECARD (Day {state.get('forward_test_day', 1)}/{state.get('total_forward_test_days', 180)} | {now_dt.strftime('%Y-%m-%d %H:%M IST')})\n"
        f"Engine: {state.get('strategy_version', 'v8.0-Omega-Singularity')}\n"
        f"Day PnL: Rs {daily_pnl:+,.2f} ({day_ret_pct:+.2f}%)\n"
        f"Capital: Rs {curr_cap:,.2f} ({total_ret_pct:+.2f}%)\n"
        f"Max Drawdown: {state.get('max_drawdown_pct', 0.0):.2f}%\n"
        f"Trades Today: {cache.get('trades_today', 0)} | Total: {len(state.get('trade_history', list()))}\n"
        f"Sharpe: {stats['sharpe']} | t-stat: {stats['t_stat']}"
    )

    if now_dt.weekday() == 4:
        msg += f"\n\nWEEKLY GEMINI QUANT AUDIT:\n{generate_gemini_audit(msg)}"

    send_telegram_alert(msg)
    cache["cas_done"] = True
    state["last_cas_date"] = today_str
    state["daily_cache"] = cache
    save_state(state)


def run_omega_loop() -> None:
    now = now_ist()
    today_str = now.strftime("%Y-%m-%d")
    run_mode = os.getenv("RUN_MODE", "run").strip().lower()

    if run_mode == "ping":
        state = load_state()
        smart = init_smartapi()
        idx = fetch_live_index_ltps(smart)
        send_telegram_alert(
            f"PING OK | {state.get('strategy_version', 'v8.0-Omega-Singularity')}\n"
            f"Nifty: {idx['nifty']} | BNF: {idx['banknifty']} | VIX: {idx['vix']}\n"
            f"Capital: Rs {state['current_capital']:,.2f} | Max DD: {state['max_drawdown_pct']:.2f}%"
        )
        return

    if now.weekday() >= 5 or today_str in NSE_HOLIDAYS_2026:
        print(f"[HOLIDAY_OR_WEEKEND] Skipping execution on {today_str}")
        return

    mins_from_midnight = now.hour * 60 + now.minute
    if mins_from_midnight < (9 * 60) or mins_from_midnight > (15 * 60 + 55):
        print(f"[OUTSIDE_HOURS] {now.strftime('%H:%M:%S IST')}")
        return

    state = load_state()
    smart = init_smartapi()
    cache = prepare_daily_context(smart, state, today_str)
    scrip_df = None

    start_ts = time.time()
    max_duration = 540.0

    while (time.time() - start_ts) < max_duration:
        loop_now = now_ist()
        m_now = loop_now.hour * 60 + loop_now.minute

        if m_now >= (15 * 60 + 40):
            if state.get("active_position"):
                ltps = fetch_position_ltps(smart, state["active_position"])
                mtm = evaluate_mark_to_market(state["active_position"], ltps)
                close_active_position(state, mtm, "EOD_FORCE_CLOSE", loop_now)
            emit_sebi_cas_scorecard(state, loop_now)
            break

        if (9 * 60) <= m_now < (9 * 60 + 15) and not cache.get("preopen_done"):
            lv = cache.get("levels", {})
            send_telegram_alert(
                f"PRE-OPEN HEARTBEAT (Day {state.get('forward_test_day', 1)}/180)\n"
                f"Capital: Rs {state['current_capital']:,.2f} | Max DD: {state['max_drawdown_pct']:.2f}%\n"
                f"VAH: {lv.get('vah')} | POC: {lv.get('poc')} | VAL: {lv.get('val')} | AVWAP: {lv.get('avwap')}\n"
                f"ATR14: {lv.get('atr14')} | CompRatio: {lv.get('compression_ratio')}"
            )
            cache["preopen_done"] = True
            state["daily_cache"] = cache
            save_state(state)

        if (9 * 60 + 15) <= m_now <= (15 * 60 + 30):

            idx = fetch_live_index_ltps(smart)
            nifty_spot = idx["nifty"]
            bnf_spot = idx["banknifty"]
            vix = idx["vix"]

            if nifty_spot > 0 and vix > 0:
                v_hist = cache.setdefault("vix_history", list())
                v_hist.append(vix)
                if len(v_hist) > 40:
                    cache["vix_history"] = v_hist[-40:]

            if state.get("active_position"):
                manage_active_position(smart, state, loop_now)
            elif (
                (9 * 60 + 46) <= m_now <= (14 * 60 + 35)
                and cache.get("trades_today", 0) < 2
                and not state.get("halted_today", False)
            ):
                kelly_cfg = compute_dynamic_kelly_alloc(state)
                if not kelly_cfg["circuit_breaker"]:
                    sig = evaluate_omega_entry_signal(nifty_spot, bnf_spot, vix, cache)
                    if sig.get("signal"):
                        if scrip_df is None:
                            scrip_df = fetch_scripmaster_df()
                        cands = fetch_nifty_option_chain_candidates(
                            scrip_df, nifty_spot, sig["signal"], loop_now
                        )
                        deploy_cap = state["current_capital"] * kelly_cfg["alloc_frac"]
                        risk_inr = state["current_capital"] * kelly_cfg["risk_budget_pct"]
                        structure = select_optimal_gamma_theta_structure(
                            smart_api=smart,
                            candidates=cands,
                            spot=nifty_spot,
                            vix=vix,
                            direction=sig["signal"],
                            deployable_capital=deploy_cap,
                            risk_budget_inr=risk_inr,
                            regime_mode=sig["regime_mode"],
                        )
                        if structure:
                            structure["entry_time"] = loop_now.isoformat()
                            structure["peak_ret_pct"] = 0.0
                            structure["stop_floor_pct"] = -24.0
                            structure["pyramid_stage"] = 0
                            state["active_position"] = structure
                            cache["trades_today"] = int(cache.get("trades_today", 0)) + 1
                            state["daily_cache"] = cache
                            save_state(state)

                            p_leg = structure["primary_leg"]
                            lots_info = (
                                f"Long {structure['long_lots']}L / Short {structure['short_lots']}L"
                                if structure["structure_type"] == "PHASED_1X2_BACKSPREAD"
                                else f"{structure['primary_lots'] + structure.get('secondary_lots', 0)} Lots"
                            )
                            send_telegram_alert(
                                f"ENTRY [{structure['structure_type']}] | {sig['signal']}\n"
                                f"Primary: {p_leg['symbol']} @ {p_leg['entry_ltp']} ({lots_info})\n"
                                f"Regime: {sig['regime_mode']} | VIX: {vix:.2f} (Slope: {sig['vix_slope']:+.2f})\n"
                                f"Confluence: {', '.join(sig['matched_levels'])}\n"
                                f"Deployed: Rs {structure['capital_deployed']:,.2f} | Max Risk: Rs {risk_inr:,.2f}"
                            )

        time.sleep(15)

    save_state(state)


if __name__ == "__main__":
    run_omega_loop()
