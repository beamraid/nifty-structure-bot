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

    n_buf = nifty_spot * 0.0006
    b_buf = bnf_spot * 0.0006

    direction = None
    if nifty_spot > (n_ib_h + n_buf) and bnf_spot > (b_ib_h + b_buf):
        direction = "BULLISH"
    elif nifty_spot < (n_ib_l - n_buf) and bnf_spot < (b_ib_l - b_buf):
        direction = "BEARISH"

    if not direction:
        return {"signal": None, "reason": "No Nifty+BNF IB sync breakout"}

    vix_hist = cache.get("vix_history", [])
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
        "matched_levels": confluence.get("matched_levels", []),
    }
def run_omega_loop() -> None:
    now = now_ist()
    today_str = now.strftime("%Y-%m-%d")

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
    max_duration = 885.0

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

        if (9 * 60 + 15) <= m_now <= (15 * 60 + 30):
            idx = fetch_live_index_ltps(smart)
            nifty_spot = idx["nifty"]
            bnf_spot = idx["banknifty"]
            vix = idx["vix"]

            if nifty_spot > 0 and vix > 0:
                v_hist = cache.setdefault("vix_history", [])
                v_hist.append(vix)
                if len(v_hist) > 40:
                    cache["vix_history"] = v_hist[-40:]

            if state.get("active_position"):
                manage_active_position(smart, state, loop_now)
            elif (
                (9 * 60 + 46) <= m_now <= (14 * 60 + 30)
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
                                f"Contract: {p_leg['symbol']} ({structure['dte']} DTE) | Size: {lots_info}\n"
                                f"Entry: {structure['entry_price']} | Deployed: Rs {structure['capital_deployed']:,.2f}\n"
                                f"Nifty: {nifty_spot} | BNF: {bnf_spot} | VIX: {vix} (Slope: {sig['vix_slope']:+.2f})\n"
                                f"Confluence: {', '.join(sig['matched_levels'])}"
                            )

        save_state(state)
        time.sleep(15.0)


if __name__ == "__main__":
    run_omega_loop()
