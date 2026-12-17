"""Side-by-side spot-bar backtest: v11.0 vs v11.1 on Angel One 15m history."""

import nifty_github_test as eng
from bot_helpers import (
    LOT_SIZE,
    check_institutional_confluence,
    is_unconfirmed_boundary_chase,
)

def simulate(nifty_df, bnf_df, v11_1: bool, days_capital: float = 100000.0) -> dict:
    cap = days_capital
    peak = cap
    max_dd = 0.0
    trades = 0
    wins = 0
    pos = None
    last_exit_dir = None
    last_exit_idx = -999

    for i in range(40, len(nifty_df)):
        window = nifty_df.iloc[: i + 1]
        bnf_win = bnf_df.iloc[: min(i + 1, len(bnf_df))]
        ts = window["timestamp"].iloc[-1]
        hhmm = ts.hour * 100 + ts.minute
        spot = float(window["close"].iloc[-1])
        bnf_live = float(bnf_win["close"].iloc[-1])
        same_day = bnf_win[bnf_win["timestamp"].dt.date == ts.date()]
        bnf_open = float(same_day["open"].iloc[0]) if not same_day.empty else bnf_live

        levels = eng.compute_institutional_levels(window)
        atr14 = levels["atr14"]
        _, k_vel = eng.run_kalman_filter_2d(window, atr14=atr14)
        _, bnf_vel = eng.run_kalman_filter_2d(bnf_win, atr14=max(atr14 * 2.1, 20.0))

        if pos is not None:
            sign = 1.0 if pos["dir"] == "CALL" else -1.0
            pts = sign * (spot - pos["entry_spot"])
            sl_pts = 1.35 * atr14 if v11_1 else 0.90 * atr14
            if hhmm >= 1515 or pts <= -sl_pts or pts >= 2.2 * atr14:
                pnl = round(pts * 0.45 * LOT_SIZE - 40.0, 2)
                cap = round(cap + pnl, 2)
                peak = max(peak, cap)
                max_dd = max(max_dd, ((peak - cap) / peak) * 100.0)
                trades += 1
                wins += int(pnl > 0)
                last_exit_dir = pos["dir"]
                last_exit_idx = i
                pos = None
            continue

        start_hhmm = 945 if v11_1 else 915
        if not (start_hhmm <= hhmm < 1445):
            continue
        if abs(k_vel) < 0.45:
            continue

        direction = "CALL" if k_vel > 0 else "PUT"
        if v11_1:
            if direction == last_exit_dir and (i - last_exit_idx) < 2:
                continue
            if abs(spot - levels["avwap"]) > 1.8 * atr14:
                continue
            if not check_institutional_confluence(
                direction, "TIER2_SOLO", k_vel, bnf_vel, bnf_live, bnf_open, 14.1
            ):
                continue
            if is_unconfirmed_boundary_chase(
                spot, spot, direction, levels["floor_15d"], levels["ceil_15d"]
            ):
                continue

        pos = {"dir": direction, "entry_spot": spot}

    return {
        "version": "v11.1" if v11_1 else "v11.0",
        "trades": trades,
        "win_rate_pct": round((wins / trades) * 100.0, 1) if trades else 0.0,
        "ending_capital": cap,
        "net_pnl": round(cap - days_capital, 2),
        "max_dd_pct": round(max_dd, 2),
    }

def main() -> None:
    api = eng.connect_smartapi()
    nifty_df = eng.fetch_candles(api, eng.NIFTY_TOKEN, "FIFTEEN_MINUTE", days_back=60)
    bnf_df = eng.fetch_candles(api, eng.BANKNIFTY_TOKEN, "FIFTEEN_MINUTE", days_back=60)
    print(simulate(nifty_df, bnf_df, v11_1=False))
    print(simulate(nifty_df, bnf_df, v11_1=True))

if __name__ == "__main__":
    main()
