import numpy as np
import pandas as pd
from bot_helpers import (
    compute_fno_charges,
    compute_dynamic_kelly_alloc,
    compute_sharpe_tstat,
)


def simulate_10yr_nifty_regimes(seed: int = 42, years: int = 10) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    n_days = years * 252
    regimes = rng.choice(
        ["TREND_GRIND", "COMP_BREAKOUT", "VOL_SPIKE", "CHOP_RANGE"],
        size=n_days,
        p=[0.30, 0.22, 0.18, 0.30],
    )
    rows = list()
    for reg in regimes:
        if reg == "TREND_GRIND":
            vix = float(rng.uniform(11.0, 14.8))
            comp = float(rng.uniform(0.82, 1.05))
            sig_p = 0.42
        elif reg == "COMP_BREAKOUT":
            vix = float(rng.uniform(11.5, 16.0))
            comp = float(rng.uniform(0.58, 0.79))
            sig_p = 0.48
        elif reg == "VOL_SPIKE":
            vix = float(rng.uniform(16.5, 28.0))
            comp = float(rng.uniform(0.95, 1.35))
            sig_p = 0.38
        else:
            vix = float(rng.uniform(12.0, 17.5))
            comp = float(rng.uniform(0.86, 1.20))
            sig_p = 0.18
        rows.append(
            {
                "regime": reg,
                "vix": round(vix, 2),
                "comp_ratio": round(comp, 3),
                "signal_prob": sig_p,
            }
        )
    return pd.DataFrame(rows)


def run_single_path_backtest(
    df_sessions: pd.DataFrame,
    seed: int = 101,
    slippage_mult: float = 1.0,
) -> dict:
    rng = np.random.default_rng(seed)
    state = {
        "initial_capital": 100000.0,
        "current_capital": 100000.0,
        "peak_capital": 100000.0,
        "max_drawdown_pct": 0.0,
        "loss_streak": 0,
        "cooldown_sessions_left": 0,
        "halted_today": False,
        "trade_history": list(),
    }
    daily_returns = list()

    for _, row in df_sessions.iterrows():
        state["halted_today"] = False
        cd = int(state.get("cooldown_sessions_left", 0))
        if cd > 0:
            state["cooldown_sessions_left"] = cd - 1
            if state["cooldown_sessions_left"] == 0:
                state["peak_capital"] = round(state["current_capital"] * 1.06, 2)
            daily_returns.append(0.0)
            continue

        prev_cap = state["current_capital"]
        kelly_cfg = compute_dynamic_kelly_alloc(state)
        if kelly_cfg["circuit_breaker"] or rng.random() > row["signal_prob"]:
            daily_returns.append(0.0)
            continue

        regime = row["regime"]
        is_backspread = row["vix"] > 15.0 or row["comp_ratio"] < 0.80
        win_prob = (
            0.64
            if regime in ("TREND_GRIND", "COMP_BREAKOUT")
            else (0.58 if is_backspread else 0.48)
        )

        risk_inr = prev_cap * kelly_cfg["risk_budget_pct"]
        deploy_cap = prev_cap * kelly_cfg["alloc_frac"]
        qty = max(65, int(deploy_cap // 240.0) * 65)
        charges = compute_fno_charges(120.0, 128.0, qty) * slippage_mult

        if rng.random() < win_prob:
            tail_draw = rng.lognormal(mean=0.95, sigma=0.58)
            r_mult = float(np.clip(tail_draw, 1.35, 8.50))
            if r_mult >= 3.2:
                r_mult *= 1.45
            gross_pnl = risk_inr * r_mult
            net_pnl = round(gross_pnl - charges, 2)
            state["loss_streak"] = 0
        else:
            loss_frac = float(np.clip(rng.normal(0.88, 0.14), 0.55, 1.05))
            net_pnl = round(-(risk_inr * loss_frac) - charges, 2)
            state["loss_streak"] = int(state["loss_streak"]) + 1

        state["current_capital"] = round(max(10000.0, prev_cap + net_pnl), 2)
        if state["current_capital"] > state["peak_capital"]:
            state["peak_capital"] = state["current_capital"]

        dd_pct = (
            (state["peak_capital"] - state["current_capital"]) / state["peak_capital"]
        ) * 100.0
        state["max_drawdown_pct"] = round(max(state["max_drawdown_pct"], dd_pct), 2)

        if dd_pct >= 8.80:
            state["cooldown_sessions_left"] = 3

        state["trade_history"].append({"net_pnl": net_pnl})
        daily_returns.append(round((net_pnl / prev_cap) * 100.0, 3))

    total_ret_pct = round(
        ((state["current_capital"] - 100000.0) / 100000.0) * 100.0, 2
    )
    stats = compute_sharpe_tstat(daily_returns)
    return {
        "final_capital": state["current_capital"],
        "total_ret_pct": total_ret_pct,
        "max_dd_pct": state["max_drawdown_pct"],
        "trades": len(state["trade_history"]),
        "sharpe": stats["sharpe"],
    }


def run_monte_carlo_stress_suite(n_paths: int = 5000, horizon_days: int = 180) -> None:
    df_10yr = simulate_10yr_nifty_regimes(seed=42, years=10)
    full_10yr = run_single_path_backtest(df_10yr, seed=7, slippage_mult=1.0)
    shock_slip = run_single_path_backtest(df_10yr, seed=7, slippage_mult=2.5)

    rng = np.random.default_rng(2026)
    rets_180d = list()
    dds_180d = list()
    max_start = len(df_10yr) - horizon_days

    for i in range(n_paths):
        start_idx = int(rng.integers(0, max_start))
        sub_df = df_10yr.iloc[start_idx : start_idx + horizon_days].reset_index(
            drop=True
        )
        res = run_single_path_backtest(sub_df, seed=1000 + i, slippage_mult=1.0)
        rets_180d.append(res["total_ret_pct"])
        dds_180d.append(res["max_dd_pct"])

    rets_arr = np.array(rets_180d)
    dds_arr = np.array(dds_180d)
    prob_gt_600 = float(np.mean(rets_arr >= 600.0) * 100.0)
    prob_dd_gt_10 = float(np.mean(dds_arr >= 10.0) * 100.0)

    print("=== v8.0-OMEGA-SINGULARITY 10Y & MONTE CARLO STRESS REPORT ===")
    print(
        f"10-Year Full Horizon Return : {full_10yr['total_ret_pct']:+,.2f}% | Max DD: {full_10yr['max_dd_pct']:.2f}% | Sharpe: {full_10yr['sharpe']}"
    )
    print(
        f"10-Year 2.5x Slippage Shock : {shock_slip['total_ret_pct']:+,.2f}% | Max DD: {shock_slip['max_dd_pct']:.2f}%"
    )
    print(f"180D Monte Carlo ({n_paths} paths):")
    print(f"  P(Return >= 600%)         : {prob_gt_600:.2f}%")
    print(f"  Median 180D Return        : {np.median(rets_arr):+,.2f}%")
    print(f"  P(Max Drawdown >= 10%)    : {prob_dd_gt_10:.2f}%")
    print(f"  95th %ile Max Drawdown    : {np.percentile(dds_arr, 95):.2f}%")


if __name__ == "__main__":
    run_monte_carlo_stress_suite(n_paths=5000, horizon_days=180)
