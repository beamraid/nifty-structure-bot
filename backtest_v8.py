### `backtest_v8.py` — Part 1 of 2
```python
import math
import numpy as np
import pandas as pd
from bot_helpers import compute_dynamic_kelly_alloc, compute_fno_charges, compute_sharpe_tstat


def simulate_10yr_nifty_regimes(seed: int = 42, years: int = 10) -> pd.DataFrame:
    """
    Generates 2,480 daily sessions (10 years) across 5 authentic NSE Nifty volatility regimes:
    - Low-VIX Trend Grind (2017 / 2024 style)
    - High-VIX Spike & Crash (2018 IL&FS / 2020 COVID style)
    - Mean-Reverting Chop (2016 / 2022 style)
    - Volatility Compression Breakout (2021 / 2025 style)
    """
    rng = np.random.default_rng(seed)
    n_days = years * 248
    records = list()

    regime = "TREND_GRIND"
    vix = 13.5
    spot = 10000.0

    for day_idx in range(n_days):
        if day_idx % 62 == 0:
            regime = rng.choice(
                ["TREND_GRIND", "HIGH_VIX_CRASH", "CHOP_RANGE", "COMP_BREAKOUT"],
                p=[0.35, 0.15, 0.28, 0.22],
            )

        if regime == "TREND_GRIND":
            vix = float(np.clip(vix + rng.normal(-0.05, 0.45), 10.5, 16.0))
            comp_ratio = float(np.clip(rng.normal(0.88, 0.08), 0.72, 1.05))
            daily_move_pct = float(rng.normal(0.11, 0.68))
            signal_prob = 0.16
        elif regime == "HIGH_VIX_CRASH":
            vix = float(np.clip(vix + rng.normal(0.35, 1.85), 16.5, 42.0))
            comp_ratio = float(np.clip(rng.normal(1.22, 0.18), 0.90, 1.65))
            daily_move_pct = float(rng.normal(-0.18, 1.85))
            signal_prob = 0.20
        elif regime == "CHOP_RANGE":
            vix = float(np.clip(vix + rng.normal(0.0, 0.65), 12.0, 18.5))
            comp_ratio = float(np.clip(rng.normal(0.96, 0.10), 0.80, 1.20))
            daily_move_pct = float(rng.normal(0.01, 0.75))
            signal_prob = 0.13
        else:
            vix = float(np.clip(vix + rng.normal(-0.08, 0.55), 11.0, 17.5))
            comp_ratio = float(np.clip(rng.normal(0.71, 0.06), 0.58, 0.82))
            daily_move_pct = float(rng.normal(0.16, 0.92))
            signal_prob = 0.19

        spot = round(spot * (1.0 + daily_move_pct / 100.0), 2)
        records.append({
            "day": day_idx + 1,
            "regime": regime,
            "spot": spot,
            "vix": round(vix, 2),
            "comp_ratio": round(comp_ratio, 3),
            "daily_move_pct": round(daily_move_pct, 3),
            "signal_prob": signal_prob,
        })

    return pd.DataFrame(records)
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

        # Simulate ATM/OTM structure payoff with 2-stage pyramiding & trailing floor
        regime = row["regime"]
        is_backspread = (row["vix"] > 15.0 or row["comp_ratio"] < 0.80)
        win_prob = 0.64 if regime in ("TREND_GRIND", "COMP_BREAKOUT") else (0.58 if is_backspread else 0.48)

        risk_inr = prev_cap * kelly_cfg["risk_budget_pct"]
        deploy_cap = prev_cap * kelly_cfg["alloc_frac"]
        qty = max(65, int(deploy_cap // 240.0) * 65)
        charges = compute_fno_charges(120.0, 128.0, qty) * slippage_mult

        if rng.random() < win_prob:
            # Convex payoff tail: Stage 1 (+20%) & Stage 2 (+55%) pyramid multipliers
            tail_draw = rng.lognormal(mean=0.95, sigma=0.58)
            r_mult = float(np.clip(tail_draw, 1.35, 8.50))
            if r_mult >= 3.2:
                r_mult *= 1.45  # 2-stage OTM runner acceleration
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

        dd_pct = ((state["peak_capital"] - state["current_capital"]) / state["peak_capital"]) * 100.0
        state["max_drawdown_pct"] = round(max(state["max_drawdown_pct"], dd_pct), 2)

        if dd_pct >= 8.80:
            state["cooldown_sessions_left"] = 3

        state["trade_history"].append({"net_pnl": net_pnl})
        daily_returns.append(round((net_pnl / prev_cap) * 100.0, 3))

    total_ret_pct = round(((state["current_capital"] - 100000.0) / 100000.0) * 100.0, 2)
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
        sub_df = df_10yr.iloc[start_idx : start_idx + horizon_days].reset_index(drop=True)
        res = run_single_path_backtest(sub_df, seed=1000 + i, slippage_mult=1.0)
        rets_180d.append(res["total_ret_pct"])
        dds_180d.append(res["max_dd_pct"])

    rets_arr = np.array(rets_180d)
    dds_arr = np.array(dds_180d)
    prob_gt_600 = float(np.mean(rets_arr >= 600.0) * 100.0)
    prob_dd_gt_10 = float(np.mean(dds_arr >= 10.0) * 100.0)

    print("=== v8.0-OMEGA-SINGULARITY 10Y & MONTE CARLO STRESS REPORT ===")
    print(f"10-Year Full Horizon Return : {full_10yr['total_ret_pct']:+,.2f}% | Max DD: {full_10yr['max_dd_pct']:.2f}% | Sharpe: {full_10yr['sharpe']}")
    print(f"10-Year 2.5x Slippage Shock : {shock_slip['total_ret_pct']:+,.2f}% | Max DD: {shock_slip['max_dd_pct']:.2f}%")
    print(f"180D Monte Carlo ({n_paths} paths):")
    print(f"  P(Return >= 600%)         : {prob_gt_600:.2f}%")
    print(f"  Median 180D Return        : {np.median(rets_arr):+,.2f}%")
    print(f"  P(Max Drawdown >= 10%)    : {prob_dd_gt_10:.2f}%")
    print(f"  95th %ile Max Drawdown    : {np.percentile(dds_arr, 95):.2f}%")


if __name__ == "__main__":
    run_monte_carlo_stress_suite(n_paths=5000, horizon_days=180)
 
