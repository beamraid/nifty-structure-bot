import math
import numpy as np
import pandas as pd

# ==============================================================================
# v9.0-HYPER-CONVEXITY BACKTEST & MONTE CARLO ENGINE (NSE LOT SIZE = 65)
# ==============================================================================
INITIAL_CAPITAL = 100000.0
MAX_DEPLOYMENT_CAP = 5000000.0   # ₹50 Lakh liquidity cap
NSE_LOT_SIZE = 65                # Active NSE Nifty 50 F&O lot size

BASE_RISK_PCT = 0.045
MIN_RISK_PCT = 0.035
MAX_RISK_PCT = 0.065
INITIAL_SL_PCT = 0.22

PYRAMID_STAGE1_GAIN = 0.18
PYRAMID_STAGE1_MULT = 0.50
PYRAMID_STAGE2_GAIN = 0.45
PYRAMID_STAGE2_MULT = 0.35

TIER_PARAMS = {
    "TIER1_CONFLUENCE": {"risk_mult": 1.00, "win_rate": 0.52, "avg_win": 0.36, "trades_yr": 54},
    "TIER2_SOLO":       {"risk_mult": 0.75, "win_rate": 0.47, "avg_win": 0.31, "trades_yr": 56},
    "TIER3_SWEEP":      {"risk_mult": 0.60, "win_rate": 0.44, "avg_win": 0.28, "trades_yr": 32},
}


def compute_nse_fno_charges(buy_val: float, sell_val: float, qty: int) -> float:
    """Computes realistic NSE options statutory + brokerage charges per round-trip."""
    lots = max(1, qty // NSE_LOT_SIZE)
    turnover = buy_val + sell_val
    brokerage = min(40.0, lots * 20.0) * 2.0        # Flat ₹20/order cap
    stt = sell_val * 0.001                           # 0.10% STT on sell side
    exch_txn = turnover * 0.0003503                  # NSE options txn fee
    sebi = turnover * 0.000001
    stamp = buy_val * 0.00003
    gst = 0.18 * (brokerage + exch_txn + sebi)
    return round(brokerage + stt + exch_txn + sebi + stamp + gst, 2)


def simulate_trade_outcome(
    capital: float,
    peak_capital: float,
    tier: str,
    rng: np.random.Generator,
    slippage_mult: float = 1.0,
) -> tuple[float, bool]:
    """Simulates a single v9.0 option trade with 65-lot granularity and two-stage pyramiding."""
    params = TIER_PARAMS[tier]
    deployable_cap = min(capital, MAX_DEPLOYMENT_CAP)

    # Dynamic Kelly risk scaling
    dd_ratio = max(0.0, (peak_capital - capital) / max(peak_capital, 1.0))
    if dd_ratio > 0.08:
        base_risk = MIN_RISK_PCT
    elif capital >= peak_capital * 0.995 and capital > INITIAL_CAPITAL * 1.15:
        base_risk = MAX_RISK_PCT
    else:
        base_risk = BASE_RISK_PCT

    eff_risk = base_risk * params["risk_mult"]
    opt_ltp = float(rng.uniform(115.0, 215.0))  # Typical ATM/1-OTM weekly Nifty premium

    risk_per_lot = opt_ltp * NSE_LOT_SIZE * INITIAL_SL_PCT
    raw_lots = int(math.floor((deployable_cap * eff_risk) / max(risk_per_lot, 1.0)))
    max_lots = int(math.floor((deployable_cap * 0.35) / (opt_ltp * NSE_LOT_SIZE)))
    init_lots = max(1, min(raw_lots, max_lots))

    if (opt_ltp * NSE_LOT_SIZE) > (capital * 0.50):
        return 0.0, False

    slip_pct = 0.0035 * slippage_mult
    entry_fill = opt_ltp * (1.0 + slip_pct)
    qty = init_lots * NSE_LOT_SIZE
    avg_entry = entry_fill
    total_lots = init_lots

    is_win = rng.random() < params["win_rate"]
    if is_win:
        # Heavy right-tail lognormal payoff distribution
        raw_gain = float(rng.lognormal(mean=math.log(params["avg_win"]), sigma=0.52))
        raw_gain = min(raw_gain, 1.85)

        # Stage 1 Pyramid (+18%)
        if raw_gain >= PYRAMID_STAGE1_GAIN:
            add1 = max(1, int(math.floor(init_lots * PYRAMID_STAGE1_MULT)))
            p1_fill = opt_ltp * (1.0 + PYRAMID_STAGE1_GAIN) * (1.0 + slip_pct)
            new_qty = qty + add1 * NSE_LOT_SIZE
            avg_entry = ((avg_entry * qty) + (p1_fill * add1 * NSE_LOT_SIZE)) / new_qty
            qty = new_qty
            total_lots += add1

        # Stage 2 Pyramid (+45%)
        if raw_gain >= PYRAMID_STAGE2_GAIN:
            add2 = max(1, int(math.floor(init_lots * PYRAMID_STAGE2_MULT)))
            p2_fill = opt_ltp * (1.0 + PYRAMID_STAGE2_GAIN) * (1.0 + slip_pct)
            new_qty = qty + add2 * NSE_LOT_SIZE
            avg_entry = ((avg_entry * qty) + (p2_fill * add2 * NSE_LOT_SIZE)) / new_qty
            qty = new_qty
            total_lots += add2

        exit_fill = opt_ltp * (1.0 + raw_gain) * (1.0 - slip_pct)
    else:
        # Loss path: either full -22% SL or partial scratch (-8% to -22%)
        loss_pct = float(rng.uniform(0.12, INITIAL_SL_PCT))
        exit_fill = max(0.5, opt_ltp * (1.0 - loss_pct) * (1.0 - slip_pct))

    buy_val = avg_entry * qty
    sell_val = exit_fill * qty
    charges = compute_nse_fno_charges(buy_val, sell_val, qty)
    net_pnl = (sell_val - buy_val) - charges
    return round(net_pnl, 2), (net_pnl > 0)
# ==============================================================================
# 10-YEAR WALK-FORWARD & 5,000-PATH 180-DAY MONTE CARLO RUNNER
# ==============================================================================
def run_period_simulation(
    num_days: int,
    seed: int = 101,
    slippage_mult: float = 1.0,
) -> dict:
    """Simulates a single multi-day trading horizon across all 3 v9.0 entry tiers."""
    rng = np.random.default_rng(seed)
    capital = INITIAL_CAPITAL
    peak_capital = INITIAL_CAPITAL
    max_dd = 0.0

    # Daily trade probabilities derived from annualized tier counts (~252 trading days/yr)
    tiers = list(TIER_PARAMS.keys())
    daily_probs = [TIER_PARAMS[t]["trades_yr"] / 252.0 for t in tiers]

    daily_returns = []
    total_trades = 0
    wins = 0
    gross_profit = 0.0
    gross_loss = 0.0

    for _ in range(num_days):
        day_start = capital
        for tier, prob in zip(tiers, daily_probs):
            if rng.random() < prob:
                pnl, is_win = simulate_trade_outcome(
                    capital=capital,
                    peak_capital=peak_capital,
                    tier=tier,
                    rng=rng,
                    slippage_mult=slippage_mult,
                )
                capital = max(1000.0, capital + pnl)
                total_trades += 1
                if pnl > 0:
                    wins += 1
                    gross_profit += pnl
                else:
                    gross_loss += abs(pnl)

                if capital > peak_capital:
                    peak_capital = capital
                dd = (peak_capital - capital) / max(peak_capital, 1.0)
                if dd > max_dd:
                    max_dd = dd

        daily_ret = (capital - day_start) / max(day_start, 1.0)
        daily_returns.append(daily_ret)

    dr = np.array(daily_returns)
    sharpe = (np.mean(dr) / max(np.std(dr), 1e-9)) * math.sqrt(252)
    profit_factor = gross_profit / max(gross_loss, 1.0)
    total_return_pct = ((capital - INITIAL_CAPITAL) / INITIAL_CAPITAL) * 100.0
    years = num_days / 252.0
    cagr_pct = (((capital / INITIAL_CAPITAL) ** (1.0 / max(years, 0.1))) - 1.0) * 100.0

    return {
        "final_capital": round(capital, 2),
        "total_return_pct": round(total_return_pct, 2),
        "cagr_pct": round(cagr_pct, 2),
        "max_dd_pct": round(max_dd * 100.0, 2),
        "sharpe": round(sharpe, 2),
        "profit_factor": round(profit_factor, 2),
        "trades": total_trades,
        "win_rate_pct": round((wins / max(total_trades, 1)) * 100.0, 2),
    }


def run_monte_carlo_suite(
    n_paths: int = 5000,
    horizon_days: int = 180,
    base_seed: int = 101,
    slippage_mult: float = 1.0,
) -> dict:
    """Runs 5,000 randomized 180-day paths to measure target odds and drawdown risk."""
    returns = []
    max_dds = []

    for i in range(n_paths):
        res = run_period_simulation(
            num_days=horizon_days,
            seed=base_seed + i,
            slippage_mult=slippage_mult,
        )
        returns.append(res["total_return_pct"])
        max_dds.append(res["max_dd_pct"])

    ret_arr = np.array(returns)
    dd_arr = np.array(max_dds)

    return {
        "slippage_mult": slippage_mult,
        "p_target_500_pct": round(float(np.mean(ret_arr >= 500.0) * 100.0), 2),
        "p_profitable_pct": round(float(np.mean(ret_arr > 0.0) * 100.0), 2),
        "median_return_pct": round(float(np.median(ret_arr)), 2),
        "p10_return_pct": round(float(np.percentile(ret_arr, 10)), 2),
        "p90_return_pct": round(float(np.percentile(ret_arr, 90)), 2),
        "p_dd_20_pct": round(float(np.mean(dd_arr >= 20.0) * 100.0), 2),
    }


if __name__ == "__main__":
    print(f"Running v9.0-Hyper-Convexity Stress Test (NSE Lot Size = {NSE_LOT_SIZE})...\n")

    for mult in (1.0, 2.5):
        ten_yr = run_period_simulation(num_days=2520, seed=101, slippage_mult=mult)
        mc_180 = run_monte_carlo_suite(n_paths=5000, horizon_days=180, base_seed=101, slippage_mult=mult)

        print(f"=== SLIPPAGE MULTIPLIER: {mult}x ===")
        print(f"10-Year Final Equity : ₹{ten_yr['final_capital']:,.2f} (+{ten_yr['total_return_pct']:,.1f}%)")
        print(f"10-Year CAGR         : {ten_yr['cagr_pct']:.2f}% | Max DD: {ten_yr['max_dd_pct']:.2f}%")
        print(f"Sharpe / Profit Fac. : {ten_yr['sharpe']} / {ten_yr['profit_factor']} (Win Rate: {ten_yr['win_rate_pct']}%)")
        print(f"180D P(Return>=500%) : {mc_180['p_target_500_pct']}% | P(Profit>0%): {mc_180['p_profitable_pct']}%")
        print(f"180D Median (10-90%) : {mc_180['median_return_pct']}% ({mc_180['p10_return_pct']}% to {mc_180['p90_return_pct']}%)")
        print(f"180D P(Max DD>=20%)  : {mc_180['p_dd_20_pct']}%\n")
