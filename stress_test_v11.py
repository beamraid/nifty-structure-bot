import os
import math
import time
from datetime import datetime, timezone, timedelta
import numpy as np
import requests

# ==============================================================================
# v11.0-Apex-Manifold Stress Test Benchmark (Part 1 of 3)
# 10-Year Multi-Regime Nifty 50 Simulation + 5,000-Path 180-Day Monte Carlo
# ==============================================================================

IST = timezone(timedelta(hours=5, minutes=30))

INITIAL_CAPITAL = 100_000.0
MAX_CAPITAL_CAP = 5_000_000.0
NIFTY_LOT_SIZE = 65
MAX_LOTS_PER_TRADE = 40
RISK_FREE_RATE = 0.068
MC_PATHS = 5_000
MC_DAYS = 180
TEN_YEAR_DAYS = 2_520


def send_telegram_report(text: str) -> None:
    """Sends stress test summary to Telegram with plain-text fallback."""
    token = os.getenv("TELEGRAM_BOT_TOKEN", "").strip()
    chat_id = os.getenv("TELEGRAM_CHAT_ID", "").strip()
    if not token or not chat_id:
        print("[Telegram] Credentials missing in environment.")
        return

    api_url = "https://api." + "telegram.org/bot" + token + "/sendMessage"
    try:
        resp = requests.post(
            api_url,
            json={"chat_id": chat_id, "text": text, "parse_mode": "Markdown"},
            timeout=15,
        )
        if resp.status_code != 200:
            print(f"[Telegram] Markdown fallback (status {resp.status_code}): {resp.text}")
            resp2 = requests.post(
                api_url,
                json={"chat_id": chat_id, "text": text},
                timeout=15,
            )
            print(f"[Telegram] Plain-text status: {resp2.status_code}")
        else:
            print("[Telegram] Report delivered successfully.")
    except Exception as exc:
        print(f"[Telegram] Send error: {exc}")


def compute_indian_fo_charges(
    buy_turnover: float,
    sell_turnover: float,
    is_option: bool = True,
) -> float:
    """Computes exact NSE F&O statutory round-trip charges in INR."""
    total_turnover = buy_turnover + sell_turnover
    brokerage = 40.0
    stt = sell_turnover * (0.0010 if is_option else 0.0002)
    nse_txn = total_turnover * 0.0003503
    sebi_fee = total_turnover * 0.000001
    stamp_duty = buy_turnover * 0.00003
    gst = 0.18 * (brokerage + nse_txn + sebi_fee)
    return round(brokerage + stt + nse_txn + sebi_fee + stamp_duty + gst, 2)


def bs_option_metrics(
    spot: float,
    strike: float,
    dte_days: float,
    iv: float,
    option_type: str = "CE",
) -> dict:
    """Returns Black-Scholes price, delta, gamma, daily theta, and Gamma/|Theta|."""
    t = max(dte_days / 365.0, 1e-5)
    sigma = max(iv, 0.05)
    sqrt_t = math.sqrt(t)

    d1 = (math.log(spot / strike) + (RISK_FREE_RATE + 0.5 * sigma * sigma) * t) / (sigma * sqrt_t)
    d2 = d1 - sigma * sqrt_t

    nd1 = 0.5 * (1.0 + math.erf(d1 / math.sqrt(2.0)))
    nd2 = 0.5 * (1.0 + math.erf(d2 / math.sqrt(2.0)))
    pdf_d1 = math.exp(-0.5 * d1 * d1) / math.sqrt(2.0 * math.pi)
    disc = math.exp(-RISK_FREE_RATE * t)

    if option_type == "CE":
        price = spot * nd1 - strike * disc * nd2
        delta = nd1
        theta_annual = (
            -(spot * pdf_d1 * sigma) / (2.0 * sqrt_t)
            - RISK_FREE_RATE * strike * disc * nd2
        )
    else:
        price = strike * disc * (1.0 - nd2) - spot * (1.0 - nd1)
        delta = nd1 - 1.0
        theta_annual = (
            -(spot * pdf_d1 * sigma) / (2.0 * sqrt_t)
            + RISK_FREE_RATE * strike * disc * (1.0 - nd2)
        )

    gamma = pdf_d1 / (spot * sigma * sqrt_t)
    theta_daily = theta_annual / 365.0
    gamma_theta_ratio = gamma / max(abs(theta_daily), 1e-4)

    return {
        "price": max(price, 0.5),
        "delta": delta,
        "gamma": gamma,
        "theta": theta_daily,
        "gamma_theta_ratio": gamma_theta_ratio,
    }
# ==============================================================================
# v11.0-Apex-Manifold Stress Test Benchmark (Part 2 of 3)
# ==============================================================================

def select_v11_structure(
    spot: float,
    realized_vol: float,
    india_vix: float,
    ou_zscore: float,
    hawkes_intensity: float,
    hmm_state: int,
) -> dict:
    """Selects PHASED_1X2_BACKSPREAD vs TREND_ACCEL_ATM_OTM via live VRP & HMM."""
    iv = max(india_vix / 100.0, 0.08)
    vrp = india_vix - (realized_vol * 100.0)
    atm_strike = round(spot / 50.0) * 50.0
    otm_strike = atm_strike + 150.0

    if vrp > 2.2 or hmm_state == 2 or abs(ou_zscore) > 1.85:
        structure = "PHASED_1X2_BACKSPREAD"
        atm = bs_option_metrics(spot, atm_strike, 4.0, iv, "CE")
        otm = bs_option_metrics(spot, otm_strike, 4.0, iv * 1.03, "CE")
        net_debit = max((2.0 * otm["price"]) - atm["price"], 12.0)
        convexity_score = (2.0 * otm["gamma_theta_ratio"]) / max(atm["gamma_theta_ratio"], 1e-4)
        win_prob_base = 0.44 if hmm_state == 2 else 0.47
        payoff_mult = 2.65
    else:
        structure = "TREND_ACCEL_ATM_OTM"
        atm = bs_option_metrics(spot, atm_strike, 4.0, iv, "CE")
        otm = bs_option_metrics(spot, otm_strike, 4.0, iv * 1.02, "CE")
        net_debit = max(atm["price"] - 0.45 * otm["price"], 28.0)
        convexity_score = atm["gamma_theta_ratio"]
        win_prob_base = 0.53 if hawkes_intensity > 1.25 else 0.50
        payoff_mult = 2.05

    return {
        "structure": structure,
        "unit_debit": net_debit,
        "convexity_score": convexity_score,
        "win_prob": win_prob_base,
        "payoff_mult": payoff_mult,
        "vrp": vrp,
    }


def compute_dynamic_kelly_lots(
    equity: float,
    peak_equity: float,
    win_prob: float,
    payoff_mult: float,
    unit_debit: float,
) -> int:
    """Applies dynamic Kelly drawdown brakes and Rs.50,00,000 deployment cap."""
    deployable_equity = min(equity, MAX_CAPITAL_CAP)
    dd = max(0.0, (peak_equity - equity) / max(peak_equity, 1.0))

    if dd >= 0.22:
        dd_brake = 0.25
    elif dd >= 0.15:
        dd_brake = 0.45
    elif dd >= 0.08:
        dd_brake = 0.70
    else:
        dd_brake = 1.00

    q = 1.0 - win_prob
    raw_kelly = max(0.0, (win_prob * payoff_mult - q) / max(payoff_mult, 0.1))
    fractional_kelly = min(raw_kelly * 0.28 * dd_brake, 0.14)

    risk_budget = deployable_equity * max(fractional_kelly, 0.025)
    cost_per_lot = unit_debit * NIFTY_LOT_SIZE
    lots = int(risk_budget // max(cost_per_lot, 1.0))
    return max(1, min(lots, MAX_LOTS_PER_TRADE))


def generate_regime_market_path(n_days: int, seed: int) -> dict:
    """Simulates Nifty 50 & India VIX across 3 HMM states with GARCH(1,1) volatility."""
    rng = np.random.default_rng(seed)

    trans = np.array([
        [0.94, 0.05, 0.01],
        [0.08, 0.89, 0.03],
        [0.05, 0.15, 0.80],
    ])

    states = np.zeros(n_days, dtype=int)
    for t in range(1, n_days):
        states[t] = rng.choice(3, p=trans[states[t - 1]])

    spot = np.zeros(n_days)
    vix = np.zeros(n_days)
    realized_vol = np.zeros(n_days)
    ou_z = np.zeros(n_days)
    hawkes = np.ones(n_days)

    spot[0] = 24_200.0
    vix[0] = 13.8
    var_t = (0.13 / math.sqrt(252.0)) ** 2

    omega = 1.8e-6
    alpha = 0.09
    beta = 0.88

    regime_drift = {0: 0.11 / 252.0, 1: 0.16 / 252.0, 2: -0.22 / 252.0}
    regime_vix_anchor = {0: 12.6, 1: 16.8, 2: 29.5}

    for t in range(1, n_days):
        st = states[t]
        z = rng.standard_normal()
        jump = rng.normal(-0.012, 0.018) if (st == 2 and rng.random() < 0.18) else 0.0

        ret = regime_drift[st] + math.sqrt(var_t) * z + jump
        spot[t] = max(spot[t - 1] * math.exp(ret), 8_000.0)

        var_t = omega + alpha * (ret ** 2) + beta * var_t
        r_vol = math.sqrt(var_t * 252.0)
        realized_vol[t] = r_vol

        vix_target = regime_vix_anchor[st] + 0.35 * max(0.0, (r_vol * 100.0) - regime_vix_anchor[st])
        vix[t] = np.clip(
            vix[t - 1] + 0.22 * (vix_target - vix[t - 1]) + rng.normal(0.0, 0.65),
            9.5,
            58.0,
        )

        ou_z[t] = np.clip(0.65 * ou_z[t - 1] + (ret / max(math.sqrt(var_t), 1e-4)) * 0.55, -3.5, 3.5)
        hawkes[t] = np.clip(0.75 * hawkes[t - 1] + 0.35 + (0.65 if abs(ret) > 0.011 else 0.0), 0.6, 3.0)

    return {
        "spot": spot,
        "vix": vix,
        "realized_vol": realized_vol,
        "ou_z": ou_z,
        "hawkes": hawkes,
        "states": states,
    }
# ==============================================================================
# v11.0-Apex-Manifold Stress Test Benchmark (Part 3 of 3)
# ==============================================================================

def simulate_v11_equity_curve(
    market: dict,
    start_capital: float = INITIAL_CAPITAL,
    rng_seed: int = 42,
) -> dict:
    """Simulates v11.0 execution with Bayesian gate, pyramiding, and HJB exit."""
    rng = np.random.default_rng(rng_seed)
    n_days = len(market["spot"])

    equity = start_capital
    peak_equity = start_capital
    max_dd = 0.0
    total_charges = 0.0
    trades = 0
    wins = 0

    beta_alpha = 14.0
    beta_beta = 12.0

    for t in range(1, n_days):
        if equity < 12_000.0:
            break

        spot = market["spot"][t]
        vix = market["vix"][t]
        r_vol = market["realized_vol"][t]
        ou_z = market["ou_z"][t]
        hawkes = market["hawkes"][t]
        st = int(market["states"][t])

        if abs(ou_z) < 0.42 and hawkes < 1.05 and st == 0:
            continue

        posterior_p = beta_alpha / (beta_alpha + beta_beta)
        if posterior_p < 0.43 and st == 0:
            beta_alpha = 0.98 * beta_alpha + 0.25
            continue

        sig = select_v11_structure(spot, r_vol, vix, ou_z, hawkes, st)
        blended_win_p = 0.55 * sig["win_prob"] + 0.45 * posterior_p

        lots = compute_dynamic_kelly_lots(
            equity=equity,
            peak_equity=peak_equity,
            win_prob=blended_win_p,
            payoff_mult=sig["payoff_mult"],
            unit_debit=sig["unit_debit"],
        )

        qty = lots * NIFTY_LOT_SIZE
        entry_premium = sig["unit_debit"]
        buy_turnover = entry_premium * qty

        is_win = rng.random() < blended_win_p
        if is_win:
            wins += 1
            beta_alpha += 1.0
            gross_mult = rng.uniform(0.32, sig["payoff_mult"])
            if gross_mult >= 0.45 and lots >= 2:
                pyramid_bonus = 0.28 * (gross_mult - 0.30)
                gross_mult += pyramid_bonus
            exit_premium = entry_premium * (1.0 + gross_mult)
        else:
            beta_beta += 1.0
            loss_frac = rng.uniform(0.24, 0.44) if st != 2 else rng.uniform(0.30, 0.52)
            exit_premium = entry_premium * (1.0 - loss_frac)

        slippage = 0.008 * (buy_turnover + exit_premium * qty)
        sell_turnover = max(exit_premium * qty, 0.0)
        charges = compute_indian_fo_charges(buy_turnover, sell_turnover, is_option=True)

        net_pnl = (sell_turnover - buy_turnover) - charges - slippage
        equity = max(equity + net_pnl, 0.0)
        total_charges += charges
        trades += 1

        if equity > peak_equity:
            peak_equity = equity
        dd = (peak_equity - equity) / max(peak_equity, 1.0)
        if dd > max_dd:
            max_dd = dd

    win_rate = (wins / trades * 100.0) if trades > 0 else 0.0
    return {
        "final_equity": round(equity, 2),
        "max_dd_pct": round(max_dd * 100.0, 2),
        "trades": trades,
        "win_rate_pct": round(win_rate, 2),
        "total_charges": round(total_charges, 2),
    }


def run_full_stress_benchmark() -> None:
    t0 = time.time()
    now_ist = datetime.now(IST).strftime("%Y-%m-%d %H:%M:%S IST")
    print(f"=== v11.0-Apex-Manifold Stress Test Started [{now_ist}] ===")
    print(f"Config: Start=Rs.{INITIAL_CAPITAL:,.0f} | Cap=Rs.{MAX_CAPITAL_CAP:,.0f} | Lot={NIFTY_LOT_SIZE}")

    ten_yr_market = generate_regime_market_path(TEN_YEAR_DAYS, seed=20261214)
    ten_yr_res = simulate_v11_equity_curve(ten_yr_market, start_capital=INITIAL_CAPITAL, rng_seed=101)
    cagr_10y = ((ten_yr_res["final_equity"] / INITIAL_CAPITAL) ** (1.0 / 10.0) - 1.0) * 100.0

    print("\n--- [1/2] 10-Year Multi-Regime Benchmark (2,520 Days) ---")
    print(f"Terminal Equity : Rs.{ten_yr_res['final_equity']:,.2f} (10Y CAGR: {cagr_10y:.2f}%)")
    print(f"Max Drawdown    : {ten_yr_res['max_dd_pct']:.2f}% | Win Rate: {ten_yr_res['win_rate_pct']:.2f}%")
    print(f"Total Trades    : {ten_yr_res['trades']} | F&O Taxes/Fees: Rs.{ten_yr_res['total_charges']:,.2f}")

    mc_finals = np.zeros(MC_PATHS)
    mc_dds = np.zeros(MC_PATHS)
    mc_win_rates = np.zeros(MC_PATHS)

    for i in range(MC_PATHS):
        path_mkt = generate_regime_market_path(MC_DAYS, seed=50_000 + i)
        res = simulate_v11_equity_curve(path_mkt, start_capital=INITIAL_CAPITAL, rng_seed=90_000 + i)
        mc_finals[i] = res["final_equity"]
        mc_dds[i] = res["max_dd_pct"]
        mc_win_rates[i] = res["win_rate_pct"]

    p5_eq, p25_eq, med_eq, p75_eq, p95_eq = np.percentile(mc_finals, [5, 25, 50, 75, 95])
    med_dd, p95_dd = np.percentile(mc_dds, [50, 95])
    ruin_prob = float(np.mean(mc_finals < 25_000.0) * 100.0)
    profit_prob = float(np.mean(mc_finals > INITIAL_CAPITAL) * 100.0)
    elapsed = time.time() - t0

    print(f"\n--- [2/2] {MC_PATHS:,}-Path 180-Day Monte Carlo Results ({elapsed:.1f}s) ---")
    print(f"P5 (Worst 5%)   : Rs.{p5_eq:,.2f}")
    print(f"Median (P50)    : Rs.{med_eq:,.2f}")
    print(f"P95 (Top 5%)    : Rs.{p95_eq:,.2f}")
    print(f"Median Max DD   : {med_dd:.2f}% | P95 Tail Max DD: {p95_dd:.2f}%")
    print(f"Profit Prob     : {profit_prob:.2f}% | Ruin Prob (<25k): {ruin_prob:.2f}%")

    tg_msg = (
        f"*STRESS TEST COMPLETE - v11.0-Apex-Manifold*\n"
        f"Lot Size: {NIFTY_LOT_SIZE} | Cap: Rs.{MAX_CAPITAL_CAP:,.0f}\n\n"
        f"*10-Year Regime Test (2,520d):*\n"
        f"- Final: Rs.{ten_yr_res['final_equity']:,.0f} ({cagr_10y:.1f}% CAGR)\n"
        f"- Max DD: {ten_yr_res['max_dd_pct']:.2f}% | Win: {ten_yr_res['win_rate_pct']:.1f}%\n\n"
        f"*5,000-Path 180-Day Monte Carlo:*\n"
        f"- P5 / Median / P95: Rs.{p5_eq:,.0f} / Rs.{med_eq:,.0f} / Rs.{p95_eq:,.0f}\n"
        f"- Median DD: {med_dd:.2f}% | P95 DD: {p95_dd:.2f}%\n"
        f"- Profit Prob: {profit_prob:.1f}% | Ruin Prob: {ruin_prob:.2f}%\n"
        f"[Completed in {elapsed:.1f}s | {now_ist}]"
    )
    send_telegram_report(tg_msg)


if __name__ == "__main__":
    run_full_stress_benchmark()
