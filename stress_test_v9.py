import datetime
from unittest.mock import MagicMock, patch
import pandas as pd
import numpy as np

import bot_helpers as bh
import nifty_github_test as ngt

def run_stress_tests() -> None:
    print("=== RUNNING v9.0-Hyper-Convexity STRESS & CONTRACT AUDIT ===")

    # 1. URL & Baseline Ledger Verification
    assert "OpenAPIScripMaster.json" in bh.SCRIPMASTER_URL, f"Invalid SCRIPMASTER_URL: {bh.SCRIPMASTER_URL}"
    default_st = {
        "initial_capital": 100000.0,
        "current_capital": 94800.0,
        "peak_capital": 100000.0,
        "max_drawdown_pct": 5.20,
        "loss_streak": 1,
        "cooldown_sessions_left": 0,
        "halted_today": False,
        "trade_history": [],
    }
    alloc_base = bh.compute_dynamic_kelly_alloc(dict(default_st))
    assert not alloc_base["circuit_breaker"]
    assert alloc_base["risk_budget_pct"] == 0.065, f"Expected 0.065 base risk, got {alloc_base}"

    # House profits scaling (up to 12.0%)
    house_st = {**default_st, "current_capital": 280000.0, "peak_capital": 280000.0, "loss_streak": 0}
    alloc_house = bh.compute_dynamic_kelly_alloc(house_st)
    assert alloc_house["risk_budget_pct"] == 0.12, f"Expected 0.12 max risk, got {alloc_house}"

    # 18.0% Drawdown 2-Session Cooldown Circuit Breaker
    dd_st = {**default_st, "current_capital": 81500.0, "peak_capital": 100000.0}
    alloc_dd = bh.compute_dynamic_kelly_alloc(dd_st)
    assert alloc_dd["circuit_breaker"] is True
    assert dd_st["cooldown_sessions_left"] == 2

    # 2. Synthetic Institutional Levels & 3-Engine Signal Tests (Mocked to 11:30 AM IST)
    mock_intraday_dt = datetime.datetime(2026, 12, 11, 11, 30, 0, tzinfo=bh.IST)
    with patch("bot_helpers.now_ist", return_value=mock_intraday_dt):
        dates = pd.date_range("2026-09-01", periods=60, freq="B")
        closes = np.linspace(24100, 24500, 60)
        df_daily = pd.DataFrame({
            "timestamp": dates,
            "open": closes - 30,
            "high": closes + 60,
            "low": closes - 60,
            "close": closes,
            "volume": np.full(60, 150000.0),
        })
        levels = bh.compute_institutional_levels(df_daily)
        assert levels["poc"] > 0 and levels["avwap"] > 0

        # Test TIER1_SYNC Bullish
        ctx_sync = {
            "spot": 24620.0,
            "prev_close": 24595.0,
            "session_high": 24625.0,
            "session_low": 24500.0,
            "ib_locked": True,
            "ib_high": 24580.0,
            "ib_low": 24500.0,
            "avwap_5m": 24550.0,
            "ema10_5m": 24570.0,
            "bnf_ib_high": 52400.0,
            "bnf_ib_low": 52100.0,
            "bnf_last": 52510.0,
            "levels": levels,
        }
        sig1 = ngt.evaluate_three_engine_entries(ctx_sync, {"trades_today": 0})
        assert sig1.get("engine") == "TIER1_SYNC" and sig1.get("size_mult") == 1.00, f"Unexpected TIER1: {sig1}"

        # Test TIER2_SOLO Bullish (BNF not broken out)
        ctx_solo = {**ctx_sync, "bnf_last": 52350.0}
        sig2 = ngt.evaluate_three_engine_entries(ctx_solo, {"trades_today": 0})
        assert sig2.get("engine") == "TIER2_SOLO" and sig2.get("size_mult") == 0.75, f"Unexpected TIER2: {sig2}"

        # Test TIER3_SWEEP Bullish (Failed breakdown below IB Low / VAL)
        sweep_floor = min(24500.0, levels["val"])
        ctx_sweep = {
            **ctx_solo,
            "session_low": sweep_floor - 25.0,
            "prev_close": sweep_floor - 2.0,
            "spot": sweep_floor + 8.0,
            "ema10_5m": sweep_floor + 5.0,
            "avwap_5m": sweep_floor + 4.0,
        }
        sig3 = ngt.evaluate_three_engine_entries(ctx_sweep, {"trades_today": 0})
        assert sig3.get("engine") == "TIER3_SWEEP" and sig3.get("size_mult") == 0.65, f"Unexpected TIER3: {sig3}"

    # 3. Gamma/Theta Structure Selector & Lotsize=75 Charges
    mock_api = MagicMock()
    mock_api.getMarketData.return_value = {
        "status": True,
        "data": {
            "fetched": [
                {"symbolToken": "101", "ltp": 180.0},
                {"symbolToken": "102", "ltp": 110.0},
                {"symbolToken": "103", "ltp": 65.0},
                {"symbolToken": "104", "ltp": 35.0},
            ]
        },
    }
    cands = {
        "atm": {"token": "101", "symbol": "NIFTY17DEC2624600CE", "strike": 24600.0, "lotsize": 75, "dte": 4},
        "otm1": {"token": "102", "symbol": "NIFTY17DEC2624700CE", "strike": 24700.0, "lotsize": 75, "dte": 4},
        "otm2": {"token": "103", "symbol": "NIFTY17DEC2624800CE", "strike": 24800.0, "lotsize": 75, "dte": 4},
        "otm3": {"token": "104", "symbol": "NIFTY17DEC2624900CE", "strike": 24900.0, "lotsize": 75, "dte": 4},
    }
    struct = bh.select_optimal_gamma_theta_structure(
        smart_api=mock_api,
        candidates=cands,
        spot=24610.0,
        vix=13.5,
        direction="BULLISH",
        deployable_capital=87000.0,
        risk_budget_inr=6162.0,
        regime_mode="PHASED_BACKSPREAD",
    )
    assert struct is not None and struct["lotsize"] == 75
    charges = bh.compute_fno_charges(110.0, 145.0, 75, is_short=False)
    assert charges > 40.0

    # 4. Sharpe / t-stat Analytics Check
    stats = bh.compute_sharpe_tstat([-5.20, 0.0, 1.85, 2.40, 0.95])
    assert stats["days"] == 5 and "sharpe" in stats and "t_stat" in stats

    print("ALL v9.0-Hyper-Convexity STRESS TESTS PASSED SUCCESSFULLY.")

if __name__ == "__main__":
    run_stress_tests()
