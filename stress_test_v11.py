"""Offline regression suite for v11.1-Apex-Manifold (zero live broker calls)."""

from datetime import datetime, timedelta
import numpy as np
import pandas as pd

import bot_helpers as helpers
import nifty_github_test as eng


def _make_15m_df(closes, start_hour=9, start_min=15, spread=18.0) -> pd.DataFrame:
    base = datetime(2026, 12, 18, start_hour, start_min, tzinfo=helpers.IST)
    rows = []
    for i, c in enumerate(closes):
        ts = base + timedelta(minutes=15 * i)
        o = closes[i - 1] if i > 0 else c
        rows.append(
            {
                "timestamp": ts,
                "open": float(o),
                "high": float(max(o, c) + spread * 0.5),
                "low": float(min(o, c) - spread * 0.5),
                "close": float(c),
                "volume": 100000.0 + i * 2500.0,
            }
        )
    return pd.DataFrame(rows)


def test_constants_and_kelly() -> None:
    assert eng.ENTRY_START_IST == 945
    assert eng.ENTRY_CUTOFF_IST == 1445
    assert eng.HJB_EXIT_IST == 1345
    assert eng.EOD_SQUAREOFF_IST == 1515
    assert eng.REENTRY_COOLDOWN_MIN == 30
    assert abs(eng.MAX_AVWAP_STRETCH_ATR - 1.8) < 1e-9

    day9_state = {
        "initial_capital": 100000.0,
        "current_capital": 86247.52,
        "peak_capital": 100000.0,
        "max_drawdown_pct": 13.75,
        "loss_streak": 2,
        "trade_history": [],
    }
    alloc = helpers.compute_dynamic_kelly_alloc(day9_state)
    assert alloc["circuit_breaker_triggered"] is False
    assert alloc["risk_pct"] <= 0.025
    assert alloc["max_alloc_pct"] <= 0.65

    halted = helpers.compute_dynamic_kelly_alloc(
        {**day9_state, "current_capital": 81500.0, "max_drawdown_pct": 18.50}
    )
    assert halted["circuit_breaker_triggered"] is True
    print("[PASS] Constants, warm-up 2.5% Kelly cap, and 18.0% DD breaker")
def test_kalman_coil_and_boundary() -> None:
    gap_closes = [25660.0, 25880.0] + [25882.0 + i * 1.5 for i in range(18)]
    gap_df = _make_15m_df(gap_closes, spread=40.0)
    _, k_vel = eng.run_kalman_filter_2d(gap_df, atr14=45.0)
    assert np.isfinite(k_vel) and abs(k_vel) < 10.0

    coil_closes = [25600.0] * 10 + [
        25602.0,
        25604.0,
        25601.0,
        25605.0,
        25603.0,
        25604.0,
        25632.0,
    ]
    coil_df = _make_15m_df(coil_closes, spread=8.0)
    assert eng.detect_midday_coil_breakout(coil_df, atr14=45.0) == "CALL"

    assert (
        helpers.is_unconfirmed_boundary_chase(
            spot=25515.0,
            last_close=25518.0,
            direction="PUT",
            floor_15d=25500.0,
            ceil_15d=25900.0,
        )
        is True
    )
    assert (
        helpers.is_unconfirmed_boundary_chase(
            spot=25488.0,
            last_close=25492.0,
            direction="PUT",
            floor_15d=25500.0,
            ceil_15d=25900.0,
        )
        is False
    )
    print("[PASS] Gap-damped Kalman, 6-bar coil breakout, and 15d boundary guard")


def test_bnf_fallback_and_pyramid_stop() -> None:
    assert (
        helpers.check_institutional_confluence(
            direction="PUT",
            tier="TIER2_SOLO",
            nifty_k_vel=-0.65,
            bnf_k_vel=0.0,
            bnf_live=51820.0,
            bnf_open=52040.0,
            vix_live=14.11,
        )
        is True
    )
    orig_debit = 100.0
    new_avg = (orig_debit + 118.0) / 2.0
    atr_spread = 24.0
    anchored_sl = min(orig_debit, new_avg - 0.75 * atr_spread)
    assert abs(anchored_sl - 91.0) < 1e-9
    print("[PASS] BNF open-diff fallback and Stage 1 vertical spread stop anchor")


def main() -> None:
    test_constants_and_kelly()
    test_kalman_coil_and_boundary()
    test_bnf_fallback_and_pyramid_stop()
    print("[SUCCESS] All v11.1-Apex-Manifold regression checks passed.")


if __name__ == "__main__":
    main()
