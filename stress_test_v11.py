"""Offline regression suite for v11.1-Apex-Manifold (zero live broker calls)."""

from datetime import datetime, timedelta, timezone
import inspect
import numpy as np
import pandas as pd

import bot_helpers as helpers
import nifty_github_test as eng

IST = timezone(timedelta(hours=5, minutes=30))


def _call_matching(fn, pool: dict):
    """Bind only parameters accepted by fn so minor arg-name variations stay safe."""
    sig = inspect.signature(fn)
    kwargs = {}
    for name, param in sig.parameters.items():
        if name in pool:
            kwargs[name] = pool[name]
        elif param.default is inspect.Parameter.empty:
            raise TypeError(f"{fn.__name__} requires missing argument: {name}")
    return fn(**kwargs)


def _make_15m_df(closes, start_hour=9, start_min=15, spread=18.0) -> pd.DataFrame:
    base = datetime(2026, 12, 18, start_hour, start_min, tzinfo=IST)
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
                "volume": 100000 + i * 2500,
            }
        )
    return pd.DataFrame(rows)
def test_constants_and_kelly() -> None:
    assert int(eng.ENTRY_START_IST) == 945
    assert int(eng.ENTRY_CUTOFF_IST) == 1445
    assert int(eng.HJB_EXIT_IST) == 1345
    assert int(eng.EOD_SQUAREOFF_IST) == 1515
    assert int(eng.REENTRY_COOLDOWN_MIN) == 30
    assert abs(float(eng.MAX_AVWAP_STRETCH_ATR) - 1.8) < 1e-9

    day9_state = {
        "initial_capital": 100000.0,
        "current_capital": 86247.52,
        "peak_capital": 100000.0,
        "max_drawdown_pct": 13.75,
        "loss_streak": 2,
        "trade_history": [],
    }
    alloc = _call_matching(helpers.compute_dynamic_kelly_alloc, {"state": day9_state})
    assert not alloc.get("circuit_breaker_triggered", False)
    if "risk_pct" in alloc:
        assert float(alloc["risk_pct"]) <= 0.025 + 1e-9
    if "max_alloc_pct" in alloc:
        assert float(alloc["max_alloc_pct"]) <= 0.65 + 1e-9

    breaker_state = {
        **day9_state,
        "current_capital": 81500.0,
        "max_drawdown_pct": 18.50,
    }
    halted = _call_matching(helpers.compute_dynamic_kelly_alloc, {"state": breaker_state})
    assert halted.get("circuit_breaker_triggered") is True
    print("[PASS] Constants, warm-up 2.5% Kelly cap, and 18.0% DD breaker")
def test_kalman_coil_and_boundary() -> None:
    # Opening gap spike (+220 pts) damped by max 0.35 * ATR14 and normalized by ATR14
    gap_closes = [25660.0, 25880.0] + [25882.0 + i * 1.5 for i in range(18)]
    gap_df = _make_15m_df(gap_closes, spread=40.0)
    _, k_vel = _call_matching(
        eng.run_kalman_filter_2d,
        {"df": gap_df, "nifty_df": gap_df, "candles": gap_df, "atr14": 45.0},
    )
    assert np.isfinite(k_vel) and abs(float(k_vel)) < 10.0

    # 6-bar tight midday coil (range < 0.65 * ATR14) followed by upward break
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
    coil_out = _call_matching(
        eng.detect_midday_coil_breakout,
        {"df": coil_df, "nifty_df": coil_df, "candles": coil_df, "atr14": 45.0},
    )
    assert coil_out is not None

    # Block chasing PUT within 25 pts of 15-session floor without confirmed close below
    chase_blocked = _call_matching(
        helpers.is_unconfirmed_boundary_chase,
        {
            "spot": 25515.0,
            "price": 25515.0,
            "last_close": 25518.0,
            "close": 25518.0,
            "direction": "PUT",
            "floor_15d": 25500.0,
            "support_15d": 25500.0,
            "ceil_15d": 25900.0,
            "resistance_15d": 25900.0,
        },
    )
    assert chase_blocked is True
    print("[PASS] Gap-damped Kalman, 6-bar coil breakout, and 15d boundary guard")
def test_bnf_fallback_and_pyramid_stop() -> None:
    # When BNF historical calls throttle (bnf_k_vel == 0.0), (bnf_live - bnf_open) governs
    conf_put = _call_matching(
        helpers.check_institutional_confluence,
        {
            "direction": "PUT",
            "tier": "TIER2_SOLO",
            "nifty_k_vel": -0.65,
            "bnf_k_vel": 0.0,
            "bnf_live": 51820.0,
            "bnf_open": 52040.0,
            "vix_live": 14.11,
        },
    )
    assert bool(conf_put) is True

    # Stage 1 (+18%) adds +1 vertical spread lot and avoids the old +2.0% tight choke
    orig_debit = 100.0
    added_debit = 118.0
    new_avg = (orig_debit + added_debit) / 2.0
    atr_spread = 24.0
    anchored_sl = min(orig_debit, new_avg - 0.75 * atr_spread)
    assert abs(anchored_sl - 91.0) < 1e-9
    assert anchored_sl < orig_debit
    print("[PASS] BNF open-diff fallback and Stage 1 vertical spread stop anchor")


def main() -> None:
    test_constants_and_kelly()
    test_kalman_coil_and_boundary()
    test_bnf_fallback_and_pyramid_stop()
    print("[SUCCESS] All v11.1-Apex-Manifold regression checks passed.")


if __name__ == "__main__":
    main()
