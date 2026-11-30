import numpy as np
import pandas as pd

from src.evaluation import rule_strategy as rs


def _seg(close, p, lo=-0.01, hi=0.01, sma=None):
    idx = pd.date_range("2025-01-01", periods=len(close), freq="1h", tz="UTC")
    seg = pd.DataFrame({"close": close, "p_up": p, "low_q10": lo, "high_q90": hi}, index=idx)
    seg["sma200"] = sma if sma is not None else 0.0
    return seg


def test_enters_on_signal_and_exits_on_exit_threshold():
    seg = _seg([100] * 5, [0.50, 0.60, 0.50, 0.40, 0.50])
    assert rs.rule_targets(seg, entry=0.55, exit=0.45, k=1).tolist() == [0, 1, 1, 0, 0]


def test_stop_and_target_are_fixed_at_entry_and_scaled_by_k():
    # entry at 100 with lo = -1%: stop at 100 * exp(-0.01) = 99.005 (k=1) or 98.02 (k=2)
    seg = _seg([100, 99.5, 99.0, 98.0], [0.6, 0.5, 0.5, 0.5], lo=-0.01, hi=0.05)
    assert rs.rule_targets(seg, 0.55, 0.45, k=1).tolist() == [1, 1, 0, 0]
    assert rs.rule_targets(seg, 0.55, 0.45, k=2).tolist() == [1, 1, 1, 0]
    # take-profit: entry 100, hi = +1% -> target 101.005
    seg = _seg([100, 100.5, 101.1, 101.2], [0.6, 0.5, 0.5, 0.5], lo=-0.05, hi=0.01)
    assert rs.rule_targets(seg, 0.55, 0.45, k=1).tolist() == [1, 1, 0, 0]


def test_reenters_on_the_next_signal_after_a_stop():
    seg = _seg([100, 98, 98, 98], [0.6, 0.6, 0.6, 0.4], lo=-0.01, hi=0.05)
    # stopped out at candle 1 (same candle cannot re-enter), re-enters at candle 2, exits on p_up at 3
    assert rs.rule_targets(seg, 0.55, 0.45, 1).tolist() == [1, 0, 1, 0]


def test_trend_gate_blocks_entries_below_sma_and_forces_exit():
    seg = _seg([100, 100, 100, 100], [0.6] * 4, sma=[101, 99, 99, 101])
    assert rs.rule_targets(seg, 0.55, 0.45, 1, trend_gated=True).tolist() == [0, 1, 1, 0]
    assert rs.rule_targets(seg, 0.55, 0.45, 1, trend_gated=False).tolist() == [1, 1, 1, 1]


def test_missing_inputs_never_open_a_position():
    seg = _seg([100] * 3, [np.nan, 0.6, 0.6], lo=[-0.01, np.nan, -0.01])
    assert rs.rule_targets(seg, 0.55, 0.45, 1).tolist() == [0, 0, 1]


def test_targets_use_no_future_rows():
    rng = np.random.default_rng(0)
    seg = _seg(
        100 * np.exp(np.cumsum(rng.normal(0, 0.005, 300))),
        rng.uniform(0.4, 0.62, 300),
        lo=-rng.uniform(0.002, 0.01, 300),
        hi=rng.uniform(0.002, 0.01, 300),
    )
    full = rs.rule_targets(seg, 0.55, 0.48, 2)
    cut = rs.rule_targets(seg.iloc[:150], 0.55, 0.48, 2)
    pd.testing.assert_series_equal(full.iloc[:150], cut)


def test_grid_is_small():
    assert len(rs.grid()) == 27


def test_range_model_trains_only_before_cutoff():
    hourly = rs.MarketData.build(intervals=("1h",), scorers=("lexicon",)).frames["1h"]
    feats = rs.range_feature_table(hourly)
    cutoff = pd.Timestamp("2021-01-01", tz="UTC")
    a = rs.train_range_model(hourly, cutoff, feats)
    # Changing every row after the cutoff must not change the fitted model.
    later = hourly.copy()
    later.loc[later.index >= cutoff, ["high", "low"]] *= 1.5
    b = rs.train_range_model(later, cutoff, feats)
    before = feats.loc[feats.index < cutoff].dropna().tail(500)
    pd.testing.assert_frame_equal(a.bands(before), b.bands(before))


def test_direction_only_holds_between_thresholds():
    seg = _seg([100] * 6, [0.50, 0.56, 0.50, 0.47, 0.56, np.nan])
    assert rs.direction_targets(seg, entry=0.55, exit=0.48).tolist() == [0, 1, 1, 0, 1, 1]


def test_trailing_stop_only_moves_up_and_has_no_take_profit():
    # lo = -1%: stop at entry 100 -> 99.0; close rises to 110 -> stop 108.9; dip to 109 holds; 108 exits
    seg = _seg([100, 105, 110, 109, 108, 108], [0.6, 0.5, 0.5, 0.5, 0.5, 0.5], lo=-0.01, hi=0.001)
    assert rs.trailing_targets(seg, 0.55, 0.45, k=1).tolist() == [1, 1, 1, 1, 0, 0]
    # a sharp rise never triggers an exit (no take-profit), and a falling close never lowers the stop
    seg = _seg([100, 150, 200], [0.6, 0.5, 0.5], lo=-0.01)
    assert rs.trailing_targets(seg, 0.55, 0.45, k=1).tolist() == [1, 1, 1]


def test_trend_uses_only_completed_candles():
    idx4 = pd.date_range("2025-01-01", periods=3, freq="4h", tz="UTC")
    table = pd.DataFrame({"close": [10.0, 10.0, 10.0], "sma200": [5.0, 20.0, 5.0]}, index=idx4)
    hourly = pd.date_range("2025-01-01", periods=12, freq="1h", tz="UTC")
    got = rs.trend_on_hourly(table, "4h", hourly).tolist()
    # candle 00:00 closes at 04:00 -> known at the close of the 03:00 hourly row
    assert got == [0, 0, 0, 1, 1, 1, 1, 0, 0, 0, 0, 1]


def test_overlay_timing_waits_for_the_model_and_exits_with_the_trend():
    seg = _seg([100] * 5, [0.5, 0.6, 0.5, 0.5, 0.6]).assign(trend=[1, 1, 1, 0, 1])
    assert rs.overlay_targets(seg, "trend+timing", entry=0.55).tolist() == [0, 1, 1, 0, 1]
    assert rs.overlay_targets(seg, "trend").tolist() == [1, 1, 1, 0, 1]
