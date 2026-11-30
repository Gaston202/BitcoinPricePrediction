"""Run the rules-based strategy (direction + range model, no agent) and save to reports/results/rule/.

    python scripts/run_rule_strategy.py

1. tune        27-point grid x 2 variants on the development period only -> tuning.csv, selection.json
2. evaluate    chosen settings on every window, vs baselines and the selected 1h agent -> metrics.csv, sharpe_tests.csv
3. robustness  fees, slippage, one-candle delay, and the whole grid on development + test -> robustness.csv
4. direction   direction model only, re-tuned at each Binance fee level -> direction_only_by_fee.csv
5. trailing    direction model + hourly trailing stop from the low band, no take-profit -> trailing_stop*.csv
6. overlay     4h / 1D SMA200 trend backbone, ML only for entry timing and size -> trend_overlay*.csv

Reads frozen inputs only; needs reports/results/agent/ (from `make agent`) for the agent comparison.
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.atomic import atomic_path  # noqa: E402
from src.evaluation import rule_strategy as rs  # noqa: E402


def main() -> None:
    t0 = time.time()
    from src.evaluation.agent_backtest import MarketData

    rd = rs.RuleData(MarketData.build(intervals=("1h", "4h", "1D"), scorers=("lexicon",)))
    print(f"data ready ({time.time() - t0:.0f}s)", flush=True)
    tuning = rs.tune(rd)
    rs.save(tuning, "tuning.csv")
    chosen = rs.best_params(tuning)
    print("chosen on development:", chosen, flush=True)
    metrics, tests = rs.evaluate(rd, chosen)
    rs.save(metrics, "metrics.csv")
    rs.save(tests, "sharpe_tests.csv")
    rs.save(rs.robustness(rd, chosen), "robustness.csv")
    rs.save(rs.direction_only(rd), "direction_only_by_fee.csv")
    trail, trail_grid = rs.trailing_stop(rd)
    rs.save(trail, "trailing_stop.csv")
    rs.save(trail_grid, "trailing_stop_grid.csv")
    for df, name in zip(
        rs.trend_overlay(rd), ("trend_overlay.csv", "trend_overlay_tests.csv", "trend_overlay_grid.csv"), strict=False
    ):
        rs.save(df, name)
    with atomic_path(rs.RESULTS_DIR / "selection.json") as tmp:
        tmp.write_text(json.dumps({"params": chosen, "range_model": rd.range_info}, indent=1))
    cols = ["window", "strategy", "total_return", "sharpe", "max_drawdown", "trades"]
    print(metrics[cols].round(3).to_string(index=False))
    print(f"done in {(time.time() - t0) / 60:.1f} min -> {rs.RESULTS_DIR}")


if __name__ == "__main__":
    main()
