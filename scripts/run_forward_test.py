"""Forward test of the frozen agent on the data after the snapshot (docs/13 §8).

Run the steps in order and commit after each one, so git shows the settings were fixed first:

    python scripts/run_forward_test.py freeze-config            # 1. record commit + settings (clean tree only)
    python scripts/run_forward_test.py freeze-inputs --sync     # 2. sync Binance, freeze prices + HN news (lexicon)
    python scripts/run_forward_test.py run                      # 3. frozen agents + baselines -> reports/results/agent/

    python scripts/run_forward_test.py seed-live                # fresh install / Docker: frozen data -> data/live/

No OpenRouter quota is used: the news of the forward window is scored with the lexicon only.
"""

from __future__ import annotations

import argparse
import logging
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import pandas as pd  # noqa: E402

from src.data import update  # noqa: E402
from src.evaluation import agent_experiments as ex  # noqa: E402
from src.evaluation import forward_test as ft  # noqa: E402


def _git(*args: str) -> str:
    return subprocess.run(["git", *args], cwd=ROOT, check=True, capture_output=True, text=True).stdout.strip()


def step_freeze_config() -> None:
    # A hash only identifies the code if nothing is uncommitted.
    if _git("status", "--porcelain"):
        sys.exit("Commit or stash your changes first: the frozen config must point at committed code.")
    path = ft.write_config(ft.freeze_config(_git("rev-parse", "HEAD")))
    print(f"Frozen config -> {path} (commit it before freezing the inputs)")


def step_freeze_inputs(sync: bool) -> None:
    if sync:
        status = update.sync()
        print(f"Synced Binance: last candle {status.last_candle}, ok={status.ok}")
    last_full_day = pd.Timestamp.now(tz="UTC").floor("D") - pd.Timedelta("1D")
    print(ft.freeze_inputs(last_full_day))


def step_run() -> None:
    record = ft.load_config()
    metrics, tests, curves = ft.run(record, ft.load_market_data(record))
    ex.save(metrics, ft.METRICS_FILE.name)
    ex.save(tests, ft.TESTS_FILE.name)
    ex.save(curves, ft.CURVES_FILE.name)
    shown = metrics[metrics["strategy"].str.startswith("agent") | metrics["strategy"].isin(ft.COMPARED_WITH)]
    print(shown[["interval", "strategy", "execution", "candles", "total_return", "sharpe"]].round(3).to_string())
    print(tests.round(3).to_string())


def step_seed_live() -> None:
    added = ft.seed_live_data()
    print(f"Seeded data/live/ with {added} frozen candles" if added else "data/live/ already has data: left as is")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("step", choices=["freeze-config", "freeze-inputs", "run", "seed-live"])
    parser.add_argument("--sync", action="store_true", help="freeze-inputs: sync Binance data first")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    if args.step == "freeze-config":
        step_freeze_config()
    elif args.step == "freeze-inputs":
        step_freeze_inputs(args.sync)
    elif args.step == "seed-live":
        step_seed_live()
    else:
        step_run()


if __name__ == "__main__":
    main()
