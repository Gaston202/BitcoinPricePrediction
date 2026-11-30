"""Evidence for the final pick (docs/15 §10) -> reports/results/llm_agent/. No model is called here.

    python scripts/llm_final_pick_evidence.py dsr        # deflated Sharpe over every test-window trial
    python scripts/llm_final_pick_evidence.py control    # trend-rule control: tuned on development, run on test
    python scripts/llm_final_pick_evidence.py forward    # agent + control + rules on the forward window

`forward` needs the agent's forward decisions first, from the local model (Unsloth Studio, no paid API):
    LLM_AGENT_PROMPT=v1 OPENROUTER_MODEL=studio/unsloth/Inkling-2-Mini-GGUF \\
        python scripts/run_llm_agent.py run --interval 1h --window forward
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
FROZEN_PROMPT = "v1"  # the final pick's prompt; the brief reads it at import, so it is set before any import
if os.environ.setdefault("LLM_AGENT_PROMPT", FROZEN_PROMPT) != FROZEN_PROMPT:
    sys.exit(f"the final pick is frozen on prompt {FROZEN_PROMPT}; unset LLM_AGENT_PROMPT")

from src.atomic import atomic_path  # noqa: E402
from src.evaluation.agent_backtest import MarketData  # noqa: E402
from src.evaluation.portfolio import bar_returns  # noqa: E402
from src.llm_agent import agent as ag  # noqa: E402
from src.llm_agent import evidence as ev  # noqa: E402
from src.llm_agent.simulate import action_to_positions, simulate_positions  # noqa: E402

TAG = "v1-Inkling-2-Mini-GGUF"
COMPLETED_RUNS = {"anthropic/claude-haiku-5.5": "v1-claude-haiku-5.5", ev.FINAL_MODEL: TAG}
TUNING_FILE = "trend_control_tuning.csv"


def decisions(window: str) -> pd.DataFrame:
    path = ag.RESULTS_DIR / f"decisions_{TAG}_{ev.INTERVAL}_{window}.csv"
    if not path.exists():
        sys.exit(f"{path.name} is missing: run the agent on the {window} window first (see this script's help)")
    dec = pd.read_csv(path, index_col="timestamp")
    dec.index = pd.to_datetime(dec.index, utc=True)  # align with the market tables' UTC index
    return dec


def snapshot_data() -> MarketData:
    return MarketData.build(intervals=(ev.INTERVAL, "4h", "1D"), scorers=("llm",))


def run_dsr() -> None:
    from src.data.external import load_funding

    funding = load_funding()
    metrics = {m: pd.read_csv(ag.RESULTS_DIR / f"metrics_{tag}.csv") for m, tag in COMPLETED_RUNS.items()}
    ai = ev.AgentInputs()
    stopped = {m: ag.replay_cached(ai, m, iv) for m, iv in ev.STOPPED_EARLY.items()}
    trials = ev.test_window_trials(metrics, stopped, funding)
    dec = decisions("test")
    sim = simulate_positions(dec["close"], action_to_positions(dec["action"]), ev.INTERVAL, funding)
    result = ev.final_pick_dsr(bar_returns(sim["equity"]).to_numpy(), trials)
    result["stopped_early_hours"] = {m: len(d) for m, d in stopped.items()}
    ag.save(trials, "final_pick_trials.csv")
    with atomic_path(ag.RESULTS_DIR / "final_pick_deflated_sharpe.json") as tmp:
        tmp.write_text(json.dumps(result, indent=1))
    print(trials.round(3).to_string(index=False), "\n", json.dumps(result, indent=1))


def run_control() -> None:
    from src.data.external import load_funding

    data, funding = snapshot_data(), load_funding()
    grid = ev.tune_trend_control(data, funding)
    ag.save(grid, TUNING_FILE)
    band, hold = ev.chosen_control(grid)
    close, rivals = ev.rival_positions(data, *ev.test_bounds(), band, hold)
    agent = action_to_positions(decisions("test")["action"])
    metrics, tests = ev.compare(close, {"llm:long_short": agent, **rivals}, funding, "test", "llm:long_short")
    metrics["agrees_with_agent"] = [ev.agreement(agent, p) for p in [agent, agent, *rivals.values()]]
    ag.save(metrics, "trend_control_test_metrics.csv")
    ag.save(tests, "trend_control_test_sharpe_tests.csv")
    print(f"chosen on development: band {band}%, minimum hold {hold} h")
    print(metrics.round(3).to_string(index=False), "\n", tests.round(3).to_string(index=False))


def run_forward() -> None:
    """The rules on the forward window now; the agent joins once its forward decisions exist."""
    ai = ev.forward_inputs()
    band, hold = ev.chosen_control(pd.read_csv(ag.RESULTS_DIR / TUNING_FILE))
    close, rivals = ev.rival_positions(ai.data, *ag.forward_bounds(), band, hold)
    path = ag.RESULTS_DIR / f"decisions_{TAG}_{ev.INTERVAL}_forward.csv"
    if not path.exists():
        metrics, _ = ev.compare(close, rivals, ai.funding, "forward", None)
        ag.save(metrics, "trend_control_forward_metrics.csv")
        print(f"{path.name} not found: rules only\n", metrics.round(3).to_string(index=False))
        return
    dec = decisions("forward")
    agent = action_to_positions(dec["action"])
    metrics, tests = ev.compare(close, {"llm:long_short": agent, **rivals}, ai.funding, "forward", "llm:long_short")
    metrics["agrees_with_agent"] = [ev.agreement(agent, p) for p in [agent, agent, *rivals.values()]]
    metrics["invalid_answers"] = int((~dec["valid"]).sum())
    ag.save(metrics, f"forward_metrics_{TAG}.csv")
    ag.save(tests, f"forward_sharpe_tests_{TAG}.csv")
    print(metrics.round(3).to_string(index=False), "\n", tests.round(3).to_string(index=False))


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("step", choices=["dsr", "control", "forward"])
    {"dsr": run_dsr, "control": run_control, "forward": run_forward}[p.parse_args().step]()


if __name__ == "__main__":
    main()
