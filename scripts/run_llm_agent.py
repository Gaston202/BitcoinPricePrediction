"""Single LLM agent: leakage probe, decision runs, evaluation -> reports/results/llm_agent/.

    python scripts/run_llm_agent.py probe                          # 100 calls
    python scripts/run_llm_agent.py run --interval 1D --window development
    python scripts/run_llm_agent.py evaluate                       # uses cached decisions only

Every LLM answer is cached in data/external/llm_agent_responses.jsonl, so reruns cost nothing
and a stopped run resumes where it left off. Only free OpenRouter models are allowed.
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
import time
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.atomic import atomic_path  # noqa: E402
from src.llm_agent import agent as ag  # noqa: E402
from src.llm_agent.brief import PROMPT_VERSION  # noqa: E402
from src.llm_agent.evidence import forward_inputs  # noqa: E402
from src.llm_agent.inputs import AgentInputs  # noqa: E402
from src.llm_agent.llm import CachedLLM  # noqa: E402


def tag() -> str:
    from src.llm_agent.llm import env_model

    model = env_model()
    return f"{PROMPT_VERSION}-{model.split('/')[-1].split(':')[0]}"


def decisions_path(iv: str, win: str) -> Path:
    return ag.RESULTS_DIR / f"decisions_{tag()}_{iv}_{win}.csv"


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("step", choices=["probe", "run", "evaluate"])
    p.add_argument("--interval", choices=["1h", "4h", "1D"], default="1D")
    p.add_argument(
        "--window",
        choices=["development", "dev_2025h1", "dev_2025mj", "2022_bear", "test", "forward"],
        default="development",
    )
    p.add_argument("--max-calls", type=int, default=None, help="stop after this many new (uncached) LLM calls")
    a = p.parse_args()
    logging.basicConfig(level=logging.WARNING, format="%(asctime)s %(message)s")
    t0 = time.time()
    # The forward window needs the frozen post-snapshot data (src/llm_agent/evidence.py); the rest, the snapshot.
    ai = forward_inputs() if a.window == "forward" else AgentInputs()
    if a.step == "probe":
        llm = CachedLLM()
        pr = ag.probe(ai, llm)
        ag.save(pr, f"leakage_probe_{tag()}.csv")
        summary = ag.probe_summary(pr)
        summary["cost_usd"] = llm.cost
        with atomic_path(ag.RESULTS_DIR / f"leakage_probe_summary_{tag()}.json") as tmp:
            tmp.write_text(json.dumps(summary, indent=1))
        print(json.dumps(summary, indent=1))
    elif a.step == "run":
        from src.llm_agent.llm import QuotaExhausted

        llm = CachedLLM(max_calls=a.max_calls)
        try:
            dec = ag.run_window(ai, llm, a.interval, a.window)
        except QuotaExhausted:
            print(
                f"stopped after {llm.calls} new calls (cap or daily free quota); "
                "rerun tomorrow to resume from the cache"
            )
            return
        ag.save(dec, decisions_path(a.interval, a.window).name)
        print(dec["action"].value_counts().to_string(), f"\ninvalid: {(~dec['valid']).sum()}")
    else:
        found = {}
        for path in sorted(ag.RESULTS_DIR.glob(f"decisions_{tag()}_*.csv")):
            _, _, iv, win = path.stem.split("_", 3)
            if win == "forward":
                continue  # evaluated on the forward data by scripts/llm_final_pick_evidence.py
            d = pd.read_csv(path, index_col="timestamp", parse_dates=["timestamp"])
            found[(iv, win)] = d
        metrics, tests = ag.evaluate(ai, found)
        ag.save(metrics, f"metrics_{tag()}.csv")
        ag.save(tests, f"sharpe_tests_{tag()}.csv")
        cols = ["interval", "window", "strategy", "total_return", "sharpe", "max_drawdown", "trades"]
        print(metrics[[c for c in cols if c in metrics]].round(3).to_string(index=False))
    print(f"done in {(time.time() - t0) / 60:.1f} min")


if __name__ == "__main__":
    main()
