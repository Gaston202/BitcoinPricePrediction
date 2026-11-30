# How to Run the Project

Bitcoin price prediction plus a **hybrid multi-agent trader** (modelled on TradingAgents: an open-weights LLM reads
the daily news, explicit rules make every trade) that manages a $1,000 paper wallet on always up-to-date Binance data.
The LLM is optional: without an API key the news analyst uses a word-list scorer, and everything else works offline.
All commands are run from the project root folder `BitcoinPricePrediction`.

> Commands are shown for **Windows PowerShell**. Git Bash / macOS / Linux alternatives are noted under each step.

---

## 1. Requirements

- Python **3.12** (the exact version is in `.python-version`; numpy 2.5 needs 3.12 or newer)
- Git
- Internet access for installing packages, syncing new Binance data and the **Live** mode
  (everything else works offline on the stored data)

## 2. Get the code

```powershell
git clone https://github.com/Gaston202/BitcoinPricePrediction.git
cd BitcoinPricePrediction
```

Already have the folder? Open it in a terminal and update it:

```powershell
git checkout master
git pull
```

## 3. Create and activate a virtual environment

```powershell
py -3 -m venv .venv
.\.venv\Scripts\Activate.ps1
```

- If PowerShell blocks the script: `Set-ExecutionPolicy -Scope CurrentUser RemoteSigned`, then activate again.
- Git Bash: `source .venv/Scripts/activate` · macOS/Linux: `source .venv/bin/activate`
- **Tip:** OneDrive can corrupt a `.venv` while syncing. If pip ever breaks, delete `.venv` and recreate it,
  or keep the environment outside OneDrive (`py -3 -m venv C:\venvs\btc`).

## 4. Install the dependencies

```powershell
python -m pip install --upgrade pip
python -m pip install -r requirements-dev.txt
python -c "import pandas, sklearn, lightgbm, fastapi, uvicorn; print('Ready')"
```

There are two files. `requirements.txt` is what the dashboard needs at runtime, and nothing else (it is all
the hosted version installs). `requirements-dev.txt` adds the research, notebook, test and lint tools on top
of it: install that one to work on the project. To run the dashboard only, `requirements.txt` is enough.

- **macOS:** LightGBM needs the OpenMP runtime, which macOS does not ship. If the check above fails with
  `Library not loaded: @rpath/libomp.dylib`, install it once with [Homebrew](https://brew.sh): `brew install libomp`.
- **Contributing code?** Also install the pre-commit hook, so ruff lints and formats every commit the same way
  CI does: `pre-commit install`.

## 5. Prepare the data (first time only)

The raw Binance snapshot (2017-08 → 2026-09-30) is already in `data/raw/` - **no download needed** for it.
The notebooks build the cleaned and model-ready files:

```powershell
jupyter nbconvert --to notebook --execute --inplace notebooks/02_data_quality.ipynb
jupyter nbconvert --to notebook --execute --inplace notebooks/04_feature_engineering.ipynb
```

(Or open them with `jupyter notebook notebooks` and use **Run → Run All Cells**.)

## 6. Bring the data up to date with Binance

```powershell
python -m src.data.update                  # download every candle that closed since the last sync
python -m src.data.update --watch          # keep syncing every 5 minutes (Ctrl+C to stop)
python -m src.data.update --watch --every 60
python -m src.data.update --no-sentiment   # candles only (skip funding rate / Fear & Greed)
```

Each sync only downloads what is missing: new hourly candles go to `data/live/` and the combined, cleaned history to
`data/interim/btcusdt_{1h,4h,1D}_latest.parquet`. The frozen snapshot is never modified, so the notebooks stay
reproducible. **The dashboard does this automatically**, so this step is optional.

**No internet?** `make seed` (or `python scripts/run_forward_test.py seed-live`) copies the frozen forward-test data
(Oct–Nov 2026, committed in `data/external/forward/`) into `data/live/`, so Replay shows those months offline. It
does nothing once a real sync has run.

## 7. Run the admin dashboard and the agent team

```powershell
python -m dashboard
```

Your browser opens at **http://127.0.0.1:8000** (stop the server with `Ctrl+C`).

| Option | Command |
|---|---|
| Different port | `python -m dashboard --port 8080` |
| Don't open the browser | `python -m dashboard --no-browser` |
| Sync Binance data more often | `python -m dashboard --sync-every 60` |
| Offline (no background sync) | `python -m dashboard --no-sync` |
| Reachable from your network | `python -m dashboard --host 0.0.0.0` |
| Projector / presentation | open `http://127.0.0.1:8000/?size=large` (or press **Projector**); add `&theme=light` for a bright room |
| Open a tab directly | `http://127.0.0.1:8000/#trading` (`#overview` is the default) |

If Binance is unreachable the dashboard keeps running on the stored data: the header says so, and **Replay** works
offline. Only **Live** mode needs the network.

In the dashboard:

1. **Header** - the status pill shows the date of the newest data; its dot turns amber when an input is stale.
   Click it to see each input (prices, Fear & Greed, news: the news analyst abstains when its scores are stale),
   how many candles arrived since the snapshot, and **Sync now**. The two icons switch projector mode (larger text,
   higher contrast) and the light/dark theme; `?size=large` and `?theme=light` do the same from a bookmark.
2. **Process** (opens first) - the project's story in eight steps, one per notebook (01-08): what we did, the key
   numbers, the notebook's figures (served from `reports/figures`, click to open full size) and what we learned. A
   step rail on the side jumps between steps; the last step links to the Overview. The text lives in
   `dashboard/static/process.js`: update its numbers there when a notebook is rerun.
3. **Overview** - the final pick only, the single LLM agent (Inkling-2-Mini, hourly, `docs/15`): its verdict, its
   numbers and its significance tests, read from `reports/results/llm_agent/`, and a **replay** of its cached
   decisions over the test window, hour by hour: the wallet against buy-and-hold, every position change marked on
   the price chart, and the model's written reason for each. **▶ Replay from the start**, a speed, **Jump to end**.
   No model runs, so it works without a GPU.
4. **Multi-agent trading** - the earlier approach. First what it does right now (price, rating, BTC share and why),
   whether it met the business criterion on each candle size (read from `reports/results/agent/`, the same numbers
   as `docs/13`) and how it compares with buy-and-hold and the SMA200 rule; **Details** holds the full results, the
   forward test, its test-window wallet, replays on recent data, each analyst's view, the price history and the
   Fear & Greed index. Then **Trade it yourself**: choose **Replay** or **Live**, a candle size and a period, then press **▶ Start**:
   - **Replay** - the agents trade stored candles (1h / 4h / 1D) over a period: the new data since the snapshot,
     the last 30-365 days, or the unseen test window.
   - **Live** - the agents trade the real Bitcoin price right now on 1m / 5m / 15m / 1h / 4h candles. Local only:
     where `BTC_ALLOW_SYNC=0` (the Render demo) the Live button is disabled and says so on hover.

   Before you press Start, the chart already shows the stored price of the chosen candle size and period, and the
   stats show the starting wallet and the current Bitcoin price.

   **More settings** holds the speed, starting wallet, risk profile, debate and risk rounds, and which analysts
   take part. You see the wallet against buy-and-hold, the price with every buy/sell and the active stop-loss, and
   the decisions, newest first: open one to see its **full pipeline** (analysts → bull/bear debate → trader →
   risk team → portfolio manager). By default the list shows trades and rating changes; **Every candle** shows
   all. Below: the bull/bear balance, the wallet chart, and under Details the BTC share and the analysts' hit rates.

Models for the quant analyst are trained on first use (a few seconds) and cached in `models/`.
This is **paper trading only** - no real money, no real orders.

## 8. Use the agents from Python

```python
from src.agents.config import config_for
from src.agents.graph import TradingAgentsGraph, run_backtest
from src.agents.market_data import compute_indicators
from src.data.update import load_latest

ind = compute_indicators(load_latest("4h").dropna(subset=["close"]))
graph, steps = run_backtest(ind.loc["2026-01-01":], config_for("4h", risk_profile="conservative"), "4h")
print(graph.summary()["pnl_pct"], graph.last_state.plan.rationale)
```

## 9. Run the tests

```powershell
python -m pytest            # whole suite
python -m pytest -q tests/test_agents.py tests/test_update.py tests/test_dashboard.py   # agents, data sync, dashboard
python -m pytest -q tests/test_news.py tests/test_portfolio.py                          # news, LLM scorer, evaluation
python -m playwright install chromium   # once, for the browser tests below
python -m pytest -q -m browser          # the dashboard in headless Chromium: every tab renders, no console errors
```

Without Chromium the browser tests are skipped, not failed. CI runs them in their own job.

The tests never call Binance, Hacker News or OpenRouter (the network is faked), so they pass offline. GitHub runs
them on every push (`.github/workflows/tests.yml`). On macOS/Linux, `make test` does the same.

CI also runs the linter. To check locally before pushing (`make lint` on macOS/Linux):

```powershell
ruff check .            # lint
ruff format --check .   # formatting (drop --check to apply it)
```

## 10. Run all the notebooks (full analysis)

| # | Notebook | What it does |
|---|---|---|
| 01 | `01_data_collection.ipynb` | Data source, metadata, data dictionary |
| 02 | `02_data_quality.ipynb` | Gaps, cleaning policy, outliers, resampling |
| 03 | `03_eda.ipynb` | Returns, stationarity, autocorrelation, correlations, baselines |
| 04 | `04_feature_engineering.ipynb` | Features, labels, chronological split, selection, PCA |
| 05 | `05_modeling.ipynb` | Walk-forward protocol, targets, 9 models, calibration |
| 06 | `06_evaluation.ipynb` | Baselines, success criteria, calibration, stability |
| 07 | `07_modeling_iteration.ipynb` | Four iterations and the final model |
| 08 | `08_agent_evaluation.ipynb` | The final pick, the single LLM agent: design, results, where the return came from, robustness, what it decides on, final scoreboard |

Notebook 08 reads `reports/results/llm_agent/` and `reports/results/rule/` (step 10c) and, for the multi-agent
comparison, `reports/results/agent/` (step 10b).

```powershell
Get-ChildItem notebooks\0*.ipynb | ForEach-Object { jupyter nbconvert --to notebook --execute --inplace $_.FullName }
```

Git Bash: `for nb in notebooks/0*.ipynb; do jupyter nbconvert --to notebook --execute --inplace "$nb"; done`

### 10a. The slim prediction files that notebooks 05 and 06 read

The experiments save every out-of-sample prediction locally (`*_predictions.parquet`, about 36 MB, gitignored).
Two scripts cut them down to the committed files the notebooks read. Rerun them only after rerunning an
experiment:

| Script | Needs (local, from the experiment) | Writes (committed) | Read by |
|---|---|---|---|
| `python scripts/add_reversal_baseline.py` | `reports/results/multi_horizon/<h>_<target>_predictions.parquet` (`run_multi_horizon_experiment.py`) | `multi_horizon/predictions_slim.parquet` (selected models, with the hard predictions), plus the reversal-baseline columns of `*_wf.csv` / `*_ranking.csv` | `06_evaluation.ipynb` |
| `python scripts/slim_price_predictions.py` | `reports/results/price_targets/<h>_{high,low}_next_predictions.parquet` (`run_price_targets_experiment.py`) | `price_targets/predictions_slim.parquet` (1h/4h high/low point forecasts and 10/50/90% bands) | `05_modeling.ipynb` |

## 10b. News sentiment and the agent evaluation

The frozen inputs are committed (`data/external/`), so this step only reruns the experiments:

```powershell
python scripts/run_agent_evaluation.py all        # team selection, evaluation, ablation, sensitivity, deflated Sharpe (~6 min)
python scripts/run_agent_evaluation.py tune       # optional: the 48-point preset grid (~1.5 h)
python scripts/run_agent_evaluation.py backbone   # optional: exploratory trend-backbone idea, development period only
python scripts/run_forward_test.py run            # the frozen agent on the data after the snapshot (frozen inputs)
```

macOS/Linux: `make agent` / `make tune` / `make forward`. Results: `reports/results/agent/*.csv`.

The forward test's config and inputs are already frozen and committed. Freezing a new, longer window means running
`freeze-config` (clean tree) → commit → `freeze-inputs --sync` → commit → `run`, in that order; see
`scripts/run_forward_test.py` and `docs/13` §8.

**Scoring the news with the LLM (optional).** The LLM is `nvidia/nemotron-3-ultra-550b-a55b:free` (NVIDIA Nemotron 3 Ultra) on OpenRouter (free,
open weights).

1. Create a free account at openrouter.ai and an API key.
2. Copy `.env.example` to `.env` and paste the key: `OPENROUTER_API_KEY=sk-or-...` (`.env` is never committed).
3. Score every day once (the result is cached, so backtests never call the API):

```powershell
python -m src.agents.news_sentiment --scorer llm            # resumable: rerun after a daily-limit stop
python -m src.agents.news_sentiment --scorer llm --model <other-openrouter-model>   # optional
python scripts/run_agent_evaluation.py all                 # now also evaluates the hybrid_llm team
```

Re-downloading the headlines (optional, ~1 h): `python -m src.data.news --source hn` then
`python -m src.data.news --source hn --snapshot`, and `python -m src.agents.news_sentiment --scorer lexicon`.

## 10c. The rule strategy and the single LLM agent (the final pick)

The LLM's answers are cached in `data/external/llm_agent_responses*.jsonl`, so evaluating never calls a model:

```powershell
python scripts/run_rule_strategy.py                     # docs/14: trend + ML-model rules (~2 min)
$env:LLM_AGENT_PROMPT = "v1"
$env:OPENROUTER_MODEL = "studio/unsloth/Inkling-2-Mini-GGUF"; python scripts/run_llm_agent.py evaluate   # the final pick
$env:OPENROUTER_MODEL = "anthropic/claude-haiku-5.5";         python scripts/run_llm_agent.py evaluate   # the runner-up
```

macOS/Linux: `make rule` / `make llm`. Results: `reports/results/rule/` and `reports/results/llm_agent/`. Making new
decisions (`run_llm_agent.py run`) needs Unsloth Studio with Inkling-2-Mini on a local GPU, or an OpenRouter key and
quota for Haiku; see `docs/15` §9 and `.env.example`.

## 11. Optional: rebuild the frozen snapshot

```powershell
python -m src.data.collect               # rebuild the snapshot (skips if it exists)
python -m src.data.collect --force       # overwrite it
$env:BINANCE_USE_DATA_API = "1"; python -m src.data.collect   # if Binance answers HTTP 451
```

## 12. Deploy

### Deploy (Render)

The recommended way to put the dashboard online: Render's native Python runtime, free plan, no Docker.
Everything is described in `render.yaml` (a Render **Blueprint**) at the root of the repository:

| Setting | Value | Why |
|---|---|---|
| Runtime | Python, version from `.python-version` | the same as CI |
| Region | Frankfurt | Binance answers HTTP 451 to US regions, and **Live** mode reads Binance prices |
| Build | `pip install -r requirements.txt` | the runtime only: about a minute |
| Start | `uvicorn dashboard.app:app --host 0.0.0.0 --port $PORT` | Render chooses the port |
| Health check | `/api/data/status` | answers as soon as the server is up |
| Plan | free | 512 MB of memory, sleeps after 15 minutes without visitors |
| Auto-deploy | off | a push never changes the public site; deploy by hand |

What happens on Render:

- **Startup takes about 2 seconds** and needs no secret and no build step. The Oct–Nov 2026 data
  (`data/external/forward/`) is copied into `data/live/` in the background, from committed files.
- **Nothing important lives on Render's disk.** It is wiped at every restart and sleep; everything is rebuilt
  from the repository on the next start. Trading sessions live in memory and end with the instance.
- **A new session starts with the team selected for its candle size** (4h by default: rules + sentiment + news
  scored by the word list). None of the selected teams uses the quant analyst, so its model trains only when a
  visitor ticks it under **More settings** and starts a 1-hour session (about 10 seconds the first time).
  If LightGBM cannot load on the server (it needs the OpenMP runtime, `libgomp`), the app runs anyway and
  the session notes say "quant analyst off: LightGBM could not be loaded on this server".
- **Each visitor has their own trading session** (one per browser tab; a duplicated tab shares its original's):
  one visitor's **Start** or **Stop** never touches another's. At most `BTC_MAX_SESSIONS` (3) are kept; past
  that, a finished one is closed first, else the one polled least recently, and its tab says so.
- **Memory**: about 300 MB idle; three visitors replaying the longest period at once with the default teams
  peak at about 350 MB. Sessions prepare their data one at a time, so starts never stack up. The one costly
  case is the quant analyst's first training (a visitor ticks it on 1 hour): about 450 MB in a Linux container
  and about 510 MB on macOS, close to the 512 MB limit. The model is then cached until the next restart.

Do this only after you agree to make the dashboard public.

1. Push the branch you want online to GitHub (Render reads the repository from there).
2. Sign in at [dashboard.render.com](https://dashboard.render.com) (a GitHub account works; no card is needed for
   the free plan).
3. Click **New** (top right) → **Blueprint**.
4. **Connect a repository**: authorize Render on GitHub if asked, then pick `BitcoinPricePrediction`.
5. Choose the branch. Render reads `render.yaml` and shows one web service, `btc-agent-trader`, on the free
   plan in Frankfurt.
6. Click **Apply** (or **Deploy Blueprint**). The first build takes 2–3 minutes; follow it under **Events** and
   **Logs**.
7. Open the URL Render shows (`https://btc-agent-trader-….onrender.com`) and check both tabs: the Overview
   (the final pick and the multi-agent verdict) and a 4-hour Replay on **Multi-agent trading**.
8. To deploy a later commit: the service → **Manual Deploy** → **Deploy latest commit**.

Environment variables (all optional: the Blueprint sets the first two, and nothing is secret):

| Variable | Blueprint value | Effect |
|---|---|---|
| `BTC_SYNC` | `0` | `1` downloads new Binance candles in the background every `BTC_SYNC_EVERY` seconds. They are lost at the next restart. |
| `BTC_ALLOW_SYNC` | `0` | `1` shows **Sync now** to every visitor, so anyone could change the data everybody sees |
| `BTC_SYNC_EVERY` | not set (300) | seconds between background syncs when `BTC_SYNC=1` |
| `BTC_MAX_SESSIONS` | not set (3) | trading sessions kept at once, one per visitor; lower it if memory runs short |
| `PORT` | set by Render | never set it yourself |

**The 15-minute sleep.** A free service sleeps after 15 minutes without a request. The next visit wakes it,
which takes 30–60 seconds while Render restarts the instance, and the page then loads in a few seconds. Before a
demo:

- open the URL **2–3 minutes early** and leave the tab open, or
- keep it awake with a free ping: on [cron-job.org](https://cron-job.org), create a job that requests
  `https://<your-service>.onrender.com/api/data/status` **every 10 minutes**. The free plan includes 750 instance
  hours a month, enough to keep this one service awake all month; pause the job after the defense.

### Docker (optional)

The `Dockerfile` is kept for hosts that run containers; Render does not need it. The image serves the same
dashboard in Replay mode, installs only `requirements.txt`, runs as a non-root user (uid 1000) and has a health
check on `/api/data/status`.

```bash
make docker-run              # builds the image, then serves http://127.0.0.1:7860 (Ctrl+C to stop)
make docker-run DOCKER_PORT=8080   # another local port
```

| Setting | Default in the image | Change it with |
|---|---|---|
| Background Binance sync | off (`BTC_SYNC=0`) | `docker run -e BTC_SYNC=1 ...` (needs internet; Live mode always does) |
| **Sync now** button | hidden, and the API refuses it (`BTC_ALLOW_SYNC=0`): visitors can't change the shared data | `docker run -e BTC_ALLOW_SYNC=1 ...` |
| Port inside the container | `7860` (`PORT`) | `docker run -e PORT=8000 -p 127.0.0.1:8000:8000 ...` |
| Secrets | none: `.env` is excluded by `.dockerignore` and no variable is needed | — |

`make docker-run` publishes the port on `127.0.0.1` only, because the dashboard has no login.

### Hugging Face Docker Space (optional)

Do this only after you agree to make the dashboard public.

1. `make space`: copies the **committed** files (`git archive HEAD`, so `.env` and local data never go in) to
   `dist/space/`, with `deploy/huggingface/README.md` as the Space card (its front matter sets `sdk: docker`
   and `app_port: 7860`). Commit your changes first: uncommitted edits are not included.
2. On huggingface.co: **New Space** → SDK **Docker** → **Blank** → hardware **CPU basic** (free) →
   visibility **Private** for a first check.
3. Upload with the Hugging Face CLI, which stores the binary files (parquet, png, pdf) the way the Hub
   requires (plain `git push` of binaries is refused). No file in the project is over 10 MB.

   ```bash
   pip install -U huggingface_hub
   hf auth login                                          # a write token from huggingface.co/settings/tokens
   hf upload <user>/<space-name> dist/space . --repo-type space
   ```

4. The Space builds the image (a few minutes) and the first page load takes about 20 s. Check the
   **Overview** verdict and a Replay, then switch the Space to **Public** in its settings.

Known limits of the public demo: at most `BTC_MAX_SESSIONS` visitors (3) have a trading session at once (past
that, the least recently polled one is closed), and **Live** mode needs Binance, which may refuse requests from the Space's servers (HTTP 451). Replay
is unaffected.

## 13. Troubleshooting

| Problem | Fix |
|---|---|
| `python` is not recognized | Install Python with **Add to PATH**, or use `py -3` |
| pip crashes with `ImportError ... pip._internal` | The `.venv` is damaged (often by OneDrive): delete it and redo steps 3-4 |
| `No module named fastapi` / `lightgbm` / `pytest` | Activate `.venv`, then `python -m pip install -r requirements-dev.txt` |
| Header dot is red, "Last sync failed ..." | No internet / firewall / VPN blocks Binance; the agents keep working on stored data |
| Header says "Snapshot data · live sync off" (grey dot) | Not an error: the server runs with `--no-sync` or `BTC_SYNC=0` (as on Render) |
| Header says "Restart the server" / Overview sections empty | The code changed (`git pull`, branch switch, a new `.venv`) after `python -m dashboard` started: stop it with Ctrl+C and start it again |
| Sentiment analyst always abstains | Its data comes from the sync - press **Sync now** with internet access |
| `Address already in use` | Another program uses port 8000: `python -m dashboard --port 8080` |
| A notebook can't find `src` | Start Jupyter from the project root, not inside `notebooks/` |
| macOS: `Library not loaded: libomp.dylib` (LightGBM) | `brew install libomp`, or `export DYLD_LIBRARY_PATH=$PWD/.venv/lib/python3.12/site-packages/sklearn/.dylibs` |
| `OPENROUTER_API_KEY is not set` | Only needed for `--scorer llm`; see step 10b |
| LLM scoring stops with "daily limit" | The free tier's daily quota: rerun the next day, it resumes where it stopped |

Agent design: [`docs/11_rule_based_agents.md`](docs/11_rule_based_agents.md) · news sentiment: [`docs/12_news_sentiment.md`](docs/12_news_sentiment.md) · agent evaluation: [`docs/13_agent_evaluation.md`](docs/13_agent_evaluation.md).

---

# Tools Used

## Language & environment

| Tool | Used for |
|---|---|
| **Python 3.12** | The whole project: data pipeline, models, agents, web server |
| **venv** + **pip** + `requirements.txt` | Isolated environment with pinned versions |

## Data sources

| Tool | Used for |
|---|---|
| **Binance Spot REST API** (`/api/v3/klines`, `/api/v3/ticker/price`) | Hourly BTC/USDT candles 2017 → now, live candles (1m-4h) and the live price |
| **data-api.binance.vision** | Binance market-data mirror, fallback when the main API is blocked (HTTP 451) |
| **Binance USDT-M Futures API** (`/fapi/v1/fundingRate`, `globalLongShortAccountRatio`) | Funding-rate history and crowd long/short ratio for the sentiment analyst |
| **Alternative.me Fear & Greed API** | Daily crypto Fear & Greed index (sentiment analyst) |
| **Hacker News search API** (Algolia) | Daily Bitcoin headlines 2022 → now for the news analyst (`src/data/news.py`) |
| **GDELT DOC 2.0 API** | Alternative headline source (broader, but heavily rate-limited) |
| **OpenRouter** (`nvidia/nemotron-3-ultra-550b-a55b:free`) | Open-weights LLM that scores each day's headlines (optional, cached) |
| **python-binance** | Client used to build the original frozen snapshot (`src/data/collect.py`) |
| **requests** | HTTP calls for the incremental updater and live trading (`src/data/binance.py`) |

## Data handling & storage

| Tool | Used for |
|---|---|
| **pandas**, **NumPy** | Cleaning, gap filling, resampling 1h → 4h → 1D, indicators, features |
| **Apache Parquet** via **PyArrow** | Typed storage of raw / live / interim / processed data |
| **JSON** | Snapshot metadata, sync status, model choice, decision memory log |

## Statistics & machine learning

| Tool | Used for |
|---|---|
| **SciPy**, **statsmodels** | Distribution and stationarity tests (ADF/KPSS), autocorrelation (ACF/PACF, Ljung-Box) |
| **scikit-learn** | Baseline models, feature selection, PCA, Platt calibration, metrics |
| **LightGBM**, **XGBoost** | Gradient-boosted models; the selected 1h LightGBM is the quant analyst |
| **Optuna** | Hyperparameter search in the walk-forward experiments |
| **Block bootstrap** (own code, `src/evaluation/portfolio.py`) | Is the agent's Sharpe really above a baseline's? |
| **Granger causality, Spearman, event study** (statsmodels, SciPy) | Does news predict the next day's return? |
| **joblib** | Caching trained models (`models/`) |

## Agents

| Tool | Used for |
|---|---|
| **TradingAgents** (Tauric Research, reference design) | Agent roles, debate rounds, 5-tier rating, risk team, memory - re-implemented as rules |
| **LLM for text only** | Headlines → daily sentiment score; a word-list (lexicon) scorer is the offline fallback and the control |
| **Technical analysis rules** (EMA, SMA, MACD, RSI, stochastic, Bollinger, ATR, OBV, MFI) | The analysts' logic (`src/agents/analysts.py`) |
| **Python dataclasses / threading** | Agent messages (`src/agents/state.py`), background replay / live sessions and data sync |

## Visualization, notebooks & dashboard

| Tool | Used for |
|---|---|
| **Matplotlib** | Report figures in `reports/figures/` |
| **Jupyter**, **ipykernel**, **nbconvert**, **nbformat**, **Jinja2** | Notebooks, headless runs, styled tables |
| **FastAPI**, **Uvicorn**, **Pydantic** | Dashboard API, web server, request validation |
| **HTML / CSS / JavaScript** + **Chart.js** 4.4 (+ date-fns adapter) | Dashboard front end and real-time charts (vendored, works offline) |

## Testing & collaboration

| Tool | Used for |
|---|---|
| **pytest**, **httpx** | Automated tests, including the dashboard API with a faked exchange |
| **Git** + **GitHub** | Version control, team branches (`marouen`, `master`, ...) and pull requests |
| **CRISP-DM** | Project methodology |
| **Claude (AI assistant)** | Code review and bug fixes, the rule-based agent team, the data updater and the dashboard |
