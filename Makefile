# One-command pipeline. Every step reads frozen inputs, so reruns give the same numbers.
#   make test         unit tests (offline)
#   make lint         ruff lint + format check (needs requirements-dev.txt)
#   make data         cleaned + model-ready data (notebooks 02 and 04)
#   make news         download headlines (resumable) and freeze them
#   make sentiment    lexicon scores; `make sentiment-llm` adds the LLM scores (needs OPENROUTER_API_KEY)
#   make agent        agent experiments -> reports/results/agent/
#   make rule         rules-based strategy on the two models (needs make agent) -> reports/results/rule/
#   make forward      frozen agent on the data after the snapshot (frozen inputs)
#   make seed         offline clone: copy the frozen Oct-Nov 2026 data into data/live/ (skipped once synced)
#   make notebooks    execute every notebook in order
#   make all          data -> sentiment -> agent -> notebooks -> test
#   make docker-build the dashboard image (Replay mode, no secrets)
#   make docker-run   run it at http://127.0.0.1:7860 (builds first if needed)
#   make space        folder to upload to a Hugging Face Docker Space -> dist/space/ (uploads nothing)

PY ?= python
IMAGE ?= btc-dashboard
DOCKER_PORT ?= 7860   # not PORT: many shells already export PORT for other tools
NEWS_SOURCE ?= hn

.PHONY: test lint data news sentiment sentiment-llm tune agent rule llm figures forward seed notebooks all docker-build docker-run space

test:
	$(PY) -m pytest -q

lint:
	$(PY) -m ruff check .
	$(PY) -m ruff format --check .

data:
	$(PY) -m jupyter nbconvert --to notebook --execute --inplace notebooks/02_data_quality.ipynb
	$(PY) -m jupyter nbconvert --to notebook --execute --inplace notebooks/04_feature_engineering.ipynb

news:
	$(PY) -m src.data.news --source $(NEWS_SOURCE)

sentiment:
	$(PY) -m src.agents.news_sentiment --scorer lexicon

sentiment-llm:
	$(PY) -m src.agents.news_sentiment --scorer llm

tune:
	$(PY) scripts/run_agent_evaluation.py tune

rule:
	$(PY) scripts/run_rule_strategy.py

# The single LLM agent (docs/15) from its cached answers: no model is called.
llm:
	LLM_AGENT_PROMPT=v1 OPENROUTER_MODEL=studio/unsloth/Inkling-2-Mini-GGUF $(PY) scripts/run_llm_agent.py evaluate
	LLM_AGENT_PROMPT=v1 OPENROUTER_MODEL=anthropic/claude-haiku-5.5 $(PY) scripts/run_llm_agent.py evaluate
	$(PY) scripts/llm_final_pick_evidence.py dsr
	$(PY) scripts/llm_final_pick_evidence.py control
	$(PY) scripts/llm_final_pick_evidence.py forward

agent:
	$(PY) scripts/run_agent_evaluation.py all

forward:
	$(PY) scripts/run_forward_test.py run

seed:
	$(PY) scripts/run_forward_test.py seed-live

# Figures no notebook exports (agent pipeline, verdict, forward test, test wallets, news study).
figures:
	$(PY) scripts/make_final_figures.py

notebooks:
	for nb in notebooks/0*.ipynb; do $(PY) -m jupyter nbconvert --to notebook --execute --inplace "$$nb" || exit 1; done

all: data sentiment agent llm figures notebooks test

docker-build:
	docker build -t $(IMAGE) .

# Published on 127.0.0.1 only: the dashboard has no login.
docker-run: docker-build
	docker run --rm -p 127.0.0.1:$(DOCKER_PORT):7860 --name $(IMAGE) $(IMAGE)

# Committed files only (git archive), so .env or local data can never be uploaded; the Space card replaces
# README.md because Hugging Face reads the Space settings from its front matter.
space:
	rm -rf dist/space && mkdir -p dist/space
	git archive HEAD | tar -x -C dist/space
	cp deploy/huggingface/README.md dist/space/README.md
	@echo "Ready: dist/space/ (see HOW_TO_RUN.md section 12 to upload it)"
