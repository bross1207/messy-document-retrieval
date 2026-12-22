# Retrieval over messy documents. Run `make` or `make help` to list the targets.
#
# Everything runs through uv (https://docs.astral.sh/uv/): `uv sync` makes the
# environment from pyproject.toml and uv.lock, and `uv run` runs inside it,
# creating or updating it first if needed. There is nothing to activate.
export VIRTUAL_ENV := $(CURDIR)/.venv
UV          := uv
PYTHON      := $(UV) run python
DOCQA       := $(PYTHON) -m docqa
CHAT_MODEL  ?= qwen3.8:27b
EMBED_MODEL ?= nomic-embed-text
JUDGE_MODEL ?= gemma4:12b
# A question for `make ask`:  make ask Q="How much oil does the gearbox hold?" AS=manager
Q           ?= What torque should the yaw brake caliper bolts be tightened to?
AS          ?= tech
# Which practice drill `make exercise` sets up: a number, a name, random, or next.
N           ?= next

.DEFAULT_GOAL := help
.PHONY: help uv setup models judge-model check ingest docs ask eval eval-retrieval eval-answers \
        eval-judged judge-check compare-modes fake test \
        exercise exercise-list exercise-hint exercise-check exercise-solution exercise-reset

help: ## list the targets
	@awk 'BEGIN {FS = ":.*## "} /^[a-z-]+:.*## / {printf "  make %-16s %s\n", $$1, $$2}' $(MAKEFILE_LIST)

# Turns a missing uv into a clear message instead of "command not found".
uv:
	@command -v $(UV) >/dev/null 2>&1 || { \
		echo "uv is not installed. Install it with:  brew install uv"; \
		echo "(or see https://docs.astral.sh/uv/getting-started/installation/)"; exit 1; }

setup: uv ## environment and dependencies (uv sync), and .env
	$(UV) sync
	@test -f .env || { cp .env.example .env; echo "Created .env from .env.example"; }
	@echo "Setup done. Next: make models, make check, make ingest"

models: ## ollama pull the answer model and the embedding model
	ollama pull $(CHAT_MODEL)
	ollama pull $(EMBED_MODEL)

judge-model: ## ollama pull the judge model (7.6 GB; only for judged evals)
	ollama pull $(JUDGE_MODEL)

check: uv ## server reachable, models present
	$(DOCQA) check

ingest: uv ## corpus/ -> index/docs.db
	$(DOCQA) ingest

docs: uv ## list what the index made of each document
	$(DOCQA) docs

ask: uv ## ask one question:  make ask Q="..." AS=manager
	$(DOCQA) ask "$(Q)" --user $(AS)

eval: uv ## retrieval eval, then answer eval
	$(DOCQA) eval all

eval-retrieval: uv ## did a document holding the answer come back?
	$(DOCQA) eval retrieval

eval-answers: uv ## facts, citations and abstaining
	$(DOCQA) eval answers

judge-check: uv ## how often the judge agrees with answers a person graded
	$(DOCQA) eval judge

eval-judged: uv ## answer eval, with the judge model grading each answer too
	$(DOCQA) eval answers --judge

compare-modes: uv ## retrieval eval as keyword, vector and hybrid
	@for mode in keyword vector hybrid; do \
		echo; echo "##### $$mode #####"; \
		$(DOCQA) eval retrieval --mode $$mode || true; \
	done

# The stand-in server matches words and understands nothing, so the eval is
# expected to miss its targets; the leading "-" keeps make from stopping on that.
fake: uv ## run the whole pipeline against the stand-in server (no models needed)
	$(DOCQA) --fake ingest
	$(DOCQA) --fake ask "What torque should the yaw brake caliper bolts be tightened to?"
	-$(DOCQA) --fake eval all
	-$(DOCQA) --fake eval judge --no-rated

test: uv ## offline tests
	$(PYTHON) -m unittest

# Practice drills: a scratch copy of the project with one fault planted in it.
# Run these from this folder, and do the work in exercise/work/.
exercise: uv ## set up a practice drill:  make exercise [N=3 | N=name | N=random]
	$(PYTHON) tools/exercise.py start $(N)

exercise-list: uv ## the drills and how you have done
	$(PYTHON) tools/exercise.py list

exercise-hint: uv ## the next hint for the current drill
	$(PYTHON) tools/exercise.py hint

exercise-check: uv ## did you fix the current drill?
	$(PYTHON) tools/exercise.py check

exercise-solution: uv ## the cause and the fix for the current drill
	$(PYTHON) tools/exercise.py solution

exercise-reset: uv ## remove the scratch copy
	$(PYTHON) tools/exercise.py reset
