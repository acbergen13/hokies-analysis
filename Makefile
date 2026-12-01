# Pipeline entry points. Run from the project root.
PY = .venv/bin/python

.PHONY: setup test pull check clean metrics gaps all validate

setup:            ## create the env (conda, since system python lacks venv) and install deps
	conda create -y -p ./.venv python=3.12 pip
	$(PY) -m pip install -r requirements.txt

test:
	$(PY) -m pytest -q

pull:             ## fetch anything missing from CFBD (needs CFBD_API_KEY in .env)
	$(PY) -m src.pull

check:            ## stage 1 sanity checks on cached data, no API calls
	$(PY) -m src.pull --check

clean:            ## stage 2 -> data/interim/
	$(PY) -m src.clean

metrics:          ## stage 3 -> data/processed/team_metrics.parquet
	$(PY) -m src.metrics

gaps:             ## stage 4 -> data/processed/gaps*.{parquet,csv}
	$(PY) -m src.gaps

all: pull clean metrics gaps

validate:         ## one-off validation analyses cited in the README
	PYTHONPATH=. $(PY) validation/garbage_time_vs_cfbd.py
	PYTHONPATH=. $(PY) validation/opponent_adjustment_holdout.py
	PYTHONPATH=. $(PY) validation/vt_2026_split.py
