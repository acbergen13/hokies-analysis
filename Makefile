# Pipeline entry points. Run from the project root.
PY = .venv/bin/python

.PHONY: setup test pull check clean metrics gaps split luck issues model charts analysis all validate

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

split:            ## stage 4b: Sep-Oct vs Nov swings -> data/processed/season_split.parquet
	$(PY) -m src.split

luck:             ## stage 5 -> data/processed/luck.parquet, conversion.json
	$(PY) -m src.luck

issues:           ## ranked issue list -> data/processed/issues_virginia_tech_2026.csv
	$(PY) -m src.issues

model:            ## stage 6a: win model + SHAP -> data/processed/model_*.json, shap_*.csv
	$(PY) -m src.model

charts:           ## stage 6b: README charts -> reports/figures/*.png (+ .csv)
	$(PY) -m src.charts

analysis: clean metrics gaps split luck issues model charts   ## everything after the pull (no API calls)

all: pull analysis

validate:         ## one-off validation analyses cited in the README
	PYTHONPATH=. $(PY) validation/garbage_time_vs_cfbd.py
	PYTHONPATH=. $(PY) validation/opponent_adjustment_holdout.py
	PYTHONPATH=. $(PY) validation/vt_2026_split.py
