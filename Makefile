PYTHON ?= python3.12
VENV ?= .venv
PY := $(VENV)/bin/python

.PHONY: setup train test lint format docker-up docker-down

setup:
	$(PYTHON) -m venv "$(VENV)"
	"$(PY)" -m pip install -r requirements.txt

train:
	"$(PY)" -m src.train

test:
	"$(PY)" -m pytest

lint:
	"$(PY)" -m ruff check .
	"$(PY)" -m ruff format --check .

format:
	"$(PY)" -m ruff format .

docker-up:
	mkdir -p mlruns/compose
	MLFLOW_UID=$$(id -u) MLFLOW_GID=$$(id -g) docker compose up -d --build --wait

docker-down:
	docker compose down
