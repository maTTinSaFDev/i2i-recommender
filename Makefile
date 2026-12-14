PYTHON ?= .venv/bin/python
PIP := "$(PYTHON)" -m pip
DATA_DIR ?= data
RANKER ?= baseline
MODEL_PATH ?= artifacts/model.duckdb
OUTPUT ?= output/answer.csv
IMAGE ?= i2i-recommender
DOCKER_DATA_DIR = $(if $(filter /%,$(firstword $(DATA_DIR))),$(DATA_DIR),$(CURDIR)/$(DATA_DIR))

.PHONY: install test validate evaluate fit predict run docker-build docker-run clean

install:
	$(PIP) install -r requirements-dev.txt

test:
	"$(PYTHON)" -m pytest

validate:
	"$(PYTHON)" main.py validate --data-dir "$(DATA_DIR)"

evaluate:
	"$(PYTHON)" main.py evaluate --data-dir "$(DATA_DIR)" --ranker "$(RANKER)"

fit:
	"$(PYTHON)" main.py fit --data-dir "$(DATA_DIR)" --model-path "$(MODEL_PATH)" --ranker "$(RANKER)"

predict:
	"$(PYTHON)" main.py predict --data-dir "$(DATA_DIR)" --model-path "$(MODEL_PATH)" --output "$(OUTPUT)"

run:
	"$(PYTHON)" main.py run --data-dir "$(DATA_DIR)" --model-path "$(MODEL_PATH)" --output "$(OUTPUT)" --ranker "$(RANKER)"

docker-build:
	docker build -t "$(IMAGE)" .

docker-run:
	mkdir -p artifacts output
	docker run --rm -v "$(DOCKER_DATA_DIR):/app/data:ro" -v "$(CURDIR)/artifacts:/app/artifacts" -v "$(CURDIR)/output:/app/output" "$(IMAGE)" run --ranker "$(RANKER)"

clean:
	"$(PYTHON)" -c "from pathlib import Path; [Path(p).unlink(missing_ok=True) for p in ('artifacts/model.duckdb', 'artifacts/model.duckdb.wal', 'output/answer.csv')]"
