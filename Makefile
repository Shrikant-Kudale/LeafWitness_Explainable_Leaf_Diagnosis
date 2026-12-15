DATA ?= ../data
.PHONY: setup dev test train eval config
setup: ; pip install -r requirements-dev.txt && cd frontend && npm ci
dev: ; python dev.py
test: ; python -m pytest -q && cd frontend && npm test && npm run build
train: ; python pipelines/01_ingest/split.py $(DATA) models/split.json && python pipelines/03_knowledge/build.py && python pipelines/04_train/train.py $(DATA) models/split.json $(DATA)/mnv3.pth
eval: ; python pipelines/05_evaluate/export.py && python eval/baselines.py $(DATA) && python pipelines/05_evaluate/evaluate.py $(DATA) && python eval/benchmarks/retrieval.py && python pipelines/05_evaluate/plots.py && $(MAKE) config
config: ; python scripts/gen_frontend_config.py $(DATA)
