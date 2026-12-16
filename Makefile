PYTHON := .venv/Scripts/python.exe

.PHONY: sample full test

sample:
	$(PYTHON) -m src.run_pipeline --config config.yaml --mode sample

full:
	$(PYTHON) -m src.run_pipeline --config config.yaml --mode full

test:
	$(PYTHON) -m pytest -v
