PYTHON ?= .venv/bin/python
PIP ?= .venv/bin/pip
export PYTHONPATH := src:$(PYTHONPATH)
export TOKENIZERS_PARALLELISM := false

.PHONY: install download-models download-papers urdu-doc ingest evaluate gate-sweep test test-offline lint app demo sample hardware

install:
	python3 -m venv .venv
	$(PIP) install -U pip
	$(PIP) install torch --index-url https://download.pytorch.org/whl/cpu
	$(PIP) install -r requirements.txt
	$(PIP) install -e .

download-models:
	$(PYTHON) scripts/download_models.py

download-papers:
	$(PYTHON) scripts/download_papers.py

urdu-doc:
	$(PYTHON) scripts/build_urdu_doc.py

sample:
	$(PYTHON) scripts/build_sample_pdf.py

ingest:
	$(PYTHON) -m mira.cli ingest data/papers/pdf --index data/indexes/benchmark

evaluate:
	$(PYTHON) -m mira.cli evaluate --index data/indexes/benchmark --gold data/qa/gold.json --pilot data/qa/pilot.json --profiles quality --out results

gate-sweep:
	$(PYTHON) scripts/gate_sweep.py

test:
	$(PYTHON) -m pytest -q

test-offline:
	$(PYTHON) -m pytest -q -m "not models"

lint:
	$(PYTHON) -m ruff check src tests scripts app

demo:
	$(PYTHON) -m mira.cli demo

app:
	$(PYTHON) -m streamlit run app/streamlit_app.py --server.port 8741 --server.address 127.0.0.1

hardware:
	$(PYTHON) -m mira.cli hardware
