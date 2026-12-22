# Sentiment Analysis App - Enhanced (CN7021 Group Project)

Enhanced version of the open-source
[nlp-sentiment-analysis-streamlit](https://github.com/rakshithpmr-ds/nlp-sentiment-analysis-streamlit)
app by Rakshith R. It classifies product reviews as **negative**, **neutral** or **positive**.

| | Original | Enhanced |
|---|---|---|
| Model (held-out test, macro F1) | 0.365 (neutral recall 0.0003) | **0.755** (TF-IDF + Linear SVM) |
| Training code | deleted from the repository | reproducible notebook in `training/` |
| Code structure | one 100-line script | layered modules in `src/`, 4 pages |
| Tests / CI | none | 100+ tests, 96% coverage, GitHub Actions |

## Features

- **Single review analysis** with class probabilities, an *Uncertain* flag, input validation and ready-made example reviews.
- **Explanations**: a chart of the words that pushed the prediction towards or away from the label, plus the review text with each word highlighted by its influence.
- **Sentence-level breakdown** with **mixed-sentiment detection** ("great taste but terrible packaging").
- **Batch CSV analysis** with a sample file to try, downloads of all results or only the uncertain ones, and **evaluation against your own labels** (text or 1-5 stars).
- **Model comparison**: switch between the enhanced and the original model.
- **Model performance page** built from `models/metrics.json`.
- **Model integrity checks**: SHA-256 checksums in `models/registry.json` are verified before any model is unpickled.
- **Privacy-preserving monitoring**: prediction metadata only (never the review text) and a monitoring page.
- **Command-line interface** for automation: `python -m src.cli --help`.

## Project structure

```
app.py                     single-review page (Streamlit entry point)
pages/                     batch analysis, model performance, monitoring pages
src/
  config.py                paths, labels and limits
  preprocessing.py         text cleaning shared by training and the app
  predictor.py             model wrappers (Strategy) and prediction service (Facade)
  registry.py              model registry, checksums and model factory
  explain.py               word-level explanations
  sentences.py             sentence-level and mixed-sentiment analysis
  batch.py, evaluation.py  CSV processing and evaluation against labels
  monitoring.py            privacy-preserving prediction log
  services.py              Streamlit caching helpers
  cli.py                   command-line interface
models/                    trained pipeline, original model (legacy/), registry.json, metrics.json
tests/                     unit, integration, system and regression tests
scripts/                   metrics and maintenance scripts
training/                  Colab training notebook
baseline/                  the original app.py, kept for before/after metrics
reports/                   generated reports (traceability, metrics, model comparison)
.github/                   CI workflow and Dependabot
```

## Run locally

Use **Python 3.12 or 3.13** (the pinned scikit-learn version has no installer for newer Python).

```bash
python -m venv venv
venv\Scripts\activate            # Windows  (macOS/Linux: source venv/bin/activate)
pip install -r requirements-dev.txt
streamlit run app.py
```

Or with Docker: `docker build -t sentiment-app . && docker run -p 8501:8501 sentiment-app`

## Tests

```bash
pytest                                                   # all tests
pytest tests/unit                                        # one level only
pytest --cov=src --cov=app --cov=pages --cov-report=html # with coverage (open htmlcov/index.html)
```

| Level | Folder | What it checks |
|---|---|---|
| Unit | `tests/unit` | each module in isolation, using a small model trained in the fixture |
| Integration | `tests/integration` | real trained models working with every module and the CLI |
| System | `tests/system` | the real Streamlit pages run headlessly (AppTest), CLI as a separate process, performance requirements |
| Regression | `tests/regression` | golden-review snapshot, original defects stay fixed, accuracy not below training results |

Every test is tagged with the requirement it verifies (`@pytest.mark.req("FR-01")`). Each run writes
`reports/traceability.md`, a requirements-to-tests matrix with pass/fail status.

Optional: `python scripts/make_regression_sample.py path/to/data/test.csv` creates a 600-review
sample from the notebook's held-out test set and enables the held-out accuracy regression test.

## Continuous integration

`.github/workflows/ci.yml` runs on every push and pull request:

1. **Lint** - flake8 (style, unused code, complexity limit 10).
2. **Test** - Python 3.12 and 3.13: model checksum verification, the full test suite, coverage must stay
   at or above 80%. JUnit results, coverage and the traceability matrix are uploaded as artefacts.
3. **Metrics** - `scripts/software_metrics.py` compares the original and enhanced code and models; the
   report appears in the job summary.
4. **Smoke test** - starts the Streamlit server headlessly, checks the health endpoint, and runs the CLI.

Dependabot opens weekly update pull requests, which must pass the same pipeline.

## Software metrics

```bash
pytest --cov=src --cov=app --cov=pages --cov-report=json --junitxml=reports/test-results.xml
python scripts/software_metrics.py
```

Writes `reports/software_metrics.md` / `.json` and charts in `reports/figures/`: complexity, maintainability,
documentation, lint issues, coverage, load time, latency, throughput, memory and model quality,
original vs enhanced.

## Command-line interface

```bash
python -m src.cli predict "Great taste but the packaging was terrible."
python -m src.cli batch reviews.csv --column text --label-column stars --output results.csv
python -m src.cli verify          # model checksum check (exit code 1 if a file was changed)
python -m src.cli monitor         # summary of logged predictions
```

## After retraining the model

1. Copy the new `sentiment_pipeline.joblib` and `metrics.json` into `models/`.
2. `python -m src.cli registry --update` - records the new checksums.
3. `python scripts/update_golden_snapshot.py` - records the new expected outputs.
4. Run `pytest` and commit. CI blocks merges if accuracy drops or tests fail.

## Data, licence and credits

- Original app: Rakshith R (no licence file in the original repository; used here for educational purposes with attribution).
- Dataset: Amazon Fine Food Reviews, J. McAuley and J. Leskovec, "From amateurs to connoisseurs:
  modeling the evolution of user expertise through online reviews", WWW 2013.
- The prediction log stores no review text, only metadata and a short one-way hash.