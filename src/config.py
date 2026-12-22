"""Central settings for the app (single source of truth for paths and limits)."""
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
MODELS_DIR = ROOT / "models"
FIGURES_DIR = ROOT / "figures"
LOGS_DIR = Path(os.getenv("SENTIMENT_LOG_DIR", ROOT / "logs"))

REGISTRY_FILE = MODELS_DIR / "registry.json"
METRICS_FILE = MODELS_DIR / "metrics.json"
PREDICTION_LOG = LOGS_DIR / "predictions.jsonl"
SAMPLE_CSV = ROOT / "tests" / "data" / "golden_reviews.csv"   # labelled demo file

LABELS = ["negative", "neutral", "positive"]
UNCERTAIN_THRESHOLD = 0.5   # chosen from the confidence analysis in the training notebook
MAX_TEXT_CHARS = 5000
MAX_BATCH_ROWS = 10000
MAX_UPLOAD_MB = 10
MIN_SEGMENT_WORDS = 2       # shorter sentence fragments are not analysed on their own

# Monitoring can be switched off, e.g. in tests: SENTIMENT_LOGGING=0
LOGGING_ENABLED = os.getenv("SENTIMENT_LOGGING", "1") == "1"
