"""Privacy-preserving prediction logging and usage monitoring.

Only metadata is stored (label, confidence, latency, text length and a short hash).
The review text itself is never written to disk (data minimisation, UK GDPR).
"""
import hashlib
import json
import threading
from datetime import datetime, timezone

import pandas as pd

from src import config

_LOCK = threading.Lock()


def text_fingerprint(text):
    """Short one-way hash so repeated inputs can be counted without storing them."""
    return hashlib.sha256(text.encode("utf-8")).hexdigest()[:12]


class PredictionLogger:
    """Appends prediction metadata to a JSON-lines file."""
    def __init__(self, path=config.PREDICTION_LOG, enabled=config.LOGGING_ENABLED):
        self.path = path
        self.enabled = enabled

    def _record(self, model_key, source, text, label, confidence, uncertain, latency_ms):
        return {"timestamp": datetime.now(timezone.utc).isoformat(timespec="seconds"),
                "model": model_key, "source": source, "label": label,
                "confidence": round(float(confidence), 4), "uncertain": bool(uncertain),
                "latency_ms": round(float(latency_ms), 3), "text_length": len(text),
                "text_hash": text_fingerprint(text)}

    def _write(self, records):
        if not self.enabled or not records:
            return
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with _LOCK, open(self.path, "a", encoding="utf-8") as f:
            f.writelines(json.dumps(r) + "\n" for r in records)

    def log_prediction(self, model_key, text, result, source="single"):
        """Log one single-review prediction."""
        self._write([self._record(model_key, source, text, result.label, result.confidence,
                                  result.uncertain, result.latency_ms)])

    def log_batch(self, model_key, texts, predictions, total_ms):
        """Log every row of a batch run in one write."""
        per_row = total_ms / max(len(texts), 1)
        self._write([self._record(model_key, "batch", t, row.prediction, row.confidence, row.uncertain, per_row)
                     for t, row in zip(texts, predictions.itertuples(index=False))])

    def load(self):
        """Return the log as a DataFrame (empty if nothing logged yet)."""
        if not self.path.exists():
            return pd.DataFrame()
        df = pd.read_json(self.path, lines=True)
        if not df.empty:
            df["timestamp"] = pd.to_datetime(df["timestamp"])
        return df


def summarise(df):
    """Key monitoring indicators for the Monitoring page and CLI."""
    if df.empty:
        return {"predictions": 0}
    share = df["label"].value_counts(normalize=True).reindex(config.LABELS, fill_value=0)
    return {"predictions": int(len(df)),
            "uncertain_rate": float(df["uncertain"].mean()),
            "mean_confidence": float(df["confidence"].mean()),
            "latency_p50_ms": float(df["latency_ms"].quantile(0.5)),
            "latency_p95_ms": float(df["latency_ms"].quantile(0.95)),
            "label_share": share.round(4).to_dict(),
            "by_model": df["model"].value_counts().to_dict()}
