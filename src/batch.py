"""Batch sentiment analysis for uploaded CSV files."""
import time
from dataclasses import dataclass, field

import pandas as pd

from src import config
from src.evaluation import evaluate_predictions


@dataclass
class BatchResult:
    """Output of a batch run: results, class counts, skipped rows, timing and evaluation."""
    results: pd.DataFrame
    summary: pd.Series
    skipped: int
    total_ms: float
    texts: list = field(repr=False, default_factory=list)
    evaluation: dict = None

    @property
    def reviews_per_second(self):
        """Batch throughput."""
        return len(self.results) / (self.total_ms / 1000) if self.total_ms else 0.0


def read_csv(file):
    """Read an uploaded CSV with size and format checks."""
    if file.size > config.MAX_UPLOAD_MB * 1024 * 1024:
        raise ValueError(f"File is larger than {config.MAX_UPLOAD_MB} MB.")
    try:
        df = pd.read_csv(file)
    except UnicodeDecodeError:
        file.seek(0)
        df = pd.read_csv(file, encoding="latin-1")
    except (pd.errors.EmptyDataError, pd.errors.ParserError):
        raise ValueError("The file is empty or is not a valid CSV.")
    if df.empty:
        raise ValueError("The file has no rows.")
    if len(df) > config.MAX_BATCH_ROWS:
        raise ValueError(f"The file has {len(df):,} rows; the limit is {config.MAX_BATCH_ROWS:,}.")
    return df


def text_columns(df):
    """Columns that contain text and can hold reviews."""
    return [c for c in df.columns if pd.api.types.is_string_dtype(df[c]) or df[c].dtype == object]


def analyse(predictor, df, column, label_column=None):
    """Predict every non-empty row; optionally score the predictions against a label column."""
    if column not in df.columns:
        raise ValueError(f"Column '{column}' not found.")
    texts = df[column].fillna("").astype(str).str.strip()
    valid = texts.ne("")
    if not valid.any():
        raise ValueError(f"Column '{column}' has no text to analyse.")

    data = df.loc[valid].reset_index(drop=True)
    batch_texts = texts[valid].str.slice(0, config.MAX_TEXT_CHARS).tolist()
    start = time.perf_counter()
    preds = predictor.predict_batch(batch_texts)
    total_ms = (time.perf_counter() - start) * 1000

    results = pd.concat([data, preds], axis=1)
    summary = results["prediction"].value_counts().reindex(config.LABELS, fill_value=0)
    evaluation = None
    if label_column:
        evaluation = evaluate_predictions(data[label_column], results["prediction"])
    return BatchResult(results, summary, int((~valid).sum()), total_ms, batch_texts, evaluation)
