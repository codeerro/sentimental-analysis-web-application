"""Unit tests: CSV reading and validation, batch analysis."""
import io

import pandas as pd
import pytest

from src import batch, config
from src.batch import analyse, read_csv, text_columns


class Upload(io.BytesIO):
    """Mimics Streamlit's UploadedFile (a file object with .size and .name)."""

    def __init__(self, data, name="reviews.csv"):
        super().__init__(data)
        self.size, self.name = len(data), name


def csv_upload(df):
    return Upload(df.to_csv(index=False).encode("utf-8"))


@pytest.mark.req("FR-06")
def test_read_valid_csv():
    df = read_csv(csv_upload(pd.DataFrame({"review": ["good", "bad"]})))
    assert df.shape == (2, 1)


@pytest.mark.req("FR-06", "NFR-06")
@pytest.mark.parametrize("data, message", [(b"", "empty or is not a valid"), (b"review\n", "no rows")])
def test_read_rejects_empty_files(data, message):
    with pytest.raises(ValueError, match=message):
        read_csv(Upload(data))


@pytest.mark.req("FR-06", "NFR-06")
def test_read_rejects_large_files(monkeypatch):
    monkeypatch.setattr(config, "MAX_UPLOAD_MB", 0)
    with pytest.raises(ValueError, match="larger than"):
        read_csv(csv_upload(pd.DataFrame({"review": ["good"]})))


@pytest.mark.req("FR-06", "NFR-06")
def test_read_rejects_too_many_rows(monkeypatch):
    monkeypatch.setattr(config, "MAX_BATCH_ROWS", 2)
    with pytest.raises(ValueError, match="limit is 2"):
        read_csv(csv_upload(pd.DataFrame({"review": ["a", "b", "c"]})))


@pytest.mark.req("FR-06")
def test_read_falls_back_to_latin1():
    df = read_csv(Upload("review\ncafé was great\n".encode("latin-1")))
    assert df["review"][0] == "café was great"


@pytest.mark.req("FR-06")
def test_text_columns_ignores_numbers():
    df = pd.DataFrame({"id": [1, 2], "review": ["a", "b"], "score": [1.0, 2.0]})
    assert text_columns(df) == ["review"]


@pytest.mark.req("FR-06")
def test_analyse_skips_empty_rows_and_summarises(tiny_predictor):
    df = pd.DataFrame({"id": [1, 2, 3, 4], "review": ["excellent love it", "", None, "terrible awful"]})
    res = analyse(tiny_predictor, df, "review")
    assert len(res.results) == 2 and res.skipped == 2
    assert list(res.results["id"]) == [1, 4]
    assert res.summary.sum() == 2 and list(res.summary.index) == config.LABELS
    assert res.total_ms > 0 and res.reviews_per_second > 0


@pytest.mark.req("FR-06", "NFR-06")
def test_analyse_rejects_missing_or_empty_column(tiny_predictor):
    df = pd.DataFrame({"review": ["", None]})
    with pytest.raises(ValueError, match="not found"):
        analyse(tiny_predictor, df, "text")
    with pytest.raises(ValueError, match="no text"):
        analyse(tiny_predictor, df, "review")


@pytest.mark.req("FR-06")
def test_long_texts_are_truncated(tiny_predictor, monkeypatch):
    monkeypatch.setattr(batch.config, "MAX_TEXT_CHARS", 10)
    res = analyse(tiny_predictor, pd.DataFrame({"review": ["excellent " * 50]}), "review")
    assert len(res.texts[0]) == 10


@pytest.mark.req("FR-07")
def test_analyse_with_label_column_adds_evaluation(tiny_predictor):
    df = pd.DataFrame({"review": ["excellent love it", "terrible awful taste"], "stars": [5, 1]})
    res = analyse(tiny_predictor, df, "review", label_column="stars")
    assert res.evaluation["evaluated"] == 2
    assert res.evaluation["accuracy"] == 1.0
