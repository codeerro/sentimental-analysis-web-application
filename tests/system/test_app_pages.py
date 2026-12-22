"""System tests: run the real Streamlit pages headlessly with Streamlit's AppTest."""
import pytest
from streamlit.testing.v1 import AppTest

TIMEOUT = 60


def run_page(path):
    at = AppTest.from_file(path, default_timeout=TIMEOUT)
    at.run()
    assert not at.exception, [e.value for e in at.exception]
    return at


def analyse(text, model="enhanced"):
    at = run_page("../../app.py")
    at.sidebar.selectbox[0].select(model).run()
    at.text_area[0].input(text).run()
    at.button[0].click().run()
    assert not at.exception, [e.value for e in at.exception]
    return at


@pytest.mark.req("NFR-07", "FR-08", "FR-01")
@pytest.mark.parametrize("model", ["enhanced", "legacy"])
def test_main_page_predicts_with_each_model(model):
    at = analyse("Absolutely love this coffee, will definitely buy again.", model)
    assert [m.label for m in at.metric] == ["Negative", "Neutral", "Positive"]
    assert at.subheader[-1].value == "Why this prediction?"


@pytest.mark.req("FR-01", "FR-03")
def test_enhanced_model_result_message():
    at = analyse("Terrible taste, never buying again. Not good.")
    assert at.error and "Negative sentiment" in at.error[0].value


@pytest.mark.req("FR-02")
@pytest.mark.parametrize("text, message", [("", "Please enter a review"), ("the and of", "no meaningful words")])
def test_invalid_input_shows_warning(text, message):
    at = run_page("../../app.py")
    if text:
        at.text_area[0].input(text).run()
    at.button[0].click().run()
    assert any(message in w.value for w in at.warning)


@pytest.mark.req("FR-05")
def test_mixed_review_shows_breakdown():
    at = analyse("Great taste but the packaging was terrible. Will not order again.")
    assert any("Mixed sentiment detected" in w.value for w in at.warning)
    assert len(at.dataframe) == 1


@pytest.mark.req("NFR-07", "FR-06")
def test_batch_page_loads():
    at = run_page("../../pages/1_Batch_Analysis.py")
    assert at.title[0].value == "Batch sentiment analysis"


@pytest.mark.req("NFR-07", "FR-09")
def test_performance_page_shows_improvement():
    at = run_page("../../pages/2_Model_Performance.py")
    labels = [m.label for m in at.metric]
    assert "Deployed model" in labels and "Macro F1" in labels
    macro = next(m for m in at.metric if m.label == "Macro F1")
    assert macro.delta.startswith("+")


@pytest.mark.req("NFR-07", "FR-11")
def test_monitoring_page_after_predictions(enhanced):
    from src.monitoring import PredictionLogger
    PredictionLogger(enabled=True).log_prediction("enhanced", "Lovely tea", enhanced.predict("Lovely tea"))
    at = run_page("../../pages/3_Monitoring.py")
    assert at.metric and at.metric[0].label == "Predictions"
    assert at.subheader[0].value == "Predicted label share"


def upload_batch(content):
    at = run_page("../../pages/1_Batch_Analysis.py")
    at.file_uploader[0].set_value(("reviews.csv", content, "text/csv")).run()
    assert not at.exception, [e.value for e in at.exception]
    return at


@pytest.mark.req("FR-06", "FR-07", "NFR-07")
def test_batch_page_full_flow(golden):
    at = upload_batch(golden.to_csv(index=False).encode("utf-8"))
    boxes = {box.label: box for box in at.selectbox}
    boxes["Review text column"].select("text")
    boxes["True label column (optional)"].select("label").run()
    at.button[0].click().run()
    assert not at.exception, [e.value for e in at.exception]
    metrics = {m.label: m.value for m in at.metric}
    assert metrics["Analysed"] == "30"
    assert float(metrics["Macro F1"]) >= 0.9
    assert at.subheader[0].value == "Evaluation against your labels"
    assert any(b.label == "Download results as CSV" for b in at.get("download_button"))


@pytest.mark.req("FR-06", "NFR-06")
def test_batch_page_rejects_bad_file():
    at = upload_batch(b"")
    assert at.error and "not a valid CSV" in at.error[0].value


@pytest.mark.req("FR-06", "NFR-06")
def test_batch_page_needs_text_column():
    at = upload_batch(b"id,score\n1,5\n2,3\n")
    assert at.error and "No text columns" in at.error[0].value


@pytest.mark.req("FR-01", "FR-04", "NFR-07")
def test_example_review_and_highlight():
    at = run_page("../../app.py")
    next(s for s in at.selectbox if s.label == "Try an example review").select("Mixed example").run()
    assert at.text_area[0].value.startswith("Great taste but")
    at.button[0].click().run()
    assert not at.exception
    assert any("word influence highlighted" in m.value for m in at.markdown)


@pytest.mark.req("FR-06", "NFR-07")
def test_batch_page_offers_sample_and_uncertain_download(golden):
    at = run_page("../../pages/1_Batch_Analysis.py")
    assert any("sample labelled CSV" in b.label for b in at.get("download_button"))
    at.file_uploader[0].set_value(("r.csv", golden.to_csv(index=False).encode(), "text/csv")).run()
    next(b for b in at.selectbox if b.label == "Review text column").select("text").run()
    at.button[0].click().run()
    assert any(b.label.startswith("Download uncertain reviews only") for b in at.get("download_button"))
