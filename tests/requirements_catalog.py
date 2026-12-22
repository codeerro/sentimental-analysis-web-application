"""Requirements under test. Each test declares the requirement(s) it verifies with
@pytest.mark.req("FR-01"); conftest.py turns the results into reports/traceability.md.
"""

REQUIREMENTS = {
    # Functional requirements
    "FR-01": "Classify a single review as negative, neutral or positive with class probabilities.",
    "FR-02": "Reject invalid input (empty, longer than 5,000 characters, no meaningful words) with a clear message.",
    "FR-03": "Flag predictions whose top confidence is below the threshold as Uncertain.",
    "FR-04": "Explain each prediction with the words that contributed most.",
    "FR-05": "Break a review into sentences/clauses and detect mixed sentiment.",
    "FR-06": "Analyse an uploaded CSV in batch, skip empty rows, validate the file, and export results.",
    "FR-07": "Evaluate batch predictions against an optional label column (text labels or 1-5 stars).",
    "FR-08": "Let users switch between the enhanced and the original model.",
    "FR-09": "Show model performance results produced by the training notebook.",
    "FR-10": "Verify SHA-256 checksums of model files before loading and refuse tampered files.",
    "FR-11": "Log prediction metadata and summarise it on a monitoring page.",
    "FR-12": "Provide a command-line interface for prediction, batch analysis, verification and monitoring.",
    # Non-functional requirements
    "NFR-01": "Performance: single-review prediction p95 latency under 50 ms on CPU (model already loaded).",
    "NFR-02": "Throughput: 1,000 reviews analysed in batch in under 5 seconds.",
    "NFR-03": "Accuracy: enhanced model is at least as accurate as recorded at training time and beats the original.",
    "NFR-04": "Consistency: training and serving apply identical text preprocessing.",
    "NFR-05": "Privacy: review text is never written to disk by the monitoring log.",
    "NFR-06": "Reliability: invalid files and model problems produce handled errors, not crashes.",
    "NFR-07": "Usability: every page loads without errors for both models.",
}
