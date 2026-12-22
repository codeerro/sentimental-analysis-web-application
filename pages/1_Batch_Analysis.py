"""Batch analysis page: upload a CSV, classify every review, optionally evaluate against labels."""
import streamlit as st

from src import config
from src.batch import analyse, read_csv, text_columns
from src.services import get_logger, get_predictor, model_selector

INTRO = (f"Upload a CSV file (up to {config.MAX_UPLOAD_MB} MB and {config.MAX_BATCH_ROWS:,} rows) and choose the "
         "column that contains the review text. If the file also has true labels (negative/neutral/positive or "
         "1-5 stars), choose that column to measure accuracy.")


def load_file():
    """Return the uploaded file and its validated DataFrame, or (None, None)."""
    file = st.file_uploader("CSV file", type="csv")
    if file is None:
        return None, None
    try:
        return file, read_csv(file)
    except ValueError as err:
        st.error(str(err))
        return None, None


def choose_columns(df):
    """Let the user pick the review text column and an optional label column."""
    columns = text_columns(df)
    if not columns:
        st.error("No text columns found in this file.")
        return None, None
    column = st.selectbox("Review text column", columns)
    label = st.selectbox("True label column (optional)", ["None"] + [c for c in df.columns if c != column])
    return column, None if label == "None" else label


def run_analysis(model_key, df, column, label_column, run_key):
    """Run batch prediction, log it, and keep the result in session state."""
    try:
        with st.spinner("Analysing reviews..."):
            res = analyse(get_predictor(model_key), df, column, label_column)
    except ValueError as err:
        st.error(str(err))
        return
    get_logger().log_batch(model_key, res.texts, res.results, res.total_ms)
    st.session_state["batch"], st.session_state["batch_key"] = res, run_key


def show_summary(res):
    """Show counts per class, uncertainty and processing speed."""
    cols = st.columns(5)
    cols[0].metric("Analysed", len(res.results))
    for col, label in zip(cols[1:4], config.LABELS):
        col.metric(label.title(), int(res.summary[label]))
    cols[4].metric("Uncertain", int(res.results["uncertain"].sum()))
    st.caption(f"Processed in {res.total_ms:.0f} ms ({res.reviews_per_second:,.0f} reviews per second).")
    if res.skipped:
        st.info(f"{res.skipped} empty rows were skipped.")
    st.bar_chart(res.summary)


def show_evaluation(ev):
    """Show accuracy, macro F1, per-class scores and the confusion matrix."""
    st.subheader("Evaluation against your labels")
    c1, c2, c3 = st.columns(3)
    c1.metric("Accuracy", f"{ev['accuracy']:.3f}")
    c2.metric("Macro F1", f"{ev['macro_f1']:.3f}")
    c3.metric("Rows evaluated", ev["evaluated"])
    if ev["unlabelled"]:
        st.info(f"{ev['unlabelled']} rows had labels that could not be understood and were not scored.")
    left, right = st.columns(2)
    left.dataframe(ev["per_class"])
    right.dataframe(ev["confusion_matrix"])


def show_results(res):
    """Show the summary, optional evaluation, result table and download button."""
    show_summary(res)
    if res.evaluation:
        show_evaluation(res.evaluation)
    st.dataframe(res.results)
    left, right = st.columns(2)
    left.download_button("Download results as CSV", res.results.to_csv(index=False).encode("utf-8"),
                         file_name="sentiment_results.csv", mime="text/csv")
    uncertain = res.results[res.results["uncertain"]]
    right.download_button(f"Download uncertain reviews only ({len(uncertain)})",
                          uncertain.to_csv(index=False).encode("utf-8"),
                          file_name="uncertain_reviews.csv", mime="text/csv", disabled=uncertain.empty)


def main():
    """Build the batch analysis page."""
    st.set_page_config(page_title="Batch Analysis", layout="wide")
    model_key = model_selector()
    st.title("Batch sentiment analysis")
    st.write(INTRO)
    if config.SAMPLE_CSV.exists():
        st.download_button("Download a sample labelled CSV to try", config.SAMPLE_CSV.read_bytes(),
                           file_name="sample_reviews.csv", mime="text/csv")

    file, df = load_file()
    if df is None:
        return
    st.dataframe(df.head())
    column, label_column = choose_columns(df)
    if column is None:
        return

    run_key = (file.name, file.size, column, label_column, model_key)
    if st.button("Run analysis", type="primary"):
        run_analysis(model_key, df, column, label_column, run_key)
    # Show results only for the current file, columns and model
    if st.session_state.get("batch_key") == run_key:
        show_results(st.session_state["batch"])


main()
