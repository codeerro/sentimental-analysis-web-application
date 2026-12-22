"""Monitoring page: usage and model behaviour from the privacy-preserving prediction log."""
import streamlit as st

from src import config
from src.monitoring import summarise
from src.services import get_logger


def show_kpis(log):
    """Show prediction count, uncertain rate and latency percentiles."""
    stats = summarise(log)
    c = st.columns(4)
    c[0].metric("Predictions", f"{stats['predictions']:,}")
    c[1].metric("Uncertain rate", f"{stats['uncertain_rate']:.1%}")
    c[2].metric("Latency p50", f"{stats['latency_p50_ms']:.2f} ms")
    c[3].metric("Latency p95", f"{stats['latency_p95_ms']:.2f} ms")


def show_charts(view):
    """Show label share, confidence distribution and predictions over time."""
    left, right = st.columns(2)
    left.subheader("Predicted label share")
    left.bar_chart(view["label"].value_counts(normalize=True).reindex(config.LABELS, fill_value=0))
    right.subheader("Confidence distribution")
    right.bar_chart(view["confidence"].round(1).value_counts().sort_index())
    st.subheader("Predictions over time")
    st.line_chart(view.set_index("timestamp").groupby("label").resample("h").size().unstack(0).fillna(0))


def main():
    """Build the monitoring page."""
    st.set_page_config(page_title="Monitoring", layout="wide")
    st.title("Prediction monitoring")
    st.caption("Only metadata is logged (label, confidence, latency, text length, hash). Review text is never stored.")
    log = get_logger().load()
    if log.empty:
        st.info("No predictions logged yet. Analyse a review or a CSV file first.")
        return
    show_kpis(log)
    model = st.selectbox("Model", ["All"] + sorted(log["model"].unique()))
    view = log if model == "All" else log[log["model"] == model]
    show_charts(view)
    st.subheader("Recent predictions")
    st.dataframe(view.sort_values("timestamp", ascending=False).head(50), hide_index=True)


main()
