"""Model performance page: results from the training notebook."""
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st

from src import config
from src.services import load_metrics

KEY_METRICS = [("accuracy", "Accuracy"), ("macro_f1", "Macro F1"), ("neutral_recall", "Neutral recall"),
               ("realworld_macro_f1", "Real-world macro F1")]
FIGURES = ["comparison_models.png", "confidence_distribution.png", "eda_class_distribution.png"]


def show_header(meta, deployed):
    """Show the deployed model, training size and training date."""
    c1, c2, c3 = st.columns(3)
    c1.metric("Deployed model", deployed)
    c2.metric("Training reviews", f"{meta['data']['train_size']:,}")
    c3.metric("Trained on", meta["created"])


def show_improvement(table, deployed):
    """Show key metrics of the deployed model with the change versus the original."""
    if "Legacy_LR" not in table.index:
        return
    st.subheader("Improvement over the original model")
    old, new = table.loc["Legacy_LR"], table.loc[deployed]
    for col, (key, name) in zip(st.columns(4), KEY_METRICS):
        col.metric(name, f"{new[key]:.3f}", f"{new[key] - old[key]:+.3f}")


def confusion_figure(cm):
    """Return a row-normalised confusion matrix figure with counts."""
    norm = cm / cm.sum(axis=1, keepdims=True)
    fig, ax = plt.subplots(figsize=(4.5, 4))
    ax.imshow(norm, cmap="Blues", vmin=0, vmax=1)
    for (i, j), value in np.ndenumerate(norm):
        ax.text(j, i, f"{value:.2f}\n({cm[i, j]})", ha="center", va="center",
                color="white" if value > 0.5 else "black", fontsize=9)
    ax.set_xticks(range(3), config.LABELS)
    ax.set_yticks(range(3), config.LABELS)
    ax.set_xlabel("Predicted")
    ax.set_ylabel("True")
    return fig


def show_confusion_matrix(res, deployed):
    """Let the user pick a model and show its confusion matrix."""
    st.subheader("Confusion matrix (balanced test set)")
    names = list(res.index)
    name = st.selectbox("Model", names, index=names.index(deployed))
    fig = confusion_figure(np.array(res.loc[name, "cm_test"]))
    st.pyplot(fig, width="content")
    plt.close(fig)


def show_figures():
    """Show charts saved by the training notebook, if present."""
    figures = [f for f in FIGURES if (config.FIGURES_DIR / f).exists()]
    if figures:
        st.subheader("Training notebook figures")
    for f in figures:
        st.image(str(config.FIGURES_DIR / f))


def main():
    """Build the model performance page."""
    st.set_page_config(page_title="Model Performance", layout="wide")
    st.title("Model performance")
    if not config.METRICS_FILE.exists():
        st.error("metrics.json not found. Run the training notebook first.")
        return

    meta = load_metrics()
    res = pd.DataFrame(meta["results"]).set_index("model")
    table, deployed = res.drop(columns="cm_test"), meta["deployed_model"]
    show_header(meta, deployed)
    show_improvement(table, deployed)
    st.subheader("All models")
    st.dataframe(table.round(3))
    st.bar_chart(table[["macro_f1", "realworld_macro_f1", "neutral_recall"]], stack=False)
    show_confusion_matrix(res, deployed)
    with st.expander("Training data and environment"):
        st.json({"dataset": meta.get("dataset"), **meta["data"], "versions": meta["versions"]})
    show_figures()


main()
