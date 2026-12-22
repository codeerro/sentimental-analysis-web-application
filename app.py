"""Sentiment Analysis App - single review page."""
import matplotlib.pyplot as plt
import streamlit as st

from src import config
from src.explain import explain, highlight
from src.registry import ModelIntegrityError
from src.sentences import analyse_segments
from src.services import get_logger, get_predictor, model_selector

SHOW = {"positive": st.success, "neutral": st.info, "negative": st.error}
LEGEND = ("**Positive**: happy, satisfied, favourable reviews.\n\n"
          "**Neutral**: mixed, or neither positive nor negative.\n\n"
          "**Negative**: unhappy, dissatisfied, unfavourable reviews.\n\n"
          f"**Uncertain**: top confidence below {config.UNCERTAIN_THRESHOLD:.0%}.")
EXAMPLES = {
    "Write your own review": "",
    "Positive example": "Absolutely love this coffee, rich flavour and great value. Will definitely buy again.",
    "Negative example": "Terrible taste, the package arrived broken and the food was stale. Not good.",
    "Neutral example": "It was okay, nothing special. Decent tea but a little weak for my liking.",
    "Mixed example": "Great taste but the packaging was terrible. Will not order again.",
}


def load_predictor(model_key):
    """Load the cached, checksum-verified predictor or stop with a clear error."""
    try:
        return get_predictor(model_key)
    except ModelIntegrityError as err:
        st.error(f"The model could not be loaded safely: {err}")
        st.stop()


def show_result(result):
    """Show the predicted label, uncertainty warning and class probabilities."""
    if result.uncertain:
        st.warning(f"Uncertain - best guess is {result.label} ({result.confidence:.1%} confidence).")
    else:
        SHOW[result.label](f"{result.label.title()} sentiment ({result.confidence:.1%} confidence)")
    st.subheader("Confidence scores")
    for col, label in zip(st.columns(3), config.LABELS):
        col.metric(label.title(), f"{result.probabilities[label]:.1%}")
        col.progress(result.probabilities[label])


def show_segments(predictor, review):
    """Show the sentence-level breakdown and flag mixed sentiment."""
    st.subheader("Sentence-level breakdown")
    segments = analyse_segments(predictor, review)
    if segments.segments.empty:
        st.caption(segments.summary)
        return
    (st.warning if segments.mixed else st.caption)(segments.summary)
    st.dataframe(segments.segments, hide_index=True)


def show_explanation(predictor, review, label):
    """Plot the words that pushed the prediction towards or away from the label."""
    st.subheader("Why this prediction?")
    words = explain(predictor.model, review, label)
    if words is None:
        st.info("Explanations are not available for this model.")
        return
    if words.empty:
        st.info("None of the words in this review are known to the model.")
        return
    words = words.iloc[::-1]
    fig, ax = plt.subplots(figsize=(6, 0.4 * len(words) + 1))
    ax.barh(words["word"], words["contribution"],
            color=["seagreen" if v > 0 else "indianred" for v in words["contribution"]])
    ax.axvline(0, color="grey", lw=0.8)
    ax.set_xlabel(f"Contribution towards '{label}'")
    st.pyplot(fig)
    plt.close(fig)
    st.caption("Green words support the predicted sentiment; red words count against it.")
    marked = highlight(predictor.model, review, label)
    if marked:
        st.markdown("**Your review with word influence highlighted**")
        st.markdown(marked, unsafe_allow_html=True)


def main():
    """Build the single-review page."""
    st.set_page_config(page_title="Sentiment Analysis App", layout="centered")
    model_key = model_selector()
    st.sidebar.markdown("---")
    st.sidebar.markdown(LEGEND)

    st.title("Sentiment Analysis App")
    predictor = load_predictor(model_key)
    st.caption(f"Model in use: {predictor.model.name}")
    choice = st.selectbox("Try an example review", list(EXAMPLES))
    review = st.text_area("Enter your review", value=EXAMPLES[choice], key=f"review_{choice}",
                          height=150, max_chars=config.MAX_TEXT_CHARS)
    if not st.button("Analyse sentiment", type="primary"):
        return

    try:
        result = predictor.predict(review)
    except ValueError as err:
        st.warning(str(err))
        return
    get_logger().log_prediction(model_key, review, result)
    show_result(result)
    show_segments(predictor, review)
    show_explanation(predictor, review, result.label)


main()
