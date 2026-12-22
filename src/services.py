"""Shared Streamlit helpers: cached model loading, model selection and logging."""
import json

import streamlit as st

from src import config
from src.monitoring import PredictionLogger
from src.predictor import SentimentPredictor
from src.registry import create_model, load_registry


@st.cache_resource(show_spinner="Verifying and loading model...")
def get_predictor(model_key):
    # Loaded once per model (after checksum verification) and shared across reruns and users
    """Return the verified, cached predictor for a model key."""
    return SentimentPredictor(create_model(model_key))


@st.cache_resource
def get_logger():
    """Return the shared prediction logger."""
    return PredictionLogger()


@st.cache_data
def load_metrics():
    """Read the training results (cached)."""
    return json.loads(config.METRICS_FILE.read_text())


def model_selector():
    """Sidebar control to choose a model from the registry."""
    registry = load_registry()
    keys = list(registry["models"])
    return st.sidebar.selectbox("Model", keys, index=keys.index(registry["default"]),
                                format_func=lambda k: registry["models"][k]["display_name"],
                                help="Compare the enhanced model with the original one.")
