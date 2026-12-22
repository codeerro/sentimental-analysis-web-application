"""Model registry: which models exist, where their files are, and integrity checks.

Each model file has a SHA-256 checksum in models/registry.json. Files are verified
before they are unpickled, because loading a tampered pickle can run arbitrary code.
"""
import copy
import hashlib
import json

from src import config
from src.predictor import EnhancedModel, LegacyModel

# Factory: registry "type" -> wrapper class (new model types only need a new entry here)
MODEL_TYPES = {"pipeline": EnhancedModel, "legacy": LegacyModel}

DEFAULT_REGISTRY = {
    "default": "enhanced",
    "models": {
        "enhanced": {"display_name": "Enhanced model (TF-IDF + Linear SVM)", "type": "pipeline",
                     "files": {"pipeline": "sentiment_pipeline.joblib"}},
        "legacy": {"display_name": "Original model", "type": "legacy",
                   "files": {"model": "legacy/best_sentiment_model.pkl",
                             "vectorizer": "legacy/tfidf_vectorizer.pkl"}},
    },
}


class ModelIntegrityError(RuntimeError):
    """Raised when a model file is missing or does not match its checksum."""


def sha256_file(path, chunk=1 << 20):
    """SHA-256 of a file, read in chunks."""
    digest = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(chunk), b""):
            digest.update(block)
    return digest.hexdigest()


def load_registry(path=config.REGISTRY_FILE):
    """Read models/registry.json."""
    return json.loads(path.read_text())


def write_registry(registry=None, path=config.REGISTRY_FILE, models_dir=config.MODELS_DIR):
    """Recompute checksums for every model file and save the registry."""
    registry = copy.deepcopy(registry or DEFAULT_REGISTRY)
    for entry in registry["models"].values():
        entry["sha256"] = {role: sha256_file(models_dir / rel) for role, rel in entry["files"].items()}
    path.write_text(json.dumps(registry, indent=2) + "\n")
    return registry


def verify_entry(entry, models_dir=config.MODELS_DIR):
    """Return a list of problems for one registry entry (empty list means OK)."""
    problems = []
    for role, rel in entry["files"].items():
        path = models_dir / rel
        if not path.exists():
            problems.append(f"{rel}: file missing")
        elif sha256_file(path) != entry.get("sha256", {}).get(role):
            problems.append(f"{rel}: checksum mismatch")
    return problems


def verify_all(registry=None, models_dir=config.MODELS_DIR):
    """Verify every model in the registry."""
    registry = registry or load_registry()
    return {key: verify_entry(entry, models_dir) for key, entry in registry["models"].items()}


def create_model(key, registry=None, models_dir=config.MODELS_DIR):
    """Verify the files of one model, then load it."""
    registry = registry or load_registry()
    if key not in registry["models"]:
        raise KeyError(f"Unknown model '{key}'. Available: {list(registry['models'])}")
    entry = registry["models"][key]
    problems = verify_entry(entry, models_dir)
    if problems:
        raise ModelIntegrityError(f"Model '{key}' failed integrity check: {'; '.join(problems)}")
    paths = {role: models_dir / rel for role, rel in entry["files"].items()}
    model = MODEL_TYPES[entry["type"]](**paths)
    model.key, model.name = key, entry["display_name"]
    return model
