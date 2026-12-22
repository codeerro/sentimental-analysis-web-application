"""Unit tests: model registry, checksums and the model factory."""
import shutil

import pytest

from src import registry
from src.predictor import EnhancedModel, LegacyModel
from src.registry import ModelIntegrityError, create_model, sha256_file, verify_all, write_registry

pytestmark = pytest.mark.req("FR-10")


@pytest.fixture
def models_copy(tmp_path):
    """A private copy of the models folder that tests may modify."""
    dst = tmp_path / "models"
    shutil.copytree(registry.config.MODELS_DIR, dst, ignore=shutil.ignore_patterns("candidates", "distilbert"))
    return dst


def test_sha256_is_stable(tmp_path):
    f = tmp_path / "a.bin"
    f.write_bytes(b"abc")
    assert sha256_file(f) == "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad"


def test_shipped_registry_matches_model_files():
    assert verify_all() == {"enhanced": [], "legacy": []}


def test_factory_builds_the_right_wrapper():
    assert isinstance(create_model("enhanced"), EnhancedModel)
    legacy = create_model("legacy")
    assert isinstance(legacy, LegacyModel) and legacy.key == "legacy" and legacy.name == "Original model"


def test_unknown_model_key():
    with pytest.raises(KeyError, match="Unknown model"):
        create_model("does-not-exist")


@pytest.mark.req("NFR-06")
def test_tampered_model_is_refused(models_copy):
    reg = registry.load_registry()
    target = models_copy / "legacy" / "tfidf_vectorizer.pkl"
    target.write_bytes(target.read_bytes() + b"tampered")
    with pytest.raises(ModelIntegrityError, match="checksum mismatch"):
        create_model("legacy", registry=reg, models_dir=models_copy)


@pytest.mark.req("NFR-06")
def test_missing_model_file_is_reported(models_copy):
    (models_copy / "sentiment_pipeline.joblib").unlink()
    report = verify_all(registry.load_registry(), models_dir=models_copy)
    assert report["enhanced"] == ["sentiment_pipeline.joblib: file missing"] and report["legacy"] == []


def test_write_registry_recomputes_checksums(models_copy):
    path = models_copy / "registry.json"
    reg = write_registry(path=path, models_dir=models_copy)
    assert set(reg["models"]["legacy"]["sha256"]) == {"model", "vectorizer"}
    assert "sha256" not in registry.DEFAULT_REGISTRY["models"]["legacy"]  # default template untouched
