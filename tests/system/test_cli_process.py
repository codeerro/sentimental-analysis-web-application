"""System tests: the CLI run as a separate operating-system process, as a user or CI job would."""
import json
import subprocess
import sys
from pathlib import Path

import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[2]


def run(*args):
    return subprocess.run([sys.executable, "-m", "src.cli", *args], cwd=ROOT, capture_output=True,
                          text=True, timeout=120)


@pytest.mark.req("FR-12", "FR-01")
def test_predict_process():
    proc = run("predict", "Not bad, but a bit too expensive for the size.")
    assert proc.returncode == 0, proc.stderr
    assert json.loads(proc.stdout)["label"] == "neutral"


@pytest.mark.req("FR-12", "FR-06")
def test_batch_process_round_trip(tmp_path):
    src = tmp_path / "reviews.csv"
    pd.DataFrame({"review": ["Lovely tea", "", "Awful, stale and broken"]}).to_csv(src, index=False)
    proc = run("batch", str(src), "--column", "review", "--output", str(tmp_path / "out.csv"))
    assert proc.returncode == 0, proc.stderr
    out = pd.read_csv(tmp_path / "out.csv")
    assert list(out["prediction"]) == ["positive", "negative"]


@pytest.mark.req("FR-12", "FR-10")
def test_verify_process():
    proc = run("verify")
    assert proc.returncode == 0 and proc.stdout.count("OK") == 2
