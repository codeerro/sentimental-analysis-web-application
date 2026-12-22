"""Integration tests: command-line interface functions."""
import json

import pandas as pd
import pytest

from src import cli

pytestmark = pytest.mark.req("FR-12")


def test_cli_predict(capsys):
    assert cli.main(["predict", "Terrible taste, never buying again. Not good."]) == 0
    out = json.loads(capsys.readouterr().out)
    assert out["label"] == "negative" and set(out["probabilities"]) == {"negative", "neutral", "positive"}


def test_cli_predict_with_legacy_model(capsys):
    assert cli.main(["predict", "Lovely tea", "--model", "legacy"]) == 0
    assert "label" in json.loads(capsys.readouterr().out)


@pytest.mark.req("FR-06", "FR-07")
def test_cli_batch(tmp_path, capsys, golden):
    src, dst = tmp_path / "in.csv", tmp_path / "out.csv"
    golden.to_csv(src, index=False)
    assert cli.main(["batch", str(src), "--column", "text", "--label-column", "label", "--output", str(dst)]) == 0
    assert len(pd.read_csv(dst)) == len(golden)
    assert "macro F1" in capsys.readouterr().out


def test_cli_verify_ok(capsys):
    assert cli.main(["verify"]) == 0
    assert "enhanced: OK" in capsys.readouterr().out


@pytest.mark.req("NFR-06")
def test_cli_reports_errors_with_exit_codes(tmp_path, capsys):
    assert cli.main(["predict", "   "]) == 2
    assert cli.main(["predict", "good", "--model", "nope"]) == 2
    assert cli.main(["batch", str(tmp_path / "missing.csv"), "--column", "text"]) == 2
    assert "Error" in capsys.readouterr().err


@pytest.mark.req("FR-11")
def test_cli_monitor(capsys):
    assert cli.main(["monitor"]) == 0
    assert "predictions" in json.loads(capsys.readouterr().out)
