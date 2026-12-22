"""Create a small labelled sample from the training notebook's held-out test set.

    python scripts/make_regression_sample.py path/to/data/test.csv

Commit tests/data/regression_sample.csv so the accuracy regression test also runs in CI.
"""
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
src = Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT / "data/test.csv"
test = pd.read_csv(src)
sample = test.groupby("label").sample(n=200, random_state=42)[["text", "label"]]
out = ROOT / "tests/data/regression_sample.csv"
sample.to_csv(out, index=False)
print(f"Saved {len(sample)} rows ({sample['label'].value_counts().to_dict()}) to {out.relative_to(ROOT)}")
