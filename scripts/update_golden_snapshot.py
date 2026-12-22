"""Record the deployed model's outputs on the golden reviews.

Run only after an intentional model change (retraining); the regression tests then
compare future runs against this snapshot to catch unintended behaviour changes.
    python scripts/update_golden_snapshot.py
"""
import json
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from src.predictor import SentimentPredictor  # noqa: E402
from src.registry import create_model, load_registry  # noqa: E402

golden = pd.read_csv(ROOT / "tests/data/golden_reviews.csv")
preds = SentimentPredictor(create_model("enhanced")).predict_batch(golden["text"].tolist())
snapshot = {
    "model_sha256": load_registry()["models"]["enhanced"]["sha256"]["pipeline"],
    "predictions": [{"text": t, "prediction": p.prediction,
                     "probabilities": [p.prob_negative, p.prob_neutral, p.prob_positive]}
                    for t, p in zip(golden["text"], preds.itertuples(index=False))],
}
out = ROOT / "tests/data/golden_snapshot.json"
out.write_text(json.dumps(snapshot, indent=2) + "\n")
print(f"Saved {len(golden)} predictions to {out.relative_to(ROOT)}")
