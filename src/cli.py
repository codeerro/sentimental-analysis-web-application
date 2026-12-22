"""Command-line interface: the same services as the web app, for automation and CI.

Examples:
    python -m src.cli predict "Great tea but the box was damaged"
    python -m src.cli batch reviews.csv --column text --label-column label --output results.csv
    python -m src.cli verify
    python -m src.cli registry --update
    python -m src.cli monitor
"""
import argparse
import json
import sys

import pandas as pd

from src import config
from src.batch import analyse
from src.monitoring import PredictionLogger, summarise
from src.predictor import SentimentPredictor
from src.registry import ModelIntegrityError, create_model, verify_all, write_registry
from src.sentences import analyse_segments


def cmd_predict(args):
    """Classify one review and print JSON."""
    predictor = SentimentPredictor(create_model(args.model))
    result = predictor.predict(args.text)
    segments = analyse_segments(predictor, args.text)
    out = {"label": result.label, "confidence": round(result.confidence, 4), "uncertain": result.uncertain,
           "probabilities": {k: round(v, 4) for k, v in result.probabilities.items()},
           "mixed_sentiment": segments.mixed}
    print(json.dumps(out, indent=2))
    return 0


def cmd_batch(args):
    """Classify a CSV file and save the results."""
    df = pd.read_csv(args.input)
    res = analyse(SentimentPredictor(create_model(args.model)), df, args.column, args.label_column)
    res.results.to_csv(args.output, index=False)
    print(f"Analysed {len(res.results)} rows ({res.skipped} skipped) in {res.total_ms:.0f} ms -> {args.output}")
    print(res.summary.to_string())
    if res.evaluation:
        print(f"Accuracy {res.evaluation['accuracy']:.3f} | macro F1 {res.evaluation['macro_f1']:.3f}")
    return 0


def cmd_verify(args):
    """Check model checksums; exit code 1 if any file is missing or changed."""
    report = verify_all()
    for key, problems in report.items():
        print(f"{key}: {'OK' if not problems else '; '.join(problems)}")
    return 1 if any(report.values()) else 0


def cmd_registry(args):
    """Recompute model checksums after retraining."""
    if args.update:
        registry = write_registry()
        print(f"Updated checksums for {list(registry['models'])} in {config.REGISTRY_FILE.name}")
    return 0


def cmd_monitor(args):
    """Print a summary of the prediction log."""
    print(json.dumps(summarise(PredictionLogger().load()), indent=2, default=str))
    return 0


def build_parser():
    """Define the command-line arguments."""
    parser = argparse.ArgumentParser(prog="sentiment", description="Sentiment analysis command-line tool")
    sub = parser.add_subparsers(dest="command", required=True)

    p = sub.add_parser("predict", help="classify one review")
    p.add_argument("text")
    p.add_argument("--model", default="enhanced")
    p.set_defaults(func=cmd_predict)

    b = sub.add_parser("batch", help="classify a CSV file")
    b.add_argument("input")
    b.add_argument("--column", required=True)
    b.add_argument("--label-column")
    b.add_argument("--output", default="sentiment_results.csv")
    b.add_argument("--model", default="enhanced")
    b.set_defaults(func=cmd_batch)

    sub.add_parser("verify", help="check model checksums").set_defaults(func=cmd_verify)

    r = sub.add_parser("registry", help="manage the model registry")
    r.add_argument("--update", action="store_true", help="recompute checksums after retraining")
    r.set_defaults(func=cmd_registry)

    sub.add_parser("monitor", help="summarise logged predictions").set_defaults(func=cmd_monitor)
    return parser


def main(argv=None):
    """Entry point; returns a process exit code."""
    args = build_parser().parse_args(argv)
    try:
        return args.func(args)
    except ModelIntegrityError as err:
        print(f"Integrity error: {err}", file=sys.stderr)
        return 3
    except (ValueError, KeyError, FileNotFoundError) as err:
        print(f"Error: {err}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    sys.exit(main())
