"""Task 8: compare the original project with the enhanced one.

Measures code complexity and maintainability (radon), lint defects (flake8), test coverage,
runtime performance (load time, latency, throughput, memory) and model quality.
Writes reports/software_metrics.md, reports/software_metrics.json and charts in reports/figures/.

    python scripts/software_metrics.py
(run pytest with --cov-report=json first to include coverage figures)
"""
import ast
import json
import subprocess
import sys
import time
import tracemalloc
from pathlib import Path

import joblib
import matplotlib
import numpy as np
import pandas as pd
from radon.metrics import mi_visit
from radon.raw import analyze
from radon.visitors import ComplexityVisitor

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from src import config  # noqa: E402
from src.predictor import SentimentPredictor  # noqa: E402
from src.registry import create_model  # noqa: E402

REPORTS, FIGS = ROOT / "reports", ROOT / "reports" / "figures"
BASELINE_FILES = [ROOT / "baseline/app_original.py"]
ENHANCED_FILES = [ROOT / "app.py", *sorted((ROOT / "pages").glob("*.py")), *sorted((ROOT / "src").glob("*.py"))]
GOLDEN = pd.read_csv(ROOT / "tests/data/golden_reviews.csv")


# ---------- code metrics ----------

def code_metrics(files):
    sloc = lloc = comments = functions = classes = 0
    blocks, mi = [], []
    for f in files:
        code = f.read_text(encoding="utf-8")
        raw = analyze(code)
        sloc, lloc = sloc + raw.sloc, lloc + raw.lloc
        comments += raw.single_comments + raw.multi   # comment and docstring lines
        visitor = ComplexityVisitor.from_code(code)
        funcs = visitor.functions + [m for c in visitor.classes for m in c.methods]
        functions, classes = functions + len(funcs), classes + len(visitor.classes)
        blocks += [fn.complexity for fn in funcs]
        if visitor.complexity > 1 or not funcs:      # top-level script code counts as one block
            blocks.append(visitor.complexity)
        if raw.sloc:
            mi.append((mi_visit(code, multi=True), raw.sloc))
    mi_avg = sum(m * w for m, w in mi) / sum(w for _, w in mi)
    return {"files": len(files), "sloc": sloc, "lloc": lloc, "comment_lines": comments,
            "comment_ratio": round(comments / sloc, 3), "functions_methods": functions, "classes": classes,
            "avg_cyclomatic_complexity": round(float(np.mean(blocks)), 2),
            "max_cyclomatic_complexity": int(max(blocks)),
            "blocks_rank_A_pct": round(100 * float(np.mean([b <= 5 for b in blocks])), 1),
            "maintainability_index_avg": round(mi_avg, 1),
            "maintainability_index_min": round(min(m for m, _ in mi), 1)}


def documented_pct(files):
    """Share of modules, public classes and public functions that have a docstring (PEP 257)."""
    nodes = []
    for f in files:
        tree = ast.parse(f.read_text(encoding="utf-8"))
        nodes += [tree] + [n for n in ast.walk(tree)
                           if isinstance(n, (ast.FunctionDef, ast.ClassDef)) and not n.name.startswith("_")]
    return round(100 * sum(ast.get_docstring(n) is not None for n in nodes) / len(nodes), 1)


def lint_defects(files):
    out = subprocess.run([sys.executable, "-m", "flake8", "--isolated", "--max-line-length=120",
                          *map(str, files)], capture_output=True, text=True).stdout
    return len(out.strip().splitlines())


def test_metrics():
    tests = list((ROOT / "tests").rglob("test_*.py"))
    result = {"test_files": len(tests), "test_sloc": sum(analyze(t.read_text()).sloc for t in tests)}
    cov = ROOT / "coverage.json"
    if cov.exists():
        result["coverage_pct"] = round(json.loads(cov.read_text())["totals"]["percent_covered"], 1)
    junit = REPORTS / "test-results.xml"
    if junit.exists():
        import xml.etree.ElementTree as ET
        suite = ET.parse(junit).getroot()
        suite = suite if suite.tag == "testsuite" else suite[0]
        result.update({k: int(suite.get(k)) for k in ["tests", "failures", "errors", "skipped"]})
    return result


# ---------- runtime metrics ----------

def timed(fn, repeat):
    times = []
    for _ in range(repeat):
        start = time.perf_counter()
        fn()
        times.append((time.perf_counter() - start) * 1000)
    return times


def peak_memory_mb(fn):
    tracemalloc.start()
    fn()
    peak = tracemalloc.get_traced_memory()[1]
    tracemalloc.stop()
    return round(peak / 1e6, 1)


def runtime_metrics():
    texts = GOLDEN["text"].tolist()
    batch = (texts * 34)[:1000]
    legacy_dir = config.MODELS_DIR / "legacy"

    def original_click():
        # The original app.py reloads both pickles on every interaction (no caching)
        model = joblib.load(legacy_dir / "best_sentiment_model.pkl")
        vec = joblib.load(legacy_dir / "tfidf_vectorizer.pkl")
        model.predict_proba(vec.transform([texts[0]]))

    out = {}
    for key in ["legacy", "enhanced"]:
        load = timed(lambda: create_model(key), 3)
        predictor = SentimentPredictor(create_model(key))
        predictor.predict(texts[0])
        lat = [predictor.predict(t).latency_ms for t in texts * 4]
        thr = timed(lambda: predictor.predict_batch(batch), 3)
        out[key] = {"load_ms": round(float(np.median(load)), 1),
                    "load_peak_memory_mb": peak_memory_mb(lambda: create_model(key)),
                    "latency_p50_ms": round(float(np.percentile(lat, 50)), 2),
                    "latency_p95_ms": round(float(np.percentile(lat, 95)), 2),
                    "batch_1000_ms": round(float(np.median(thr)), 1),
                    "reviews_per_second": round(1000 / (np.median(thr) / 1000)),
                    "golden_accuracy": round(float((predictor.predict_batch(texts)["prediction"]
                                                    == GOLDEN["label"]).mean()), 3)}
    out["legacy"]["per_click_ms_original_app"] = round(float(np.median(timed(original_click, 5))), 1)
    out["enhanced"]["per_click_ms_cached"] = out["enhanced"]["latency_p50_ms"]
    return out


# ---------- model quality (from the training notebook) ----------

def model_quality():
    meta = json.loads(config.METRICS_FILE.read_text())
    cols = ["model", "accuracy", "macro_f1", "neutral_recall", "realworld_macro_f1", "ms_per_review", "size_mb"]
    df = pd.DataFrame(meta["results"])[cols].round(3)
    return meta["deployed_model"], df


# ---------- report ----------

def md_table(df):
    head = "| " + " | ".join(map(str, df.columns)) + " |\n|" + "---|" * len(df.columns)
    rows = ["| " + " | ".join(map(str, r)) + " |" for r in df.itertuples(index=False)]
    return "\n".join([head, *rows])


def compare(old, new, keys, better):
    rows = []
    for k in keys:
        o, n = old.get(k, "-"), new.get(k, "-")
        change = f"{(n - o) / o * 100:+.0f}%" if isinstance(o, (int, float)) and isinstance(n, (int, float)) and o \
            else "-"
        rows.append((k, o, n, change, better.get(k, "")))
    return pd.DataFrame(rows, columns=["Metric", "Original", "Enhanced", "Change", "Better is"])


def charts(code_old, code_new, run, quality, deployed):
    FIGS.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(1, 3, figsize=(15, 4))
    for a, key, title in zip(ax, ["avg_cyclomatic_complexity", "max_cyclomatic_complexity",
                                  "maintainability_index_avg"],
                             ["Average complexity per block", "Highest block complexity", "Maintainability index"]):
        a.bar(["Original", "Enhanced"], [code_old[key], code_new[key]], color=["indianred", "seagreen"])
        a.set_title(title)
    fig.tight_layout()
    fig.savefig(FIGS / "metrics_code_quality.png", dpi=150)

    fig, ax = plt.subplots(1, 2, figsize=(12, 4))
    ax[0].bar(["Original app\n(reload per click)", "Enhanced app\n(cached model)"],
              [run["legacy"]["per_click_ms_original_app"], run["enhanced"]["per_click_ms_cached"]],
              color=["indianred", "seagreen"])
    ax[0].set_ylabel("ms per prediction")
    ax[0].set_title("Time per user interaction")
    q = quality.set_index("model").loc[["Legacy_LR", deployed]]
    q[["accuracy", "macro_f1", "neutral_recall", "realworld_macro_f1"]].T.plot.bar(
        ax=ax[1], rot=0, color=["indianred", "seagreen"], ylim=(0, 1))
    ax[1].set_title("Model quality (held-out test sets)")
    ax[1].legend(["Original", f"Enhanced ({deployed})"])
    fig.tight_layout()
    fig.savefig(FIGS / "metrics_performance_quality.png", dpi=150)
    plt.close("all")


def main():
    code_old, code_new = code_metrics(BASELINE_FILES), code_metrics(ENHANCED_FILES)
    code_old["lint_issues"], code_new["lint_issues"] = lint_defects(BASELINE_FILES), lint_defects(ENHANCED_FILES)
    code_old["documented_pct"], code_new["documented_pct"] = documented_pct(BASELINE_FILES), documented_pct(
        ENHANCED_FILES)
    code_old["lint_issues_per_100_sloc"] = round(100 * code_old["lint_issues"] / code_old["sloc"], 2)
    code_new["lint_issues_per_100_sloc"] = round(100 * code_new["lint_issues"] / code_new["sloc"], 2)
    tests = test_metrics()
    run = runtime_metrics()
    deployed, quality = model_quality()

    better = {"avg_cyclomatic_complexity": "lower", "max_cyclomatic_complexity": "lower",
              "maintainability_index_avg": "higher", "maintainability_index_min": "higher",
              "comment_ratio": "higher", "documented_pct": "higher", "blocks_rank_A_pct": "higher",
              "lint_issues_per_100_sloc": "lower",
              "load_ms": "lower", "latency_p50_ms": "lower", "latency_p95_ms": "lower",
              "batch_1000_ms": "lower", "reviews_per_second": "higher", "golden_accuracy": "higher",
              "load_peak_memory_mb": "lower"}
    code_keys = ["files", "sloc", "functions_methods", "classes", "comment_ratio", "documented_pct",
                 "avg_cyclomatic_complexity", "max_cyclomatic_complexity", "blocks_rank_A_pct",
                 "maintainability_index_avg", "maintainability_index_min", "lint_issues", "lint_issues_per_100_sloc"]
    run_keys = ["load_ms", "load_peak_memory_mb", "latency_p50_ms", "latency_p95_ms", "batch_1000_ms",
                "reviews_per_second", "golden_accuracy"]
    code_df, run_df = compare(code_old, code_new, code_keys, better), compare(run["legacy"], run["enhanced"],
                                                                              run_keys, better)
    charts(code_old, code_new, run, quality, deployed)

    REPORTS.mkdir(exist_ok=True)
    result = {"code": {"original": code_old, "enhanced": code_new}, "tests": tests, "runtime": run,
              "model_quality": quality.to_dict(orient="records"), "deployed_model": deployed}
    (REPORTS / "software_metrics.json").write_text(json.dumps(result, indent=2, default=str))

    per_click_old = run["legacy"]["per_click_ms_original_app"]
    per_click_new = run["enhanced"]["per_click_ms_cached"]
    md = ["# Software metrics: original vs enhanced", "",
          f"Generated by `scripts/software_metrics.py` on {time.strftime('%Y-%m-%d %H:%M')} "
          f"(Python {sys.version.split()[0]}).", "",
          "## 1. Code complexity and maintainability (radon, flake8)", "",
          "Original = `baseline/app_original.py` (the repository before enhancement). Enhanced = `app.py`, "
          "`pages/` and `src/`. Top-level script code is counted as one block.", "", md_table(code_df), "",
          "## 2. Testing", "", md_table(pd.DataFrame([{"original_tests": 0, "original_coverage_pct": 0, **tests}])),
          "", "## 3. Runtime performance (CPU, this machine)", "", md_table(run_df), "",
          f"The original app reloads both model files on every button click: **{per_click_old} ms** per "
          f"interaction. The enhanced app caches the verified model, so a click costs **{per_click_new} ms**.",
          "", "## 4. Model quality (from the training notebook, models/metrics.json)", "",
          f"Deployed model: **{deployed}**. Test set: 9,000 balanced reviews; real-world set: 10,000 reviews "
          "with the natural class mix.", "", md_table(quality), "",
          "Charts: `reports/figures/metrics_code_quality.png`, `reports/figures/metrics_performance_quality.png`."]
    (REPORTS / "software_metrics.md").write_text("\n".join(md) + "\n")
    print("\n".join(md))


if __name__ == "__main__":
    main()
