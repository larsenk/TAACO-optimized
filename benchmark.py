#!/usr/bin/env python3
"""
Benchmark taaco_fast against the original TAACOnoGUI on all 5 gold datasets.

Measures:
  - Output parity (column count, value match)
  - Wall-clock timing for both engines
  - Scaling behavior (time vs rows)

Saves all results to disk for crash recovery.
"""
from __future__ import annotations

import csv
import json
import os
import sys
import tempfile
import time
from pathlib import Path

import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT / "packages" / "psyproxy-distributable" / "src"))

TAACO_BUNDLE = Path(
    "/Users/kl/Library/CloudStorage/Dropbox/Research/tools/psyproxy/taaco/TAACO-main"
)
DATASET_DIR = Path(
    "/Users/kl/Library/CloudStorage/Dropbox/Research/In progress/LitReview. PsyProxy"
    "/Eval All/claude_taaco_handoff_20260404_165821/datasets_prepared"
)
OUTPUT_DIR = Path("/tmp/taaco_scaling_benchmark")

# Dataset configs: (filename, text_col, id_col_or_None)
DATASETS = [
    ("01", "health_reviews__druglib__benefits_effectiveness.csv", "Text", None, 4120),
    ("02", "health_reviews__druglib__benefits_rating.csv", "Text", None, 4120),
    ("03", "fact_checking__liar__truth_ordinal.csv", "Text", None, 12836),
    ("04", "whole_disney_dataset__branch_hk_vs_california.csv", "Text", "ReviewID", 29026),
    ("05", "whole_disney_dataset__rating.csv", "Text", "ReviewID", 42656),
]

GOLD_BASELINES = {
    "01": {"rows": 4120, "vars": 168, "build_seconds": 144.51},
    "02": {"rows": 4120, "vars": 168, "build_seconds": 144.35},
    "03": {"rows": 12836, "vars": 168, "build_seconds": 162.33},
    "04": {"rows": 29026, "vars": 168, "build_seconds": 4049.77},
    "05": {"rows": 42656, "vars": 168, "build_seconds": 6998.63},
}

TAACO_OPTIONS = {
    "sourceKeyOverlap": False, "sourceLSA": False, "sourceLDA": False, "sourceWord2vec": False,
    "wordsAll": True, "wordsContent": True, "wordsFunction": True, "wordsNoun": True,
    "wordsPronoun": True, "wordsArgument": True, "wordsVerb": True, "wordsAdjective": True,
    "wordsAdverb": True, "overlapSentence": True, "overlapParagraph": True,
    "overlapAdjacent": True, "overlapAdjacent2": True, "otherTTR": True,
    "otherConnectives": True, "otherGivenness": True, "overlapLSA": True,
    "overlapLDA": True, "overlapWord2vec": True, "overlapSynonym": True,
    "overlapNgrams": True, "outputTagged": False, "outputDiagnostic": False,
}


def write_txt_files(df, text_col, id_col, out_dir):
    out_dir.mkdir(parents=True, exist_ok=True)
    for i, row in df.iterrows():
        rid = row[id_col] if id_col else f"row_{i:05d}"
        fname = f"{rid}.txt"
        (out_dir / fname).write_text(str(row[text_col]), encoding="utf-8")


def run_original(input_dir, output_csv, runtime_dir):
    import importlib.util
    spec = importlib.util.spec_from_file_location("TAACOnoGUI_orig", runtime_dir / "TAACOnoGUI.py")
    mod = importlib.util.module_from_spec(spec)
    orig_cwd = os.getcwd()
    os.chdir(runtime_dir)
    try:
        spec.loader.exec_module(mod)
        t0 = time.perf_counter()
        mod.runTAACO(str(input_dir), str(output_csv), dict(TAACO_OPTIONS), False, "")
        return time.perf_counter() - t0
    finally:
        os.chdir(orig_cwd)


def run_fast(input_dir, output_csv, runtime_dir):
    from psyproxy.taaco_port.taaco_fast import runTAACO
    orig_cwd = os.getcwd()
    os.chdir(runtime_dir)
    try:
        t0 = time.perf_counter()
        runTAACO(str(input_dir), str(output_csv), dict(TAACO_OPTIONS), False, "")
        return time.perf_counter() - t0
    finally:
        os.chdir(orig_cwd)


def compare_csvs(orig_csv, fast_csv):
    orig = pd.read_csv(orig_csv).sort_values("Filename").reset_index(drop=True)
    fast = pd.read_csv(fast_csv).sort_values("Filename").reset_index(drop=True)

    result = {
        "orig_shape": list(orig.shape),
        "fast_shape": list(fast.shape),
        "shape_match": orig.shape == fast.shape,
        "column_match": list(orig.columns) == list(fast.columns),
        "filename_match": list(orig["Filename"]) == list(fast["Filename"]),
        "mismatched_columns": [],
    }

    common_cols = sorted(set(orig.columns) & set(fast.columns) - {"Filename"})
    for col in common_cols:
        o = pd.to_numeric(orig[col].replace("null", np.nan), errors="coerce")
        f = pd.to_numeric(fast[col].replace("null", np.nan), errors="coerce")
        o_null = o.isna()
        f_null = f.isna()
        if (o_null != f_null).any():
            result["mismatched_columns"].append(col)
            continue
        both = ~o_null & ~f_null
        if both.sum() == 0:
            continue
        diff = (o[both] - f[both]).abs().max()
        if diff > 1e-10:
            result["mismatched_columns"].append(col)

    result["parity"] = len(result["mismatched_columns"]) == 0
    return result


def run_dataset(ds_id, csv_name, text_col, id_col, expected_rows, run_original_too=True):
    print(f"\n{'='*60}")
    print(f"Dataset {ds_id}: {csv_name} ({expected_rows} rows)")
    print(f"{'='*60}")

    ds_dir = OUTPUT_DIR / ds_id
    ds_dir.mkdir(parents=True, exist_ok=True)

    df = pd.read_csv(DATASET_DIR / csv_name)
    if id_col is None:
        df["_row_id"] = [f"row_{i:05d}" for i in range(len(df))]
        id_col_use = "_row_id"
    else:
        id_col_use = id_col

    print(f"  Loaded {len(df)} rows")

    input_dir = ds_dir / "inputs"
    if not input_dir.exists() or len(list(input_dir.glob("*.txt"))) != len(df):
        print("  Writing .txt files...")
        write_txt_files(df, text_col, id_col_use, input_dir)
    else:
        print("  Reusing existing .txt files")

    fast_csv = ds_dir / "fast_output.csv"
    orig_csv = ds_dir / "original_output.csv"
    result_json = ds_dir / "result.json"

    result = {"dataset": ds_id, "csv_name": csv_name, "input_rows": len(df)}

    # Run fast engine
    print("  Running taaco_fast...")
    fast_time = run_fast(input_dir, fast_csv, TAACO_BUNDLE)
    print(f"  Fast time: {fast_time:.2f}s")
    result["fast_seconds"] = fast_time

    fast_out = pd.read_csv(fast_csv)
    result["fast_output_rows"] = len(fast_out)
    result["fast_output_cols"] = len(fast_out.columns)
    result["fast_vars"] = len(fast_out.columns) - 1  # minus Filename

    # Run original (optional — skip large datasets to save time)
    if run_original_too:
        print("  Running original TAACOnoGUI...")
        orig_time = run_original(input_dir, orig_csv, TAACO_BUNDLE)
        print(f"  Original time: {orig_time:.2f}s")
        result["original_seconds"] = orig_time
        result["speedup"] = orig_time / fast_time if fast_time > 0 else 0

        print("  Comparing outputs...")
        comparison = compare_csvs(orig_csv, fast_csv)
        result["parity"] = comparison["parity"]
        result["mismatched_columns"] = comparison["mismatched_columns"]
        print(f"  Parity: {'PASS' if comparison['parity'] else 'FAIL'}")
        if comparison["mismatched_columns"]:
            print(f"  Mismatched: {comparison['mismatched_columns']}")
    else:
        result["original_seconds"] = None
        result["parity"] = None

    # Gold baseline comparison
    gold = GOLD_BASELINES[ds_id]
    result["gold_build_seconds"] = gold["build_seconds"]
    result["gold_vars"] = gold["vars"]
    result["vars_match"] = result["fast_vars"] == gold["vars"]

    # Save result
    with open(result_json, "w") as f:
        json.dump(result, f, indent=2)
    print(f"  Result saved to {result_json}")

    return result


def main():
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    # Run datasets 01-03 with original comparison (feasible timing)
    # Run datasets 04-05 with fast only (original takes 1-2 hours)
    results = []

    for ds_id, csv_name, text_col, id_col, expected_rows in DATASETS:
        run_orig = expected_rows <= 15000  # Only run original on smaller datasets
        result = run_dataset(ds_id, csv_name, text_col, id_col, expected_rows, run_original_too=run_orig)
        results.append(result)

        # Save intermediate summary
        summary_path = OUTPUT_DIR / "scaling_summary.json"
        with open(summary_path, "w") as f:
            json.dump(results, f, indent=2)

    # Print scaling analysis
    print(f"\n{'='*60}")
    print("SCALING ANALYSIS")
    print(f"{'='*60}")
    print(f"{'Dataset':<6} {'Rows':>7} {'Vars':>5} {'Fast(s)':>9} {'Gold(s)':>9} {'Ratio':>7} {'Parity':>7}")
    print("-" * 60)
    for r in results:
        ratio = r["fast_seconds"] / r["gold_build_seconds"] if r["gold_build_seconds"] > 0 else 0
        parity_str = "PASS" if r.get("parity") is True else ("FAIL" if r.get("parity") is False else "N/A")
        print(f"{r['dataset']:<6} {r['input_rows']:>7} {r['fast_vars']:>5} {r['fast_seconds']:>9.2f} {r['gold_build_seconds']:>9.2f} {ratio:>7.3f} {parity_str:>7}")

    # Scaling regression: fit log(time) = a + b*log(rows)
    rows = np.array([r["input_rows"] for r in results], dtype=float)
    times = np.array([r["fast_seconds"] for r in results], dtype=float)
    gold_times = np.array([r["gold_build_seconds"] for r in results], dtype=float)

    log_rows = np.log(rows)
    log_times = np.log(times)
    log_gold = np.log(gold_times)

    # Fast engine scaling
    coeffs = np.polyfit(log_rows, log_times, 1)
    print(f"\nFast engine: time ~ n^{coeffs[0]:.2f}")
    print(f"  (log-log slope = {coeffs[0]:.4f}, intercept = {coeffs[1]:.4f})")

    # Gold/original scaling
    coeffs_gold = np.polyfit(log_rows, log_gold, 1)
    print(f"Original engine: time ~ n^{coeffs_gold[0]:.2f}")
    print(f"  (log-log slope = {coeffs_gold[0]:.4f}, intercept = {coeffs_gold[1]:.4f})")

    # Per-row time
    print(f"\nPer-row timing:")
    for r in results:
        per_row = r["fast_seconds"] / r["input_rows"] * 1000
        gold_per_row = r["gold_build_seconds"] / r["input_rows"] * 1000
        print(f"  {r['dataset']}: fast={per_row:.2f}ms/row  gold={gold_per_row:.2f}ms/row")

    print(f"\nAll results saved to {OUTPUT_DIR}/")


if __name__ == "__main__":
    main()
