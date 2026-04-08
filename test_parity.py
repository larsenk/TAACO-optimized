#!/usr/bin/env python3
"""
Parity test: compare taaco_fast.py output against original TAACOnoGUI.py
on a small subset of dataset 01.

Usage:
    python scripts/test_taaco_parity.py [--n-rows 20]
"""
from __future__ import annotations

import argparse
import os
import shutil
import sys
import tempfile
import time
from pathlib import Path

import pandas as pd

# Paths
REPO_ROOT = Path(__file__).resolve().parent.parent
TAACO_BUNDLE = Path(
    "/Users/kl/Library/CloudStorage/Dropbox/Research/tools/psyproxy/taaco/TAACO-main"
)
DATASET_DIR = Path(
    "/Users/kl/Library/CloudStorage/Dropbox/Research/In progress/LitReview. PsyProxy"
    "/Eval All/claude_taaco_handoff_20260404_165821/datasets_prepared"
)
DATASET_CSV = DATASET_DIR / "health_reviews__druglib__benefits_effectiveness.csv"

# Add package to path
sys.path.insert(0, str(REPO_ROOT / "packages" / "psyproxy-distributable" / "src"))

from psyproxy.taaco_port.taaco_fast import runTAACO as runTAACO_fast, run_taaco_in_memory


def write_txt_files(df: pd.DataFrame, text_col: str, id_col: str, out_dir: Path) -> list[str]:
    """Write individual .txt files for each row (same as prepare_txt_inputs_from_frame)."""
    out_dir.mkdir(parents=True, exist_ok=True)
    filenames = []
    for i, row in df.iterrows():
        fname = f"{row[id_col]}.txt"
        (out_dir / fname).write_text(str(row[text_col]), encoding="utf-8")
        filenames.append(fname)
    return filenames


def run_original_taaco(input_dir: Path, output_csv: Path, runtime_dir: Path) -> float:
    """Run the original TAACOnoGUI.runTAACO and return elapsed time."""
    import importlib.util

    spec = importlib.util.spec_from_file_location("TAACOnoGUI_orig", runtime_dir / "TAACOnoGUI.py")
    mod = importlib.util.module_from_spec(spec)

    original_cwd = os.getcwd()
    os.chdir(runtime_dir)
    try:
        spec.loader.exec_module(mod)

        options = {
            "sourceKeyOverlap": False, "sourceLSA": False, "sourceLDA": False, "sourceWord2vec": False,
            "wordsAll": True, "wordsContent": True, "wordsFunction": True, "wordsNoun": True,
            "wordsPronoun": True, "wordsArgument": True, "wordsVerb": True, "wordsAdjective": True,
            "wordsAdverb": True, "overlapSentence": True, "overlapParagraph": True,
            "overlapAdjacent": True, "overlapAdjacent2": True, "otherTTR": True,
            "otherConnectives": True, "otherGivenness": True, "overlapLSA": True,
            "overlapLDA": True, "overlapWord2vec": True, "overlapSynonym": True,
            "overlapNgrams": True, "outputTagged": False, "outputDiagnostic": False,
        }

        t0 = time.perf_counter()
        mod.runTAACO(str(input_dir), str(output_csv), options, False, "")
        elapsed = time.perf_counter() - t0
    finally:
        os.chdir(original_cwd)

    return elapsed


def run_fast_taaco(input_dir: Path, output_csv: Path, runtime_dir: Path) -> float:
    """Run taaco_fast.runTAACO and return elapsed time."""
    options = {
        "sourceKeyOverlap": False, "sourceLSA": False, "sourceLDA": False, "sourceWord2vec": False,
        "wordsAll": True, "wordsContent": True, "wordsFunction": True, "wordsNoun": True,
        "wordsPronoun": True, "wordsArgument": True, "wordsVerb": True, "wordsAdjective": True,
        "wordsAdverb": True, "overlapSentence": True, "overlapParagraph": True,
        "overlapAdjacent": True, "overlapAdjacent2": True, "otherTTR": True,
        "otherConnectives": True, "otherGivenness": True, "overlapLSA": True,
        "overlapLDA": True, "overlapWord2vec": True, "overlapSynonym": True,
        "overlapNgrams": True, "outputTagged": False, "outputDiagnostic": False,
    }

    original_cwd = os.getcwd()
    os.chdir(runtime_dir)
    try:
        t0 = time.perf_counter()
        runTAACO_fast(str(input_dir), str(output_csv), options, False, "")
        elapsed = time.perf_counter() - t0
    finally:
        os.chdir(original_cwd)

    return elapsed


def compare_outputs(orig_csv: Path, fast_csv: Path) -> dict:
    """Compare two TAACO output CSVs and return comparison results."""
    orig = pd.read_csv(orig_csv)
    fast = pd.read_csv(fast_csv)

    results = {
        "orig_shape": orig.shape,
        "fast_shape": fast.shape,
        "shape_match": orig.shape == fast.shape,
        "column_match": list(orig.columns) == list(fast.columns),
        "missing_in_fast": sorted(set(orig.columns) - set(fast.columns)),
        "extra_in_fast": sorted(set(fast.columns) - set(orig.columns)),
        "row_count_match": len(orig) == len(fast),
        "mismatched_columns": [],
        "max_abs_diff": {},
        "null_mismatches": {},
    }

    # Sort both by Filename for row alignment
    orig = orig.sort_values("Filename").reset_index(drop=True)
    fast = fast.sort_values("Filename").reset_index(drop=True)

    # Check filename alignment
    results["filename_match"] = list(orig["Filename"]) == list(fast["Filename"])

    # Compare each numeric column
    common_cols = sorted(set(orig.columns) & set(fast.columns) - {"Filename"})
    for col in common_cols:
        o = orig[col]
        f = fast[col]

        # Handle "null" strings
        o_null = o.apply(lambda x: str(x).strip().lower() == "null" or pd.isna(x))
        f_null = f.apply(lambda x: str(x).strip().lower() == "null" or pd.isna(x))

        null_mismatch = (o_null != f_null).sum()
        if null_mismatch > 0:
            results["null_mismatches"][col] = int(null_mismatch)

        # Compare numeric values where both are non-null
        both_valid = ~o_null & ~f_null
        if both_valid.sum() == 0:
            continue

        o_vals = pd.to_numeric(o[both_valid], errors="coerce")
        f_vals = pd.to_numeric(f[both_valid], errors="coerce")
        diff = (o_vals - f_vals).abs()
        max_diff = diff.max()

        if max_diff > 1e-10:
            results["mismatched_columns"].append(col)
            results["max_abs_diff"][col] = float(max_diff)

    return results


def main():
    parser = argparse.ArgumentParser(description="TAACO parity test")
    parser.add_argument("--n-rows", type=int, default=20, help="Number of rows to test")
    parser.add_argument("--dataset", type=str, default=str(DATASET_CSV), help="Dataset CSV path")
    args = parser.parse_args()

    print(f"Loading dataset: {args.dataset}")
    df = pd.read_csv(args.dataset, nrows=args.n_rows)
    print(f"  Rows: {len(df)}, Columns: {list(df.columns)}")

    # Need a row ID — use index if ReviewID not present
    id_col = "ReviewID" if "ReviewID" in df.columns else None
    if id_col is None:
        df["_row_id"] = [f"row_{i:05d}" for i in range(len(df))]
        id_col = "_row_id"

    text_col = "Text"
    if text_col not in df.columns:
        print(f"ERROR: '{text_col}' column not found. Available: {list(df.columns)}")
        sys.exit(1)

    with tempfile.TemporaryDirectory(prefix="taaco_parity_") as tmpdir:
        tmpdir = Path(tmpdir)
        input_dir = tmpdir / "inputs"
        orig_csv = tmpdir / "original_output.csv"
        fast_csv = tmpdir / "fast_output.csv"

        # Write .txt files
        print(f"\nWriting {len(df)} .txt files...")
        write_txt_files(df, text_col, id_col, input_dir)

        # Use TAACO bundle directory directly (no copy needed)
        runtime_dir = TAACO_BUNDLE

        # Run original
        print("\n--- Running ORIGINAL TAACOnoGUI ---")
        orig_time = run_original_taaco(input_dir, orig_csv, runtime_dir)
        print(f"  Original time: {orig_time:.2f}s")

        # Run fast
        print("\n--- Running taaco_fast ---")
        fast_time = run_fast_taaco(input_dir, fast_csv, runtime_dir)
        print(f"  Fast time: {fast_time:.2f}s")
        print(f"  Speedup: {orig_time / fast_time:.2f}x")

        # Compare
        print("\n--- Comparing outputs ---")
        results = compare_outputs(orig_csv, fast_csv)

        print(f"  Original shape: {results['orig_shape']}")
        print(f"  Fast shape:     {results['fast_shape']}")
        print(f"  Shape match:    {results['shape_match']}")
        print(f"  Column match:   {results['column_match']}")
        print(f"  Row count match: {results['row_count_match']}")
        print(f"  Filename match: {results['filename_match']}")

        if results["missing_in_fast"]:
            print(f"\n  MISSING in fast: {results['missing_in_fast']}")
        if results["extra_in_fast"]:
            print(f"  EXTRA in fast:   {results['extra_in_fast']}")

        if results["null_mismatches"]:
            print(f"\n  Null mismatches ({len(results['null_mismatches'])} columns):")
            for col, count in sorted(results["null_mismatches"].items()):
                print(f"    {col}: {count} rows differ")

        if results["mismatched_columns"]:
            print(f"\n  Value mismatches ({len(results['mismatched_columns'])} columns):")
            for col in results["mismatched_columns"]:
                print(f"    {col}: max |diff| = {results['max_abs_diff'][col]:.2e}")
        else:
            print("\n  ALL numeric values match within tolerance (1e-10)!")

        # Save CSVs for manual inspection
        save_dir = Path("/tmp/taaco_parity_results")
        save_dir.mkdir(exist_ok=True)
        shutil.copy2(orig_csv, save_dir / "original_output.csv")
        shutil.copy2(fast_csv, save_dir / "fast_output.csv")
        print(f"\n  Outputs saved to {save_dir}/")

        # Overall verdict
        is_pass = (
            results["shape_match"]
            and results["column_match"]
            and results["row_count_match"]
            and results["filename_match"]
            and len(results["mismatched_columns"]) == 0
            and len(results["null_mismatches"]) == 0
        )
        print(f"\n{'PASS' if is_pass else 'FAIL'}: Parity test {'passed' if is_pass else 'FAILED'}!")
        return 0 if is_pass else 1


if __name__ == "__main__":
    sys.exit(main())
