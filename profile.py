#!/usr/bin/env python3
"""Profile taaco_fast to find where time is spent."""
import cProfile
import pstats
import sys
import os
import tempfile
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT / "packages" / "psyproxy-distributable" / "src"))

TAACO_BUNDLE = Path(
    "/Users/kl/Library/CloudStorage/Dropbox/Research/tools/psyproxy/taaco/TAACO-main"
)
DATASET_DIR = Path(
    "/Users/kl/Library/CloudStorage/Dropbox/Research/In progress/LitReview. PsyProxy"
    "/Eval All/claude_taaco_handoff_20260404_165821/datasets_prepared"
)

# Use dataset 04 (Disney reviews — long texts, the slow case)
# But only 500 rows for profiling speed
import pandas as pd

df = pd.read_csv(DATASET_DIR / "whole_disney_dataset__branch_hk_vs_california.csv")
df = df.iloc[:500].copy()

# Write txt files
input_dir = Path("/tmp/taaco_profile_input")
input_dir.mkdir(parents=True, exist_ok=True)
for i, row in df.iterrows():
    rid = str(row["ReviewID"])
    (input_dir / f"{rid}.txt").write_text(str(row["Text"]), encoding="utf-8")

output_csv = "/tmp/taaco_profile_output.csv"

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

from psyproxy.taaco_port.taaco_fast import runTAACO

os.chdir(TAACO_BUNDLE)

profiler = cProfile.Profile()
profiler.enable()
runTAACO(str(input_dir), output_csv, dict(TAACO_OPTIONS), False, "")
profiler.disable()

stats = pstats.Stats(profiler)
stats.sort_stats('cumulative')
print("\n=== TOP 40 BY CUMULATIVE TIME ===")
stats.print_stats(40)

stats.sort_stats('tottime')
print("\n=== TOP 40 BY TOTAL TIME ===")
stats.print_stats(40)
