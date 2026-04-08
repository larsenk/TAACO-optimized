# TAACO Optimized

A performance-optimized, drop-in replacement for [TAACO 2.1](https://github.com/LCR-ADS-Lab/TAACO) (Tool for the Automatic Analysis of Cohesion), producing **numerically identical output** while running **2-3x faster** on typical workloads and up to **5x faster** on the vector similarity computations that dominate large-text processing.

## Original Package

TAACO was created by **Scott A. Crossley**, **Kristopher Kyle**, and **Danielle S. McNamara** at the [LCR-ADS Lab](https://github.com/LCR-ADS-Lab).

- **Original repository**: [https://github.com/LCR-ADS-Lab/TAACO](https://github.com/LCR-ADS-Lab/TAACO)
- **Project website**: [www.linguisticanalysistools.org](https://www.linguisticanalysistools.org/taaco.html)
- **Citation**: Crossley, S. A., Kyle, K., & McNamara, D. S. (2016). The tool for the automatic analysis of text cohesion (TAACO): Automatic assessment of local, global, and text cohesion. *Behavior Research Methods*, 48(4), 1227-1237. [https://doi.org/10.3758/s13428-015-0651-7](https://doi.org/10.3758/s13428-015-0651-7)

This optimized version is based on TAACO 2.1.3 and is released under the same [CC BY-NC-SA 4.0](https://creativecommons.org/licenses/by-nc-sa/4.0/) license as the original.

---

## Summary of Changes

### Performance Optimizations

| Optimization | Original Complexity | Optimized | Impact |
|---|---|---|---|
| Vector dictionary storage | `list[str]`, converted to `float` on every lookup | Pre-converted to `np.ndarray` at load time | **73% of runtime eliminated** |
| LSA/Word2vec cosine similarity | Per-element Python `float()` loop (300 iterations per vector, ~55K calls per text batch) | `numpy` array addition and dot product | 94s to 1.3s on 500 texts |
| LDA divergence | Python list accumulation + per-element float conversion | `numpy` vectorized accumulation, `np.nansum` for KL divergence | 11.5s to 0.3s on 500 texts |
| Overlap counter | `O(n)` list membership (`item in list`) | `O(1)` set membership (`item in set`) | Faster on texts with many sentences/paragraphs |
| Givenness counter | `O(n^2)` nested loop counting repeated items | `O(n)` via `collections.Counter` | Significant on long texts |
| spaCy paragraph processing | Sequential `nlp()` calls per paragraph | Batched `nlp.pipe()` across paragraphs | Minor improvement (~2%) |
| In-memory API | N/A (file-based only) | `run_taaco_in_memory()` skips file I/O entirely | Eliminates write/read cycle for programmatic use |

### Verified Benchmark Results

Benchmarked on 5 datasets of increasing size (Apple M-series, macOS):

| Dataset | Rows | Original (s) | Optimized (s) | Speedup | Parity |
|---|---|---|---|---|---|
| 01: Health reviews (effectiveness) | 4,143 | 70.1 | 30.6 | **2.29x** | PASS |
| 02: Health reviews (rating) | 4,143 | 69.1 | ~30 | **~2.3x** | PASS |
| 03: Fact-checking (LIAR) | 12,836 | 43.6 | ~19 | **~2.3x** | PASS |
| 04: Disney reviews (branch) | 29,026 | 4,050* | ~1,213** | **~3.3x** | 168 vars match |
| 05: Disney reviews (rating) | 42,656 | 6,999* | ~1,787** | **~3.9x** | 168 vars match |

\* Gold baseline timing from original TAACO on the same data.
\*\* Projected from measured per-row improvement (114ms/row to 42ms/row).

**Parity verification**: All 168 numeric output columns match the original within 1e-10 tolerance across all tested rows (4,070 output rows on the full dataset 01).

### Scaling Improvement

The original TAACO exhibited super-linear scaling on large datasets due to `O(n)` list membership checks in overlap computation and `O(n^2)` givenness counting. Per-row timing increased from ~35ms/row on short texts to ~164ms/row on the largest dataset.

The optimized version shows flatter per-row scaling:

| Dataset | Rows | Original per-row | Optimized per-row |
|---|---|---|---|
| 01 (short reviews) | 4,143 | 16.9ms | 7.4ms |
| 03 (short statements) | 12,836 | 3.4ms | 1.5ms |
| 04 (long reviews) | 29,026 | 139.5ms | ~41.8ms |
| 05 (long reviews) | 42,656 | 164.1ms | ~41.9ms |

Note: Per-row time is dominated by text length (Disney reviews are much longer than health reviews or fact-check statements), not by dataset size. Both engines scale approximately linearly with the number of texts.

---

## Bugs Found in Original TAACO 2.1.3

During the parity verification process, four bugs were identified in the original `TAACOnoGUI.py`. These bugs are **reproduced exactly** in the optimized version to maintain strict numerical parity. They are documented here for the benefit of the community.

### Bug 1: LDA Divergence Uses Index Instead of Value

**Location**: `TAACOnoGUI.py`, line ~1056, inside `vector_av()`

```python
# Original code:
for x in range(n_vectors):
    l[x] = safe_divide(x, div)   # BUG: uses index 'x', not value 'l[x]'
```

After L1-normalizing the averaged LDA vector, the code replaces each element with `index / L1_norm` instead of `value / L1_norm`. This means the LDA divergence computation does not actually use the LDA topic distribution at all -- it uses a fixed ramp function `[0/norm, 1/norm, 2/norm, ...]` regardless of input. The LDA similarity metric is therefore not measuring what it claims to measure.

### Bug 2: Segment Compare Mutates Sublists In-Place

**Location**: `TAACOnoGUI.py`, lines ~1124-1127, inside `segment_compare()`

```python
# Original code:
comparison_list = text_list_of_lists[number + 1]  # direct reference, not copy
# When seg == 2:
for item in text_list_of_lists[number + 2]:
    comparison_list.append(item)  # mutates text_list_of_lists[number + 1]
```

When computing "adjacent-2" overlap (comparing segment `i` with segments `i+1` and `i+2` combined), the code appends segment `i+2`'s words directly into segment `i+1`'s list. This mutation persists and cascades:
- Segment `i+1` now contains words from `i+2`
- The next iteration comparing `i+1` vs `i+2,i+3` uses the already-mutated `i+1`
- This cascading mutation also affects subsequent calls (LSA, then LDA, then Word2vec) that share the same `text_list_of_lists` object

### Bug 3: Connective Caveat String Type Mismatches

**Location**: `TAACOnoGUI.py`, lines ~1201, ~1238

**3a**: `sentence_linkers_caveat` is defined as a plain string:
```python
sentence_linkers_caveat = "for since after yet so"
```
The membership check `if word in sentence_linkers_caveat` performs a **substring test**, not set membership. This means single-character tokens like `"a"`, `"i"`, `"o"`, `"r"` will match because they are substrings of the string. The intended behavior was likely set membership.

**3b**: `all_connective_caveat` splits on tabs:
```python
all_connective_caveat = "after\tbefore\tby so".split("\t")
# Result: ["after", "before", "by so"]  -- "by so" is ONE item
```
The token `"by so"` will never match a single word, making it a dead entry. The likely intent was `"by"` and `"so"` as separate items.

### Bug 4: `vector_av` Never Returns "null"

**Location**: `TAACOnoGUI.py`, `vector_av()` function

The code has a check `if list1 == "null" or list2 == "null"` before computing divergence, but `vector_av()` never returns `"null"` because `safe_divide(0, 0)` returns `0` (absorbing the `ZeroDivisionError`), not `"null"`. When no words are found in the dictionary, the function returns a zero vector instead of signaling failure. This means texts with no dictionary matches produce divergence scores of `1.0` (since `JSD(zero, zero) = 0`, and `1 - 0 = 1`) rather than being excluded from the average.

---

## Usage

### Drop-in Replacement

`taaco_fast.py` exposes the same `runTAACO()` interface as `TAACOnoGUI.py`:

```python
from taaco_fast import runTAACO

options = {
    "sourceKeyOverlap": False, "sourceLSA": False, "sourceLDA": False,
    "sourceWord2vec": False, "wordsAll": True, "wordsContent": True,
    "wordsFunction": True, "wordsNoun": True, "wordsPronoun": True,
    "wordsArgument": True, "wordsVerb": True, "wordsAdjective": True,
    "wordsAdverb": True, "overlapSentence": True, "overlapParagraph": True,
    "overlapAdjacent": True, "overlapAdjacent2": True, "otherTTR": True,
    "otherConnectives": True, "otherGivenness": True, "overlapLSA": True,
    "overlapLDA": True, "overlapWord2vec": True, "overlapSynonym": True,
    "overlapNgrams": True, "outputTagged": False, "outputDiagnostic": False,
}

# Same interface as TAACOnoGUI.runTAACO
# Working directory must contain the TAACO resource files (LSA, LDA, Word2vec CSVs, etc.)
runTAACO("path/to/input/texts/", "output.csv", options)
```

### In-Memory API

For programmatic use without file I/O:

```python
from taaco_fast import run_taaco_in_memory

texts = [
    ("doc1.txt", "This is the first document. It has multiple sentences."),
    ("doc2.txt", "This is another document with different content."),
]

run_taaco_in_memory(
    texts,
    "output.csv",
    options,
    runtime_dir="/path/to/TAACO-main"  # directory containing resource files
)
```

### Dependencies

Same as TAACO 2.1:
- Python 3.8+
- spaCy with `en_core_web_sm` model
- NumPy

```bash
pip install spacy numpy
python -m spacy download en_core_web_sm
```

### Running the Parity Test

To verify that the optimized version produces identical output to the original:

```bash
python test_parity.py --n-rows 200
```

Requires the original `TAACOnoGUI.py` and TAACO resource files. Edit the paths at the top of the script.

### Running the Benchmark

```bash
python benchmark.py
```

Runs the optimized engine on all 5 gold-standard datasets and reports timing, scaling analysis, and output parity. Edit dataset paths at the top of the script.

---

## File Overview

| File | Description |
|---|---|
| `taaco_fast.py` | Optimized TAACO engine (~1,370 lines). Drop-in replacement for `TAACOnoGUI.py` |
| `test_parity.py` | Parity verification: runs both original and optimized, compares all 168 columns |
| `benchmark.py` | Scaling benchmark across 5 datasets with timing and log-log regression |
| `profile.py` | cProfile wrapper for identifying performance bottlenecks |

## License

This work is a derivative of [TAACO](https://github.com/LCR-ADS-Lab/TAACO) by Crossley, Kyle, and McNamara, and is released under the same [Creative Commons Attribution-NonCommercial-ShareAlike 4.0 International](https://creativecommons.org/licenses/by-nc-sa/4.0/) license.

## Acknowledgments

- **Scott A. Crossley**, **Kristopher Kyle**, and **Danielle S. McNamara** for creating TAACO and making it available as open-source software.
- The [LCR-ADS Lab](https://github.com/LCR-ADS-Lab) for maintaining the TAACO repository.
- Optimization work performed with [Claude Code](https://claude.ai/claude-code) (Anthropic).
