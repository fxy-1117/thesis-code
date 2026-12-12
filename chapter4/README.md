# Chapter 4: pairwise logical selection

This package reproduces the five-task main comparison and its item-level audits. The MaxSAT solver and
world sampler come from the submitted AAAI supplement; the translator and
Hard-SAT are imported from Chapter 3, not copied. The supplement and input
checksums are in [manifest.json](manifest.json).

The experiments used Python 3.8.18, PyTorch 1.13.1 with CUDA 11.7,
Transformers 4.34.0, Sentence-Transformers 2.2.2, SymPy 1.12 and
PySAT (`python-sat` 0.1.8.dev9). Replay uses cached neural scores.

## Run

From `code/`, use the Chapter 3 Python environment and local score bundle:

```sh
python -m chapter4.experiment.main --workers 6 --out chapter4/results/my-run
python -m chapter4.experiment.verify --run chapter4/results/my-run
python -m unittest discover -s chapter4/tests -v
```

Replay needs only CPU. Use a new output directory. The verifier compares the
ordered test IDs, gold labels, all four choices, both Hard-SAT candidate labels,
and A/B resistance for Top-Link and every PWAL seed. It writes the main table,
per-seed scores, paired rows and any mismatches. Reference choices are never
read by the predictors.

Link weights use the decimal floor in Definition 4.2 (`0.570` gives 57;
`0.580` gives 58). Verification applies the pinned numerical corrections in
`data/definition42-scores.json.gz` without changing the archived records. Pass
`--archived-float` to `verify` or `audit` only when checking an original run.

| Method | Computation |
|---|---|
| Hard-SAT | Use the two Chapter 3 candidate-selection thresholds for alphaNLI and ARCT. Select the other three on their development sets: 441 settings, highest strict accuracy, then lower matching and contradiction thresholds. |
| Top-Link / PWAL | Translate the frozen raw AMRs. Look up the directed atom NLI scores without adding a full stop. Score the highest-confidence configuration or sample 100 uniform configurations for each seed from 2026 to 2035. Lower resistance wins. |
| Direct NLI | Read the sentence-pair probabilities independent of the translator. Compare the two entailment-minus-contradiction margins. |

## Validity audit, errors and case studies

From `code/`, reproduce the tables from the frozen records alone:

```sh
python -m chapter4.experiment.audit --out chapter4/results/my-audit
```

To check the printed tables, the actual candidate texts and the existing main
replay as well, run the following command from the same directory. Use a new
output directory. Neither command draws examples or worlds, translates text,
calls a model, or solves a MaxSAT instance.

```sh
python -m chapter4.experiment.audit --tex ../chapters/weighted_maxsat/body.tex --paired chapter4/results/my-run/verification/paired.csv --local chapter4/data/local --private-cases chapter4/data/local/audit/paper-cases.json.gz --out chapter4/results/my-audit-check
```

| Chapter section | Input and unit of comparison |
|---|---|
| 4.3.2.4: validity | 50 CDED, 50 iDebate and 100 AAE2 fixed test IDs. Join the original A/B judgments to the test gold positions. Report all 200; the strict-blind counts exclude the three flagged first-pass items. |
| 4.4.2: transitions and error components | For each of 1,994 test IDs and ten seeds, compare Top-Link with PWAL at K=100. Only an incorrect unique PWAL choice enters the tension/witness attribution. |
| 4.4.3.2: approximation | Compare ten-seed mean scores against the saved exact/capped reference. For the per-seed error analysis, both candidate sides must have an exact reference. |
| 4.4.5: case studies | ARCT `18242280_79_A1HKYY6XI2OHO1` and alphaNLI `50947e83-b0fe-44e9-b5a6-f8039c4f09f22`. Read the recorded atoms, clauses, links, 100 seed-2026 draws per side, ten decisions and exact reference. The alphaNLI exact means are read from full-enumeration records, not recomputed by a solver. |

`REPORT.md` and `tables.json` give the aggregates. `wrong-by-id.csv` lists
each incorrect selection, its seed, its four score components and reference
outcome. `per-seed.csv` contains the individual runs behind the reported means
and sample SDs. `case-tables.json` contains the two case reconstructions.
`verified.json` lists the checks actually run and the manuscript tables matched
(four audit/diagnostic tables and nine case tables when `--tex` is supplied).

The [frozen audit records](data/audit/) include the original 200
`annotations.csv` rows, first-pass `prompt.txt`, original `summary.json`,
CDED evidence types, hashes of the displayed texts, and numeric decision and
case records. Use `(dataset, sample_id)` to look up a pair; add `seed` for
PWAL. Atom IDs, rather than verbalizations, identify case links. The full
text-bearing case file stays under `data/local/audit/`, outside the wheel.

## Local inputs

Split metadata are under `data/split_metadata/`. Benchmark texts, raw AMRs,
score caches and full main-run outputs are local, not part of the distribution;
see [dataset terms](data/licenses.md). A normal run reads `chapter4/data/local/`
and the Chapter 3 cache `chapter3/data/scores.json.gz`.

To reconstruct a local bundle from the archived experiments, run:

```sh
python -m chapter4.experiment.prepare --thesis <thesis-root> --direct-archive <parent-of-v1834-run-directories> --out <new-data-directory>
python -m chapter4.experiment.hard --data <new-data-directory> --neural-db <chapter3-nli-db> --cosine-db <chapter3-cosine-db>
```

Only the second command needs the offline Chapter 3 neural environment. It
records the derived-task Hard-SAT calls separately from the MaxSAT atom-score
cache. Pass the resulting directory with `--data` to both replay and verification.

To re-export the audit inputs from the authors' frozen records, use
`python -m chapter4.experiment.prepare_audit --archive <submitted-AAAI.zip> --diagnostics <a1-diagnostics-20261119-03> --components <a1-components-20261119-01> --blind-dir <original-manual_review> --cded-test <test400_evidence_only.csv> --out <new-audit-directory> --private-cases <new-paper-cases.json.gz>`.
The export records source and output SHA-256s. Pass the new directory with
`--records`; this export is not required for ordinary use.
