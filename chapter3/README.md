# Chapter 3: fixed Hard-SAT

Run commands from `code/`. The translator takes raw PENMAN AMRs. The local
input bundle stores the parser outputs used in the thesis
(`AMR3-joint-ontowiki-seed42`); replay does not rerun the parser.

## Reproduce the tables

Use Python 3.8.18 and the local data under `chapter3/data/`:

```sh
python -m pip install -e .
python -m chapter3.reproduce --out chapter3/results/my-run
python -m unittest discover -s chapter3/tests -v
```

The default command runs on CPU. It reads cached atom-pair cosine and NLI
scores, not predicted links or SAT decisions. Missing scores are errors.
Use `--section nli` for Section 3.4 or `--section selection` for Section 3.5.
For the three development sets in Section 3.4.2 only, run:

```sh
python -m chapter3.reproduce --section nli-dev --out chapter3/results/my-dev-run
```

This mode does not open held-out or candidate-selection data. Each output directory must be new.

| Section | Threshold selection | Held-out evaluation |
|---|---|---|
| 3.4 | Translate the development AMRs with A1, keep statement-local atom IDs and run Hard-SAT at all 441 threshold pairs. Maximize Macro-F1, then accuracy; break remaining ties by lower matching, then contradiction threshold. | Apply the selected thresholds to SNLI, MNLI matched/mismatched and SICK. Both MNLI splits use the same development thresholds. |
| 3.5 | Translate the ARCT and alphaNLI AMRs and solve both candidates at all 441 settings per dataset. Maximize strict accuracy; break ties by lower matching, then contradiction threshold. | Lock the two thresholds before opening the test splits. Evaluate both supplied candidates in their original order. |

The development replay checks the ordered IDs and gold labels, the predictions
for every ID at all 441 settings, and every confusion matrix against the
independent A1 scan. It writes the grids, selected thresholds and predictions,
`tables.md` and `verified.json`. The full run also verifies held-out predictions;
candidate selection checks both candidate labels and the pair outcome.

## Use the same implementation in another chapter

```python
from chapter3 import translate
from chapter3.hard_sat import decision, join_statements, predict_frames

def candidate_label(source_amrs, target_amr, cosine, nli, tau_m, tau_c):
    source = join_statements([translate(raw) for raw in source_amrs])
    return predict_frames(source, translate(target_amr), cosine, nli, tau_m, tau_c)
```

`predict_frames` returns `ent`, `con`, `neu` or `invalid`. Pass the two
candidate labels to `decision` to obtain `A`, `B`, `Tie` or `Invalid`.
Use `prepare_case` and `case_label` to score the links once before scanning
thresholds. The source and target have separate variables.
Two source occurrences remain distinct even if their atom texts coincide.

## Local inputs

`data/local/` contains the frozen AMRs and example IDs. NLI development uses
`data/local/nli-dev-scores.json.gz`; the other splits use `data/scores.json.gz`.
These are local benchmark assets, excluded from Git. Keep the upstream dataset
terms when distributing inputs. `manifest.json` pins their checksums.

To rebuild the local input bundle from the thesis archives, use
`python -m chapter3.prepare_inputs --thesis <thesis-root> --raw-cache <acl-raw-amr-cache> --out <new-input-directory>`.
For NLI development alone, replace `--raw-cache <acl-raw-amr-cache>` with
`--dev-only` and pass the resulting directory to `reproduce --data`.
To build the score table, use `--record-scores <new-file.gz>` in place of
`--scores`, with `--neural-db` and `--cosine-db` pointing to the two frozen
databases pinned in the manifest. This path uses the offline model revisions
in `scores.py` and FP32 CUDA (torch 1.13.1+cu117, NumPy 1.23.5,
sentence-transformers 2.2.2, transformers 4.34.0, huggingface-hub 0.17.3).
Neither the archived code nor a GPU is needed for normal replay.
