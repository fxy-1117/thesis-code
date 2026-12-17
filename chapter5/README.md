# Chapter 5: learned atom links

From `code/`, run the four full evaluation splits with the existing main
checkpoints. The reference output is not needed for inference.

```sh
python -m pip install -e ".[linker]"
python -m chapter5.reproduce --out chapter5/results/my-run
python -m chapter5.verify compare --runs chapter5/results/my-run --out chapter5/results/my-check
```

The reference environment is Python 3.8.18 and PyTorch 1.13.1+cu117. Install
the matching CUDA build before the editable package for GPU replay. Use
`--part hard` and `--part neural` with separate new directories to run the
CPU and GPU stages independently; pass both directories to `verify compare`.
A pilot can specify `--tasks sick --seeds 2026 --limit 32`; the full verifier
does not accept a pilot. No command trains a model.

| System | Input and inference |
|---|---|
| Direct Sentence | Full sentences, Direct checkpoint, 256 tokens. |
| Sentence-NLI Transfer | Same Direct checkpoint, ordered atom texts, 256 tokens; select the MAP links and classify with SAT. |
| Learned Linker | Linker checkpoint, ordered atom texts, 64 tokens; same action inventory and SAT decoder as Transfer. |
| Hard-SAT | Chapter 3 translator, local atom IDs, scores, classifier and development thresholds. Run once per split. |

All three neural systems use seeds 2026, 2027 and 2028. MNLI matched and
mismatched use the same checkpoint per system and seed. The candidate order,
tokenization, batching and tie rule for the neural systems come from the
anonymous ACL release identified in [manifest.json](manifest.json).
Normalized atom texts come from the Chapter 3 translator, without adding
punctuation. Different local IDs are not collapsed to one atom.

Verification writes `REPORT.md`, the three-seed main table (accuracy, macro-F1,
class recalls and Invalid rate), a per-seed CSV, paired records, differences and
a JSON receipt. Each ID and gold label must match in order. In addition to the
final label, the atom-level checks compare the complete MAP vector, relations in
target order, and the Invalid flag, stage and reason.

## Diagnostic audits

From `code/`, rebuild the seven diagnostic tables and the case records:

```sh
python -m chapter5.audit --out chapter5/results/my-audit
```

For a check against the current manuscript, reference predictions and local
text-bearing records, use a different, new output directory:

```sh
python -m chapter5.audit --tex ../chapters/learned_nli/body.tex --reference chapter5/data/reference --private chapter5/data/local/audit/text-records.json.gz --out chapter5/results/my-audit-check
```

| Chapter item | What is checked |
|---|---|
| Tables 5.3, 5.10, 5.11: atom probe | 3,600 ordered pairs: 3,312 retained, 288 replaced. Each endpoint has a sentence ID, side, local atom ID, and expression and text hashes. Recompute family counts, per-seed metrics, means and sample SDs from 21,600 saved predictions (two systems, three seeds). |
| Table 5.12: error audit | Recover the same 500 eligible seed-2026 Linker errors per split. Join judgments to selected actions for all 6,082 targets. Categories can overlap. 1,240 examples use author-reviewed judgments with identical inputs; 760 have independent AI annotation and review. |
| Eight error cases and Figure 5.1 | Read each case ID from `\label{acl:case:ID}` after its heading and map it to its sentence pair and audit ID. Check the printed sentences, atoms, formulae, selected links and labels. The figure is held-out SNLI item `snli:full:06777`; its training panel is illustrative. |
| Tables 5.14, 5.15, 5.16: structure and coverage | Recompute bucketed performance, Hamming-1 gold-label coverage and workload from 34,377 held-out items and nine training histories. Unavailable translations have a separate performance bucket and are excluded from workload. |

`tables.json` contains the aggregates. `errors-by-id.csv`, `targets-by-id.csv`
and `probe-by-id.csv` give the underlying IDs and decisions; `cases.json`
contains the nine displayed traces. With `--private`, `examples-local.json.gz`
also includes the original texts, frames and error annotations. `verified.json`
records which checks ran. No command draws new samples, labels data, trains
models or runs inference for the diagnostics.

The [public audit records](data/audit/) contain scores, IDs, hashes and the
original annotation instructions, not the benchmark sentences or annotation
rationales. To re-export both bundles from the archives in the linker
environment:

```sh
python -m chapter5.prepare_audit --thesis <thesis-root> --acl <acl-root> --out <new-public-directory> --private <new-local-file.json.gz>
```

The exporter checks both probe endpoints and every error packet against the
frozen Chapter 3 representations. Keep the private file outside the public
directory. No archive paths are needed for the ordinary audit.

## Local assets

The Chapter 3 raw AMRs and Hard-SAT scores are shared, not duplicated.
`data/local/` holds the four sentence lists, frozen MiniLM initialization and
18 checkpoints (nine Direct and nine Linker). `data/reference/` holds the
independent reference records. These local assets and new predictions are
excluded from the source package. See [dataset and model notices](licenses/FILE_SCOPE.md).

To reconstruct the two directories from the thesis archives:

```sh
python -m chapter5.prepare --archive <anonymous-release.zip> --heldout <heldout-a1-20261121-03> --acl <acl-root>
python -m chapter5.verify export --heldout <heldout-a1-20261121-03>
```

Both commands require new destinations. No historical project is imported
during normal inference or verification. For the original implementation
check of every target's ordered choices, use `chapter5.verify inventories`
with `--heldout`, `--acl`, `--historical-validator` (the historical import
directory) and a fresh `--out`. The 60k scaling experiment and timings are
not reproduced by this package.
