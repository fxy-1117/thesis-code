# Chapter 5 data and model notices

The [MIT licence](../LICENSE) covers the project code. For the audit records
in `data/audit/`, use the dataset of each record to identify the relevant
source notice:

| Task | Source |
| --- | --- |
| `snli` | [SNLI](snli/NOTICE.md) |
| `mnlim`, `mnlimm` | [MultiNLI](multinli/NOTICE.md) |
| `sick` | [SICK](sick/NOTICE.md) |

| File | Record identifiers |
| --- | --- |
| `probe.json.gz` | `task` and the source and target `example_id` fields |
| `errors.json.gz` | Task keys in `pools`; `task` and `example_id` in `sample` |
| `cases.json.gz` | Task prefix of each case or figure `id` |
| `structure.json.gz` | Task keys under `test`; training summaries by run |

The package includes the annotation prompts, record hashes, diagnostic
labels and predictions. Benchmark sentences, free-text rationales, full
training and evaluation splits, and model weights are not distributed.
The [MiniLM model card](models/minilm/UPSTREAM_MODEL_CARD.md) and
[upstream licence](models/minilm/LICENSE) describe the encoder.
