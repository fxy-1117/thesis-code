# Data and license boundary

The Chapter 4 source package includes split identifiers, labels, cluster IDs,
construction metadata and text-free audit records. It does not redistribute
the benchmark passages, candidate texts, model weights or raw neural logits.

| Asset | Source text in package? | Local use |
|---|---|---|
| alphaNLI and ARCT | No | Use the original released examples. |
| CDED | No | Reconstruct from the cited CC-BY-SA upstream release. |
| iDebate | No | The official README does not state an explicit dataset license. |
| AAE2 | No | The official license restricts redistribution. |
| PropBank roleset resource | In Chapter 3 | Retain its CC BY-SA 4.0 license. |
| Transition AMR Parser | No | Use the upstream package for parsing. |

`split_metadata/` contains no source sentences or candidate text.
`audit/` includes anonymized item-level A/B judgments, the audit instruction,
hashes of the displayed inputs, evidence types and the categorical or numeric
records used in error analysis. The two shareable case traces use local atom
IDs and hashes for text. Full passages, free-text rationales, private score
caches and the unredacted case traces are not part of the distribution.

Obtain the upstream data and any required permissions before reconstructing
the local inputs. The submitted AAAI package's downloader offers explicit
license-acceptance flags for iDebate and AAE2; this thesis package does not
accept terms on anyone's behalf. The original submission code is under the
MIT license; the PropBank resource keeps its separate license.
