"""Rebuild the Chapter 5 diagnostic tables from frozen item-level records."""
import argparse
from collections import Counter, defaultdict
from decimal import Decimal, ROUND_HALF_UP
import hashlib
import json
import math
from pathlib import Path
from statistics import mean, stdev

from chapter3.bundle import file_hash, load, save, write_csv
from .inputs import CONTRACT, RELEASE, ROOT, SEEDS, TASKS, check, checked

LABELS = ("ent", "con", "neu")
SYSTEMS = ("transfer", "learned")
ISSUES = ("representation", "multi_source", "local_action", "other_uncertain")
METRICS = ("accuracy", "macro_f1", "ent_recall", "con_recall", "neu_recall")
FIG_ID = "snli:full:06777"


def digest(value):
    data = json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False)
    return hashlib.sha256(data.encode("utf-8")).hexdigest()


def index(rows, key):
    result = {}
    for row in rows:
        k = row[key]
        check(k not in result, "Duplicate %s: %s" % (key, k))
        result[k] = row
    return result


def frozen_ids(pool, salt):
    """Replay the original quota and tie rules; there is no new random draw."""
    strata = defaultdict(list)
    for eid, gold, targets in pool:
        strata[gold, targets].append(eid)
    check(len({r[0] for r in pool}) == len(pool) >= 500, "Invalid eligible pool")
    n = len(pool)
    task = pool[0][0].split(":")[0]
    quota = {k: 500 * len(v) // n for k, v in strata.items()}
    rank = sorted(strata, key=lambda k: (-(500 * len(strata[k]) % n), digest([salt, "stratum", k])))
    for k in rank[:500 - sum(quota.values())]:
        quota[k] += 1
    return {eid for k, items in strata.items() for eid in sorted(
        items, key=lambda i: (digest([salt, "sample", task, i]), i))[:quota[k]]}


def issue_flags(row):
    rep, ambiguous = row["notes"]
    multi = local = False
    for g in row["groups"]:
        kind, overlap = g["kind"], g["overlap"]
        check(kind in ("O", "M", "R", "U") and set(overlap) <= set("RMU"), "Unknown target judgment")
        check(0 <= g["choice"] < len(g["actions"]), "Invalid selected action")
        if kind == "O":
            check(g["accepted"] and all(0 <= i < len(g["actions"]) for i in g["accepted"]), "Invalid acceptable choices")
            local |= g["choice"] not in g["accepted"]
        rep |= "R" in kind + overlap
        multi |= "M" in kind + overlap
        ambiguous |= "U" in kind + overlap
    return (rep, multi, local, ambiguous or not (rep or multi or local))


def errors(data):
    sample = index(data["sample"], "sample_id")
    check(len(sample) == 2000 and len(index(sample.values(), "example_id")) == 2000, "Error cohort size")
    counts = defaultdict(Counter)
    decisions = []
    for t in TASKS:
        items = [r for r in sample.values() if r["task"] == t]
        check({r["example_id"] for r in items} == frozen_ids(data["pools"][t], data["salt"]), t + " cohort IDs")
        pool = {i: (g, n) for i, g, n in data["pools"][t]}
        for r in items:
            check(pool[r["example_id"]] == (r["gold"], len(r["groups"])) and
                  r["prediction"] in LABELS and r["prediction"] != r["gold"], r["example_id"])
            flags = issue_flags(r)
            decisions.append([r["sample_id"], t, r["example_id"], r["gold"], r["prediction"], r["review"], *map(int, flags)])
            for group in (t, "all"):
                c = counts[group]
                c["n"] += 1
                c.update(dict(zip(ISSUES, flags)))
                c["representation_and_local"] += flags[0] and flags[2]
    return dict(counts), decisions


def relation_scores(confusion):
    gold = {l: sum(confusion[l, pred] for pred in LABELS) for l in LABELS}
    check(all(n == 300 for n in gold.values()), "Probe must have 300 pairs per relation and split")
    tp = {l: confusion[l, l] for l in LABELS}
    recall = [100 * tp[l] / gold[l] for l in LABELS]
    f1 = [200 * tp[l] / (gold[l] + sum(confusion[g, l] for g in LABELS)) for l in LABELS]
    return [100 * sum(tp.values()) / sum(gold.values()), mean(f1), *recall]


def probe(rows):
    check(len(index(rows, "panel_id")) == len(index(rows, "candidate_id")) == 3600, "Probe size")
    families = defaultdict(Counter)
    confusion = defaultdict(Counter)
    replaced = Counter()
    seen, contradictions = set(), set()
    examples, surfaces = Counter(), Counter()
    for r in rows:
        t, gold = r["task"], r["relation"]
        check(t in TASKS and gold in LABELS, r["panel_id"])
        left, right = r["source"], r["target"]
        texts = (left["text_sha256"], right["text_sha256"])
        pair = tuple(sorted(texts))
        check(texts not in seen and pair not in contradictions and
              (gold != "con" or texts[::-1] not in seen), "Duplicate probe orientation")
        seen.add(texts)
        if gold == "con":
            contradictions.add(pair)
        if gold == "neu":
            check(left["example_id"] == right["example_id"] and
                  (left["side"], right["side"]) == ("premise", "hypothesis"), "Neutral probe provenance")
        for eid in {left["example_id"], right["example_id"]}:
            examples[t, gold, eid] += 1
        surfaces.update((t, gold, x) for x in texts)
        families[gold, r["family"]][t] += 1
        replaced[t] += r["replacement"]
        for method in SYSTEMS:
            check(len(r["outputs"][method]) == len(SEEDS), r["panel_id"] + " missing seed")
            for seed, (pred, logits) in zip(SEEDS, r["outputs"][method]):
                check(len(logits) == 3 and all(map(math.isfinite, logits)) and
                      pred == LABELS[max(range(3), key=logits.__getitem__)], "Probe prediction/logits disagree")
                confusion[t, method, seed][gold, pred] += 1
    check(max(examples.values()) <= 2 and max(surfaces.values()) <= 3, "Probe reuse cap")
    result = {}
    for t in TASKS:
        result[t] = {}
        for method in SYSTEMS:
            per_seed = {str(s): relation_scores(confusion[t, method, s]) for s in SEEDS}
            result[t][method] = dict(per_seed=per_seed, mean_sd=[
                [mean(v), stdev(v)] for v in zip(*per_seed.values())])
    return {r: {f: dict(c) for (rel, f), c in families.items() if rel == r} for r in LABELS}, result, replaced


def percent(n, total):
    return (Decimal(100 * n) / total).quantize(Decimal(".1"), rounding=ROUND_HALF_UP)


def check_references(directory, sample, figure):
    manifest_path = checked(directory / "manifest.json", RELEASE["reference_sha256"])
    manifest = load(manifest_path)
    n = 0
    for t in TASKS:
        for seed in (SEEDS if t == "snli" else (2026,)):
            name = "%s-linker-%d.json.gz" % (t, seed)
            by = index(load(checked(directory / name, manifest[name]["sha256"])), "id")
            if seed == 2026:
                for r in (r for r in sample if r["task"] == t):
                    x = by[r["example_id"]]
                    check(not x["invalid"] and (x["gold"], x["prediction"]) == (r["gold"], r["prediction"]) and
                          x["choices"] == [g["choice"] for g in r["groups"]] and x["selected_relations"] ==
                          [g["actions"][g["choice"]][0] for g in r["groups"]], r["example_id"])
                    n += 1
            if t == "snli":
                x, y = by[FIG_ID], figure["seeds"][str(seed)]
                check([x[k] for k in ("gold", "prediction", "choices", "selected_relations")] ==
                      [figure["gold"], y["prediction"], y["choices"], [z[0] for z in y["links"]]], FIG_ID)
    return n


def run(records, out, tex=None, reference=None, private=None):
    from .audit_print import check_cases, check_tables
    from .structure import check_printed, summaries
    check(not out.exists(), "Choose a new output directory: " + str(out))
    manifest = load(checked(records / "manifest.json", RELEASE["diagnostic_manifest_sha256"]))
    check(manifest["contract"] == CONTRACT, "Wrong held-out contract")
    for name, checksum in manifest["files"].items():
        checked(records / name, checksum)
    data = load(records / "errors.json.gz")
    panel = load(records / "probe.json.gz")
    cases = load(records / "cases.json.gz")
    by = index(data["sample"], "sample_id")
    counts, flat = errors(data)
    families, metrics, replaced = probe(panel)
    review = Counter(r["review"] for r in by.values())
    check(review == {"author_identical": 1240, "independent_ai": 760} and sum(replaced.values()) == 288,
          "Unexpected annotation cohorts")
    nref = check_references(reference, data["sample"], cases["figure"]) if reference else 0
    local = load(checked(private, manifest["private_sha256"])) if private else None
    if local:
        check({k: digest(v) for k, v in local["blind_units"].items()} ==
              {k: r["unit_digest"] for k, r in by.items()}, "Private error inputs")
        check({k: digest(v) for k, v in local["judgments"].items()} ==
              {k: r["annotation_digest"] for k, r in by.items()}, "Private judgments")
        check({r["panel_id"]: digest(r) for r in local["panel"]} ==
              {r["panel_id"]: r["panel_digest"] for r in panel}, "Private probe panel")
    body = tex.read_text(encoding="utf-8") if tex else None
    case_results = check_cases(cases, by, body, local)
    matched = check_tables(body, counts, families, metrics) if tex else []
    structure = summaries(load(records / "structure.json.gz"))
    if tex:
        matched += check_printed(body, structure)
    receipt = dict(status="PASS", manifest_sha256=file_hash(records / "manifest.json"),
                   heldout_contract=CONTRACT, eligible={t: len(v) for t, v in data["pools"].items()},
                   errors=len(flat), targets=sum(len(r["groups"]) for r in by.values()), reviews=dict(review),
                   probe_pairs=len(panel), endpoints=2 * len(panel), replaced_by_split=dict(replaced),
                   probe_predictions=len(panel) * len(SEEDS) * len(SYSTEMS), case_ids={k: v["id"] for k, v in case_results.items()},
                   figure_id=FIG_ID, reference_errors=nref, private_checked=bool(local),
                   structural_test_ids=sum(TASKS.values()), training_histories=len(SEEDS)*3,
                   manuscript_tables=matched, manuscript_cases_checked=bool(tex), manuscript_sha256=file_hash(tex) if tex else None)
    out.mkdir(parents=True, exist_ok=False)
    percentages = {t: {k: str(percent(c[k], c["n"])) for k in (*ISSUES, "representation_and_local")}
                   for t, c in counts.items()}
    save(out / "tables.json", dict(errors=counts, error_percent=percentages, probe_families=families,
                                   probe_metrics=metrics, metrics=METRICS, structure=structure))
    write_csv(out / "errors-by-id.csv", ["sample_id", "split", "example_id", "gold", "prediction", "review", *ISSUES], flat)
    save(out / "cases.json", dict(errors=case_results, figure=cases["figure"]))
    write_csv(out / "targets-by-id.csv",
              ["sample_id", "example_id", "target", "expressibility", "selected_index", "relation", "source_atom",
               "acceptable_choice_indices", "supporting_source_ids", "overlapping_flags"],
              ([r["sample_id"], r["example_id"], g["target"], g["kind"], g["choice"], *g["actions"][g["choice"]],
                json.dumps(g["accepted"] if g["kind"] == "O" else []), json.dumps(g["accepted"] if g["kind"] == "M" else []),
                g["overlap"]] for r in data["sample"] for g in r["groups"]))
    write_csv(out / "probe-by-id.csv",
              ["split", "panel_id", "candidate_id", "replacement", "family", "gold", "system", "seed", "prediction"],
              ([r["task"], r["panel_id"], r["candidate_id"], int(r["replacement"]), r["family"], r["relation"], m, s, v[0]]
               for r in panel for m in SYSTEMS for s, v in zip(SEEDS, r["outputs"][m])))
    if local:
        save(out / "examples-local.json.gz", dict(figure=local["figure"], errors={k:dict(
            unit=local["blind_units"][v["sample_id"]], judgment=local["judgments"][v["sample_id"]])
            for k,v in case_results.items()}))
    save(out / "verified.json", receipt)
    with (out / "REPORT.md").open("x", encoding="utf-8") as f:
        f.write("# Chapter 5 diagnostics\n\n| Split | Eligible errors | Audited | Representation | Multi-source | Local action | Other/uncertain |\n")
        f.write("|---|---:|---:|---:|---:|---:|---:|\n")
        for t, c in counts.items():
            n = len(data["pools"][t]) if t != "all" else sum(receipt["eligible"].values())
            values = ["%d (%s%%)" % (c[k], percentages[t][k]) for k in ISSUES]
            f.write("| " + " | ".join(map(str, (t,n,c["n"],*values))) + " |\n")
        f.write("\nProbe: %d predictions on %d pairs, including %d replacement pairs. " %
                (receipt["probe_predictions"], len(panel), sum(replaced.values())))
        f.write("Eight error cases, one held-out figure, and the structural records for %d test IDs.\n\n" % sum(TASKS.values()))
        f.write("Manuscript tables compared: %s.\n" % (", ".join(matched) if tex else "none (no --tex)"))
    print("PASS: %s errors, %s probe predictions, %s cases and Figure 5.1; %s printed tables checked." %
          (len(flat), receipt["probe_predictions"], len(case_results), len(matched)))
    return receipt


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--records", type=Path, default=ROOT / "data/audit")
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--tex", type=Path)
    p.add_argument("--reference", type=Path)
    p.add_argument("--private", type=Path)
    a = p.parse_args()
    run(a.records, a.out, a.tex, a.reference, a.private)
