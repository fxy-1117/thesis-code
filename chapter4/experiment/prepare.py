"""Export local AMRs, neural outputs and separate verification records from the thesis archives."""
import argparse
import csv
from pathlib import Path
from shutil import copyfile

from chapter3.bundle import file_hash, load, save, tree_hash
from .inputs import CHOICE, DERIVED, ROOT, TASKS, candidates, check, key


def csvrows(path):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def prepare(thesis, archived, dest):
    dest.mkdir(parents=True, exist_ok=False)
    inputs = thesis / "chapter5-code/inputs"
    maxsat = thesis / "tools/translator-a1-maxsat-test/test-run-01"
    derived = thesis / "chapter5-code/runs/a1-hard-sat-20261119-02"
    supplied = thesis / "chapter3-code/thesis-results/a1-supplied-selection-20261119-01"
    pins = load(inputs / "manifest.json")["input_hashes"]
    provenance, direct, reference, grids = {}, {}, {}, {}

    def source(path):
        digest = file_hash(path)
        root = thesis if thesis in path.parents else archived
        provenance[str(path.relative_to(root).as_posix())] = digest
        return path

    for task in TASKS:
        for split in (("dev", "test") if task in DERIVED else ("test",)):
            name = task + "-" + split + ".json.gz"
            path = source(inputs / name)
            check(file_hash(path) == pins[name], "Raw archive: " + name)
            obj = load(path)
            meta = csvrows(ROOT / "data/split_metadata" / task / (split + ".csv"))
            check(len(meta) == len(obj["rows"]), "Split length: " + name)
            rows = []
            for i, (r, m) in enumerate(zip(obj["rows"], meta)):
                for col in ("sample_id", "row_index", "gold", "candidate1_id", "candidate2_id"):
                    if col in m:
                        check(str(r[col]) == m[col], name + " " + col)
                check(r["row_index"] == i, name + " order")
                cols = ("sample_id", "gold", "premise", "claim", "candidate1", "candidate2", "source_components")
                rows.append({k:r[k] for k in cols if k in r})
            check({t.strip() for r in rows for src, tgt in candidates(task, r) for t in [*src, tgt]}
                  == set(obj["raw_amr"]), name + " statement inventory")
            save(dest / name, dict(rows=rows, raw_amr=obj["raw_amr"]))
        ids = [(str(r["sample_id"]), int(r["gold"])) for r in rows]
        ref = reference[task] = {}
        for r in csvrows(source(maxsat / (task + "-paired.csv"))):
            if r["method"] not in ("Top-Link", "PWAL"):
                continue
            i = int(r["row_index"])
            check((r["sample_id"], int(r["gold"])) == ids[i], task + " solver identity")
            check(int(r["k"]) == (1 if r["method"] == "Top-Link" else 100), task + " K")
            ref.setdefault(r["method"] + ":" + r["seed"], []).append(
                [*ids[i], CHOICE[int(r["new_pred"])], *[float(r[k]) if r[k] else None for k in ("new_rho_a","new_rho_b")]])
        base = derived if task in DERIVED else supplied
        hr = csvrows(source(base / (task + "-test.csv")))
        check([(r["sample_id"], CHOICE.index(r["gold"])) for r in hr] == ids, task + " Hard-SAT identity")
        ref["Hard-SAT"] = [[*identity, r["decision"], r["left"], r["right"]] for identity, r in zip(ids, hr)]
        if task in DERIVED:
            grid = csvrows(source(base / (task + "-dev-grid.csv")))
            grids[task] = [[float(r["tau_m"]), float(r["tau_c"])] +
                           [int(r[k]) for k in ("correct","wrong","ties","invalid")] for r in grid]
        family = task if task in ("idebate","aae2") else "core"
        dr = csvrows(source(archived / ("v1834_" + family + "_main_20260726") / task / "predictions/direct_nli.csv"))
        check([(r["sample_id"], int(r["gold"])) for r in dr] == ids, task + " Direct NLI identity")
        ref["Direct NLI"] = [[*identity, CHOICE[int(r["prediction"])]] for identity, r in zip(ids, dr)]
        for row, r in zip(rows, dr):
            for j, (src,tgt) in enumerate(candidates(task, row), 1):
                prefix = "candidate%d_" % j
                k = key(" ".join(src), tgt)
                check(k == r[prefix+"pair_sha256"], task + " sentence pair")
                probs = [float(r[prefix+"p_"+label]) for label in ("entailment","neutral","contradiction")]
                check(direct.setdefault(k, probs) == probs, "Conflicting Direct NLI scores")
        print("Imported", task, len(ids), flush=True)

    lock = load(source(supplied / "dev-lock.json"))["selected"]
    save(dest / "supplied-thresholds.json", {t:[lock[t]["tau_m"],lock[t]["tau_c"]] for t in TASKS[:2]})
    save(dest / "direct-scores.json.gz", direct)
    atom = source(maxsat / "atom-scores.json.gz")
    copyfile(atom, dest / "atom-scores.json.gz")
    save(dest / "reference.json.gz", dict(test=reference, dev_grids=grids))
    meta = load(source(maxsat / "neural.json"))
    check(meta["batch"] == 32 and meta["precision"] == "FP32" and meta["tf32"] is False, "Atom NLI protocol")
    save(dest / "manifest.json", dict(files={p.name:file_hash(p) for p in sorted(dest.iterdir())},
         translator_sha256=tree_hash(ROOT.parent / "chapter3/amr_translator"), atom_nli=meta, sources=provenance))


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--thesis", type=Path, required=True)
    ap.add_argument("--direct-archive", type=Path, required=True)
    ap.add_argument("--out", type=Path, default=ROOT / "data/local")
    a = ap.parse_args()
    prepare(a.thesis.resolve(), a.direct_archive.resolve(), a.out.resolve())
