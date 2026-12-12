"""Reproduce the sentence-relation and supplied-candidate experiments."""
import argparse
from collections import Counter
from contextlib import ExitStack
from hashlib import sha256
from math import fsum
import os
from pathlib import Path

from .amr_translator import translate, verify_resources
from .amr_translator.primitives import AMRTripleConversionError
from .bundle import file_hash, load, rows_hash, save, tree_hash, write_csv
from .hard_sat import case_label, classify, decision, join_statements, prepare_case
from .scores import frozen_scores, ScoreTable

HERE = Path(__file__).resolve().parent
GRID = [(i / 20, j / 20) for i in range(21) for j in range(21)]
LABELS = ("ent", "con", "neu", "invalid")
OUTCOMES = ("Correct", "Wrong", "Tie", "Invalid")


def check(actual, expected, name):
    if actual != expected:
        raise ValueError("%s: got %s; expected %s" % (name, actual, expected))


def translate_split(data):
    frames = []
    for raw in data["amrs"]:
        try:
            f = translate(raw)
            frames.append(dict(formula_ast=f["formula_ast"], atoms=[
                {"id": a["id"], "verbalization": a["verbalization"]} for a in f["atoms"]]))
        except AMRTripleConversionError:
            frames.append(None)
    return frames, data["rows"]


def nli_metrics(cm):
    n = sum(map(sum, cm))
    right = sum(cm[i][i] for i in range(3))
    recall, f1 = [], []
    for i, row in enumerate(cm):
        tp = row[i]
        n_pred = sum(r[i] for r in cm)
        p = tp / n_pred if n_pred else 0.
        r = tp / sum(row) if sum(row) else 0.
        recall.append(r)
        f1.append(2 * p * r / (p + r) if p + r else 0.)
    return dict(n=n, correct=right, accuracy=right/n, macro_f1=fsum(f1)/3,
                invalid=sum(r[3] for r in cm), recalls=dict(zip(LABELS[:3], recall)), confusion=cm)


def nli_dev(read_input, out, reference, score):
    lock, grids = {}, {}
    for task in ("snli", "mnli", "sick"):
        name = task + "-dev"
        frames, rows = translate_split(read_input(name + ".json.gz"))
        expected = reference[task]
        ids = rows_hash(r[:2] for r in rows)
        check(ids, expected["id_gold"], name + " ordered IDs and labels")
        matrices = [[[0] * 4 for _ in range(3)] for _ in GRID]
        predictions = [bytearray() for _ in GRID]
        for _, gold, p, h in rows:
            case = prepare_case(frames[p], frames[h], *score)
            g, memo = LABELS.index(gold), {}
            for (tm, tc), cm, preds in zip(GRID, matrices, predictions):
                label = LABELS.index(case_label(case, tm, tc, verify=True, memo=memo).lower())
                cm[g][label] += 1
                preds.append(label)
        signature = rows_hash([tm, tc, cm] for (tm, tc), cm in zip(GRID, matrices))
        check(signature, expected["confusions"], name + " grid")
        decisions = sha256(b"".join(predictions)).hexdigest()
        check(decisions, expected["predictions"], name + " per-ID predictions at all thresholds")
        grid = [dict(tau_m=tm, tau_c=tc, **nli_metrics(cm)) for (tm, tc), cm in zip(GRID, matrices)]
        best = min(grid, key=lambda m: (-m["macro_f1"], -m["accuracy"], m["tau_m"], m["tau_c"]))
        lock[task] = [best["tau_m"], best["tau_c"]]
        check(lock[task], expected["thresholds"], name + " selected thresholds")
        grids[name] = dict(n=len(rows), points=len(grid), sha256=signature, id_gold_sha256=ids,
                           predictions_sha256=decisions, selected=best,
                           max_f1_ties=sum(m["macro_f1"] == best["macro_f1"] for m in grid))
        save(out / (name + "-grid.json.gz"), grid)
        selected = predictions[GRID.index(tuple(lock[task]))]
        write_csv(out / (name + "-selected.csv"), ["id", "gold", "prediction"],
                  ([r[0], r[1], LABELS[label]] for r, label in zip(rows, selected)))
        print("Development grid matched:", name, lock[task], flush=True)
    save(out / "nli-thresholds.json", lock)
    return load(out / "nli-thresholds.json"), grids


def nli_heldout(read_input, out, reference, score, lock):
    results = {}
    for task in ("snli", "mnlim", "mnlimm", "sick"):
        name = task + "-test"
        tm, tc = lock["mnli" if task.startswith("mnli") else task]
        check([tm, tc], reference[name]["thresholds"], name + " development lock")
        frames, rows = translate_split(read_input(name + ".json.gz"))
        cm, predicted, invalid = [[0] * 4 for _ in range(3)], [], Counter()
        for i, (key, gold, p, h) in enumerate(rows, 1):
            case = prepare_case(frames[p], frames[h], *score)
            label = case_label(case, tm, tc, verify=True).lower()
            if label == "invalid":
                if case is None:
                    invalid["translation"] += 1
                elif classify(case["source_cnf"], [], verify=True) == "Invalid":
                    invalid["source"] += 1
                else:
                    invalid["linked_base"] += 1
            cm[LABELS.index(gold)][LABELS.index(label)] += 1
            predicted.append([key, gold, label])
            if i % 2500 == 0:
                print(name, i, "/", len(rows), flush=True)
        check(rows_hash(predicted), reference[name]["rows"], name + " per-ID predictions")
        check(cm, reference[name]["confusion"], name + " confusion matrix")
        write_csv(out / (name + ".csv"), ["id", "gold", "prediction"], predicted)
        results[task] = dict(**nli_metrics(cm), thresholds=[tm, tc], invalid_reasons=dict(invalid))
        print("All predictions matched:", name, len(rows), flush=True)
    return results


def candidate_cases(data, score):
    frames, rows = translate_split(data)
    cases = []
    for key, gold, p, a, b, h in rows:
        pair = [prepare_case(join_statements([frames[p], frames[w]]), frames[h], *score) for w in (a, b)]
        cases.append((key, gold, *pair, {}, {}))
    return cases


def select(cases, tm, tc, return_rows=False):
    counts, rows = Counter(), []
    for key, gold, a, b, first, second in cases:
        la = case_label(a, tm, tc, verify=True, memo=first)
        lb = case_label(b, tm, tc, verify=True, memo=second)
        pred = decision(la, lb)
        result = pred if pred in ("Tie", "Invalid") else "Correct" if pred == gold else "Wrong"
        counts[result] += 1
        if return_rows:
            rows.append([key, gold, la, lb, pred, result])
    return [counts[k] for k in OUTCOMES], rows


def selection_experiment(read_input, out, reference, score):
    lock, grids, results = {}, {}, {}
    header = ["sample_id", "gold", "left", "right", "decision", "outcome"]
    for task in ("arct", "anli"):
        name = task + "-dev"
        cases = candidate_cases(read_input(name + ".json.gz"), score)
        grid = [[tm, tc] + select(cases, tm, tc)[0] for tm, tc in GRID]
        check(rows_hash(grid), reference[task + "-grid"], name + " grid")
        tm, tc = min(grid, key=lambda r: (-r[2], r[0], r[1]))[:2]
        _, rows = select(cases, tm, tc, True)
        check(rows_hash(rows), reference[name], name + " per-ID decisions")
        write_csv(out / (name + "-grid.csv"), ["tau_m", "tau_c", *OUTCOMES], grid)
        write_csv(out / (name + "-selected.csv"), header, rows)
        lock[task] = [tm, tc]
        grids[name] = dict(n=len(cases), points=len(grid), sha256=rows_hash(grid))
        print("Development grid matched:", name, lock[task], flush=True)
    save(out / "selection-thresholds.json", lock)
    lock = load(out / "selection-thresholds.json")
    check(lock, reference["thresholds"], "selection development lock")
    for task in ("arct", "anli"):
        name = task + "-test"
        cases = candidate_cases(read_input(name + ".json.gz"), score)
        (wins, wrong, ties, invalid), rows = select(cases, *lock[task], return_rows=True)
        check(rows_hash(rows), reference[name], name + " per-ID decisions")
        write_csv(out / (name + ".csv"), header, rows)
        n = len(rows)
        results[task] = dict(n=n, correct=wins, wrong=wrong, ties=ties, invalid=invalid,
                             strict=wins/n, eacc=(wins+ties/2)/n, tie_rate=ties/n, thresholds=lock[task],
                             tie_patterns=dict(Counter("both_ent" if r[2] == "Ent" else "neither_ent"
                                                       for r in rows if r[-1] == "Tie")))
        print("All candidate labels and decisions matched:", name, n, flush=True)
    return dict(development=grids, test=results)


def write_tables(path, report):
    with path.open("x", encoding="utf-8") as f:
        if "nli" in report:
            f.write("## 3.4.2 Development threshold selection\n\n"
                    "| Dev set | N | Match | Contradiction | Correct | Accuracy (%) | Macro-F1 (%) | Invalid |\n"
                    "|---|---:|---:|---:|---:|---:|---:|---:|\n")
            for task, record in report["nli"]["development"].items():
                r = record["selected"]
                f.write("| %s | %d | %.2f | %.2f | %d | %.2f | %.2f | %d |\n" %
                        (task, r["n"], r["tau_m"], r["tau_c"], r["correct"],
                         100*r["accuracy"], 100*r["macro_f1"], r["invalid"]))
        if "test" in report.get("nli", {}):
            f.write("\n## 3.4 Sentence relations\n\n| Split | N | Accuracy (%) | Macro-F1 (%) | Recall E / C / N (%) | Invalid |\n"
                    "|---|---:|---:|---:|---|---:|\n")
            for task, r in report["nli"]["test"].items():
                recalls = " / ".join("%.2f" % (100*r["recalls"][k]) for k in LABELS[:3])
                f.write("| %s | %d | %.2f | %.2f | %s | %d |\n" %
                        (task, r["n"], 100*r["accuracy"], 100*r["macro_f1"], recalls, r["invalid"]))
        if "selection" in report:
            f.write("\n## 3.5 Candidate selection\n\n| Task | N | Correct / wrong / tie / invalid | Strict (%) | Tie (%) | EAcc (%) |\n"
                    "|---|---:|---|---:|---:|---:|\n")
            for task, r in report["selection"]["test"].items():
                f.write("| %s | %d | %d / %d / %d / %d | %.2f | %.2f | %.2f |\n" %
                        (task, r["n"], r["correct"], r["wrong"], r["ties"], r["invalid"],
                         100*r["strict"], 100*r["tie_rate"], 100*r["eacc"]))


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--data", type=Path, default=HERE / "data/local")
    ap.add_argument("--out", type=Path, required=True, help="A new directory, never overwritten")
    ap.add_argument("--section", choices=("all", "nli-dev", "nli", "selection"), default="all")
    mode = ap.add_mutually_exclusive_group()
    mode.add_argument("--scores", type=Path, help="Override the default score caches; must cover all requested sections")
    mode.add_argument("--record-scores", type=Path, help="Write the calls to the pinned neural models into a new score file")
    ap.add_argument("--neural-db", type=Path, help="Read-only verified score/embedding database for recording")
    ap.add_argument("--cosine-db", type=Path, help="Read-only reference cosine database for recording")
    args = ap.parse_args()
    if args.record_scores is None and (args.neural_db or args.cosine_db):
        ap.error("The source databases are used only with --record-scores")
    if args.record_scores is not None and args.record_scores.exists():
        ap.error("Refusing to overwrite a score file")
    os.environ.update(HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1", TOKENIZERS_PARALLELISM="false",
                      OMP_NUM_THREADS="1", MKL_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1")
    verify_resources()
    manifest = load(HERE / "manifest.json")
    check(tree_hash(HERE / "amr_translator"), manifest["translator_tree_sha256"], "translator")
    def read_input(name):
        path = args.data / name
        check(file_hash(path), manifest["inputs"][name], name)
        return load(path)
    args.out.mkdir(parents=True, exist_ok=False)
    report = {}
    with ExitStack() as stack:
        if args.record_scores:
            for name, path in (("neural_db", args.neural_db), ("cosine_db", args.cosine_db)):
                if path:
                    check(file_hash(path), manifest[name], name)
            cosine, nli, stats = stack.enter_context(frozen_scores(args.neural_db, args.cosine_db))
            table = ScoreTable()
            record = table.record(cosine, nli)

        def scores_for(stage, default_path, expected_hash):
            if args.record_scores:
                return record
            path = args.scores or default_path
            digest = file_hash(path)
            if not args.scores:
                check(digest, expected_hash, path.name)
            cached = ScoreTable.read(path)
            report.setdefault("neural", dict(mode="replay", tables={}))["tables"][stage] = dict(
                sha256=digest, cosine_pairs=len(cached.sim), directional_nli_pairs=len(cached.rel))
            return cached.cosine, cached.nli

        if args.section in ("all", "nli", "nli-dev"):
            dev_cache = "nli-dev-scores.json.gz"
            lock, grids = nli_dev(read_input, args.out, manifest["nli_dev"],
                                  scores_for("nli-dev", args.data / dev_cache, manifest["inputs"][dev_cache]))
            report["nli"] = dict(development=grids)
        if args.section != "nli-dev":
            ref = read_input("reference.json")
            score = scores_for("evaluation", HERE / "data/scores.json.gz", manifest["scores"])
            if args.section in ("all", "nli"):
                report["nli"]["test"] = nli_heldout(read_input, args.out, ref["nli"], score, lock)
            if args.section in ("all", "selection"):
                report["selection"] = selection_experiment(read_input, args.out, ref["selection"], score)
        if args.record_scores:
            table.write(args.record_scores)
            report["neural"] = dict(mode="record", fresh=dict(stats), sha256=file_hash(args.record_scores),
                                    cosine_pairs=len(table.sim), directional_nli_pairs=len(table.rel))
    write_tables(args.out / "tables.md", report)
    save(args.out / "verified.json", dict(status="PASS", **report))


if __name__ == "__main__":
    main()
