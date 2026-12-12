"""Coverage and workload from saved Hamming-1 inventories, not new solver runs."""
from collections import Counter, defaultdict
from math import ceil
from statistics import mean, median, stdev

from .audit import LABELS, SEEDS, TASKS, check, index

FIELDS = ("source_atom_count", "target_atom_count", "atom_cartesian_product", "compatible_pairs",
          "hamming1_worlds", "log10_theoretical_worlds")


def extract(thesis, heldout, gate, pin):
    from chapter3.bundle import load
    from .prepare_audit import jsonl
    from .inputs import CONTRACT, dataset
    test, train = {}, []
    for t in TASKS:
        where = heldout/"diagnostics"/t
        meta = load(pin(where/"summary.json"))
        items = jsonl(pin(where/"per_example.jsonl", meta["per_example_sha256"]))
        check(len(index(items, "id")) == TASKS[t] and meta["status"] == "PASS", t)
        by_seed = {}
        for seed in SEEDS:
            d = heldout/"main"/("seed%d" % seed)/t/"hard_latent"
            result = load(pin(d/"result.json"))
            check(result["checkpoint_sha256"] == gate["models"][dataset(t)][str(seed)]["sha256"], t)
            by_seed[seed] = index(jsonl(pin(d/"predictions.jsonl", result["predictions_sha256"])), "id")
        test[t] = []
        for x in items:
            states = []
            for seed in SEEDS:
                y, p = x["seeds"][str(seed)], by_seed[seed].pop(x["id"])
                check((p["gold"], p["prediction"], p["invalid"]) == (x["gold"], y["prediction"], y["invalid"]) and
                      y["invalid"] == (y["prediction"] == "invalid"), x["id"])
                states.append([y["prediction"], y["gold_reachable"]])
            test[t].append([x["id"], x["gold"], [x[f] for f in FIELDS] if x["representation_available"] else None, states])
        check(not any(by_seed.values()), t + " leftover predictions")
    cov = load(pin(heldout/"diagnostics/training-coverage.json"))
    check(cov["main_inputs_sha256"] == CONTRACT, "Training coverage provenance")
    for r in cov["runs"]:
        # The archive records absolute paths; keep only the project-relative path.
        relative = r["training_log"].replace("\\", "/").rsplit("/Thesis/", 1)[1]
        log = load(pin(thesis/relative, r["training_log_sha256"]))
        n = r["training_examples"]
        check(log["inventory"]["selected_train"] == n and log["best_epoch"] == r["selected_epoch"] and
              [e["active_train_examples"] for e in log["history"]] == r["reachable_by_epoch"] and
              r["checkpoint_sha256"] == gate["models"][r["dataset"]][str(r["seed"])]["sha256"], relative)
        train.append([r["dataset"], r["seed"], n, r["selected_epoch"], r["reachable_by_epoch"]])
    return dict(test=test, training=train, fields=FIELDS)


def summaries(data):
    def ms(values):
        return [mean(values), stdev(values)]

    buckets, workload, overall, training = {}, {}, {}, {}
    check(tuple(data["fields"]) == FIELDS and set(data["test"]) == set(TASKS), "Structural record schema")
    for t, rows in data["test"].items():
        check(len({r[0] for r in rows}) == len(rows) == TASKS[t], t)
        groups = defaultdict(list)
        available = []
        for eid, gold, features, states in rows:
            check(gold in LABELS and len(states) == len(SEEDS) and eid.startswith(t+":"), eid)
            if features is None:
                check(all(s == ["invalid", False] for s in states), eid)
                group = "unavailable"
            else:
                n = features[1]
                group = str(n) if n <= 2 else "3-4" if n <= 4 else "5-8" if n <= 8 else ">=9"
                available.append(features)
            groups[group].append((gold, states))
        buckets[t] = {}
        for group, items in groups.items():
            acc, f1, reachable, invalid = [], [], [], []
            for seed_idx in range(len(SEEDS)):
                c = Counter((gold, st[seed_idx][0]) for gold, st in items)
                class_f1 = []
                for l in LABELS:
                    denom = sum(v for (g,p),v in c.items() if l==g) + sum(v for (g,p),v in c.items() if l==p)
                    class_f1.append(200*c[l,l]/denom if denom else 0)
                acc.append(100*sum(c[l,l] for l in LABELS)/len(items))
                f1.append(mean(class_f1))
                reachable.append(100*sum(st[seed_idx][1] for _,st in items)/len(items))
                invalid.append(sum(v for (_,p),v in c.items() if p=="invalid"))
            check(len(set(invalid)) == 1, (t, group, "Invalid varies by seed"))
            buckets[t][group] = [len(items), *ms(acc), *ms(f1), *ms(reachable), invalid[0]]
        workload[t] = {}
        for name, values in zip(FIELDS, zip(*available)):
            v = sorted(values)
            workload[t][name] = [mean(v), median(v), v[ceil(.95 * len(v))-1]]
        overall[t] = ms([100*sum(r[3][i][1] for r in rows)/len(rows) for i in range(len(SEEDS))])
    for d in ("snli", "mnli", "sick"):
        runs = [r for r in data["training"] if r[0] == d]
        check(sorted(r[1] for r in runs) == list(SEEDS), d)
        training[d] = [*ms([100*r[4][0]/r[2] for r in runs]), *ms([100*r[4][r[3]-1]/r[2] for r in runs])]
    return dict(buckets=buckets, workload=workload, overall_coverage=overall, training=training)


def check_printed(body, stats):
    from .audit_print import NAMES, cells, numbers, table
    keys = ["target-atom-complexity", "training-coverage", "representation-workload"]
    pending = {(t, k) for t, groups in stats["buckets"].items() for k in groups}
    for line in table(body, keys[0]).splitlines():
        r = cells(line)
        if len(r) != 7 or r[0] == "Data":
            continue
        if r[0]:
            t = NAMES[r[0]]
        k = ">=9" if r[1] == r"$\geq9$" else r[1]
        pending.remove((t, k))
        numbers(" ".join(r[2:]).replace(",",""), stats["buckets"][t][k])
    check(not pending, keys[0])
    seen = set()
    for line in table(body, keys[1]).splitlines():
        r = cells(line)
        if r[0].lower() in stats["training"]:
            d = r[0].lower()
            check(d not in seen, d)
            seen.add(d)
            numbers(" ".join(r[1:]), stats["training"][d])
    check(seen == set(stats["training"]), keys[1])
    rows = [cells(line) for line in table(body, keys[2]).splitlines() if "&" in line]
    check([NAMES[x] for x in rows[0][1:]] == list(TASKS) and len(rows) == 1 + len(FIELDS), keys[2])
    names = [r"Premise atoms $|\mathcal A_P|$", r"Hypothesis atoms $|\mathcal A_H|$", r"$|\mathcal A_P||\mathcal A_H|$",
             "Candidate pairs", r"$|\Wlocal|$", r"$\log_{10}|\mathcal W|$"]
    for row, f, name in zip(rows[1:], FIELDS, names):
        check(row[0] == name and len(row) == 1+len(TASKS), keys[2])
        for cell, t in zip(row[1:], TASKS):
            numbers(cell, stats["workload"][t][f])
    return keys
