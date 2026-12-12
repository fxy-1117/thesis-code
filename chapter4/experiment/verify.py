"""Compare main-run outputs to the frozen item-level thesis records."""
import argparse
from collections import defaultdict
import csv
from decimal import Decimal, ROUND_HALF_UP
from math import isfinite
from pathlib import Path
from statistics import mean, stdev

from chapter3.bundle import file_hash, load, save, write_csv
from .inputs import CHOICE, DERIVED, ROOT, SEEDS, TASKS, TEST_N, check, checked
from .score_reference import main_scores

METHODS = ("Hard-SAT","Top-Link","PWAL","Direct NLI")
METRICS = ("strict","eacc","tie")
ATOL = 1e-12


def read_csv(path):
    with path.open(encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def metrics(choices, gold):
    n = len(gold)
    wins = sum(a==b for a,b in zip(choices,gold))
    ties = choices.count("Tie")
    return dict(strict=100*wins/n,eacc=100*(wins+ties/2)/n,tie=100*ties/n)


def score_error(value, wanted):
    if value is None or wanted is None:
        return int(value is not wanted), None
    check(isfinite(value) and isfinite(wanted), "Nonfinite resistance")
    error = abs(value - wanted)
    return int(error > ATOL), error


def percent(x):
    return str(Decimal(str(x)).quantize(Decimal("0.01"), rounding=ROUND_HALF_UP))


def verify(data, run, out, archived_float=False):
    parts = {p:load(run/p/"completed.json") for p in ("maxsat","direct","hard-sat")}
    check(parts["maxsat"]["k"]==100 and parts["maxsat"]["seeds"]==list(SEEDS), "PWAL seed/budget mismatch")
    ref = load(checked(data,"reference.json.gz"))
    if not archived_float:
        main_scores(ref["test"])
    out.mkdir(parents=True,exist_ok=False)
    comparisons, aggregates, diffs, audits = [], [], [], {}
    for t in DERIVED:
        grid = [[float(r["tau_m"]),float(r["tau_c"]),*[int(r[k]) for k in ("correct","wrong","ties","invalid")]]
                for r in read_csv(run/"hard-sat"/(t+"-dev-grid.csv"))]
        check(len(grid)==441 and grid==ref["dev_grids"][t], t+" Hard-SAT development grid")
    for t in TASKS:
        groups = defaultdict(list)
        for r in read_csv(run/"maxsat"/(t+".csv")):
            groups[r["method"]+":"+r["seed"]].append(r)
        groups["Hard-SAT"] = read_csv(run/"hard-sat"/(t+".csv"))
        groups["Direct NLI"] = read_csv(run/"direct"/(t+".csv"))
        keys = ["Hard-SAT","Top-Link:0", *["PWAL:"+str(s) for s in SEEDS], "Direct NLI"]
        check(set(keys)==set(groups)==set(ref["test"][t]), t+" missing/extra methods or seeds")
        info = audits[t] = {}
        for name in keys:
            method, _, seed = name.partition(":")
            rows, control = groups[name], ref["test"][t][name]
            ids = [(r["id"],r["gold"]) for r in rows]
            check(len(rows)==len({i for i,g in ids})==TEST_N[t], t+" row count "+name)
            check(ids==[(c[0],CHOICE[c[1]]) for c in control], t+" ID, order or gold "+name)
            old, new, gold = [], [], []
            audit = info.setdefault(method,dict(rows=0,choice_mismatches=0,candidate_label_mismatches=0,
                      resistance_mismatches=0,numeric_resistances=0,undefined_resistances=0,max_abs_difference=0.))
            for r,c in zip(rows,control):
                truth,pred,expected = r["gold"],r["choice"],c[2]
                check(pred in CHOICE and expected in CHOICE,t+" invalid choice code")
                old.append(expected); new.append(pred); gold.append(truth)
                err = int(pred!=expected)
                audit["rows"]+=1; audit["choice_mismatches"]+=err
                rb = [None]*4
                for j,col in enumerate(("rho_a","rho_b")):
                    if col not in r:
                        continue
                    got = float(r[col]) if r[col] else None
                    want = c[3+j]
                    check((got is None)==(pred=="Invalid") and (want is None)==(expected=="Invalid"),
                          t+" inconsistent Invalid/score "+r["id"])
                    mismatch,delta = score_error(got,want)
                    audit["resistance_mismatches"]+=mismatch
                    err+=mismatch
                    audit["undefined_resistances" if delta is None else "numeric_resistances"]+=1
                    audit["max_abs_difference"]=max(audit["max_abs_difference"],delta or 0.)
                    rb[2*j:2*j+2]=[want,got]
                labels = [None]*4
                if method=="Hard-SAT":
                    mismatch=int([r["left"],r["right"]]!=c[3:])
                    audit["candidate_label_mismatches"]+=mismatch; err+=mismatch
                    labels=[c[3],r["left"],c[4],r["right"]]
                record=[t,r["id"],truth,method,seed,expected,pred,*rb,*labels]
                comparisons.append(record)
                if err:
                    diffs.append(record)
            aggregates.append([t,method,seed,metrics(old,gold),metrics(new,gold)])
    header=["dataset","id","gold","method","seed","thesis_choice","packaged_choice",
            "thesis_rho_a","packaged_rho_a","thesis_rho_b","packaged_rho_b",
            "thesis_label_a","packaged_label_a","thesis_label_b","packaged_label_b"]
    write_csv(out/"paired.csv",header,comparisons)
    write_csv(out/"differences.csv",header,diffs)
    write_csv(out/"per-seed.csv",["dataset","method","seed",*["thesis_"+k for k in METRICS],
              *["packaged_"+k for k in METRICS]],
              ([t,m,s,*[before[k] for k in METRICS],*[after[k] for k in METRICS]] for t,m,s,before,after in aggregates))
    summary = []
    for t in TASKS:
        for m in METHODS:
            group = [r for r in aggregates if r[:2]==[t,m]]
            vals=[[r[i][k] for r in group] for i in (3,4) for k in METRICS]
            summary.append([t,m,TEST_N[t],*[mean(v) for v in vals],
                            *[(stdev(v) if len(v)>1 else 0.) for v in vals[3:]]])
    write_csv(out/"main-table.csv",["dataset","method","n",*["thesis_"+k for k in METRICS],
              *["packaged_"+k for k in METRICS],*["packaged_sd_"+k for k in METRICS]],summary)
    lines=["# Main results: packaged replay vs thesis", "",
           "| Dataset | Method | N | Thesis: Strict / EAcc / Tie (%) | Replay: Strict / EAcc / Tie (%) | Choices changed |",
           "|---|---|---:|---|---|---:|"]
    for t,m,n,*v in summary:
        fmt=lambda values:" / ".join(percent(x) for x in values)
        lines.append("| %s | %s | %d | %s | %s | %d |"%(t,m,n,fmt(v[:3]),fmt(v[3:6]),audits[t][m]["choice_mismatches"]))
    lines.extend(["","PWAL: mean of ten seeds, K=100. Invalid stays in the denominator and receives no tie credit.",
        "The paired CSV includes both resistance scores per candidate pair and seed; blanks denote Invalid.",
        "No ablation or runtime evaluation was run."])
    with (out/"REPORT.md").open("x",encoding="utf-8") as f:
        f.write("\n".join(lines)+"\n")
    save(out/"verified.json",dict(status="PASS" if not diffs else "MISMATCH",rows=len(comparisons),
         differences=len(diffs),resistance_atol=ATOL,counts=audits,inputs_sha256=file_hash(data/"manifest.json"),
         hard_scores=load(data/"hard-cache.json")["sha256"],thresholds=parts["hard-sat"]["thresholds"]))
    check(not diffs,"Mismatches: see "+str(out/"differences.csv"))
    print("PASS:",len(comparisons),"ID/method/seed choices")


if __name__ == "__main__":
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--data",type=Path,default=ROOT/"data/local")
    ap.add_argument("--run",type=Path,required=True)
    ap.add_argument("--out",type=Path)
    ap.add_argument("--archived-float",action="store_true",help="Verify an unmodified earlier run against its own scores.")
    a=ap.parse_args()
    verify(a.data,a.run,a.out or a.run/"verification",a.archived_float)
