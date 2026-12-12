"""Chapter 3 Hard-SAT for the five pairwise tasks."""
import argparse
import logging
import os
from pathlib import Path

from chapter3.bundle import file_hash, load, save, write_csv
from chapter3.hard_sat import join_statements, prepare_case
from chapter3.reproduce import GRID, select
from chapter3.scores import BGE, NLI, ScoreTable, frozen_scores
from .inputs import CHOICE, DERIVED, ROOT, TASKS, candidates, check, checked, cohort, translate_all


def cases(data, task, split, score):
    obj = cohort(data,task,split)
    frames = translate_all(obj["raw_amr"])
    for r in obj["rows"]:
        pair = [prepare_case(join_statements([frames[s.strip()] for s in src]), frames[tgt.strip()], *score)
                for src,tgt in candidates(task,r)]
        yield (r["sample_id"], CHOICE[r["gold"]], *pair, {}, {})


def hard(data, out, shared_scores):
    meta = load(data/"hard-cache.json")
    path = data/"hard-derived.json.gz"
    check(file_hash(path)==meta["sha256"]==load(ROOT/"manifest.json")["hard_scores_sha256"],
          "Derived Hard-SAT scores")
    table = ScoreTable.read(path)
    scores = table.cosine, table.nli
    lock = load(checked(data,"supplied-thresholds.json"))
    for task in DERIVED:
        rows = list(cases(data,task,"dev",scores))
        grid = [[tm,tc,*select(rows,tm,tc)[0]] for tm,tc in GRID]
        lock[task] = min(grid,key=lambda r:(-r[2],r[0],r[1]))[:2]
        write_csv(out/(task+"-dev-grid.csv"), ["tau_m","tau_c","correct","wrong","ties","invalid"],grid)
        print(task,"dev lock",lock[task],flush=True)
    save(out/"thresholds.json",lock)
    lock = load(out/"thresholds.json")
    check(file_hash(shared_scores)==load(ROOT.parent/"chapter3/manifest.json")["scores"], "Chapter 3 scores")
    shared = ScoreTable.read(shared_scores)
    for task in TASKS:
        test_score = scores if task in DERIVED else (shared.cosine,shared.nli)
        _, result = select(cases(data,task,"test",test_score), *lock[task], return_rows=True)
        write_csv(out/(task+".csv"), ["id","gold","left","right","choice","outcome"],result)
        print(task,"Hard-SAT",len(result),flush=True)
    return dict(thresholds=lock, derived_grid_points=len(GRID))


def record(data, neural_db, cosine_db):
    pins = load(ROOT.parent/"chapter3/manifest.json")
    for field,path in (("neural_db",neural_db),("cosine_db",cosine_db)):
        check(file_hash(path)==pins[field],field)
    path = data/"hard-derived.json.gz"
    if path.exists() or (data/"hard-cache.json").exists():
        raise FileExistsError("Refusing to replace recorded Hard-SAT scores")
    table = ScoreTable()
    with frozen_scores(neural_db,cosine_db) as (cosine,nli,stats):
        score = table.record(cosine,nli)
        for split in ("dev","test"):
            for task in DERIVED:
                count = sum(1 for _ in cases(data,task,split,score))
                print(task,split,count,"cosine",len(table.sim),"NLI",len(table.rel),flush=True)
        fresh = dict(stats)
    table.write(path)
    save(data/"hard-cache.json", dict(sha256=file_hash(path), cosine_pairs=len(table.sim),
         directional_nli_pairs=len(table.rel), fresh=fresh, models=[BGE,NLI],
         neural_db=pins["neural_db"],cosine_db=pins["cosine_db"]))


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="Record the derived-task Hard-SAT neural calls once.")
    ap.add_argument("--data",type=Path,default=ROOT/"data/local")
    ap.add_argument("--neural-db",type=Path,required=True)
    ap.add_argument("--cosine-db",type=Path,required=True)
    args = ap.parse_args()
    logging.getLogger("penman").setLevel(logging.ERROR)
    os.environ.update(HF_HUB_OFFLINE="1",TRANSFORMERS_OFFLINE="1",TOKENIZERS_PARALLELISM="false")
    record(args.data,args.neural_db,args.cosine_db)
