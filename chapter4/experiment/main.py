"""Five-task main results: Top-Link, PWAL at K=100, Direct NLI and Chapter 3 Hard-SAT."""
import argparse
from concurrent.futures import FIRST_COMPLETED, ProcessPoolExecutor, wait
from functools import lru_cache
import logging
from pathlib import Path

from pysat.solvers import Glucose3
from chapter3.amr_translator import validate_frame, verify_resources
from chapter3.bundle import load, save, tree_hash, write_csv
from chapter4.core import solver, worlds
from .inputs import CHOICE, IDENTITY, ROOT, SEEDS, TASKS, candidates, check, checked, cohort, key, translate_all


def build(task, index, row, frames, lookup):
    namespace, task_id, prefix, role = IDENTITY[task]
    segments = {}
    for side, (src, tgt) in zip("AB", candidates(task, row)):
        src = [s.strip() for s in src]
        tgt = tgt.strip()
        sf, tf = [frames[s] for s in src], frames[tgt]
        if tf is None or any(f is None for f in sf):
            return None
        segments[side] = [[dict(source_logic=sf, target_logic=tf, source_texts=src,
                                target_text=tgt, role=role.format(side))]]
    payload = dict(example_id="{}::{}::{}".format(prefix, row["sample_id"], index),
                   split="test", task_id=task_id, components=segments)
    return worlds.build_state(payload, namespace, 0, solver.TOPOLOGY, solver.fixed_config(alpha=1.),
                              lookup, validate_frame)


def evaluate_state(state):
    invalid = [("Top-Link", 0, "Invalid", None, None)] + [("PWAL", s, "Invalid", None, None) for s in SEEDS]
    if state is None or state["invalid"]:
        return invalid
    traces = [state["prepared"][side][0][0]["trace"] for side in "AB"]
    for trace in traces:
        with Glucose3(bootstrap_with=trace.source_clauses + trace.target_clauses) as sat:
            if not sat.solve():
                return invalid

    # Repeated draws of the same links on one trace have the same resistance.
    @lru_cache(None)
    def cached(side, links):
        return solver.solve_world_from_trace(traces[side], links)

    def solve(trace, links, world_id=0):
        return cached(0 if trace is traces[0] else 1, tuple(sorted(links)))

    try:
        top = []
        for trace in traces:
            world = solve(trace, solver.select_top_link_world(trace.rnli_candidate_links))
            check(not world.invalid, "Unscorable Top-Link world")
            group = solver.combine_segment_worlds([world], 1., 0)
            top.append(group.logical_tension / group.effective_max_tension - group.satisfaction_ratio)
        result = [("Top-Link", 0, CHOICE[solver.pairwise_prediction(*top)], *top)]
        for seed in SEEDS:
            components = worlds.sample_world_components(state, seed, 100, 1., solve=solve)
            v = worlds.evaluate_components(components, 1., 100)
            result.append(("PWAL", seed, CHOICE[v["pred"]], v["expected_rho_a"], v["expected_rho_b"]))
        return result
    finally:
        cached.cache_clear()


def maxsat(data, out, workers):
    records = load(checked(data, "atom-scores.json.gz"))
    scores = {(a,b):(label,p) for a,b,label,p in records}
    check(len(scores) == len(records) == load(data / "manifest.json")["atom_nli"]["required"], "Atom NLI inventory")
    del records
    used = set()
    def lookup(a,b):
        used.add((a,b))
        return scores[a,b]
    with ProcessPoolExecutor(max_workers=workers) as pool:
        for task in TASKS:
            obj = cohort(data, task, "test")
            frames = translate_all(obj["raw_amr"])
            rows, pending, done = obj["rows"], {}, {}
            def collect():
                finished, _ = wait(pending, return_when=FIRST_COMPLETED)
                for f in finished:
                    i = pending.pop(f)
                    done[i] = f.result()
                    if len(done) % 50 == 0 or len(done) == len(rows):
                        print(task, len(done), "/", len(rows), flush=True)
            for i,r in enumerate(rows):
                st = build(task,i,r,frames,lookup)
                pending[pool.submit(evaluate_state, st)] = i
                if len(pending) >= workers * 3:
                    collect()
            while pending:
                collect()
            write_csv(out/(task+".csv"), ["id","gold","method","seed","choice","rho_a","rho_b"],
                      ([r["sample_id"],CHOICE[r["gold"]],*v] for i,r in enumerate(rows) for v in done[i]))
    return dict(used_atom_pairs=len(used), score_cache_pairs=len(scores), k=100, seeds=list(SEEDS))


def direct(data, out):
    probs = load(checked(data, "direct-scores.json.gz"))
    used = set()
    for t in TASKS:
        output = []
        for r in cohort(data,t,"test")["rows"]:
            margins = []
            for src,tgt in candidates(t,r):
                k = key(" ".join(src),tgt)
                ent,_,con = probs[k]
                margins.append(ent-con)
                used.add(k)
            a,b = margins
            choice = "Tie" if abs(a-b) <= solver.PAIRWISE_TIE_ATOL else "A" if a>b else "B"
            output.append([r["sample_id"],CHOICE[r["gold"]],choice,a,b])
        write_csv(out/(t+".csv"), ["id","gold","choice","margin_a","margin_b"],output)
    check(used == set(probs), "Direct NLI cache coverage")
    return dict(sentence_pairs=len(used))


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--data", type=Path, default=ROOT/"data/local")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--part", choices=("all","maxsat","direct","hard-sat"), default="all")
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--shared-scores", type=Path, default=ROOT.parent/"chapter3/data/scores.json.gz",
                    help="Chapter 3 Hard-SAT scores for ARCT and alphaNLI")
    args = ap.parse_args()
    check(args.workers > 0, "Workers must be positive")
    logging.getLogger("penman").setLevel(logging.ERROR)
    verify_resources()
    check(tree_hash(ROOT.parent/"chapter3/amr_translator") == load(args.data/"manifest.json")["translator_sha256"],
          "Unexpected translator")
    parts = ("maxsat","direct","hard-sat") if args.part=="all" else (args.part,)
    for part in parts:
        dest = args.out/part
        dest.mkdir(parents=True,exist_ok=False)
        if part=="maxsat":
            info = maxsat(args.data,dest,args.workers)
        elif part=="direct":
            info = direct(args.data,dest)
        else:
            from .hard import hard
            info = hard(args.data,dest,args.shared_scores)
        save(dest/"completed.json",dict(part=part, **info))


if __name__ == "__main__":
    main()
