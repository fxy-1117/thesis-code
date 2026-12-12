"""Export frozen diagnostics; do not select new items, annotate, or run inference."""
import argparse
import hashlib
import json
from pathlib import Path

from chapter3.bundle import file_hash, load, save
from .audit import FIG_ID, ISSUES, LABELS, SEEDS, SYSTEMS, digest, errors, index, issue_flags, probe
from .inputs import CONTRACT, TASKS, check, dataset

SIDES = ("premise", "hypothesis")


def jsonl(path):
    with path.open(encoding="utf-8-sig") as f:
        return [json.loads(l) for l in f if l.strip()]


def suffix_hash(mapping, suffix):
    value, = [v for k, v in mapping.items() if k.replace("\\", "/").endswith("/" + suffix)]
    return value


def annotation_input(unit):
    view = {k: v for k, v in unit.items() if k not in ("sample_id", "input_sha256")}
    view["groups"] = [{k: v for k, v in g.items() if k != "group_id"} for g in view["groups"]]
    return digest(view)


def case_trace(row, frames, predictions):
    # Use the released choice ordering; a surface string is not an atom identifier.
    from .linker.inventory import build_linker_examples
    (item,), bad, _ = build_linker_examples([dict(row, label=row.get("label", row.get("gold")))],
                                           {s: (f, None) for s, f in frames.items()})
    check(not bad, row["id"])
    trace = item["trace"]
    by = {l.link_id: l for l in trace.rnli_candidate_links}
    private = dict(sentences=[row[s] for s in SIDES], frames=[frames[row[s]] for s in SIDES])
    atoms, formulae = {}, {}
    for side, prefix, k in zip(SIDES, ("s", "t"), ("P", "H")):
        frame = frames[row[side]]
        formulae[k] = frame["formula_ast"]
        atoms.update({prefix + a["id"][1:]: digest(a["verbalization"]) for a in frame["atoms"]})
    exact = [[x.source_atom_id.split("_")[-1], x.target_atom_id.split("_")[-1]] for x in trace.exact_match_links]
    seeds = {}
    for seed, pred in predictions.items():
        choices = pred["choices"]
        check(not pred["invalid"] and len(choices) == len(item["targets"]), row["id"])
        links = []
        for g, n in zip(item["targets"], choices):
            a = g["choices"][n]
            links.append([a["relation"], by[a["link_id"]].source_atom_id if a["link_id"] else None, g["target_atom_id"]])
        check([l[0] for l in links] == pred["selected_relations"], row["id"])
        seeds[str(seed)] = dict(prediction=pred["prediction"], choices=choices, links=links)
    return dict(id=row["id"], gold=next(iter(predictions.values()))["gold"], sentences=list(map(digest, private["sentences"])),
                atoms=atoms, formulae=formulae, exact=exact, seeds=seeds), private


def export(thesis, acl, out, private_path):
    check(not out.exists() and not private_path.exists(), "Choose new output paths")
    check(out.resolve() not in private_path.resolve().parents and out.resolve() != private_path.resolve(),
          "Keep private records outside the distributable audit directory")
    exp = thesis / "output/experiments"
    a = exp / "ch5-current-error-audit-20261121-01"
    q = exp / "ch5-probe-eval-20261121-01"
    h = exp / "hpc-a1-20261119-01/heldout-a1-20261121-03"
    sources = {}

    def pin(p, expected=None):
        key = ("acl/" + p.relative_to(acl).as_posix() if acl in p.parents else p.relative_to(thesis).as_posix())
        checksum = file_hash(p)
        check(expected is None or checksum == expected, "Source checksum: " + key)
        sources[key] = checksum
        return p

    gate = load(pin(h / "main-inputs.json", CONTRACT))
    sample_lock, packets, review = [load(pin(a / k)) for k in ("sample-lock.json", "packets-lock.json", "review-lock.json")]
    protocol, verified, author, adjudication = [load(pin(q / k)) for k in
                                               ("protocol.json", "verification.json", "author-review.json", "family-adjudication.json")]
    check(sample_lock["seed"] == 2026 and review["human_review_of_new_items"] is False and
          sample_lock["input_contract_sha256"] == protocol["heldout_manifest_sha256"] == CONTRACT and
          protocol["labels"] == list(LABELS) and protocol["seeds"] == list(SEEDS), "Wrong audit provenance")
    archive = acl / "reproductions/error-analysis-64-256-20260927"
    pin(archive / "prepare_sample.py", sample_lock["sampler_sha256"])
    unit = index(jsonl(pin(a / "blind/units.jsonl", packets["blind_units_sha256"])), "sample_id")
    answers = index(jsonl(pin(a / "private/answers.jsonl", sample_lock["answers_sha256"])), "sample_id")
    reused = index(jsonl(pin(a / "private/author-reviewed-identical.jsonl")), "id")
    fresh = index(jsonl(pin(a / "blind/locked-review.jsonl", review["decisions_sha256"])), "id")
    mapping = index(jsonl(pin(a / "private/unchanged-annotations.jsonl")), "sample_id")
    author_units = index(jsonl(pin(archive / "blind/units.jsonl")), "sample_id")
    notes = {**reused, **fresh}
    check(set(unit) == set(answers) == set(notes) and not (reused.keys() & fresh.keys()) and
          set(mapping) == set(reused) and len(reused) == packets["matched"] == 1240 and
          len(fresh) == review["coverage"] == 760, "Incomplete error judgments")
    for sid, old in mapping.items():
        check(annotation_input(unit[sid]) == old["semantic_sha256"] == annotation_input(author_units[old["reference"]]), sid)
    example_cases = {r["example_id"]: r["display"] for r in load(pin(a / "case-verification.json"))
                     if not r.get("status", "").startswith("replaced")}
    published_errors = index(jsonl(pin(a / "analysis/per-example.jsonl")), "id")

    original = index(jsonl(pin(acl / "result/annotations/diverse_pair_3600_20260911/final_panel.jsonl",
                               author["original_sha256"])), "panel_id")
    scored = index(jsonl(pin(q / "panel.jsonl", protocol["panel_sha256"])), "panel_id")
    final = jsonl(pin(q / "panel-final.jsonl"))
    check(len(index(final, "panel_id")) == len(original) == len(scored) == 3600 and
          author["panel_sha256"] == adjudication["scored_panel_sha256"] == protocol["panel_sha256"] and
          adjudication["decision_by"] == "author", "Inconsistent probe panels")
    routes = {(r["dataset"], r["system"], r["seed"]): r["sha256"] for r in protocol["routes"]}
    check(len(routes) == 18, "Missing probe checkpoint")

    sample, panel, pools, cases = [], [], {}, {}
    figure = private_figure = None
    for t in TASKS:
        def predictions(seed):
            p = h / "main" / ("seed%d" % seed) / t / "hard_latent"
            meta = load(pin(p / "result.json"))
            check(meta["checkpoint_sha256"] == gate["models"][dataset(t)][str(seed)]["sha256"], t)
            if seed == 2026:
                check(meta["predictions_sha256"] == suffix_hash(sample_lock["predictions_and_hamming"],
                      (p / "predictions.jsonl").relative_to(h).as_posix()), "Error sample prediction lock")
            return index(jsonl(pin(p / "predictions.jsonl", meta["predictions_sha256"])), "id")

        pred = predictions(2026)
        diag = jsonl(pin(h / "diagnostics" / t / "per_example.jsonl",
                         suffix_hash(sample_lock["predictions_and_hamming"], "diagnostics/%s/per_example.jsonl" % t)))
        check(set(index(diag, "id")) == set(pred) and len(diag) == TASKS[t], t + " held-out IDs")
        pools[t] = []
        for d in diag:
            r, y = pred[d["id"]], d["seeds"]["2026"]
            check((r["gold"], r["prediction"], r["invalid"]) == (d["gold"], y["prediction"], y["invalid"]), d["id"])
            if not r["invalid"] and r["gold"] != r["prediction"] and r["choices"] and d["hamming1_worlds"] > 1:
                pools[t].append([r["id"], r["gold"], len(r["choices"])])
        check(len(pools[t]) == sample_lock["audit"][t]["eligible"], t + " eligible pool")

        hashes = gate["tasks"][t]["frames"]
        base, change = [load(pin(thesis / path, suffix_hash(hashes, path))) for path in
                        ("chapter6-code/inputs/%s-test.json.gz" % t, "tools/translator-local-id-test/test-01/%s-frames.json.gz" % t)]
        rows = index(base["rows"], "id")

        def frame(sentence):
            check(sentence not in change["errors"], "Unavailable A1 occurrence")
            return change["delta"][sentence] if sentence in change["delta"] else base["frames"][sentence]["frame"]

        for sid, answer in answers.items():
            if answer["task"] != t:
                continue
            eid = answer["id"]
            u, ann, r = unit[sid], notes[sid], pred[eid]
            check(all(r[k] == answer[k] for k in ("gold", "prediction", "choices", "selected_relations")) and
                  digest({k:v for k,v in u.items() if k != "input_sha256"}) == u["input_sha256"], sid)
            for side in SIDES:
                tx, shown = u[side], u[side + "_representation"]
                f = frame(tx)
                check(tx == rows[eid][side] and shown["translator_formula_ast"] == f["formula_ast"] and
                      [(x["translator_atom_id"],x["expression"],x["verbalization"]) for x in shown["atoms"]] ==
                      [(x["id"],x["expression"],x["verbalization"]) for x in f["atoms"]] and
                      hashlib.sha256(shown["raw_amr"].encode()).hexdigest() in change["raw_sha256"][tx], eid + " " + side)
            groups, by_target = [], {x[0]:x for x in ann["g"]}
            check(len(by_target) == len(ann["g"]) == len(r["choices"]) == len(u["groups"]), sid)
            for g, choice, relation in zip(u["groups"], r["choices"], r["selected_relations"]):
                target = g["target"]["target_atom_id"]
                _, kind, accepted, _, _, *overlap = by_target.pop(target.split("_")[-1])
                actions = [[x["relation"], x["source_atom_id"]] for x in g["actions"]]
                check([x["choice_index"] for x in g["actions"]] == list(range(len(actions))) and
                      actions[choice][0] == relation, sid)
                groups.append(dict(target=target, kind=kind, accepted=accepted, overlap="".join(overlap),
                                   actions=actions, choice=choice))
            item = dict(sample_id=sid, example_id=eid, task=t, gold=r["gold"], prediction=r["prediction"],
                        review="author_identical" if sid in reused else "independent_ai", notes=[bool(ann["rep"]), bool(ann["unc"])],
                        unit_digest=digest(u), annotation_digest=digest(ann), groups=groups)
            ref = published_errors[sid]
            check((ref["example_id"], ref["task"], ref["gold"], ref["pred"]) == (eid,t,r["gold"],r["prediction"]) and
                  tuple(ref[k] for k in ISSUES) == issue_flags(item), sid + " archived flags")
            sample.append(item)
            if eid in example_cases:
                c, _ = case_trace(rows[eid], {u[s]:frame(u[s]) for s in SIDES}, {2026:r})
                selected = c.pop("seeds")["2026"]
                cases[example_cases[eid]] = dict(c, sample_id=sid, prediction=r["prediction"], links=selected["links"])
        if t == "snli":
            row = rows[FIG_ID]
            saved = {s: (pred if s == 2026 else predictions(s))[FIG_ID] for s in SEEDS}
            figure, private_figure = case_trace(row, {row[s]:frame(row[s]) for s in SIDES}, saved)
            figure["private_digest"] = digest(private_figure)

        predictions_by_cell = {}
        for system in SYSTEMS:
            for seed in SEEDS:
                p = "%s/%s/seed%d/predictions.jsonl" % (t, system, seed)
                meta = load(pin((q/p).with_name("result.json")))
                ck = (gate["models"][dataset(t)][str(seed)]["sha256"] if system == "learned"
                      else gate["tasks"][t]["reused"]["direct"][str(seed)]["checkpoint_sha256"])
                check(ck == routes[dataset(t), system, seed] == meta["checkpoint_sha256"] and
                      meta["predictions_sha256"] == verified["files"][p]["new_sha256"], p)
                predictions_by_cell[system, seed] = (
                    index(jsonl(pin(q/p, meta["predictions_sha256"])), "panel_id"),
                    index(jsonl(pin(h/"diagnostics/probe-3600"/p, verified["files"][p]["prior_sha256"])), "panel_id"))
        for r in (r for r in final if r["task"] == t):
            sid = r["panel_id"]
            before, raw = original[sid], scored[sid]
            revised = r["candidate_id"] != before["candidate_id"]
            check(r["replacement"] == revised and r["relation"] == before["relation"] and
                  r["human_review_status"] == "author_reviewed_relation" and r["input_sha256"] ==
                  digest({k:r[k] for k in ("source","target","conditions")}), sid)
            expected = dict(raw)
            if sid == adjudication["panel_id"]:
                check(all(raw[k] == adjudication[k] for k in ("source","target","candidate_id","relation")) and
                      raw["semantic_family"] == adjudication["old_semantic_family"], sid)
                expected["semantic_family"] = adjudication["new_semantic_family"]
            check(r == expected, "Unexpected post-scoring edit: " + sid)
            item = dict(panel_id=sid, candidate_id=r["candidate_id"], task=t, family=r["semantic_family"],
                        relation=r["relation"], replacement=revised, input_sha256=r["input_sha256"], panel_digest=digest(r))
            for key in ("source", "target"):
                ep = r["endpoint_provenance"][key]
                eid = ep["example_id"].split(":",1)[1]
                check(ep["example_id"] == t+":"+eid, sid)
                atom = index(frame(rows[eid][ep["side"]])["atoms"], "id")[ep["atom_id"]]
                check(atom["verbalization"] == r[key] and digest(atom["expression"]) == ep["expression_sha256"], sid)
                item[key] = dict(ep, example_id=eid, text_sha256=digest(r[key]))
            item["outputs"] = {}
            for system in SYSTEMS:
                outputs = []
                for seed in SEEDS:
                    now, prior = (x.pop(sid) for x in predictions_by_cell[system, seed])
                    check(all(now[k] == r[k] for k in ("candidate_id","source","target","input_sha256","replacement")) and
                          now["gold"] == r["relation"] and prior["candidate_id"] == before["candidate_id"], sid)
                    if not revised:
                        check(all(prior[k] == now[k] for k in ("prediction","source","target","gold")) and
                              before["input_sha256"] == r["input_sha256"], sid + " retained probe")
                    outputs.append([now["prediction"], now["logits"]])
                item["outputs"][system] = outputs
            panel.append(item)
        check(all(not cur and not prior for cur,prior in predictions_by_cell.values()), "Unused probe rows: " + t)

    error_data = dict(salt=sample_lock["salt"], pools=pools, sample=sample)
    counts, _ = errors(error_data)
    _, _, replaced = probe(panel)
    check(dict(replaced) == verified["replaced_slots_per_task"] and len(cases) == 8 and
          counts["all"]["n"] == 2000 and sum(len(i["groups"]) for i in sample) == 6082, "Final record counts")
    from .structure import extract
    structural = extract(thesis, h, gate, pin)
    private_path.parent.mkdir(parents=True, exist_ok=True)
    save(private_path, dict(blind_units=unit, judgments=notes, panel=final, figure=private_figure))
    out.mkdir(parents=True, exist_ok=False)
    save(out/"probe.json.gz", panel)
    save(out/"errors.json.gz", error_data)
    save(out/"cases.json.gz", dict(errors=cases, figure=figure))
    save(out/"structure.json.gz", structural)
    prompts = {"error-prompt.txt": pin(a/"blind/PROMPT.md", review["prompt_sha256"]),
               "probe-prompt.txt": pin(acl/"result/annotations/provenance/source_protocols/annotation_pair_expansion_20260911/PROMPT.md")}
    for name, path in prompts.items():
        with (out/name).open("xb") as f:
            f.write(path.read_bytes())
    manifest = dict(contract=CONTRACT, sources=sources, files={f.name:file_hash(f) for f in sorted(out.iterdir())},
                    private_sha256=file_hash(private_path))
    save(out/"manifest.json", manifest)
    print("Diagnostic manifest SHA-256:", file_hash(out/"manifest.json"))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for f in ("thesis", "acl", "out", "private"):
        p.add_argument("--"+f, type=Path, required=True)
    a = p.parse_args()
    export(a.thesis.resolve(), a.acl.resolve(), a.out, a.private)
