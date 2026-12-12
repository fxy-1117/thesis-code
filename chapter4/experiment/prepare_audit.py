"""Copy frozen audit evidence; never select examples, generate worlds or fit models."""
import argparse
import csv
import gzip
import hashlib
import shutil
from pathlib import Path
from zipfile import ZipFile

from chapter3.bundle import file_hash, load, save, write_csv
from .inputs import DERIVED, ROOT, SEEDS, TASKS, TEST_N, check


def rows(path):
    with path.open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def text_hash(value):
    return hashlib.sha256(value.encode("utf-8")).hexdigest()


def identity(row):
    return row["sample_id"], int(row["row_index"]), int(row["gold"])


def scores(row):
    return [int(row["pred"])] + [float(row[k]) if row[k] else None
                                for k in ("expected_rho_a", "expected_rho_b")]


def numeric_case(c):
    fields = ("premise", "candidate1", "candidate2", "claim")
    out = dict(id=c["sample_id"], index=c["row_index"], gold=c["gold"],
               text={k: text_hash(c["input"][k]) for k in fields}, sides={})
    for side in "AB":
        (group,) = c["traces"][side]
        (t,) = group
        atoms = {k: {a["sym"]: text_hash(a["neural_surface_text"]) for a in t[k+"_atoms"]}
                 for k in ("source", "target")}
        links = {x["link_id"]: [x["source_atom_id"], x["target_atom_id"],
                                 x["relation_type"], x["nli_confidence_p"]] for x in t["nli_links"]}
        draws = []
        for w in c["worlds_seed2026"][side]:
            (g,) = w["groups"]
            (s,) = g["segments"]
            b = g["combined"]
            check(not s["invalid"] and not s["degenerate"] and s["world_id"]==w["world_id"]
                  and s["active_link_ids"]==b["active_link_ids"] and s["rho"]==w["rho"]==b["rho"],
                  (c["sample_id"], side, w["world_id"]))
            draws.append([w["world_id"], s["active_link_ids"], s["delta_t"], s["c_max"],
                          b["satisfied_target_clause_count"], b["target_clause_count"], s["rho"],
                          s["probability"]])
        out["sides"][side] = dict(atoms=atoms, links=links, draws=draws, source_cnf=t["source_clauses"],
                                  target_cnf=t["target_clauses"], exact=[[x["source_atom_id"],x["target_atom_id"]]
                                  for x in t["exact_links"]])
    return out


def prepare(archive, diagnostics, components, blind_dir, cded_test, out, private_cases):
    check(file_hash(archive)==load(ROOT/"manifest.json")["aaai_zip_sha256"], "Wrong submission ZIP")
    check(not out.exists() and not private_cases.exists(), "Use new destinations")
    out.mkdir(parents=True)
    sources = {"aaai_zip": file_hash(archive)}

    def remember(key, path):
        sources[key] = file_hash(path)
        return path

    with ZipFile(archive) as z:
        for name in ("annotations.csv","prompt.txt","summary.json"):
            with (out/name).open("xb") as f:
                f.write(z.read("AAAI_code/data/manual_validity_audit/"+name))
    material = {}
    for t in DERIVED:
        blind = rows(remember("blind/"+t, blind_dir/(t+"_test_blinded.csv")))
        material[t] = {r["sample_id"]: [int(r["audit_index"]), r["cluster_id"],
                       *[text_hash(r[k]) for k in ("task_context_or_source","candidate_A","candidate_B")]]
                       for r in blind}
        check(len(material[t])==len(blind), t+" repeated blind ID")
    save(out/"display-hashes.json.gz", material)
    types = rows(remember("cded_original_test",cded_test))
    ids = [r["sample_id"] for r in rows(ROOT/"data/split_metadata/cded/test.csv")]
    check([r["sample_id"] for r in types]==ids and all(r["positive_type"] for r in types), "CDED test IDs/type")
    write_csv(out/"cded-types.csv", ["sample_id","positive_type"], ((r["sample_id"],r["positive_type"]) for r in types))

    records = {}
    for t in TASKS:
        items = {}
        ref = rows(remember(t+"/reference",diagnostics/"reference"/t/"predictions.csv"))
        for r in ref:
            sid,i,g = identity(r)
            check(sid not in items and r["dataset"]==t and r["split"]=="test", (t,sid))
            items[sid] = dict(index=i,gold=g,ref=scores(r),seeds={},components={},
                              worlds=[int(r[c+"_world_count"] or 0) for c in "AB"],
                              exact=[r[c+"_is_exact"]=="1" for c in "AB"])
        for r in rows(remember(t+"/main",components/t/"predictions.csv")):
            method = r["method"]
            if method!="Top-Link" and not (method=="PWAL" and int(r["k"])==100):
                continue
            sid,i,g = identity(r); a=items[sid]
            check((i,g,t,"test")== (a["index"],a["gold"],r["dataset"],r["split"]), (t,sid))
            if method=="Top-Link":
                check("top" not in a and int(r["seed"])==0, (t,sid,method))
                a["top"]=scores(r)
            else:
                s=r["seed"]; check(s not in a["seeds"] and int(s) in SEEDS, (t,sid,s))
                a["seeds"][s]=scores(r)
        seen=set()
        for r in rows(remember(t+"/components",diagnostics/"diagnostics"/t/"component-rows.csv")):
            sid,i,g=identity(r); s=r["seed"]; a=items[sid]
            p=a["seeds"][s][0]
            def status(p):
                return "Correct" if p==g else {0:"Invalid",1:"Wrong",2:"Wrong",3:"Tie"}[p]
            check((sid,s) not in seen and (r["dataset"],r["split"],i,g,int(r["pwal_prediction"]))==
                  (t,"test",a["index"],a["gold"],p) and (r["pwal_status"],r["top_status"])==
                  (status(p),status(a["top"][0])), (t,sid,s))
            seen.add((sid,s))
            if r["pwal_status"]=="Wrong":
                a["components"][s]=[float(r["mean_"+k]) for k in ("tension_a","witness_a","tension_b","witness_b")]
                a["components"][s].append(r["component_error_signature"])
            else:
                check(not r["component_error_signature"], (t,sid,s,"unexpected error signature"))
        check(len(items)==TEST_N[t] and len(seen)==TEST_N[t]*len(SEEDS),t+" incomplete archive")
        records[t]=items
    save(out/"decisions.json.gz",records)
    case_path=remember("paper_cases",diagnostics/"diagnostics/paper-cases.json")
    cases=load(case_path)
    save(out/"cases.json.gz",{c["dataset"]:numeric_case(c) for c in cases})
    private_cases.parent.mkdir(parents=True,exist_ok=True)
    with case_path.open("rb") as original, private_cases.open("xb") as f:
        with gzip.GzipFile(filename="",fileobj=f,mode="wb",mtime=0) as g:
            shutil.copyfileobj(original,g)
    save(out/"manifest.json",dict(sources=sources,files={p.name:file_hash(p) for p in sorted(out.iterdir())}))
    print("Audit manifest SHA-256:",file_hash(out/"manifest.json"))


if __name__=="__main__":
    ap=argparse.ArgumentParser(description=__doc__)
    for name in ("archive","diagnostics","components","blind-dir","cded-test","out","private-cases"):
        ap.add_argument("--"+name,type=Path,required=True)
    prepare(**vars(ap.parse_args()))
