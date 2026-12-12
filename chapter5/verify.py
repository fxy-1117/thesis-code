"""Export independent references and compare a completed Chapter 5 replay by ID."""
import argparse
from collections import Counter
from contextlib import ExitStack
import csv
import gzip
import json
import math
from pathlib import Path
import statistics

from chapter3.bundle import file_hash, load, save, write_csv
from .inputs import CH3, CONTRACT, INPUT_SHA256, RELEASE, ROOT, SEEDS, TASKS, check, checked, dataset
from .linker.metrics import formal_metrics
from .reproduce import compact

TAGS = dict(direct="direct_nli",transfer="direct_nli_as_linker",linker="hard_latent")
NAMES = ("hard","direct","transfer","linker")
METRICS = ("accuracy","macro_f1","recall_ent","recall_con","recall_neu","invalid_rate")


def fname(t,m,s):
    return ("%s-%s"%(t,m) + ("" if s is None else "-"+str(s))) + ".json.gz"


def read_ref(t,m,s,gate,archive):
    spec = gate["tasks"][t]["reused"]
    if m=="hard":
        r = spec["hard_sat"]
        with checked(Path(r["path"]),r["predictions_sha256"]).open(encoding="utf-8-sig",newline="") as f:
            return [dict(id=x["id"],gold=x["gold"],prediction=x["replayed"],invalid=x["replayed"]=="invalid")
                    for x in csv.DictReader(f)], r["metrics"], None
    direct = spec["direct"][str(s)]
    d = Path(direct["path"]) if m=="direct" else archive/"main"/("seed"+str(s))/t/TAGS[m]
    prior = load(d/"result.json")
    digest = direct["checkpoint_sha256"] if m!="linker" else gate["models"][dataset(t)][str(s)]["sha256"]
    check(prior["status"]=="PASS" and prior["seed"]==s and prior["system"]==TAGS[m]
          and prior["checkpoint_sha256"]==digest and prior["task"]==t, (t,m,s))
    with checked(d/"predictions.jsonl",prior["predictions_sha256"]).open("rb") as f:
        return [compact(json.loads(line)) for line in f], prior["metrics"], digest


def measure(rows):
    return formal_metrics([r["gold"] for r in rows], [r["prediction"] for r in rows], [r["invalid"] for r in rows])


def flat(stats):
    return [stats["accuracy"],stats["macro_f1"],*[stats["per_class"][k]["recall"] for k in ("ent","con","neu")],
            stats["invalid_count"]/stats["support"]]


def export(archive,out):
    gate = load(checked(archive/"main-inputs.json",CONTRACT))
    summary = load(checked(archive/"main-comparison.json",RELEASE["heldout_summary_sha256"]))
    check(summary["status"]=="PASS" and summary["main_inputs_sha256"]==CONTRACT,"Wrong reference")
    out.mkdir(parents=True,exist_ok=False)
    manifest = {}
    for t,n in TASKS.items():
        expected = None
        for m in NAMES:
            for s in (SEEDS if m!="hard" else (None,)):
                rows,stats,ck = read_ref(t,m,s,gate,archive)
                ids = [(r["id"],r["gold"]) for r in rows]
                if expected is None:
                    expected=ids
                check(len(ids)==len({i for i,_ in ids})==n and ids==expected,t+" reference IDs")
                check(measure(rows)==stats,(t,m,s,"reference metrics"))
                if m!="hard":
                    published=summary["tasks"][t][TAGS[m]]["a1"]
                    for metric in ("accuracy","macro_f1","invalid_count"):
                        check(math.isclose(stats[metric],published[metric]["per_seed"][SEEDS.index(s)],abs_tol=1e-14),
                              (t,m,s,metric))
                else:
                    check(stats==summary["tasks"][t]["hard_sat"],t+" reference baseline")
                name=fname(t,m,s)
                save(out/name,rows)
                manifest[name] = dict(sha256=file_hash(out/name),checkpoint=ck)
        print("Exported reference:",t,n,flush=True)
    save(out/"manifest.json",manifest)
    print("Reference manifest SHA-256:",file_hash(out/"manifest.json"))


def differing_fields(row,ref,structural):
    fields = ["prediction","invalid"]
    if structural:
        fields += ["choices","selected_relations","invalid_stage","invalid_reason"]
    return [k for k in fields if (k in row)!=(k in ref) or row.get(k)!=ref.get(k)]


def compare_inventories(archive, acl, validator, data, ch3_data, out):
    """One-time check of what each MAP index denotes in both implementations."""
    import logging
    import sys
    from .inputs import align_raw, frames_for, sentences
    from .linker import inventory as packaged
    sys.path.insert(0,str(acl.resolve()))
    sys.path.insert(0,str(validator.resolve()))
    from experiment.shared import evaluation_data as original
    logging.getLogger("penman").setLevel(logging.ERROR)
    gate=load(checked(archive/"main-inputs.json",CONTRACT))
    meta=load(checked(data/"manifest.json",INPUT_SHA256))
    out.mkdir(parents=True,exist_ok=False)
    def descriptions(batch,built):
        valid,invalid,_=built
        desc={batch[i]["id"]:dict(invalid=v) for i,v in invalid.items()}
        for ex in valid:
            trace=ex["trace"]
            desc[ex["row"]["id"]]=dict(targets=ex["targets"],exact=sorted(
                (link.source_atom_id,link.target_atom_id) for link in trace.exact_match_links))
        return desc
    audit={}
    for t in TASKS:
        rows=sentences(data,meta,t)
        raws,by_text=align_raw(t,rows,ch3_data)
        current=frames_for(rows,raws,by_text)
        files=gate["tasks"][t]["frames"]
        prior={Path(k).name:load(checked(Path(k),v)) for k,v in files.items()}
        base=prior[t+"-test.json.gz"]["frames"]; delta=prior[t+"-frames.json.gz"]
        saved={text:(delta["delta"].get(text,obj["frame"]),delta["errors"].get(text)) for text,obj in base.items()}
        del prior,base,delta
        check(set(current)==set(saved),t+" statement inventory")
        count=Counter(ids=0,targets=0,ordered_choices=0,exact_links=0,preflight_invalid=0)
        for start in range(0,len(rows),128):
            batch=rows[start:start+128]
            was=descriptions(batch,original.build_linker_examples(t,rows=batch,frames=saved))
            now=descriptions(batch,packaged.build_linker_examples(batch,current))
            check(set(was)==set(now)=={r["id"] for r in batch},t+" missing inventories")
            for key,desc in now.items():
                check(desc==was[key],(t,key,"ordered target, source, relation or exact link"))
                count["ids"]+=1
                count["preflight_invalid"]+=int("invalid" in desc)
                count["exact_links"]+=len(desc.get("exact",[]))
                for target in desc.get("targets",[]):
                    count["targets"]+=1
                    count["ordered_choices"]+=len(target["choices"])
        audit[t]=dict(count)
        print("Ordered choices matched:",t,dict(count),flush=True)
        del current,saved,raws
    save(out/"verified.json",dict(status="PASS",counts=audit,source_contract=CONTRACT,inputs=INPUT_SHA256))


def compare(run_dirs,refdir,out,reference_hash):
    refs = load(checked(refdir/"manifest.json",reference_hash))
    records={}
    for d in run_dirs:
        done=load(d/"completed.json")
        check(done["limit"]==0 and done["input_sha256"]==INPUT_SHA256,"Pilot or unrecognized inputs")
        for cell in done["cells"]:
            key=cell["task"],cell["system"],cell["seed"]
            check(key not in records,"Duplicate cell "+str(key))
            records[key]=d,cell
    keys=[(t,m,s) for t in TASKS for m in NAMES for s in (SEEDS if m!="hard" else (None,))]
    check(len(keys)==40 and set(keys)==set(records),"Incomplete run: expected 36 neural and 4 Hard-SAT cells")
    out.mkdir(parents=True,exist_ok=False)
    audits, metrics = {}, {}
    counts=Counter()
    with ExitStack() as stack:
        allrows=csv.writer(stack.enter_context(gzip.open(out/"paired.csv.gz","xt",encoding="utf-8",newline="")))
        diff=csv.writer(stack.enter_context((out/"differences.csv").open("x",encoding="utf-8",newline="")))
        fields=("prediction","invalid","choices","selected_relations","invalid_stage","invalid_reason")
        header=["task","system","seed","id","gold",*[prefix+k for k in fields for prefix in ("archived_","replay_")],"differences"]
        allrows.writerow(header); diff.writerow(header)
        for t,m,s in keys:
            d,cell=records[t,m,s]
            n=TASKS[t]; name=fname(t,m,s)
            a=load(checked(d/name,cell["output"])); b=load(checked(refdir/name,refs[name]["sha256"]))
            check(cell["n"]==len(a)==len(b)==n,name+" incomplete")
            check(cell.get("checkpoint_sha256")==refs[name]["checkpoint"],name+" weights")
            ids=[(r["id"],r["gold"]) for r in a]
            check(len({i for i,g in ids})==n and ids==[(r["id"],r["gold"]) for r in b],name+" ID/order/gold")
            link=m in ("linker","transfer")
            counter=Counter(rows=n,atom_system_rows=n if link else 0)
            for row,old in zip(a,b):
                check(row["invalid"]==(row["prediction"]=="invalid") and old["invalid"]==(old["prediction"]=="invalid"),
                      name+" inconsistent Invalid flag")
                delta=differing_fields(row,old,link)
                for r in ((row,old) if link else ()):
                    check("choices" in r and (len(r["choices"])==len(r.get("selected_relations",[]))),
                          (name,r["id"],"malformed decision vector"))
                if link:
                    counter["target_actions"]+=len(row["choices"])
                counter["invalid_rows"]+=int(row["invalid"])
                counter.update({k+"_mismatches":1 for k in delta})
                counter["different_rows"]+=int(bool(delta))
                values=[t,m,s,row["id"],row["gold"]]
                for k in fields:
                    for r in (old,row):
                        value=r.get(k)
                        values.append(json.dumps(value,separators=(",",":")) if isinstance(value,list) else value)
                values.append(",".join(delta))
                allrows.writerow(values)
                if delta:
                    diff.writerow(values)
            counts.update(counter); audits[name]=dict(counter)
            metrics[t,m,s]=[flat(measure(x)) for x in (b,a)]
    write_csv(out/"per-seed.csv",["split","system","seed",*[p+k for p in ("archived_","replay_") for k in METRICS]],
              ([t,m,s,*old,*new] for (t,m,s),(old,new) in metrics.items()))
    summary=[]
    lines=["# Chapter 5: held-out checkpoint replay","","Percentages; three-seed means except for deterministic Hard-SAT.",
           "","| Split | System | Archived Acc / Macro-F1 | Replay Acc / Macro-F1 | Changed predictions |",
           "|---|---|---:|---:|---:|"]
    for t in TASKS:
        for m in NAMES:
            seeds=SEEDS if m!="hard" else (None,)
            group=[metrics[t,m,s] for s in seeds]
            values=[[100*r[i][k] for r in group] for i in (0,1) for k in range(len(METRICS))]
            means=[statistics.mean(col) for col in values]
            stdev=[statistics.stdev(col) if len(col)>1 else 0. for col in values]
            changes=sum(audits[fname(t,m,s)].get("prediction_mismatches",0) for s in seeds)
            summary.append([t,m,TASKS[t],*means,*stdev,changes])
            lines.append("| %s | %s | %.2f / %.2f | %.2f / %.2f | %d |"%(t,m,*means[:2],*means[6:8],changes))
    write_csv(out/"main-table.csv",["split","system","n",*[p+x for p in ("archived_mean_","replay_mean_","archived_sd_","replay_sd_")
              for x in METRICS],"changed_predictions"],summary)
    lines += ["", "Compared %d predictions; %d Transfer/Linker rows, %d target actions."%
              (counts["rows"],counts["atom_system_rows"],counts["target_actions"]),
              "Rows differing on any checked field: %d."%counts["different_rows"]]
    with (out/"REPORT.md").open("x",encoding="utf-8") as f:
        f.write("\n".join(lines)+"\n")
    save(out/"verified.json",dict(status="MISMATCH" if counts["different_rows"] else "PASS",counts=dict(counts),
             cells=audits,reference_manifest=reference_hash,inputs=INPUT_SHA256))
    check(not counts["different_rows"],"Mismatch: see "+str(out/"differences.csv"))
    print("PASS",dict(counts))


if __name__=="__main__":
    ap=argparse.ArgumentParser(description=__doc__)
    sub=ap.add_subparsers(dest="command",required=True)
    ex=sub.add_parser("export"); ex.add_argument("--heldout",type=Path,required=True)
    ex.add_argument("--out",type=Path,default=ROOT/"data/reference")
    inv=sub.add_parser("inventories")
    for opt in ("heldout","acl","historical-validator","out"):
        inv.add_argument("--"+opt,type=Path,required=True)
    inv.add_argument("--data",type=Path,default=ROOT/"data/local")
    inv.add_argument("--ch3-data",type=Path,default=CH3/"data/local")
    co=sub.add_parser("compare"); co.add_argument("--runs",type=Path,nargs="+",required=True)
    co.add_argument("--reference",type=Path,default=ROOT/"data/reference")
    co.add_argument("--out",type=Path,required=True)
    args=ap.parse_args()
    if args.command=="export":
        export(args.heldout,args.out)
    elif args.command=="inventories":
        compare_inventories(args.heldout,args.acl,args.historical_validator,args.data,args.ch3_data,args.out)
    else:
        compare(args.runs,args.reference,args.out,RELEASE["reference_sha256"])
