"""Reconstruct the manual and decision audits from frozen item-level observations."""
import argparse
from collections import Counter
import gzip
import hashlib
import math
from pathlib import Path
from statistics import mean, stdev

from chapter3.bundle import file_hash, load, save, write_csv
from ..core.solver import pairwise_prediction
from .inputs import CHOICE, DERIVED, ROOT, SEEDS, TASKS, TEST_N, check
from .prepare_audit import numeric_case, rows, text_hash
from .audit_cases import case_results, compare_tex
from .score_reference import audit_scores

MANUAL = "supp_manual_validity_audit"
TRANSITIONS = "supp_toplink_pwal_ties"
COMPONENTS = "supp_error_decomposition"
REFERENCE = "supp_exact_diagnostics"
CATEGORIES = ("only_gold_supported","both_plausible","only_distractor_supported","neither_supported","unclear")
HEADERS = {
    MANUAL: ("N","Only gold","Both","Only distractor","Neither","Gold or both","Gold or both (%)"),
    TRANSITIONS: ("Top-Link ties","EAcc on ties (%)","Repairs","Damages"),
    COMPONENTS: ("Wrong unique","Tension (%)","Witness (%)","Both (%)"),
    REFERENCE+"/a": ("Score MAE","Margin MAE","Decision agreement (%)","Tie agreement (%)"),
    REFERENCE+"/b": ("Decision agreement (%)","Wrong to correct (%)","Wrong to tie (%)","Still wrong (%)"),
}


def close(x,y):
    return x==y or (x is not None and y is not None and math.isclose(x,y,rel_tol=1e-12,abs_tol=1e-12))


def decision(a,b):
    if a is None or b is None:
        check(a is None and b is None, "Incomplete resistance pair")
        return 0
    return pairwise_prediction(a,b)


def indexed(rs,field):
    by={r[field]:r for r in rs}
    check(len(by)==len(rs),"Duplicate "+field)
    return by


def manual(record_dir, meta, local):
    ref=load(record_dir/"summary.json")
    anns=rows(record_dir/"annotations.csv")
    display=load(record_dir/"display-hashes.json.gz")
    types=indexed(rows(record_dir/"cded-types.csv"),"sample_id")
    check(set(types)==set(meta["cded"]) and all(r["positive_type"] for r in types.values()),"CDED evidence types")
    check(len(anns)==ref["scope"]["total_items"]==200 and set(display)==set(DERIVED),"Audit size")
    table={}; blind={}; readable=0
    for t in DERIVED:
        target=ref["scope"]["datasets"][t]
        ann=indexed([r for r in anns if r["dataset"]==t],"sample_id")
        check(set(ann)==set(display[t]) and len(ann)==target and set(ann)<=set(meta[t]),t+" manual IDs")
        check(sorted(int(r["audit_index"]) for r in ann.values())==list(range(1,target+1)),t+" audit indices")
        texts=indexed(load(local/(t+"-test.json.gz"))["rows"],"sample_id") if local else None
        all_counts=Counter(); blind_counts=Counter(); contrast=Counter(); blind_contrast=Counter()
        for sid,r in ann.items():
            i,cluster,*hashes=display[t][sid]
            source=meta[t][sid]; gold=source["gold"]
            check(r["gold_position"]==gold and r["author_verified"]=="1" and
                  int(r["audit_index"])==i and r["cluster_id"]==cluster==
                  source[{"cded":"topic_id","idebate":"debate_id","aae2":"essay_id"}[t]],(t,sid,"manual key"))
            check((r["strict_blind_included"],r["blindness_exposed"]) in (("0","1"),("1","0")),(t,sid,"blind status"))
            if texts is not None:
                p=texts[sid]
                check(str(p["gold"])==gold and hashes==[text_hash(p[k]) for k in
                      ("claim" if t=="cded" else "premise","candidate1","candidate2")],(t,sid,"display text"))
                readable+=1
            v=r["supported_candidate"]
            cat=({"A":"only_gold_supported","B":"only_distractor_supported"} if gold=="1" else
                 {"B":"only_gold_supported","A":"only_distractor_supported"}).get(v)
            if not cat:
                cat={"both":"both_plausible","neither":"neither_supported","unclear":"unclear"}[v]
            check(cat==r["adjudicated_category"],(t,sid,"judgment"))
            all_counts[cat]+=1
            if t=="aae2": contrast[r["opposite_stance_contrast"]]+=1
            if r["strict_blind_included"]=="1":
                blind_counts[cat]+=1
                if t=="aae2": blind_contrast[r["opposite_stance_contrast"]]+=1
        for counts,label,cc in [(all_counts,"summary_all_items",contrast),
                                (blind_counts,"summary_strict_blind_items",blind_contrast)]:
            expected=ref[label][t]
            check(sum(counts.values())==expected["n"] and all(counts[c]==expected["categories"][c] for c in CATEGORIES)
                  and counts[CATEGORIES[0]]+counts[CATEGORIES[1]]==expected["gold_supported_or_both"],(t,label))
            if t=="aae2":
                check(all(cc[k]==v for k,v in expected["opposite_stance_contrast"].items()),(t,label,"stance"))
        gb=all_counts[CATEGORIES[0]]+all_counts[CATEGORIES[1]]
        table[t]=[target,*[all_counts[c] for c in CATEGORIES[:4]],gb,100*gb/target]
        blind[t]=[blind_counts[CATEGORIES[0]]+blind_counts[CATEGORIES[1]],sum(blind_counts.values())]
    return table,blind,readable


def signature(gold,values):
    ta,wa,tb,wb=values
    t,w=((ta-tb,wb-wa) if gold==1 else (tb-ta,wa-wb))
    check(t+w>0 and max(t,w)>1e-9,"Components do not favour the incorrect selection")
    return "both" if min(t,w)>1e-9 else "tension_driven" if t>1e-9 else "witness_driven"


def errors(data,meta):
    tables={k:{} for k in (TRANSITIONS,COMPONENTS,REFERENCE+"/a",REFERENCE+"/b")}
    per_seed=[]; wrong_rows=[]; cases=0
    for t in TASKS:
        d=data[t]; check(set(d)==set(meta[t]) and len(d)==TEST_N[t],t+" cohort")
        stats={s:Counter() for s in SEEDS}; score_err=[]; margin_err=[]; agrees=[]; tie_agrees=[]
        for sid,r in d.items():
            gold=r["gold"]; m=meta[t][sid];top=r["top"][0];ref,ra,rb=r["ref"]
            check((int(m["row_index"]),int(m["gold"]))==(r["index"],gold) and gold in (1,2),(t,sid,"gold/index"))
            check(set(r["seeds"])=={str(s) for s in SEEDS} and set(r["components"])==
                  {s for s,v in r["seeds"].items() if v[0] in (1,2) and v[0]!=gold},(t,sid,"seeds/signatures"))
            for p,a,b in [r["ref"],r["top"],*r["seeds"].values()]:
                check(p==decision(a,b),(t,sid,"resistance vs decision"))
            if ref:
                sa,sb=[mean(v[i] for v in r["seeds"].values()) for i in (1,2)]
                choice=decision(sa,sb)
                score_err.extend((abs(sa-ra),abs(sb-rb)));margin_err.append(abs((sb-sa)-(rb-ra)))
                agrees.append(choice==ref);tie_agrees.append((choice==3)==(ref==3))
            for s in SEEDS:
                z=stats[s]; p,a,b=r["seeds"][str(s)]; failed=p in (1,2) and p!=gold
                cases+=1
                if top==3:
                    z["tl_ties"]+=1;z["tie_credit"]+=(p==gold)+0.5*(p==3)
                z["repairs"]+=top in (1,2) and top!=gold and p==gold
                z["damages"]+=top==gold and failed
                if failed:
                    ta,wa,tb,wb,old=r["components"][str(s)]
                    sig=signature(gold,(ta,wa,tb,wb))
                    check(sig==old and close(a,ta-wa) and close(b,tb-wb),(t,sid,s,"component attribution"))
                    z[sig]+=1;z["wrong"]+=1
                    reference_type="exact" if all(r["exact"]) else "capped" if ref else "unavailable"
                    wrong_rows.append((t,sid,s,CHOICE[gold],CHOICE[p],sig,ta,wa,tb,wb,reference_type,CHOICE[ref]))
                if ref and all(r["exact"]):
                    z["exact"]+=1;z["agree"]+=p==ref
                    if failed:
                        z["sample_wrong"]+=1
                        z["to_correct" if ref==gold else "to_tie" if ref==3 else "still_wrong"]+=1
        groups={k:[] for k in (TRANSITIONS,COMPONENTS,REFERENCE+"/b")}
        for s,z in stats.items():
            metrics=([z["tl_ties"],100*z["tie_credit"]/z["tl_ties"],z["repairs"],z["damages"]],
                     [z["wrong"],*[100*z[k]/z["wrong"] for k in ("tension_driven","witness_driven","both")]],
                     [100*z["agree"]/z["exact"],*[100*z[k]/z["sample_wrong"] for k in ("to_correct","to_tie","still_wrong")]])
            for k,vs in zip(groups,metrics):
                groups[k].append(vs)
                per_seed.extend((t,s,k,h,v) for h,v in zip(HEADERS[k],vs))
        for k,vs in groups.items():
            tables[k][t]=[(mean(v),stdev(v)) for v in zip(*vs)]
        ties,sd=tables[TRANSITIONS][t][0];check(sd==0,t+" changing Top-Link ties");tables[TRANSITIONS][t][0]=ties
        tables[REFERENCE+"/a"][t]=[mean(score_err),mean(margin_err),100*mean(agrees),100*mean(tie_agrees)]
    return tables,per_seed,cases,wrong_rows


def check_main(path,data):
    seen=set()
    for r in rows(path):
        if r["method"] not in ("Top-Link","PWAL"):
            continue
        t,i=r["dataset"],r["id"]; seed=r["seed"]; a=data[t][i]
        key=t,i,r["method"],seed
        check(key not in seen and int(a["gold"])==CHOICE.index(r["gold"]),key)
        seen.add(key)
        if r["method"]=="Top-Link":
            check(seed=="0",key);v=a["top"]
        else:
            v=a["seeds"][seed]
        check(r["packaged_choice"]==CHOICE[v[0]] and all(close(x,float(r[k]) if r[k] else None)
              for k,x in zip(("packaged_rho_a","packaged_rho_b"),v[1:])),(key,"main replay"))
    check(len(seen)==sum(TEST_N.values())*(len(SEEDS)+1),"Missing packaged main rows")
    return len(seen)


def run(a):
    pin=load(ROOT/"manifest.json")["audit_manifest_sha256"]
    check(file_hash(a.records/"manifest.json")==pin,"Unexpected audit manifest")
    manifest=load(a.records/"manifest.json")
    for name,h in manifest["files"].items(): check(file_hash(a.records/name)==h,name+" checksum")
    meta={t:indexed(rows(a.splits/t/"test.csv"),"sample_id") for t in TASKS}
    data=load(a.records/"decisions.json.gz")
    if not getattr(a,"archived_float",False):
        audit_scores(data)
    tables,per,n,wrong_rows=errors(data,meta)
    w=len(wrong_rows)
    tables[MANUAL],blind,material=manual(a.records,meta,a.local)
    cases=load(a.records/"cases.json.gz")
    case_counts=case_results(cases,data,a.local)
    if a.private_cases:
        with gzip.open(str(a.private_cases),"rb") as f:
            check(hashlib.sha256(f.read()).hexdigest()==manifest["sources"]["paper_cases"],"Private case archive")
        raw_cases=load(a.private_cases)
        check(len(raw_cases)==len(cases) and {c["dataset"]:numeric_case(c) for c in raw_cases}==cases,
              "Private case trace mismatch")
        for c in raw_cases:
            t=c["dataset"];sid=c["sample_id"];r=data[t][sid]
            observed={(p["method"],p["seed"]):p for p in c["predictions"]}
            expected={("Top-Link",0):r["top"],**{("PWAL",int(s)):v for s,v in r["seeds"].items()}}
            check(len(c["predictions"])==len(observed) and set(observed)==set(expected),(t,sid,"case seeds"))
            for p,v in [(observed[k],v) for k,v in expected.items()]+[(c["reference"],r["ref"])]:
                check(p["sample_id"]==sid and p["gold"]==r["gold"] and p["pred"]==v[0] and
                      close(v[1],p["expected_rho_a"]) and close(v[2],p["expected_rho_b"]),(t,sid,"case scores"))
    checked_tables=compare_tex(a.tex,tables,case_counts) if a.tex else []
    receipt=dict(status="PASS",audit_manifest=pin,manual_ids=sum(v[0] for v in tables[MANUAL].values()),
                 strict_blind=blind,displayed_manual_pairs_checked=material,seed_rows=n,wrong_unique_rows=w,
                 main_rows_checked=check_main(a.paired,data) if a.paired else None,
                 case_ids={t:c["id"] for t,c in cases.items()},private_traces_checked=bool(a.private_cases),
                 manuscript_tables=checked_tables,manuscript_sha256=file_hash(a.tex) if a.tex else None)
    a.out.mkdir(parents=True,exist_ok=False)
    save(a.out/"tables.json",tables);save(a.out/"case-tables.json",case_counts)
    write_csv(a.out/"per-seed.csv",("dataset","seed","table","metric","value"),per)
    write_csv(a.out/"wrong-by-id.csv",("dataset","sample_id","seed","gold","selected","signature",
              "tension_a","witness_a","tension_b","witness_b","reference_type","reference_choice"),wrong_rows)
    lines=["# Chapter 4 audit","",f"{receipt['manual_ids']} reviewed pairs; {n:,} test decisions across seeds; "
           f"{w:,} incorrect unique choices.",""]
    for key in (MANUAL,TRANSITIONS,COMPONENTS,REFERENCE+"/a",REFERENCE+"/b"):
        lines.extend(["## "+key,"","| Dataset | "+" | ".join(HEADERS[key])+" |",
                      "|---|"+"---:|"*len(HEADERS[key])])
        for t,vs in tables[key].items():
            cells=["%.2f +/- %.2f"%v if isinstance(v,tuple) else ("%g"%v) for v in vs]
            lines.append("| "+t+" | "+" | ".join(cells)+" |")
        lines.append("")
    for t,c in case_counts.items():
        lines.append(f"* {t}: {c['id']}, gold {CHOICE[c['gold']]}, Top-Link {CHOICE[c['top'][0]]}, "
                     f"exact {CHOICE[c['ref'][0]]}; PWAL wrong in {c['wrong_seeds']}/10 seeds.")
    with (a.out/"REPORT.md").open("x",encoding="utf-8") as f:f.write("\n".join(lines)+"\n")
    save(a.out/"verified.json",receipt)
    print("PASS:",receipt)


if __name__=="__main__":
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--records",type=Path,default=ROOT/"data/audit")
    ap.add_argument("--splits",type=Path,default=ROOT/"data/split_metadata")
    ap.add_argument("--out",type=Path,required=True)
    ap.add_argument("--tex",type=Path,help="Compare with the active Chapter 4 LaTeX tables (read-only).")
    ap.add_argument("--paired",type=Path,help="Compare with the packaged main replay's paired.csv.")
    ap.add_argument("--archived-float",action="store_true",help="Audit the unmodified earlier score records.")
    ap.add_argument("--local",type=Path,help="Check the actual candidate texts in the private test bundles.")
    ap.add_argument("--private-cases",type=Path,help="Verify the complete archived traces against the public records.")
    run(ap.parse_args())
