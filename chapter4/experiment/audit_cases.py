"""Read the two fixed traces and compare item-derived tables with the printed chapter."""
from collections import Counter
import math
import re
from statistics import mean

from chapter3.bundle import load
from ..core.solver import _floor_weight
from .inputs import check
from .prepare_audit import text_hash

CASE_IDS = {"arct":"18242280_79_A1HKYY6XI2OHO1","anli":"50947e83-b0fe-44e9-b5a6-f8039c4f09f22"}


def case_results(cases, data, local=None):
    check({t:c["id"] for t,c in cases.items()}==CASE_IDS,"Expected the two frozen cases")
    report={}
    for t,c in cases.items():
        sid=c["id"]; rec=data[t][sid];gold=c["gold"]
        check((c["index"],gold)==(rec["index"],rec["gold"]) and all(rec["exact"]),(t,sid,"case key"))
        if local:
            row=load(local/(t+"-test.json.gz"))["rows"][c["index"]]
            check(row["sample_id"]==sid and row["gold"]==gold and
                  all(text_hash(row[k])==h for k,h in c["text"].items()),(t,sid,"case text"))
        sides={}
        for pos,side in enumerate("AB",1):
            s=c["sides"][side]
            # Chapter notation reorders alphaNLI A's atoms; never match by surface text.
            order=([1,3,5,6,2,4] if (t,side)==("anli","A") else range(1,1+len(s["atoms"]["source"])))
            alias={"A_P_x%d"%n:side.lower()+str(i) for i,n in enumerate(order,1)}
            target=(["f","c"] if t=="arct" else ["h%d"%i for i in range(1,8)])
            alias.update({"A_H_x%d"%i:v for i,v in enumerate(target,1)})
            atoms={alias[k]:v for group in s["atoms"].values() for k,v in group.items()}
            links={i:[alias[a],alias[b],"Ent" if rel=="entailment" else "Con",p,_floor_weight(p)]
                   for i,(a,b,rel,p) in s["links"].items()}
            check(all(v[2] in ("entailment","contradiction") for v in s["links"].values()),"Unknown link")
            exact=[[alias[a],alias[b]] for a,b in s["exact"]]
            groups={v:[i for i,x in links.items() if x[1]==v] for v in target if v not in {b for a,b in exact}}
            worlds=math.prod(len(v)+1 for v in groups.values());draws={};distinct={};frequencies=Counter()
            for i,ids,dt,cap,w,n,rho,prob in s["draws"]:
                check(i not in draws and len({links[k][1] for k in ids})==len(ids) and
                      n==len(s["target_cnf"]) and 0<=w<=n and cap==100*len(exact)+sum(links[k][4] for k in ids)
                      and math.isclose(prob,1/worlds,abs_tol=1e-15) and
                      math.isclose(rho,(dt/cap if cap else 0)-w/n,abs_tol=1e-12),(t,side,i,"world"))
                active=tuple(tuple(links[k][:3]) for k in ids)
                row=dict(active=active,delta=dt,capacity=cap,witnessed=w,clauses=n,rho=rho)
                draws[i]=row; frequencies[active]+=1
                check(active not in distinct or distinct[active]==row,(t,side,i,"inconsistent repeated world"))
                distinct[active]=row
            check(set(draws)==set(range(100)) and worlds==rec["worlds"][pos-1],(t,side,"world count"))
            mean_t=mean(r["delta"]/r["capacity"] if r["capacity"] else 0 for r in draws.values())
            mean_w=mean(r["witnessed"]/r["clauses"] for r in draws.values())
            check(math.isclose(mean_t-mean_w,rec["seeds"]["2026"][pos],abs_tol=1e-12),(t,side,"seed 2026"))
            world_rows=[]
            if t=="arct":
                check(len(distinct)==worlds and math.isclose(mean(r["rho"] for r in distinct.values()),
                       rec["ref"][pos],abs_tol=1e-12),(t,side,"exact ARCT"))
                world_rows=[dict(r,count=frequencies[k]) for k,r in sorted(distinct.items())]
            sides[side]=dict(atoms=atoms,links=list(links.values()),exact=exact,groups={b:[links[i][:3] for i in ids]
                for b,ids in groups.items()},world_count=worlds,all_arct_worlds=world_rows,draws=draws,
                mean_tension=mean_t,mean_witness=mean_w,source_cnf=s["source_cnf"],target_cnf=s["target_cnf"])
        seeds=rec["seeds"]
        report[t]=dict(id=sid,gold=gold,top=rec["top"],ref=rec["ref"],sides=sides,input_hashes=c["text"],
                       seed2026=seeds["2026"],wrong_seeds=sum(v[0] in (1,2) and v[0]!=gold for v in seeds.values()),
                       smallest_margin=min(abs(v[2]-v[1]) for v in seeds.values()))
    return report


def table_rows(tex,label):
    token=r"\label{aaai27supp:tab:"+label+"}"
    check(tex.count(token)==1,"Missing or ambiguous table: "+label)
    chunk=tex.split(token)[0].rsplit(r"\begin{table",1)[1].split(r"\end{tabular}",1)[0]
    return [[cell.strip() for cell in line.strip()[:-2].split("&")] for line in chunk.splitlines()
            if line.strip().endswith(r"\\") and "&" in line]


def number_cells(line):
    return [float(n) for cell in line for n in re.findall(r"-?\d+(?:\.\d+)?",cell)]


def check_precision(line,values,key):
    tokens=[n for cell in line for n in re.findall(r"-?\d+(?:\.\d+)?",cell)]
    check(len(tokens)==len(values),(key,tokens,values))
    for n,x in zip(tokens,values):
        decimals=len(n.split(".")[1]) if "." in n else 0
        ok=abs(float(n)-x)<=0.5*10**(-decimals)+1e-12 if decimals else float(n)==x
        check(ok,(key,n,x))


def sym(cell):
    return re.findall(r"[abh]_\{?\d+\}?|(?<![a-zA-Z])[fc](?![a-zA-Z])",cell)


def symbols(cell):
    return [x.replace("_","").replace("{","").replace("}","") for x in sym(cell)]


def relation_links(cell):
    return [(symbols(a)[0],symbols(b)[0],r) for r,a,b in
            re.findall(r"\\(Con|Ent)\(([^,]+),([^)]+)\)",cell)]


def case_tables(tex,report):
    done=[]
    def get(label):
        done.append(label)
        return table_rows(tex,label)
    for t,c in report.items():
        keys={"Premise":"premise","Candidate A":"candidate1","Candidate B":"candidate2",
              "Claim" if t=="arct" else "Outcome":"claim"}
        input_label="short_arct_input" if t=="arct" else "short_anli_failure_input"
        got={keys[r[0]]:text_hash(r[1]) for r in get(input_label) if r[0] in keys}
        check(got==c["input_hashes"],(t,"printed case input"))
        sides=c["sides"]
        if t=="arct":
            actual=[]
            for side,pair,surface,relation,p,w,clause in (r for r in get("short_arct_links") if r[0] in ("A","B")):
                a,b=symbols(pair);lab=re.search(r"\\texttt\{(Con|Ent)\}",relation).group(1)
                check(sides[side]["atoms"][a]==text_hash(surface) and symbols(clause)==[a,b] and
                      clause.count(r"\neg")==2 and int(re.search(r"\]_\{(\d+)\}",clause).group(1))==int(w),
                      (side,pair,"ARCT clause or source"))
                actual.append((side,a,b,lab,float(p),int(w)))
            expected=[(side,*link) for side,s in sides.items() for link in s["links"]]
            check(Counter(actual)==Counter(expected),"ARCT retained links")
            for side,s in sides.items():
                seen=set()
                for label,linked,count,dc,wr in (r for r in get("short_arct_worlds_"+side.lower())
                                                  if re.fullmatch(side+r"\d+",r[0])):
                    found=relation_links(linked)
                    match=[r for r in s["all_arct_worlds"] if tuple(found)==r["active"]]
                    check(len(match)==1 and ((linked=="no-link")== (not found)) and
                          label==side+str(s["all_arct_worlds"].index(match[0])) and label not in seen,label)
                    row=match[0];seen.add(label)
                    check_precision([count,dc,wr],[row["count"],row["delta"],row["capacity"],
                                    row["witnessed"]/row["clauses"],row["rho"]],label)
                check(len(seen)==s["world_count"],side+" incomplete world table")
        else:
            atom_rows=get("short_anli_atoms"); actual={}
            for r in atom_rows:
                if len(r)!=6 or not any(re.fullmatch(r"\\\([abh]_\{\d+\}\\\)",r[j]) for j in (0,2,4)):continue
                for j in (0,2,4):
                    if r[j]:
                        a,=symbols(r[j]); check(a not in actual,a);actual[a]=text_hash(r[j+1])
            check(actual==dict(sides["A"]["atoms"],**sides["B"]["atoms"]),"alphaNLI atom table")
            for k in ("A","B"):
                for a,h in sides[k]["atoms"].items():check(actual[a]==h,(k,a))
            actual=[]
            for side,targets,source,surface,relation,p,w in (r for r in get("short_anli_links") if r[0] in ("A","B")):
                a,=symbols(source);check(sides[side]["atoms"][a]==text_hash(surface),a)
                lab=re.search(r"\\texttt\{(Con|Ent)\}",relation).group(1)
                actual.extend((side,a,b,lab,float(p),int(w)) for b in symbols(targets))
            check(Counter(actual)==Counter((side,*link) for side,s in sides.items() for link in s["links"]),
                  "alphaNLI retained links")
            dist={}
            for r in get("short_anli_distributions"):
                if not r[0].startswith(r"\(h_"):continue
                b,=symbols(r[0]);check(b not in dist,b);dist[b]=True
                for side,cell in zip("AB",r[1:]):
                    group=sides[side]["groups"][b]
                    if "same " in cell:
                        source,=symbols(cell.split("(each")[0])
                        check([(a,lab) for a,_,lab in group]==[(a,lab) for a,_,lab in sides[side]["groups"][source]],
                              (side,b,"repeated inventory"))
                    else:
                        check("no-link" in cell and Counter(zip(symbols(cell),re.findall(r"\\texttt\{(Con|Ent)\}",cell)))
                              ==Counter((a,lab) for a,_,lab in group),(side,b,"choice inventory"))
                    den=re.search(r"1/(\d+)",cell)
                    check((int(den.group(1)) if den else 1)==len(group)+1,(side,b,"local probability"))
            check(set(dist)==set(sides["A"]["groups"])==set(sides["B"]["groups"]),"alphaNLI target coverage")
            seen=set()
            for side,draw,links,dt,cap,ratio,rho in (r for r in get("short_anli_representative_worlds") if r[0] in ("A","B")):
                i=int(draw); key=side,i;row=sides[side]["draws"][i]
                check(key not in seen and Counter(relation_links(links))==Counter(row["active"]),key)
                seen.add(key)
                nums=number_cells([ratio]);given=nums[0]/nums[1] if len(nums)==2 else nums[0]
                check(close_ratio(given,row["witnessed"]/row["clauses"]),key)
                check_precision([dt,cap,rho],[row["delta"],row["capacity"],row["rho"]],key)
            check(seen=={("A",48),("A",20),("B",98),("B",21)},"Missing representative draw")
    return done


def close_ratio(a,b):
    return math.isclose(a,b,abs_tol=1e-12)


def compare_tex(path,tables,report):
    tex=path.read_text(encoding="utf-8");done=[]
    names={r"\(\alpha\)NLI":"anli","ARCT":"arct","CDED":"cded","iDebate":"idebate","AAE2":"aae2"}
    for key,values in tables.items():
        label=key.split("/")[0]; raw=table_rows(tex,label)
        if label not in done:done.append(label)
        for task,vs in values.items():
            matches=[r[1:] for r in raw if names.get(r[0])==task]
            check(len(matches)==(2 if "/" in key else 1),(key,task,"printed rows"))
            flat=[x for v in vs for x in (v if isinstance(v,tuple) else (v,))]
            check_precision(matches[-1 if key.endswith("/b") else 0],flat,(key,task))
    return done+case_tables(tex,report)
