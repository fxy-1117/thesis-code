"""Run the four main systems on the frozen evaluation splits."""
import argparse
import gc
import logging
import os
from pathlib import Path
import platform

from chapter3.amr_translator import verify_resources
from chapter3.bundle import file_hash, load, save, tree_hash
from chapter3.hard_sat import prepare_case, case_label
from chapter3.scores import ScoreTable
from .inputs import CH3, ROOT, TASKS, SEEDS, SYSTEMS, INPUT_SHA256, align_raw, check, checked, dataset, frames_for, sentences

FIELDS = ("id","gold","prediction","invalid","choices","selected_relations","invalid_stage","invalid_reason")


def compact(r):
    return {k:r[k] for k in FIELDS if k in r}


def run(a):
    meta = load(checked(a.data/"manifest.json",INPUT_SHA256))
    shared = load(CH3/"manifest.json")
    check(tree_hash(CH3/"amr_translator")==shared["translator_tree_sha256"],"Shared translator checksum")
    verify_resources()
    logging.getLogger("penman").setLevel(logging.ERROR)
    out = a.out
    out.mkdir(parents=True,exist_ok=False)
    hard = a.part in ("all","hard")
    neural = a.part in ("all","neural")
    if hard:
        scores = ScoreTable.read(checked(a.scores,shared["scores"]))
    if neural:
        import torch
        from .linker import inference, inventory
        torch.set_num_threads(1)
        device = torch.device(a.device)
        if device.type == "cuda":
            check(torch.cuda.is_available(),"CUDA not available")
        for name,h in meta["encoder"].items():
            checked(a.data/"encoder"/name,h)
    cells = []
    for t in a.tasks:
        rows = sentences(a.data,meta,t)
        raws, index = align_raw(t, rows, a.ch3_data)
        if a.limit:
            rows = rows[:a.limit]
        frames = frames_for(rows, raws, index)
        del raws,index
        if hard:
            tm,tc = shared["nli_dev"][dataset(t)]["thresholds"]
            result = []
            for r in rows:
                case = prepare_case(frames[r["premise"]][0],frames[r["hypothesis"]][0],scores.cosine,scores.nli)
                pred = case_label(case,tm,tc,verify=True).lower()
                result.append(dict(id=r["id"],gold=r["label"],prediction=pred,invalid=pred=="invalid"))
            name=t+"-hard.json.gz"
            save(out/name,result)
            cells.append(dict(task=t,system="hard",seed=None,n=len(rows),output=file_hash(out/name),
                              thresholds=[tm,tc]))
            print("Wrote",name,len(rows),flush=True)
            del result
        if neural:
            prepared = inventory.build_linker_examples(rows,frames)
        del frames
        if not neural:
            continue
        for seed in a.seeds:
            for system in SYSTEMS:
                key = "%s-%s-%d"%(dataset(t),"direct" if system=="transfer" else system,seed)
                record = meta["models"][key]
                schema = ("clean-hard-latent-linker-model-v1" if system=="linker" else
                          dataset(t)+"-direct-minilm-checkpoint-v1")
                model = inference.Checkpoint(checked(a.data/"models"/(key+".pt"),record["sha256"]),
                                              schema,a.data/"encoder",record["config"])
                if system=="direct":
                    result,audit = inference._evaluate_direct(t,seed,device,checkpoint=model,rows=rows)
                else:
                    tag = "hard_latent" if system=="linker" else "direct_nli_as_linker"
                    result,audit = inference._evaluate_atom_system(t,tag,seed,device,checkpoint=model,rows=rows,prepared=prepared)
                name="%s-%s-%d.json.gz"%(t,system,seed)
                save(out/name,[compact(r) for r in result])
                cells.append(dict(task=t,system=system,seed=seed,n=len(result),output=file_hash(out/name),
                                  checkpoint_sha256=record["sha256"],audit=audit))
                print("Wrote",name,len(result),flush=True)
                del result,model
                gc.collect()
                if device.type=="cuda":
                    torch.cuda.empty_cache()
        del prepared
        gc.collect()
    receipt=dict(cells=cells,limit=a.limit,input_sha256=INPUT_SHA256,python=platform.python_version())
    if neural:
        receipt.update(torch=torch.__version__,device=str(device),cuda=torch.version.cuda,
                       matmul_tf32=torch.backends.cuda.matmul.allow_tf32)
    save(out/"completed.json",receipt)


if __name__=="__main__":
    os.environ.update(TRANSFORMERS_OFFLINE="1",HF_HUB_OFFLINE="1",TOKENIZERS_PARALLELISM="false")
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--data",type=Path,default=ROOT/"data/local")
    ap.add_argument("--ch3-data",type=Path,default=CH3/"data/local")
    ap.add_argument("--scores",type=Path,default=CH3/"data/scores.json.gz")
    ap.add_argument("--out",type=Path,required=True)
    ap.add_argument("--tasks",nargs="+",choices=TASKS,default=list(TASKS))
    ap.add_argument("--seeds",nargs="+",type=int,choices=SEEDS,default=list(SEEDS))
    ap.add_argument("--part",choices=("hard","neural","all"),default="all")
    ap.add_argument("--limit",type=int,default=0,help="Pilot only; 0 selects the full split.")
    ap.add_argument("--device",choices=("cuda","cpu"),default="cuda")
    args=ap.parse_args()
    check(args.limit>=0 and len(set(args.seeds))==len(args.seeds) and len(set(args.tasks))==len(args.tasks),
          "Invalid or duplicate run selections")
    run(args)
