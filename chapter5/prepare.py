"""Export the four frozen sentence lists and eighteen main checkpoints. No predictions."""
import argparse
from hashlib import sha256
from pathlib import Path
from shutil import copyfile

from chapter3.bundle import load, save, file_hash
from .inputs import ARCHIVE, CH3, CONTRACT, ROOT, SEEDS, TASKS, align_raw, check, checked, dataset, sentences


def export(archive, heldout, acl, ch3_data, out):
    checked(archive,ARCHIVE)
    gate = load(checked(heldout/"main-inputs.json",CONTRACT))
    check(gate["status"]=="PASS" and not gate["test_used_for_selection"],"Main input contract")
    out.mkdir(parents=True,exist_ok=False)
    meta = dict(source_archive=ARCHIVE, contract=CONTRACT, models={}, sentences={}, encoder={})
    def copy(src, dest, digest):
        dest.parent.mkdir(parents=True,exist_ok=True)
        if not dest.exists():
            copyfile(checked(src,digest), dest)
        checked(dest,digest)
    encoder = acl/"data/models/minilm/MiniLM-L12-H384-uncased-44acabb"
    for f in load(checked(encoder/"manifest.json",gate["encoder"]))["files"]:
        name, digest = f["name"],f["sha256"]
        meta["encoder"][name]=digest
        copy(encoder/name,out/"encoder"/name,digest)
    for t in TASKS:
        spec = gate["tasks"][t]
        name = t+".jsonl"
        digest = meta["sentences"][t] = spec["canonical_rows_sha256"]
        copy(acl/"data/evaluation_inputs"/name,out/name,digest)
        rows = sentences(out,meta,t)
        raws, by_text = align_raw(t,rows,ch3_data)
        old = next((Path(k),v) for k,v in spec["frames"].items() if k.endswith("-frames.json.gz"))
        expected = load(checked(*old))["raw_sha256"]
        check(set(by_text)==set(expected) and all(sha256(raws[i].encode()).hexdigest() in expected[text]
              for text,i in by_text.items()),t+" premise or hypothesis AMR mismatch")
        for s in SEEDS:
            ds = dataset(t)
            for family,x,pathkey,hashkey in [
                ("linker",gate["models"][ds][str(s)],"path","sha256"),
                ("direct",spec["reused"]["direct"][str(s)],"checkpoint","checkpoint_sha256")]:
                key = "%s-%s-%d"%(ds,family,s)
                record = dict(sha256=x[hashkey],config=x["configuration"])
                check(meta["models"].setdefault(key,record)==record,key)
                copy(Path(x[pathkey]),out/"models"/(key+".pt"),record["sha256"])
        print("Prepared",t,len(rows),flush=True)
    check(len(meta["models"])==18,"Unexpected checkpoint count")
    save(out/"manifest.json",meta)
    print("Input manifest:",file_hash(out/"manifest.json"))


if __name__=="__main__":
    ap=argparse.ArgumentParser(description=__doc__)
    for opt in ("archive","heldout","acl"):
        ap.add_argument("--"+opt,type=Path,required=True)
    ap.add_argument("--ch3-data",type=Path,default=CH3/"data/local")
    ap.add_argument("--out",type=Path,default=ROOT/"data/local")
    a=ap.parse_args()
    export(a.archive,a.heldout,a.acl,a.ch3_data,a.out)
