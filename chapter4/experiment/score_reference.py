"""Apply the integer-weight score corrections without replacing the frozen records."""
from chapter3.bundle import file_hash, load
from .inputs import ROOT, check


def updates():
    path=ROOT/"data/definition42-scores.json.gz"
    check(file_hash(path)==load(ROOT/"manifest.json")["definition42_scores_sha256"], "Score revision checksum")
    return load(path)


def main_scores(test):
    for task,idx,sid,seed,a,b,c,d in updates()["main"]:
        row=test[task]["Top-Link:0" if seed==0 else f"PWAL:{seed}"][idx]
        check(row[0]==sid and row[3:]==[a,b], "Frozen main resistance changed")
        row[3:]=[c,d]


def audit_scores(data):
    changes=updates()
    for task,idx,sid,seed,a,b,c,d in changes["main"]:
        record=data[task][sid];row=record["top"] if seed==0 else record["seeds"][str(seed)]
        check(record["index"]==idx and row[1:]==[a,b],"Frozen audit resistance changed")
        row[1:]=[c,d]
    for task,sid,seed,*values in changes["components"]:
        check(str(seed) in data[task][sid]["components"],"Unknown error attribution")
        data[task][sid]["components"][str(seed)]=values
    for task,sid,old,new in changes["reference"]:
        check(data[task][sid]["ref"]==old,"Frozen exact/capped reference changed")
        data[task][sid]["ref"]=new
