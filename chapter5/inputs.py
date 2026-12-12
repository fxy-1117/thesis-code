from pathlib import Path
import json

from chapter3 import translate
from chapter3.amr_translator.primitives import AMRTripleConversionError
from chapter3.bundle import load, file_hash

ROOT = Path(__file__).resolve().parent
CH3 = ROOT.parent / "chapter3"
TASKS = {"snli": 9824, "mnlim": 9815, "mnlimm": 9832, "sick": 4906}
SEEDS = (2026, 2027, 2028)
SYSTEMS = ("direct", "transfer", "linker")
RELEASE = load(ROOT/"manifest.json")
ARCHIVE = RELEASE["archive_sha256"]
CONTRACT = RELEASE["heldout_contract_sha256"]
INPUT_SHA256 = RELEASE["input_manifest_sha256"]


def check(ok, msg):
    if not ok:
        raise ValueError(str(msg))


def checked(path, digest):
    check(file_hash(path) == digest, "Wrong checksum: " + str(path))
    return path


def dataset(task):
    return "mnli" if task.startswith("mnli") else task


def sentences(data, meta, task):
    path = checked(data / (task+".jsonl"), meta["sentences"][task])
    with path.open("rb") as f:
        rows = [json.loads(line) for line in f]
    check(len(rows) == len({r["id"] for r in rows}) == TASKS[task], task+" ID count")
    return rows


def align_raw(task, rows, ch3_data):
    name = task+"-test.json.gz"
    obj = load(checked(ch3_data / name, load(CH3/"manifest.json")["inputs"][name]))
    check(len(obj["rows"])==len(rows), task+" input count")
    by_text = {}
    for r,(i,g,p,h) in zip(rows,obj["rows"]):
        check((r["id"],r["label"])==(i,g), task+" ID/gold alignment")
        for side,idx in (("premise",p),("hypothesis",h)):
            text = r[side]
            check(by_text.setdefault(text,idx)==idx, "Conflicting AMR for "+text)
    return obj["amrs"], by_text


def frames_for(rows, raws, by_text):
    frames = {}
    for r in rows:
        for side in ("premise","hypothesis"):
            t = r[side]
            if t not in frames:
                try:
                    frames[t] = (translate(raws[by_text[t]]), None)
                except AMRTripleConversionError as e:
                    frames[t] = (None, repr(e))
    return frames
