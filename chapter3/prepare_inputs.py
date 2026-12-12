"""One-time import of the frozen local inputs and independent reference predictions."""
import argparse
import csv
import hashlib
import json
from contextlib import ExitStack
from functools import lru_cache
from pathlib import Path
from shutil import copyfile
import sqlite3
import zlib

from .bundle import load, save, file_hash, rows_hash


def csv_rows(path):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def checked(path, expected):
    if file_hash(path) != expected:
        raise ValueError("Input hash mismatch: " + str(path))
    return load(path)


def raw_lookup(stack, raw_cache, supplement):
    def db(path):
        con = sqlite3.connect(path.resolve().as_uri() + "?mode=ro&immutable=1", uri=True)
        stack.callback(con.close)
        return con

    corpus = db(raw_cache / "corpus.sqlite3")
    mnli = db(raw_cache / "mnli_train.sqlite3")
    extensions = [db(p) for p in (supplement, raw_cache / "snli_additions.sqlite3")]
    index = {}
    for key, seq in corpus.execute("SELECT text_key,seq FROM units ORDER BY seq"):
        index.setdefault(key, []).append(seq)

    @lru_cache(maxsize=60000)
    def find(text, hashes):
        key = hashlib.sha256(text.encode()).hexdigest()
        def matches(raw):
            return raw and hashlib.sha256(raw.encode()).hexdigest() in hashes
        for con in extensions:
            row = con.execute("SELECT payload_zlib,payload_sha256 FROM raw_amr WHERE text_key=?", (key,)).fetchone()
            if row:
                payload = zlib.decompress(row[0])
                if hashlib.sha256(payload).hexdigest() != row[1]:
                    raise ValueError("Damaged parser record: " + key)
                unit = json.loads(payload)
                if unit["text"] == text and not unit.get("error") and matches(unit.get("raw_amr")):
                    return unit["raw_amr"]
        for seq in index.get(key, ()):
            row = corpus.execute("SELECT input_zlib FROM units WHERE seq=?", (seq,)).fetchone()
            unit = json.loads(zlib.decompress(row[0]))
            if unit["text"] == text and not unit.get("raw_error") and matches(unit.get("raw_amr")):
                return unit["raw_amr"]
        row = mnli.execute("SELECT text_value,raw_amr FROM raw_amr WHERE text_sha256=? AND status='ok'", (key,)).fetchone()
        if row and row[0] == text and matches(row[1]):
            return row[1]
        raise ValueError("Cannot recover the frozen AMR: " + key)
    return find


def index_rows(rows, fields, raw_by_text, pair):
    texts = list(raw_by_text)
    indices = {t: i for i, t in enumerate(texts)}
    output = []
    for r in rows:
        if pair:
            key, gold = r["sample_id"], {1: "A", 2: "B"}[r["gold"]]
            keys = [r[f].strip() for f in fields]
        else:
            key, gold = r["id"], r["label"]
            keys = [r[f] for f in fields]
        output.append([key, gold] + [indices[t] for t in keys])
    if len({r[0] for r in output}) != len(rows):
        raise ValueError("Duplicate example ID")
    return dict(amrs=[raw_by_text[t] for t in texts], rows=output)


def prepare_dev(thesis, dest):
    source = thesis / "output/experiments/ch3-a1-local-dev-thresholds-20261208/run-01/development"
    manifest = load(Path(__file__).with_name("manifest.json"))
    lock = checked(source / "dev-lock.json", manifest["nli_dev_lock"])
    for task in manifest["nli_dev"]:
        name = task + "-dev.json.gz"
        raw = source / (task + "-raw.json.gz")
        digest = file_hash(raw)
        if digest != lock["cohorts"][task]["raw_bundle_sha256"] or digest != manifest["inputs"][name]:
            raise ValueError("Unexpected development AMRs: " + task)
        copyfile(raw, dest / name)
    scores = source / "dev-neural-scores.json.gz"
    if file_hash(scores) != manifest["inputs"]["nli-dev-scores.json.gz"]:
        raise ValueError("Unexpected development scores")
    copyfile(scores, dest / "nli-dev-scores.json.gz")


def write_input_hashes(dest):
    save(dest / "inputs.sha256.json", {p.name: file_hash(p) for p in sorted(dest.iterdir())})


def prepare(thesis, raw_cache, dest, dev_only=False):
    dest.mkdir(parents=True, exist_ok=False)
    prepare_dev(thesis, dest)
    if dev_only:
        write_input_hashes(dest)
        return
    inputs = thesis / "chapter6-code/inputs"
    nli_ref = thesis / "tools/translator-a1-formal/run-01/nli"
    hashes = load(inputs / "manifest.json")["cohorts"]
    metrics = load(nli_ref / "verified.json")
    expected = {"nli": {}, "selection": {}}
    with ExitStack() as stack:
        find = raw_lookup(stack, raw_cache, inputs / "raw_cache/raw_amr.sqlite3")
        for task in ("snli", "mnlim", "mnlimm", "sick"):
            name = task + "-test"
            data = checked(inputs / (name + ".json.gz"), hashes[name]["provenance"]["sha256"])
            frozen = load(thesis / "tools/translator-local-id-test/test-01" / (task + "-frames.json.gz"))
            raws = {t: find(t, tuple(digests)) for t, digests in frozen["raw_sha256"].items()}
            save(dest / (name + ".json.gz"), index_rows(data["rows"], ("premise", "hypothesis"), raws, False))
            predictions = csv_rows(nli_ref / (task + ".csv"))
            expected["nli"][name] = dict(rows=rows_hash([r["id"], r["gold"], r["replayed"]] for r in predictions),
                    confusion=metrics["results"][task]["confusion"], thresholds=metrics["thresholds"][task])
            print("Prepared", name, len(data["rows"]), flush=True)
    source = thesis / "chapter5-code/inputs"
    selection = thesis / "chapter3-code/thesis-results/a1-supplied-selection-20261119-01"
    meta = load(selection / "results.json")["inputs"]
    for task in ("arct", "anli"):
        grid = csv_rows(selection / (task + "-dev-grid.csv"))
        expected["selection"][task + "-grid"] = rows_hash(
            [float(r["tau_m"]), float(r["tau_c"])] + [int(r[k]) for k in ("correct", "wrong", "ties", "invalid")]
            for r in grid)
        for split in ("dev", "test"):
            name = task + "-" + split
            data = checked(source / (name + ".json.gz"), meta[name]["input_sha256"])
            save(dest / (name + ".json.gz"), index_rows(data["rows"], ("premise", "candidate1", "candidate2", "claim"),
                                                         data["raw_amr"], True))
            ref = csv_rows(selection / (task + ("-dev-selected.csv" if split == "dev" else "-test.csv")))
            expected["selection"][name] = rows_hash([r[k] for k in ("sample_id", "gold", "left", "right", "decision", "outcome")] for r in ref)
    expected["selection"]["thresholds"] = {t: [v["tau_m"], v["tau_c"]] for t, v in
            load(selection / "dev-lock.json")["selected"].items()}
    save(dest / "reference.json", expected)
    write_input_hashes(dest)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--thesis", type=Path, required=True)
    ap.add_argument("--raw-cache", type=Path, help="Raw AMR cache for the full input bundle")
    ap.add_argument("--dev-only", action="store_true", help="Export only the three NLI development splits and scores")
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    if not args.dev_only and not args.raw_cache:
        ap.error("--raw-cache is required unless --dev-only is set")
    prepare(args.thesis.resolve(), args.raw_cache, args.out.resolve(), args.dev_only)
