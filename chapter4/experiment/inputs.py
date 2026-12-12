"""The five released candidate mappings and their Monte Carlo seed identities."""
import hashlib
import json
from pathlib import Path

from chapter3 import translate
from chapter3.amr_translator.primitives import AMRTripleConversionError
from chapter3.bundle import file_hash, load

ROOT = Path(__file__).resolve().parents[1]
TASKS = ("anli", "arct", "cded", "idebate", "aae2")
DERIVED = TASKS[2:]
SEEDS = tuple(range(2026, 2036))
TEST_N = dict(zip(TASKS, (400, 444, 400, 400, 350)))
DEV_N = dict(zip(TASKS, (400, 400, 200, 400, 200)))
# The namespace, identity prefix and segment role all enter the submitted RNG seed.
IDENTITY = {
    "anli": ("anli", "anli_0hop_chain_fw_no_gate", "anli_0hop_chain_fw_no_gate", "post_fw"),
    "arct": ("arct", "arct_0hop_chain_fw_uniform", "arct_full_test444_0hop", "fw"),
    "cded": ("arct", "cded_evidence_only_test_0hop_chain_fw_uniform",
             "cded_original::evidence_only::test", "{}_cded_fw"),
    "idebate": ("idebate", "idebate_implicit_claim_0hop", "idebate_test", "{}_effect_idebate"),
    "aae2": ("aae2", "aae2_direct_premises_to_missing_claim_0hop", "aae2_test", "{}_effect_aae2"),
}
CHOICE = ("Invalid", "A", "B", "Tie")


def check(condition, message):
    if not condition:
        raise ValueError(message)


def key(source, target):
    return hashlib.sha256(json.dumps([source, target], ensure_ascii=False,
                                     separators=(",", ":")).encode()).hexdigest()


def candidates(task, row):
    for name in ("candidate1", "candidate2"):
        if task in ("anli", "arct"):
            yield [row["premise"], row[name]], row["claim"]
        elif task == "cded":
            yield [row[name]], row["claim"]
        else:
            yield row["source_components"], row[name]


def checked(data, name):
    path = data / name
    check(file_hash(data / "manifest.json") == load(ROOT / "manifest.json")["data_manifest_sha256"],
          "Unexpected private input manifest")
    checksums = load(data / "manifest.json")["files"]
    check(file_hash(path) == checksums[name], "Wrong input checksum: " + name)
    return path


def cohort(data, task, split):
    obj = load(checked(data, task + "-" + split + ".json.gz"))
    ids = [r["sample_id"] for r in obj["rows"]]
    check(len(set(ids)) == len(ids) == (DEV_N if split == "dev" else TEST_N)[task], task + " IDs")
    return obj


def translate_all(amrs):
    frames = {}
    for text, raw in amrs.items():
        try:
            frames[text] = translate(raw)
        except AMRTripleConversionError:
            frames[text] = None
    return frames
