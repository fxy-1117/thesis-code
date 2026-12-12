import hashlib
from pathlib import Path
import tempfile
import unittest

from chapter3.amr_translator import translate, translate_with_audit
from chapter3.bundle import load, rows_hash
from chapter3.hard_sat import assemble_pair, choose_sources, clauses_for, predict_amrs, predict_frames
from chapter3.reproduce import GRID, nli_dev


def leaf(key):
    return {"op": "atom", "id": key}


def frame(ast, **surfaces):
    return {"formula_ast": ast, "atoms": [{"id": key, "verbalization": text}
                                         for key, text in surfaces.items()]}


class ChapterThreeTest(unittest.TestCase):
    def test_post_formula_merge_is_absent(self):
        a = translate_with_audit("(g / good-02 :ARG1 (b / boy) :degree (v / very))")
        self.assertEqual(a["merges"], [])
        self.assertEqual(a["rejected_templates"], {})
        self.assertEqual(a["frame"]["formula_ast"], {"op": "and", "args": [leaf("x1"), leaf("x2")]})
        self.assertEqual([x["verbalization"] for x in a["frame"]["atoms"]], ["boy good", "good has degree very"])

    def test_same_event_triples_stay(self):
        for raw, signature in [("(r / run-01 :ARG0 (b / boy) :time (m / morning))", "arg0+time"),
                               ("(e / eat-01 :ARG0 (b / boy) :ARG1 (a / apple))", "arg0+arg1")]:
            atom, = translate(raw)["atoms"]
            self.assertEqual((atom["expression"]["kind"], atom["expression"]["join_signature"]), ("triple", signature))

    def test_distinct_ids_with_identical_surfaces_are_not_one_proposition(self):
        p = frame({"op": "and", "args": [leaf("x1"), {"op": "not", "arg": leaf("x2")}]},
                  x1="person use internet", x2="person use internet")
        h = frame(leaf("x1"), x1="something else")
        c = assemble_pair(p, h)
        self.assertEqual((list(c["sources"]), list(c["targets"])), ([1, 2], [3]))
        self.assertEqual(predict_frames(p, h, lambda *_: 0., None, .75, .60, True), "neu")
        p["formula_ast"]["args"][1]["arg"] = leaf("x1")
        p["atoms"].pop()
        self.assertEqual(predict_frames(p, h, lambda *_: 0., None, .75, .60, True), "invalid")

    def test_many_targets_can_select_one_source_and_thresholds_are_inclusive(self):
        p = frame(leaf("x1"), x1="p")
        h = frame({"op": "and", "args": [leaf("x1"), leaf("x2")]}, x1="q", x2="r")
        opts = choose_sources(assemble_pair(p, h), lambda *_: .75)
        self.assertEqual([o["source"] for o in opts], [1, 1])
        for o in opts:
            o.update(label="contradiction", confidence=.60)
        self.assertEqual(clauses_for(opts, .75, .60), [[-1, -2], [-1, -3]])
        calls = []
        def nli(a, b):
            calls.append((a, b))
            return "neutral", .60
        self.assertEqual(predict_frames(p, h, lambda *_: .75, nli, .75, .60), "ent")
        self.assertEqual(calls, [("p", "q"), ("p", "r")])

    def test_end_to_end_and_missing_frame(self):
        r = "(r / run-01 :ARG0 (b / boy))"
        self.assertEqual(predict_amrs(r, r, None, lambda *_: ("entailment", 1.), 1., 1.), "ent")
        self.assertEqual(predict_frames(None, None, None, None, .75, .60), "invalid")

    def test_development_scans_raw_amrs_and_checks_every_prediction(self):
        data = dict(amrs=["(r / run-01 :ARG0 (b / boy))", "(w / walk-01 :ARG0 (b / boy))"],
                    rows=[["ex1", "con", 0, 1]])
        # Match thresholds above .75 reject the link; otherwise the NLI threshold decides Con or Ent.
        labels = bytes(2 if tm > .75 else 1 if tc <= .60 else 0 for tm, tc in GRID)
        matrices = []
        for (tm, tc), label in zip(GRID, labels):
            cm = [[0]*4 for _ in range(3)]
            cm[1][label] = 1
            matrices.append([tm, tc, cm])
        expected = dict(id_gold=rows_hash([["ex1", "con"]]), predictions=hashlib.sha256(labels).hexdigest(),
                        confusions=rows_hash(matrices), thresholds=[0., 0.])
        refs = dict.fromkeys(("snli", "mnli", "sick"), expected)
        opened = []
        def read(name):
            self.assertIn(name, [t + "-dev.json.gz" for t in refs])
            opened.append(name)
            return data
        with tempfile.TemporaryDirectory() as d:
            lock, grids = nli_dev(read, Path(d), refs, (lambda *_: .75, lambda *_: ("contradiction", .60)))
            self.assertEqual(opened, [t + "-dev.json.gz" for t in refs])
            self.assertEqual(lock, load(Path(d) / "nli-thresholds.json"))
            self.assertEqual(grids["sick-dev"]["selected"]["accuracy"], 1.)
            self.assertGreater(grids["sick-dev"]["max_f1_ties"], 1)
