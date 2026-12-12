import tempfile
import unittest
from pathlib import Path

from chapter3.hard_sat import assemble_pair, case_label, decision, join_statements, prepare_case
from chapter3.reproduce import nli_metrics
from chapter3.scores import ScoreTable


def frame(*texts):
    atoms = [dict(id="x%d" % i, verbalization=t) for i, t in enumerate(texts, 1)]
    nodes = [dict(op="atom", id=a["id"]) for a in atoms]
    return dict(formula_ast=nodes[0] if len(nodes) == 1 else dict(op="and", args=nodes), atoms=atoms)


class Selection(unittest.TestCase):
    def test_statement_occurrences_and_targetwise_matching(self):
        p, w, h = frame("shared"), frame("shared"), frame("t1", "t2")
        source = join_statements([p, w])
        self.assertEqual(assemble_pair(source, h)["sources"], {1: "shared", 2: "shared"})
        case = prepare_case(source, h, lambda *_: .75, lambda *_: ("neutral", .8))
        self.assertEqual([o["source"] for o in case["options"]], [1, 1])
        memo = {}
        self.assertEqual(case_label(case, .75, 1, True, memo), "Ent")
        self.assertEqual(case_label(case, .8, 1, True, memo), "Neu")
        self.assertEqual(case_label(prepare_case(join_statements([None, w]), h, None, None), 0, 0), "Invalid")

    def test_pairwise_decisions(self):
        for a in ("Ent", "Con", "Neu", "Invalid"):
            for b in ("Ent", "Con", "Neu", "Invalid"):
                expected = ("Invalid" if "Invalid" in (a, b) else
                            {(True, False): "A", (False, True): "B"}.get((a == "Ent", b == "Ent"), "Tie"))
                self.assertEqual(decision(a, b), expected)
                self.assertEqual(decision(a.lower(), b.lower()), expected)
        with self.assertRaises(ValueError):
            decision("Neutralish", "Ent")

    def test_invalid_is_an_error_in_the_gold_class(self):
        m = nli_metrics([[1, 0, 0, 1], [0, 1, 0, 0], [0, 0, 1, 0]])
        self.assertEqual((m["n"], m["invalid"], m["accuracy"], m["recalls"]["ent"]), (4, 1, .75, .5))
        self.assertAlmostEqual(m["macro_f1"], (2/3+1+1)/3)

    def test_score_table_preserves_direction_and_rejects_missing_scores(self):
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / "scores.gz"
            t = ScoreTable()
            s, n = t.record(lambda a, b: .75, lambda a, b: ("contradiction", .90))
            self.assertEqual(s("b", "a"), s("a", "b"))
            n("b", "a")
            t.write(path)
            loaded = ScoreTable.read(path)
            self.assertEqual(loaded.cosine("a", "b"), .75)
            self.assertEqual(loaded.nli("b", "a"), ("contradiction", .9))
            with self.assertRaises(KeyError):
                loaded.nli("a", "b")
