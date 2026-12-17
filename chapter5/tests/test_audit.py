import copy
from pathlib import Path
import tempfile
import unittest

from chapter3.bundle import load
from chapter5 import audit
from chapter5.audit_print import check_cases, check_tables


class DiagnosticsTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.records = audit.ROOT / "data/audit"
        cls.data = load(cls.records / "errors.json.gz")
        cls.rows = load(cls.records / "probe.json.gz")
        cls.cases = load(cls.records / "cases.json.gz")
        cls.tex = audit.ROOT.parents[1] / "chapters/learned_nli/body.tex"

    def test_fixed_sample_is_independent_of_input_order(self):
        pool = self.data["pools"]["sick"]
        expected = {r["example_id"] for r in self.data["sample"] if r["task"] == "sick"}
        self.assertEqual(audit.frozen_ids(pool[::-1], self.data["salt"]), expected)

    def test_flags_overlap_and_no_link_can_be_correct(self):
        g = dict(kind="O", overlap="RM", actions=[["no-link",None], ["con","A_P_x1"]],
                 accepted=[0], choice=1)
        row = dict(notes=[False, False], groups=[g])
        self.assertEqual(audit.issue_flags(row), (True, True, True, False))
        g.update(overlap="", choice=0)
        self.assertEqual(audit.issue_flags(row), (False, False, False, True))
        g["kind"] = "U"
        g["choice"] = 1
        self.assertEqual(audit.issue_flags(row), (False, False, False, True))

    def test_probe_rejects_a_prediction_inconsistent_with_saved_logits(self):
        row = copy.deepcopy(self.rows[0])
        output = row["outputs"]["learned"][0]
        output[0] = next(l for l in audit.LABELS if l != output[0])
        with self.assertRaisesRegex(ValueError, "logits"):
            audit.probe([row] + self.rows[1:])

    def test_case_labels_bind_the_correct_examples(self):
        if not self.tex.is_file():
            self.skipTest("Thesis source not installed")
        text = self.tex.read_text(encoding="utf-8")
        by = audit.index(self.data["sample"], "sample_id")
        first, second = (r"\label{acl:case:" + key + "}" for key in ("X000015", "X000435"))
        self.assertEqual(len(check_cases(self.cases, by, text, None)), 8)
        for changed in (text.replace(first, ""), text.replace(first, second),
                        text.replace(first, first + "\n" + first)):
            with self.assertRaisesRegex(ValueError, "case labels"):
                check_cases(self.cases, by, changed, None)
        swapped = text.replace(first, "SWAP_CASE").replace(second, first).replace("SWAP_CASE", second)
        with self.assertRaisesRegex(ValueError, "sentences"):
            check_cases(self.cases, by, swapped, None)

    def test_text_and_selected_atom_ids_are_checked(self):
        if not self.tex.is_file():
            self.skipTest("Thesis source not installed")
        text = self.tex.read_text(encoding="utf-8")
        by = audit.index(self.data["sample"], "sample_id")
        for old, new in [(r"Ent ($s_{6}\to t_{4}$).", r"Ent ($s_{7}\to t_{4}$)."),
                         (r"Ent ($s_{6}\to t_{4}$).", r"Con ($s_{6}\to t_{4}$)."),
                         ("2 men look microscope}", "2 men look park}")]:
            self.assertIn(old, text)
            with self.assertRaises(ValueError):
                check_cases(self.cases, by, text.replace(old, new), None)

    def test_printed_table_cannot_use_old_panel_or_counts(self):
        if not self.tex.is_file():
            self.skipTest("Thesis source not installed")
        text = self.tex.read_text(encoding="utf-8")
        counts, _ = audit.errors(self.data)
        families, scores, _ = audit.probe(self.rows)
        for old, new in [("64.07\\pm", "64.52\\pm"), ("1,318 (65.9)", "1,319 (66.0)")]:
            self.assertIn(old, text)
            with self.assertRaises(ValueError):
                check_tables(text.replace(old,new), counts, families, scores)

    def test_release_runs_without_private_data_and_refuses_overwrite(self):
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp) / "audit"
            r = audit.run(self.records, out)
            self.assertEqual((r["errors"], r["targets"], r["probe_predictions"]), (2000,6082,21600))
            self.assertEqual((r["structural_test_ids"],r["training_histories"]), (34377,9))
            self.assertEqual(len(r["case_ids"]), 8)
            self.assertFalse(r["private_checked"] or r["reference_errors"] or r["manuscript_tables"])
            self.assertFalse((out / "examples-local.json.gz").exists())
            with self.assertRaisesRegex(ValueError, "new output directory"):
                audit.run(self.records, out)


if __name__ == "__main__":
    unittest.main()
