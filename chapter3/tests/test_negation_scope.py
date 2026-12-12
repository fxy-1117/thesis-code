import itertools
import unittest

from chapter3.amr_translator import translate, translate_with_audit
from chapter3.amr_translator.primitives import AMRTripleConversionError


def truth(node, values):
    op = node["op"]
    if op == "atom":
        return values[node["id"]]
    if op == "not":
        return not truth(node["arg"], values)
    if op in ("and", "or"):
        return (all if op == "and" else any)(truth(x, values) for x in node["args"])
    raise AssertionError(op)


class NegationScopeTest(unittest.TestCase):
    def test_matrix_and_content_minimal_pairs(self):
        for governor in ("say-01", "know-01", "cause-01"):
            for dyadic in (False, True):
                with self.subTest(governor=governor, dyadic=dyadic):
                    outputs = {}
                    for matrix, embedded in itertools.product((False, True), repeat=2):
                        amr = "(s / {}{}{} :ARG1 (r / rain-01{}))".format(
                            governor, " :polarity -" if matrix else "",
                            "" if dyadic else " :ARG0 (b / boy)",
                            " :polarity -" if embedded else "")
                        f = translate(amr)
                        self.assertEqual(len(f["atoms"]), 1)
                        atom = f["atoms"][0]
                        leaf = {"op": "atom", "id": atom["id"]}
                        self.assertEqual(f["formula_ast"], {"op": "not", "arg": leaf} if matrix else leaf)
                        outputs[matrix, embedded] = (atom["expression"], atom["verbalization"])
                    self.assertEqual(outputs[False, True], outputs[True, True])
                    self.assertEqual(outputs[False, False], outputs[True, False])
                    for left, right in zip(outputs[False, False], outputs[False, True]):
                        self.assertNotEqual(left, right)

    def test_shared_event_keeps_its_own_sign_and_an_affirmative_matrix(self):
        frame = translate("(a / and :op1 (s / smoke-02 :ARG0 (i / i) :polarity -)"
                          " :op2 (k / know-01 :ARG0 (y / you) :ARG1 s))")
        ids = {a["verbalization"]: a["id"] for a in frame["atoms"]}
        self.assertEqual(set(ids), {"i smoke", "you know not smoke"})
        for smoke, know in itertools.product((False, True), repeat=2):
            self.assertEqual(truth(frame["formula_ast"], {ids["i smoke"]: smoke,
                                                          ids["you know not smoke"]: know}),
                             not smoke and know)

    def test_signed_subject_is_not_matrix_negation(self):
        f = translate("(c / cause-01 :ARG0 (r / rain-01 :polarity -) :ARG1 (d / delay-01))")
        a, = f["atoms"]
        self.assertEqual(a["expression"]["subject"]["event_polarity"], "-")
        self.assertEqual(a["verbalization"], "not rain cause delay")
        self.assertEqual(f["formula_ast"], {"op": "atom", "id": a["id"]})

    def test_sentence_envelope_preserves_disjunction_truth_table(self):
        for outer, inner in itertools.product(("", " :polarity -"), repeat=2):
            with self.subTest(outer=outer, inner=inner):
                clause = ("(o / or{} :op1 (b / boy{} :poss-of (c / car))"
                          " :op2 (g / girl :poss-of c))").format(outer, inner)
                bare = translate(clause)
                both = translate("(m / multi-sentence :snt1 " + clause + " :snt2 (r / rain-01))")
                surfaces = {a["verbalization"] for a in bare["atoms"]}
                self.assertEqual({a["verbalization"] for a in both["atoms"]}, surfaces | {"rain occurs"})
                for bits in itertools.product((False, True), repeat=len(surfaces) + 1):
                    values = dict(zip(sorted(surfaces | {"rain occurs"}), bits))
                    def evaluate(frame):
                        return truth(frame["formula_ast"], {a["id"]: values[a["verbalization"]] for a in frame["atoms"]})
                    self.assertEqual(evaluate(both), evaluate(bare) and values["rain occurs"])

    def test_reentrant_event_still_has_independent_negative_assertion(self):
        f = translate("(a / and :op1 (s / say-01 :ARG0 (b / boy) :ARG1 (r / rain-01 :polarity -)) :op2 r)")
        by_text = {a["verbalization"]: a["id"] for a in f["atoms"]}
        self.assertIn("rain occurs", by_text)
        rid = by_text["rain occurs"]
        other = {a["id"]: True for a in f["atoms"]}
        self.assertFalse(truth(f["formula_ast"], dict(other, **{rid: True})))
        self.assertTrue(truth(f["formula_ast"], dict(other, **{rid: False})))

    def test_non_event_participants_keep_projection_and_owner_keeps_negation(self):
        for node in ("boy", "covid-19"):
            f = translate_with_audit("(s / see-01 :ARG0 (i / i) :ARG1 (b / " + node + " :polarity -))")
            self.assertEqual(f["frame"]["formula_ast"]["op"], "not")
            self.assertTrue(any("b" in a.get("participant_polarity_source_nodes", ())
                                for a in f["diagnostic_provenance"]))
        f = translate("(r / rain-01 :polarity -)")
        self.assertEqual(f["formula_ast"]["op"], "not")
        self.assertEqual(f["atoms"][0]["verbalization"], "rain occurs")

    def test_unplaced_reentrant_event_is_not_silently_asserted(self):
        amr = ("(a / and :op1 (x / apple) :op2 (y / pear :ARG1-of "
               "(c / contrast-01 :ARG2 (n / eat-01 :ARG1 a :polarity -))))")
        with self.assertRaisesRegex(AMRTripleConversionError, "cannot place embedded event negation"):
            translate(amr)
