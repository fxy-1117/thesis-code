import unittest
from types import SimpleNamespace

from chapter3 import translate
from chapter4.core import solver, worlds
from chapter4.experiment.inputs import SEEDS
from chapter4.experiment.main import build, evaluate_state
from chapter4.experiment.verify import metrics, score_error


class MainTest(unittest.TestCase):
    def setUp(self):
        self.frames = {s: translate(a) for s, a in [
            ("rain", "(r / rain-01)"), ("snow", "(s / snow-01)"),
            ("wind", "(w / wind)")]}

    def state(self, target, lookup):
        row = dict(sample_id="unit", premise="rain", candidate1="rain",
                   candidate2="snow", claim=target)
        return build("arct", 0, row, self.frames, lookup)

    def test_exact_and_directed_cache_keys(self):
        calls = []
        def lookup(a, b):
            calls.append((a,b))
            return "entailment", .8
        state = self.state("wind", lookup)
        self.assertTrue(calls)
        self.assertTrue(all(not x.endswith(".") for pair in calls for x in pair))
        self.assertTrue(all(a!=b for a,b in calls))
        self.assertTrue(all(b==calls[0][1] for a,b in calls))
        def missing(a,b):
            raise KeyError((a,b))
        with self.assertRaises(KeyError):
            self.state("wind", missing)
        self.assertFalse(self.state("rain", missing)["invalid"])
        # Replaying the sampled worlds without memoization yields the same scores.
        pred = evaluate_state(state)
        self.assertEqual([s for _,s,*_rest in pred[1:]], list(SEEDS))
        raw = worlds.evaluate_components(worlds.sample_world_components(state, SEEDS[0], 100, 1.), 1., 100)
        self.assertEqual(pred[1][3:], (raw["expected_rho_a"],raw["expected_rho_b"]))

    def test_invalid_scores_and_ties(self):
        pred = evaluate_state(None)
        self.assertEqual(len(pred), 11)
        self.assertTrue(all(row[2:] == ("Invalid",None,None) for row in pred))
        self.assertEqual(score_error(None,None), (0,None))
        self.assertEqual(score_error(None,0.), (1,None))
        self.assertEqual(score_error(.25,.25), (0,0.))
        self.assertEqual(solver.pairwise_prediction(-.5,-.5), 3)
        self.assertEqual(metrics(["Invalid","Tie"],["A","B"]), dict(strict=0.,eacc=25.,tie=50.))

    def test_integer_confidence_floor(self):
        for p, expected in ((0.570, 57), (0.580, 58), (0.579, 57), (0., 1), (1., 100)):
            with self.subTest(p=p):
                self.assertEqual(solver._weight_from_probability(SimpleNamespace(nli_confidence_p=p)), expected)
