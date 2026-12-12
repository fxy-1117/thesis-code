import unittest

import torch

from chapter3 import translate
from chapter5.inputs import TASKS
from chapter5.linker.inventory import build_linker_examples
from chapter5.linker.model import legal_choice_log_probabilities, single_map_choice_vector
from chapter5.linker.sat import classify_trace, LABELS
from chapter5.verify import differing_fields, flat, measure


class MainResultsTest(unittest.TestCase):
    def test_only_exact(self):
        frame = translate("(r / rain-01)")
        rows = [dict(id="a",label="ent",premise="rain",hypothesis="rain")]
        (ex,),bad,_ = build_linker_examples(rows,{"rain":(frame,None)})
        self.assertFalse(bad)
        self.assertEqual(ex["targets"],[])
        self.assertEqual(len(ex["trace"].exact_match_links),1)
        self.assertEqual(LABELS[classify_trace(ex["trace"],[],())[0]],"ent")

    def test_map_order_and_relations(self):
        source,target = translate("(r / rain-01)"),translate("(s / snow-01)")
        (ex,),_,_ = build_linker_examples([dict(id="a",label="neu",premise="rain",hypothesis="snow")],
                                           {"rain":(source,None),"snow":(target,None)})
        item, = ex["targets"]
        self.assertEqual([c["relation"] for c in item["choices"]],["no-link","con","ent"])
        self.assertEqual([LABELS[classify_trace(ex["trace"],[item],(k,))[0]] for k in range(3)],["neu","con","ent"])
        p=legal_choice_log_probabilities(torch.zeros(1,3))
        self.assertEqual(single_map_choice_vector([p]),(0,))

    def test_invalid_is_not_an_empty_valid_map(self):
        row=dict(id="a",gold="neu",prediction="invalid",invalid=True,choices=[],invalid_stage="formula_or_trace")
        self.assertEqual(flat(measure([row]))[-1],1.)
        self.assertEqual(differing_fields(dict(row,selected_relations=[]),row,True),["selected_relations"])
        a=dict(row,prediction="ent",invalid=False,choices=[2],selected_relations=["ent"])
        b=dict(a,choices=[4])
        self.assertEqual(differing_fields(a,b,True),["choices"])

    def test_expected_number_of_comparisons(self):
        self.assertEqual(sum(TASKS.values())*(1+3*3),343770)
