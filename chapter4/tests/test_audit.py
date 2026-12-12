import copy
import unittest

from chapter3.bundle import load
from chapter4.experiment import audit
from chapter4.experiment.audit_cases import case_results, check_precision
from chapter4.experiment.inputs import ROOT, TASKS
from chapter4.experiment.prepare_audit import rows


class FrozenAuditTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.inputs=ROOT/"data/audit"
        cls.data=load(cls.inputs/"decisions.json.gz")
        cls.cases=load(cls.inputs/"cases.json.gz")
        cls.meta={t:audit.indexed(rows(ROOT/"data/split_metadata"/t/"test.csv"),"sample_id") for t in TASKS}

    def test_blind_labels_are_joined_to_positions(self):
        table,blind,_=audit.manual(self.inputs,self.meta,None)
        self.assertEqual(table["cded"][:5],[50,39,9,0,2])
        self.assertEqual(blind,{"cded":[47,49],"idebate":[49,49],"aae2":[93,99]})
        changed=copy.deepcopy(self.meta)
        first=rows(self.inputs/"annotations.csv")[0]
        r=changed[first["dataset"]][first["sample_id"]]
        r["gold"]="2" if r["gold"]=="1" else "1"
        with self.assertRaises(ValueError):
            audit.manual(self.inputs,changed,None)

    def test_errors_are_decisions_not_unique_sources(self):
        tables,_,n,wrong=audit.errors(self.data,self.meta)
        self.assertEqual((n,len(wrong)),(19940,7682))
        self.assertEqual(len({r[:3] for r in wrong}),len(wrong))
        self.assertEqual(tables[audit.TRANSITIONS]["arct"][0],297)
        self.assertAlmostEqual(tables[audit.COMPONENTS]["arct"][2][0],51.32,places=2)
        self.assertAlmostEqual(tables[audit.REFERENCE+"/b"]["arct"][3][0],77.60,places=2)

    def test_missing_seed_is_not_treated_as_a_tie(self):
        t="anli"; i=next(iter(self.data[t])); changed=self.data.copy(); changed[t]=self.data[t].copy()
        r=copy.deepcopy(self.data[t][i]);changed[t][i]=r;r["seeds"].pop("2028")
        with self.assertRaises(ValueError):
            audit.errors(changed,self.meta)
        self.assertEqual(audit.decision(None,None),0)
        self.assertEqual(audit.decision(0,0),3)

    def test_traces_keep_duplicate_surfaces_as_distinct_atoms(self):
        out=case_results(self.cases,self.data)
        self.assertEqual((out["arct"]["wrong_seeds"],out["anli"]["wrong_seeds"]),(9,10))
        a=out["anli"]["sides"]["A"]
        self.assertEqual(a["atoms"]["h2"],a["atoms"]["h3"])
        self.assertTrue(all(x[1]=="h2" for x in a["groups"]["h2"]))
        self.assertTrue(all(x[1]=="h3" for x in a["groups"]["h3"]))
        self.assertEqual(a["world_count"],1440)
        changed=copy.deepcopy(self.cases); changed["anli"]["sides"]["A"]["draws"][0][0]=1
        with self.assertRaises(ValueError):
            case_results(changed,self.data)

    def test_printed_precision_does_not_hide_wrong_counts(self):
        check_precision(["77.60"],[77.599],"rounding")
        with self.assertRaises(ValueError):
            check_precision(["50"],[49],"manual N")


if __name__=="__main__":
    unittest.main()
