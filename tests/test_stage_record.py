"""Rank complete versions on the same phase, input and arithmetic budget."""
from unittest import TestCase
from glm_mega.stage_record import compare_runs


def case(name, ms, *, source="a", correct=True):
    return ([dict(scope="pp0",version=name,batch_id=i,correct=correct,
                  first_difference=None,graph_ok=True,ms=t,limit_ms=10,
                  plan={"pp0":{"ms":8}},timing_ok=t<=10,reference="D1",
                  cards=[8,9,10,11],timebase="test",scenario="D1",phase="steady",
                  first_graph=False,graph_switch=False,graph=1,d=1,p=0,y=1,
                  req=[[4096,1]],requests=[[1,1]],row_map=[0],sample_rows=[0])
             for i,t in enumerate(ms)], {"D1":{"input":source}})


class Ranking(TestCase):
    def test_no_splicing_or_credit_for_extra_samples(self):
        result=compare_runs(case("old",[9,10,20]),case("new",[11,11,8,7,6]))
        self.assertEqual(result["winner"],"old")
        self.assertEqual(result["matched"],3)
        self.assertEqual(result["versions"][1]["unmatched_ids"],[3,4])

    def test_tie_break_and_exact_limit(self):
        result=compare_runs(case("old",[10,12]),case("new",[9,11]))
        self.assertEqual(result["winner"],"new")
        self.assertEqual([v["passed"] for v in result["versions"]],[1,1])

    def test_reject_different_work_or_incorrect_run(self):
        for other in (case("wrong",[8],correct=False),case("other",[8],source="b")):
            with self.assertRaises(ValueError):
                compare_runs(case("old",[9]),other)

    def test_pp1_comparison(self):
        def back(name,times):
            rows,refs=case(name,times)
            for r in rows:
                r.update(scope="pp1",plan={"pp1":{"ms":8}},matches_ordered_reference=True,
                         matches_canonical_feedback=True)
            return rows,refs
        old=back("original",[10,11])
        new=back("next",[9,10])
        result=compare_runs(old,new,scope="pp1")
        self.assertEqual(result["winner"],"next")
        self.assertEqual([r["delta_ms"] for r in result["batches"]],[-1,-1])
        for flag in ("matches_ordered_reference","matches_canonical_feedback"):
            new[0][0][flag]=False
            with self.assertRaises(ValueError):
                compare_runs(old,new,scope="pp1")
            new[0][0][flag]=True
        for r in new[0]:
            r["plan"]["pp1"]["loads"]=[1,2,3,4]
        with self.assertRaises(ValueError):
            compare_runs(old,new,scope="pp1")


class Campaign(TestCase):
    def test_resolve_launch_order_without_running_the_launcher(self):
        from pathlib import Path
        from tempfile import TemporaryDirectory
        from glm_mega.stage_restore import case_order
        with TemporaryDirectory() as temp:
            archive=Path(temp)
            (archive/"run.sh").write_text("stage --cases D1 M128 D1 --baseline first.json")
            self.assertEqual(case_order(archive),["D1","M128","D1"])
            cases=archive/"cases.txt"
            cases.write_text("D1\nG4\nG6\nD1\n")
            self.assertEqual(case_order(archive),["D1","G4","G6","D1"])
            cases.write_text("D1\n../bad\n")
            with self.assertRaises(ValueError):
                case_order(archive)

    def test_replay_name(self):
        from glm_mega.stage_record import run_name
        version="0a"*32
        self.assertEqual(run_name(version),"0a0a0a0a")
        self.assertEqual(run_name(version,"G1-full"),"0a0a0a0a-G1-full")
        for invalid in ("","/","..","a/../b"):
            with self.assertRaises(ValueError):
                run_name(version,invalid)
