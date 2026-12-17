import unittest
from glm_mega.budget import PREFILL
from glm_mega.g4_replay import measured, plans


class G4ReplayTest(unittest.TestCase):
    def test_curve_and_resource_limits(self):
        reports=[]
        # Published joint examples. They are used only as a unit test.
        example=(103.3359,106.8432,109.5423,114.8777,125.5485,146.8900,200.4991)
        for n,t in zip(PREFILL,example):
            for delta in (0.001,0,-0.001):
                reports.append(dict(scenario=f"M{n}",phase="steady",version="v",scope="joint",
                                    batch_id=len(reports),ms=t+delta,correct=True,graph_ok=True,
                                    graph=n,d=32,y=32,p=n-32,rebuilt=0,req=[(4096,1)]*32+[(0,n-32)]))
        times,ids=measured(reports,"v","joint")
        self.assertEqual(tuple(times.values()),example)
        self.assertEqual(ids[1024],[9,10,11])
        full,rows,pages,empty=plans(times,8192)
        self.assertEqual((full["feasible_rows"],full["expected"]),(8192,4096))
        self.assertEqual(rows["feasible_rows"],1024)
        self.assertLessEqual(rows["expected"],1024)
        self.assertEqual((pages["feasible_rows"],pages["expected"]),(160,128))
        self.assertEqual((empty["queue_depth"],empty["expected"]),(0,32))
        # A different measured curve must be able to move the knee.
        full,*_=plans({n:100.0 for n in PREFILL},8192)
        self.assertEqual(full["expected"],8192)
        with self.assertRaises(ValueError):
            measured(reports[:-1],"v","joint")
        with self.assertRaises(ValueError):
            measured(reports,"v","pp0")
        reports[5]["version"]="other"
        with self.assertRaises(ValueError):
            measured(reports,"v","joint")
