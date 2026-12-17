import unittest

from glm_mega.pp0_summary import finish_wait


class TestFinishWait(unittest.TestCase):
    def test_completion_offsets(self):
        row = dict(clock=[(-10,10),(0,40),(-40,0),(10,30)],
                   detail=[dict(rank=i,interval=[t]) for i,t in enumerate((8,7,8,11))],
                   end_ns=240)
        self.assertEqual(finish_wait(row),(100/1e6,70/1e6,130/1e6,"3"))
        row["clock"]=[(-100,100)]*4
        row["end_ns"]=220
        self.assertEqual(finish_wait(row),(80/1e6,0.,280/1e6,"3"))
        row["end_ns"]+=1
        with self.assertRaises(ValueError):
            finish_wait(row)
