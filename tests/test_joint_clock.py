import unittest
from types import SimpleNamespace
from glm_mega.timing import RankClock,link_offsets


class LinkClock(unittest.TestCase):
    def test_long_return_brackets(self):
        # Batch 122 lost 12,110 ns of common sender offset. Reconstruct
        # that interval at 3.7 s spacing with an independent 20 ppm drift.
        lo,hi=-168585366380,-168585378490
        anchor=200_000_000_000
        a=(lo-40_000,lo+40_000)
        z=(-171545298230,-168569305860)
        clock=RankClock((0,a[0]+4000000,a[1]+4000000),(anchor,*a))
        def probe(ns,left,right):
            return SimpleNamespace(trace=[ns//20,ns//20],issued_ns=ns+left,received_ns=ns+right)
        commands=[probe(anchor,lo,lo+200000),probe(anchor+3700000000,hi-200000,hi)]
        with self.assertRaises(ValueError):
            link_offsets(a,z,[(lo,hi),z],-3922780,14839500)
        bounds=clock.bounds(commands)
        self.assertEqual(bounds,(lo,hi+74000))
        result=link_offsets(a,z,[bounds,z],-3922780,14839500-74000)
        self.assertTrue(bounds[0]<=result["ns"][0]<=bounds[1])
        self.assertEqual(clock.ns(anchor//20),anchor)

    def test_first_d1(self):
        # Measured relative to both idle midpoints. The receiver's half
        # window alone cannot account for the observed 54.195 us skew.
        a,z=(-88045,88045),(-53550,53550)
        tx,rx,pub,ack=16818503194975,16818503140780,16818508358360,16818508450635
        out=link_offsets(a,z,[a,z],tx-rx,ack-pub)
        x,y=out["ns"]
        self.assertTrue(a[0]<=x<=a[1] and z[0]<=y<=z[1])
        self.assertTrue(tx+x<=rx+y<=pub+y<=ack+x)
        self.assertEqual(out["source"],"idle+live")

    def test_stale_probe_and_impossible_order(self):
        a,z=(-10,10),(-5,5)
        live=[(-60,10),(-30,80)]
        self.assertEqual(link_offsets(a,z,live,90,99)["source"],"live")
        for args in [(11,10),(141,200)]:
            with self.assertRaises(ValueError):
                link_offsets(a,z,live,*args)
