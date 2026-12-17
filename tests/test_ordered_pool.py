"""Compare CPU score bits before and after the 32-query and causal cuts."""
from pathlib import Path
import subprocess
import tempfile
import unittest
from unittest.mock import patch

import torch

from glm_mega import ordered_pool as op
from glm_mega.check_dsa import _select, _whole64
from glm_mega.select_audit import cut
from glm_mega.snapshot import compare


class TestOrderedPool(unittest.TestCase):
    def test_irregular_prompt_and_continuation(self):
        gen=torch.Generator().manual_seed(5300)
        for history,n in ((0,2081),(8129,62)):
            keys=torch.randn((history+n)//4,128,generator=gen).bfloat16()
            q=torch.randn(n,128,generator=gen)
            q[-1].zero_()
            compare(0,3,"partial query tile",op.select(q,keys,history),
                    op.block_select(q,keys,history))

    def test_order_and_ties(self):
        gen = torch.Generator().manual_seed(5300)
        history, n = 2039, 42
        keys = torch.randn((history+n)//4,128,generator=gen).bfloat16()
        q = torch.randn(n,128,generator=gen)
        q[33].zero_()
        with tempfile.TemporaryDirectory() as directory:
            lib = Path(directory)/"scores.so"
            subprocess.run(["g++","-O3","-std=c++17","-shared","-fPIC","-fopenmp",
                            "-march=armv8.2-a","-fno-fast-math","-ffp-contract=off",
                            "cpu/ordered_pool.cpp","-o",str(lib)],check=True)
            with patch.object(op,"LIBRARY",lib):
                op._kernel.cache_clear()
                self.addCleanup(op._kernel.cache_clear)
                raw = op.scores(q[32:], keys.float(), history+32)
                for t in range(32,n):
                    prod = keys[:(history+t+1)//4].float()*q[t]
                    expected = _whole64(prod[:,:64]+prod[:,64:])
                    compare(t,3,"pool score",expected,raw[t-32,:len(prod)])
                compare(0,3,"selected",_select(q,keys,history),op.select(q,keys,history))
                positions = torch.tensor([0, 1, 3, *range(5,n)])
                raw = op.audit_scores(q[positions], keys.float(), positions+history)
                for j,t in enumerate(positions.tolist()):
                    visible = (history+t+1)//4
                    prod = keys[:visible].float()*q[t]
                    compare(t,3,"scattered",_whole64(prod[:,:64]+prod[:,64:]),raw[j,:visible])
                    self.assertTrue(raw[j,visible:].isneginf().all())

    def test_cut_keeps_both_ids_at_and_adjacent_to_ties(self):
        scores = torch.arange(32768,dtype=torch.float32).repeat(5,1)
        for row,k in enumerate((510,511,512)):
            scores[row,-k-2] = scores[row,-k-1]
        scores[3].zero_()
        scores[4,-11] = scores[4,-12]
        for x in (scores, scores.double()):
            full = x.argsort(dim=1,descending=True,stable=True)
            selected,pair,values,gap = cut(x)
            self.assertTrue(torch.equal(selected,full[:,:512].sort(1).values))
            self.assertTrue(torch.equal(pair,full[:,511:513]))
            self.assertTrue(torch.equal(values,x.gather(1,pair)))
            self.assertTrue(torch.equal(gap,values[:,0]-values[:,1]))
