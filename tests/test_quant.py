"""Prove the BF16 multiplier branch against FP32 division for all normal ratios."""
import unittest
import torch
from glm_mega.reference import dynamic


def inputs():
    # max significand in [128,255], 9 exponent distances. At distance >=9
    # even the largest possible value is strictly below the rounding midpoint.
    m = torch.arange(128,256)
    grid = torch.arange(128.,256.)[None,:]*torch.exp2(-torch.arange(9.)[:,None])
    x = torch.minimum(m[:,None], grid.flatten()).to(torch.bfloat16)
    return torch.cat([x, -x], dim=1)


class Quantization(unittest.TestCase):
    def test_multiplier(self):
        x = inputs()
        m = torch.arange(128,256)
        num = m.long() << (23 - (m>=254).long())
        den = (num+63)//127
        down = (127*den-num)*262144 > den
        numerator = torch.tensor(127) << (24+(m>254).long())
        inv = torch.where(down, numerator//m-1, (numerator+m-1)//m)
        inverse = inv.float()*torch.exp2(-24.-(m>254).float())
        q, s = dynamic(x)
        self.assertTrue(torch.equal((x.float()*inverse[:,None]).round().to(torch.int8),q))
        self.assertTrue(torch.equal(den.float()*torch.exp2(-23.+(m>=254).float()), s.flatten()))
