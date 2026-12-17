"""Isolated CPU page and byte pools. No physical allocations."""
from typing import NamedTuple
import unittest

from glm_mega.admission import Card, choose, forecast, state_bytes


class Progress(NamedTuple):
    committed: int
    pending: int | None = None
    pages: tuple = ()


def cards():
    return [[Card(1 << 36) for _ in range(4)] for _ in range(2)]


class AdmissionTest(unittest.TestCase):
    def test_footprint(self):
        for stage, kda, dsa, gib in [(0, 18, 6, 6.375), (1, 16, 5, 5.3125)]:
            fixed = 1_085_440*kda + 3072*dsa
            self.assertEqual(state_bytes(stage, 1, 8192), fixed + 4*8192*dsa + gib*2**30)
            self.assertEqual(state_bytes(stage, 1, 1), fixed + 512 + 139264*dsa)
        limits = cards()
        limits[0][2] = Card(state_bytes(0, 2, 2)-1)
        plan = forecast({1: Progress(123)}, {2: 3}, limits)
        self.assertEqual(plan["missing"][0][2]["bytes"], 1)
        self.assertEqual(plan["action"], "defer")

    def test_g6(self):
        active = {i: Progress(128*i) for i in (1, 2, 8)}
        limits = cards()
        limits[1][3] = Card(1 << 36, pages=11)
        plan = forecast(active, {9: 384}, limits, releasable=active)
        self.assertEqual((plan["action"], plan["victims"]), ("release", (1, 2)))
        self.assertEqual(plan["missing"][1][3]["pages"], 3)
        self.assertEqual(forecast(active, {9: 384}, limits)["action"], "defer")
        # Only after both confirmations is the caller allowed to remove owners.
        self.assertEqual(forecast({8: active[8]}, {9: 384}, limits)["action"], "admit")
        self.assertEqual(forecast(active, {9: 640}, limits, releasable=active)["victims"], (8,))
        limits[1][3] = Card(1 << 36, pages=14)
        self.assertEqual(forecast(active, {9: 384}, limits, releasable=active)["victims"], ())
        active[1] = Progress(128, 129)
        pending = forecast(active, {9: 384}, limits, releasable=[1])
        self.assertEqual((pending["action"], pending["pages"]), ("defer", 15))
        with self.assertRaises(BlockingIOError):
            forecast(active, {1: 1}, limits)
        full = {i: Progress(4096) for i in range(128)}
        self.assertEqual(forecast(full, {128: 1}, cards(), releasable=full)["action"], "defer")

    def test_g4(self):
        active = {i: Progress(4096) for i in range(32)}
        limits = cards()
        times = {128: 100, 256: 103, 512: 108, 1024: 199}
        prompts = {32: 8193, 33: 11}
        choice = choose(active, active, prompts, limits, times)
        self.assertEqual((choice["graph"], choice["blocks"][32]), (512, 480))
        self.assertEqual((choice["queue_depth"], choice["max_rows"]), (2, 8192))
        # Decode requires one additional page each. Leave two pages for prefill.
        limits[0][1] = Card(1 << 36, pages=33*32+2)
        choice = choose(active, active, prompts, limits, times)
        self.assertEqual((choice["graph"], choice["max_rows"]), (256, 288))
        choice = choose(active, active, {32: 33}, limits, times)
        self.assertEqual((choice["graph"], choice["n"]), (128, 65))
        self.assertEqual(choose(active, active, {}, limits, times)["graph"], 32)
        self.assertIsNone(choose({}, [], {}, limits, times)["graph"])
        with self.assertRaises(ValueError):
            choose({}, [], {1: 2**20+1}, limits, times)


if __name__ == "__main__":
    unittest.main()
