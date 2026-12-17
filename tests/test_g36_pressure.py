"""Match the resident controller's committed-page accounting under pressure."""
import unittest

from glm_mega.admission import Card
from glm_mega.protocol import Feedback
from glm_mega.scheduling import Scheduler


def scheduler(pages):
    limits = [[Card(1 << 36) for _ in range(4)] for _ in range(2)]
    limits[1][3] = Card(1 << 36, pages=pages)
    return Scheduler(limits)


class PressureTest(unittest.TestCase):
    def test_missing_pages_are_not_releasable(self):
        s = scheduler(11)
        for i, n in enumerate((128, 256, 1024)):
            s.enqueue(i, [i]*n)
        prompt = s.next_batch()
        self.assertIsNone(s.next_batch([Feedback.from_samples(prompt.batch, [7, 8, 9])]))
        self.assertEqual(s.decision["plan"]["pages"], 14)
        self.assertEqual(s.release.owners, ((0, 1), (1, 1)))
        self.assertEqual(sum(len(s.active[i].pages) for i, _ in s.release.owners), 3)
        epoch = s.release.epoch
        s.confirm_release(epoch, 0)
        s.confirm_release(epoch, 1)
        resumed = s.next_batch(row_limit=256)
        self.assertEqual(resumed.rebuilding, (0, 1))
        self.assertEqual(resumed.tokens, (9,)+(0,)*128+(1,)*127)

    def test_wait_for_flight_even_with_ready_victim(self):
        s = scheduler(3)
        s.enqueue(0, [0]*128)
        s.enqueue(1, [1])
        ready = s.next_batch()
        s.enqueue(2, [2], max_new_tokens=1)
        held = s.next_batch()
        # Owner 1 is ready and unselected. Acknowledging owner 2 frees
        # exactly the missing page, so the device blocks without evicting.
        self.assertIsNone(s.next_batch([Feedback.from_samples(ready.batch, [7, 8])], row_limit=1))
        self.assertIsNone(s.release)
        self.assertEqual(s.decision["plan"]["action"], "defer")
        resumed = s.next_batch([Feedback.from_samples(held.batch, [9])], row_limit=1)
        self.assertEqual(resumed.tokens, (7,))
        self.assertFalse(resumed.rebuilding)
