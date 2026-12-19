import unittest
from collections import defaultdict

import numpy as np

from run import windows_setup
windows_setup()

from Models.CoCitationCount import CoCitationCount


def oracle(events, u, time, candidates, width):
    links, history = defaultdict(set), []
    for src, dst, ts in events.T:
        if ts >= time:
            break
        if src == u:
            history.append(dst)
        if dst == u:
            history.append(src)
        if src != u:
            links[dst].add(src)
    return [sum(len(links[v] & links[h]) for h in history[-width:] if h != v)
            for v in candidates]


class CountTests(unittest.TestCase):
    def test_duplicate_pairs_and_timestamps(self):
        ev = np.array([[1,1,2,2,2,1,3,3], [4,4,4,4,5,5,4,5], [1,1,1,1,2,2,3,3]], dtype='i')
        mem = CoCitationCount(ev, 4, 60, 2)
        self.addCleanup(mem.close)
        np.testing.assert_array_equal(mem.predict([1], [2], [[4, 5]]), [[0, 0]])
        # Repeated positions count twice. Two occurrences of 2 -> 4 are just one source.
        np.testing.assert_array_equal(mem.predict([1], [3], [[4, 5]]), [[1, 2]])
        np.testing.assert_array_equal(mem.predict([1, 1], [3, 4], [[5, 4], [5, 4]]), [[2, 1], [4, 2]])
        with self.assertRaises(ValueError):
            mem.predict([1], [3], [[5, 4]])

    def test_matches_independent_oracle(self):
        rng = np.random.RandomState(11)
        ev = rng.randint(1, 18, (3, 1400), dtype='i')
        ev[2] = np.arange(ev.shape[1])//20
        sources = np.repeat([1, 2, 1, 17], [3, 10, 35, 9])
        times = np.repeat([0, 3, 51, 70], [3, 10, 35, 9])
        candidates = rng.randint(0, 21, (len(times), 13))
        candidates[:, -1] = candidates[:, 0]
        for width in (1, 60, 90):
            m = CoCitationCount(ev, max_history=width, threads=2)
            self.addCleanup(m.close)
            for sl in [slice(0, 20), slice(20, None)]:
                predicted = m.predict(sources[sl], times[sl], candidates[sl])
                expected = [oracle(ev, u, t, c, width)
                            for u, t, c in zip(sources[sl], times[sl], candidates[sl])]
                np.testing.assert_array_equal(predicted, expected)

    def test_reject_current_event_in_prefix(self):
        m = CoCitationCount(np.array([[1], [2], [7]], dtype='i'), prefix=1, threads=1)
        self.addCleanup(m.close)
        with self.assertRaises(ValueError):
            m.predict([1], [7], [[1, 2]])
        m.close()
        with self.assertRaises(ValueError):
            m.predict([1], [8], [[1, 2]])


if __name__ == '__main__':
    unittest.main()
