"""Equivalence of shuffled training features, chronological replay and the original split."""
import unittest
import numpy as np

from run import windows_setup
windows_setup()

from Models.CRAFT.recent import history
from Models.CoCRAFT.stream import Stream
from Models.CoCRAFT.training_data import TrainingData, TemporalIndex, validation_data


class ScratchTests(unittest.TestCase):
    def test_random_order_and_resampled_negatives(self):
        rng = np.random.RandomState(136)
        tr = rng.randint(1, 21, size=(3, 1453), dtype='i')
        tr[0, 32:180] = 4
        tr[2] = np.arange(tr.shape[1]) // 11+1
        data = TrainingData(tr, 90, 73)
        self.addCleanup(data.index.close)
        starts = np.arange(0, tr.shape[1], 73)
        for _ in range(2):
            rng.shuffle(starts)
            neg = rng.randint(1, int(tr[1].max())+1, size=tr.shape[1], dtype='i')
            graph = Stream(tr, 90)
            self.addCleanup(graph.close)
            ref, terms = graph.query(np.arange(tr.shape[1]), np.column_stack((tr[1], neg)))
            for s, item in zip(starts, data.batches(starts, neg)):
                sl = slice(s, s+73)
                if item is None:
                    self.assertFalse(ref['h'][sl].any())
                    continue
                b, p = item
                for key in ref:
                    np.testing.assert_array_equal(b[key], ref[key][sl])
                np.testing.assert_array_equal(p, terms[sl])

    def test_future_duplicates_and_equal_timestamps(self):
        e = np.array([[1, 2, 2, 2, 1, 2, 3, 3],
                      [3, 3, 3, 4, 4, 4, 3, 4],
                      [1, 1, 2, 3, 3, 4, 5, 5]], 'i')
        idx = TemporalIndex(e)
        self.addCleanup(idx.close)
        # Query t=6 first, then rewind to t=3 and t=4. Source 1 is excluded.
        p = idx.terms(np.ones(3, 'i'), np.array([6, 3, 4], 'i'),
                      np.tile(np.array([3, 4, 0], 'i'), (3, 1)), np.full((3, 1), 4, 'i'))
        np.testing.assert_allclose(p[:, 0, 0], [2/3, 0, .5])
        self.assertFalse(p[:, :, 1:].any())

    def test_validation_negative_seed_and_unscored_history(self):
        tr = np.array([[1, 2, 3, 1], [2, 2, 1, 4], [1, 1, 2, 2]], 'i')
        dev = np.array([[2, 1, 1, 3, 1], [5, 5, 4, 4, 5],
                        [3, 4, 4, 4, 5], [-1, 1, 1, -1, 1]], 'i')
        b, p = validation_data(tr, dev, 8)
        e = np.concatenate((tr, dev[:3]), axis=1)
        q = np.array([5, 6, 8], 'i')
        neg = np.random.RandomState(1).randint(1, 5, 3, dtype='i')
        np.testing.assert_array_equal(b['c'], np.column_stack((e[1, q], neg)))
        h, last = np.empty_like(b['h']), np.empty_like(b['last'])
        history(e, q, b['c'], 8, h, last)
        np.testing.assert_array_equal(b['h'], h)
        np.testing.assert_array_equal(b['last'], last)
        idx = TemporalIndex(e)
        self.addCleanup(idx.close)
        np.testing.assert_array_equal(idx.terms(e[0, q], e[2, q], h, b['c']), p)
        self.assertGreater(p[0, 0].sum(), 0.)


if __name__ == '__main__':
    unittest.main()
