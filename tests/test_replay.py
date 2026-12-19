"""Small independent tests for the exact-time boundary and candidate ranking."""
import unittest
import numpy as np

from run import windows_setup
windows_setup()

from Models.CRAFT.history import batches
from Models.CRAFT.recent import history, negative_times
from Models.EdgeBank import model as edges
from Models.EdgeBank.test import reciprocal_rank
from Models.CoCitationMemory import model as peers


class ReplayTests(unittest.TestCase):
    def setUp(self):
        # The two events at t=3 must be invisible to all t=3 queries.
        self.ev = np.array([[1, 2, 2, 1, 1, 3, 5],
                            [3, 3, 4, 5, 3, 2, 1],
                            [1, 2, 3, 3, 4, 4, 5]], dtype='i')

    def test_cutoff_and_column_order(self):
        for package, model in [(edges, edges.EdgeBank()), (peers, peers.CoCitationMemory())]:
            replay = package.ChronologicalReplay(model, *self.ev)
            x = replay.predict([1], [3], [[4, 5]])
            np.testing.assert_array_equal(x, [[0, 0]])
            y = replay.predict([1], [3], [[5, 4]])
            np.testing.assert_array_equal(y, x[:, ::-1])
            z = replay.predict([1, 1], [4, 4], [[4, 5], [5, 4]])
            np.testing.assert_allclose(z[0], [0, 1] if package is edges else [.5, 0])
            np.testing.assert_array_equal(z[0], z[1, ::-1])
            self.assertEqual(model.events_seen, 4)
            with self.assertRaises(ValueError):
                replay.predict([1], [2], [[4, 5]])

    def test_directed_edge(self):
        memory = edges.EdgeBank()
        memory.observe(*self.ev[:, :1])
        np.testing.assert_array_equal(memory.predict([3], [[1]], 2), [[0]])
        with self.assertRaises(ValueError):
            memory.predict([1], [[3]], 1)

    def test_craft_histories_against_python(self):
        rows = np.arange(self.ev.shape[1], dtype='i')
        other = np.array([2, 1, 5, 4, 5, 1, 3], dtype='i')
        c = np.column_stack((self.ev[1], other))
        for width in (1, 2, 60, 90):
            h = np.empty((len(rows), width), 'i')
            last = np.empty_like(c)
            history(self.ev, rows, c, width, h, last)
            reference = list(batches(self.ev, rows, other, width, batch_size=3))
            np.testing.assert_array_equal(h, np.vstack([b['h'] for b in reference]))
            np.testing.assert_array_equal(last, np.vstack([b['last'] for b in reference]))
            np.testing.assert_array_equal(last[:, 1], negative_times(self.ev, other, 5))
            self.assertTrue(np.all(last < self.ev[2, :, None]))

    def test_mean_rank_and_shuffling(self):
        x = np.array([[1., 0., 0.], [1., 1., 2.], [0., 0., 0.]])
        np.testing.assert_allclose(reciprocal_rank(x), [1., 1/2.5, 1/2])
        np.testing.assert_allclose(reciprocal_rank(x[:, ::-1], 2), reciprocal_rank(x))
        np.testing.assert_allclose(reciprocal_rank(np.zeros((1, 101))), [1/51])


if __name__ == "__main__":
    unittest.main()
