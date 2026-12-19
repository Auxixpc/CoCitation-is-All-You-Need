"""CoCRAFT graph, masking, scoring and selection invariants."""
import unittest
import numpy as np

from run import windows_setup
windows_setup()

from Models.CRAFT.recent import history
from Models.CoCitationMemory.model import CoCitationMemory, ChronologicalReplay
from Models.CoCRAFT.stream import Stream


class StreamTests(unittest.TestCase):
    def test_strict_groups_and_directed_deduplication(self):
        # A repeat of 2 -> 3 does not add a second third-party source.
        # 1 -> 3 and 1 -> 4 must never count 1 as its own common source.
        ev = np.array([[1, 2, 2, 1, 2, 1, 1, 1],
                       [3, 3, 3, 4, 4, 5, 6, 7],
                       [1, 1, 2, 2, 3, 3, 3, 4]], dtype='i')
        s = Stream(ev, 6)
        self.addCleanup(s.close)
        for row in (5, 6):
            b, terms = s.query([row], [[4, 3, 5]])
            np.testing.assert_array_equal(b['h'], [[3, 4, 0, 0, 0, 0]])
            np.testing.assert_array_equal(b['last'], [[2, 2, -100000]])
            self.assertFalse(terms.any())
        b, terms = s.query([7], [[4, 3, 5]])
        np.testing.assert_array_equal(b['h'], [[3, 4, 5, 6, 0, 0]])
        expected = np.zeros_like(terms)
        expected[0, 0, 0] = expected[0, 1, 1] = .5
        np.testing.assert_array_equal(terms, expected)
        with self.assertRaises(ValueError):
            s.query([6], [[3]])

    def test_rotation_and_skipped_events_match_both_references(self):
        rng = np.random.RandomState(42)
        e = rng.randint(1, 16, size=(3, 300), dtype='i')
        e[0, :143] = 1
        e[0, 200:240] = 1
        e[2] = np.arange(300)//28+1
        rows = np.r_[0, 17, 66, 100, 200:240, 299].astype('i')
        c = rng.randint(1, 18, size=(len(rows), 19), dtype='i')
        for width in (1, 60, 90):
            h = np.empty((len(rows), width), 'i')
            last = np.empty_like(c)
            history(e, rows, c, width, h, last)
            ref = ChronologicalReplay(CoCitationMemory(width), *e)
            memory = ref.predict(e[0, rows], e[2, rows], c)
            s = Stream(e, width, threads=2)
            self.addCleanup(s.close)
            for sl in (slice(0, 5), slice(5, 32), slice(32, None)):
                b, terms = s.query(rows[sl], c[sl])
                np.testing.assert_array_equal(b['h'], h[sl])
                np.testing.assert_array_equal(b['last'], last[sl])
                np.testing.assert_array_equal(terms.sum(axis=2), memory[sl])
                for i, r in enumerate(rows[sl]):
                    u, t = e[0, r], e[2, r]
                    previous = e[:, e[2] < t]
                    inc = {x: set(previous[0, previous[1] == x]) - {u} for x in range(18)}
                    expected = np.array([[0 if v == a else len(inc[a] & inc[v]) /
                                np.sqrt((1+len(inc[a]))*(1+len(inc[v]))) for a in h[sl][i]]
                                for v in c[sl][i]], 'f')
                    np.testing.assert_allclose(terms[i], expected, atol=1e-7)

    def test_bad_inputs(self):
        e = np.array([[1, 2], [2, 3], [1, 2]], 'i')
        with self.assertRaises(ValueError):
            Stream(e[:, ::-1], 1)
        s = Stream(e, 1)
        self.addCleanup(s.close)
        with self.assertRaises(ValueError):
            s.query([0], [[-1]])
        with self.assertRaises(ValueError):
            s.query([1, 1], [[1], [1]])
        with self.assertRaises(ValueError):
            s.query([0], [[1]])


class ModelTests(unittest.TestCase):
    def test_validation_candidates(self):
        from Models.CoCRAFT.selection import validation_candidates
        positive = np.array([1, 3, 56, 300], dtype='i')
        pool = np.arange(1, 181, dtype='i')
        neg = validation_candidates(pool, positive)
        np.testing.assert_array_equal(neg, validation_candidates(pool, positive))
        self.assertEqual(neg.shape, (4, 100))
        self.assertFalse((neg == positive[:, None]).any())
        self.assertTrue(np.isin(neg, pool).all())
        self.assertTrue((np.diff(np.sort(neg, axis=1), axis=1) > 0).all())

    def test_selection_tie_break_and_residual(self):
        from Models.CoCRAFT.selection import choose, HALF_LIVES, BETAS
        z = {b: np.array([[0., 1.]], 'f') for b in BETAS}
        f = {h: np.array([[0., 0.]], 'f') for h in HALF_LIVES}
        pos = np.array([0])
        self.assertEqual(choose(z, f, pos)[0], 'CRAFT')
        f[4][0, 0] = 1
        selected, best, _ = choose(z, f, pos)
        self.assertEqual(selected, 'score')
        self.assertEqual(best[selected]['params'], dict(beta=0, weight=2., half_life=4))

    def test_recency(self):
        from Models.CoCRAFT.model import recency
        h = np.array([[1, 2, 1, 0], [2, 0, 0, 0], [0, 0, 0, 0]])
        np.testing.assert_array_equal(recency(h, 1), [[.25, .5, 1, 0], [1, 0, 0, 0], [0]*4])
        np.testing.assert_array_equal(recency(h, 0), h != 0)

    def test_both_changes_on_jittor(self):
        import jittor as jt
        from Models.CRAFT import experiment as base
        from Models.CoCRAFT.model import Candidates, CoCRAFT
        if jt.has_cuda:
            jt.flags.use_cuda = 1
        config = base.configuration('Yelp', np.array([[1, 2], [4, 8]], 'i'))
        orig = base.build(config)
        orig.eval()
        net = CoCRAFT(**config)
        net.set_min_idx(1, 1)
        base.load(net, {key: v.numpy() for key, v in orig.state_dict().items()})
        b = dict(h=np.array([[3, 4, 2, 0], [3, 2, 1, 0]], 'i'),
                 c=np.array([[1, 2, 3], [3, 4, 5]], 'i'),
                 last=np.ones((2, 3), 'i'), t=np.array([4, 5], 'i'))
        p = np.zeros((2, 3, 4), 'f')
        p[0, 1, 0] = .5
        with jt.no_grad():
            ref = base.finite_score(orig, b)
            cand = Candidates(net, b, p)
            z = cand.score().numpy()
            np.testing.assert_allclose(z, ref, atol=1e-6)
            attn = cand.score(beta=1).numpy()
            self.assertGreater(abs(float(attn[0, 1] - z[0, 1])), 1e-6)
            np.testing.assert_allclose(attn[p.sum(2) == 0], z[p.sum(2) == 0], atol=1e-6)
            residual = np.zeros_like(z)
            residual[0, 1] = 2 * np.log1p(100 * .5 * .25)
            np.testing.assert_allclose(cand.score(1, 2, 1).numpy(), attn+residual, atol=1e-6)
            np.testing.assert_allclose(cand.score(0, 2, 1).numpy(), z+residual, atol=1e-6)
            rev = Candidates(net, dict(b, c=b['c'][:, ::-1].copy()), p[:, ::-1].copy())
            np.testing.assert_allclose(rev.score(1, 2, 1).numpy()[:, ::-1], attn+residual, atol=1e-5)
            self.assertIsNone(net._prior)

            # An out-of-vocabulary history ID can have genuine graph evidence
            # even though CRAFT cannot attend to its missing embedding.
            h = np.array([[9, 4, 2, 0], [0, 0, 0, 0]], 'i')
            raw = dict(b, h=h)
            oov = Candidates(net, raw, p)
            original = base.finite_score(orig, dict(b, h=np.where(h == 9, 0, h).astype('i')))
            np.testing.assert_allclose(oov.score(2).numpy(), original, atol=1e-6)
            np.testing.assert_allclose(oov.score(2, 2, 1).numpy(), original+residual, atol=1e-6)
            np.testing.assert_array_equal(h[0], [9, 4, 2, 0])


if __name__ == '__main__':
    unittest.main()
