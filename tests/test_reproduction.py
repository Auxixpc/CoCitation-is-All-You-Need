"""Lightweight checks using synthetic inputs and public configuration only."""
from pathlib import Path
import tempfile
from unittest import TestCase
from unittest.mock import patch

import numpy as np

from evaluate import CPU, NEURAL, twice_rank, training_dir
from reproduce import ALL, MAIN, jobs
from verify import validate


class ReproductionTests(TestCase):
    def test_manifest(self):
        self.assertEqual(validate(), 44)

    def test_coverage(self):
        main = list(jobs("main", MAIN))
        self.assertEqual(len(main), 24)
        self.assertEqual(len(list(jobs("cpu", ALL))), 24)
        self.assertEqual(len(list(jobs("neural", MAIN))), 12)
        for ds in MAIN:
            methods = [method for method, data, _ in main if data == ds]
            self.assertEqual(methods, [*CPU, *NEURAL])

    def test_local_checkpoints(self):
        with tempfile.TemporaryDirectory() as tmp, patch.dict("os.environ", {"GRAPH_RESULTS": tmp}):
            paths = [training_dir(m, "YouTube") for m in NEURAL]
            self.assertEqual(len(set(paths)), 3)
            self.assertTrue(all(Path(tmp) in p.parents for p in paths))

    def test_ties_and_permutations(self):
        scores = np.zeros((4, 101), dtype="f")
        pos = np.array([100, 21, 10, 58])
        scores[1, 21] = 1
        scores[2, 10] = -1
        scores[3, [0, 58]] = 1
        np.testing.assert_array_equal(twice_rank(scores, pos), [102, 2, 202, 3])
        np.testing.assert_array_equal(twice_rank(scores[:, ::-1], 100 - pos), [102, 2, 202, 3])

    def test_invalid_predictions(self):
        for scores in (np.zeros((1, 100)), np.full((1, 101), np.nan)):
            with self.assertRaises(ValueError):
                twice_rank(scores, np.array([0]))
