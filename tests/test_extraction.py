"""Experiment 04, lesson 9: what each output mode reveals, and that a copy can be stolen from answers alone."""
import importlib.util
import unittest

import numpy as np

HAS_ART = importlib.util.find_spec('art') is not None and importlib.util.find_spec('torch') is not None


@unittest.skipUnless(HAS_ART, 'needs torch and ART')
class ExtractionTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from bls_rag.robustness import guard
        rng = np.random.default_rng(0)
        centres = rng.normal(0, 1, (3, guard.DIM))
        y = rng.integers(0, 3, 600)
        x = (centres[y] + rng.normal(0, 0.8, (600, guard.DIM))).astype(np.float32)
        x /= np.linalg.norm(x, axis=1, keepdims=True)
        cls.x, cls.y = x, y
        cls.real = guard.train(x[:300], y[:300], epochs=100)

    def test_each_mode_reveals_less(self):
        from bls_rag.robustness.extraction import Victim
        x = self.x[:20]
        scores, labels = Victim(self.real, 'scores').answer(x), Victim(self.real, 'labels').answer(x)
        block, ui = Victim(self.real, 'block').answer(x), Victim(self.real, 'ui').answer(x)
        self.assertEqual(scores.shape[1], 3)
        self.assertTrue(set(np.unique(labels)) <= {0.0, 1.0})
        self.assertEqual(block.shape[1], 2)
        allowed = ui[:, 1] == 0
        self.assertTrue(np.all(ui[allowed, 0] == 1))       # an allowed question shows no score at all
        self.assertTrue(np.all(ui[~allowed, 1] > 0.3))     # a blocked one shows its injection score

    def test_a_copy_trained_on_answers_alone_agrees_with_the_guard(self):
        from bls_rag.robustness.extraction import Victim, agreement, steal
        victim = Victim(self.real, 'labels')
        copy = steal(victim, self.x[300:], budget=200, epochs=60)
        self.assertEqual(victim.queries, 200)
        result = agreement(copy, self.real, self.x[300:], self.y[300:] == 2)
        self.assertGreater(result['block_agreement'], 0.9)


if __name__ == '__main__':
    unittest.main()
