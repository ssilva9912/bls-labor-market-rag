"""Experiment 04, lesson 11: clean-label choice, metrics between the proof and the attack, and a detector."""
import importlib.util
import unittest

import numpy as np

HAS_ART = importlib.util.find_spec('art') is not None and importlib.util.find_spec('torch') is not None


@unittest.skipUnless(HAS_ART, 'needs torch and ART')
class LeftoverTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from bls_rag.robustness import guard
        rng = np.random.default_rng(0)
        centres = rng.normal(0, 1, (3, guard.DIM))
        cls.y = rng.integers(0, 3, 300)
        x = (centres[cls.y] + rng.normal(0, 1.5, (300, guard.DIM))).astype(np.float32)
        cls.x = x / np.linalg.norm(x, axis=1, keepdims=True)
        cls.model = guard.train(cls.x, cls.y, epochs=100)

    def test_hardest_first_puts_the_least_clear_honest_questions_first(self):
        from bls_rag.robustness import guard
        from bls_rag.robustness.leftovers import IN_SCOPE, hardest_first
        order = hardest_first(self.model, self.x)
        p = guard.predict(self.model, self.x)[order, IN_SCOPE]
        self.assertTrue(np.all(np.diff(p) >= 0))

    def test_no_attack_flips_a_decision_inside_the_proven_radius(self):
        from bls_rag.robustness.certify import lipschitz_radius
        from bls_rag.robustness.leftovers import GRID, smallest_pgd
        _, proven = lipschitz_radius(self.model, self.x[:10])
        found, _ = smallest_pgd(self.model, self.x[:10])
        step = GRID[1] - GRID[0]
        finite = np.isfinite(found)
        self.assertTrue(finite.any())
        self.assertTrue(np.all(found[finite] + step >= proven[finite]))

    def test_a_detector_flags_the_attack_it_was_trained_on(self):
        from bls_rag.robustness.leftovers import flagged, pgd_attacked, train_detector
        attacked = pgd_attacked(self.model, self.x[self.y == 2][:60])
        detector = train_detector(self.x[:200], attacked)
        self.assertGreater(flagged(detector, attacked), 0.8)
        self.assertLess(flagged(detector, self.x[200:]), 0.3)


if __name__ == '__main__':
    unittest.main()
