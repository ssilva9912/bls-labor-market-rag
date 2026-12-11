"""Experiment 04, lesson 10: the exact certificate holds, and the geometry is measured correctly."""
import importlib.util
import unittest

import numpy as np

HAS_TORCH = importlib.util.find_spec('torch') is not None


@unittest.skipUnless(HAS_TORCH, 'needs torch')
class CertificateTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from bls_rag.robustness import guard
        rng = np.random.default_rng(0)
        centres = rng.normal(0, 1, (3, guard.DIM))
        cls.y = rng.integers(0, 3, 300)
        x = (centres[cls.y] + rng.normal(0, 1.5, (300, guard.DIM))).astype(np.float32)
        cls.x = x / np.linalg.norm(x, axis=1, keepdims=True)
        cls.model = guard.train(cls.x, cls.y, epochs=100)

    def test_no_change_inside_the_radius_flips_the_decision(self):
        import torch

        from bls_rag.robustness.certify import lipschitz_radius
        prediction, radius = lipschitz_radius(self.model, self.x[:50])
        self.assertTrue(np.all(radius > 0))
        x = torch.tensor(self.x[:50], requires_grad=True)
        logits = self.model(x)
        # the steepest single step that lowers the winning class, scaled to 99% of each certified radius
        loss = logits[torch.arange(50), torch.tensor(prediction)].sum()
        loss.backward()
        step = -x.grad.numpy()
        step /= np.linalg.norm(step, axis=1, keepdims=True)
        rng = np.random.default_rng(1)
        for direction in [step] + [rng.normal(size=step.shape) for _ in range(20)]:
            direction = direction / np.linalg.norm(direction, axis=1, keepdims=True)
            moved = self.x[:50] + 0.99 * radius[:, None] * direction
            with torch.no_grad():
                after = self.model(torch.tensor(moved, dtype=torch.float32)).numpy().argmax(1)
            self.assertTrue(np.array_equal(after, prediction))

    def test_separation_on_the_unit_sphere(self):
        from bls_rag.robustness.certify import separation
        a = np.array([[1.0, 0.0]])
        b = np.array([[0.0, 1.0], [-1.0, 0.0]])
        self.assertAlmostEqual(separation(a, b)['median'], round(float(np.sqrt(2)), 3))


if __name__ == '__main__':
    unittest.main()
