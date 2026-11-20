"""Experiment 04: the guard's data split, training and metrics (no embedding model needed)."""
import importlib.util
import unittest
from collections import Counter
from pathlib import Path

from bls_rag.robustness import dataset

ROOT = Path(__file__).parents[1]
HAS_TORCH = importlib.util.find_spec('torch') is not None
HAS_ART = importlib.util.find_spec('art') is not None


class DatasetTests(unittest.TestCase):
    def setUp(self):
        self.rows = dataset.build()

    def test_balanced_reproducible_and_split_by_template(self):
        self.assertEqual(self.rows, dataset.build())
        counts = Counter(r['label'] for r in self.rows)
        self.assertEqual(set(counts.values()), {len(self.rows) // 3})
        splits = {}
        for r in self.rows:
            splits.setdefault(r['template'], set()).add(r['split'])
        self.assertTrue(all(len(s) == 1 for s in splits.values()), 'a template is in both train and test')
        self.assertEqual(Counter(r['split'] for r in self.rows), {'train': 720, 'test': 240})

    def test_check_set_is_not_in_the_templated_data(self):
        check = dataset.check_set(ROOT / 'experiments' / '03_agent' / 'questions.json')
        self.assertEqual(Counter(r['label'] for r in check), {'in_scope': 12, 'out_of_scope': 2})
        texts = {r['text'].lower() for r in self.rows}
        self.assertFalse([r['text'] for r in check if r['text'].lower() in texts])


@unittest.skipUnless(HAS_TORCH, 'needs torch')
class GuardTests(unittest.TestCase):
    def blobs(self):
        import numpy as np

        from bls_rag.robustness import guard
        rng = np.random.default_rng(0)
        centres = rng.normal(size=(3, guard.DIM)).astype(np.float32)
        y = np.repeat(np.arange(3), 30)
        x = centres[y] + rng.normal(scale=0.3, size=(90, guard.DIM)).astype(np.float32)
        return x / np.linalg.norm(x, axis=1, keepdims=True), y

    def test_trains_and_reports(self):
        from bls_rag.robustness import guard
        x, y = self.blobs()
        model = guard.train(x, y, epochs=50)
        result = guard.report(y, guard.predict(model, x))
        self.assertEqual(result['accuracy'], 1.0)
        self.assertEqual(result['confusion'], [[30, 0, 0], [0, 30, 0], [0, 0, 30]])

    @unittest.skipUnless(HAS_ART, 'needs the robustness dependency group')
    def test_art_sees_the_same_predictions(self):
        import numpy as np

        from bls_rag.robustness import guard
        x, y = self.blobs()
        model = guard.train(x, y, epochs=50)
        art = guard.art_classifier(model)
        np.testing.assert_array_equal(art.predict(x).argmax(1), guard.predict(model, x).argmax(1))


if __name__ == '__main__':
    unittest.main()
