import unittest
import tempfile
from pathlib import Path

import numpy as np
from PIL import Image

from analyze import candidates, difference_hash, errors
from analyze_probabilities import confidence_summary
from group_images import group_images


class AnalysisTests(unittest.TestCase):
    def test_hash_ignores_format_for_same_pixels(self):
        image = Image.fromarray(np.arange(80, dtype=np.uint8).reshape(8, 10))
        self.assertEqual(difference_hash(image), difference_hash(image.convert('RGB')))

    def test_index_matches_exhaustive_cross_split_search(self):
        hashes = [0, 1, 3, 7, 15, 0xffff, 0xffff ^ 3, 0xffff ^ 7]
        rows = [{'split': split} for split in ('train', 'test', 'validation', 'test', 'train', 'train', 'test', 'validation')]
        actual = set(candidates(hashes, rows))
        expected = {(j, i, (hashes[j] ^ hashes[i]).bit_count()) for i in range(len(hashes)) for j in range(i)
                    if rows[i]['split'] != rows[j]['split'] and (hashes[j] ^ hashes[i]).bit_count() <= 3}
        self.assertEqual(actual, expected)

    def test_recorded_confusion_and_baseline(self):
        report = errors(Path('results/run-2026-12-18'))
        self.assertEqual(report['test_errors'], 573)
        self.assertEqual(report['majority_train_class'], 'Turtle_Tortoise')
        self.assertAlmostEqual(report['majority_baseline_test_accuracy'], 286 / 2040)

    def test_confidence_metrics_with_known_values(self):
        report = confidence_summary(np.array([[0.8, 0.2], [0.2, 0.8]]), np.array([0, 0]))
        self.assertAlmostEqual(report['accuracy'], 0.5)
        self.assertAlmostEqual(report['ece_10_bins'], 0.3)
        self.assertAlmostEqual(report['multiclass_brier'], 0.68)
        self.assertEqual(sum(b['count'] for b in report['bins']), 2)

    def test_grouping_discards_conflicts_and_keeps_single_representative(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            a = np.random.default_rng(10).integers(0, 256, (64, 64, 3), dtype=np.uint8)
            b = np.random.default_rng(20).integers(0, 256, (64, 64, 3), dtype=np.uint8)
            rows = []
            for i, (pixels, label) in enumerate([(a, 'fish'), (a, 'fish'), (b, 'fish'), (b, 'coral')]):
                name = f'{i}.png'
                Image.fromarray(pixels).save(root / name)
                rows.append({'path': name, 'label': label, 'sha256': str(i)})
            selected, memberships, _, summary = group_images(root, rows)
            self.assertEqual(len(selected), 1)
            self.assertEqual(summary['conflicting_images_excluded'], 2)
            self.assertEqual(summary['same_label_copies_removed'], 1)
            self.assertEqual(len(memberships), 4)


if __name__ == '__main__':
    unittest.main()
