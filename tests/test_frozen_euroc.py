"""Unit tests of the blind evaluation protocol on artificial trajectories."""
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import unittest

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
from replay_frozen_euroc import digest
from score_frozen_euroc import associate, error_metrics, verify_complete


class FrozenEvaluationTests(unittest.TestCase):
    def test_association_skips_misses_and_breaks_ties_earlier(self):
        stamps = np.array([0., .01, .4, 1.])
        ref = np.array([0., .02, 1.])
        matched, _, truth, _ = associate(stamps, np.zeros((4, 3)), ref,
                                         np.column_stack((ref, ref, ref)))
        np.testing.assert_array_equal(matched, [0., .01, 1.])
        np.testing.assert_array_equal(truth[:, 0], [0., 0., 1.])

    def test_scale_is_reported_but_never_removed(self):
        t = np.arange(80.)
        gt = np.column_stack((t, np.sin(t), np.cos(t)))
        est = 1.1 * gt + np.array([-2., 3., -5.])
        results = error_metrics((t, est, gt, t * 0.), t)
        self.assertAlmostEqual(results['scale_error_pct'], 10.)
        self.assertAlmostEqual(results['common_ate_cm'], results['ate_cm'])
        self.assertGreater(results['ate_cm'], 100.)
        self.assertEqual(results['xy_pairs'], 50)
        self.assertEqual(results['chord_pairs'], 70)

    def test_common_support_realigns_and_keeps_primary_ate(self):
        t = np.arange(12.)
        gt = np.column_stack((t, np.sin(t), np.cos(t)))
        est = gt.copy()
        est[-1, 0] += 5.
        results = error_metrics((t, est, gt, t * 0.), t[:-1])
        self.assertAlmostEqual(results['common_ate_cm'], 0.)
        self.assertGreater(results['ate_cm'], 50.)
        self.assertNotIn('xy_drift30_cm', results)

    def test_missing_or_modified_output_prevents_scoring(self):
        lock = dict(inputs={'v': {'runner_sha256': 'id'}}, sequence_order={'s': ['v']},
                    cases={'normal': []})
        with TemporaryDirectory() as directory:
            folder = Path(directory)
            with self.assertRaises(FileNotFoundError):
                verify_complete(folder, lock)
            stem = folder / 's-normal-v'
            meta = dict(sequence='s', case='normal', version='v', runner_sha256='id')
            for ext in ('log', 'tum'):
                path = stem.with_suffix('.' + ext)
                path.write_text('test')
                meta[ext + '_sha256'] = digest(path)
            stem.with_suffix('.json').write_text(json.dumps(meta))
            verify_complete(folder, lock)
            stem.with_suffix('.tum').write_text('changed')
            with self.assertRaises(ValueError):
                verify_complete(folder, lock)


if __name__ == '__main__':
    unittest.main()
