"""Regression tests for the scoped replay scheduler."""
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
from euroc_joint import PROTOCOL, run, subset
from replay_frozen_euroc import replay


class JointProtocol(unittest.TestCase):
    def setUp(self):
        self.lock = json.loads(PROTOCOL.read_text())
        self.seq = next(iter(self.lock['sequence_order']))

    def test_stress_only_does_not_run_normal(self):
        def invoke(command, stdout, **kwargs):
            self.assertIn('--light-stress', command)
            Path(command[6]).write_text('trajectory')
            stdout.write('Processed 1 frames\n')
            return unittest.mock.Mock()

        with tempfile.TemporaryDirectory() as tmp, patch('replay_frozen_euroc.verify'), \
                patch('replay_frozen_euroc.subprocess.run', side_effect=invoke) as call:
            root = Path(tmp)
            (root / 'original').write_text('runner')
            mav0 = root / self.seq / 'mav0'
            for stream in ['imu0', 'cam0', 'cam1']:
                (mav0 / stream).mkdir(parents=True)
            shard = subset(self.lock, [self.seq], ['light'], ['original'])
            replay(shard, root, mav0, root / 'out')
            call.assert_called_once()

    def test_primary_and_stress_only_use_the_intended_arms(self):
        with patch('euroc_joint.verify'), patch('euroc_joint.replay') as job:
            run(self.lock, Path('.'), Path('.'), Path(self.seq) / 'mav0')
        arms = [(next(iter(a.args[0]['inputs'])), next(iter(a.args[0]['cases'])))
                for a in job.call_args_list]
        self.assertCountEqual(arms, [(k, 'normal') for k in self.lock['inputs']] +
                              [(k, c) for k in ['original', 'joint'] for c in ['light', 'blackout']])
