"""Checks for geometric targets, calibration and the bounded CNN."""
import unittest
import numpy as np
import torch
from tools.starss23.codex.experiment import inside_duration, occupancy, reference_rms, simulate, FS
from model.cnn_model import SimpleCNN2, SimpleCNN2Sigmoid


class OccupancyTests(unittest.TestCase):
    def test_full_circle_crossing_and_stationary(self):
        self.assertAlmostEqual(inside_duration([-2, 0], [2, 0], 4), 2)
        self.assertEqual(inside_duration([0, 0], [0, 0], 3), 3)
        self.assertEqual(inside_duration([2, 0], [2, 0], 3), 0)
        self.assertEqual(inside_duration([-2, 1], [2, 1], 4), 0)

    def test_partial_window_and_annotation_terminal_hold(self):
        t = np.array([0, 1, 2, 3, 4])
        xy = np.c_[np.arange(-2, 3), np.zeros(5)]
        self.assertAlmostEqual(occupancy(t, xy, 0, 4), .5)
        self.assertAlmostEqual(occupancy(t, xy, 1, 3), 1)
        self.assertAlmostEqual(occupancy(t, xy, 0, 4.1), 2 / 4.1)
        with self.assertRaises(ValueError):
            occupancy(t, xy, 0, 4.2)

    def test_numerical_oracle_random_segments(self):
        rng = np.random.default_rng(17)
        alpha = (np.arange(100000) + .5) / 100000
        for _ in range(20):
            p, q = rng.uniform(-2, 2, size=(2, 2))
            numeric = (np.linalg.norm(p + alpha[:, None] * (q - p), axis=1) <= 1).mean()
            self.assertAlmostEqual(inside_duration(p, q, 1), numeric, delta=2e-5)


class AudioTests(unittest.TestCase):
    def test_padding_does_not_change_reference(self):
        y = np.ones(FS // 5, np.float32) * .01
        self.assertAlmostEqual(reference_rms(y), .01, places=7)
        self.assertAlmostEqual(reference_rms(np.pad(y, (FS, FS))), .01, places=7)

    def test_distance_preserves_absolute_amplitude(self):
        template = dict(y=np.ones(FS // 5, np.float32) * .01, tag='a', path='a.wav', original_sha256='x')
        scene = dict(t=np.array([0, 5]), xy=np.zeros((2, 2)), steps_t=[1.])
        near, _, _ = simulate(scene, [template], 1., np.random.default_rng(0))
        far, _, _ = simulate(scene, [template], 2., np.random.default_rng(0))
        self.assertAlmostEqual(reference_rms(near), .01, places=7)
        self.assertAlmostEqual(reference_rms(far), .005, places=7)


class ModelTests(unittest.TestCase):
    def test_same_architecture_sigmoid_and_gradient(self):
        params = dict(freq_num=64, frame_num=301, layer_num=3, kernel_size=[9, 23, 23],
                      dilation_size=[3, 1, 1], inter_ch=[16, 13, 12], pool_size=[2, 1, 1])
        torch.manual_seed(0)
        base = SimpleCNN2(**params)
        bounded = SimpleCNN2Sigmoid(**params)
        bounded.load_state_dict(base.state_dict())
        x = torch.randn(2, 64, 301)
        prediction = bounded(x)
        self.assertTrue(torch.allclose(prediction, torch.sigmoid(base(x))))
        self.assertTrue(torch.all((prediction >= 0) & (prediction <= 1)))
        ((prediction - torch.tensor([[0.], [1.]])) ** 2).mean().backward()
        self.assertGreater(bounded.regressor.weight.grad.abs().sum().item(), 0)


if __name__ == '__main__':
    unittest.main()
