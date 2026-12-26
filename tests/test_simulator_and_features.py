import unittest
import numpy as np

from shm.features import extract_features
from shm.simulator import BenchmarkAdapter, ThreeStoreySimulator


class TestSimulatorAndFeatures(unittest.TestCase):
    def test_damage_lowers_natural_frequency(self):
        sim = ThreeStoreySimulator(seed=7)
        f_healthy = sim.analytical_frequencies_hz(temp_c=22.0, damage_ratios=(0.0, 0.0, 0.0))
        f_damaged = sim.analytical_frequencies_hz(temp_c=22.0, damage_ratios=(0.30, 0.0, 0.0))
        self.assertTrue(np.all(f_damaged < f_healthy))

    def test_temperature_rise_lowers_natural_frequency(self):
        sim = ThreeStoreySimulator(seed=7)
        f_cold = sim.analytical_frequencies_hz(temp_c=10.0)
        f_hot = sim.analytical_frequencies_hz(temp_c=40.0)
        self.assertTrue(np.all(f_hot < f_cold))

    def test_feature_extraction_recovers_modes(self):
        sim = ThreeStoreySimulator(seed=11)
        res = sim.simulate(duration_s=12.0, fs_hz=200.0, temp_c=22.0)
        feats = extract_features(res.accel_g[:, 1:], fs_hz=res.fs_hz, n_modes=3)
        self.assertEqual(feats.rms.shape, (3,))
        self.assertEqual(feats.natural_freqs_hz.shape, (3,))
        self.assertEqual(feats.mode_shapes.shape, (3, 3))
        # First mode should be within 1.0 Hz of analytical
        self.assertAlmostEqual(feats.natural_freqs_hz[0], res.true_natural_freqs_hz[0], delta=1.0)

    def test_benchmark_adapter(self):
        arr = np.random.default_rng(0).normal(0, 0.1, size=(1000, 4))
        res = BenchmarkAdapter.from_array(arr, fs_hz=200.0)
        self.assertEqual(res.accel_g.shape, (1000, 4))
        self.assertEqual(res.fs_hz, 200.0)


if __name__ == "__main__":
    unittest.main()
