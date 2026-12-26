import unittest
import numpy as np

from shm.fault_detector import detect_channel_fault, inject_fault
from shm.fault_model import FaultType
from shm.simulator import ThreeStoreySimulator
from shm.virtual_sensor import VirtualSensorEstimator


class TestFaultRecovery(unittest.TestCase):
    def setUp(self):
        self.sim = ThreeStoreySimulator(seed=33)
        self.res = self.sim.simulate(duration_s=10.0, fs_hz=200.0, temp_c=22.0)
        self.healthy = self.res.accel_g[:, 1:]  # [S1, S2, S3]
        self.baseline_rms = float(np.sqrt(np.mean(self.healthy[:, 1] ** 2)))

    def test_fault_injection_and_classification(self):
        rng = np.random.default_rng(1)
        for ft in [FaultType.SILENT, FaultType.STUCK, FaultType.BIASED, FaultType.DRIFTING, FaultType.NOISY]:
            corrupted = inject_fault(self.healthy[:, 1], ft, rng=rng)
            detected = detect_channel_fault(corrupted, baseline_rms=self.baseline_rms)
            self.assertEqual(detected, ft, f"Expected {ft.name}, got {detected.name}")

    def test_virtual_sensor_estimates_quarantined_channel(self):
        vs = VirtualSensorEstimator()
        vs.fit_channel(target_idx=1, neighbour_indices=[0, 2], healthy_accel=self.healthy)
        est = vs.estimate(target_idx=1, accel=self.healthy)
        self.assertTrue(est.is_estimated)
        self.assertGreater(est.uncertainty_std, 0.0)
        self.assertEqual(est.values.shape, self.healthy[:, 1].shape)


if __name__ == "__main__":
    unittest.main()
