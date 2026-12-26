import unittest

from shm.damage_detector import DamageBaselineModel
from shm.features import extract_features
from shm.simulator import ThreeStoreySimulator


class TestDamageDetector(unittest.TestCase):
    def setUp(self):
        self.sim = ThreeStoreySimulator(seed=21)
        healthy_feats = []
        temps = [12.0, 18.0, 22.0, 28.0, 35.0]
        for t in temps:
            res = self.sim.simulate(duration_s=12.0, fs_hz=200.0, temp_c=t, excitation_std=0.5)
            healthy_feats.append(extract_features(res.accel_g[:, 1:], fs_hz=res.fs_hz))
        self.model = DamageBaselineModel(threshold=1.5)
        self.model.fit(healthy_feats, temps)

    def test_healthy_under_temperature_and_load_change_no_false_alarm(self):
        res = self.sim.simulate(duration_s=12.0, fs_hz=200.0, temp_c=38.0, excitation_std=1.2)
        feats = extract_features(res.accel_g[:, 1:], fs_hz=res.fs_hz)
        decision = self.model.score(feats, temp_c=38.0)
        self.assertFalse(decision.is_damaged, f"Unexpected false alarm: score={decision.damage_score}")

    def test_structural_damage_detected(self):
        res = self.sim.simulate(
            duration_s=12.0,
            fs_hz=200.0,
            temp_c=25.0,
            damage_ratios=(0.30, 0.0, 0.0),
        )
        feats = extract_features(res.accel_g[:, 1:], fs_hz=res.fs_hz)
        decision = self.model.score(feats, temp_c=25.0)
        self.assertTrue(decision.is_damaged, f"Missed damage: score={decision.damage_score}")


if __name__ == "__main__":
    unittest.main()
