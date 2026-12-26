"""3-storey shear-building structural simulator and benchmark adapter (Stage 2)."""

from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple
import numpy as np


@dataclass
class StructureConfig:
    masses_kg: Tuple[float, float, float] = (2.0, 2.0, 2.0)
    stiffnesses_n_m: Tuple[float, float, float] = (4000.0, 4000.0, 4000.0)
    damping_ratio: float = 0.02
    temp_coeff_per_c: float = 0.0025  # stiffness softens slightly as temperature rises
    ref_temp_c: float = 22.0


@dataclass
class SimulationResult:
    time_s: np.ndarray
    accel_g: np.ndarray  # shape (n_samples, 4): [Base, S1, S2, S3]
    temp_c: np.ndarray   # shape (n_samples,)
    fs_hz: float
    true_natural_freqs_hz: np.ndarray


class ThreeStoreySimulator:
    """Simulates a 3-DOF shear building with thermal and damage effects."""

    def __init__(self, config: Optional[StructureConfig] = None, seed: int = 42):
        self.config = config or StructureConfig()
        self.rng = np.random.default_rng(seed)

    def build_matrices(
        self,
        temp_c: float = 22.0,
        damage_ratios: Tuple[float, float, float] = (0.0, 0.0, 0.0),
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        m1, m2, m3 = self.config.masses_kg
        M = np.diag([m1, m2, m3])

        thermal_factor = max(0.5, 1.0 - self.config.temp_coeff_per_c * (temp_c - self.config.ref_temp_c))
        k1, k2, k3 = [
            k * thermal_factor * max(0.05, 1.0 - d)
            for k, d in zip(self.config.stiffnesses_n_m, damage_ratios)
        ]
        K = np.array(
            [
                [k1 + k2, -k2, 0.0],
                [-k2, k2 + k3, -k3],
                [0.0, -k3, k3],
            ],
            dtype=float,
        )
        # Modal frequencies for Rayleigh damping
        eigvals, _ = np.linalg.eigh(np.linalg.inv(M) @ K)
        omegas = np.sqrt(np.maximum(eigvals, 1e-6))
        w1, w2 = omegas[0], omegas[-1]
        zeta = self.config.damping_ratio
        alpha = 2.0 * zeta * w1 * w2 / (w1 + w2)
        beta = 2.0 * zeta / (w1 + w2)
        C = alpha * M + beta * K
        return M, C, K

    def analytical_frequencies_hz(
        self,
        temp_c: float = 22.0,
        damage_ratios: Tuple[float, float, float] = (0.0, 0.0, 0.0),
    ) -> np.ndarray:
        M, _, K = self.build_matrices(temp_c=temp_c, damage_ratios=damage_ratios)
        eigvals, _ = np.linalg.eigh(np.linalg.inv(M) @ K)
        return np.sort(np.sqrt(np.maximum(eigvals, 0.0)) / (2.0 * np.pi))

    def simulate(
        self,
        duration_s: float = 10.0,
        fs_hz: float = 200.0,
        temp_c: float = 22.0,
        damage_ratios: Tuple[float, float, float] = (0.0, 0.0, 0.0),
        excitation_std: float = 0.5,
        sensor_noise_std: float = 0.002,
    ) -> SimulationResult:
        n_samples = int(duration_s * fs_hz)
        dt = 1.0 / fs_hz
        time_s = np.arange(n_samples) * dt
        M, C, K = self.build_matrices(temp_c=temp_c, damage_ratios=damage_ratios)
        M_inv = np.linalg.inv(M)

        # Base excitation (band-limited white noise)
        base_accel = self.rng.normal(0.0, excitation_std, size=n_samples)

        u = np.zeros(3)
        v = np.zeros(3)
        accel_storeys = np.zeros((n_samples, 3))

        for i in range(n_samples):
            f_ext = -M @ np.ones(3) * base_accel[i]
            a = M_inv @ (f_ext - C @ v - K @ u)
            # Velocity Verlet / semi-implicit integration
            v = v + a * dt
            u = u + v * dt
            accel_storeys[i] = a + base_accel[i]

        # Combine [Base, S1, S2, S3] + measurement noise
        accel_all = np.column_stack([base_accel, accel_storeys])
        accel_all += self.rng.normal(0.0, sensor_noise_std, size=accel_all.shape)
        temps = np.full(n_samples, temp_c, dtype=float) + self.rng.normal(0.0, 0.05, size=n_samples)
        freqs = self.analytical_frequencies_hz(temp_c=temp_c, damage_ratios=damage_ratios)
        return SimulationResult(
            time_s=time_s,
            accel_g=accel_all,
            temp_c=temps,
            fs_hz=fs_hz,
            true_natural_freqs_hz=freqs,
        )


class BenchmarkAdapter:
    """Normalizes external SHM benchmark arrays (IASC-ASCE / LANL) to SimulationResult."""

    @staticmethod
    def from_array(
        accel_matrix: np.ndarray,
        fs_hz: float,
        temp_c: float = 22.0,
    ) -> SimulationResult:
        n_samples = accel_matrix.shape[0]
        time_s = np.arange(n_samples) / fs_hz
        temps = np.full(n_samples, temp_c, dtype=float)
        return SimulationResult(
            time_s=time_s,
            accel_g=accel_matrix,
            temp_c=temps,
            fs_hz=fs_hz,
            true_natural_freqs_hz=np.array([]),
        )
