"""Temperature- and loading-compensated damage detection baseline (Stage 3)."""

from dataclasses import dataclass
from typing import List, Tuple
import numpy as np

from shm.features import SHMFeatures


@dataclass
class DamageDecision:
    is_damaged: bool
    damage_score: float
    threshold: float
    freq_residual_hz: np.ndarray


class DamageBaselineModel:
    """Fits healthy baseline with linear temperature compensation."""

    def __init__(self, threshold: float = 1.5):
        self.threshold = threshold
        self.freq_coeffs: np.ndarray | None = None  # shape (2, n_modes): [slope, intercept]
        self.res_std: np.ndarray | None = None

    def fit(self, healthy_features: List[SHMFeatures], temps_c: List[float]) -> None:
        freqs = np.array([f.natural_freqs_hz for f in healthy_features])  # (N, n_modes)
        t = np.asarray(temps_c, dtype=float)
        design = np.column_stack([t, np.ones_like(t)])  # (N, 2)
        coeffs, _, _, _ = np.linalg.lstsq(design, freqs, rcond=None)
        preds = design @ coeffs
        residuals = freqs - preds
        self.freq_coeffs = coeffs
        self.res_std = np.maximum(np.std(residuals, axis=0), 0.15)

    def score(self, features: SHMFeatures, temp_c: float) -> DamageDecision:
        if self.freq_coeffs is None or self.res_std is None:
            raise RuntimeError("DamageBaselineModel must be fitted before scoring.")
        design = np.array([temp_c, 1.0])
        expected_freqs = design @ self.freq_coeffs
        residual = expected_freqs - features.natural_freqs_hz  # positive when freq drops
        z_scores = np.abs(residual) / self.res_std
        damage_score = float(np.sqrt(np.mean(z_scores ** 2)))
        return DamageDecision(
            is_damaged=damage_score > self.threshold,
            damage_score=damage_score,
            threshold=self.threshold,
            freq_residual_hz=residual,
        )
