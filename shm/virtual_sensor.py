"""Virtual sensor estimation for quarantined channels with uncertainty bounds (Stage 4)."""

from dataclasses import dataclass
from typing import Dict, List
import numpy as np


@dataclass
class VirtualEstimate:
    values: np.ndarray
    is_estimated: bool
    uncertainty_std: float


class VirtualSensorEstimator:
    """Estimates a quarantined channel from healthy neighbouring channels."""

    def __init__(self):
        self.models: Dict[int, tuple[List[int], np.ndarray, float]] = {}

    def fit_channel(self, target_idx: int, neighbour_indices: List[int], healthy_accel: np.ndarray) -> None:
        X = healthy_accel[:, neighbour_indices]
        X_aug = np.column_stack([X, np.ones(len(X))])
        y = healthy_accel[:, target_idx]
        coeffs, _, _, _ = np.linalg.lstsq(X_aug, y, rcond=None)
        preds = X_aug @ coeffs
        rmse = float(np.sqrt(np.mean((y - preds) ** 2)))
        self.models[target_idx] = (neighbour_indices, coeffs, rmse)

    def estimate(self, target_idx: int, accel: np.ndarray) -> VirtualEstimate:
        if target_idx not in self.models:
            raise KeyError(f"No virtual sensor model fitted for channel {target_idx}")
        neighbour_indices, coeffs, rmse = self.models[target_idx]
        X = accel[:, neighbour_indices]
        X_aug = np.column_stack([X, np.ones(len(X))])
        preds = X_aug @ coeffs
        return VirtualEstimate(
            values=preds,
            is_estimated=True,
            uncertainty_std=rmse,
        )
