"""Sensor fault injection and statistical fault classification (Stage 4)."""

import numpy as np

from shm.fault_model import FaultType


def inject_fault(
    signal: np.ndarray,
    fault_type: FaultType,
    rng: np.random.Generator | None = None,
) -> np.ndarray:
    """Inject a synthetic sensor fault into a 1D channel."""
    rng = rng or np.random.default_rng(0)
    out = signal.copy()
    if fault_type == FaultType.NONE:
        return out
    if fault_type == FaultType.SILENT:
        out[:] = np.nan
        return out
    if fault_type == FaultType.STUCK:
        out[:] = out[0]
        return out
    if fault_type == FaultType.BIASED:
        return out + 2.5
    if fault_type == FaultType.DRIFTING:
        t = np.linspace(0.0, 1.0, len(out))
        return out + 3.0 * t
    if fault_type == FaultType.NOISY:
        return out + rng.normal(0.0, 1.5, size=len(out))
    return out


def detect_channel_fault(
    signal: np.ndarray,
    baseline_rms: float,
    baseline_mean: float = 0.0,
) -> FaultType:
    """Classify a 1D sensor window into a FaultType."""
    if np.any(np.isnan(signal)) or len(signal) == 0:
        return FaultType.SILENT

    std = float(np.std(signal))
    if std < 1e-6:
        return FaultType.STUCK

    mean_val = float(np.mean(signal))
    n = len(signal)
    half = n // 2
    mean_shift = abs(float(np.mean(signal[half:])) - float(np.mean(signal[:half])))

    # Drifting: large difference between first half and second half mean
    if mean_shift > max(0.5, 2.0 * baseline_rms):
        return FaultType.DRIFTING

    # Biased: large DC offset without large drift
    if abs(mean_val - baseline_mean) > max(0.8, 3.0 * baseline_rms):
        return FaultType.BIASED

    # Noisy: RMS much larger than baseline without DC shift
    rms = float(np.sqrt(np.mean((signal - mean_val) ** 2)))
    if rms > max(0.5, 3.0 * baseline_rms):
        return FaultType.NOISY

    return FaultType.NONE
