"""Time-synchronized SHM feature extraction: RMS, FFT, natural frequencies, mode shapes."""

from dataclasses import dataclass
from typing import Tuple
import numpy as np


@dataclass
class SHMFeatures:
    rms: np.ndarray
    freqs_hz: np.ndarray
    psd_mean: np.ndarray
    natural_freqs_hz: np.ndarray
    mode_shapes: np.ndarray  # shape (n_modes, n_channels)


def extract_features(
    accel: np.ndarray,
    fs_hz: float,
    n_modes: int = 3,
    f_min_hz: float = 1.0,
    f_max_hz: float = 40.0,
) -> SHMFeatures:
    """Extract RMS, FFT power spectrum, peak natural frequencies, and mode shapes."""
    x = accel - np.mean(accel, axis=0, keepdims=True)
    rms = np.sqrt(np.mean(x ** 2, axis=0))

    n = x.shape[0]
    window = np.hanning(n)[:, None]
    fft_vals = np.fft.rfft(x * window, axis=0)
    freqs = np.fft.rfftfreq(n, d=1.0 / fs_hz)

    band = (freqs >= f_min_hz) & (freqs <= f_max_hz)
    freqs_b = freqs[band]
    fft_b = fft_vals[band]
    psd = np.abs(fft_b) ** 2
    psd_mean = np.mean(psd, axis=1)

    # Peak-picking with minimum separation
    nat_freqs: list[float] = []
    mode_shapes: list[np.ndarray] = []
    order = np.argsort(psd_mean)[::-1]
    min_sep_hz = 1.5
    for idx in order:
        f_cand = float(freqs_b[idx])
        if all(abs(f_cand - f0) >= min_sep_hz for f0 in nat_freqs):
            nat_freqs.append(f_cand)
            vec = fft_b[idx]
            ref = vec[-1] if abs(vec[-1]) > 1e-12 else 1.0
            shape = np.real(vec / ref)
            norm = np.linalg.norm(shape) + 1e-12
            mode_shapes.append(shape / norm)
        if len(nat_freqs) >= n_modes:
            break

    if nat_freqs:
        sort_idx = np.argsort(nat_freqs)
        nat_freqs_arr = np.array(nat_freqs)[sort_idx]
        mode_shapes_arr = np.array(mode_shapes)[sort_idx]
    else:
        nat_freqs_arr = np.zeros(n_modes)
        mode_shapes_arr = np.zeros((n_modes, accel.shape[1]))

    return SHMFeatures(
        rms=rms,
        freqs_hz=freqs_b,
        psd_mean=psd_mean,
        natural_freqs_hz=nat_freqs_arr,
        mode_shapes=mode_shapes_arr,
    )
