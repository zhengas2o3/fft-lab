"""Test-signal generators and spectral peak detection.

All generators return plain lists of floats (one sample per element) and
use only the Python standard library.
"""

from __future__ import annotations

import math
import random
from typing import NamedTuple, Sequence

from .fft import SpectrumBin, parabolic_interpolation

__all__ = [
    "Peak",
    "chirp",
    "find_peaks",
    "sine",
    "square_wave",
    "sum_of_sines",
    "white_noise",
]


class Peak(NamedTuple):
    """A dominant frequency found in a spectrum."""

    freq: float       # Refined frequency in Hz (parabolic interpolation).
    magnitude: float  # Raw DFT magnitude at the peak bin.
    db: float         # Magnitude in dB relative to the strongest bin.


def sine(
    freq: float,
    sample_rate: float,
    n: int,
    amplitude: float = 1.0,
    phase: float = 0.0,
) -> list[float]:
    """A pure sine wave: ``amplitude * sin(2*pi*freq*t + phase)``.

    ``phase`` is in radians. ``n`` samples at ``sample_rate`` Hz.
    """
    if n < 1:
        raise ValueError("n must be at least 1")
    if sample_rate <= 0:
        raise ValueError("sample_rate must be positive")
    return [
        amplitude * math.sin(2.0 * math.pi * freq * t / sample_rate + phase)
        for t in range(n)
    ]


def sum_of_sines(
    freqs: Sequence[float],
    sample_rate: float,
    n: int,
    amplitudes: Sequence[float] | None = None,
    phase: float = 0.0,
) -> list[float]:
    """A sum of sine waves, one per frequency in ``freqs``.

    ``amplitudes`` (default: 1.0 for every component) must match ``freqs``
    in length. All components share ``phase``.
    """
    if not freqs:
        raise ValueError("at least one frequency is required")
    if amplitudes is None:
        amplitudes = [1.0] * len(freqs)
    if len(amplitudes) != len(freqs):
        raise ValueError("amplitudes must have the same length as freqs")
    components = [
        sine(f, sample_rate, n, amplitude=a, phase=phase)
        for f, a in zip(freqs, amplitudes)
    ]
    return [sum(values) for values in zip(*components)]


def chirp(
    f0: float,
    f1: float,
    sample_rate: float,
    n: int,
    amplitude: float = 1.0,
) -> list[float]:
    """A linear frequency sweep from ``f0`` to ``f1`` Hz.

    The instantaneous frequency rises linearly from ``f0`` at t=0 to
    ``f1`` at the end of the signal.
    """
    if n < 1:
        raise ValueError("n must be at least 1")
    if sample_rate <= 0:
        raise ValueError("sample_rate must be positive")
    duration = n / sample_rate
    out: list[float] = []
    for t in range(n):
        time = t / sample_rate
        phase = 2.0 * math.pi * (
            f0 * time + (f1 - f0) * time * time / (2.0 * duration)
        )
        out.append(amplitude * math.sin(phase))
    return out


def white_noise(n: int, seed: int | None = None, amplitude: float = 1.0) -> list[float]:
    """Gaussian white noise (mean 0, standard deviation ``amplitude``).

    A fixed ``seed`` reproduces the same samples, which makes noise a
    useful deterministic test signal.
    """
    if n < 1:
        raise ValueError("n must be at least 1")
    rng = random.Random(seed)
    return [amplitude * rng.gauss(0.0, 1.0) for _ in range(n)]


def square_wave(
    freq: float,
    sample_rate: float,
    n: int,
    amplitude: float = 1.0,
) -> list[float]:
    """A square wave alternating between ``+amplitude`` and ``-amplitude``.

    The sign follows the underlying sine, so the wave starts at
    ``+amplitude`` at t=0.
    """
    if n < 1:
        raise ValueError("n must be at least 1")
    if sample_rate <= 0:
        raise ValueError("sample_rate must be positive")
    return [
        amplitude
        * (1.0 if math.sin(2.0 * math.pi * freq * t / sample_rate) >= 0 else -1.0)
        for t in range(n)
    ]


def find_peaks(
    bins: Sequence[SpectrumBin],
    threshold_db: float = -60.0,
    top: int = 10,
) -> list[Peak]:
    """Find dominant frequencies in a spectrum.

    A bin is a peak when it is a local magnitude maximum (strictly above
    its left neighbour, at or above its right neighbour) and its level is
    at or above ``threshold_db``. Frequencies are refined by parabolic
    interpolation between neighbouring bins. Results are sorted by
    magnitude, strongest first, and truncated to ``top`` entries
    (``top <= 0`` means no limit).
    """
    if not bins:
        return []
    mags = [b.magnitude for b in bins]
    bin_width = bins[1].freq - bins[0].freq if len(bins) > 1 else 0.0
    found: list[Peak] = []
    # DC bin: a peak when it is at least as strong as its neighbour.
    if len(bins) == 1:
        if bins[0].db >= threshold_db:
            found.append(Peak(bins[0].freq, mags[0], bins[0].db))
    elif mags[0] >= mags[1] and bins[0].db >= threshold_db:
        found.append(Peak(bins[0].freq, mags[0], bins[0].db))
    for k in range(1, len(bins) - 1):
        if mags[k] > mags[k - 1] and mags[k] >= mags[k + 1] and bins[k].db >= threshold_db:
            delta = parabolic_interpolation(mags, k)
            found.append(
                Peak(bins[k].freq + delta * bin_width, mags[k], bins[k].db)
            )
    found.sort(key=lambda p: p.magnitude, reverse=True)
    return found[:top] if top and top > 0 else found
