"""Core FFT/DFT routines, window functions, and spectrum helpers.

Pure Python standard library — the FFT is implemented from scratch with
complex numbers, no NumPy. ``fft()`` uses an iterative radix-2
Cooley–Tukey transform for power-of-2 lengths (O(n log n)) and falls back
to a naive DFT for any other length (O(n^2)); the cost of the fallback is
documented wherever it matters.
"""

from __future__ import annotations

import cmath
import math
from typing import NamedTuple, Sequence

__all__ = [
    "SpectrumBin",
    "dft",
    "fft",
    "ifft",
    "is_power_of_two",
    "next_power_of_two",
    "parabolic_interpolation",
    "spectrum",
    "window_coefficients",
    "windowed",
]


class SpectrumBin(NamedTuple):
    """One frequency bin of a real-valued signal's spectrum."""

    freq: float       # Frequency in Hz.
    magnitude: float  # |X[k]|, the raw DFT magnitude.
    db: float         # 20*log10(magnitude / max_magnitude); -inf for silence.


def is_power_of_two(n: int) -> bool:
    return n > 0 and (n & (n - 1)) == 0


def next_power_of_two(n: int) -> int:
    if n < 1:
        raise ValueError("n must be at least 1")
    p = 1
    while p < n:
        p <<= 1
    return p


def dft(x: Sequence[complex]) -> list[complex]:
    """Naive discrete Fourier transform, O(n^2).

    Correct for any length, but slow for large inputs — prefer :func:`fft`.
    """
    x = [complex(v) for v in x]
    n = len(x)
    if n == 0:
        raise ValueError("dft of empty input")
    out: list[complex] = []
    for k in range(n):
        total = 0j
        for t in range(n):
            total += x[t] * cmath.exp(-2j * math.pi * k * t / n)
        out.append(total)
    return out


def _fft_radix2(x: list[complex]) -> list[complex]:
    """Iterative radix-2 Cooley–Tukey FFT. Requires len(x) a power of 2."""
    n = len(x)
    a = list(x)
    # Bit-reversal permutation.
    j = 0
    for i in range(1, n):
        bit = n >> 1
        while j & bit:
            j ^= bit
            bit >>= 1
        j |= bit
        if i < j:
            a[i], a[j] = a[j], a[i]
    length = 2
    while length <= n:
        wlen = cmath.exp(-2j * math.pi / length)
        for i in range(0, n, length):
            w = 1 + 0j
            half = length // 2
            for j in range(half):
                u = a[i + j]
                v = a[i + j + half] * w
                a[i + j] = u + v
                a[i + j + half] = u - v
                w *= wlen
        length <<= 1
    return a


def fft(x: Sequence[complex]) -> list[complex]:
    """Fourier transform of ``x``.

    Power-of-2 lengths use the iterative radix-2 FFT (O(n log n));
    any other length falls back to the naive DFT (O(n^2)).
    """
    x = [complex(v) for v in x]
    if not x:
        raise ValueError("fft of empty input")
    if is_power_of_two(len(x)):
        return _fft_radix2(x)
    return dft(x)


def ifft(X: Sequence[complex]) -> list[complex]:
    """Inverse Fourier transform (same length rule as :func:`fft`)."""
    X = [complex(v) for v in X]
    if not X:
        raise ValueError("ifft of empty input")
    conj = [v.conjugate() for v in X]
    if is_power_of_two(len(X)):
        y = _fft_radix2(conj)
    else:
        y = dft(conj)
    n = len(X)
    return [v.conjugate() / n for v in y]


_WINDOWS = ("none", "hann", "hamming", "blackman")


def window_coefficients(name: str, n: int) -> list[float]:
    """Window coefficients of length ``n``.

    ``"none"`` is all ones. ``"hann"``, ``"hamming"`` and ``"blackman"``
    are the standard periodic windows (endpoints are ~0 for hann/blackman).
    Raises ``ValueError`` for an unknown window name.
    """
    if n < 1:
        raise ValueError("window length must be at least 1")
    name = name.lower()
    if name not in _WINDOWS:
        raise ValueError(f"unknown window {name!r}; choose from {', '.join(_WINDOWS)}")
    if name == "none" or n == 1:
        return [1.0] * n
    coeffs: list[float] = []
    for i in range(n):
        angle = 2.0 * math.pi * i / (n - 1)
        if name == "hann":
            coeffs.append(0.5 * (1.0 - math.cos(angle)))
        elif name == "hamming":
            coeffs.append(0.54 - 0.46 * math.cos(angle))
        else:  # blackman
            coeffs.append(0.42 - 0.5 * math.cos(angle) + 0.08 * math.cos(2.0 * angle))
    return coeffs


def windowed(samples: Sequence[float], name: str) -> list[float]:
    """Return ``samples`` multiplied by the named window."""
    coeffs = window_coefficients(name, len(samples))
    return [s * c for s, c in zip(samples, coeffs)]


def spectrum(
    samples: Sequence[float],
    sample_rate: float,
    window: str = "hann",
) -> list[SpectrumBin]:
    """Magnitude spectrum of real-valued ``samples``.

    Returns bins ``k = 0 .. n//2`` (the non-redundant half of the DFT).
    ``db`` is relative to the strongest bin (0 dB at the peak, ``-inf``
    for a zero-magnitude bin). Frequencies are in Hz.
    """
    if not samples:
        raise ValueError("no samples")
    if sample_rate <= 0:
        raise ValueError("sample_rate must be positive")
    values = windowed(samples, window)
    transformed = fft(values)
    n = len(samples)
    half = n // 2
    max_mag = max(abs(transformed[k]) for k in range(half + 1))
    if max_mag == 0:
        max_mag = 1.0
    bins: list[SpectrumBin] = []
    for k in range(half + 1):
        mag = abs(transformed[k])
        db = 20.0 * math.log10(mag / max_mag) if mag > 0 else float("-inf")
        bins.append(SpectrumBin(freq=k * sample_rate / n, magnitude=mag, db=db))
    return bins


def parabolic_interpolation(mags: Sequence[float], k: int) -> float:
    """Refine the position of a peak at bin ``k`` by parabolic interpolation.

    Returns the fractional bin offset in [-1, 1]; 0 when the neighbours
    are symmetric or the peak is at an edge. Uses magnitudes (not dB),
    the standard choice for spectral peak refinement.
    """
    if k <= 0 or k >= len(mags) - 1:
        return 0.0
    a, b, c = mags[k - 1], mags[k], mags[k + 1]
    denom = a - 2.0 * b + c
    if denom == 0:
        return 0.0
    delta = 0.5 * (a - c) / denom
    return max(-1.0, min(1.0, delta))
