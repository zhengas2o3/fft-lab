"""fft-lab: an FFT / signal-analysis CLI in pure Python.

Zero third-party dependencies — the FFT is implemented from scratch.
"""

from .fft import (
    SpectrumBin,
    dft,
    fft,
    ifft,
    is_power_of_two,
    next_power_of_two,
    parabolic_interpolation,
    spectrum,
    window_coefficients,
    windowed,
)
from .signal import (
    Peak,
    chirp,
    find_peaks,
    sine,
    square_wave,
    sum_of_sines,
    white_noise,
)

__version__ = "0.1.0"

__all__ = [
    "Peak",
    "SpectrumBin",
    "chirp",
    "dft",
    "fft",
    "find_peaks",
    "ifft",
    "is_power_of_two",
    "next_power_of_two",
    "parabolic_interpolation",
    "sine",
    "spectrum",
    "square_wave",
    "sum_of_sines",
    "white_noise",
    "window_coefficients",
    "windowed",
    "__version__",
]
