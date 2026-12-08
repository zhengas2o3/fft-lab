"""Unit tests for fft_lab.fft: FFT/DFT, windows, spectrum, interpolation."""

import cmath
import math
import random
import unittest

from fft_lab.fft import (
    dft,
    fft,
    ifft,
    is_power_of_two,
    next_power_of_two,
    parabolic_interpolation,
    spectrum,
    window_coefficients,
)
from fft_lab.signal import find_peaks, sine, sum_of_sines


def _close(a: complex, b: complex, tol: float = 1e-9) -> bool:
    return abs(a - b) <= tol


class TestHelpers(unittest.TestCase):
    def test_is_power_of_two(self):
        for n in (1, 2, 4, 8, 1024):
            self.assertTrue(is_power_of_two(n))
        for n in (0, 3, 5, 6, 7, 1000):
            self.assertFalse(is_power_of_two(n))

    def test_next_power_of_two(self):
        self.assertEqual(next_power_of_two(1), 1)
        self.assertEqual(next_power_of_two(5), 8)
        self.assertEqual(next_power_of_two(8), 8)
        self.assertEqual(next_power_of_two(1000), 1024)
        with self.assertRaises(ValueError):
            next_power_of_two(0)


class TestDft(unittest.TestCase):
    def test_empty_raises(self):
        with self.assertRaises(ValueError):
            dft([])
        with self.assertRaises(ValueError):
            fft([])

    def test_impulse(self):
        # DFT of a unit impulse is all ones.
        out = dft([1, 0, 0, 0])
        for value in out:
            self.assertTrue(_close(value, 1 + 0j))

    def test_constant(self):
        # DFT of a constant is N at bin 0, zero elsewhere.
        out = dft([3, 3, 3, 3])
        self.assertTrue(_close(out[0], 12 + 0j))
        for value in out[1:]:
            self.assertTrue(_close(value, 0j))

    def test_known_small_dft(self):
        # Hand-computed DFT of [1, 2, 3, 4].
        out = dft([1, 2, 3, 4])
        expected = [10 + 0j, -2 + 2j, -2 + 0j, -2 - 2j]
        for got, want in zip(out, expected):
            self.assertTrue(_close(got, want), f"{got} != {want}")


class TestFft(unittest.TestCase):
    def test_fft_matches_dft_power_of_two(self):
        rng = random.Random(7)
        for n in (2, 4, 8, 16, 64):
            x = [rng.uniform(-1, 1) + 1j * rng.uniform(-1, 1) for _ in range(n)]
            got = fft(x)
            want = dft(x)
            self.assertEqual(len(got), n)
            for g, w in zip(got, want):
                self.assertTrue(_close(g, w, tol=1e-9), f"n={n}: {g} != {w}")

    def test_fft_falls_back_to_dft_non_power_of_two(self):
        rng = random.Random(11)
        for n in (3, 5, 7, 12, 100):
            x = [rng.uniform(-1, 1) for _ in range(n)]
            got = fft(x)
            want = dft(x)
            self.assertEqual(len(got), n)
            for g, w in zip(got, want):
                self.assertTrue(_close(g, w, tol=1e-9), f"n={n}: {g} != {w}")

    def test_fft_real_input(self):
        out = fft([0, 1, 0, -1])
        self.assertTrue(_close(out[1], -2j))
        self.assertTrue(_close(out[3], 2j))

    def test_ifft_round_trip_power_of_two(self):
        rng = random.Random(3)
        x = [rng.uniform(-2, 2) for _ in range(32)]
        recovered = ifft(fft(x))
        for got, want in zip(recovered, x):
            self.assertAlmostEqual(got.real, want, places=9)
            self.assertAlmostEqual(got.imag, 0.0, places=9)

    def test_ifft_round_trip_non_power_of_two(self):
        rng = random.Random(5)
        x = [rng.uniform(-2, 2) for _ in range(10)]
        recovered = ifft(fft(x))
        for got, want in zip(recovered, x):
            self.assertAlmostEqual(got.real, want, places=9)
            self.assertAlmostEqual(got.imag, 0.0, places=9)

    def test_ifft_of_fft_is_identity_for_complex(self):
        x = [1 + 2j, 3 - 1j, 0.5 + 0.5j, -2 + 0j]
        recovered = ifft(fft(x))
        for got, want in zip(recovered, x):
            self.assertTrue(_close(got, want, tol=1e-9))

    def test_parseval(self):
        # Sum |x|^2 == sum |X|^2 / N (Parseval's theorem).
        rng = random.Random(9)
        for n in (16, 100):
            x = [rng.uniform(-1, 1) for _ in range(n)]
            energy_time = sum(v * v for v in x)
            energy_freq = sum(abs(v) ** 2 for v in fft(x)) / n
            self.assertAlmostEqual(energy_time, energy_freq, places=8)

    def test_pure_sine_single_peak(self):
        # A sine at an exact bin frequency has (almost) all energy in one bin.
        # sr == n makes the bin width 1 Hz, so 50 Hz is exactly bin 50.
        sr, n, freq = 1024.0, 1024, 50.0
        x = sine(freq, sr, n)
        X = fft(x)
        bin_index = int(round(freq * n / sr))
        mags = [abs(v) for v in X]
        self.assertAlmostEqual(mags[bin_index], n / 2, places=6)
        self.assertAlmostEqual(mags[n - bin_index], n / 2, places=6)
        for k, mag in enumerate(mags):
            if k not in (bin_index, n - bin_index):
                self.assertLess(mag, 1e-6, f"leakage at bin {k}: {mag}")


class TestWindows(unittest.TestCase):
    def test_none_is_all_ones(self):
        self.assertEqual(window_coefficients("none", 5), [1.0] * 5)

    def test_hann_endpoints_and_shape(self):
        w = window_coefficients("hann", 9)  # odd length samples the centre
        self.assertEqual(len(w), 9)
        self.assertAlmostEqual(w[0], 0.0)
        self.assertAlmostEqual(w[-1], 0.0)
        self.assertAlmostEqual(max(w), 1.0, places=6)
        self.assertTrue(all(-1e-12 <= v <= 1.0 + 1e-12 for v in w))
        # Symmetric Hann window sums to (N-1)/2 (both endpoints are zero).
        self.assertAlmostEqual(sum(window_coefficients("hann", 100)), 49.5, places=6)

    def test_hamming_midpoint(self):
        w = window_coefficients("hamming", 101)
        self.assertAlmostEqual(w[0], 0.08, places=6)
        self.assertAlmostEqual(w[50], 1.0, places=6)
        self.assertTrue(all(-1e-12 <= v <= 1.0 + 1e-12 for v in w))

    def test_blackman_endpoints(self):
        w = window_coefficients("blackman", 64)
        self.assertAlmostEqual(w[0], 0.0, places=9)
        self.assertAlmostEqual(w[-1], 0.0, places=9)
        self.assertTrue(all(-1e-12 <= v <= 1.0 + 1e-12 for v in w))

    def test_single_sample_window(self):
        for name in ("none", "hann", "hamming", "blackman"):
            self.assertEqual(window_coefficients(name, 1), [1.0])

    def test_unknown_window_raises(self):
        with self.assertRaises(ValueError):
            window_coefficients("triangle", 8)


class TestSpectrum(unittest.TestCase):
    def test_spectrum_bin_count_and_freqs(self):
        bins = spectrum([0.0] * 100, sample_rate=1000.0)
        self.assertEqual(len(bins), 51)  # 0 .. n//2
        self.assertAlmostEqual(bins[0].freq, 0.0)
        self.assertAlmostEqual(bins[-1].freq, 500.0)
        self.assertAlmostEqual(bins[1].freq, 10.0)

    def test_spectrum_silence_is_minus_inf_db(self):
        bins = spectrum([0.0] * 16, sample_rate=100.0)
        for b in bins:
            self.assertEqual(b.magnitude, 0.0)
            self.assertTrue(math.isinf(b.db) and b.db < 0)

    def test_spectrum_peak_db_is_zero(self):
        bins = spectrum(sine(50.0, 1000.0, 1024), 1000.0)
        self.assertEqual(max(b.db for b in bins), 0.0)

    def test_spectrum_empty_raises(self):
        with self.assertRaises(ValueError):
            spectrum([], 1000.0)

    def test_spectrum_bad_sample_rate_raises(self):
        with self.assertRaises(ValueError):
            spectrum([1.0, 2.0], 0.0)


class TestInterpolation(unittest.TestCase):
    def test_exact_bin_gives_zero_offset(self):
        self.assertAlmostEqual(parabolic_interpolation([1.0, 4.0, 1.0], 1), 0.0)

    def test_asymmetric_peak_shifts_toward_larger_neighbour(self):
        delta = parabolic_interpolation([1.0, 4.0, 3.0], 1)
        self.assertGreater(delta, 0.0)
        self.assertLessEqual(delta, 1.0)
        delta2 = parabolic_interpolation([3.0, 4.0, 1.0], 1)
        self.assertLess(delta2, 0.0)

    def test_edge_bins_give_zero(self):
        self.assertEqual(parabolic_interpolation([5.0, 1.0, 1.0], 0), 0.0)
        self.assertEqual(parabolic_interpolation([1.0, 1.0, 5.0], 2), 0.0)

    def test_flat_peak_gives_zero(self):
        self.assertEqual(parabolic_interpolation([2.0, 2.0, 2.0], 1), 0.0)


class TestFindPeaks(unittest.TestCase):
    def test_two_tones_detected(self):
        # sr == n makes the bin width 1 Hz, so 50 and 125 Hz are exact bins.
        x = sum_of_sines([50.0, 125.0], 1024.0, 1024)
        bins = spectrum(x, 1024.0)
        peaks = find_peaks(bins, threshold_db=-60.0, top=5)
        freqs = sorted(p.freq for p in peaks)
        self.assertEqual(len(freqs), 2)
        self.assertAlmostEqual(freqs[0], 50.0, places=1)
        self.assertAlmostEqual(freqs[1], 125.0, places=1)

    def test_off_bin_sine_refined_frequency(self):
        # 50.4 Hz is not an exact bin (bin width ~0.977 Hz); interpolation
        # should bring the estimate closer to the true frequency than the
        # nearest raw bin centre (bin 52 = 50.781 Hz).
        x = sine(50.4, 1000.0, 1024)
        bins = spectrum(x, 1000.0)
        peaks = find_peaks(bins, top=1)
        self.assertEqual(len(peaks), 1)
        self.assertAlmostEqual(peaks[0].freq, 50.4, delta=0.3)
        self.assertLess(abs(peaks[0].freq - 50.4), abs(50.78125 - 50.4))

    def test_threshold_filters_weak_peaks(self):
        x = sum_of_sines([50.0, 125.0], 1024.0, 1024, amplitudes=[1.0, 0.01])
        bins = spectrum(x, 1024.0)
        # The 125 Hz component sits about -40 dB below the 50 Hz one.
        strong_only = find_peaks(bins, threshold_db=-20.0, top=10)
        self.assertEqual(len(strong_only), 1)
        self.assertAlmostEqual(strong_only[0].freq, 50.0, places=1)
        both = find_peaks(bins, threshold_db=-60.0, top=10)
        self.assertEqual(len(both), 2)

    def test_top_limits_results(self):
        x = sum_of_sines([50.0, 120.0, 200.0], 1000.0, 1024)
        bins = spectrum(x, 1000.0)
        self.assertEqual(len(find_peaks(bins, top=2)), 2)

    def test_silence_has_no_peaks(self):
        bins = spectrum([0.0] * 64, 1000.0)
        self.assertEqual(find_peaks(bins), [])

    def test_dc_peak_detected(self):
        bins = spectrum([1.0] * 64, 1000.0)
        peaks = find_peaks(bins, top=1)
        self.assertEqual(len(peaks), 1)
        self.assertAlmostEqual(peaks[0].freq, 0.0)


if __name__ == "__main__":
    unittest.main()
