"""Unit tests for fft_lab.signal: generators and their properties."""

import math
import unittest

from fft_lab.fft import spectrum
from fft_lab.signal import (
    chirp,
    find_peaks,
    sine,
    square_wave,
    sum_of_sines,
    white_noise,
)


class TestSine(unittest.TestCase):
    def test_length_and_first_sample(self):
        x = sine(50.0, 1000.0, 10)
        self.assertEqual(len(x), 10)
        self.assertAlmostEqual(x[0], 0.0)

    def test_known_values(self):
        # sin(2*pi*1*t/4): 0, 1, 0, -1.
        x = sine(1.0, 4.0, 4)
        self.assertAlmostEqual(x[0], 0.0)
        self.assertAlmostEqual(x[1], 1.0)
        self.assertAlmostEqual(x[2], 0.0, places=9)
        self.assertAlmostEqual(x[3], -1.0)

    def test_amplitude_and_phase(self):
        x = sine(1.0, 4.0, 4, amplitude=2.0, phase=math.pi / 2)
        # 2*cos(2*pi*t/4): 2, 0, -2, 0.
        self.assertAlmostEqual(x[0], 2.0)
        self.assertAlmostEqual(x[1], 0.0, places=9)
        self.assertAlmostEqual(x[2], -2.0)
        self.assertAlmostEqual(x[3], 0.0, places=9)

    def test_invalid_args_raise(self):
        with self.assertRaises(ValueError):
            sine(50.0, 1000.0, 0)
        with self.assertRaises(ValueError):
            sine(50.0, 0.0, 10)

    def test_spectrum_peak_at_generated_frequency(self):
        x = sine(120.0, 1000.0, 1024)
        peaks = find_peaks(spectrum(x, 1000.0), top=1)
        self.assertEqual(len(peaks), 1)
        self.assertAlmostEqual(peaks[0].freq, 120.0, delta=1.0)


class TestSumOfSines(unittest.TestCase):
    def test_contains_both_components(self):
        x = sum_of_sines([50.0, 120.0], 1000.0, 1024)
        peaks = find_peaks(spectrum(x, 1000.0), top=2)
        freqs = sorted(p.freq for p in peaks)
        self.assertAlmostEqual(freqs[0], 50.0, places=1)
        self.assertAlmostEqual(freqs[1], 120.0, places=1)

    def test_amplitudes_scale_components(self):
        x = sum_of_sines([50.0], 1000.0, 8, amplitudes=[3.0])
        y = sine(50.0, 1000.0, 8, amplitude=3.0)
        self.assertEqual(x, y)

    def test_mismatched_amplitudes_raise(self):
        with self.assertRaises(ValueError):
            sum_of_sines([50.0, 120.0], 1000.0, 8, amplitudes=[1.0])

    def test_empty_freqs_raise(self):
        with self.assertRaises(ValueError):
            sum_of_sines([], 1000.0, 8)


class TestChirp(unittest.TestCase):
    def test_length_and_start(self):
        x = chirp(20.0, 200.0, 1000.0, 100)
        self.assertEqual(len(x), 100)
        self.assertAlmostEqual(x[0], 0.0)

    def test_instantaneous_frequency_sweeps_up(self):
        # Zero-crossing rate is low at the start and high at the end.
        x = chirp(20.0, 400.0, 8000.0, 8000)
        def crossings(segment):
            return sum(
                1 for a, b in zip(segment, segment[1:]) if (a < 0) != (b < 0)
            )
        early = crossings(x[:1000])
        late = crossings(x[-1000:])
        self.assertLess(early, late)
        self.assertGreater(late, early * 3)

    def test_constant_chirp_is_a_sine(self):
        x = chirp(50.0, 50.0, 1000.0, 64)
        y = sine(50.0, 1000.0, 64)
        for a, b in zip(x, y):
            self.assertAlmostEqual(a, b, places=9)


class TestWhiteNoise(unittest.TestCase):
    def test_seed_reproduces_samples(self):
        self.assertEqual(white_noise(50, seed=42), white_noise(50, seed=42))

    def test_different_seeds_differ(self):
        self.assertNotEqual(white_noise(50, seed=1), white_noise(50, seed=2))

    def test_statistics(self):
        x = white_noise(10000, seed=123)
        mean = sum(x) / len(x)
        var = sum((v - mean) ** 2 for v in x) / len(x)
        self.assertAlmostEqual(mean, 0.0, delta=0.05)
        self.assertAlmostEqual(var, 1.0, delta=0.05)

    def test_amplitude_scales_stddev(self):
        x = white_noise(10000, seed=123, amplitude=2.0)
        var = sum(v * v for v in x) / len(x)
        self.assertAlmostEqual(var, 4.0, delta=0.2)

    def test_flat_spectrum(self):
        # White noise has no dominant peak: strongest bin is far below
        # what a pure tone of the same energy would give.
        x = white_noise(1024, seed=9)
        bins = spectrum(x, 1000.0, window="none")
        peak = max(b.magnitude for b in bins)
        self.assertLess(peak, 1024 / 2 * 0.5)


class TestSquareWave(unittest.TestCase):
    def test_values_are_plus_minus_amplitude(self):
        x = square_wave(50.0, 1000.0, 100)
        self.assertTrue(all(v in (1.0, -1.0) for v in x))
        self.assertEqual(x[0], 1.0)

    def test_amplitude(self):
        x = square_wave(50.0, 1000.0, 100, amplitude=2.5)
        self.assertTrue(all(v in (2.5, -2.5) for v in x))

    def test_odd_harmonics_present(self):
        # A square wave's spectrum has odd harmonics (50, 150, 250 Hz).
        x = square_wave(50.0, 1000.0, 1024)
        peaks = find_peaks(spectrum(x, 1000.0), threshold_db=-40.0, top=10)
        freqs = sorted(p.freq for p in peaks)
        self.assertIn(50, [round(f) for f in freqs])
        self.assertIn(150, [round(f) for f in freqs])
        self.assertIn(250, [round(f) for f in freqs])


if __name__ == "__main__":
    unittest.main()
