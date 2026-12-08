"""End-to-end CLI tests for fft-lab (via ``python -m fft_lab``)."""

import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

PROJECT_DIR = Path(__file__).resolve().parent.parent


def run_cli(args, stdin_text=None):
    """Run the CLI in-process via the module entry point."""
    return subprocess.run(
        [sys.executable, "-m", "fft_lab", *args],
        input=stdin_text,
        capture_output=True,
        text=True,
        cwd=PROJECT_DIR,
    )


def make_samples_file(directory, samples):
    path = Path(directory) / "samples.txt"
    path.write_text("\n".join(repr(v) for v in samples) + "\n", encoding="utf-8")
    return str(path)


class TestGenerateCli(unittest.TestCase):
    def test_generate_sine_defaults(self):
        result = run_cli(["generate", "--samples", "8"])
        self.assertEqual(result.returncode, 0, result.stderr)
        lines = result.stdout.strip().splitlines()
        self.assertEqual(len(lines), 8)
        self.assertAlmostEqual(float(lines[0]), 0.0)

    def test_generate_sine_deterministic(self):
        a = run_cli(["generate", "--kind", "sine", "--freq", "50",
                     "--samples", "100"])
        b = run_cli(["generate", "--kind", "sine", "--freq", "50",
                     "--samples", "100"])
        self.assertEqual(a.stdout, b.stdout)

    def test_generate_noise_with_seed_deterministic(self):
        a = run_cli(["generate", "--kind", "noise", "--seed", "42",
                     "--samples", "50"])
        b = run_cli(["generate", "--kind", "noise", "--seed", "42",
                     "--samples", "50"])
        self.assertEqual(a.returncode, 0, a.stderr)
        self.assertEqual(a.stdout, b.stdout)

    def test_generate_noise_without_seed_varies(self):
        a = run_cli(["generate", "--kind", "noise", "--samples", "50"])
        b = run_cli(["generate", "--kind", "noise", "--samples", "50"])
        self.assertNotEqual(a.stdout, b.stdout)

    def test_generate_sum_and_chirp_and_square(self):
        for kind, extra in (
            ("sum", ["--freqs", "50,120"]),
            ("chirp", ["--f0", "20", "--f1", "200"]),
            ("square", []),
        ):
            result = run_cli(["generate", "--kind", kind, "--samples", "64",
                              *extra])
            self.assertEqual(result.returncode, 0, result.stderr)
            self.assertEqual(len(result.stdout.strip().splitlines()), 64)

    def test_generate_sum_bad_freqs(self):
        result = run_cli(["generate", "--kind", "sum", "--freqs", "abc"])
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("error", result.stderr)

    def test_generate_invalid_samples(self):
        result = run_cli(["generate", "--samples", "0"])
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("error", result.stderr)

    def test_generate_to_file(self):
        with tempfile.TemporaryDirectory() as tmp:
            out = str(Path(tmp) / "out.txt")
            result = run_cli(["generate", "--samples", "10", "--output", out])
            self.assertEqual(result.returncode, 0, result.stderr)
            self.assertEqual(len(Path(out).read_text().strip().splitlines()), 10)


class TestSpectrumCli(unittest.TestCase):
    def test_spectrum_finds_50hz_peak(self):
        gen = run_cli(["generate", "--kind", "sine", "--freq", "50",
                       "--sample-rate", "1000", "--samples", "1000"])
        self.assertEqual(gen.returncode, 0, gen.stderr)
        spec = run_cli(["spectrum", "-", "--sample-rate", "1000", "--top", "3"],
                       stdin_text=gen.stdout)
        self.assertEqual(spec.returncode, 0, spec.stderr)
        self.assertIn("50.000", spec.stdout)
        self.assertIn("top 3 peaks:", spec.stdout)

    def test_spectrum_json_output(self):
        gen = run_cli(["generate", "--kind", "sine", "--freq", "50",
                       "--sample-rate", "1000", "--samples", "1000"])
        spec = run_cli(["spectrum", "-", "--sample-rate", "1000",
                        "--top", "1", "--json"], stdin_text=gen.stdout)
        self.assertEqual(spec.returncode, 0, spec.stderr)
        data = json.loads(spec.stdout)
        self.assertEqual(data["samples"], 1000)
        self.assertEqual(data["sample_rate"], 1000.0)
        self.assertEqual(len(data["bins"]), 501)
        self.assertEqual(len(data["peaks"]), 1)
        self.assertAlmostEqual(data["peaks"][0]["freq"], 50.0, places=1)
        self.assertAlmostEqual(data["peaks"][0]["db"], 0.0)

    def test_spectrum_bins_flag_lists_all_bins(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = make_samples_file(tmp, [0.0, 1.0, 0.0, -1.0] * 4)
            result = run_cli(["spectrum", path, "--sample-rate", "16",
                              "--bins"])
            self.assertEqual(result.returncode, 0, result.stderr)
            self.assertIn("freq(Hz)  magnitude  dB", result.stdout)
            self.assertIn("0.000", result.stdout)

    def test_spectrum_from_file(self):
        with tempfile.TemporaryDirectory() as tmp:
            gen = run_cli(["generate", "--kind", "sine", "--freq", "120",
                           "--sample-rate", "1000", "--samples", "1000",
                           "--output", str(Path(tmp) / "sine.txt")])
            self.assertEqual(gen.returncode, 0, gen.stderr)
            spec = run_cli(["spectrum", str(Path(tmp) / "sine.txt"),
                            "--sample-rate", "1000", "--top", "1"])
            self.assertEqual(spec.returncode, 0, spec.stderr)
            self.assertIn("120.000", spec.stdout)

    def test_spectrum_empty_input_fails(self):
        result = run_cli(["spectrum", "-"], stdin_text="")
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("error", result.stderr)
        self.assertIn("empty", result.stderr)

    def test_spectrum_non_numeric_line_fails(self):
        result = run_cli(["spectrum", "-"], stdin_text="1.0\nhello\n2.0\n")
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("error", result.stderr)
        self.assertIn("line 2", result.stderr)

    def test_spectrum_comments_and_blank_lines_ignored(self):
        text = "# comment\n\n1.0\n\n2.0\n# another\n3.0\n"
        result = run_cli(["spectrum", "-", "--sample-rate", "3"],
                         stdin_text=text)
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn("samples: 3", result.stdout)

    def test_spectrum_missing_file_fails(self):
        result = run_cli(["spectrum", "/nonexistent/samples.txt"])
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("error", result.stderr)

    def test_spectrum_window_none(self):
        # sr == n makes 50 Hz an exact bin, so the peak lands on 50.000.
        gen = run_cli(["generate", "--kind", "sine", "--freq", "50",
                       "--sample-rate", "1024", "--samples", "1024"])
        spec = run_cli(["spectrum", "-", "--sample-rate", "1024",
                        "--window", "none", "--top", "1"],
                       stdin_text=gen.stdout)
        self.assertEqual(spec.returncode, 0, spec.stderr)
        self.assertIn("50.000", spec.stdout)


class TestPeaksCli(unittest.TestCase):
    def test_peaks_two_tones(self):
        # sr == n makes 50 and 125 Hz exact bins.
        gen = run_cli(["generate", "--kind", "sum", "--freqs", "50,125",
                       "--sample-rate", "1024", "--samples", "1024"])
        peaks = run_cli(["peaks", "-", "--sample-rate", "1024"],
                        stdin_text=gen.stdout)
        self.assertEqual(peaks.returncode, 0, peaks.stderr)
        self.assertIn("50.000", peaks.stdout)
        self.assertIn("125.000", peaks.stdout)

    def test_peaks_threshold_hides_weak_tone(self):
        gen = run_cli(["generate", "--kind", "sum", "--freqs", "50,125",
                       "--amplitudes", "1,0.01", "--sample-rate", "1024",
                       "--samples", "1024"])
        peaks = run_cli(["peaks", "-", "--sample-rate", "1024",
                         "--threshold", "-20"], stdin_text=gen.stdout)
        self.assertEqual(peaks.returncode, 0, peaks.stderr)
        self.assertIn("50.000", peaks.stdout)
        self.assertNotIn("125.000", peaks.stdout)

    def test_peaks_silence_reports_none(self):
        result = run_cli(["peaks", "-"], stdin_text="0.0\n" * 64)
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn("no peaks", result.stdout)


class TestPlotCli(unittest.TestCase):
    def test_plot_shows_bars(self):
        gen = run_cli(["generate", "--kind", "sine", "--freq", "50",
                       "--sample-rate", "1000", "--samples", "1024"])
        plot = run_cli(["plot", "-", "--sample-rate", "1000", "--width", "20"],
                       stdin_text=gen.stdout)
        self.assertEqual(plot.returncode, 0, plot.stderr)
        self.assertIn("#", plot.stdout)
        self.assertIn("Hz |", plot.stdout)

    def test_plot_empty_input_fails(self):
        result = run_cli(["plot", "-"], stdin_text="")
        self.assertNotEqual(result.returncode, 0)


class TestEndToEnd(unittest.TestCase):
    def test_generate_spectrum_pipeline(self):
        """generate -> spectrum detects the generated tone (the README demo)."""
        gen = run_cli(["generate", "--kind", "sine", "--freq", "50",
                       "--sample-rate", "1000", "--samples", "1000"])
        self.assertEqual(gen.returncode, 0, gen.stderr)
        spec = run_cli(["spectrum", "-", "--sample-rate", "1000", "--top", "3"],
                       stdin_text=gen.stdout)
        self.assertEqual(spec.returncode, 0, spec.stderr)
        lines = spec.stdout.splitlines()
        peak_lines = [ln for ln in lines if ln.strip().startswith("50.000")]
        self.assertEqual(len(peak_lines), 1)
        parts = peak_lines[0].split()
        self.assertAlmostEqual(float(parts[0]), 50.0, places=2)
        self.assertAlmostEqual(float(parts[2]), 0.0, places=1)

    def test_module_entry_point(self):
        result = subprocess.run(
            [sys.executable, "-m", "fft_lab", "--help"],
            capture_output=True, text=True, cwd=PROJECT_DIR,
        )
        self.assertEqual(result.returncode, 0)
        self.assertIn("spectrum", result.stdout)


if __name__ == "__main__":
    unittest.main()
