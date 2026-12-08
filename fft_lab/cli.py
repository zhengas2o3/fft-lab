"""Command-line interface for fft-lab.

Usage::

    fft-lab spectrum FILE [--sample-rate SR] [--top N] [--window W]
                          [--json] [--bins]
    fft-lab peaks FILE [--sample-rate SR] [--threshold DB] [--top N]
                       [--window W]
    fft-lab generate --kind KIND [...] [--output FILE]
    fft-lab plot FILE [--sample-rate SR] [--window W] [--width N]

``FILE`` is a file with one sample per line, or ``-`` for stdin.
Lines starting with ``#`` and blank lines are ignored.

Exit codes: 0 on success, 1 on bad input (empty input, non-numeric
lines, invalid options) or when a file cannot be read.
"""

from __future__ import annotations

import argparse
import json
import math
import sys

from .fft import spectrum
from .signal import chirp, find_peaks, sine, square_wave, sum_of_sines, white_noise

_PROG = "fft-lab"
_WINDOWS = ("none", "hann", "hamming", "blackman")
_KINDS = ("sine", "sum", "chirp", "noise", "square")


def _fmt_num(value: float) -> str:
    return f"{value:.10g}"


def _read_samples(path: str) -> list[float]:
    """Read one float per line from ``path`` (``-`` means stdin).

    Raises ``ValueError`` with a helpful message on empty input or a
    non-numeric line; raises ``OSError`` when the file cannot be read.
    """
    if path == "-":
        text = sys.stdin.read()
    else:
        with open(path, encoding="utf-8") as handle:
            text = handle.read()
    samples: list[float] = []
    for lineno, line in enumerate(text.splitlines(), start=1):
        stripped = line.strip()
        if not stripped or stripped.startswith("#"):
            continue
        try:
            samples.append(float(stripped))
        except ValueError:
            raise ValueError(
                f"line {lineno}: not a number: {stripped!r}"
            ) from None
    if not samples:
        raise ValueError("no samples: input is empty")
    return samples


def _load_samples(path: str) -> list[float] | None:
    try:
        return _read_samples(path)
    except OSError as exc:
        print(f"{_PROG}: error: cannot read {path}: {exc}", file=sys.stderr)
        return None
    except ValueError as exc:
        print(f"{_PROG}: error: {exc}", file=sys.stderr)
        return None


def _bin_to_json(bin_) -> dict:
    return {
        "freq": bin_.freq,
        "magnitude": bin_.magnitude,
        "db": None if math.isinf(bin_.db) else bin_.db,
    }


def _peak_to_json(peak) -> dict:
    return {
        "freq": peak.freq,
        "magnitude": peak.magnitude,
        "db": None if math.isinf(peak.db) else peak.db,
    }


def _cmd_spectrum(args: argparse.Namespace) -> int:
    samples = _load_samples(args.file)
    if samples is None:
        return 1
    try:
        bins = spectrum(samples, args.sample_rate, args.window)
    except ValueError as exc:
        print(f"{_PROG}: error: {exc}", file=sys.stderr)
        return 1
    peaks = find_peaks(bins, threshold_db=-120.0, top=args.top)
    n = len(samples)
    bin_width = args.sample_rate / n
    if args.json:
        print(
            json.dumps(
                {
                    "samples": n,
                    "sample_rate": args.sample_rate,
                    "window": args.window,
                    "bin_width": bin_width,
                    "bins": [_bin_to_json(b) for b in bins],
                    "peaks": [_peak_to_json(p) for p in peaks],
                },
                indent=2,
            )
        )
        return 0
    print(
        f"samples: {n}  sample_rate: {_fmt_num(args.sample_rate)} Hz"
        f"  window: {args.window}  bin_width: {_fmt_num(bin_width)} Hz"
    )
    if args.bins:
        print("freq(Hz)  magnitude  dB")
        for b in bins:
            db = "-inf" if math.isinf(b.db) else f"{b.db:.2f}"
            print(f"{b.freq:10.3f}  {_fmt_num(b.magnitude):>12}  {db:>7}")
    print(f"top {args.top} peaks:")
    print("freq(Hz)  magnitude  dB")
    for p in peaks:
        db = "-inf" if math.isinf(p.db) else f"{p.db:.2f}"
        print(f"{p.freq:10.3f}  {_fmt_num(p.magnitude):>12}  {db:>7}")
    if not peaks:
        print("(none)")
    return 0


def _cmd_peaks(args: argparse.Namespace) -> int:
    samples = _load_samples(args.file)
    if samples is None:
        return 1
    try:
        bins = spectrum(samples, args.sample_rate, args.window)
    except ValueError as exc:
        print(f"{_PROG}: error: {exc}", file=sys.stderr)
        return 1
    peaks = find_peaks(bins, threshold_db=args.threshold, top=args.top)
    if not peaks:
        print(f"no peaks above {args.threshold} dB")
        return 0
    print("freq(Hz)  magnitude  dB")
    for p in peaks:
        db = "-inf" if math.isinf(p.db) else f"{p.db:.2f}"
        print(f"{p.freq:10.3f}  {_fmt_num(p.magnitude):>12}  {db:>7}")
    return 0


def _parse_float_list(text: str, name: str) -> list[float] | None:
    try:
        return [float(part) for part in text.split(",") if part.strip()]
    except ValueError:
        print(f"{_PROG}: error: --{name} must be a comma-separated list of numbers",
              file=sys.stderr)
        return None


def _cmd_generate(args: argparse.Namespace) -> int:
    if args.samples < 1:
        print(f"{_PROG}: error: --samples must be at least 1", file=sys.stderr)
        return 1
    if args.sample_rate <= 0:
        print(f"{_PROG}: error: --sample-rate must be positive", file=sys.stderr)
        return 1
    if args.kind == "sine":
        data = sine(args.freq, args.sample_rate, args.samples,
                    amplitude=args.amplitude, phase=args.phase)
    elif args.kind == "sum":
        freqs = _parse_float_list(args.freqs, "freqs")
        if freqs is None:
            return 1
        if not freqs:
            print(f"{_PROG}: error: --freqs must list at least one frequency",
                  file=sys.stderr)
            return 1
        amps = None
        if args.amplitudes is not None:
            amps = _parse_float_list(args.amplitudes, "amplitudes")
            if amps is None:
                return 1
        try:
            data = sum_of_sines(freqs, args.sample_rate, args.samples,
                                amplitudes=amps, phase=args.phase)
        except ValueError as exc:
            print(f"{_PROG}: error: {exc}", file=sys.stderr)
            return 1
    elif args.kind == "chirp":
        data = chirp(args.f0, args.f1, args.sample_rate, args.samples,
                     amplitude=args.amplitude)
    elif args.kind == "noise":
        data = white_noise(args.samples, seed=args.seed,
                           amplitude=args.amplitude)
    elif args.kind == "square":
        data = square_wave(args.freq, args.sample_rate, args.samples,
                           amplitude=args.amplitude)
    else:  # pragma: no cover - argparse restricts --kind
        print(f"{_PROG}: error: unknown kind {args.kind!r}", file=sys.stderr)
        return 1
    text = "\n".join(repr(v) for v in data) + "\n"
    if args.output:
        try:
            with open(args.output, "w", encoding="utf-8") as handle:
                handle.write(text)
        except OSError as exc:
            print(f"{_PROG}: error: cannot write {args.output}: {exc}",
                  file=sys.stderr)
            return 1
    else:
        sys.stdout.write(text)
    return 0


def _cmd_plot(args: argparse.Namespace) -> int:
    samples = _load_samples(args.file)
    if samples is None:
        return 1
    try:
        bins = spectrum(samples, args.sample_rate, args.window)
    except ValueError as exc:
        print(f"{_PROG}: error: {exc}", file=sys.stderr)
        return 1
    if args.width < 1:
        print(f"{_PROG}: error: --width must be at least 1", file=sys.stderr)
        return 1
    max_mag = max(b.magnitude for b in bins) or 1.0
    # Group bins into `width` columns; each column shows its max magnitude.
    columns = max(1, args.width)
    per_col = max(1, math.ceil(len(bins) / columns))
    bar_width = 60
    print(
        f"samples: {len(samples)}  sample_rate: {_fmt_num(args.sample_rate)} Hz"
        f"  window: {args.window}"
    )
    for start in range(0, len(bins), per_col):
        group = bins[start:start + per_col]
        freq = sum(b.freq for b in group) / len(group)
        mag = max(b.magnitude for b in group)
        bar_len = int(round(mag / max_mag * bar_width))
        print(f"{freq:10.2f} Hz |{'#' * bar_len} {_fmt_num(mag)}")
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog=_PROG,
        description=(
            "FFT / signal-analysis CLI: spectrum, peaks, test-signal "
            "generation and ASCII spectrum plots — pure Python, no "
            "third-party dependencies."
        ),
    )
    subparsers = parser.add_subparsers(dest="command", required=True)

    spec_parser = subparsers.add_parser(
        "spectrum", help="Print the spectrum of one-sample-per-line input"
    )
    spec_parser.add_argument("file", help="Sample file, or '-' for stdin")
    spec_parser.add_argument("--sample-rate", type=float, default=1000.0,
                             help="Sample rate in Hz (default: 1000)")
    spec_parser.add_argument("--top", type=int, default=5,
                             help="Number of peaks to report (default: 5)")
    spec_parser.add_argument("--window", choices=_WINDOWS, default="hann",
                             help="Window function (default: hann)")
    spec_parser.add_argument("--json", action="store_true",
                             help="Print the full spectrum as JSON")
    spec_parser.add_argument("--bins", action="store_true",
                             help="Also print every frequency bin")
    spec_parser.set_defaults(func=_cmd_spectrum)

    peaks_parser = subparsers.add_parser(
        "peaks", help="List dominant frequencies above a threshold"
    )
    peaks_parser.add_argument("file", help="Sample file, or '-' for stdin")
    peaks_parser.add_argument("--sample-rate", type=float, default=1000.0,
                              help="Sample rate in Hz (default: 1000)")
    peaks_parser.add_argument("--threshold", type=float, default=-60.0,
                              help="Minimum peak level in dB (default: -60)")
    peaks_parser.add_argument("--top", type=int, default=10,
                              help="Maximum peaks to list (default: 10)")
    peaks_parser.add_argument("--window", choices=_WINDOWS, default="hann",
                              help="Window function (default: hann)")
    peaks_parser.set_defaults(func=_cmd_peaks)

    gen_parser = subparsers.add_parser(
        "generate", help="Synthesize a test signal, one sample per line"
    )
    gen_parser.add_argument("--kind", choices=_KINDS, default="sine",
                            help="Signal kind (default: sine)")
    gen_parser.add_argument("--freq", type=float, default=50.0,
                            help="Frequency in Hz for sine/square (default: 50)")
    gen_parser.add_argument("--freqs", default="50,120",
                            help="Comma-separated frequencies for --kind sum "
                                 "(default: 50,120)")
    gen_parser.add_argument("--amplitudes", default=None,
                            help="Comma-separated amplitudes for --kind sum")
    gen_parser.add_argument("--f0", type=float, default=20.0,
                            help="Start frequency in Hz for chirp (default: 20)")
    gen_parser.add_argument("--f1", type=float, default=200.0,
                            help="End frequency in Hz for chirp (default: 200)")
    gen_parser.add_argument("--amplitude", type=float, default=1.0,
                            help="Amplitude (default: 1)")
    gen_parser.add_argument("--phase", type=float, default=0.0,
                            help="Phase in radians for sine/sum (default: 0)")
    gen_parser.add_argument("--seed", type=int, default=None,
                            help="Random seed for noise (default: random)")
    gen_parser.add_argument("--samples", type=int, default=1024,
                            help="Number of samples (default: 1024)")
    gen_parser.add_argument("--sample-rate", type=float, default=1000.0,
                            help="Sample rate in Hz (default: 1000)")
    gen_parser.add_argument("--output", default=None,
                            help="Write samples to FILE instead of stdout")
    gen_parser.set_defaults(func=_cmd_generate)

    plot_parser = subparsers.add_parser(
        "plot", help="ASCII spectrum plot for the terminal"
    )
    plot_parser.add_argument("file", help="Sample file, or '-' for stdin")
    plot_parser.add_argument("--sample-rate", type=float, default=1000.0,
                             help="Sample rate in Hz (default: 1000)")
    plot_parser.add_argument("--window", choices=_WINDOWS, default="hann",
                             help="Window function (default: hann)")
    plot_parser.add_argument("--width", type=int, default=60,
                             help="Number of frequency columns (default: 60)")
    plot_parser.set_defaults(func=_cmd_plot)

    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        return args.func(args)
    except BrokenPipeError:
        # Downstream closed the pipe early (e.g. `... | head`): exit
        # quietly instead of printing a traceback.
        try:
            sys.stdout.close()
        except BrokenPipeError:
            pass
        return 0
