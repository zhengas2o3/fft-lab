# fft-lab

[![Python](https://img.shields.io/badge/python-%3E%3D3.9-blue.svg)](https://www.python.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)
[![Dependencies](https://img.shields.io/badge/dependencies-zero-brightgreen.svg)](pyproject.toml)

An FFT / signal-analysis CLI for the terminal. Generate a test signal,
compute its spectrum, find the dominant frequencies, and plot the
spectrum as ASCII art — with zero third-party dependencies and only the
Python standard library.

The FFT is implemented from scratch (iterative radix-2 Cooley–Tukey),
with an inverse FFT and a naive DFT fallback for non-power-of-2
lengths, so the code is readable and verifiable rather than a wrapper
around a library.

## Features

- **FFT from scratch** — iterative radix-2 FFT (O(n log n)) for
  power-of-2 lengths, naive DFT fallback (O(n^2)) otherwise; inverse
  FFT included. Verified against the naive DFT in the test suite.
- **Spectrum analysis** — `spectrum` reads one sample per line (file or
  stdin), applies a window (none / hann / hamming / blackman), and
  reports frequency bins with magnitude and power in dB, plus the
  top-N peaks refined by parabolic interpolation.
- **Peak detection** — `peaks` lists dominant frequencies above a dB
  threshold, strongest first.
- **Test-signal generation** — `generate` synthesizes sine waves, sums
  of sines, linear chirps, Gaussian white noise (seeded, reproducible),
  and square waves.
- **ASCII spectrum plots** — `plot` draws frequency vs. magnitude bars
  for the terminal.
- **Machine-readable output** — `spectrum --json` emits the full bin
  table and peaks as JSON.
- **Script-friendly errors** — empty input and non-numeric lines are
  reported with the offending line number and exit code 1.

## Installation

Requires Python 3.9 or later. No third-party dependencies.

```bash
pip install .
```

Or install from source in editable mode for development:

```bash
git clone https://github.com/zhengas2o3/fft-lab.git
cd fft-lab
pip install -e .
```

## Quickstart

Generate a 50 Hz sine (1000 samples at 1000 Hz) and find its spectrum
peak:

```console
$ fft-lab generate --kind sine --freq 50 --sample-rate 1000 --samples 1000 | fft-lab spectrum - --sample-rate 1000 --top 3
samples: 1000  sample_rate: 1000 Hz  window: hann  bin_width: 1 Hz
top 3 peaks:
freq(Hz)  magnitude  dB
    50.000   249.7499766     0.00
```

The bundled two-tone example (`examples/two_tones.txt`, 50 Hz + 120 Hz)
has two peaks; note the refined frequencies land within 0.03 Hz of the
true tones:

```console
$ fft-lab peaks examples/two_tones.txt --sample-rate 1000
freq(Hz)  magnitude  dB
   120.028   253.3883243     0.00
    49.957   249.2328519    -0.14
```

An ASCII plot of the same signal:

```console
$ fft-lab plot examples/two_tones.txt --sample-rate 1000 --width 12
samples: 1024  sample_rate: 1000 Hz  window: hann
     20.51 Hz | 0.05988418028
     62.50 Hz |########################################################### 249.2328519
    104.49 Hz |############################################################ 253.3883243
    146.48 Hz | 0.1282693291
    [...]
```

With `--json` the spectrum is machine-readable:

```console
$ fft-lab generate --kind sine --freq 50 --sample-rate 1000 --samples 1000 | fft-lab spectrum - --sample-rate 1000 --top 1 --json | python3 -c "import json,sys; d=json.load(sys.stdin); print(d['peaks'])"
[{'freq': 49.99999999808742, 'magnitude': 249.7499765792796, 'db': 0.0}]
```

Bad input fails loudly instead of silently producing a wrong spectrum:

```console
$ printf '1.0\nhello\n' | fft-lab spectrum -
fft-lab: error: line 2: not a number: 'hello'
$ echo $?
1
```

## Usage

```
fft-lab spectrum FILE [--sample-rate SR] [--top N] [--window W] [--json] [--bins]
fft-lab peaks FILE [--sample-rate SR] [--threshold DB] [--top N] [--window W]
fft-lab generate --kind KIND [...] [--output FILE]
fft-lab plot FILE [--sample-rate SR] [--window W] [--width N]
```

`FILE` is a file with one sample per line, or `-` for stdin. Lines
starting with `#` and blank lines are ignored.

### `spectrum`

Computes the magnitude spectrum of the input. `dB` is relative to the
strongest bin (0 dB at the peak, `-inf` for a silent bin). By default
only the top peaks are printed; `--bins` also prints every frequency
bin, and `--json` prints the full bin table and peaks as JSON.

### `peaks`

Lists local magnitude maxima at or above `--threshold` dB (default
-60), strongest first, up to `--top` entries (default 10). Frequencies
are refined by parabolic interpolation between neighbouring bins.

### `generate`

Synthesizes a test signal, one sample per line, to stdout or
`--output`:

| `--kind` | Options | Description |
| --- | --- | --- |
| `sine` | `--freq`, `--amplitude`, `--phase` | `amplitude * sin(2*pi*freq*t + phase)` |
| `sum` | `--freqs`, `--amplitudes`, `--phase` | Sum of sines, e.g. `--freqs 50,120` |
| `chirp` | `--f0`, `--f1`, `--amplitude` | Linear sweep from `f0` to `f1` Hz |
| `noise` | `--seed`, `--amplitude` | Gaussian white noise; `--seed` reproduces it |
| `square` | `--freq`, `--amplitude` | Square wave alternating ±amplitude |

### `plot`

Draws an ASCII bar chart of the spectrum: one row per frequency
column (`--width` columns, default 60), bar length proportional to
magnitude.

## Windows

| Window | Main-lobe width | Peak sidelobe | Best for |
| --- | --- | --- | --- |
| `none` | Narrowest | −13 dB | Exact-bin tones, no leakage concerns |
| `hann` (default) | 2× | −31 dB | General-purpose spectra |
| `hamming` | 2× | −43 dB | Resolving nearby tones |
| `blackman` | 3× | −58 dB | Weak tones next to strong ones |

## Library usage

The library is usable without the CLI:

```python
from fft_lab import fft, ifft, spectrum, find_peaks, sine, sum_of_sines

samples = sum_of_sines([50.0, 120.0], sample_rate=1000.0, n=1024)
peaks = find_peaks(spectrum(samples, 1000.0), top=2)
assert [round(p.freq) for p in sorted(peaks, key=lambda p: p.freq)] == [50, 120]

# FFT round-trips through the inverse transform.
x = sine(50.0, 1000.0, 1024)
recovered = ifft(fft(x))
assert all(abs(a - b) < 1e-9 for a, b in zip(recovered, x))
```

## Performance notes

- Power-of-2 lengths use the iterative radix-2 FFT, O(n log n).
- Any other length falls back to the naive DFT, O(n^2) — a 1000-sample
  signal still takes well under a second, but a 100,000-sample
  non-power-of-2 input will be slow. Pad to a power of 2 (or use a
  power-of-2 `--samples` in `generate`) when speed matters.
- `fft` accepts real or complex input; the spectrum commands work on
  real-valued samples only.

## Project Structure

```
fft-lab/
├── fft_lab/
│   ├── __init__.py      # Public API: fft, ifft, dft, spectrum, find_peaks, generators
│   ├── __main__.py      # Enables `python -m fft_lab`
│   ├── cli.py           # argparse CLI (spectrum / peaks / generate / plot)
│   ├── fft.py           # FFT/DFT, windows, spectrum, parabolic interpolation
│   └── signal.py        # Test-signal generators and peak detection
├── tests/
│   ├── test_fft.py      # FFT vs DFT, IFFT round-trip, Parseval, windows, peaks
│   ├── test_signal.py   # Generator properties and spectra
│   └── test_cli.py      # End-to-end CLI tests via `python -m fft_lab`
├── examples/
│   └── two_tones.txt    # 50 Hz + 120 Hz sum, 1024 samples at 1000 Hz
├── LICENSE
├── pyproject.toml
└── README.md
```

## Development

```bash
python3 -m unittest discover -s tests -v
```

## Roadmap

- [ ] Zero-padding option for finer frequency interpolation (`--zeropad`)
- [ ] Spectrogram mode: spectra over sliding windows for chirps and
      other non-stationary signals
- [ ] WAV file input/output (still standard library only, via `wave`)
- [ ] Spectral features: centroid, bandwidth, flatness, rolloff
- [ ] Cepstrum and autocorrelation for pitch estimation

## License

MIT — see [LICENSE](LICENSE).
