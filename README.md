# Fourier Epicycles & From-Scratch FFT Signal Studio

A desktop signal-processing studio and from-scratch mathematical framework implementing the $O(N \log N)$ Cooley-Tukey Fast Fourier Transform (FFT), Inverse FFT, 2D row-column FFT/IFFT, Hann-windowed STFT/ISTFT, polynomial multiplication benchmarking, Fourier epicycle contour drawing + 1D Heat Equation visualization, STFT audio denoising, Cocktail Party source separation, FFT image compression, and 2D FFT convolution.

> Built strictly from scratch on top of a custom `ComplexNumber` value type — **zero** usage of `numpy.fft` or `scipy.fft`.

---

## Features & Studio Tabs

1. **Tab 1 — Epicycles & 1D Heat Equation (`src/fft_project/ui/tabs/epicycle_tab.py`)**
   - Freehand mouse contour drawing, preset shapes (`Star`, `Heart`, `Square`), and black-on-white image contour extraction (Moore-neighbor tracing + arc-length resampling).
   - Interactive harmonic count slider ($n = 1 \dots 300$, plus quick presets $n = 10, 50, 250$) and live animated rotating vectors $c_n e^{2\pi i n t}$.
   - Interactive 1D Fourier Heat Equation solver ($\partial u / \partial t = \alpha \, \partial^2 u / \partial x^2$) showing diffusion smoothing and exponential high-frequency mode decay.
2. **Tab 2 — Fast Polynomial Multiplication Benchmark (`src/fft_project/ui/tabs/polynomial_tab.py`)**
   - Compares schoolbook $O(N^2)$ multiplication against zero-padded Cooley-Tukey FFT $O(N \log N)$ multiplication with numerical error verification and live scaling curves.
3. **Tab 3 — STFT Audio Denoiser (`src/fft_project/ui/tabs/denoiser_tab.py`)**
   - Built-in noisy harmonic demo + 8/16/32-bit PCM WAV upload, Wiener noise-floor gating and spectral subtraction, noise-threshold slider, waveform/spectrum overlays, Qt audio playback, and WAV export.
4. **Tab 4 — Cocktail Party Source Separator (`src/fft_project/ui/tabs/cocktail_tab.py`)**
   - Stereo DUET inter-channel pan clustering and mono STFT-NMF source separation with built-in two-speaker cocktail demo, WAV upload, spectrogram heatmaps, isolated track playback, and WAV export.
5. **Tab 5 — FFT Image Compression (`src/fft_project/ui/tabs/compression_tab.py`)**
   - Built-in test images + PNG/JPG/BMP loader, keep-% coefficient slider ($1\% \dots 100\%$), side-by-side Original / centered log-magnitude spectrum / IFFT2D reconstructed views, and MSE / PSNR readouts.
6. **Tab 6 — 2D FFT Convolution Lab (`src/fft_project/ui/tabs/convolution_tab.py`)**
   - Built-in presets (`gaussian`, `gaussian_5x5`, `box`, `sharpen`, `sobel`, `sobel_y`) and editable custom odd-sized kernel matrix, comparing direct spatial vs. 2D FFT outputs, operation counts, timings, and the $O(N^2 \log N)$ Convolution Theorem explanation.

---

## Architecture (3-Tier Layered Design)

The project strictly enforces a 3-tier layered architecture under `src/fft_project/`:

- **Layer 1 (`src/fft_project/core/`)** — Pure from-scratch mathematical primitives and transforms (zero UI dependencies):
  - `constants.py`, `complex_number.py`, `dft.py`, `fft.py`, `polynomial.py`, `fft2d.py`, `stft.py`, `contour.py`
- **Layer 2 (`src/fft_project/services/`)** — Domain services, orchestration, I/O, and centralized input validation (zero UI dependencies):
  - `app_metadata.py`, `validation.py`, `epicycle_service.py`, `audio_denoiser.py`, `audio_io.py`, `cocktail_party.py`, `image_compressor.py`, `conv2d_service.py`
- **Layer 3 (`src/fft_project/ui/`)** — Thin PySide6 (Qt6) desktop interface delegating all domain logic and validation to Layer 2, with a shared non-crashing inline validation error banner:
  - `main_window.py`, `audio_player.py`, `image_widgets.py`, and `tabs/`

---

## Prerequisites

- **Python 3.10+** (developed and verified with Python 3.14)
- `pip` and `venv` (included with standard Python distributions)

---

## Setup & Installation

Clone the repository and create an isolated virtual environment inside the project root:

```bash
git clone https://github.com/andreiholerga/fft_project.git
cd fft_project
python3 -m venv .venv
```

Activate the virtual environment:

- **macOS / Linux (`bash` / `zsh`)**:
  ```bash
  source .venv/bin/activate
  ```
- **Windows (PowerShell)**:
  ```powershell
  .venv\Scripts\Activate.ps1
  ```
- **Windows (Command Prompt)**:
  ```cmd
  .venv\Scripts\activate.bat
  ```

Install the package in editable mode together with development tools (`pytest`, `pytest-cov`, `pdoc`):

```bash
pip install -e ".[dev]"
```

---

## Running the Application

With the virtual environment activated, launch the desktop GUI using the installed entry point:

```bash
fft-project
```

Alternatively, run the module directly:

```bash
python -m fft_project.ui.main_window
```

For headless / CI environments without a display server:

```bash
QT_QPA_PLATFORM=offscreen python -m fft_project.ui.main_window
```

---

## Running Tests & Code Coverage

Unit, integration, and headless Qt UI smoke tests are executed with `pytest` and `pytest-cov`. Coverage is enforced at **>= 99%** (statement and branch coverage) across Layer 1 (`src/fft_project/core`) and Layer 2 (`src/fft_project/services`):

```bash
QT_QPA_PLATFORM=offscreen pytest --cov=src/fft_project/core --cov=src/fft_project/services --cov-branch --cov-report=term-missing --cov-report=html:docs/coverage
```

Open [`docs/coverage/index.html`](docs/coverage/index.html) in any web browser to inspect the generated HTML statement and branch coverage report.

---

## Generating API Documentation

HTML API documentation for Layer 1 and Layer 2 is generated with `pdoc`:

```bash
pdoc fft_project.core fft_project.services -o docs/api
```

Open [`docs/api/index.html`](docs/api/index.html) in a browser to explore all documented modules, classes, and functions.

---

## Additional Documentation

- **Step-by-Step User Manual (with screenshots):** [`docs/USER_MANUAL.md`](docs/USER_MANUAL.md)
- **2D FFT Convolution Speedup Analysis:** [`docs/FFT_CONVOLUTION_SPEEDUP.md`](docs/FFT_CONVOLUTION_SPEEDUP.md)
- **API Reference (HTML):** [`docs/api/index.html`](docs/api/index.html)
- **Coverage Report (HTML):** [`docs/coverage/index.html`](docs/coverage/index.html)
