# Fourier Epicycles & From-Scratch FFT Signal Studio

A desktop signal-processing studio and from-scratch mathematical framework implementing the Cooley-Tukey Fast Fourier Transform (FFT), Inverse FFT, Fourier epicycle contour drawing, audio denoising, FFT-based source separation (Cocktail Party Problem), FFT image compression, and 2D FFT convolution.

## Architecture (3-Tier Layered Design)

The project strictly enforces a 3-tier layered architecture under `src/fft_project/`:

- **Layer 1 (`src/fft_project/core/`)**: From-scratch mathematical primitives and FFT algorithms with zero UI dependencies.
- **Layer 2 (`src/fft_project/services/`)**: Application services, orchestration, and input validation with zero UI dependencies.
- **Layer 3 (`src/fft_project/ui/`)**: Thin PySide6 (Qt6) desktop user interface delegating all domain logic to Layer 2.

## Prerequisites

- Python **3.10+** (developed and verified with Python 3.14)
- `pip` and `venv` (included with standard Python distributions)

## Setup & Installation

Clone the repository and create an isolated virtual environment inside the project root:

```bash
git clone <repository-url>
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

## Running the Application

With the virtual environment activated, launch the desktop GUI using the installed entry point:

```bash
fft-project
```

Alternatively, run the module directly:

```bash
python -m fft_project.ui.main_window
```

## Running Tests & Code Coverage

Unit and integration tests are executed with `pytest` and `pytest-cov`. Coverage is enforced at **>= 99%** (line and branch coverage) across Layer 1 (`src/fft_project/core`) and Layer 2 (`src/fft_project/services`):

```bash
pytest --cov=src/fft_project/core --cov=src/fft_project/services --cov-branch --cov-report=term-missing --cov-report=html:docs/coverage
```

After running the command, open `docs/coverage/index.html` in any web browser to inspect the detailed HTML coverage report.

## Generating API Documentation

HTML API documentation for Layer 1 and Layer 2 is generated with `pdoc`:

```bash
pdoc fft_project.core fft_project.services -o docs/api
```

Open `docs/api/index.html` in a browser to explore the generated module and symbol documentation.
