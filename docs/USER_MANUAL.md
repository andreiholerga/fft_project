# Fourier Epicycles & From-Scratch FFT Signal Studio — User Manual

Welcome to **Fourier Epicycles & FFT Signal Studio**, a desktop application built with a strict 3-tier Python architecture (`core/` → `services/` → `ui/`) where all Discrete Fourier Transforms, Cooley-Tukey FFT/IFFT, 2D FFT/IFFT, and Hann-windowed STFT/ISTFT run from scratch without `numpy.fft` or `scipy.fft`.

---

## Launching the Application

From the project root with your virtual environment activated:

```bash
source .venv/bin/activate
fft-project
```

Alternatively:

```bash
python -m fft_project.ui.main_window
```

All six modules are organized into top-level tabs, with a shared status bar at the bottom and a non-crashing inline **Validation Error Banner** at the top whenever an input is out of range or malformed.

---

## Tab 1 — Epicycles & 1D Heat Equation

![Tab 1: Fourier Epicycles & 1D Heat Equation](screenshots/tab1_epicycles.png)

### Drawing with Rotating Vectors (Fourier Series)
1. **Use a Built-in Preset:** Select **Star**, **Heart**, or **Square** from the **Preset** dropdown to immediately compute and animate its Fourier epicycles $c_n e^{2\pi i n t}$.
2. **Draw Freehand:** Click and drag with the left mouse button anywhere inside the left canvas to sketch a continuous closed contour. Releasing the mouse button decomposes your stroke into rotating vectors automatically.
3. **Load a Black-on-White Image:**
   - Click **Load Black/White Image...** and choose a `.png`, `.jpg`, or `.bmp` image containing dark foreground shapes on a light background.
   - Adjust the **B/W Threshold** slider (`10..245`, default `128`) if needed to tune foreground extraction via Moore-neighbor contour tracing.
4. **Control Harmonic Count (`n = 1 .. 300`):**
   - Drag the **Harmonics** slider, enter a value in the spinbox, or click the quick buttons **`n=10`**, **`n=50`**, or **`n=250`** to see how adding higher-frequency circles sharpens corners and fine details.
5. **Playback & Visual Toggles:** Use **Play/Pause**, **Reset Trace**, **Speed**, **Show Circles**, and **Show Target** to inspect individual rotating vectors.

### 1D Fourier Heat Equation Demo (Right Panel)
1. Drag **Diffusion Time $t$** (`0.000 .. 0.200`) to watch the initial piecewise-step rod temperature $u(x, 0)$ (dashed gray) smooth into $u(x, t)$ (orange).
2. Adjust **Diffusivity $\alpha$** (`0.001 .. 0.050`) and observe the lower bar chart: higher-frequency spatial modes decay exponentially faster via $e^{-4\pi^2 k^2 \alpha t}$.

---

## Tab 2 — Fast Polynomial Multiplication Benchmark

![Tab 2: Fast Polynomial Multiplication Benchmark](screenshots/tab2_polynomial.png)

1. **Verify Exact Algebraic Agreement:**
   - Enter comma- or space-separated coefficients in ascending power order ($c_0 + c_1 x + c_2 x^2 + \dots$) into **P(x) coeffs** and **Q(x) coeffs**.
   - Click **Multiply Polynomials** to compute both schoolbook $O(N^2)$ and zero-padded Cooley-Tukey FFT $O(N \log N)$ products and inspect **Max |Naive - FFT|** (typically $\sim 10^{-15}$).
2. **Run Scaling Benchmark:**
   - Choose a maximum coefficient length (**256**, **512**, or **1024**) and click **Run Scaling Benchmark**.
   - Inspect the live runtime scaling chart on the left and the exact timings and numerical errors per $N$ in the table on the right.

---

## Tab 3 — STFT Audio Denoiser

![Tab 3: STFT Audio Denoiser](screenshots/tab3_denoiser.png)

1. **Load Audio:**
   - Click **Load Built-in Noisy Demo** to synthesize a 5 dB SNR noisy harmonic chord (`8000 Hz`), or click **Upload WAV...** to load any 8-, 16-, or 32-bit PCM `.wav` file.
2. **Tune Spectral Denoising:**
   - Adjust the **Noise Threshold** slider (`0.00x .. 4.00x`, default `1.80x`).
   - Switch **Method** between **`wiener`** (smooth Wiener noise-floor gating) and **`spectral_subtraction`**, and choose **STFT Window** (`128`, `256`, or `512`).
3. **Inspect Plots & Metrics:**
   - The top waveform plot overlays noisy input (gray) against denoised output (blue).
   - The bottom STFT magnitude spectrum compares the noisy spectrum (gray), denoised spectrum (green), and estimated noise floor (red dashed).
   - When using the built-in demo, the metrics banner reports real SNR improvement (e.g., `5.0 dB -> 14.7 dB (+9.7 dB)`).
4. **Playback & Export:** Click **Play Noisy**, **Play Denoised**, or **Stop** for Qt audio playback, or **Export Denoised WAV...** to save a 16-bit PCM `.wav` file.

---

## Tab 4 — Cocktail Party Source Separator

![Tab 4: Cocktail Party Source Separator](screenshots/tab4_cocktail_party.png)

1. **Load a Mixture:**
   - Click **Load Built-in Cocktail Demo** to load a two-speaker stereo mixture (`8000 Hz`) with distinct spatial panning and mild ambient noise, or click **Upload WAV (Mono/Stereo)...** to load your own recording.
2. **Choose Mode & Source Count:**
   - Set **Sources** (`2 .. 4`) and **Mode** (`Auto (Stereo DUET / Mono NMF)` or `Force NMF Mono`).
   - Click **Separate Sources** to run DUET inter-channel level-difference clustering on stereo mixtures or STFT Non-Negative Matrix Factorization (NMF) on mono mixtures.
3. **Inspect Spectrograms & Isolate Tracks:**
   - Compare the top **Input Mixture** spectrogram against the bottom **Isolated Source** spectrograms.
   - Select any track from **Isolated Track**, click **Play Selected Source** (or **Play Mix**), or click **Export Selected WAV...** to save an isolated track.

---

## Tab 5 — FFT Image Compression

![Tab 5: FFT Image Compression](screenshots/tab5_image_compression.png)

1. **Select or Load an Image:**
   - Choose a built-in grayscale test image (**Rings**, **Checkerboard**, or **Gradient**) or click **Load PNG/JPG Image...** to import an image file.
2. **Adjust Keep-Percentage:**
   - Drag the **Keep FFT Coefficients (%)** slider from `1%` to `100%`. At `100%`, exact lossless reconstruction (`PSNR: inf dB`) is achieved.
3. **Inspect Side-by-Side Views & Metrics:**
   - View **Original**, **Centered Log-Magnitude Spectrum** (`fftshift` + $\log(1 + |F[u, v]|)$), and **Reconstructed (IFFT2D)** side-by-side.
   - Read live kept/total coefficient counts, compression ratio, **MSE**, and **PSNR (dB)** above the panels.

---

## Tab 6 — 2D FFT Convolution Lab

![Tab 6: 2D FFT Convolution Lab](screenshots/tab6_convolution.png)

1. **Pick Image & Kernel Preset:**
   - Choose a **Test Image** or load your own via **Load PNG/JPG...**.
   - Select a **Kernel Preset** (`gaussian`, `gaussian_5x5`, `box`, `sharpen`, `sobel`, `sobel_y`) to populate the **Custom Odd-Sized Kernel Matrix** editor.
2. **Edit & Benchmark:**
   - Modify any kernel weights directly (space- or comma-separated odd-sized rows) and click **Apply & Benchmark**.
   - Compare **Input**, **Direct Spatial Output**, and **2D FFT Output** side-by-side along with operation counts, timings, max discrepancy, and the $O(N^2 \log N)$ Convolution Theorem explanation. See also [FFT_CONVOLUTION_SPEEDUP.md](FFT_CONVOLUTION_SPEEDUP.md) for the full mathematical derivation.

---

## Non-Crashing Input Validation

![Validation Banner](screenshots/validation_banner.png)

Every tab validates all user inputs (empty/non-numeric polynomial coefficients, missing or malformed WAV files, blank/invalid images, out-of-bounds sliders, and even-sized or jagged convolution kernels) through Layer 2 validation rules. Invalid input displays the red **Input Validation Error** banner at the top of the studio and updates the status bar without crashing or losing your current valid state; click **Dismiss** or run any valid operation to clear it.
