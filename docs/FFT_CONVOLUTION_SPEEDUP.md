# How 2D FFT Convolution Achieves $O(N^2 \log N)$ Speedup

This document explains the mathematical basis, implementation details, and asymptotic speedup behind 2D convolution in `fft_project` ([`conv2d_service.py`](../src/fft_project/services/conv2d_service.py) and [`fft2d.py`](../src/fft_project/core/fft2d.py)).

---

## 1. Direct Spatial 2D Convolution: $O(N^2 K^2)$

Given an $H \times W$ grayscale image $I$ and an odd-sized centered $K_h \times K_w$ kernel $K$ with center offset $(c_y, c_x) = (\lfloor K_h / 2 \rfloor, \lfloor K_w / 2 \rfloor)$, zero-padded `"same"`-size linear 2D convolution computes:

$$
O[r, c] = \sum_{u=0}^{K_h - 1} \sum_{v=0}^{K_w - 1} I[r + c_y - u, \; c + c_x - v] \cdot K[u, v]
$$

- Every output pixel $(r, c)$ requires $K_h K_w$ multiply-accumulate operations.
- Across all $H W$ pixels, total work scales as:

$$
T_{\text{spatial}}(H, W, K_h, K_w) = \Theta(H W \cdot K_h K_w)
$$

For an $N \times N$ image and $K \times K$ kernel, this is $O(N^2 K^2)$ — doubling the kernel side length quadruples the arithmetic cost.

---

## 2. The 2D Convolution Theorem & Zero-Padding

By the **Discrete 2D Convolution Theorem**, circular 2D convolution in the spatial domain equals pointwise multiplication in the 2D Discrete Fourier domain:

$$
\mathcal{F}_{2\text{D}}\{I_{\text{pad}} *_{\text{circ}} K_{\text{pad}}\} = \mathcal{F}_{2\text{D}}\{I_{\text{pad}}\} \odot \mathcal{F}_{2\text{D}}\{K_{\text{pad}}\}
$$

To make circular convolution equal **exact linear convolution** (with zero wrap-around aliasing), both arrays are zero-padded to power-of-two dimensions $(P_H, P_W)$ satisfying:

$$
P_H = \text{next\_power\_of\_two}(H + K_h - 1), \qquad P_W = \text{next\_power\_of\_two}(W + K_w - 1)
$$

After computing $\text{IFFT}_{2\text{D}}(\mathcal{F}_{2\text{D}}\{I_{\text{pad}}\} \odot \mathcal{F}_{2\text{D}}\{K_{\text{pad}}\})$, cropping rows $[c_y, c_y + H)$ and columns $[c_x, c_x + W)$ yields the exact same `"same"` output as `convolve2d_spatial()` (up to IEEE-754 floating-point precision $\sim 10^{-13}$).

---

## 3. Why Row-Column 2D FFT Scales as $O(N^2 \log N)$

Our `fft2d()` computes the 2D transform via **separability**:
1. Apply 1D Cooley-Tukey `fft()` to each of the $P_H$ rows of length $P_W$: cost $O(P_H \cdot P_W \log P_W)$.
2. Apply 1D Cooley-Tukey `fft()` to each of the $P_W$ columns of length $P_H$: cost $O(P_W \cdot P_H \log P_H)$.

Combining both passes:

$$
T_{\text{FFT2D}}(P_H, P_W) = O\big(P_H P_W (\log P_H + \log P_W)\big) = O(P_H P_W \log(P_H P_W))
$$

Because pointwise spectral multiplication takes only $O(P_H P_W)$ complex multiplications, the entire pipeline (2 forward `fft2d` calls + pointwise multiply + 1 inverse `ifft2d`) costs:

$$
T_{\text{conv-FFT}} = O(N^2 \log N) \quad \text{(for } P_H, P_W = \Theta(N) \text{)}
$$

Crucially, **$T_{\text{conv-FFT}}$ does not grow with $K^2$** — once padded to $(P_H, P_W)$, a $3\times 3$ kernel and a $15\times 15$ kernel require the **exact same number of FFT butterfly operations**.

---

## 4. Empirical Verification in `fft_project`

Measured directly with `fft_project.services.compare_conv2d_methods()` on a $32 \times 32$ `"rings"` test image (where $P_H \times P_W = 64 \times 64$ across all tested kernels):

| Kernel Size $K \times K$ | Padded FFT Grid | Spatial Ops ($H W K_h K_w$) | FFT Ops Estimate | Max $\| \text{Spatial} - \text{FFT} \|$ |
| :---: | :---: | ---: | ---: | :---: |
| $3 \times 3$ | $64 \times 64$ | 9,216 | 151,552 | $3.98 \times 10^{-13}$ |
| $5 \times 5$ | $64 \times 64$ | 25,600 | 151,552 | $3.69 \times 10^{-13}$ |
| $9 \times 9$ | $64 \times 64$ | 82,944 | 151,552 | $3.13 \times 10^{-13}$ |
| $15 \times 15$ | $64 \times 64$ | 230,400 | 151,552 | $1.85 \times 10^{-13}$ |

- Notice that `fft_ops_estimate` stays **constant** at **151,552** while `spatial_ops_estimate` grows **25x** from $3 \times 3$ to $15 \times 15$, already crossing over in favor of FFT convolution by $K = 15$ (and even earlier on larger images or multiple pre-transformed frames).
- Furthermore, if the same kernel is applied to multiple images, $\mathcal{F}_{2\text{D}}\{K_{\text{pad}}\}$ can be precomputed once, reducing per-image cost by another third.
