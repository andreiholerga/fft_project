"""Layer 2 2D Convolution service comparing direct spatial vs. 2D FFT (zero UI deps).

Implements exact zero-padded centered ("same"-shape) 2D linear convolution via
direct spatial summation and via the Convolution Theorem using our from-scratch
Layer 1 :func:`fft_project.core.fft2d.fft2d` and
:func:`fft_project.core.fft2d.ifft2d`, along with standard image-processing
kernel presets and timing/complexity comparison metrics.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
import math
import time

from fft_project.core.constants import next_power_of_two
from fft_project.core.fft2d import fft2d, ifft2d, zero_pad_2d
from fft_project.services.validation import (
    ValidationError,
    validate_convolution_kernel,
    validate_grayscale_image,
)

_KERNEL_PRESETS: dict[str, list[list[float]]] = {
    "gaussian": [
        [1.0 / 16.0, 2.0 / 16.0, 1.0 / 16.0],
        [2.0 / 16.0, 4.0 / 16.0, 2.0 / 16.0],
        [1.0 / 16.0, 2.0 / 16.0, 1.0 / 16.0],
    ],
    "gaussian_5x5": [
        [w_r * w_c / 256.0 for w_c in (1.0, 4.0, 6.0, 4.0, 1.0)]
        for w_r in (1.0, 4.0, 6.0, 4.0, 1.0)
    ],
    "box": [[1.0 / 9.0] * 3 for _ in range(3)],
    "sharpen": [
        [0.0, -1.0, 0.0],
        [-1.0, 5.0, -1.0],
        [0.0, -1.0, 0.0],
    ],
    "sobel": [
        [-1.0, 0.0, 1.0],
        [-2.0, 0.0, 2.0],
        [-1.0, 0.0, 1.0],
    ],
    "sobel_y": [
        [-1.0, -2.0, -1.0],
        [0.0, 0.0, 0.0],
        [1.0, 2.0, 1.0],
    ],
}


@dataclass(frozen=True)
class Conv2dComparisonResult:
    """Comparison of direct spatial 2D convolution against FFT 2D convolution.

    Attributes:
        spatial_output: ``H x W`` result from direct spatial convolution.
        fft_output: ``H x W`` result from 2D FFT convolution.
        spatial_seconds: Wall-clock runtime of direct spatial convolution.
        fft_seconds: Wall-clock runtime of FFT convolution.
        max_abs_error: Maximum pointwise absolute difference between methods.
        image_shape: ``(height, width)`` of the input image.
        kernel_shape: ``(k_height, k_width)`` of the convolution kernel.
        padded_shape: Power-of-two ``(pad_h, pad_w)`` grid used by FFT.
        spatial_ops_estimate: Estimated multiply-accumulate operations
            ``H * W * k_h * k_w`` for spatial convolution.
        fft_ops_estimate: Estimated arithmetic operations
            ``P_H * P_W * (3 * log2(P_H * P_W) + 1)`` for forward/inverse FFTs
            and pointwise spectral multiplication.
        complexity_explanation: Concise textual summary of why FFT convolution
            scales better for larger images and kernels.
    """

    spatial_output: list[list[float]]
    fft_output: list[list[float]]
    spatial_seconds: float
    fft_seconds: float
    max_abs_error: float
    image_shape: tuple[int, int]
    kernel_shape: tuple[int, int]
    padded_shape: tuple[int, int]
    spatial_ops_estimate: int
    fft_ops_estimate: int
    complexity_explanation: str


def list_kernel_presets() -> list[str]:
    """Return the sorted names of available built-in 2D convolution kernels."""
    return sorted(_KERNEL_PRESETS.keys())


def get_kernel_preset(name: str) -> list[list[float]]:
    """Return a copy of a built-in 2D convolution kernel preset.

    Args:
        name: Preset key (``"gaussian"``, ``"gaussian_5x5"``, ``"box"``,
            ``"sharpen"``, ``"sobel"``, or ``"sobel_y"``).

    Returns:
        2D ``list[list[float]]`` kernel matrix.

    Raises:
        TypeError: If ``name`` is not a ``str``.
        ValidationError: If ``name`` does not match any preset.
    """
    if not isinstance(name, str):
        raise TypeError(f"Kernel preset name must be a string, got {type(name).__name__}.")
    key = name.strip().lower()
    if key not in _KERNEL_PRESETS:
        raise ValidationError(
            f"Unknown kernel preset {name!r}. Choose one of: "
            f"{', '.join(list_kernel_presets())}."
        )
    return [list(row) for row in _KERNEL_PRESETS[key]]


def convolve2d_spatial(
    image: Sequence[Sequence[int | float]],
    kernel: Sequence[Sequence[int | float]],
) -> list[list[float]]:
    """Compute zero-padded centered 2D linear convolution directly in space.

    Complexity is ``O(H * W * k_h * k_w)``.

    Args:
        image: Non-empty rectangular 2D grayscale image matrix.
        kernel: Non-empty odd-sized 2D convolution kernel matrix.

    Returns:
        Convolved ``H x W`` image matrix matching ``image`` dimensions.

    Raises:
        TypeError: If ``image`` or ``kernel`` entries have invalid types.
        ValidationError: If ``image`` or ``kernel`` dimensions/values are invalid.
    """
    img = validate_grayscale_image(image)
    ker = validate_convolution_kernel(kernel, require_odd_size=True)
    rows = len(img)
    cols = len(img[0])
    k_rows = len(ker)
    k_cols = len(ker[0])
    cy = k_rows // 2
    cx = k_cols // 2

    output: list[list[float]] = []
    for r in range(rows):
        out_row: list[float] = []
        for c in range(cols):
            acc = 0.0
            for u in range(k_rows):
                ir = r + cy - u
                if 0 <= ir < rows:
                    img_row = img[ir]
                    ker_row = ker[u]
                    for v in range(k_cols):
                        ic = c + cx - v
                        if 0 <= ic < cols:
                            acc += img_row[ic] * ker_row[v]
            out_row.append(acc)
        output.append(out_row)
    return output


def convolve2d_fft(
    image: Sequence[Sequence[int | float]],
    kernel: Sequence[Sequence[int | float]],
) -> list[list[float]]:
    """Compute zero-padded centered 2D linear convolution via the 2D FFT.

    Zero-pads both ``image`` and ``kernel`` to power-of-two dimensions
    ``P_H x P_W`` with ``P_H >= H + k_h - 1`` and ``P_W >= W + k_w - 1`` to
    prevent circular wrap-around aliasing, multiplies their 2D spectra
    pointwise, applies :func:`ifft2d`, and crops the centered ``H x W`` output.
    Complexity is ``O(P_H * P_W * log(P_H * P_W))``, independent of kernel size.

    Args:
        image: Non-empty rectangular 2D grayscale image matrix.
        kernel: Non-empty odd-sized 2D convolution kernel matrix.

    Returns:
        Convolved ``H x W`` image matrix matching ``image`` dimensions.

    Raises:
        TypeError: If ``image`` or ``kernel`` entries have invalid types.
        ValidationError: If ``image`` or ``kernel`` dimensions/values are invalid.
    """
    img = validate_grayscale_image(image)
    ker = validate_convolution_kernel(kernel, require_odd_size=True)
    rows = len(img)
    cols = len(img[0])
    k_rows = len(ker)
    k_cols = len(ker[0])
    cy = k_rows // 2
    cx = k_cols // 2

    pad_rows = next_power_of_two(rows + k_rows - 1)
    pad_cols = next_power_of_two(cols + k_cols - 1)

    padded_img = zero_pad_2d(img, pad_rows, pad_cols)
    padded_ker = zero_pad_2d(ker, pad_rows, pad_cols)

    spec_img = fft2d(padded_img)
    spec_ker = fft2d(padded_ker)
    spec_prod = [
        [
            spec_img[r][c] * spec_ker[r][c]
            for c in range(pad_cols)
        ]
        for r in range(pad_rows)
    ]

    full_conv = ifft2d(spec_prod)
    return [
        [full_conv[r + cy][c + cx].real for c in range(cols)]
        for r in range(rows)
    ]


def compare_conv2d_methods(
    image: Sequence[Sequence[int | float]],
    kernel: Sequence[Sequence[int | float]],
) -> Conv2dComparisonResult:
    """Run both direct spatial and 2D FFT convolution and compare accuracy & cost.

    Args:
        image: Non-empty rectangular 2D grayscale image matrix.
        kernel: Non-empty odd-sized 2D convolution kernel matrix.

    Returns:
        :class:`Conv2dComparisonResult` containing both outputs, timings,
        maximum discrepancy, asymptotic operation counts, and explanation.
    """
    img = validate_grayscale_image(image)
    ker = validate_convolution_kernel(kernel, require_odd_size=True)
    rows = len(img)
    cols = len(img[0])
    k_rows = len(ker)
    k_cols = len(ker[0])
    pad_rows = next_power_of_two(rows + k_rows - 1)
    pad_cols = next_power_of_two(cols + k_cols - 1)

    t0 = time.perf_counter()
    spatial_out = convolve2d_spatial(img, ker)
    spatial_secs = time.perf_counter() - t0

    t1 = time.perf_counter()
    fft_out = convolve2d_fft(img, ker)
    fft_secs = time.perf_counter() - t1

    max_err = max(
        abs(spatial_out[r][c] - fft_out[r][c])
        for r in range(rows)
        for c in range(cols)
    )

    spatial_ops = rows * cols * k_rows * k_cols
    total_pad = pad_rows * pad_cols
    fft_ops = int(round(total_pad * (3.0 * math.log2(total_pad) + 1.0)))

    explanation = (
        f"Direct spatial convolution computes {k_rows}x{k_cols}={k_rows * k_cols} "
        f"multiply-adds per pixel ({spatial_ops:,} ops, O(N^2 * K^2) for an NxN image "
        f"and KxK kernel). FFT convolution transforms the zero-padded {pad_rows}x{pad_cols} "
        f"image and kernel once, multiplies spectra pointwise in O(P_H * P_W), and inverts "
        f"in O(P_H * P_W * log(P_H * P_W)) (~{fft_ops:,} complex ops) — independent of "
        f"kernel size K, yielding dramatic asymptotic speedup as K grows."
    )

    return Conv2dComparisonResult(
        spatial_output=spatial_out,
        fft_output=fft_out,
        spatial_seconds=spatial_secs,
        fft_seconds=fft_secs,
        max_abs_error=max_err,
        image_shape=(rows, cols),
        kernel_shape=(k_rows, k_cols),
        padded_shape=(pad_rows, pad_cols),
        spatial_ops_estimate=spatial_ops,
        fft_ops_estimate=fft_ops,
        complexity_explanation=explanation,
    )
