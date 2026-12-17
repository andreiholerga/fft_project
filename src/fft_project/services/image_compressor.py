"""Layer 2 FFT Image Compression service (zero UI dependencies).

Compresses 2D grayscale images via our from-scratch :func:`fft2d` and
:func:`ifft2d` using top-k% spectral magnitude thresholding, and reports
reconstructed pixels, centered log-magnitude spectrum, MSE, and PSNR.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
import math

from fft_project.core.complex_number import ComplexNumber
from fft_project.core.fft2d import fft2d, ifft2d, zero_pad_2d_to_power_of_two
from fft_project.services.validation import (
    ValidationError,
    validate_float_range,
    validate_grayscale_image,
    validate_int_range,
    validate_keep_percentage,
)


@dataclass(frozen=True)
class ImageCompressionResult:
    """Output of 2D FFT spectral thresholding image compression.

    Attributes:
        reconstructed_image: Reconstructed ``H x W`` grayscale image.
        log_magnitude_spectrum: Centered (fftshifted) ``log(1 + |F[u, v]|)``
            2D spectrum grid for visualization.
        mse: Mean Squared Error between original and reconstructed images.
        psnr_db: Peak Signal-to-Noise Ratio in decibels (``inf`` when
            ``mse <= 1e-12``).
        kept_coefficients: Number of retained non-zero 2D FFT bins.
        total_coefficients: Total number of 2D FFT bins (after power-of-two
            padding).
        compression_ratio: Ratio ``total_coefficients / kept_coefficients``.
    """

    reconstructed_image: list[list[float]]
    log_magnitude_spectrum: list[list[float]]
    mse: float
    psnr_db: float
    kept_coefficients: int
    total_coefficients: int
    compression_ratio: float


def fftshift_2d(matrix: Sequence[Sequence[float]]) -> list[list[float]]:
    """Shift the zero-frequency component of a 2D spectrum to the center."""
    grid = validate_grayscale_image(matrix)
    rows = len(grid)
    cols = len(grid[0])
    row_shift = rows // 2
    col_shift = cols // 2
    return [
        [grid[(r - row_shift) % rows][(c - col_shift) % cols] for c in range(cols)]
        for r in range(rows)
    ]


def compress_image_fft(
    image: Sequence[Sequence[int | float]],
    *,
    keep_percent: float = 10.0,
    max_pixel_value: float = 255.0,
    clamp_output: bool = True,
) -> ImageCompressionResult:
    """Compress a grayscale image by keeping the top ``keep_percent`` FFT bins.

    Args:
        image: Non-empty rectangular 2D sequence of finite pixel intensities.
        keep_percent: Percentage of highest-magnitude 2D FFT coefficients to
            retain in ``(0.0, 100.0]``. Defaults to ``10.0``.
        max_pixel_value: Peak pixel intensity used for PSNR calculation and
            optional output clamping (must be ``> 0``). Defaults to ``255.0``.
        clamp_output: When ``True`` (default), clamps reconstructed pixels into
            ``[0.0, max_pixel_value]``.

    Returns:
        :class:`ImageCompressionResult` with reconstructed image, centered
        log-magnitude spectrum, MSE, PSNR, and coefficient counts.

    Raises:
        TypeError: If arguments or pixels have invalid types.
        ValidationError: If image, ``keep_percent``, or ``max_pixel_value``
            fail validation.
    """
    orig = validate_grayscale_image(image)
    keep_pct = validate_keep_percentage(keep_percent)
    peak = validate_float_range(
        max_pixel_value, "max_pixel_value", 0.0, 1e6, inclusive_min=False
    )
    if not isinstance(clamp_output, bool):
        raise TypeError(
            f"clamp_output must be a bool, got {type(clamp_output).__name__}."
        )

    orig_rows = len(orig)
    orig_cols = len(orig[0])
    padded = zero_pad_2d_to_power_of_two(orig)
    pad_rows = len(padded)
    pad_cols = len(padded[0])
    total_coeffs = pad_rows * pad_cols

    spectrum = fft2d(padded)
    log_mag = fftshift_2d(
        [[math.log1p(cell.magnitude()) for cell in row] for row in spectrum]
    )

    keep_count = max(
        1, min(total_coeffs, math.ceil(total_coeffs * (keep_pct / 100.0)))
    )
    ranked = sorted(
        (
            (spectrum[r][c].magnitude(), r, c)
            for r in range(pad_rows)
            for c in range(pad_cols)
        ),
        key=lambda item: (-item[0], item[1], item[2]),
    )
    keep_coords = {(r, c) for _, r, c in ranked[:keep_count]}

    zero = ComplexNumber(0.0, 0.0)
    filtered_spectrum = [
        [
            spectrum[r][c] if (r, c) in keep_coords else zero
            for c in range(pad_cols)
        ]
        for r in range(pad_rows)
    ]

    rebuilt_padded = ifft2d(filtered_spectrum)
    reconstructed: list[list[float]] = []
    squared_err_sum = 0.0
    for r in range(orig_rows):
        out_row: list[float] = []
        for c in range(orig_cols):
            val = rebuilt_padded[r][c].real
            if clamp_output:
                val = max(0.0, min(peak, val))
            out_row.append(val)
            diff = orig[r][c] - val
            squared_err_sum += diff * diff
        reconstructed.append(out_row)

    mse = squared_err_sum / (orig_rows * orig_cols)
    psnr_db = math.inf if mse <= 1e-12 else 10.0 * math.log10((peak * peak) / mse)

    return ImageCompressionResult(
        reconstructed_image=reconstructed,
        log_magnitude_spectrum=log_mag,
        mse=mse,
        psnr_db=psnr_db,
        kept_coefficients=keep_count,
        total_coefficients=total_coeffs,
        compression_ratio=total_coeffs / keep_count,
    )


def generate_test_image(
    name: str = "rings",
    size: int = 32,
) -> list[list[float]]:
    """Generate a built-in ``size x size`` grayscale test image in ``[0, 255]``.

    Args:
        name: Preset pattern: ``"rings"``, ``"checkerboard"``, or ``"gradient"``.
        size: Square side length in ``[4, 256]``. Defaults to ``32``.

    Returns:
        ``size x size`` grayscale pixel matrix.

    Raises:
        TypeError: If ``name`` is not a ``str`` or ``size`` is not an ``int``.
        ValidationError: If ``name`` is unknown or ``size`` is out of bounds.
    """
    if not isinstance(name, str):
        raise TypeError(f"Preset name must be a string, got {type(name).__name__}.")
    side = validate_int_range(size, "size", 4, 256)
    key = name.strip().lower()

    if key == "rings":
        center = (side - 1) / 2.0
        return [
            [
                127.5
                + 127.5
                * math.cos(
                    0.55 * math.hypot(r - center, c - center)
                )
                for c in range(side)
            ]
            for r in range(side)
        ]
    if key == "checkerboard":
        block = max(1, side // 8)
        return [
            [
                240.0 if ((r // block) + (c // block)) % 2 == 0 else 15.0
                for c in range(side)
            ]
            for r in range(side)
        ]
    if key == "gradient":
        denom = 2.0 * (side - 1)
        return [
            [255.0 * (r + c) / denom for c in range(side)]
            for r in range(side)
        ]
    raise ValidationError(
        f"Unknown test image preset {name!r}. Choose 'rings', 'checkerboard', or 'gradient'."
    )
