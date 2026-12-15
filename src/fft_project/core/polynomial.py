"""Naive O(N^2) and FFT-based O(N log N) polynomial multiplication (Layer 1).

Polynomials are represented in ascending power order ``[c_0, c_1, ..., c_d]``,
corresponding to ``c_0 + c_1 * x + ... + c_d * x^d``.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
import math
import time

from fft_project.core.constants import _require_int, is_finite_number
from fft_project.core.fft import fft, ifft, zero_pad_to_power_of_two


@dataclass(frozen=True)
class PolynomialBenchmarkResult:
    """Timing and accuracy comparison between naive and FFT multiplication.

    Attributes:
        size: Number of coefficients in each generated test polynomial.
        naive_seconds: Elapsed wall-clock time in seconds for naive O(N^2)
            multiplication.
        fft_seconds: Elapsed wall-clock time in seconds for FFT O(N log N)
            multiplication.
        max_abs_error: Maximum absolute difference across all product
            coefficients between the naive and FFT results.
    """

    size: int
    naive_seconds: float
    fft_seconds: float
    max_abs_error: float


def _validate_real_polynomial(
    coefficients: Sequence[int | float],
    param_name: str,
) -> list[float]:
    """Validate and convert a polynomial coefficient sequence to ``list[float]``.

    Args:
        coefficients: Non-empty sequence of finite real coefficients.
        param_name: Parameter name used in error messages.

    Returns:
        Validated list of ``float`` coefficients.

    Raises:
        TypeError: If ``coefficients`` is not a sequence (or is ``str`` /
            ``bytes`` / ``bytearray``), or if any coefficient is a ``bool`` or
            non-numeric object.
        ValueError: If ``coefficients`` is empty or contains non-finite values.
    """
    if isinstance(coefficients, (str, bytes, bytearray)) or not isinstance(
        coefficients, Sequence
    ):
        raise TypeError(
            f"Expected a sequence of real coefficients for '{param_name}', "
            f"got {type(coefficients).__name__}."
        )
    if len(coefficients) == 0:
        raise ValueError(
            f"Polynomial '{param_name}' must contain at least one coefficient."
        )

    validated: list[float] = []
    for index, coeff in enumerate(coefficients):
        if isinstance(coeff, bool) or not isinstance(coeff, (int, float)):
            raise TypeError(
                f"Coefficient at index {index} of '{param_name}' must be a real "
                f"number, got {type(coeff).__name__}."
            )
        if not is_finite_number(coeff):
            raise ValueError(
                f"Coefficient at index {index} of '{param_name}' must be finite, "
                f"got {coeff!r}."
            )
        validated.append(float(coeff))
    return validated


def multiply_polynomials_naive(
    poly_a: Sequence[int | float],
    poly_b: Sequence[int | float],
) -> list[float]:
    """Multiply two polynomials via direct O(N * M) schoolbook convolution.

    Args:
        poly_a: Non-empty sequence of real coefficients for the first polynomial.
        poly_b: Non-empty sequence of real coefficients for the second polynomial.

    Returns:
        Product coefficients as a ``list[float]`` of length
        ``len(poly_a) + len(poly_b) - 1``.

    Raises:
        TypeError: If either polynomial or any coefficient has an invalid type.
        ValueError: If either polynomial is empty or contains non-finite values.
    """
    coeffs_a = _validate_real_polynomial(poly_a, "poly_a")
    coeffs_b = _validate_real_polynomial(poly_b, "poly_b")

    product = [0.0] * (len(coeffs_a) + len(coeffs_b) - 1)
    for i, a_val in enumerate(coeffs_a):
        for j, b_val in enumerate(coeffs_b):
            product[i + j] += a_val * b_val
    return product


def multiply_polynomials_fft(
    poly_a: Sequence[int | float],
    poly_b: Sequence[int | float],
) -> list[float]:
    """Multiply two polynomials in O(N log N) using our from-scratch FFT.

    Zero-pads both coefficient arrays to the next power of two at least
    ``len(poly_a) + len(poly_b) - 1``, multiplies their spectra pointwise,
    and extracts the real part of the inverse FFT.

    Args:
        poly_a: Non-empty sequence of real coefficients for the first polynomial.
        poly_b: Non-empty sequence of real coefficients for the second polynomial.

    Returns:
        Product coefficients as a ``list[float]`` of length
        ``len(poly_a) + len(poly_b) - 1``.

    Raises:
        TypeError: If either polynomial or any coefficient has an invalid type.
        ValueError: If either polynomial is empty or contains non-finite values.
    """
    coeffs_a = _validate_real_polynomial(poly_a, "poly_a")
    coeffs_b = _validate_real_polynomial(poly_b, "poly_b")

    result_length = len(coeffs_a) + len(coeffs_b) - 1
    padded_a = zero_pad_to_power_of_two(coeffs_a, min_length=result_length)
    padded_b = zero_pad_to_power_of_two(coeffs_b, min_length=result_length)

    spectrum_a = fft(padded_a)
    spectrum_b = fft(padded_b)
    spectrum_product = [
        bin_a * bin_b for bin_a, bin_b in zip(spectrum_a, spectrum_b, strict=True)
    ]
    time_product = ifft(spectrum_product)
    return [sample.real for sample in time_product[:result_length]]


def benchmark_polynomial_multiplication(size: int) -> PolynomialBenchmarkResult:
    """Measure runtime and numerical agreement for naive vs. FFT multiplication.

    Generates two deterministic real polynomials of length ``size`` and times
    both :func:`multiply_polynomials_naive` and :func:`multiply_polynomials_fft`.

    Args:
        size: Positive integer number of coefficients per polynomial.

    Returns:
        :class:`PolynomialBenchmarkResult` containing elapsed timings and
        maximum absolute coefficient discrepancy.

    Raises:
        TypeError: If ``size`` is not an ``int`` (booleans are rejected).
        ValueError: If ``size <= 0``.
    """
    _require_int(size, "size")
    if size <= 0:
        raise ValueError(f"Expected a positive integer for 'size', got {size!r}.")

    poly_a = [math.sin(0.37 * k + 0.1) for k in range(size)]
    poly_b = [math.cos(0.53 * k - 0.2) for k in range(size)]

    t0 = time.perf_counter()
    naive_result = multiply_polynomials_naive(poly_a, poly_b)
    naive_elapsed = time.perf_counter() - t0

    t1 = time.perf_counter()
    fft_result = multiply_polynomials_fft(poly_a, poly_b)
    fft_elapsed = time.perf_counter() - t1

    max_error = max(
        abs(expected - actual)
        for expected, actual in zip(naive_result, fft_result, strict=True)
    )
    return PolynomialBenchmarkResult(
        size=size,
        naive_seconds=naive_elapsed,
        fft_seconds=fft_elapsed,
        max_abs_error=max_error,
    )
