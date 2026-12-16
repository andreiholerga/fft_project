"""Layer 1: Pure from-scratch mathematical and FFT core framework.

This package has zero UI dependencies and provides validated numerical
primitives and transform algorithms.
"""

from fft_project.core.complex_number import ComplexNumber
from fft_project.core.constants import (
    EPSILON,
    approx_equal,
    is_finite_number,
    is_power_of_two,
    next_power_of_two,
)
from fft_project.core.contour import extract_contour, resample_contour
from fft_project.core.dft import dft, idft
from fft_project.core.fft import (
    fft,
    ifft,
    zero_pad,
    zero_pad_to_power_of_two,
)
from fft_project.core.fft2d import (
    fft2d,
    ifft2d,
    zero_pad_2d,
    zero_pad_2d_to_power_of_two,
)
from fft_project.core.polynomial import (
    PolynomialBenchmarkResult,
    benchmark_polynomial_multiplication,
    multiply_polynomials_fft,
    multiply_polynomials_naive,
)
from fft_project.core.stft import hann_window, istft, stft

__all__ = [
    "ComplexNumber",
    "EPSILON",
    "PolynomialBenchmarkResult",
    "approx_equal",
    "benchmark_polynomial_multiplication",
    "dft",
    "extract_contour",
    "fft",
    "fft2d",
    "hann_window",
    "idft",
    "ifft",
    "ifft2d",
    "is_finite_number",
    "is_power_of_two",
    "istft",
    "multiply_polynomials_fft",
    "multiply_polynomials_naive",
    "next_power_of_two",
    "resample_contour",
    "stft",
    "zero_pad",
    "zero_pad_2d",
    "zero_pad_2d_to_power_of_two",
    "zero_pad_to_power_of_two",
]
