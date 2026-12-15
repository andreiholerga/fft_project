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
from fft_project.core.dft import dft, idft
from fft_project.core.fft import (
    fft,
    ifft,
    zero_pad,
    zero_pad_to_power_of_two,
)

__all__ = [
    "ComplexNumber",
    "EPSILON",
    "approx_equal",
    "dft",
    "fft",
    "idft",
    "ifft",
    "is_finite_number",
    "is_power_of_two",
    "next_power_of_two",
    "zero_pad",
    "zero_pad_to_power_of_two",
]
