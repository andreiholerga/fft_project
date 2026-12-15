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
)
from fft_project.core.dft import dft, idft

__all__ = [
    "ComplexNumber",
    "EPSILON",
    "approx_equal",
    "dft",
    "idft",
    "is_finite_number",
    "is_power_of_two",
]
