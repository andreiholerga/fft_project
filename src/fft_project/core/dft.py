"""Reference O(N^2) Discrete Fourier Transform and Inverse DFT (Layer 1).

Provides an exact mathematical baseline built strictly from
:class:`fft_project.core.complex_number.ComplexNumber` for arbitrary
non-empty signal lengths, used both for non-power-of-two inputs and as a
verification oracle for the O(N log N) Cooley-Tukey FFT.
"""

from __future__ import annotations

from collections.abc import Sequence
import math

from fft_project.core.complex_number import ComplexNumber
from fft_project.core.constants import is_finite_number

SignalSample = ComplexNumber | int | float


def _normalize_signal(samples: Sequence[SignalSample]) -> list[ComplexNumber]:
    """Validate and coerce a sequence of real or complex samples to ``ComplexNumber``.

    Args:
        samples: Non-empty sequence of :class:`ComplexNumber`, ``int``, or
            ``float`` samples (strings and byte sequences are rejected).

    Returns:
        Validated list of :class:`ComplexNumber` values.

    Raises:
        TypeError: If ``samples`` is not a valid sequence (or is ``str`` /
            ``bytes`` / ``bytearray``), or if any element is a ``bool`` or
            unsupported type.
        ValueError: If ``samples`` is empty or contains a non-finite real
            number (``NaN``, ``Inf``, or float-overflowing integer).
    """
    if isinstance(samples, (str, bytes, bytearray)) or not isinstance(
        samples, Sequence
    ):
        raise TypeError(
            f"Expected a sequence of numeric or ComplexNumber samples, got {type(samples).__name__}."
        )
    if len(samples) == 0:
        raise ValueError("Signal must contain at least one sample.")

    normalized: list[ComplexNumber] = []
    for index, sample in enumerate(samples):
        if isinstance(sample, ComplexNumber):
            normalized.append(sample)
        elif isinstance(sample, bool) or not isinstance(sample, (int, float)):
            raise TypeError(
                f"Sample at index {index} must be a ComplexNumber or real number, "
                f"got {type(sample).__name__}."
            )
        elif not is_finite_number(sample):
            raise ValueError(
                f"Sample at index {index} must be a finite real number, got {sample!r}."
            )
        else:
            normalized.append(ComplexNumber(float(sample), 0.0))
    return normalized


def dft(samples: Sequence[SignalSample]) -> list[ComplexNumber]:
    """Compute the Discrete Fourier Transform via the direct O(N^2) definition.

    Computes:
    ``X[k] = sum_{n=0}^{N-1} x[n] * exp(-2*pi*i * k * n / N)`` for
    ``k = 0, ..., N - 1``.

    Args:
        samples: Non-empty sequence of real numbers or :class:`ComplexNumber`
            time-domain samples.

    Returns:
        Frequency-domain spectrum as a ``list[ComplexNumber]`` of length ``N``.

    Raises:
        TypeError: If ``samples`` or any of its elements has an invalid type.
        ValueError: If ``samples`` is empty or contains non-finite numbers.
    """
    signal = _normalize_signal(samples)
    n_samples = len(signal)
    two_pi_over_n = -2.0 * math.pi / n_samples

    spectrum: list[ComplexNumber] = []
    for k in range(n_samples):
        acc = ComplexNumber(0.0, 0.0)
        for n, sample in enumerate(signal):
            twiddle = ComplexNumber.from_polar(1.0, two_pi_over_n * k * n)
            acc = acc + sample * twiddle
        spectrum.append(acc)
    return spectrum


def idft(spectrum: Sequence[SignalSample]) -> list[ComplexNumber]:
    """Compute the Inverse Discrete Fourier Transform via the direct O(N^2) definition.

    Computes:
    ``x[n] = (1 / N) * sum_{k=0}^{N-1} X[k] * exp(+2*pi*i * k * n / N)`` for
    ``n = 0, ..., N - 1``.

    Args:
        spectrum: Non-empty sequence of real numbers or :class:`ComplexNumber`
            frequency-domain bins.

    Returns:
        Reconstructed time-domain signal as a ``list[ComplexNumber]`` of
        length ``N``.

    Raises:
        TypeError: If ``spectrum`` or any of its elements has an invalid type.
        ValueError: If ``spectrum`` is empty or contains non-finite numbers.
    """
    bins = _normalize_signal(spectrum)
    n_bins = len(bins)
    two_pi_over_n = 2.0 * math.pi / n_bins
    scale = ComplexNumber(float(n_bins), 0.0)

    reconstructed: list[ComplexNumber] = []
    for n in range(n_bins):
        acc = ComplexNumber(0.0, 0.0)
        for k, freq_bin in enumerate(bins):
            twiddle = ComplexNumber.from_polar(1.0, two_pi_over_n * k * n)
            acc = acc + freq_bin * twiddle
        reconstructed.append(acc / scale)
    return reconstructed
