"""From-scratch O(N log N) Cooley-Tukey Fast Fourier Transform (Layer 1).

Implements the iterative radix-2 decimation-in-time Cooley-Tukey FFT and its
inverse strictly on top of :class:`fft_project.core.complex_number.ComplexNumber`
without any external FFT libraries.
"""

from __future__ import annotations

from collections.abc import Sequence
import math

from fft_project.core.complex_number import ComplexNumber
from fft_project.core.constants import _require_int, is_power_of_two, next_power_of_two
from fft_project.core.dft import SignalSample, _normalize_signal


def _prepare_radix2_signal(
    samples: Sequence[SignalSample],
    transform_name: str,
) -> list[ComplexNumber]:
    """Validate samples and enforce a power-of-two length for radix-2 FFT.

    Args:
        samples: Non-empty sequence of real or :class:`ComplexNumber` values.
        transform_name: Human-readable transform name for error messages.

    Returns:
        Normalized ``list[ComplexNumber]`` whose length is a power of two.

    Raises:
        TypeError: If ``samples`` or any element has an invalid type.
        ValueError: If ``samples`` is empty, contains non-finite numbers, or
            has a length that is not a power of two.
    """
    signal = _normalize_signal(samples)
    n_samples = len(signal)
    if not is_power_of_two(n_samples):
        raise ValueError(
            f"{transform_name} requires a power-of-two sample count, got {n_samples}."
        )
    return signal


def _cooley_tukey(
    signal: list[ComplexNumber],
    *,
    inverse: bool,
) -> list[ComplexNumber]:
    """Execute the iterative bit-reversed radix-2 Cooley-Tukey butterflies.

    Args:
        signal: Pre-validated list of :class:`ComplexNumber` values whose
            length ``N`` is a positive power of two.
        inverse: When ``True``, compute the inverse transform using positive
            twiddle exponents and ``1 / N`` normalization.

    Returns:
        Transformed ``list[ComplexNumber]`` of length ``N``.
    """
    n_samples = len(signal)
    data = list(signal)

    # In-place Gold-Rader bit-reversal permutation.
    j = 0
    for i in range(1, n_samples):
        bit = n_samples >> 1
        while j & bit:
            j ^= bit
            bit >>= 1
        j ^= bit
        if i < j:
            data[i], data[j] = data[j], data[i]

    direction = 1.0 if inverse else -1.0
    stage_size = 2
    while stage_size <= n_samples:
        half_size = stage_size // 2
        angle_step = direction * 2.0 * math.pi / stage_size
        twiddle_step = ComplexNumber.from_polar(1.0, angle_step)
        for block_start in range(0, n_samples, stage_size):
            twiddle = ComplexNumber(1.0, 0.0)
            for offset in range(half_size):
                even = data[block_start + offset]
                odd = data[block_start + offset + half_size] * twiddle
                data[block_start + offset] = even + odd
                data[block_start + offset + half_size] = even - odd
                twiddle = twiddle * twiddle_step
        stage_size *= 2

    if inverse:
        scale = ComplexNumber(float(n_samples), 0.0)
        return [value / scale for value in data]
    return data


def fft(samples: Sequence[SignalSample]) -> list[ComplexNumber]:
    """Compute the Discrete Fourier Transform in O(N log N) via Cooley-Tukey FFT.

    Computes:
    ``X[k] = sum_{n=0}^{N-1} x[n] * exp(-2*pi*i * k * n / N)`` for
    ``k = 0, ..., N - 1``, where ``N`` is a positive power of two.

    Args:
        samples: Non-empty sequence of real numbers or :class:`ComplexNumber`
            time-domain samples with power-of-two length.

    Returns:
        Frequency-domain spectrum as a ``list[ComplexNumber]`` of length ``N``.

    Raises:
        TypeError: If ``samples`` or any of its elements has an invalid type.
        ValueError: If ``samples`` is empty, contains non-finite numbers, or
            does not have a power-of-two length.
    """
    signal = _prepare_radix2_signal(samples, "fft")
    return _cooley_tukey(signal, inverse=False)


def ifft(spectrum: Sequence[SignalSample]) -> list[ComplexNumber]:
    """Compute the Inverse DFT in O(N log N) via Cooley-Tukey IFFT.

    Computes:
    ``x[n] = (1 / N) * sum_{k=0}^{N-1} X[k] * exp(+2*pi*i * k * n / N)`` for
    ``n = 0, ..., N - 1``, where ``N`` is a positive power of two.

    Args:
        spectrum: Non-empty sequence of real numbers or :class:`ComplexNumber`
            frequency-domain bins with power-of-two length.

    Returns:
        Reconstructed time-domain signal as a ``list[ComplexNumber]`` of
        length ``N``.

    Raises:
        TypeError: If ``spectrum`` or any of its elements has an invalid type.
        ValueError: If ``spectrum`` is empty, contains non-finite numbers, or
            does not have a power-of-two length.
    """
    bins = _prepare_radix2_signal(spectrum, "ifft")
    return _cooley_tukey(bins, inverse=True)


def zero_pad(
    samples: Sequence[SignalSample],
    target_length: int,
) -> list[ComplexNumber]:
    """Pad a signal with trailing ``0 + 0i`` samples up to ``target_length``.

    Args:
        samples: Non-empty sequence of real numbers or :class:`ComplexNumber`
            samples.
        target_length: Desired output length, which must be an integer
            satisfying ``target_length >= len(samples)``.

    Returns:
        New ``list[ComplexNumber]`` of length ``target_length`` containing the
        validated input samples followed by ``target_length - len(samples)``
        zeros.

    Raises:
        TypeError: If ``samples`` has an invalid type or element, or if
            ``target_length`` is not an ``int`` (booleans are rejected).
        ValueError: If ``samples`` is empty, contains non-finite numbers, or if
            ``target_length < len(samples)``.
    """
    signal = _normalize_signal(samples)
    _require_int(target_length, "target_length")
    if target_length < len(signal):
        raise ValueError(
            f"target_length ({target_length}) must be at least the signal length "
            f"({len(signal)})."
        )
    padding_count = target_length - len(signal)
    return signal + [ComplexNumber(0.0, 0.0)] * padding_count


def zero_pad_to_power_of_two(
    samples: Sequence[SignalSample],
    min_length: int = 1,
) -> list[ComplexNumber]:
    """Pad a signal with trailing zeros to the next power-of-two length.

    The output length is ``next_power_of_two(max(len(samples), min_length))``.

    Args:
        samples: Non-empty sequence of real numbers or :class:`ComplexNumber`
            samples.
        min_length: Minimum required output length before rounding up to a
            power of two. Must be a positive integer. Defaults to ``1``.

    Returns:
        New ``list[ComplexNumber]`` whose length is a power of two at least as
        large as both ``len(samples)`` and ``min_length``.

    Raises:
        TypeError: If ``samples`` has an invalid type or element, or if
            ``min_length`` is not an ``int`` (booleans are rejected).
        ValueError: If ``samples`` is empty, contains non-finite numbers, or if
            ``min_length <= 0``.
    """
    signal = _normalize_signal(samples)
    _require_int(min_length, "min_length")
    if min_length <= 0:
        raise ValueError(
            f"Expected a positive integer for 'min_length', got {min_length!r}."
        )
    target_length = next_power_of_two(max(len(signal), min_length))
    return zero_pad(signal, target_length)
