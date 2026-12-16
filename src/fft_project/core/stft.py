"""Short-Time Fourier Transform (STFT) and overlap-add ISTFT (Layer 1).

Built strictly on top of our from-scratch 1D Cooley-Tukey :func:`fft` and
:func:`ifft` using a periodic Hann analysis/synthesis window and weighted
overlap-add (WOLA) reconstruction.
"""

from __future__ import annotations

from collections.abc import Sequence
import math

from fft_project.core.complex_number import ComplexNumber
from fft_project.core.constants import _require_int, is_power_of_two
from fft_project.core.dft import SignalSample, _normalize_signal
from fft_project.core.fft import fft, ifft


def hann_window(window_size: int) -> list[float]:
    """Generate a periodic Hann window of length ``window_size``.

    Computes ``w[n] = 0.5 * (1 - cos(2 * pi * n / window_size))`` for
    ``n = 0, ..., window_size - 1``. The periodic definition satisfies the
    constant overlap-add (COLA) condition for standard hop sizes.

    Args:
        window_size: Integer window length ``>= 2``.

    Returns:
        Window coefficients as ``list[float]`` of length ``window_size``.

    Raises:
        TypeError: If ``window_size`` is not an ``int`` (booleans rejected).
        ValueError: If ``window_size < 2``.
    """
    _require_int(window_size, "window_size")
    if window_size < 2:
        raise ValueError(
            f"Expected window_size >= 2 for hann_window, got {window_size!r}."
        )
    factor = 2.0 * math.pi / window_size
    return [0.5 * (1.0 - math.cos(factor * n)) for n in range(window_size)]


def _validate_stft_params(window_size: int, hop_size: int) -> None:
    """Validate ``window_size`` and ``hop_size`` for STFT/ISTFT."""
    _require_int(window_size, "window_size")
    _require_int(hop_size, "hop_size")
    if window_size < 2 or not is_power_of_two(window_size):
        raise ValueError(
            f"window_size must be a power of two >= 2, got {window_size!r}."
        )
    if hop_size <= 0 or hop_size >= window_size:
        raise ValueError(
            f"hop_size must satisfy 1 <= hop_size < window_size ({window_size}), "
            f"got {hop_size!r}."
        )


def stft(
    samples: Sequence[SignalSample],
    window_size: int = 256,
    hop_size: int = 128,
) -> list[list[ComplexNumber]]:
    """Compute the centered Short-Time Fourier Transform using our 1D FFT.

    Zero-pads the signal symmetrically by ``window_size // 2`` (plus trailing
    zeros to complete the final frame) so that boundary samples receive full
    overlap coverage for perfect overlap-add reconstruction.

    Args:
        samples: Non-empty sequence of real numbers or :class:`ComplexNumber`
            time-domain samples.
        window_size: Power-of-two FFT frame length ``>= 2``. Defaults to ``256``.
        hop_size: Frame stride satisfying ``1 <= hop_size < window_size``.
            Defaults to ``128``.

    Returns:
        List of frequency frames ``list[list[ComplexNumber]]``, where each frame
        has length ``window_size``.

    Raises:
        TypeError: If ``samples``, ``window_size``, or ``hop_size`` has an
            invalid type.
        ValueError: If ``samples`` is empty/non-finite or window/hop sizes are
            out of range.
    """
    signal = _normalize_signal(samples)
    _validate_stft_params(window_size, hop_size)

    window = hann_window(window_size)
    left_pad = window_size // 2
    min_padded_len = left_pad + len(signal) + left_pad
    n_frames = 1 + math.ceil(max(0, min_padded_len - window_size) / hop_size)
    total_padded_len = (n_frames - 1) * hop_size + window_size
    right_pad = total_padded_len - left_pad - len(signal)

    zero = ComplexNumber(0.0, 0.0)
    padded = [zero] * left_pad + signal + [zero] * right_pad

    frames: list[list[ComplexNumber]] = []
    for frame_idx in range(n_frames):
        start = frame_idx * hop_size
        windowed = [
            ComplexNumber(
                padded[start + n].real * window[n],
                padded[start + n].imag * window[n],
            )
            for n in range(window_size)
        ]
        frames.append(fft(windowed))
    return frames


def istft(
    spectrogram: Sequence[Sequence[SignalSample]],
    hop_size: int = 128,
    original_length: int | None = None,
) -> list[ComplexNumber]:
    """Reconstruct a signal from its STFT frames via weighted overlap-add.

    Applies :func:`ifft` to each spectral frame, multiplies by the synthesis
    Hann window, accumulates overlapping frames, normalizes by the squared-window
    sum, and trims the symmetric STFT boundary padding.

    Args:
        spectrogram: Non-empty sequence of equal-length frequency frames
            produced by :func:`stft`. Each frame must have power-of-two length
            ``>= 2``.
        hop_size: Frame stride matching the forward :func:`stft` call,
            satisfying ``1 <= hop_size < window_size``. Defaults to ``128``.
        original_length: Optional exact target length to slice after removing
            left padding. When ``None``, removes ``window_size // 2`` samples
            from both ends.

    Returns:
        Reconstructed complex time-domain signal as ``list[ComplexNumber]``.

    Raises:
        TypeError: If ``spectrogram``, ``hop_size``, or ``original_length`` has
            an invalid type.
        ValueError: If ``spectrogram`` is empty, has jagged/non-power-of-two
            frames, contains non-finite values, or ``hop_size`` /
            ``original_length`` is out of bounds.
    """
    if isinstance(spectrogram, (str, bytes, bytearray)) or not isinstance(
        spectrogram, Sequence
    ):
        raise TypeError(
            f"Expected a sequence of spectral frames, got {type(spectrogram).__name__}."
        )
    if len(spectrogram) == 0:
        raise ValueError("Spectrogram must contain at least one frame.")

    frames: list[list[ComplexNumber]] = []
    window_size: int | None = None
    for frame_idx, frame in enumerate(spectrogram):
        normalized_frame = _normalize_signal(frame)
        if window_size is None:
            window_size = len(normalized_frame)
        elif len(normalized_frame) != window_size:
            raise ValueError(
                f"All spectrogram frames must have equal length: frame 0 has "
                f"{window_size} bins, but frame {frame_idx} has {len(normalized_frame)}."
            )
        frames.append(normalized_frame)

    assert window_size is not None  # guaranteed since len(spectrogram) > 0
    _validate_stft_params(window_size, hop_size)

    left_pad = window_size // 2
    total_padded_len = (len(frames) - 1) * hop_size + window_size
    if original_length is not None:
        _require_int(original_length, "original_length")
        if original_length <= 0:
            raise ValueError(
                f"Expected a positive integer for 'original_length', got {original_length!r}."
            )
        if left_pad + original_length > total_padded_len:
            raise ValueError(
                f"original_length ({original_length}) exceeds reconstructed "
                f"capacity ({total_padded_len - left_pad})."
            )

    window = hann_window(window_size)
    accum_real = [0.0] * total_padded_len
    accum_imag = [0.0] * total_padded_len
    weight_sum = [0.0] * total_padded_len

    for frame_idx, freq_frame in enumerate(frames):
        time_frame = ifft(freq_frame)
        start = frame_idx * hop_size
        for n in range(window_size):
            w = window[n]
            pos = start + n
            accum_real[pos] += time_frame[n].real * w
            accum_imag[pos] += time_frame[n].imag * w
            weight_sum[pos] += w * w

    end_index = (
        left_pad + original_length
        if original_length is not None
        else total_padded_len - left_pad
    )
    if end_index <= left_pad:
        raise ValueError(
            "Spectrogram does not contain enough frames to reconstruct without original_length."
        )

    reconstructed: list[ComplexNumber] = []
    for pos in range(left_pad, end_index):
        denom = weight_sum[pos]
        reconstructed.append(
            ComplexNumber(accum_real[pos] / denom, accum_imag[pos] / denom)
        )
    return reconstructed
