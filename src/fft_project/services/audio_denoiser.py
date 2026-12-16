"""Layer 2 STFT audio denoising service (zero UI dependencies).

Implements spectral subtraction and Wiener noise-floor gating on top of our
from-scratch Layer 1 :func:`fft_project.core.stft.stft` and
:func:`fft_project.core.stft.istft`.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
import math
import statistics

from fft_project.core.complex_number import ComplexNumber
from fft_project.core.constants import EPSILON, is_power_of_two
from fft_project.core.stft import istft, stft
from fft_project.services.validation import (
    ValidationError,
    validate_audio_signal,
    validate_float_range,
    validate_int_range,
    validate_noise_threshold,
)


@dataclass(frozen=True)
class AudioDenoiseResult:
    """Output of STFT audio denoising along with diagnostic spectral curves.

    Attributes:
        denoised_samples: Reconstructed real audio signal of the same length as
            the input.
        sample_rate: Audio sampling rate in Hz.
        window_size: Power-of-two STFT window length used.
        hop_size: STFT hop stride used.
        input_spectrum_magnitudes: Mean magnitude per positive frequency bin
            ``0..window_size // 2`` of the noisy input.
        output_spectrum_magnitudes: Mean magnitude per positive frequency bin
            ``0..window_size // 2`` of the denoised output.
        estimated_noise_floor: Estimated noise magnitude floor per positive
            frequency bin ``0..window_size // 2``.
        noise_reduction_db: Relative attenuation of suppressed spectral energy
            in decibels (non-negative).
    """

    denoised_samples: list[float]
    sample_rate: int
    window_size: int
    hop_size: int
    input_spectrum_magnitudes: list[float]
    output_spectrum_magnitudes: list[float]
    estimated_noise_floor: list[float]
    noise_reduction_db: float


def _estimate_noise_magnitudes(
    frames: list[list[ComplexNumber]],
    window_size: int,
    hop_size: int,
    noise_reference: Sequence[int | float] | None,
) -> list[float]:
    """Estimate per-bin noise magnitude floor from reference or blind median."""
    if noise_reference is not None:
        ref_samples, _ = validate_audio_signal(noise_reference, min_samples=1)
        ref_frames = stft(ref_samples, window_size=window_size, hop_size=hop_size)
        n_ref = len(ref_frames)
        return [
            math.sqrt(
                sum(frame[k].magnitude() ** 2 for frame in ref_frames) / n_ref
            )
            for k in range(window_size)
        ]

    # Blind broadband floor: median STFT magnitude scaled for complex Gaussian
    # Rayleigh statistics (RMS / median ~= 1.201), avoiding suppression of
    # continuous narrowband tones.
    all_mags = [
        frame[k].magnitude()
        for frame in frames
        for k in range(window_size)
    ]
    median_mag = statistics.median(all_mags)
    floor_mag = 1.201 * median_mag
    return [floor_mag] * window_size


def _compute_gain(
    magnitude: float,
    noise_mag: float,
    strength: float,
    method: str,
    min_gain: float,
) -> float:
    """Compute spectral gain in ``[min_gain, 1.0]`` for a single STFT bin."""
    if magnitude <= EPSILON:
        return min_gain

    scaled_noise = strength * noise_mag
    if method == "spectral_subtraction":
        residual = magnitude - scaled_noise
        if residual <= 0.0:
            return min_gain
        return max(min_gain, residual / magnitude)

    # Wiener filter gain: max(min_gain, (P_noisy - P_noise) / P_noisy)
    signal_power = magnitude * magnitude
    noise_power = scaled_noise * scaled_noise
    if signal_power <= noise_power:
        return min_gain
    return max(min_gain, (signal_power - noise_power) / signal_power)


def denoise_audio(
    samples: Sequence[int | float],
    *,
    sample_rate: int = 44100,
    window_size: int = 256,
    hop_size: int = 64,
    threshold: float = 1.8,
    method: str = "wiener",
    min_gain: float = 0.05,
    noise_reference: Sequence[int | float] | None = None,
) -> AudioDenoiseResult:
    """Suppress background noise in a 1D audio signal via STFT spectral gating.

    Transforms the validated input into the time-frequency domain via
    :func:`fft_project.core.stft.stft`, estimates the noise magnitude floor
    (either blindly via Rayleigh-calibrated spectral median or from an
    explicit ``noise_reference`` segment), applies Wiener filtering or
    magnitude spectral subtraction while preserving noisy phase, and
    reconstructs via weighted overlap-add :func:`fft_project.core.stft.istft`.

    Args:
        samples: Non-empty sequence of finite real audio samples.
        sample_rate: Audio sampling rate in Hz (``1..384000``).
        window_size: Power-of-two STFT window length in ``[4, 4096]``.
            Defaults to ``256``.
        hop_size: STFT hop stride satisfying ``1 <= hop_size < window_size``.
            Defaults to ``64``.
        threshold: Non-negative noise-floor multiplier in ``[0.0, 100.0]``.
            ``0.0`` leaves the signal unmodified. Defaults to ``1.8``.
        method: Attenuation rule, either ``"wiener"`` (default) or
            ``"spectral_subtraction"``.
        min_gain: Floor gain in ``[0.0, 0.5]`` preventing musical-noise zeros.
            Defaults to ``0.05``.
        noise_reference: Optional noise-only audio snippet used to estimate a
            frequency-dependent noise profile.

    Returns:
        :class:`AudioDenoiseResult` containing denoised samples and spectra.

    Raises:
        TypeError: If arguments or sample entries have invalid types.
        ValidationError: If parameters or audio data fail validation.
    """
    signal, validated_rate = validate_audio_signal(samples, sample_rate=sample_rate)
    win = validate_int_range(window_size, "window_size", 4, 4096)
    if not is_power_of_two(win):
        raise ValidationError(
            f"window_size must be a power of two in [4, 4096], got {win}."
        )
    hop = validate_int_range(hop_size, "hop_size", 1, win - 1)
    strength = validate_noise_threshold(threshold)
    floor_gain = validate_float_range(min_gain, "min_gain", 0.0, 0.5)

    if not isinstance(method, str):
        raise TypeError(f"method must be a string, got {type(method).__name__}.")
    mode = method.strip().lower()
    if mode not in {"wiener", "spectral_subtraction"}:
        raise ValidationError(
            f"Unknown denoising method {method!r}. Choose 'wiener' or 'spectral_subtraction'."
        )

    frames = stft(signal, window_size=win, hop_size=hop)
    noise_mags = _estimate_noise_magnitudes(frames, win, hop, noise_reference)

    n_frames = len(frames)
    half_bins = win // 2 + 1
    in_avg = [0.0] * half_bins
    out_avg = [0.0] * half_bins
    total_in_energy = 0.0
    total_out_energy = 0.0

    filtered_frames: list[list[ComplexNumber]] = []
    for frame in frames:
        filtered_frame: list[ComplexNumber] = []
        for k, bin_val in enumerate(frame):
            mag = bin_val.magnitude()
            gain = _compute_gain(mag, noise_mags[k], strength, mode, floor_gain)
            scaled_bin = ComplexNumber(bin_val.real * gain, bin_val.imag * gain)
            filtered_frame.append(scaled_bin)

            if k < half_bins:
                in_avg[k] += mag
                out_avg[k] += mag * gain
            total_in_energy += mag * mag
            total_out_energy += (mag * gain) ** 2
        filtered_frames.append(filtered_frame)

    reconstructed = istft(
        filtered_frames, hop_size=hop, original_length=len(signal)
    )
    denoised = [sample.real for sample in reconstructed]

    if total_in_energy <= EPSILON or total_out_energy <= EPSILON:
        reduction_db = 0.0
    else:
        reduction_db = max(
            0.0, 10.0 * math.log10(total_in_energy / total_out_energy)
        )

    return AudioDenoiseResult(
        denoised_samples=denoised,
        sample_rate=validated_rate,
        window_size=win,
        hop_size=hop,
        input_spectrum_magnitudes=[val / n_frames for val in in_avg],
        output_spectrum_magnitudes=[val / n_frames for val in out_avg],
        estimated_noise_floor=noise_mags[:half_bins],
        noise_reduction_db=reduction_db,
    )
