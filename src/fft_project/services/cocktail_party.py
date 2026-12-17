"""Layer 2 Cocktail Party source separation service (zero UI dependencies).

Implements two FFT/STFT-based source isolation methods built strictly on top
of our Layer 1 :func:`fft_project.core.stft.stft` and
:func:`fft_project.core.stft.istft`:

1. **Stereo DUET Time-Frequency Masking** (:func:`separate_stereo_sources`):
   Clusters inter-channel level differences across active time-frequency bins
   and applies soft Wiener masks to isolate individual spatial sources.
2. **Mono STFT Non-Negative Matrix Factorization** (:func:`separate_mono_sources`):
   Factorizes the STFT magnitude spectrogram ``V ~= W @ H`` via multiplicative
   updates into spectral bases ``W`` and temporal activations ``H``, then
   reconstructs each component via soft TF masking.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
import math
import random

from fft_project.core.complex_number import ComplexNumber
from fft_project.core.constants import EPSILON, is_power_of_two
from fft_project.core.stft import istft, stft
from fft_project.services.validation import (
    ValidationError,
    validate_audio_signal,
    validate_int_range,
)


@dataclass(frozen=True)
class SourceSeparationResult:
    """Separated audio tracks and spectral summaries for Cocktail Party isolation.

    Attributes:
        sources: List of isolated mono audio signals (each matching input length).
        sample_rate: Audio sampling rate in Hz.
        method: Separation algorithm identifier (``"duet_stereo"`` or ``"nmf_mono"``).
        mix_spectrogram: Magnitude spectrogram (``frames x positive_bins``) of
            the input mixture.
        source_spectrograms: Magnitude spectrograms for each isolated source.
    """

    sources: list[list[float]]
    sample_rate: int
    method: str
    mix_spectrogram: list[list[float]]
    source_spectrograms: list[list[list[float]]]


def _validate_stft_grid(window_size: int, hop_size: int) -> tuple[int, int]:
    """Validate power-of-two STFT window and hop stride."""
    win = validate_int_range(window_size, "window_size", 4, 4096)
    if not is_power_of_two(win):
        raise ValidationError(
            f"window_size must be a power of two in [4, 4096], got {win}."
        )
    hop = validate_int_range(hop_size, "hop_size", 1, win - 1)
    return win, hop


def _positive_magnitudes(
    frames: list[list[ComplexNumber]],
    half_bins: int,
) -> list[list[float]]:
    """Extract non-negative magnitudes for bins ``0..half_bins - 1``."""
    return [[frame[k].magnitude() for k in range(half_bins)] for frame in frames]


def _apply_symmetric_masks(
    base_frames: list[list[ComplexNumber]],
    positive_masks: list[list[list[float]]],
    window_size: int,
) -> list[list[list[ComplexNumber]]]:
    """Apply positive-frequency masks symmetrically across conjugate FFT bins."""
    n_sources = len(positive_masks)
    n_frames = len(base_frames)
    half_bins = window_size // 2 + 1
    masked_all: list[list[list[ComplexNumber]]] = []

    for src_idx in range(n_sources):
        src_frames: list[list[ComplexNumber]] = []
        mask = positive_masks[src_idx]
        for f_idx in range(n_frames):
            frame = base_frames[f_idx]
            out_frame: list[ComplexNumber] = []
            for k in range(window_size):
                pos_k = k if k < half_bins else window_size - k
                gain = mask[f_idx][pos_k]
                out_frame.append(
                    ComplexNumber(frame[k].real * gain, frame[k].imag * gain)
                )
            src_frames.append(out_frame)
        masked_all.append(src_frames)
    return masked_all


def _cluster_pan_centroids(
    features: list[tuple[float, float]],
    num_sources: int,
) -> list[float]:
    """Run energy-weighted 1D k-means over inter-channel pan features."""
    if not features:
        return [
            -1.0 + 2.0 * i / max(1, num_sources - 1)
            for i in range(num_sources)
        ]

    # Deterministic spread initialization across observed pan range
    pans = sorted(p for p, _ in features)
    p_min, p_max = pans[0], pans[-1]
    if p_max - p_min <= EPSILON:
        return [p_min] * num_sources

    centroids = [
        p_min + (p_max - p_min) * (i + 0.5) / num_sources
        for i in range(num_sources)
    ]

    for _ in range(12):
        weighted_sums = [0.0] * num_sources
        weight_totals = [0.0] * num_sources
        for pan, weight in features:
            best_idx = min(
                range(num_sources), key=lambda c_idx: abs(pan - centroids[c_idx])
            )
            weighted_sums[best_idx] += pan * weight
            weight_totals[best_idx] += weight

        for c_idx in range(num_sources):
            if weight_totals[c_idx] > EPSILON:
                centroids[c_idx] = weighted_sums[c_idx] / weight_totals[c_idx]

    return sorted(centroids, reverse=True)


def separate_stereo_sources(
    left_channel: Sequence[int | float],
    right_channel: Sequence[int | float],
    *,
    sample_rate: int = 44100,
    num_sources: int = 2,
    window_size: int = 256,
    hop_size: int = 64,
    sharpness: float = 6.0,
) -> SourceSeparationResult:
    """Isolate spatial audio sources from a stereo mixture via DUET TF masking.

    Computes the STFT of both microphone channels, estimates each source's
    spatial panning signature ``(|L| - |R|) / (|L| + |R| + eps)`` via
    energy-weighted clustering, and applies normalized soft Gaussian masks in
    the time-frequency domain before overlap-add :func:`istft` reconstruction.

    Args:
        left_channel: Left microphone signal samples.
        right_channel: Right microphone signal samples (same length as left).
        sample_rate: Sampling rate in Hz (``1..384000``).
        num_sources: Number of sources to isolate in ``[2, 6]``. Defaults to ``2``.
        window_size: Power-of-two STFT window length in ``[4, 4096]``.
        hop_size: STFT hop stride satisfying ``1 <= hop_size < window_size``.
        sharpness: Mask selectivity exponent/precision in ``[0.5, 50.0]``.

    Returns:
        :class:`SourceSeparationResult` ordered from left-most to right-most
        spatial centroid.

    Raises:
        TypeError: If inputs have invalid types.
        ValidationError: If channels differ in length or parameters fail bounds.
    """
    left, rate = validate_audio_signal(left_channel, sample_rate=sample_rate)
    right, _ = validate_audio_signal(right_channel, sample_rate=rate)
    if len(left) != len(right):
        raise ValidationError(
            f"Stereo channels must have matching length ({len(left)} vs {len(right)})."
        )
    k_sources = validate_int_range(num_sources, "num_sources", 2, 6)
    win, hop = _validate_stft_grid(window_size, hop_size)
    if isinstance(sharpness, bool) or not isinstance(sharpness, (int, float)):
        raise TypeError(f"sharpness must be a real number, got {type(sharpness).__name__}.")
    if not math.isfinite(sharpness) or sharpness < 0.5 or sharpness > 50.0:
        raise ValidationError(
            f"sharpness must lie in [0.5, 50.0], got {sharpness!r}."
        )
    beta = float(sharpness)

    frames_l = stft(left, window_size=win, hop_size=hop)
    frames_r = stft(right, window_size=win, hop_size=hop)
    n_frames = len(frames_l)
    half_bins = win // 2 + 1

    # Average mix frames serve as phase/amplitude base for reconstruction.
    mix_frames = [
        [
            ComplexNumber(
                0.5 * (frames_l[f][k].real + frames_r[f][k].real),
                0.5 * (frames_l[f][k].imag + frames_r[f][k].imag),
            )
            for k in range(win)
        ]
        for f in range(n_frames)
    ]

    features: list[tuple[float, float]] = []
    pans: list[list[float]] = []
    for f_idx in range(n_frames):
        pan_row: list[float] = []
        for k in range(half_bins):
            mag_l = frames_l[f_idx][k].magnitude()
            mag_r = frames_r[f_idx][k].magnitude()
            denom = mag_l + mag_r
            pan = (mag_l - mag_r) / denom if denom > EPSILON else 0.0
            pan_row.append(pan)
            energy = mag_l * mag_l + mag_r * mag_r
            if energy > 1e-6:
                features.append((pan, energy))
        pans.append(pan_row)

    centroids = _cluster_pan_centroids(features, k_sources)
    positive_masks: list[list[list[float]]] = [
        [[0.0] * half_bins for _ in range(n_frames)] for _ in range(k_sources)
    ]
    for f_idx in range(n_frames):
        for k in range(half_bins):
            pan = pans[f_idx][k]
            scores = [
                math.exp(-beta * ((pan - c) ** 2)) for c in centroids
            ]
            score_sum = sum(scores)
            for s_idx in range(k_sources):
                positive_masks[s_idx][f_idx][k] = scores[s_idx] / score_sum

    masked_frames = _apply_symmetric_masks(mix_frames, positive_masks, win)
    sources = [
        [sample.real for sample in istft(sf, hop_size=hop, original_length=len(left))]
        for sf in masked_frames
    ]

    return SourceSeparationResult(
        sources=sources,
        sample_rate=rate,
        method="duet_stereo",
        mix_spectrogram=_positive_magnitudes(mix_frames, half_bins),
        source_spectrograms=[_positive_magnitudes(sf, half_bins) for sf in masked_frames],
    )


def separate_mono_sources(
    samples: Sequence[int | float],
    *,
    sample_rate: int = 44100,
    num_sources: int = 2,
    window_size: int = 256,
    hop_size: int = 64,
    iterations: int = 30,
    seed: int = 42,
) -> SourceSeparationResult:
    """Isolate underlying components from a mono mixture via STFT NMF masking.

    Factorizes the STFT magnitude spectrogram ``V`` into ``num_sources``
    non-negative spectral bases ``W`` and activation envelopes ``H`` using
    multiplicative divergence updates, then reconstructs each source via soft
    Wiener masks and :func:`istft`.

    Args:
        samples: Non-empty mono mixture audio signal.
        sample_rate: Sampling rate in Hz (``1..384000``).
        num_sources: Number of latent sources in ``[2, 6]``. Defaults to ``2``.
        window_size: Power-of-two STFT window length in ``[4, 4096]``.
        hop_size: STFT hop stride satisfying ``1 <= hop_size < window_size``.
        iterations: Number of NMF multiplicative update steps in ``[1, 200]``.
        seed: PRNG seed for deterministic initialization.

    Returns:
        :class:`SourceSeparationResult` sorted by descending reconstructed RMS energy.
    """
    signal, rate = validate_audio_signal(samples, sample_rate=sample_rate)
    k_sources = validate_int_range(num_sources, "num_sources", 2, 6)
    win, hop = _validate_stft_grid(window_size, hop_size)
    n_iter = validate_int_range(iterations, "iterations", 1, 200)
    seed_val = validate_int_range(seed, "seed", -2**31, 2**31 - 1)

    frames = stft(signal, window_size=win, hop_size=hop)
    n_frames = len(frames)
    half_bins = win // 2 + 1
    v_mat = _positive_magnitudes(frames, half_bins)  # [n_frames][half_bins]

    rng = random.Random(seed_val)
    # W[bin][src], H[src][frame]
    w_mat = [
        [0.1 + rng.random() for _ in range(k_sources)] for _ in range(half_bins)
    ]
    h_mat = [
        [0.1 + rng.random() for _ in range(n_frames)] for _ in range(k_sources)
    ]

    eps = 1e-12
    for _ in range(n_iter):
        # Compute WH[t][f]
        wh = [
            [
                sum(w_mat[f][s] * h_mat[s][t] for s in range(k_sources)) + eps
                for f in range(half_bins)
            ]
            for t in range(n_frames)
        ]

        # Update H[s][t]
        for s in range(k_sources):
            for t in range(n_frames):
                num = sum(w_mat[f][s] * v_mat[t][f] / wh[t][f] for f in range(half_bins))
                den = sum(w_mat[f][s] for f in range(half_bins)) + eps
                h_mat[s][t] *= num / den

        # Recompute WH after H update
        wh = [
            [
                sum(w_mat[f][s] * h_mat[s][t] for s in range(k_sources)) + eps
                for f in range(half_bins)
            ]
            for t in range(n_frames)
        ]

        # Update W[f][s] and normalize each spectral column
        for s in range(k_sources):
            col_sum = 0.0
            for f in range(half_bins):
                num = sum(v_mat[t][f] * h_mat[s][t] / wh[t][f] for t in range(n_frames))
                den = sum(h_mat[s][t] for t in range(n_frames)) + eps
                w_mat[f][s] *= num / den
                col_sum += w_mat[f][s]
            if col_sum > eps:
                for f in range(half_bins):
                    w_mat[f][s] /= col_sum
                for t in range(n_frames):
                    h_mat[s][t] *= col_sum

    positive_masks: list[list[list[float]]] = [
        [[0.0] * half_bins for _ in range(n_frames)] for _ in range(k_sources)
    ]
    for t in range(n_frames):
        for f in range(half_bins):
            energies = [(w_mat[f][s] * h_mat[s][t]) ** 2 for s in range(k_sources)]
            total = sum(energies)
            if total <= eps:
                share = 1.0 / k_sources
                for s in range(k_sources):
                    positive_masks[s][t][f] = share
            else:
                for s in range(k_sources):
                    positive_masks[s][t][f] = energies[s] / total

    masked_frames = _apply_symmetric_masks(frames, positive_masks, win)
    sources = [
        [sample.real for sample in istft(sf, hop_size=hop, original_length=len(signal))]
        for sf in masked_frames
    ]

    # Sort descending by RMS energy for deterministic component ordering
    order = sorted(
        range(k_sources),
        key=lambda idx: sum(x * x for x in sources[idx]),
        reverse=True,
    )
    return SourceSeparationResult(
        sources=[sources[idx] for idx in order],
        sample_rate=rate,
        method="nmf_mono",
        mix_spectrogram=v_mat,
        source_spectrograms=[
            _positive_magnitudes(masked_frames[idx], half_bins) for idx in order
        ],
    )


def compute_correlation(
    signal_a: Sequence[int | float],
    signal_b: Sequence[int | float],
) -> float:
    """Compute absolute Pearson correlation in ``[0.0, 1.0]`` between two signals."""
    a, _ = validate_audio_signal(signal_a)
    b, _ = validate_audio_signal(signal_b)
    if len(a) != len(b):
        raise ValidationError(
            f"Signals must have identical length ({len(a)} vs {len(b)})."
        )
    mean_a = sum(a) / len(a)
    mean_b = sum(b) / len(b)
    cov = sum((x - mean_a) * (y - mean_b) for x, y in zip(a, b, strict=True))
    var_a = sum((x - mean_a) ** 2 for x in a)
    var_b = sum((y - mean_b) ** 2 for y in b)
    denom = math.sqrt(var_a * var_b)
    if denom <= EPSILON:
        return 0.0
    return min(1.0, abs(cov / denom))
