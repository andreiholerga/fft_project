"""Unit tests for Layer 2 STFT audio denoising service."""

from __future__ import annotations

import math
import random

import pytest

from fft_project.core import approx_equal
from fft_project.services import AudioDenoiseResult, ValidationError, denoise_audio


def _snr_db(clean: list[float], estimate: list[float]) -> float:
    signal_power = sum(c * c for c in clean)
    noise_power = sum((c - e) ** 2 for c, e in zip(clean, estimate, strict=True))
    return 10.0 * math.log10(signal_power / noise_power)


def _make_noisy_tone(
    *,
    sample_rate: int = 8000,
    n_samples: int = 1024,
    noise_std: float = 0.4,
    seed: int = 123,
) -> tuple[list[float], list[float]]:
    rng = random.Random(seed)
    clean = [
        0.8 * math.sin(2.0 * math.pi * 440.0 * i / sample_rate)
        + 0.4 * math.sin(2.0 * math.pi * 1100.0 * i / sample_rate)
        for i in range(n_samples)
    ]
    noisy = [val + rng.gauss(0.0, noise_std) for val in clean]
    return clean, noisy


class TestAudioDenoiserBehavior:
    """SNR improvement and spectral behavior tests for :func:`denoise_audio`."""

    @pytest.mark.parametrize("method", ["wiener", "spectral_subtraction"])
    def test_denoising_improves_snr_on_noisy_tones(self, method: str) -> None:
        clean, noisy = _make_noisy_tone()
        input_snr = _snr_db(clean, noisy)

        result = denoise_audio(
            noisy,
            sample_rate=8000,
            window_size=256,
            hop_size=64,
            threshold=1.8,
            method=method,
        )
        assert isinstance(result, AudioDenoiseResult)
        assert len(result.denoised_samples) == len(clean)
        assert result.sample_rate == 8000
        assert result.window_size == 256
        assert result.hop_size == 64
        assert len(result.input_spectrum_magnitudes) == 129
        assert len(result.output_spectrum_magnitudes) == 129
        assert len(result.estimated_noise_floor) == 129
        assert result.noise_reduction_db > 0.0

        output_snr = _snr_db(clean, result.denoised_samples)
        assert output_snr > input_snr + 4.0

    def test_explicit_noise_reference_removes_colored_hum(self) -> None:
        sr = 8000
        n = 1024
        clean = [0.7 * math.sin(2.0 * math.pi * 1000.0 * i / sr) for i in range(n)]
        hum_only = [0.5 * math.sin(2.0 * math.pi * 125.0 * i / sr) for i in range(512)]
        noisy = [
            clean[i] + 0.5 * math.sin(2.0 * math.pi * 125.0 * i / sr)
            for i in range(n)
        ]

        result = denoise_audio(
            noisy,
            sample_rate=sr,
            window_size=128,
            hop_size=32,
            threshold=1.5,
            method="wiener",
            noise_reference=hum_only,
        )
        assert _snr_db(clean, result.denoised_samples) > _snr_db(clean, noisy) + 6.0

    def test_zero_threshold_and_silent_signal_edge_cases(self) -> None:
        clean, _ = _make_noisy_tone(n_samples=256, noise_std=0.0)
        passthrough = denoise_audio(
            clean,
            sample_rate=8000,
            window_size=64,
            hop_size=16,
            threshold=0.0,
        )
        for expected, actual in zip(clean, passthrough.denoised_samples, strict=True):
            assert approx_equal(expected, actual, tolerance=1e-7)

        # All-zero input exercises EPSILON magnitude / zero-energy guard cleanly
        zeros = [0.0] * 128
        silent_res = denoise_audio(zeros, sample_rate=8000, window_size=32, hop_size=8)
        assert silent_res.noise_reduction_db == 0.0
        assert all(approx_equal(x, 0.0) for x in silent_res.denoised_samples)

        # Zero min_gain with zeroed output energy also guards log10 denominator
        quiet_tone = [1e-12 * math.sin(0.5 * i) for i in range(64)]
        zeroed = denoise_audio(
            quiet_tone,
            sample_rate=8000,
            window_size=32,
            hop_size=8,
            threshold=10.0,
            min_gain=0.0,
            noise_reference=[1.0] * 32,
        )
        assert zeroed.noise_reduction_db == 0.0


class TestAudioDenoiserValidation:
    """Validation error handling tests for :func:`denoise_audio`."""

    def test_rejects_invalid_parameters(self) -> None:
        valid = [0.1, -0.2, 0.3, -0.1] * 8
        with pytest.raises(ValidationError, match="window_size must be a power of two"):
            denoise_audio(valid, window_size=12)
        with pytest.raises(ValidationError, match="hop_size must be between 1 and 15"):
            denoise_audio(valid, window_size=16, hop_size=16)
        with pytest.raises(ValidationError, match="min_gain must lie in"):
            denoise_audio(valid, window_size=16, hop_size=4, min_gain=0.8)
        with pytest.raises(TypeError, match="method must be a string"):
            denoise_audio(valid, method=123)  # type: ignore[arg-type]
        with pytest.raises(ValidationError, match="Unknown denoising method"):
            denoise_audio(valid, method="wavelet")
        with pytest.raises(ValidationError, match="Audio signal must contain"):
            denoise_audio([])
