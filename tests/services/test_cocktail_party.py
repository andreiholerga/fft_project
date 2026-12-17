"""Unit tests for Layer 2 Cocktail Party source separation service."""

from __future__ import annotations

import math

import pytest

from fft_project.services import (
    SourceSeparationResult,
    ValidationError,
    compute_correlation,
    generate_cocktail_party_demo,
    separate_mono_sources,
    separate_stereo_sources,
)
from fft_project.services.cocktail_party import _cluster_pan_centroids


class TestStereoDuetSeparation:
    """Separation quality tests for :func:`separate_stereo_sources`."""

    def test_isolates_two_spatial_sources_from_cocktail_demo(self) -> None:
        left_mix, right_mix, s1, s2, sr = generate_cocktail_party_demo(
            duration_seconds=0.35, sample_rate=8000, seed=42
        )
        result = separate_stereo_sources(
            left_mix,
            right_mix,
            sample_rate=sr,
            num_sources=2,
            window_size=256,
            hop_size=64,
            sharpness=8.0,
        )
        assert isinstance(result, SourceSeparationResult)
        assert result.method == "duet_stereo"
        assert result.sample_rate == sr
        assert len(result.sources) == 2
        assert len(result.sources[0]) == len(left_mix)
        assert len(result.sources[1]) == len(right_mix)
        assert len(result.mix_spectrogram) == len(result.source_spectrograms[0])

        # Left-dominant estimate correlates strongly with s1 and weakly with s2;
        # right-dominant estimate correlates strongly with s2 and weakly with s1.
        est_left, est_right = result.sources
        corr_l_s1 = compute_correlation(est_left, s1)
        corr_l_s2 = compute_correlation(est_left, s2)
        corr_r_s2 = compute_correlation(est_right, s2)
        corr_r_s1 = compute_correlation(est_right, s1)
        assert corr_l_s1 > 0.85
        assert corr_l_s1 > corr_l_s2 + 0.5
        assert corr_r_s2 > 0.85
        assert corr_r_s2 > corr_r_s1 + 0.5

    def test_stereo_edge_cases_silent_and_identical_pan(self) -> None:
        # Silent stereo channels -> empty active features branch
        silent = [0.0] * 128
        res_silent = separate_stereo_sources(
            silent, silent, sample_rate=8000, window_size=32, hop_size=16
        )
        assert len(res_silent.sources) == 2

        # Identical channels -> zero pan spread (p_max - p_min <= EPSILON)
        mono = [0.6 * math.sin(2.0 * math.pi * 400.0 * i / 8000) for i in range(256)]
        res_mono_pan = separate_stereo_sources(
            mono, mono, sample_rate=8000, window_size=64, hop_size=32
        )
        assert len(res_mono_pan.sources) == 2

        # Empty-cluster guard in 1D pan k-means retains initial centroid
        centroids = _cluster_pan_centroids([(-1.0, 1.0), (1.0, 1.0)], 3)
        assert len(centroids) == 3


class TestMonoNmfSeparation:
    """Separation quality tests for :func:`separate_mono_sources`."""

    def test_isolates_two_spectrally_and_temporally_distinct_sources(self) -> None:
        sr = 8000
        n = 2048
        # Source A: low tone active mainly in first half
        src_a = [
            (0.8 if i < n // 2 else 0.05) * math.sin(2.0 * math.pi * 300.0 * i / sr)
            for i in range(n)
        ]
        # Source B: high tone active mainly in second half
        src_b = [
            (0.05 if i < n // 2 else 0.7) * math.sin(2.0 * math.pi * 1400.0 * i / sr)
            for i in range(n)
        ]
        mix = [a + b for a, b in zip(src_a, src_b, strict=True)]

        result = separate_mono_sources(
            mix,
            sample_rate=sr,
            num_sources=2,
            window_size=128,
            hop_size=64,
            iterations=25,
            seed=7,
        )
        assert result.method == "nmf_mono"
        assert len(result.sources) == 2
        assert len(result.sources[0]) == n

        # Match separated components to ground truth by best correlation assignment
        est0, est1 = result.sources
        direct_score = compute_correlation(est0, src_a) + compute_correlation(est1, src_b)
        swapped_score = compute_correlation(est0, src_b) + compute_correlation(est1, src_a)
        best_a, best_b = (est0, est1) if direct_score >= swapped_score else (est1, est0)
        assert compute_correlation(best_a, src_a) > 0.85
        assert compute_correlation(best_b, src_b) > 0.85
        assert compute_correlation(best_a, src_b) < 0.35

    def test_mono_nmf_handles_silent_signal(self) -> None:
        res = separate_mono_sources(
            [0.0] * 128,
            sample_rate=8000,
            num_sources=2,
            window_size=32,
            hop_size=16,
            iterations=5,
        )
        assert len(res.sources) == 2
        assert compute_correlation([0.0] * 10, [1.0] * 10) == 0.0


class TestCocktailPartyValidation:
    """Input validation error handling tests for Cocktail Party service."""

    def test_rejects_invalid_inputs(self) -> None:
        valid = [0.1, -0.2, 0.3, -0.4] * 8
        with pytest.raises(ValidationError, match="matching length"):
            separate_stereo_sources(valid, valid[:-1])
        with pytest.raises(ValidationError, match="num_sources must be between 2 and 6"):
            separate_stereo_sources(valid, valid, num_sources=1)
        with pytest.raises(ValidationError, match="window_size must be a power of two"):
            separate_stereo_sources(valid, valid, window_size=10)
        with pytest.raises(ValidationError, match="hop_size must be between 1 and 15"):
            separate_stereo_sources(valid, valid, window_size=16, hop_size=16)
        with pytest.raises(TypeError, match="sharpness must be a real number"):
            separate_stereo_sources(valid, valid, sharpness=True)
        with pytest.raises(ValidationError, match="sharpness must lie in"):
            separate_stereo_sources(valid, valid, sharpness=0.1)

        with pytest.raises(ValidationError, match="iterations must be between 1 and 200"):
            separate_mono_sources(valid, iterations=0)
        with pytest.raises(ValidationError, match="Signals must have identical length"):
            compute_correlation([1.0, 2.0], [1.0])
