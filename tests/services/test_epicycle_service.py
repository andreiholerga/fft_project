"""Unit tests for Layer 2 Fourier Series Epicycle & 1D Heat Equation service."""

from __future__ import annotations

import math

import pytest

from fft_project.core import ComplexNumber, approx_equal
from fft_project.services import (
    EpicycleFrame,
    EpicycleTerm,
    HeatEquationState,
    ValidationError,
    compute_epicycles,
    default_heat_profile,
    evaluate_epicycle_frame,
    extract_epicycles_from_image,
    sample_contour_preset,
    solve_heat_equation_1d,
    trace_epicycle_path,
)


class TestEpicycleDecompositionAndEvaluation:
    """Tests for Fourier epicycle calculation, sorting, and curve tracing."""

    def test_circle_produces_single_dominant_harmonic_sorted_first(self) -> None:
        # Pure unit circle centered at (2, -3) sampled at 32 points
        circle = [
            ComplexNumber(
                2.0 + 3.0 * math.cos(2.0 * math.pi * k / 32),
                -3.0 + 3.0 * math.sin(2.0 * math.pi * k / 32),
            )
            for k in range(32)
        ]
        terms_centered = compute_epicycles(circle, num_samples=32, center=True)
        assert len(terms_centered) == 32
        # Sorted descending by amplitude: n = +1 has radius 3.0
        assert terms_centered[0].frequency == 1
        assert approx_equal(terms_centered[0].amplitude, 3.0, tolerance=1e-7)
        for i in range(len(terms_centered) - 1):
            assert terms_centered[i].amplitude >= terms_centered[i + 1].amplitude - 1e-12

        # Uncentered retains the DC offset (2 - 3i)
        terms_uncentered = compute_epicycles(circle, num_samples=32, center=False)
        dc_term = next(term for term in terms_uncentered if term.frequency == 0)
        assert dc_term.coefficient.approx_equal(ComplexNumber(2.0, -3.0), tolerance=1e-7)

    def test_exact_round_trip_and_truncated_harmonics_approximation(self) -> None:
        preset = sample_contour_preset("square", num_points=64)
        all_terms = compute_epicycles(preset, num_samples=64, center=False)
        reconstructed = trace_epicycle_path(all_terms, num_steps=64)

        assert len(reconstructed) == 64
        for expected, actual in zip(preset, reconstructed, strict=True):
            assert actual.approx_equal(expected, tolerance=1e-7)

        # Truncating to 16 harmonics preserves key shape while reducing circle count
        few_terms = compute_epicycles(
            preset, num_samples=64, max_harmonics=16, center=True
        )
        assert len(few_terms) == 16
        frame = evaluate_epicycle_frame(few_terms, 0.25)
        assert isinstance(frame, EpicycleFrame)
        assert len(frame.vectors) == 16
        assert frame.vectors[0][0] == ComplexNumber(0.0, 0.0)
        assert frame.vectors[-1][1] == frame.tip

    def test_extract_epicycles_from_black_on_white_image(self) -> None:
        img = [[255] * 8 for _ in range(8)]
        for r in range(2, 6):
            for c in range(2, 6):
                img[r][c] = 0

        contour, terms = extract_epicycles_from_image(
            img, threshold=128.0, num_samples=32, max_harmonics=16
        )
        assert len(contour) == 12  # perimeter of 4x4 filled block
        assert len(terms) == 16
        traced = trace_epicycle_path(terms, num_steps=32)
        assert len(traced) == 32

    @pytest.mark.parametrize("preset_name", ["star", "heart", "square"])
    def test_builtin_contour_presets_generate_valid_contours(
        self, preset_name: str
    ) -> None:
        pts = sample_contour_preset(preset_name, num_points=32)
        assert len(pts) == 32
        assert all(isinstance(pt, ComplexNumber) for pt in pts)


class TestHeatEquation1d:
    """Tests for :func:`default_heat_profile` and :func:`solve_heat_equation_1d`."""

    def test_heat_diffusion_conserves_mean_and_decays_high_frequencies(self) -> None:
        initial = default_heat_profile(64)
        mean_initial = sum(initial) / len(initial)
        state = solve_heat_equation_1d(
            initial, [0.0, 0.05, 0.5, 5.0], diffusivity=0.05
        )
        assert isinstance(state, HeatEquationState)
        assert len(state.x_coords) == 64
        assert state.times == [0.0, 0.05, 0.5, 5.0]
        assert len(state.snapshots) == 4

        # t=0 matches initial profile
        for expected, actual in zip(initial, state.snapshots[0], strict=True):
            assert approx_equal(expected, actual, tolerance=1e-8)

        # Total heat (mean temperature) is conserved at all times
        for snap in state.snapshots:
            assert approx_equal(sum(snap) / len(snap), mean_initial, tolerance=1e-8)

        # Variance (and high-frequency mode amplitudes) decay monotonically as heat spreads
        variances = [
            sum((u - mean_initial) ** 2 for u in snap) / len(snap)
            for snap in state.snapshots
        ]
        assert variances[0] > variances[1] > variances[2] > variances[3]
        assert state.mode_amplitudes[0][5] > state.mode_amplitudes[1][5]


class TestEpicycleAndHeatValidation:
    """Validation error handling tests for Layer 2 epicycle & heat services."""

    def test_epicycle_validation_errors(self) -> None:
        pts = [(0.0, 0.0), (1.0, 0.0), (1.0, 1.0)]
        with pytest.raises(ValidationError, match="power of two"):
            compute_epicycles(pts, num_samples=12)
        with pytest.raises(TypeError, match="center must be a bool"):
            compute_epicycles(pts, num_samples=8, center="yes")  # type: ignore[arg-type]
        with pytest.raises(ValidationError, match="between 1 and 8"):
            compute_epicycles(pts, num_samples=8, max_harmonics=16)

        with pytest.raises(TypeError, match="terms must be a sequence"):
            evaluate_epicycle_frame("bad", 0.0)  # type: ignore[arg-type]
        with pytest.raises(ValidationError, match="at least one EpicycleTerm"):
            evaluate_epicycle_frame([], 0.0)
        with pytest.raises(TypeError, match="Element at index 0 must be an EpicycleTerm"):
            evaluate_epicycle_frame([123], 0.0)  # type: ignore[list-item]

        # All-white image raises ValidationError cleanly
        with pytest.raises(ValidationError, match="no foreground"):
            extract_epicycles_from_image([[255, 255], [255, 255]])

        with pytest.raises(TypeError, match="Preset name must be a string"):
            sample_contour_preset(123)  # type: ignore[arg-type]
        with pytest.raises(ValidationError, match="Unknown contour preset"):
            sample_contour_preset("triangle")

    def test_heat_equation_validation_errors(self) -> None:
        with pytest.raises(ValidationError, match="power of two"):
            default_heat_profile(12)

        with pytest.raises(TypeError, match="initial_profile must be a sequence"):
            solve_heat_equation_1d("1234", [0.0])  # type: ignore[arg-type]
        with pytest.raises(ValidationError, match="power of two >= 4"):
            solve_heat_equation_1d([1.0, 2.0, 3.0], [0.0])
        with pytest.raises(ValidationError, match="diffusivity must lie in"):
            solve_heat_equation_1d([1.0, 2.0, 3.0, 4.0], [0.0], diffusivity=0.0)
        with pytest.raises(TypeError, match="times must be a sequence"):
            solve_heat_equation_1d([1.0, 2.0, 3.0, 4.0], "0")  # type: ignore[arg-type]
        with pytest.raises(ValidationError, match="at least one time"):
            solve_heat_equation_1d([1.0, 2.0, 3.0, 4.0], [])
        with pytest.raises(ValidationError, match="times\\[0\\]"):
            solve_heat_equation_1d([1.0, 2.0, 3.0, 4.0], [-0.1])
