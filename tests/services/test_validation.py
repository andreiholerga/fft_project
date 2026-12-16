"""Unit tests for Layer 2 validation service."""

from __future__ import annotations

import math

import pytest

from fft_project.core import ComplexNumber
from fft_project.services import (
    ValidationError,
    validate_audio_signal,
    validate_contour_points,
    validate_convolution_kernel,
    validate_float_range,
    validate_grayscale_image,
    validate_harmonic_count,
    validate_int_range,
    validate_keep_percentage,
    validate_noise_threshold,
)


class TestScalarAndSliderValidators:
    """Tests for integer, float, and UI slider bound validators."""

    def test_validate_int_range_valid_and_invalid(self) -> None:
        assert validate_int_range(1, "x", 1, 10) == 1
        assert validate_int_range(10, "x", 1, 10) == 10

        with pytest.raises(TypeError, match="x must be an integer"):
            validate_int_range(True, "x", 1, 10)
        with pytest.raises(TypeError, match="x must be an integer"):
            validate_int_range(3.5, "x", 1, 10)
        with pytest.raises(ValidationError, match="between 1 and 10"):
            validate_int_range(0, "x", 1, 10)
        with pytest.raises(ValidationError, match="between 1 and 10"):
            validate_int_range(11, "x", 1, 10)

    def test_validate_float_range_inclusive_and_exclusive(self) -> None:
        assert validate_float_range(0, "y", 0.0, 1.0) == 0.0
        assert validate_float_range(1.0, "y", 0.0, 1.0) == 1.0
        assert (
            validate_float_range(
                0.5, "y", 0.0, 1.0, inclusive_min=False, inclusive_max=False
            )
            == 0.5
        )

        with pytest.raises(TypeError, match="y must be a real number"):
            validate_float_range(False, "y", 0.0, 1.0)
        with pytest.raises(TypeError, match="y must be a real number"):
            validate_float_range("0.5", "y", 0.0, 1.0)
        with pytest.raises(ValidationError, match="y must be finite"):
            validate_float_range(math.nan, "y", 0.0, 1.0)
        with pytest.raises(ValidationError, match="\\[0.0, 1.0\\]"):
            validate_float_range(-0.1, "y", 0.0, 1.0)
        with pytest.raises(ValidationError, match="\\(0.0, 1.0\\)"):
            validate_float_range(
                0.0, "y", 0.0, 1.0, inclusive_min=False, inclusive_max=False
            )
        with pytest.raises(ValidationError, match="\\(0.0, 1.0\\)"):
            validate_float_range(
                1.0, "y", 0.0, 1.0, inclusive_min=False, inclusive_max=False
            )

    def test_slider_preset_validators(self) -> None:
        assert validate_harmonic_count(50) == 50
        with pytest.raises(ValidationError, match="between 1 and 300"):
            validate_harmonic_count(301)

        assert validate_keep_percentage(25.0) == 25.0
        assert validate_keep_percentage(100.0) == 100.0
        with pytest.raises(ValidationError, match="\\(0.0, 100.0\\]"):
            validate_keep_percentage(0.0)
        with pytest.raises(ValidationError, match="\\(0.0, 100.0\\]"):
            validate_keep_percentage(101.0)

        assert validate_noise_threshold(0.0) == 0.0
        assert validate_noise_threshold(1.5) == 1.5
        with pytest.raises(ValidationError, match="\\[0.0, 100.0\\]"):
            validate_noise_threshold(-0.1)


class TestAudioValidation:
    """Tests for :func:`validate_audio_signal`."""

    def test_accepts_valid_audio_buffer(self) -> None:
        samples, rate = validate_audio_signal([0, 0.25, -0.5, 1], sample_rate=16000)
        assert samples == [0.0, 0.25, -0.5, 1.0]
        assert rate == 16000

    def test_rejects_invalid_audio_inputs(self) -> None:
        with pytest.raises(ValidationError, match="sample_rate"):
            validate_audio_signal([0.0], sample_rate=0)
        with pytest.raises(TypeError, match="Audio samples must be a sequence"):
            validate_audio_signal("0123")  # type: ignore[arg-type]
        with pytest.raises(ValidationError, match="at least 2 sample"):
            validate_audio_signal([0.1], min_samples=2)
        with pytest.raises(ValidationError, match="exceeds maximum allowed"):
            validate_audio_signal([0.1, 0.2, 0.3], max_samples=2)
        with pytest.raises(TypeError, match="Audio sample at index 1"):
            validate_audio_signal([0.1, True])  # type: ignore[list-item]
        with pytest.raises(ValidationError, match="Audio sample at index 0 must be finite"):
            validate_audio_signal([math.inf])


class TestMatrixImageAndKernelValidation:
    """Tests for :func:`validate_grayscale_image` and :func:`validate_convolution_kernel`."""

    def test_accepts_valid_image_and_kernel(self) -> None:
        img = validate_grayscale_image([[0, 128], [255, 64]])
        assert img == [[0.0, 128.0], [255.0, 64.0]]

        kernel = validate_convolution_kernel([[1, 2, 1], [2, 4, 2], [1, 2, 1]])
        assert len(kernel) == 3
        assert len(kernel[0]) == 3

        even_kernel = validate_convolution_kernel([[1, -1]], require_odd_size=False)
        assert even_kernel == [[1.0, -1.0]]

    def test_rejects_invalid_images_and_kernels(self) -> None:
        with pytest.raises(TypeError, match="image must be a 2D sequence"):
            validate_grayscale_image(b"abc")  # type: ignore[arg-type]
        with pytest.raises(ValidationError, match="image row count"):
            validate_grayscale_image([])
        with pytest.raises(TypeError, match="image row 0 must be a sequence"):
            validate_grayscale_image(["123"])  # type: ignore[list-item]
        with pytest.raises(ValidationError, match="image column count"):
            validate_grayscale_image([[]])
        with pytest.raises(ValidationError, match="image must be rectangular"):
            validate_grayscale_image([[1, 2], [3]])
        with pytest.raises(TypeError, match="image entry at \\(0, 1\\)"):
            validate_grayscale_image([[1, False]])  # type: ignore[list-item]
        with pytest.raises(ValidationError, match="image entry at \\(0, 0\\) must be finite"):
            validate_grayscale_image([[math.nan]])

        with pytest.raises(ValidationError, match="must be odd"):
            validate_convolution_kernel([[1, 2], [3, 4]])
        with pytest.raises(ValidationError, match="must be odd"):
            validate_convolution_kernel([[1, 2, 3], [4, 5, 6]])


class TestContourPointsValidation:
    """Tests for :func:`validate_contour_points`."""

    def test_accepts_complex_and_tuple_points(self) -> None:
        pts = validate_contour_points([ComplexNumber(1.0, 2.0), (3, 4.5), [5, -1]])
        assert pts == [
            ComplexNumber(1.0, 2.0),
            ComplexNumber(3.0, 4.5),
            ComplexNumber(5.0, -1.0),
        ]

    def test_rejects_invalid_contours(self) -> None:
        with pytest.raises(TypeError, match="Contour points must be a sequence"):
            validate_contour_points("xy")  # type: ignore[arg-type]
        with pytest.raises(ValidationError, match="between 2 and 100000"):
            validate_contour_points([(0.0, 0.0)])
        with pytest.raises(TypeError, match="Contour point at index 1"):
            validate_contour_points([(0.0, 0.0), (1.0, 2.0, 3.0)])  # type: ignore[list-item]
        with pytest.raises(TypeError, match="Contour point at index 0"):
            validate_contour_points(["ab", (1.0, 2.0)])  # type: ignore[list-item]
        with pytest.raises(ValidationError, match="contour\\[0\\]\\.x must be finite"):
            validate_contour_points([(math.nan, 0.0), (1.0, 1.0)])
