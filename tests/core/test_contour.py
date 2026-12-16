"""Unit tests for Layer 1 black-on-white contour extraction and resampling."""

from __future__ import annotations

import math

import pytest

from fft_project.core import (
    ComplexNumber,
    approx_equal,
    extract_contour,
    resample_contour,
)


class TestExtractContour:
    """Tests for :func:`extract_contour` using Moore-neighbor tracing."""

    def test_single_pixel_foreground(self) -> None:
        img = [
            [255, 255, 255],
            [255, 0, 255],
            [255, 255, 255],
        ]
        contour = extract_contour(img)
        assert contour == [ComplexNumber(1.0, 1.0)]

    def test_filled_rectangle_traces_clockwise_outer_boundary(self) -> None:
        # 3x4 filled black rectangle embedded in 5x6 white background
        img = [[255] * 6 for _ in range(5)]
        for r in range(1, 4):
            for c in range(1, 5):
                img[r][c] = 10

        contour = extract_contour(img)
        # Perimeter of 3x4 pixel rectangle is 4 + 2 + 3 + 1 = 10 boundary pixels
        assert contour == [
            ComplexNumber(1.0, 1.0),
            ComplexNumber(2.0, 1.0),
            ComplexNumber(3.0, 1.0),
            ComplexNumber(4.0, 1.0),
            ComplexNumber(4.0, 2.0),
            ComplexNumber(4.0, 3.0),
            ComplexNumber(3.0, 3.0),
            ComplexNumber(2.0, 3.0),
            ComplexNumber(1.0, 3.0),
            ComplexNumber(1.0, 2.0),
        ]

    def test_selects_largest_component_ignoring_noise_speck(self) -> None:
        # Disconnected 1-pixel noise specks before and after the main 2x2 square
        img = [[255] * 6 for _ in range(6)]
        img[0][0] = 0
        img[5][5] = 0
        for r in (2, 3):
            for c in (2, 3):
                img[r][c] = 0

        contour = extract_contour(img)
        assert contour == [
            ComplexNumber(2.0, 2.0),
            ComplexNumber(3.0, 2.0),
            ComplexNumber(3.0, 3.0),
            ComplexNumber(2.0, 3.0),
        ]

    def test_jacobs_stopping_criterion_handles_thin_spur(self) -> None:
        # Horizontal line segment with a vertical stem (1-pixel-wide T shape)
        img = [
            [1.0, 1.0, 1.0, 1.0, 1.0],
            [1.0, 0.0, 0.0, 0.0, 1.0],
            [1.0, 1.0, 0.0, 1.0, 1.0],
            [1.0, 1.0, 0.0, 1.0, 1.0],
            [1.0, 1.0, 1.0, 1.0, 1.0],
        ]
        contour = extract_contour(img, threshold=0.5)
        # Traces the 8-connected boundary including revisiting (2, 2) along the stem
        assert contour == [
            ComplexNumber(1.0, 1.0),
            ComplexNumber(2.0, 1.0),
            ComplexNumber(3.0, 1.0),
            ComplexNumber(2.0, 2.0),
            ComplexNumber(2.0, 3.0),
            ComplexNumber(2.0, 2.0),
        ]


class TestResampleContour:
    """Tests for :func:`resample_contour`."""

    def test_closed_square_uniform_arc_length(self) -> None:
        square = [
            ComplexNumber(0.0, 0.0),
            ComplexNumber(10.0, 0.0),
            ComplexNumber(10.0, 10.0),
            ComplexNumber(0.0, 10.0),
        ]
        resampled = resample_contour(square, 16, closed=True)
        assert len(resampled) == 16
        assert resampled[0].approx_equal(ComplexNumber(0.0, 0.0))
        assert resampled[4].approx_equal(ComplexNumber(10.0, 0.0))
        assert resampled[8].approx_equal(ComplexNumber(10.0, 10.0))
        assert resampled[12].approx_equal(ComplexNumber(0.0, 10.0))

        # Adjacent chord distances along straight edges are uniform (= 2.5)
        for i in range(16):
            nxt = resampled[(i + 1) % 16]
            assert approx_equal((nxt - resampled[i]).magnitude(), 2.5)

    def test_open_polyline_preserves_endpoints(self) -> None:
        line = [
            ComplexNumber(0.0, 0.0),
            ComplexNumber(3.0, 0.0),
            ComplexNumber(3.0, 4.0),
        ]
        # Total length = 3 + 4 = 7
        resampled = resample_contour(line, 8, closed=False)
        assert len(resampled) == 8
        assert resampled[0].approx_equal(ComplexNumber(0.0, 0.0))
        assert resampled[3].approx_equal(ComplexNumber(3.0, 0.0))
        assert resampled[7].approx_equal(ComplexNumber(3.0, 4.0))

    def test_single_sample_and_zero_length_degenerate_contour(self) -> None:
        pts = [ComplexNumber(2.0, -3.0), ComplexNumber(5.0, 1.0)]
        assert resample_contour(pts, 1) == [ComplexNumber(2.0, -3.0)]

        stationary = [ComplexNumber(4.0, 4.0), ComplexNumber(4.0, 4.0)]
        assert resample_contour(stationary, 5) == [ComplexNumber(4.0, 4.0)] * 5

        # Duplicate vertex followed by non-zero segment tests zero-length segment branch
        with_dup = [
            ComplexNumber(0.0, 0.0),
            ComplexNumber(0.0, 0.0),
            ComplexNumber(4.0, 0.0),
        ]
        res = resample_contour(with_dup, 3, closed=False)
        assert res[0].approx_equal(ComplexNumber(0.0, 0.0))
        assert res[1].approx_equal(ComplexNumber(2.0, 0.0))
        assert res[2].approx_equal(ComplexNumber(4.0, 0.0))


class TestContourValidation:
    """Input validation error handling for contour extraction and resampling."""

    @pytest.mark.parametrize(
        "bad_img", ["abc", b"\x01\x02", bytearray(b"ab"), 42, None, {1}]
    )
    def test_extract_rejects_non_sequence_image(self, bad_img: object) -> None:
        with pytest.raises(TypeError, match="Expected a 2D sequence"):
            extract_contour(bad_img)  # type: ignore[arg-type]

    def test_extract_rejects_empty_jagged_and_invalid_pixels(self) -> None:
        with pytest.raises(ValueError, match="at least one row"):
            extract_contour([])
        with pytest.raises(TypeError, match="Image row 0 must be a sequence"):
            extract_contour(["123"])  # type: ignore[list-item]
        with pytest.raises(ValueError, match="at least one pixel"):
            extract_contour([[]])
        with pytest.raises(ValueError, match="Image must be rectangular"):
            extract_contour([[255, 0], [255]])
        with pytest.raises(TypeError, match="Pixel at \\(0, 1\\) must be a real number"):
            extract_contour([[255, True]])  # type: ignore[list-item]
        with pytest.raises(ValueError, match="Pixel at \\(0, 0\\) must be finite"):
            extract_contour([[math.nan]])
        with pytest.raises(ValueError, match="Threshold must be a finite"):
            extract_contour([[0]], threshold=math.inf)
        with pytest.raises(ValueError, match="no foreground"):
            extract_contour([[255, 200], [180, 255]], threshold=128.0)

    @pytest.mark.parametrize(
        "bad_pts", ["abc", b"\x01\x02", bytearray(b"ab"), 42, None, {1}]
    )
    def test_resample_rejects_non_sequence_points(self, bad_pts: object) -> None:
        with pytest.raises(TypeError, match="Expected a sequence of ComplexNumber"):
            resample_contour(bad_pts, 4)  # type: ignore[arg-type]

    def test_resample_rejects_invalid_points_count_and_closed(self) -> None:
        with pytest.raises(ValueError, match="at least one point"):
            resample_contour([], 4)
        with pytest.raises(TypeError, match="Contour point at index 0"):
            resample_contour([(0.0, 0.0)], 4)  # type: ignore[list-item]
        with pytest.raises(TypeError, match="Expected an integer for 'num_samples'"):
            resample_contour([ComplexNumber(0.0, 0.0)], True)
        with pytest.raises(ValueError, match="positive integer for 'num_samples'"):
            resample_contour([ComplexNumber(0.0, 0.0)], 0)
        with pytest.raises(TypeError, match="Expected a bool for 'closed'"):
            resample_contour([ComplexNumber(0.0, 0.0)], 4, closed=1)  # type: ignore[arg-type]
