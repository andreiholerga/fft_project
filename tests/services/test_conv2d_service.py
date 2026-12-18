"""Unit tests for Layer 2 2D FFT vs. direct spatial convolution service."""

from __future__ import annotations

import math

import pytest

from fft_project.core import approx_equal
from fft_project.services import (
    Conv2dComparisonResult,
    ValidationError,
    compare_conv2d_methods,
    convolve2d_fft,
    convolve2d_spatial,
    generate_test_image,
    get_kernel_preset,
    list_kernel_presets,
)


class TestConv2dAccuracyAndPresets:
    """Verify exact agreement between FFT and spatial 2D convolution across presets."""

    @pytest.mark.parametrize(
        "preset_name",
        ["gaussian", "gaussian_5x5", "box", "sharpen", "sobel", "sobel_y"],
    )
    def test_fft_convolution_matches_spatial_on_all_presets(
        self, preset_name: str
    ) -> None:
        img = generate_test_image("rings", size=12)
        kernel = get_kernel_preset(preset_name)

        spatial_out = convolve2d_spatial(img, kernel)
        fft_out = convolve2d_fft(img, kernel)

        assert len(spatial_out) == 12
        assert len(spatial_out[0]) == 12
        assert len(fft_out) == 12
        assert len(fft_out[0]) == 12

        for r in range(12):
            for c in range(12):
                assert approx_equal(spatial_out[r][c], fft_out[r][c], tolerance=1e-7)

    def test_list_kernel_presets_and_non_square_asymmetric_convolution(self) -> None:
        presets = list_kernel_presets()
        assert presets == ["box", "gaussian", "gaussian_5x5", "sharpen", "sobel", "sobel_y"]

        # Non-square image with asymmetric 3x5 kernel verifies exact orientation (no transpose/flip bug)
        img = [
            [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
            [0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0],
            [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
            [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
        ]
        asym_kernel = [
            [1.0, 2.0, 3.0, 4.0, 5.0],
            [6.0, 7.0, 8.0, 9.0, 10.0],
            [11.0, 12.0, 13.0, 14.0, 15.0],
        ]
        spatial_out = convolve2d_spatial(img, asym_kernel)
        fft_out = convolve2d_fft(img, asym_kernel)

        for r in range(4):
            for c in range(7):
                assert approx_equal(spatial_out[r][c], fft_out[r][c], tolerance=1e-8)
        # Impulse at (1, 3) reproduces kernel centered at (1, 3)
        assert approx_equal(fft_out[0][1], 1.0, tolerance=1e-8)
        assert approx_equal(fft_out[2][5], 15.0, tolerance=1e-8)

    def test_compare_conv2d_methods_metrics_and_explanation(self) -> None:
        img = generate_test_image("checkerboard", size=16)
        kernel = get_kernel_preset("gaussian_5x5")

        res = compare_conv2d_methods(img, kernel)
        assert isinstance(res, Conv2dComparisonResult)
        assert res.image_shape == (16, 16)
        assert res.kernel_shape == (5, 5)
        assert res.padded_shape == (32, 32)
        assert res.spatial_seconds > 0.0
        assert res.fft_seconds > 0.0
        assert res.max_abs_error < 1e-7
        assert res.spatial_ops_estimate == 16 * 16 * 25
        assert res.fft_ops_estimate > 0
        assert "O(N^2 * K^2)" in res.complexity_explanation
        assert "O(P_H * P_W * log(P_H * P_W))" in res.complexity_explanation


class TestConv2dValidation:
    """Input validation error handling tests for 2D convolution service."""

    def test_rejects_invalid_presets_images_and_kernels(self) -> None:
        with pytest.raises(TypeError, match="Kernel preset name must be a string"):
            get_kernel_preset(42)  # type: ignore[arg-type]
        with pytest.raises(ValidationError, match="Unknown kernel preset"):
            get_kernel_preset("laplacian")

        img = [[1.0, 2.0], [3.0, 4.0]]
        even_kernel = [[1.0, -1.0], [1.0, -1.0]]
        with pytest.raises(ValidationError, match="must be odd"):
            convolve2d_spatial(img, even_kernel)
        with pytest.raises(ValidationError, match="must be odd"):
            convolve2d_fft(img, even_kernel)
        with pytest.raises(ValidationError, match="must be finite"):
            compare_conv2d_methods([[math.nan]], [[1.0]])
