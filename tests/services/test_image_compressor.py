"""Unit tests for Layer 2 FFT image compression service."""

from __future__ import annotations

import math

import pytest

from fft_project.core import approx_equal
from fft_project.services import (
    ImageCompressionResult,
    ValidationError,
    compress_image_fft,
    fftshift_2d,
    generate_test_image,
)


class TestImageCompressionBehavior:
    """Compression accuracy, PSNR/MSE monotonicity, and spectrum tests."""

    def test_lossless_100_percent_and_quality_scales_with_keep_percent(self) -> None:
        img = generate_test_image("rings", size=16)

        lossless = compress_image_fft(img, keep_percent=100.0)
        assert isinstance(lossless, ImageCompressionResult)
        assert lossless.kept_coefficients == 256
        assert lossless.total_coefficients == 256
        assert lossless.compression_ratio == 1.0
        assert lossless.mse <= 1e-12
        assert math.isinf(lossless.psnr_db)
        for r in range(16):
            for c in range(16):
                assert approx_equal(lossless.reconstructed_image[r][c], img[r][c], tolerance=1e-7)

        # Low keep% gives higher MSE / lower PSNR than higher keep%
        low = compress_image_fft(img, keep_percent=5.0)
        mid = compress_image_fft(img, keep_percent=25.0)
        assert low.kept_coefficients == 13
        assert mid.kept_coefficients == 64
        assert low.compression_ratio > mid.compression_ratio > 1.0
        assert low.mse > mid.mse > 0.0
        assert 0.0 < low.psnr_db < mid.psnr_db < 100.0

    def test_non_power_of_two_image_pads_and_crops_cleanly(self) -> None:
        rect = [
            [10.0, 50.0, 100.0, 150.0, 200.0],
            [20.0, 60.0, 120.0, 180.0, 240.0],
            [30.0, 90.0, 140.0, 210.0, 250.0],
        ]
        res = compress_image_fft(rect, keep_percent=100.0, clamp_output=False)
        assert len(res.reconstructed_image) == 3
        assert len(res.reconstructed_image[0]) == 5
        assert res.total_coefficients == 4 * 8
        assert len(res.log_magnitude_spectrum) == 4
        assert len(res.log_magnitude_spectrum[0]) == 8
        assert res.mse <= 1e-12

    def test_fftshift_2d_centers_dc_bin(self) -> None:
        spec = [
            [10.0, 1.0, 2.0, 3.0],
            [4.0, 5.0, 6.0, 7.0],
            [8.0, 9.0, 10.0, 11.0],
            [12.0, 13.0, 14.0, 15.0],
        ]
        shifted = fftshift_2d(spec)
        assert shifted[2][2] == 10.0
        assert shifted[0][0] == 10.0

    @pytest.mark.parametrize("preset", ["rings", "checkerboard", "gradient"])
    def test_builtin_test_image_presets(self, preset: str) -> None:
        img = generate_test_image(preset, size=8)
        assert len(img) == 8
        assert len(img[0]) == 8
        assert all(0.0 <= px <= 255.0 for row in img for px in row)


class TestImageCompressionValidation:
    """Validation error handling tests for FFT image compression."""

    def test_rejects_invalid_compression_arguments(self) -> None:
        img = [[10.0, 20.0], [30.0, 40.0]]
        with pytest.raises(ValidationError, match="keep_percent must lie in"):
            compress_image_fft(img, keep_percent=0.0)
        with pytest.raises(ValidationError, match="keep_percent must lie in"):
            compress_image_fft(img, keep_percent=120.0)
        with pytest.raises(ValidationError, match="max_pixel_value must lie in"):
            compress_image_fft(img, max_pixel_value=0.0)
        with pytest.raises(TypeError, match="clamp_output must be a bool"):
            compress_image_fft(img, clamp_output=1)  # type: ignore[arg-type]
        with pytest.raises(ValidationError, match="image row count"):
            compress_image_fft([])

        with pytest.raises(TypeError, match="Preset name must be a string"):
            generate_test_image(123)  # type: ignore[arg-type]
        with pytest.raises(ValidationError, match="Unknown test image preset"):
            generate_test_image("lena")
