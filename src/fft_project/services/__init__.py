"""Layer 2: Application services, orchestration, and input validation.

This package has zero UI dependencies and bridges Layer 1 core algorithms
with Layer 3 presentation modules.
"""

from fft_project.services.app_metadata import AppMetadata, get_app_metadata
from fft_project.services.validation import (
    ContourInputPoint,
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

__all__ = [
    "AppMetadata",
    "ContourInputPoint",
    "ValidationError",
    "get_app_metadata",
    "validate_audio_signal",
    "validate_contour_points",
    "validate_convolution_kernel",
    "validate_float_range",
    "validate_grayscale_image",
    "validate_harmonic_count",
    "validate_int_range",
    "validate_keep_percentage",
    "validate_noise_threshold",
]
