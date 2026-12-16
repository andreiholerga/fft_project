"""Layer 2: Application services, orchestration, and input validation.

This package has zero UI dependencies and bridges Layer 1 core algorithms
with Layer 3 presentation modules.
"""

from fft_project.services.app_metadata import AppMetadata, get_app_metadata
from fft_project.services.audio_denoiser import AudioDenoiseResult, denoise_audio
from fft_project.services.epicycle_service import (
    EpicycleFrame,
    EpicycleTerm,
    HeatEquationState,
    compute_epicycles,
    default_heat_profile,
    evaluate_epicycle_frame,
    extract_epicycles_from_image,
    sample_contour_preset,
    solve_heat_equation_1d,
    trace_epicycle_path,
)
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
    "AudioDenoiseResult",
    "ContourInputPoint",
    "EpicycleFrame",
    "EpicycleTerm",
    "HeatEquationState",
    "ValidationError",
    "compute_epicycles",
    "default_heat_profile",
    "denoise_audio",
    "evaluate_epicycle_frame",
    "extract_epicycles_from_image",
    "get_app_metadata",
    "sample_contour_preset",
    "solve_heat_equation_1d",
    "trace_epicycle_path",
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
