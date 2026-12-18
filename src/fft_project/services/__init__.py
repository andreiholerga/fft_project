"""Layer 2: Application services, orchestration, and input validation.

This package has zero UI dependencies and bridges Layer 1 core algorithms
with Layer 3 presentation modules.
"""

from fft_project.services.app_metadata import AppMetadata, get_app_metadata
from fft_project.services.audio_denoiser import AudioDenoiseResult, denoise_audio
from fft_project.services.audio_io import (
    add_white_noise,
    compute_snr_db,
    generate_cocktail_party_demo,
    generate_noisy_demo_audio,
    generate_tone_signal,
    read_wav,
    read_wav_channels,
    write_stereo_wav,
    write_wav,
)
from fft_project.services.cocktail_party import (
    SourceSeparationResult,
    compute_correlation,
    separate_mono_sources,
    separate_stereo_sources,
)
from fft_project.services.conv2d_service import (
    Conv2dComparisonResult,
    compare_conv2d_methods,
    convolve2d_fft,
    convolve2d_spatial,
    get_kernel_preset,
    list_kernel_presets,
)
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
from fft_project.services.image_compressor import (
    ImageCompressionResult,
    compress_image_fft,
    fftshift_2d,
    generate_test_image,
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
    "Conv2dComparisonResult",
    "EpicycleFrame",
    "EpicycleTerm",
    "HeatEquationState",
    "ImageCompressionResult",
    "SourceSeparationResult",
    "ValidationError",
    "add_white_noise",
    "compare_conv2d_methods",
    "compress_image_fft",
    "compute_correlation",
    "compute_epicycles",
    "compute_snr_db",
    "convolve2d_fft",
    "convolve2d_spatial",
    "default_heat_profile",
    "denoise_audio",
    "evaluate_epicycle_frame",
    "extract_epicycles_from_image",
    "fftshift_2d",
    "generate_cocktail_party_demo",
    "generate_noisy_demo_audio",
    "generate_test_image",
    "generate_tone_signal",
    "get_app_metadata",
    "get_kernel_preset",
    "list_kernel_presets",
    "read_wav",
    "read_wav_channels",
    "sample_contour_preset",
    "separate_mono_sources",
    "separate_stereo_sources",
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
    "write_stereo_wav",
    "write_wav",
]
