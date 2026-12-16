"""Layer 2 centralized input validation service (zero UI dependencies).

Provides strict, non-crashing validation helpers for audio arrays, 2D grayscale
images, convolution kernels, 2D contour coordinates, and UI slider bounds.
All validation failures raise :class:`ValidationError` (a subclass of
``ValueError``) or ``TypeError`` with descriptive, user-facing messages.
"""

from __future__ import annotations

from collections.abc import Sequence

from fft_project.core.complex_number import ComplexNumber
from fft_project.core.constants import is_finite_number

ContourInputPoint = ComplexNumber | tuple[int | float, int | float] | list[int | float]


class ValidationError(ValueError):
    """Domain validation error raised for invalid Layer 2/Layer 3 inputs."""


def validate_int_range(
    value: object,
    name: str,
    min_value: int,
    max_value: int,
) -> int:
    """Validate that ``value`` is an integer within ``[min_value, max_value]``.

    Args:
        value: Input object to validate.
        name: Human-readable parameter name for error messages.
        min_value: Inclusive lower bound.
        max_value: Inclusive upper bound.

    Returns:
        Validated integer value.

    Raises:
        TypeError: If ``value`` is a ``bool`` or not an ``int``.
        ValidationError: If ``value`` falls outside ``[min_value, max_value]``.
    """
    if isinstance(value, bool) or not isinstance(value, int):
        raise TypeError(f"{name} must be an integer, got {type(value).__name__}.")
    if value < min_value or value > max_value:
        raise ValidationError(
            f"{name} must be between {min_value} and {max_value}, got {value}."
        )
    return value


def validate_float_range(
    value: object,
    name: str,
    min_value: float,
    max_value: float,
    *,
    inclusive_min: bool = True,
    inclusive_max: bool = True,
) -> float:
    """Validate that ``value`` is a finite real number within specified bounds.

    Args:
        value: Input object to validate.
        name: Human-readable parameter name for error messages.
        min_value: Lower bound.
        max_value: Upper bound.
        inclusive_min: Whether ``value == min_value`` is allowed. Defaults to ``True``.
        inclusive_max: Whether ``value == max_value`` is allowed. Defaults to ``True``.

    Returns:
        Validated ``float`` value.

    Raises:
        TypeError: If ``value`` is a ``bool`` or not an ``int`` / ``float``.
        ValidationError: If ``value`` is non-finite or violates the range bounds.
    """
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise TypeError(f"{name} must be a real number, got {type(value).__name__}.")
    if not is_finite_number(value):
        raise ValidationError(f"{name} must be finite, got {value!r}.")

    numeric = float(value)
    below = numeric < min_value if inclusive_min else numeric <= min_value
    above = numeric > max_value if inclusive_max else numeric >= max_value
    if below or above:
        left_bracket = "[" if inclusive_min else "("
        right_bracket = "]" if inclusive_max else ")"
        raise ValidationError(
            f"{name} must lie in {left_bracket}{min_value}, {max_value}{right_bracket}, "
            f"got {numeric}."
        )
    return numeric


def validate_audio_signal(
    samples: Sequence[int | float],
    *,
    sample_rate: int = 44100,
    min_samples: int = 1,
    max_samples: int | None = None,
) -> tuple[list[float], int]:
    """Validate a 1D real audio buffer and its sample rate.

    Args:
        samples: Non-empty sequence of finite real audio samples.
        sample_rate: Sampling rate in Hz, validated in ``[1, 384000]``.
            Defaults to ``44100``.
        min_samples: Minimum required number of samples. Defaults to ``1``.
        max_samples: Optional maximum allowed number of samples.

    Returns:
        Tuple ``(validated_samples, validated_sample_rate)`` where samples are
        converted to ``list[float]``.

    Raises:
        TypeError: If ``samples``, any sample, or ``sample_rate`` has an invalid
            type.
        ValidationError: If sample count, sample values, or sample rate are
            invalid or non-finite.
    """
    validated_rate = validate_int_range(sample_rate, "sample_rate", 1, 384000)

    if isinstance(samples, (str, bytes, bytearray)) or not isinstance(
        samples, Sequence
    ):
        raise TypeError(
            f"Audio samples must be a sequence of numbers, got {type(samples).__name__}."
        )

    n_samples = len(samples)
    if n_samples < min_samples:
        raise ValidationError(
            f"Audio signal must contain at least {min_samples} sample(s), got {n_samples}."
        )
    if max_samples is not None and n_samples > max_samples:
        raise ValidationError(
            f"Audio signal length ({n_samples}) exceeds maximum allowed ({max_samples})."
        )

    validated: list[float] = []
    for index, sample in enumerate(samples):
        if isinstance(sample, bool) or not isinstance(sample, (int, float)):
            raise TypeError(
                f"Audio sample at index {index} must be a real number, "
                f"got {type(sample).__name__}."
            )
        if not is_finite_number(sample):
            raise ValidationError(
                f"Audio sample at index {index} must be finite, got {sample!r}."
            )
        validated.append(float(sample))
    return validated, validated_rate


def _validate_numeric_matrix(
    matrix: Sequence[Sequence[int | float]],
    name: str,
    min_rows: int,
    max_rows: int,
    min_cols: int,
    max_cols: int,
) -> list[list[float]]:
    """Validate a rectangular 2D matrix of finite real numbers."""
    if isinstance(matrix, (str, bytes, bytearray)) or not isinstance(matrix, Sequence):
        raise TypeError(
            f"{name} must be a 2D sequence of numbers, got {type(matrix).__name__}."
        )

    n_rows = len(matrix)
    if n_rows < min_rows or n_rows > max_rows:
        raise ValidationError(
            f"{name} row count must be between {min_rows} and {max_rows}, got {n_rows}."
        )

    validated: list[list[float]] = []
    expected_cols: int | None = None
    for row_idx, row in enumerate(matrix):
        if isinstance(row, (str, bytes, bytearray)) or not isinstance(row, Sequence):
            raise TypeError(
                f"{name} row {row_idx} must be a sequence of numbers, "
                f"got {type(row).__name__}."
            )
        n_cols = len(row)
        if expected_cols is None:
            if n_cols < min_cols or n_cols > max_cols:
                raise ValidationError(
                    f"{name} column count must be between {min_cols} and {max_cols}, "
                    f"got {n_cols}."
                )
            expected_cols = n_cols
        elif n_cols != expected_cols:
            raise ValidationError(
                f"{name} must be rectangular: row 0 has {expected_cols} columns, "
                f"but row {row_idx} has {n_cols}."
            )

        converted_row: list[float] = []
        for col_idx, val in enumerate(row):
            if isinstance(val, bool) or not isinstance(val, (int, float)):
                raise TypeError(
                    f"{name} entry at ({row_idx}, {col_idx}) must be a real number, "
                    f"got {type(val).__name__}."
                )
            if not is_finite_number(val):
                raise ValidationError(
                    f"{name} entry at ({row_idx}, {col_idx}) must be finite, got {val!r}."
                )
            converted_row.append(float(val))
        validated.append(converted_row)
    return validated


def validate_grayscale_image(
    image: Sequence[Sequence[int | float]],
    *,
    min_size: int = 1,
    max_size: int = 4096,
) -> list[list[float]]:
    """Validate a 2D grayscale image matrix and its dimensions.

    Args:
        image: Rectangular 2D sequence of finite real pixel intensities.
        min_size: Minimum allowed height and width. Defaults to ``1``.
        max_size: Maximum allowed height and width. Defaults to ``4096``.

    Returns:
        Validated ``list[list[float]]`` image grid.

    Raises:
        TypeError: If ``image``, any row, or any pixel has an invalid type.
        ValidationError: If dimensions are out of bounds, jagged, or pixels
            are non-finite.
    """
    return _validate_numeric_matrix(
        image, "image", min_size, max_size, min_size, max_size
    )


def validate_convolution_kernel(
    kernel: Sequence[Sequence[int | float]],
    *,
    require_odd_size: bool = True,
    max_size: int = 65,
) -> list[list[float]]:
    """Validate a 2D spatial convolution kernel.

    Args:
        kernel: Non-empty rectangular 2D sequence of finite real weights.
        require_odd_size: When ``True`` (default), enforces odd height and
            width so the kernel has an unambiguous center pixel.
        max_size: Maximum allowed kernel height and width. Defaults to ``65``.

    Returns:
        Validated ``list[list[float]]`` kernel.

    Raises:
        TypeError: If ``kernel``, any row, or any weight has an invalid type.
        ValidationError: If ``kernel`` is empty/jagged/non-finite, exceeds
            ``max_size``, or has even dimensions when ``require_odd_size=True``.
    """
    validated = _validate_numeric_matrix(kernel, "kernel", 1, max_size, 1, max_size)
    if require_odd_size and (len(validated) % 2 == 0 or len(validated[0]) % 2 == 0):
        raise ValidationError(
            f"Convolution kernel dimensions must be odd when centered, "
            f"got {len(validated)}x{len(validated[0])}."
        )
    return validated


def validate_contour_points(
    points: Sequence[ContourInputPoint],
    *,
    min_points: int = 2,
    max_points: int = 100_000,
) -> list[ComplexNumber]:
    """Validate a sequence of 2D contour points as ``list[ComplexNumber]``.

    Accepts either :class:`fft_project.core.complex_number.ComplexNumber`
    objects or two-element ``(x, y)`` sequences of finite real numbers.

    Args:
        points: Sequence of 2D contour coordinates.
        min_points: Minimum required point count. Defaults to ``2``.
        max_points: Maximum allowed point count. Defaults to ``100_000``.

    Returns:
        Validated list of :class:`ComplexNumber` points.

    Raises:
        TypeError: If ``points`` or any coordinate entry has an invalid type.
        ValidationError: If point count is out of range or any coordinate is
            non-finite.
    """
    if isinstance(points, (str, bytes, bytearray)) or not isinstance(points, Sequence):
        raise TypeError(
            f"Contour points must be a sequence, got {type(points).__name__}."
        )
    n_points = len(points)
    if n_points < min_points or n_points > max_points:
        raise ValidationError(
            f"Contour must contain between {min_points} and {max_points} points, "
            f"got {n_points}."
        )

    validated: list[ComplexNumber] = []
    for index, point in enumerate(points):
        if isinstance(point, ComplexNumber):
            validated.append(point)
        elif (
            isinstance(point, Sequence)
            and not isinstance(point, (str, bytes, bytearray))
            and len(point) == 2
        ):
            x_val = validate_float_range(
                point[0], f"contour[{index}].x", -1e12, 1e12
            )
            y_val = validate_float_range(
                point[1], f"contour[{index}].y", -1e12, 1e12
            )
            validated.append(ComplexNumber(x_val, y_val))
        else:
            raise TypeError(
                f"Contour point at index {index} must be a ComplexNumber or (x, y) pair, "
                f"got {point!r}."
            )
    return validated


def validate_harmonic_count(
    n_harmonics: object,
    *,
    max_harmonics: int = 300,
) -> int:
    """Validate the epicycle harmonic count slider value."""
    return validate_int_range(n_harmonics, "n_harmonics", 1, max_harmonics)


def validate_keep_percentage(keep_percent: object) -> float:
    """Validate the image-compression keep-percentage slider in ``(0, 100]``."""
    return validate_float_range(
        keep_percent,
        "keep_percent",
        0.0,
        100.0,
        inclusive_min=False,
        inclusive_max=True,
    )


def validate_noise_threshold(threshold: object) -> float:
    """Validate a non-negative finite spectral noise threshold multiplier."""
    return validate_float_range(threshold, "noise_threshold", 0.0, 100.0)
