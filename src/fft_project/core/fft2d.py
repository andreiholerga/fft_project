"""2D row-column Fast Fourier Transform built on 1D Cooley-Tukey FFT (Layer 1).

Provides validated 2D forward and inverse transforms and 2D zero-padding
helpers strictly composed from :func:`fft_project.core.fft.fft` and
:func:`fft_project.core.fft.ifft`.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence

from fft_project.core.complex_number import ComplexNumber
from fft_project.core.constants import (
    _require_int,
    is_power_of_two,
    next_power_of_two,
)
from fft_project.core.dft import SignalSample, _normalize_signal
from fft_project.core.fft import fft, ifft, zero_pad

Matrix2D = Sequence[Sequence[SignalSample]]


def _validate_matrix(matrix: Matrix2D) -> list[list[ComplexNumber]]:
    """Validate and normalize a non-empty rectangular 2D matrix of samples.

    Args:
        matrix: Non-empty sequence of non-empty equal-length rows containing
            real numbers or :class:`ComplexNumber` values.

    Returns:
        Normalized ``list[list[ComplexNumber]]`` preserving row/column order.

    Raises:
        TypeError: If ``matrix``, any row, or any element has an invalid type.
        ValueError: If ``matrix`` is empty, any row is empty, rows have
            unequal lengths (jagged matrix), or any element is non-finite.
    """
    if isinstance(matrix, (str, bytes, bytearray)) or not isinstance(
        matrix, Sequence
    ):
        raise TypeError(
            f"Expected a 2D sequence of rows, got {type(matrix).__name__}."
        )
    if len(matrix) == 0:
        raise ValueError("2D matrix must contain at least one row.")

    normalized_rows: list[list[ComplexNumber]] = []
    expected_cols: int | None = None
    for row_index, row in enumerate(matrix):
        normalized_row = _normalize_signal(row)
        if expected_cols is None:
            expected_cols = len(normalized_row)
        elif len(normalized_row) != expected_cols:
            raise ValueError(
                f"2D matrix must be rectangular: row 0 has {expected_cols} columns, "
                f"but row {row_index} has {len(normalized_row)}."
            )
        normalized_rows.append(normalized_row)
    return normalized_rows


def _transform_2d(
    matrix: Matrix2D,
    transform_1d: Callable[[Sequence[SignalSample]], list[ComplexNumber]],
    transform_name: str,
) -> list[list[ComplexNumber]]:
    """Apply a separable 1D transform across rows and then columns.

    Args:
        matrix: Non-empty rectangular 2D grid with power-of-two dimensions.
        transform_1d: 1D transform callable (such as :func:`fft` or :func:`ifft`).
        transform_name: Human-readable transform name for error messages.

    Returns:
        2D transformed ``list[list[ComplexNumber]]`` of identical shape.

    Raises:
        TypeError: If ``matrix``, any row, or any element has an invalid type.
        ValueError: If ``matrix`` is empty, jagged, contains non-finite
            numbers, or has dimensions that are not powers of two.
    """
    grid = _validate_matrix(matrix)
    rows = len(grid)
    cols = len(grid[0])
    if not (is_power_of_two(rows) and is_power_of_two(cols)):
        raise ValueError(
            f"{transform_name} requires power-of-two dimensions, got {rows}x{cols}."
        )

    row_transformed = [transform_1d(row) for row in grid]
    output = [[ComplexNumber(0.0, 0.0)] * cols for _ in range(rows)]
    for col_idx in range(cols):
        column = [row_transformed[row_idx][col_idx] for row_idx in range(rows)]
        transformed_col = transform_1d(column)
        for row_idx in range(rows):
            output[row_idx][col_idx] = transformed_col[row_idx]
    return output


def fft2d(matrix: Matrix2D) -> list[list[ComplexNumber]]:
    """Compute the 2D Discrete Fourier Transform via row-column 1D FFT.

    Args:
        matrix: Non-empty rectangular 2D grid of real or :class:`ComplexNumber`
            samples with power-of-two height and width.

    Returns:
        2D complex frequency spectrum as ``list[list[ComplexNumber]]``.

    Raises:
        TypeError: If ``matrix``, any row, or any element has an invalid type.
        ValueError: If ``matrix`` is empty, jagged, contains non-finite
            numbers, or has non-power-of-two dimensions.
    """
    return _transform_2d(matrix, fft, "fft2d")


def ifft2d(spectrum: Matrix2D) -> list[list[ComplexNumber]]:
    """Compute the 2D Inverse DFT via row-column 1D IFFT.

    Args:
        spectrum: Non-empty rectangular 2D frequency spectrum with power-of-two
            height and width.

    Returns:
        Reconstructed 2D complex spatial signal as ``list[list[ComplexNumber]]``.

    Raises:
        TypeError: If ``spectrum``, any row, or any element has an invalid type.
        ValueError: If ``spectrum`` is empty, jagged, contains non-finite
            numbers, or has non-power-of-two dimensions.
    """
    return _transform_2d(spectrum, ifft, "ifft2d")


def zero_pad_2d(
    matrix: Matrix2D,
    target_rows: int,
    target_cols: int,
) -> list[list[ComplexNumber]]:
    """Zero-pad a 2D matrix with trailing ``0 + 0i`` entries to ``target_rows x target_cols``.

    Args:
        matrix: Non-empty rectangular 2D sequence of samples.
        target_rows: Desired row count, satisfying ``target_rows >= len(matrix)``.
        target_cols: Desired column count, satisfying
            ``target_cols >= len(matrix[0])``.

    Returns:
        Zero-padded ``list[list[ComplexNumber]]`` of shape
        ``target_rows x target_cols``.

    Raises:
        TypeError: If ``matrix`` is invalid or ``target_rows`` / ``target_cols``
            are not integers (booleans are rejected).
        ValueError: If ``matrix`` is empty/jagged/non-finite or target
            dimensions are smaller than the input matrix dimensions.
    """
    grid = _validate_matrix(matrix)
    _require_int(target_rows, "target_rows")
    _require_int(target_cols, "target_cols")

    rows = len(grid)
    cols = len(grid[0])
    if target_rows < rows:
        raise ValueError(
            f"target_rows ({target_rows}) must be at least the matrix height ({rows})."
        )
    if target_cols < cols:
        raise ValueError(
            f"target_cols ({target_cols}) must be at least the matrix width ({cols})."
        )

    padded = [zero_pad(row, target_cols) for row in grid]
    zero_row = [ComplexNumber(0.0, 0.0)] * target_cols
    for _ in range(target_rows - rows):
        padded.append(list(zero_row))
    return padded


def zero_pad_2d_to_power_of_two(
    matrix: Matrix2D,
    min_rows: int = 1,
    min_cols: int = 1,
) -> list[list[ComplexNumber]]:
    """Zero-pad a 2D matrix to power-of-two dimensions for :func:`fft2d`.

    Args:
        matrix: Non-empty rectangular 2D sequence of samples.
        min_rows: Positive integer lower bound on output row count. Defaults to ``1``.
        min_cols: Positive integer lower bound on output column count. Defaults to ``1``.

    Returns:
        Zero-padded ``list[list[ComplexNumber]]`` with power-of-two height and
        width at least ``max(rows, min_rows)`` and ``max(cols, min_cols)``.

    Raises:
        TypeError: If ``matrix`` is invalid or ``min_rows`` / ``min_cols`` are
            not integers.
        ValueError: If ``matrix`` is empty/jagged/non-finite or ``min_rows`` /
            ``min_cols`` are not strictly positive.
    """
    grid = _validate_matrix(matrix)
    _require_int(min_rows, "min_rows")
    _require_int(min_cols, "min_cols")
    if min_rows <= 0:
        raise ValueError(
            f"Expected a positive integer for 'min_rows', got {min_rows!r}."
        )
    if min_cols <= 0:
        raise ValueError(
            f"Expected a positive integer for 'min_cols', got {min_cols!r}."
        )

    target_rows = next_power_of_two(max(len(grid), min_rows))
    target_cols = next_power_of_two(max(len(grid[0]), min_cols))
    return zero_pad_2d(grid, target_rows, target_cols)
