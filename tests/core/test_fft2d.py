"""Unit tests for Layer 1 2D row-column FFT, IFFT, and 2D zero-padding."""

from __future__ import annotations

import math

import pytest

from fft_project.core import (
    ComplexNumber,
    approx_equal,
    fft2d,
    ifft2d,
    zero_pad_2d,
    zero_pad_2d_to_power_of_two,
)


def _dft2d_oracle(matrix: list[list[ComplexNumber]]) -> list[list[ComplexNumber]]:
    """Direct O(R^2 * C^2) 2D DFT oracle for small-grid verification."""
    rows = len(matrix)
    cols = len(matrix[0])
    result: list[list[ComplexNumber]] = []
    for u in range(rows):
        out_row: list[ComplexNumber] = []
        for v in range(cols):
            acc = ComplexNumber(0.0, 0.0)
            for r in range(rows):
                for c in range(cols):
                    angle = -2.0 * math.pi * ((u * r / rows) + (v * c / cols))
                    acc = acc + matrix[r][c] * ComplexNumber.from_polar(1.0, angle)
            out_row.append(acc)
        result.append(out_row)
    return result


class TestFft2dCorrectness:
    """Verify :func:`fft2d` and :func:`ifft2d` against direct 2D DFT & identities."""

    @pytest.mark.parametrize(("rows", "cols"), [(1, 1), (1, 4), (4, 1), (2, 4), (4, 2), (4, 4), (8, 4)])
    def test_fft2d_matches_oracle_and_round_trips(self, rows: int, cols: int) -> None:
        matrix = [
            [
                ComplexNumber(
                    math.sin(0.6 * r + 0.4 * c),
                    math.cos(0.3 * r - 0.7 * c),
                )
                for c in range(cols)
            ]
            for r in range(rows)
        ]

        expected = _dft2d_oracle(matrix)
        actual = fft2d(matrix)
        assert len(actual) == rows
        assert all(len(row) == cols for row in actual)

        for r in range(rows):
            for c in range(cols):
                assert actual[r][c].approx_equal(expected[r][c], tolerance=1e-8)

        reconstructed = ifft2d(actual)
        for r in range(rows):
            for c in range(cols):
                assert reconstructed[r][c].approx_equal(matrix[r][c], tolerance=1e-8)

    def test_2d_impulse_and_dc_plane(self) -> None:
        impulse = [
            [1, 0, 0, 0],
            [0, 0, 0, 0],
            [0, 0, 0, 0],
            [0, 0, 0, 0],
        ]
        spec = fft2d(impulse)
        for row in spec:
            for val in row:
                assert val.approx_equal(ComplexNumber(1.0, 0.0))

        dc_plane = [[2.5] * 4 for _ in range(4)]
        dc_spec = fft2d(dc_plane)
        assert dc_spec[0][0].approx_equal(ComplexNumber(40.0, 0.0))
        for r in range(4):
            for c in range(4):
                if (r, c) != (0, 0):
                    assert dc_spec[r][c].approx_equal(ComplexNumber(0.0, 0.0))

    def test_2d_parseval_energy_conservation(self) -> None:
        rows, cols = 8, 16
        matrix = [
            [math.sin(0.5 * r + 0.2) * math.cos(0.3 * c) for c in range(cols)]
            for r in range(rows)
        ]
        spectrum = fft2d(matrix)
        spatial_energy = sum(val * val for row in matrix for val in row)
        freq_energy = sum(
            cell.magnitude() ** 2 for row in spectrum for cell in row
        ) / (rows * cols)
        assert approx_equal(spatial_energy, freq_energy, tolerance=1e-7)


class TestZeroPad2dHelpers:
    """Tests for :func:`zero_pad_2d` and :func:`zero_pad_2d_to_power_of_two`."""

    def test_zero_pad_2d_and_power_of_two_integration(self) -> None:
        rect = [
            [1, 2, 3],
            [4, 5, 6],
        ]
        exact = zero_pad_2d(rect, 2, 3)
        assert len(exact) == 2
        assert len(exact[0]) == 3

        padded = zero_pad_2d(rect, 3, 5)
        assert len(padded) == 3
        assert len(padded[0]) == 5
        assert padded[0][:3] == [
            ComplexNumber(1.0, 0.0),
            ComplexNumber(2.0, 0.0),
            ComplexNumber(3.0, 0.0),
        ]
        assert padded[0][3:] == [ComplexNumber(0.0, 0.0)] * 2
        assert padded[2] == [ComplexNumber(0.0, 0.0)] * 5

        pow2 = zero_pad_2d_to_power_of_two(rect, min_rows=3, min_cols=4)
        assert len(pow2) == 4
        assert len(pow2[0]) == 4
        rebuilt = ifft2d(fft2d(pow2))
        for r in range(2):
            for c in range(3):
                assert rebuilt[r][c].approx_equal(ComplexNumber(float(rect[r][c]), 0.0))


class TestFft2dValidation:
    """Input validation error handling for 2D FFT and padding helpers."""

    @pytest.mark.parametrize("func", [fft2d, ifft2d])
    def test_rejects_empty_outer_or_inner(self, func: object) -> None:
        with pytest.raises(ValueError, match="at least one row"):
            func([])  # type: ignore[operator]
        with pytest.raises(ValueError, match="at least one sample"):
            func([[]])  # type: ignore[operator]

    @pytest.mark.parametrize(
        "bad_matrix", ["abc", b"\x01\x02", bytearray(b"ab"), 42, None, {1, 2}]
    )
    @pytest.mark.parametrize("func", [fft2d, ifft2d])
    def test_rejects_non_sequence_outer(
        self, func: object, bad_matrix: object
    ) -> None:
        with pytest.raises(TypeError, match="Expected a 2D sequence"):
            func(bad_matrix)  # type: ignore[operator]

    @pytest.mark.parametrize("func", [fft2d, ifft2d])
    def test_rejects_jagged_matrix(self, func: object) -> None:
        with pytest.raises(ValueError, match="must be rectangular"):
            func([[1.0, 2.0], [3.0]])  # type: ignore[operator]

    @pytest.mark.parametrize(("rows", "cols"), [(3, 4), (4, 3), (3, 5), (6, 2)])
    @pytest.mark.parametrize("func", [fft2d, ifft2d])
    def test_rejects_non_power_of_two_dimensions(
        self, func: object, rows: int, cols: int
    ) -> None:
        matrix = [[1.0] * cols for _ in range(rows)]
        with pytest.raises(ValueError, match="requires power-of-two dimensions"):
            func(matrix)  # type: ignore[operator]

    def test_rejects_invalid_element_and_padding_bounds(self) -> None:
        with pytest.raises(ValueError, match="Sample at index 0 must be a finite"):
            fft2d([[math.nan]])

        with pytest.raises(TypeError, match="Expected an integer for 'target_rows'"):
            zero_pad_2d([[1]], True, 2)
        with pytest.raises(TypeError, match="Expected an integer for 'target_cols'"):
            zero_pad_2d([[1]], 2, 2.0)  # type: ignore[arg-type]
        with pytest.raises(ValueError, match="target_rows"):
            zero_pad_2d([[1], [2]], 1, 1)
        with pytest.raises(ValueError, match="target_cols"):
            zero_pad_2d([[1, 2]], 2, 1)

        with pytest.raises(TypeError, match="Expected an integer for 'min_rows'"):
            zero_pad_2d_to_power_of_two([[1]], min_rows=False)
        with pytest.raises(TypeError, match="Expected an integer for 'min_cols'"):
            zero_pad_2d_to_power_of_two([[1]], min_cols="4")  # type: ignore[arg-type]
        with pytest.raises(ValueError, match="min_rows"):
            zero_pad_2d_to_power_of_two([[1]], min_rows=0)
        with pytest.raises(ValueError, match="min_cols"):
            zero_pad_2d_to_power_of_two([[1]], min_cols=-2)
