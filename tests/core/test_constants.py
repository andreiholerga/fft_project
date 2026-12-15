"""Unit tests for Layer 1 numerical constants and validation helpers."""

from __future__ import annotations

import math

import pytest

from fft_project.core.constants import (
    EPSILON,
    approx_equal,
    is_finite_number,
    is_power_of_two,
    next_power_of_two,
)


class TestIsFiniteNumber:
    """Tests for :func:`is_finite_number`."""

    @pytest.mark.parametrize("value", [0, 1, -42, 0.0, -0.0, 3.14159, 1e308, -1e-308])
    def test_accepts_finite_ints_and_floats(self, value: int | float) -> None:
        assert is_finite_number(value) is True

    @pytest.mark.parametrize(
        "value",
        [
            math.nan,
            math.inf,
            -math.inf,
            True,
            False,
            None,
            "1.5",
            1 + 2j,
            [1.0],
            10**400,
        ],
    )
    def test_rejects_non_finite_booleans_and_invalid_types(self, value: object) -> None:
        assert is_finite_number(value) is False


class TestApproxEqual:
    """Tests for :func:`approx_equal`."""

    def test_default_epsilon_constant(self) -> None:
        assert EPSILON == 1e-9

    def test_equal_within_default_tolerance(self) -> None:
        assert approx_equal(1.0, 1.0 + 5e-10) is True
        assert approx_equal(0.0, EPSILON) is True
        assert approx_equal(1.0, 1.0 + 2e-9) is False

    def test_custom_tolerance_including_zero(self) -> None:
        assert approx_equal(2.5, 2.55, tolerance=0.1) is True
        assert approx_equal(2.5, 2.55, tolerance=0.01) is False
        assert approx_equal(3, 3.0, tolerance=0.0) is True
        assert approx_equal(3.0, 3.0001, tolerance=0.0) is False

    @pytest.mark.parametrize("bad_a", [math.nan, math.inf, -math.inf, True, "1"])
    def test_raises_for_invalid_first_operand(self, bad_a: object) -> None:
        with pytest.raises(ValueError, match="First operand"):
            approx_equal(bad_a, 1.0)  # type: ignore[arg-type]

    @pytest.mark.parametrize("bad_b", [math.nan, math.inf, -math.inf, False, None])
    def test_raises_for_invalid_second_operand(self, bad_b: object) -> None:
        with pytest.raises(ValueError, match="Second operand"):
            approx_equal(1.0, bad_b)  # type: ignore[arg-type]

    @pytest.mark.parametrize("bad_tol", [-1e-12, -1.0, math.nan, math.inf, True, "0.1"])
    def test_raises_for_invalid_tolerance(self, bad_tol: object) -> None:
        with pytest.raises(ValueError, match="Tolerance"):
            approx_equal(1.0, 1.0, tolerance=bad_tol)  # type: ignore[arg-type]


class TestIsPowerOfTwo:
    """Tests for :func:`is_power_of_two`."""

    @pytest.mark.parametrize("n", [1, 2, 4, 8, 16, 64, 1024, 65536])
    def test_returns_true_for_powers_of_two(self, n: int) -> None:
        assert is_power_of_two(n) is True

    @pytest.mark.parametrize("n", [-16, -2, -1, 0, 3, 5, 6, 7, 9, 12, 100, 1023])
    def test_returns_false_for_non_powers_of_two_and_non_positive(self, n: int) -> None:
        assert is_power_of_two(n) is False

    @pytest.mark.parametrize("bad_n", [True, False, 4.0, "8", None, 2 + 0j])
    def test_raises_type_error_for_non_integers(self, bad_n: object) -> None:
        with pytest.raises(TypeError, match="Expected an integer"):
            is_power_of_two(bad_n)  # type: ignore[arg-type]


class TestNextPowerOfTwo:
    """Tests for :func:`next_power_of_two`."""

    @pytest.mark.parametrize(
        ("n", "expected"),
        [
            (1, 1),
            (2, 2),
            (3, 4),
            (4, 4),
            (5, 8),
            (7, 8),
            (8, 8),
            (9, 16),
            (17, 32),
            (1023, 1024),
            (1024, 1024),
            (1025, 2048),
        ],
    )
    def test_returns_smallest_power_of_two_ge_n(self, n: int, expected: int) -> None:
        assert next_power_of_two(n) == expected

    @pytest.mark.parametrize("bad_n", [0, -1, -16])
    def test_raises_value_error_for_non_positive_integers(self, bad_n: int) -> None:
        with pytest.raises(ValueError, match="Expected a positive integer"):
            next_power_of_two(bad_n)

    @pytest.mark.parametrize("bad_n", [True, False, 4.0, "8", None, 2 + 0j])
    def test_raises_type_error_for_non_integers(self, bad_n: object) -> None:
        with pytest.raises(TypeError, match="Expected an integer"):
            next_power_of_two(bad_n)  # type: ignore[arg-type]
