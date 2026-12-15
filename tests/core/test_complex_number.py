"""Unit tests for Layer 1 ComplexNumber construction and basic arithmetic."""

from __future__ import annotations

from dataclasses import FrozenInstanceError
import math

import pytest

from fft_project.core import ComplexNumber, approx_equal


class TestComplexNumberConstruction:
    """Tests for :class:`ComplexNumber` initialization, immutability, and validation."""

    def test_defaults_and_float_normalization(self) -> None:
        z_real = ComplexNumber(3)
        assert z_real.real == 3.0
        assert z_real.imag == 0.0
        assert isinstance(z_real.real, float)
        assert isinstance(z_real.imag, float)

        z_full = ComplexNumber(-2, 5)
        assert z_full.real == -2.0
        assert z_full.imag == 5.0
        assert isinstance(z_full.real, float)
        assert isinstance(z_full.imag, float)

    def test_is_immutable(self) -> None:
        z = ComplexNumber(1.0, 2.0)
        with pytest.raises(FrozenInstanceError):
            z.real = 5.0  # type: ignore[misc]

    @pytest.mark.parametrize(
        "bad_real",
        [math.nan, math.inf, -math.inf, True, False, None, "1.0", 1 + 0j, 10**400],
    )
    def test_rejects_invalid_real_component(self, bad_real: object) -> None:
        with pytest.raises(ValueError, match="Real component"):
            ComplexNumber(bad_real, 0.0)  # type: ignore[arg-type]

    @pytest.mark.parametrize(
        "bad_imag",
        [math.nan, math.inf, -math.inf, True, False, None, "2.0", 0 + 1j, 10**400],
    )
    def test_rejects_invalid_imag_component(self, bad_imag: object) -> None:
        with pytest.raises(ValueError, match="Imaginary component"):
            ComplexNumber(0.0, bad_imag)  # type: ignore[arg-type]


class TestComplexNumberArithmetic:
    """Tests for unary negation and binary arithmetic operators."""

    def test_negation(self) -> None:
        z = ComplexNumber(3.5, -2.0)
        assert -z == ComplexNumber(-3.5, 2.0)

    def test_addition_and_subtraction(self) -> None:
        a = ComplexNumber(3.0, 4.0)
        b = ComplexNumber(1.5, -2.5)
        assert a + b == ComplexNumber(4.5, 1.5)
        assert a - b == ComplexNumber(1.5, 6.5)

    def test_multiplication(self) -> None:
        a = ComplexNumber(3.0, 2.0)
        b = ComplexNumber(1.0, 7.0)
        # (3 + 2i)(1 + 7i) = (3 - 14) + (21 + 2)i = -11 + 23i
        assert a * b == ComplexNumber(-11.0, 23.0)

        i = ComplexNumber(0.0, 1.0)
        assert i * i == ComplexNumber(-1.0, 0.0)

    def test_division_real_dominant_and_purely_real(self) -> None:
        # |c| >= |d| branch: (3 + 2i) / (4 - 3i) = (6 + 17i) / 25
        q = ComplexNumber(3.0, 2.0) / ComplexNumber(4.0, -3.0)
        assert approx_equal(q.real, 6.0 / 25.0)
        assert approx_equal(q.imag, 17.0 / 25.0)

        # Purely real denominator
        q_real = ComplexNumber(6.0, -8.0) / ComplexNumber(2.0, 0.0)
        assert approx_equal(q_real.real, 3.0)
        assert approx_equal(q_real.imag, -4.0)

    def test_division_imag_dominant_and_purely_imag(self) -> None:
        # |d| > |c| branch: (3 + 2i) / (1 + 4i) = (11 - 10i) / 17
        q = ComplexNumber(3.0, 2.0) / ComplexNumber(1.0, 4.0)
        assert approx_equal(q.real, 11.0 / 17.0)
        assert approx_equal(q.imag, -10.0 / 17.0)

        # Purely imaginary denominator: (4 + 6i) / (2i) = 3 - 2i
        q_imag = ComplexNumber(4.0, 6.0) / ComplexNumber(0.0, 2.0)
        assert approx_equal(q_imag.real, 3.0)
        assert approx_equal(q_imag.imag, -2.0)

    def test_division_avoids_spurious_overflow_on_large_operands(self) -> None:
        big = ComplexNumber(1e200, 1e200)
        quotient = big / big
        assert approx_equal(quotient.real, 1.0)
        assert approx_equal(quotient.imag, 0.0)

    def test_division_by_zero_raises(self) -> None:
        z = ComplexNumber(1.0, 2.0)
        with pytest.raises(ZeroDivisionError, match="Cannot divide by zero"):
            _ = z / ComplexNumber(0.0, 0.0)

    @pytest.mark.parametrize("other", [1, 2.5, 1 + 2j, "1+2j", None])
    def test_non_complex_number_operands_raise_type_error(self, other: object) -> None:
        z = ComplexNumber(1.0, 2.0)
        assert z.__add__(other) is NotImplemented
        assert z.__sub__(other) is NotImplemented
        assert z.__mul__(other) is NotImplemented
        assert z.__truediv__(other) is NotImplemented

        with pytest.raises(TypeError):
            _ = z + other  # type: ignore[operator]
        with pytest.raises(TypeError):
            _ = z - other  # type: ignore[operator]
        with pytest.raises(TypeError):
            _ = z * other  # type: ignore[operator]
        with pytest.raises(TypeError):
            _ = z / other  # type: ignore[operator]
