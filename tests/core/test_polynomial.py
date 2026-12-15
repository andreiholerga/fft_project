"""Unit tests for Layer 1 naive vs. FFT polynomial multiplication."""

from __future__ import annotations

import math

import pytest

from fft_project.core import (
    PolynomialBenchmarkResult,
    approx_equal,
    benchmark_polynomial_multiplication,
    multiply_polynomials_fft,
    multiply_polynomials_naive,
)


class TestPolynomialMultiplicationAccuracy:
    """Verify :func:`multiply_polynomials_fft` against :func:`multiply_polynomials_naive`."""

    def test_constant_polynomials(self) -> None:
        assert multiply_polynomials_naive([3], [7]) == [21.0]
        fft_res = multiply_polynomials_fft([3], [7])
        assert len(fft_res) == 1
        assert approx_equal(fft_res[0], 21.0)

    def test_schoolbook_example_and_asymmetric_degrees(self) -> None:
        # (1 + 2x + 3x^2) * (4 + 5x + 6x^2) = 4 + 13x + 28x^2 + 27x^3 + 18x^4
        poly_a = [1, 2, 3]
        poly_b = [4, 5, 6]
        expected = [4.0, 13.0, 28.0, 27.0, 18.0]

        naive_res = multiply_polynomials_naive(poly_a, poly_b)
        fft_res = multiply_polynomials_fft(poly_a, poly_b)
        assert naive_res == expected
        for actual, target in zip(fft_res, expected, strict=True):
            assert approx_equal(actual, target)

        # Asymmetric degrees: (2 - x) * (1 + 0x + 3x^2 + 4x^3)
        asym_a = (2.0, -1.0)
        asym_b = (1.0, 0.0, 3.0, 4.0)
        naive_asym = multiply_polynomials_naive(asym_a, asym_b)
        fft_asym = multiply_polynomials_fft(asym_a, asym_b)
        for actual, target in zip(fft_asym, naive_asym, strict=True):
            assert approx_equal(actual, target)

    def test_evaluation_identity_matches_product(self) -> None:
        # P(x) * Q(x) evaluated at x=2.5 must match (P*Q)(2.5)
        poly_a = [1.5, -0.5, 2.0, 0.25, -1.25]
        poly_b = [-2.0, 3.0, 0.5, -1.0]
        product = multiply_polynomials_fft(poly_a, poly_b)

        def eval_poly(coeffs: list[float], x: float) -> float:
            total = 0.0
            for power, coeff in enumerate(coeffs):
                total += coeff * (x**power)
            return total

        x_val = 2.5
        assert approx_equal(
            eval_poly(product, x_val),
            eval_poly(poly_a, x_val) * eval_poly(poly_b, x_val),
            tolerance=1e-8,
        )

    @pytest.mark.parametrize(("len_a", "len_b"), [(1, 7), (5, 9), (16, 16), (33, 19)])
    def test_fft_matches_naive_across_sizes(self, len_a: int, len_b: int) -> None:
        poly_a = [math.sin(0.5 * i + 0.2) for i in range(len_a)]
        poly_b = [math.cos(0.3 * j - 0.4) for j in range(len_b)]

        naive_res = multiply_polynomials_naive(poly_a, poly_b)
        fft_res = multiply_polynomials_fft(poly_a, poly_b)

        assert len(fft_res) == len_a + len_b - 1
        for actual, expected in zip(fft_res, naive_res, strict=True):
            assert approx_equal(actual, expected, tolerance=1e-8)


class TestPolynomialBenchmark:
    """Timing and accuracy benchmark tests for polynomial multiplication."""

    def test_benchmark_returns_valid_metrics(self) -> None:
        small = benchmark_polynomial_multiplication(64)
        assert isinstance(small, PolynomialBenchmarkResult)
        assert small.size == 64
        assert small.naive_seconds > 0.0
        assert small.fft_seconds > 0.0
        assert small.max_abs_error < 1e-8

    def test_benchmark_scaling_ratio_improves_for_larger_polynomials(self) -> None:
        # Compare timing growth from N=64 to N=512: naive grows ~64x (O(N^2))
        # while FFT grows near ~10x (O(N log N)).
        small = benchmark_polynomial_multiplication(64)
        large = benchmark_polynomial_multiplication(512)
        assert large.max_abs_error < 1e-7
        assert large.naive_seconds > small.naive_seconds
        assert large.fft_seconds > small.fft_seconds
        naive_growth = large.naive_seconds / small.naive_seconds
        fft_growth = large.fft_seconds / small.fft_seconds
        assert fft_growth < naive_growth


class TestPolynomialValidation:
    """Input validation error handling for polynomial multiplication functions."""

    @pytest.mark.parametrize(
        "func", [multiply_polynomials_naive, multiply_polynomials_fft]
    )
    def test_rejects_empty_polynomials(self, func: object) -> None:
        with pytest.raises(ValueError, match="Polynomial 'poly_a' must contain"):
            func([], [1.0])  # type: ignore[operator]
        with pytest.raises(ValueError, match="Polynomial 'poly_b' must contain"):
            func([1.0], [])  # type: ignore[operator]

    @pytest.mark.parametrize(
        "bad_container", ["123", b"\x01\x02", bytearray(b"ab"), 42, None, {1, 2}]
    )
    @pytest.mark.parametrize(
        "func", [multiply_polynomials_naive, multiply_polynomials_fft]
    )
    def test_rejects_non_sequence_inputs(
        self, func: object, bad_container: object
    ) -> None:
        with pytest.raises(TypeError, match="Expected a sequence of real coefficients"):
            func(bad_container, [1.0])  # type: ignore[operator]

    @pytest.mark.parametrize("bad_elem", [True, False, "1.0", None, 1 + 2j, [1.0]])
    @pytest.mark.parametrize(
        "func", [multiply_polynomials_naive, multiply_polynomials_fft]
    )
    def test_rejects_invalid_coefficient_types(
        self, func: object, bad_elem: object
    ) -> None:
        with pytest.raises(TypeError, match="Coefficient at index 1 of 'poly_b'"):
            func([1.0], [1.0, bad_elem])  # type: ignore[operator]

    @pytest.mark.parametrize("bad_real", [math.nan, math.inf, -math.inf, 10**400])
    @pytest.mark.parametrize(
        "func", [multiply_polynomials_naive, multiply_polynomials_fft]
    )
    def test_rejects_non_finite_coefficients(
        self, func: object, bad_real: object
    ) -> None:
        with pytest.raises(ValueError, match="Coefficient at index 0 of 'poly_a' must be finite"):
            func([bad_real], [1.0])  # type: ignore[operator]

    @pytest.mark.parametrize("bad_size", [True, False, 64.0, "64", None])
    def test_benchmark_rejects_non_integer_size(self, bad_size: object) -> None:
        with pytest.raises(TypeError, match="Expected an integer for 'size'"):
            benchmark_polynomial_multiplication(bad_size)  # type: ignore[arg-type]

    @pytest.mark.parametrize("bad_size", [0, -1, -32])
    def test_benchmark_rejects_non_positive_size(self, bad_size: int) -> None:
        with pytest.raises(ValueError, match="Expected a positive integer for 'size'"):
            benchmark_polynomial_multiplication(bad_size)
