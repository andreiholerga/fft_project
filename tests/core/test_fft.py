"""Unit tests for Layer 1 O(N log N) Cooley-Tukey FFT and IFFT."""

from __future__ import annotations

import math

import pytest

from fft_project.core import ComplexNumber, approx_equal, dft, fft, idft, ifft


def _make_deterministic_complex_signal(length: int) -> list[ComplexNumber]:
    """Generate a deterministic complex-valued signal of a given length."""
    return [
        ComplexNumber(
            math.sin(0.7 * n + 0.3) + 0.5 * math.cos(1.9 * n),
            math.cos(0.4 * n - 0.8) - 0.25 * math.sin(2.3 * n),
        )
        for n in range(length)
    ]


class TestFftMatchesDftOracle:
    """Verify Cooley-Tukey :func:`fft` and :func:`ifft` against :func:`dft`/:func:`idft`."""

    @pytest.mark.parametrize("length", [1, 2, 4, 8, 16, 32, 64])
    def test_fft_and_ifft_match_dft_oracle_for_complex_signals(
        self, length: int
    ) -> None:
        signal = _make_deterministic_complex_signal(length)
        expected_spectrum = dft(signal)
        actual_spectrum = fft(signal)

        assert len(actual_spectrum) == length
        for actual_bin, expected_bin in zip(
            actual_spectrum, expected_spectrum, strict=True
        ):
            assert actual_bin.approx_equal(expected_bin)

        expected_time = idft(expected_spectrum)
        actual_time = ifft(actual_spectrum)
        assert len(actual_time) == length
        for rebuilt, oracle_rebuilt, original in zip(
            actual_time, expected_time, signal, strict=True
        ):
            assert rebuilt.approx_equal(oracle_rebuilt)
            assert rebuilt.approx_equal(original)

    @pytest.mark.parametrize("length", [1, 2, 4, 8, 16, 32])
    def test_fft_matches_dft_oracle_for_real_signals(self, length: int) -> None:
        real_signal = tuple(math.cos(2.0 * math.pi * 3 * n / length) for n in range(length))
        actual = fft(real_signal)
        expected = dft(real_signal)
        for actual_bin, expected_bin in zip(actual, expected, strict=True):
            assert actual_bin.approx_equal(expected_bin)

    def test_single_sample_ifft_preserves_value(self) -> None:
        z = ComplexNumber(-3.25, 4.5)
        assert ifft([z])[0].approx_equal(z)
        assert fft([z])[0].approx_equal(z)

    def test_larger_power_of_two_round_trip_and_parseval(self) -> None:
        length = 256
        signal = _make_deterministic_complex_signal(length)
        spectrum = fft(signal)
        reconstructed = ifft(spectrum)

        for original, rebuilt in zip(signal, reconstructed, strict=True):
            assert rebuilt.approx_equal(original, tolerance=1e-8)

        time_energy = sum(sample.magnitude() ** 2 for sample in signal)
        freq_energy = sum(freq_bin.magnitude() ** 2 for freq_bin in spectrum) / length
        assert approx_equal(time_energy, freq_energy, tolerance=1e-7)

    def test_linearity_property(self) -> None:
        a = ComplexNumber(2.0, -1.0)
        b = ComplexNumber(-0.5, 1.5)
        x = _make_deterministic_complex_signal(16)
        y = [ComplexNumber(math.sin(n), math.cos(2 * n)) for n in range(16)]
        combined = [a * xi + b * yi for xi, yi in zip(x, y, strict=True)]

        lhs = fft(combined)
        fx = fft(x)
        fy = fft(y)
        rhs = [a * xk + b * yk for xk, yk in zip(fx, fy, strict=True)]

        for left_bin, right_bin in zip(lhs, rhs, strict=True):
            assert left_bin.approx_equal(right_bin)


class TestFftValidation:
    """Input validation error handling for :func:`fft` and :func:`ifft`."""

    @pytest.mark.parametrize("func", [fft, ifft])
    def test_rejects_empty_sequence(self, func: object) -> None:
        with pytest.raises(ValueError, match="at least one sample"):
            func([])  # type: ignore[operator]

    @pytest.mark.parametrize("bad_len", [3, 5, 6, 7, 9, 10, 12, 15, 17, 31])
    @pytest.mark.parametrize("func", [fft, ifft])
    def test_rejects_non_power_of_two_lengths(
        self, func: object, bad_len: int
    ) -> None:
        with pytest.raises(ValueError, match="power-of-two sample count"):
            func([float(i) for i in range(bad_len)])  # type: ignore[operator]

    @pytest.mark.parametrize(
        "bad_container", ["1234", b"\x01\x02", bytearray(b"ab"), 42, None, {1, 2}]
    )
    @pytest.mark.parametrize("func", [fft, ifft])
    def test_rejects_non_sequence_or_string_bytes(
        self, func: object, bad_container: object
    ) -> None:
        with pytest.raises(TypeError, match="Expected a sequence"):
            func(bad_container)  # type: ignore[operator]

    @pytest.mark.parametrize("bad_elem", [True, False, "1.0", None, 1 + 2j, [1.0]])
    @pytest.mark.parametrize("func", [fft, ifft])
    def test_rejects_invalid_element_types(
        self, func: object, bad_elem: object
    ) -> None:
        with pytest.raises(TypeError, match="Sample at index 1"):
            func([1.0, bad_elem])  # type: ignore[operator]

    @pytest.mark.parametrize("bad_real", [math.nan, math.inf, -math.inf, 10**400])
    @pytest.mark.parametrize("func", [fft, ifft])
    def test_rejects_non_finite_real_elements(
        self, func: object, bad_real: object
    ) -> None:
        with pytest.raises(ValueError, match="Sample at index 1 must be a finite"):
            func([1.0, bad_real])  # type: ignore[operator]
