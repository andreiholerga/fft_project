"""Unit tests for Layer 1 reference O(N^2) DFT and IDFT."""

from __future__ import annotations

import math

import pytest

from fft_project.core import ComplexNumber, approx_equal, dft, idft


class TestDftAnalyticalSignals:
    """Analytical signal verification for :func:`dft` and :func:`idft`."""

    def test_single_sample_signal(self) -> None:
        z = ComplexNumber(2.5, -1.5)
        spectrum = dft([z])
        assert len(spectrum) == 1
        assert spectrum[0].approx_equal(z)
        assert idft(spectrum)[0].approx_equal(z)

    def test_unit_impulse_produces_flat_spectrum(self) -> None:
        spectrum = dft([1, 0, 0, 0])
        assert len(spectrum) == 4
        for freq_bin in spectrum:
            assert freq_bin.approx_equal(ComplexNumber(1.0, 0.0))

    def test_constant_dc_signal(self) -> None:
        spectrum = dft([3.0, 3.0, 3.0, 3.0])
        assert spectrum[0].approx_equal(ComplexNumber(12.0, 0.0))
        for freq_bin in spectrum[1:]:
            assert freq_bin.approx_equal(ComplexNumber(0.0, 0.0))

    def test_pure_cosine_and_sine_waves(self) -> None:
        n_samples = 8
        freq = 2
        cosine = [
            math.cos(2.0 * math.pi * freq * n / n_samples) for n in range(n_samples)
        ]
        cos_spec = dft(cosine)
        for k, freq_bin in enumerate(cos_spec):
            expected = (
                ComplexNumber(n_samples / 2.0, 0.0)
                if k in (freq, n_samples - freq)
                else ComplexNumber(0.0, 0.0)
            )
            assert freq_bin.approx_equal(expected)

        sine = [
            math.sin(2.0 * math.pi * freq * n / n_samples) for n in range(n_samples)
        ]
        sin_spec = dft(sine)
        for k, freq_bin in enumerate(sin_spec):
            if k == freq:
                expected = ComplexNumber(0.0, -n_samples / 2.0)
            elif k == n_samples - freq:
                expected = ComplexNumber(0.0, n_samples / 2.0)
            else:
                expected = ComplexNumber(0.0, 0.0)
            assert freq_bin.approx_equal(expected)

    def test_non_power_of_two_lengths(self) -> None:
        # Length 3 and length 5 signals (tuple input also accepted)
        signal_3 = (1.0, 2.0, 3.0)
        spec_3 = dft(signal_3)
        assert spec_3[0].approx_equal(ComplexNumber(6.0, 0.0))
        recovered_3 = idft(spec_3)
        for original, rebuilt in zip(signal_3, recovered_3, strict=True):
            assert rebuilt.approx_equal(ComplexNumber(original, 0.0))

        signal_5 = [
            ComplexNumber(1.0, -1.0),
            ComplexNumber(0.5, 2.0),
            ComplexNumber(-3.0, 0.25),
            ComplexNumber(4.0, -0.5),
            ComplexNumber(-1.25, 1.75),
        ]
        recovered_5 = idft(dft(signal_5))
        for original, rebuilt in zip(signal_5, recovered_5, strict=True):
            assert rebuilt.approx_equal(original)


class TestDftIdentities:
    """Round-trip reconstruction and Parseval's energy conservation theorem."""

    def test_round_trip_and_parseval_theorem(self) -> None:
        signal = [
            ComplexNumber(1.2, -0.4),
            ComplexNumber(-2.5, 3.1),
            ComplexNumber(0.0, -1.7),
            ComplexNumber(4.3, 0.8),
            ComplexNumber(-0.9, -2.2),
            ComplexNumber(2.1, 1.4),
        ]
        spectrum = dft(signal)
        reconstructed = idft(spectrum)

        assert len(reconstructed) == len(signal)
        for original, rebuilt in zip(signal, reconstructed, strict=True):
            assert rebuilt.approx_equal(original)

        time_energy = sum(sample.magnitude() ** 2 for sample in signal)
        freq_energy = sum(freq_bin.magnitude() ** 2 for freq_bin in spectrum) / len(
            signal
        )
        assert approx_equal(time_energy, freq_energy)


class TestDftValidation:
    """Input validation error handling for :func:`dft` and :func:`idft`."""

    @pytest.mark.parametrize("func", [dft, idft])
    def test_rejects_empty_sequence(self, func: object) -> None:
        with pytest.raises(ValueError, match="at least one sample"):
            func([])  # type: ignore[operator]

    @pytest.mark.parametrize("bad_container", ["1234", b"\x01\x02", bytearray(b"ab"), 42, None, {1, 2}])
    @pytest.mark.parametrize("func", [dft, idft])
    def test_rejects_non_sequence_or_string_bytes(
        self, func: object, bad_container: object
    ) -> None:
        with pytest.raises(TypeError, match="Expected a sequence"):
            func(bad_container)  # type: ignore[operator]

    @pytest.mark.parametrize("bad_elem", [True, False, "1.0", None, 1 + 2j, [1.0]])
    @pytest.mark.parametrize("func", [dft, idft])
    def test_rejects_invalid_element_types(
        self, func: object, bad_elem: object
    ) -> None:
        with pytest.raises(TypeError, match="Sample at index 1"):
            func([1.0, bad_elem])  # type: ignore[operator]

    @pytest.mark.parametrize("bad_real", [math.nan, math.inf, -math.inf, 10**400])
    @pytest.mark.parametrize("func", [dft, idft])
    def test_rejects_non_finite_real_elements(
        self, func: object, bad_real: object
    ) -> None:
        with pytest.raises(ValueError, match="Sample at index 1 must be a finite"):
            func([1.0, bad_real])  # type: ignore[operator]
