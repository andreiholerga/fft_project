"""Unit tests for Layer 1 Hann window and overlap-add STFT/ISTFT."""

from __future__ import annotations

import math

import pytest

from fft_project.core import ComplexNumber, approx_equal, hann_window, istft, stft


class TestHannWindow:
    """Tests for :func:`hann_window`."""

    def test_periodic_hann_values_and_symmetry(self) -> None:
        w2 = hann_window(2)
        assert approx_equal(w2[0], 0.0)
        assert approx_equal(w2[1], 1.0)

        w4 = hann_window(4)
        for actual, expected in zip(w4, [0.0, 0.5, 1.0, 0.5], strict=True):
            assert approx_equal(actual, expected)

        w16 = hann_window(16)
        assert approx_equal(w16[0], 0.0)
        assert approx_equal(w16[8], 1.0)
        for k in range(1, 8):
            assert approx_equal(w16[k], w16[16 - k])

    @pytest.mark.parametrize("bad_size", [True, False, 8.0, "16", None])
    def test_rejects_non_integer_window_size(self, bad_size: object) -> None:
        with pytest.raises(TypeError, match="Expected an integer for 'window_size'"):
            hann_window(bad_size)  # type: ignore[arg-type]

    @pytest.mark.parametrize("bad_size", [1, 0, -4])
    def test_rejects_window_size_below_two(self, bad_size: int) -> None:
        with pytest.raises(ValueError, match="window_size >= 2"):
            hann_window(bad_size)


class TestStftRoundTrip:
    """Round-trip reconstruction and spectral localization tests for STFT/ISTFT."""

    @pytest.mark.parametrize(
        ("length", "window_size", "hop_size"),
        [
            (1, 2, 1),
            (5, 4, 2),
            (17, 8, 4),
            (31, 8, 2),
            (40, 16, 8),
            (50, 16, 5),
            (128, 32, 8),
        ],
    )
    def test_round_trip_reconstruction_real_signals(
        self, length: int, window_size: int, hop_size: int
    ) -> None:
        signal = [
            math.sin(0.35 * n + 0.2) + 0.4 * math.cos(1.1 * n - 0.5)
            for n in range(length)
        ]
        frames = stft(signal, window_size=window_size, hop_size=hop_size)
        assert len(frames) >= 2
        assert all(len(frame) == window_size for frame in frames)

        rebuilt = istft(frames, hop_size=hop_size, original_length=length)
        assert len(rebuilt) == length
        for expected, actual in zip(signal, rebuilt, strict=True):
            assert actual.approx_equal(ComplexNumber(expected, 0.0), tolerance=1e-8)

    def test_round_trip_complex_signal_and_default_length_trimming(self) -> None:
        signal = [
            ComplexNumber(math.cos(0.4 * n), math.sin(0.7 * n)) for n in range(32)
        ]
        frames = stft(signal, window_size=16, hop_size=8)
        rebuilt_exact = istft(frames, hop_size=8, original_length=len(signal))
        for expected, actual in zip(signal, rebuilt_exact, strict=True):
            assert actual.approx_equal(expected, tolerance=1e-8)

        # Without original_length, leading samples still match and extra trailing
        # samples (if any) are zeros from right-padding.
        rebuilt_untrimmed = istft(frames, hop_size=8)
        assert len(rebuilt_untrimmed) >= len(signal)
        for index, expected in enumerate(signal):
            assert rebuilt_untrimmed[index].approx_equal(expected, tolerance=1e-8)

    def test_chirp_time_frequency_localization(self) -> None:
        # First half is low frequency (bin 2 of 32), second half is higher frequency (bin 8 of 32).
        window_size = 32
        hop_size = 8
        low_half = [math.sin(2.0 * math.pi * 2 * n / window_size) for n in range(64)]
        high_half = [math.sin(2.0 * math.pi * 8 * n / window_size) for n in range(64)]
        frames = stft(low_half + high_half, window_size=window_size, hop_size=hop_size)

        early_frame = frames[3]
        late_frame = frames[-4]
        early_peak_bin = max(range(window_size // 2), key=lambda k: early_frame[k].magnitude())
        late_peak_bin = max(range(window_size // 2), key=lambda k: late_frame[k].magnitude())
        assert early_peak_bin == 2
        assert late_peak_bin == 8


class TestStftValidation:
    """Input validation error handling for :func:`stft` and :func:`istft`."""

    def test_stft_rejects_invalid_signal_and_params(self) -> None:
        with pytest.raises(ValueError, match="at least one sample"):
            stft([])
        with pytest.raises(ValueError, match="power of two >= 2"):
            stft([1.0, 2.0], window_size=6, hop_size=2)
        with pytest.raises(ValueError, match="power of two >= 2"):
            stft([1.0, 2.0], window_size=1, hop_size=1)
        with pytest.raises(ValueError, match="1 <= hop_size < window_size"):
            stft([1.0, 2.0], window_size=8, hop_size=0)
        with pytest.raises(ValueError, match="1 <= hop_size < window_size"):
            stft([1.0, 2.0], window_size=8, hop_size=8)
        with pytest.raises(TypeError, match="Expected an integer for 'hop_size'"):
            stft([1.0, 2.0], window_size=8, hop_size=True)

    @pytest.mark.parametrize(
        "bad_spec", ["abc", b"\x01\x02", bytearray(b"ab"), 42, None, {1}]
    )
    def test_istft_rejects_non_sequence_spectrogram(self, bad_spec: object) -> None:
        with pytest.raises(TypeError, match="Expected a sequence of spectral frames"):
            istft(bad_spec)  # type: ignore[arg-type]

    def test_istft_rejects_empty_jagged_or_invalid_lengths(self) -> None:
        with pytest.raises(ValueError, match="at least one frame"):
            istft([])
        with pytest.raises(ValueError, match="equal length"):
            istft([[1, 2, 3, 4], [1, 2]])
        with pytest.raises(ValueError, match="power of two >= 2"):
            istft([[1, 2, 3]], hop_size=1)

        valid_frames = stft([1.0, 2.0, 3.0, 4.0], window_size=4, hop_size=2)
        with pytest.raises(TypeError, match="Expected an integer for 'original_length'"):
            istft(valid_frames, hop_size=2, original_length=False)
        with pytest.raises(ValueError, match="positive integer for 'original_length'"):
            istft(valid_frames, hop_size=2, original_length=0)
        with pytest.raises(ValueError, match="exceeds reconstructed capacity"):
            istft(valid_frames, hop_size=2, original_length=1000)

        single_frame = [[ComplexNumber(1.0, 0.0)] * 4]
        with pytest.raises(ValueError, match="not contain enough frames"):
            istft(single_frame, hop_size=2)
