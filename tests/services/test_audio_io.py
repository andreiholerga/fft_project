"""Unit tests for Layer 2 WAV I/O and synthetic audio signal generators."""

from __future__ import annotations

import math
from pathlib import Path
import struct
import wave

import pytest

from fft_project.core import approx_equal
from fft_project.services import (
    ValidationError,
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


class TestWavReadWrite:
    """Round-trip WAV file reading and writing tests."""

    def test_mono_16bit_wav_round_trip_and_peak_normalization(
        self, tmp_path: Path
    ) -> None:
        samples = [0.5 * math.sin(2.0 * math.pi * 440.0 * i / 8000) for i in range(400)]
        wav_path = tmp_path / "nested" / "mono.wav"
        written = write_wav(wav_path, samples, sample_rate=8000, normalize=False)
        assert written == wav_path
        assert wav_path.is_file()

        loaded, sr = read_wav(wav_path)
        assert sr == 8000
        assert len(loaded) == len(samples)
        for expected, actual in zip(samples, loaded, strict=True):
            assert approx_equal(expected, actual, tolerance=1e-4)

        # Loud signal (> 1.0) gets peak-normalized when normalize=True
        loud = [2.0, -4.0, 1.0, 0.0]
        loud_path = tmp_path / "loud.wav"
        write_wav(loud_path, loud, sample_rate=16000, normalize=True)
        loaded_loud, sr_loud = read_wav(loud_path)
        assert sr_loud == 16000
        assert approx_equal(loaded_loud[0], 0.5, tolerance=1e-4)
        assert approx_equal(loaded_loud[1], -1.0, tolerance=1e-4)

    def test_stereo_wav_round_trip_and_mono_downmix(self, tmp_path: Path) -> None:
        left = [0.8, -0.4, 0.2, 0.0]
        right = [-0.2, 0.4, 0.6, -0.8]
        stereo_path = tmp_path / "stereo.wav"
        write_stereo_wav(stereo_path, left, right, sample_rate=22050)

        channels, sr = read_wav_channels(stereo_path)
        assert sr == 22050
        assert len(channels) == 2
        for a, b in zip(left, channels[0], strict=True):
            assert approx_equal(a, b, tolerance=1e-4)
        for a, b in zip(right, channels[1], strict=True):
            assert approx_equal(a, b, tolerance=1e-4)

        mono, sr_mono = read_wav(stereo_path)
        assert sr_mono == 22050
        for idx in range(4):
            assert approx_equal(mono[idx], 0.5 * (left[idx] + right[idx]), tolerance=1e-4)

    def test_reads_8bit_and_32bit_pcm_wavs(self, tmp_path: Path) -> None:
        path_8 = tmp_path / "pcm8.wav"
        with wave.open(str(path_8), "wb") as wf:
            wf.setnchannels(1)
            wf.setsampwidth(1)
            wf.setframerate(8000)
            wf.writeframes(bytes([128, 255, 0]))
        buf_8, sr_8 = read_wav(path_8)
        assert sr_8 == 8000
        assert approx_equal(buf_8[0], 0.0, tolerance=1e-3)
        assert buf_8[1] > 0.95
        assert buf_8[2] == -1.0

        path_32 = tmp_path / "pcm32.wav"
        with wave.open(str(path_32), "wb") as wf:
            wf.setnchannels(1)
            wf.setsampwidth(4)
            wf.setframerate(16000)
            wf.writeframes(struct.pack("<2i", 1073741824, -1073741824))
        buf_32, sr_32 = read_wav(path_32)
        assert sr_32 == 16000
        assert approx_equal(buf_32[0], 0.5, tolerance=1e-6)
        assert approx_equal(buf_32[1], -0.5, tolerance=1e-6)


class TestSyntheticGeneratorsAndSnr:
    """Tests for tone, noise, demo generators, and :func:`compute_snr_db`."""

    def test_tone_and_noise_calibration(self) -> None:
        default_amp_tone = generate_tone_signal(
            [440.0], duration_seconds=0.1, sample_rate=8000
        )
        assert len(default_amp_tone) == 800

        tone = generate_tone_signal(
            [440.0, 880.0],
            duration_seconds=0.5,
            sample_rate=8000,
            amplitudes=[0.6, 0.3],
        )
        assert len(tone) == 4000

        noisy = add_white_noise(tone, snr_db=10.0, seed=7)
        measured_snr = compute_snr_db(tone, noisy)
        assert 8.5 <= measured_snr <= 11.5

    def test_demo_generators_produce_expected_shapes_and_energy(self) -> None:
        clean, noisy, sr = generate_noisy_demo_audio(
            duration_seconds=0.25, sample_rate=8000, snr_db=5.0, seed=42
        )
        assert sr == 8000
        assert len(clean) == 2000
        assert len(noisy) == 2000
        assert 3.5 <= compute_snr_db(clean, noisy) <= 6.5

        left, right, s1, s2, mix_sr = generate_cocktail_party_demo(
            duration_seconds=0.25, sample_rate=8000, seed=42
        )
        assert mix_sr == 8000
        assert len(left) == len(right) == len(s1) == len(s2) == 2000


class TestAudioIoValidation:
    """Validation error handling tests for WAV I/O and synthetic generators."""

    def test_wav_validation_errors(self, tmp_path: Path) -> None:
        with pytest.raises(TypeError, match="file_path must be a str or Path"):
            read_wav(123)  # type: ignore[arg-type]
        with pytest.raises(ValidationError, match="non-empty path"):
            read_wav("   ")
        with pytest.raises(ValidationError, match="does not exist"):
            read_wav(tmp_path / "missing.wav")
        with pytest.raises(ValidationError, match="not a regular file"):
            read_wav(tmp_path)
        with pytest.raises(ValidationError, match="Target WAV path is a directory"):
            write_wav(tmp_path, [0.1, 0.2])
        with pytest.raises(TypeError, match="normalize must be a bool"):
            write_wav(tmp_path / "x.wav", [0.1], normalize=1)  # type: ignore[arg-type]
        with pytest.raises(ValidationError, match="equal length"):
            write_stereo_wav(tmp_path / "s.wav", [0.1, 0.2], [0.1])

        bad_wav = tmp_path / "corrupt.wav"
        bad_wav.write_bytes(b"NOT_A_WAV")
        with pytest.raises(ValidationError, match="Failed to parse WAV"):
            read_wav(bad_wav)

        empty_wav = tmp_path / "empty.wav"
        with wave.open(str(empty_wav), "wb") as wf:
            wf.setnchannels(1)
            wf.setsampwidth(2)
            wf.setframerate(8000)
            wf.writeframes(b"")
        with pytest.raises(ValidationError, match="contains no audio frames"):
            read_wav(empty_wav)

        pcm24 = tmp_path / "pcm24.wav"
        with wave.open(str(pcm24), "wb") as wf:
            wf.setnchannels(1)
            wf.setsampwidth(3)
            wf.setframerate(8000)
            wf.writeframes(b"\x00\x00\x00")
        with pytest.raises(ValidationError, match="Unsupported WAV sample width"):
            read_wav(pcm24)

        # Truncated WAV header/data mismatch
        trunc = tmp_path / "trunc.wav"
        write_wav(trunc, [0.1, 0.2, 0.3, 0.4], sample_rate=8000)
        raw = trunc.read_bytes()
        trunc.write_bytes(raw[:-4])
        with pytest.raises(ValidationError, match="appears truncated"):
            read_wav(trunc)

    def test_snr_and_generator_validation_errors(self) -> None:
        with pytest.raises(ValidationError, match="Signal lengths must match"):
            compute_snr_db([1.0, 2.0], [1.0])
        with pytest.raises(ValidationError, match="zero energy"):
            compute_snr_db([0.0, 0.0], [0.1, 0.2])
        with pytest.raises(ValidationError, match="SNR is undefined"):
            compute_snr_db([1.0, -1.0], [1.0, -1.0])

        with pytest.raises(TypeError, match="frequencies must be a sequence"):
            generate_tone_signal("440")  # type: ignore[arg-type]
        with pytest.raises(ValidationError, match="at least one frequency"):
            generate_tone_signal([])
        with pytest.raises(TypeError, match="amplitudes must be a sequence"):
            generate_tone_signal([440.0], amplitudes="1")  # type: ignore[arg-type]
        with pytest.raises(ValidationError, match="amplitudes length"):
            generate_tone_signal([440.0, 880.0], amplitudes=[0.5])

        with pytest.raises(ValidationError, match="zero-energy signal"):
            add_white_noise([0.0, 0.0], snr_db=5.0)
