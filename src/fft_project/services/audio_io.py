"""Layer 2 WAV file I/O and synthetic audio test-signal generators.

Uses Python's standard-library :mod:`wave` and :mod:`struct` modules with zero
UI dependencies to read/write mono and multi-channel PCM WAV files and generate
deterministic test signals for denoising and Cocktail Party separation demos.
"""

from __future__ import annotations

from collections.abc import Sequence
import math
from pathlib import Path
import random
import struct
import wave

from fft_project.core.constants import EPSILON
from fft_project.services.validation import (
    ValidationError,
    validate_audio_signal,
    validate_float_range,
    validate_int_range,
)

_PCM_UNPACK_FORMATS: dict[int, tuple[str, float, float]] = {
    1: ("B", 128.0, 128.0),        # 8-bit unsigned [0..255] -> [-1.0, 1.0)
    2: ("h", 0.0, 32768.0),        # 16-bit signed
    4: ("i", 0.0, 2147483648.0),   # 32-bit signed
}


def _validate_file_path(file_path: str | Path, *, must_exist: bool) -> Path:
    """Validate a filesystem path for reading or writing a WAV file."""
    if not isinstance(file_path, (str, Path)):
        raise TypeError(
            f"file_path must be a str or Path, got {type(file_path).__name__}."
        )
    if isinstance(file_path, str) and not file_path.strip():
        raise ValidationError("file_path must be a non-empty path.")
    path = Path(file_path)
    if must_exist:
        if not path.exists():
            raise ValidationError(f"WAV file does not exist: {path}")
        if not path.is_file():
            raise ValidationError(f"WAV path is not a regular file: {path}")
    elif path.exists() and path.is_dir():
        raise ValidationError(f"Target WAV path is a directory: {path}")
    return path


def read_wav_channels(file_path: str | Path) -> tuple[list[list[float]], int]:
    """Read an 8-, 16-, or 32-bit PCM WAV file into normalized per-channel floats.

    Args:
        file_path: Path to an existing ``.wav`` file.

    Returns:
        Tuple ``(channels, sample_rate)`` where ``channels`` is a list of
        per-channel ``list[float]`` buffers normalized into ``[-1.0, 1.0]``.

    Raises:
        TypeError: If ``file_path`` is not a ``str`` or :class:`pathlib.Path`.
        ValidationError: If the file is missing, unreadable as WAV, empty, or
            uses an unsupported PCM sample width.
    """
    path = _validate_file_path(file_path, must_exist=True)
    try:
        with wave.open(str(path), "rb") as wf:
            n_channels = wf.getnchannels()
            sampwidth = wf.getsampwidth()
            sample_rate = wf.getframerate()
            n_frames = wf.getnframes()
            raw_frames = wf.readframes(n_frames)
    except (wave.Error, EOFError) as exc:
        raise ValidationError(f"Failed to parse WAV file {path}: {exc}") from exc

    if sampwidth not in _PCM_UNPACK_FORMATS:
        raise ValidationError(
            f"Unsupported WAV sample width ({sampwidth * 8}-bit); expected 8-, 16-, or 32-bit PCM."
        )
    if n_channels <= 0 or n_frames <= 0 or sample_rate <= 0:
        raise ValidationError(f"WAV file {path} contains no audio frames.")

    fmt_char, offset, scale = _PCM_UNPACK_FORMATS[sampwidth]
    total_values = n_frames * n_channels
    expected_bytes = total_values * sampwidth
    if len(raw_frames) < expected_bytes:
        raise ValidationError(
            f"WAV file {path} appears truncated: expected {expected_bytes} bytes, "
            f"got {len(raw_frames)}."
        )

    unpacked = struct.unpack(f"<{total_values}{fmt_char}", raw_frames[:expected_bytes])
    channels: list[list[float]] = [[] for _ in range(n_channels)]
    for idx, raw_val in enumerate(unpacked):
        channels[idx % n_channels].append((raw_val - offset) / scale)
    return channels, sample_rate


def read_wav(file_path: str | Path) -> tuple[list[float], int]:
    """Read a PCM WAV file as a mono ``[-1.0, 1.0]`` float buffer.

    Multi-channel files are averaged down to mono.

    Args:
        file_path: Path to an existing ``.wav`` file.

    Returns:
        Tuple ``(mono_samples, sample_rate)``.
    """
    channels, sample_rate = read_wav_channels(file_path)
    if len(channels) == 1:
        return channels[0], sample_rate
    n_channels = len(channels)
    n_frames = len(channels[0])
    mono = [
        sum(channels[ch][i] for ch in range(n_channels)) / n_channels
        for i in range(n_frames)
    ]
    return mono, sample_rate


def _write_pcm16_wav(
    file_path: str | Path,
    channels: Sequence[Sequence[int | float]],
    sample_rate: int,
    *,
    normalize: bool,
) -> Path:
    """Validate channels and write interleaved 16-bit signed PCM WAV."""
    path = _validate_file_path(file_path, must_exist=False)
    if not isinstance(normalize, bool):
        raise TypeError(f"normalize must be a bool, got {type(normalize).__name__}.")

    validated_channels: list[list[float]] = []
    expected_len: int | None = None
    validated_rate = validate_int_range(sample_rate, "sample_rate", 1, 384000)

    for ch_idx, ch in enumerate(channels):
        buf, _ = validate_audio_signal(ch, sample_rate=validated_rate)
        if expected_len is None:
            expected_len = len(buf)
        elif len(buf) != expected_len:
            raise ValidationError(
                f"All WAV channels must have equal length: channel 0 has "
                f"{expected_len} samples, channel {ch_idx} has {len(buf)}."
            )
        validated_channels.append(buf)

    assert expected_len is not None  # at least one channel passed by callers
    peak = max(abs(s) for ch in validated_channels for s in ch)
    scale = 1.0 / peak if (normalize and peak > 1.0) else 1.0

    interleaved: list[int] = []
    for frame_idx in range(expected_len):
        for ch in validated_channels:
            clamped = max(-1.0, min(1.0, ch[frame_idx] * scale))
            interleaved.append(int(round(clamped * 32767.0)))

    packed = struct.pack(f"<{len(interleaved)}h", *interleaved)
    path.parent.mkdir(parents=True, exist_ok=True)
    with wave.open(str(path), "wb") as wf:
        wf.setnchannels(len(validated_channels))
        wf.setsampwidth(2)
        wf.setframerate(validated_rate)
        wf.writeframes(packed)
    return path


def write_wav(
    file_path: str | Path,
    samples: Sequence[int | float],
    sample_rate: int = 44100,
    *,
    normalize: bool = True,
) -> Path:
    """Write a mono audio buffer as a 16-bit signed PCM WAV file.

    Args:
        file_path: Destination ``.wav`` path.
        samples: Non-empty sequence of finite real audio samples.
        sample_rate: Sampling rate in Hz (``1..384000``). Defaults to ``44100``.
        normalize: When ``True`` (default), scales signals exceeding ``[-1, 1]``
            to prevent clipping; otherwise clamps samples to ``[-1, 1]``.

    Returns:
        Destination :class:`pathlib.Path`.
    """
    return _write_pcm16_wav(file_path, [samples], sample_rate, normalize=normalize)


def write_stereo_wav(
    file_path: str | Path,
    left: Sequence[int | float],
    right: Sequence[int | float],
    sample_rate: int = 44100,
    *,
    normalize: bool = True,
) -> Path:
    """Write a stereo audio pair as a 2-channel 16-bit signed PCM WAV file."""
    return _write_pcm16_wav(
        file_path, [left, right], sample_rate, normalize=normalize
    )


def compute_snr_db(
    clean: Sequence[int | float],
    estimate: Sequence[int | float],
) -> float:
    """Compute Signal-to-Noise Ratio (SNR) in decibels between two signals.

    Args:
        clean: Reference clean audio signal with non-zero energy.
        estimate: Noisy or denoised signal of the exact same length.

    Returns:
        SNR in decibels ``10 * log10(sum(clean^2) / sum((clean - estimate)^2))``.

    Raises:
        TypeError: If signals or elements have invalid types.
        ValidationError: If signals have mismatched lengths, zero signal
            energy, or zero error energy (identical signals).
    """
    ref, _ = validate_audio_signal(clean)
    est, _ = validate_audio_signal(estimate)
    if len(ref) != len(est):
        raise ValidationError(
            f"Signal lengths must match for SNR calculation ({len(ref)} vs {len(est)})."
        )
    sig_power = sum(x * x for x in ref)
    if sig_power <= EPSILON:
        raise ValidationError("Clean reference signal has zero energy.")
    err_power = sum((c - e) ** 2 for c, e in zip(ref, est, strict=True))
    if err_power <= EPSILON:
        raise ValidationError("Error power is zero; SNR is undefined (+inf).")
    return 10.0 * math.log10(sig_power / err_power)


def generate_tone_signal(
    frequencies: Sequence[int | float],
    *,
    duration_seconds: float = 0.5,
    sample_rate: int = 8000,
    amplitudes: Sequence[int | float] | None = None,
) -> list[float]:
    """Synthesize a clean sum-of-sines audio test signal.

    Args:
        frequencies: Non-empty sequence of positive frequencies in Hz.
        duration_seconds: Clip duration in ``(0.0, 60.0]``. Defaults to ``0.5``.
        sample_rate: Sampling rate in Hz (``1..384000``). Defaults to ``8000``.
        amplitudes: Optional matching-length amplitude weights (defaults to equal
            weights summing to ``0.8``).

    Returns:
        Synthesized ``list[float]`` audio signal.
    """
    if isinstance(frequencies, (str, bytes, bytearray)) or not isinstance(
        frequencies, Sequence
    ):
        raise TypeError(
            f"frequencies must be a sequence of numbers, got {type(frequencies).__name__}."
        )
    if len(frequencies) == 0:
        raise ValidationError("frequencies must contain at least one frequency.")

    freqs = [
        validate_float_range(f, f"frequencies[{i}]", 0.0, 192000.0, inclusive_min=False)
        for i, f in enumerate(frequencies)
    ]
    rate = validate_int_range(sample_rate, "sample_rate", 1, 384000)
    duration = validate_float_range(
        duration_seconds, "duration_seconds", 0.0, 60.0, inclusive_min=False
    )
    n_samples = max(1, int(round(duration * rate)))

    if amplitudes is None:
        amps = [0.8 / len(freqs)] * len(freqs)
    else:
        if isinstance(amplitudes, (str, bytes, bytearray)) or not isinstance(
            amplitudes, Sequence
        ):
            raise TypeError(
                f"amplitudes must be a sequence of numbers, got {type(amplitudes).__name__}."
            )
        if len(amplitudes) != len(freqs):
            raise ValidationError(
                f"amplitudes length ({len(amplitudes)}) must match frequencies length ({len(freqs)})."
            )
        amps = [
            validate_float_range(a, f"amplitudes[{i}]", 0.0, 100.0)
            for i, a in enumerate(amplitudes)
        ]

    output: list[float] = []
    for n in range(n_samples):
        t = n / rate
        sample = sum(
            amp * math.sin(2.0 * math.pi * freq * t)
            for freq, amp in zip(freqs, amps, strict=True)
        )
        output.append(sample)
    return output


def add_white_noise(
    samples: Sequence[int | float],
    *,
    snr_db: float = 5.0,
    seed: int = 42,
) -> list[float]:
    """Add deterministic zero-mean white Gaussian noise at a target SNR.

    Args:
        samples: Non-empty reference signal with non-zero power.
        snr_db: Desired Signal-to-Noise Ratio in ``[-30.0, 80.0]`` dB.
        seed: Integer PRNG seed for reproducibility.

    Returns:
        Noisy signal ``list[float]``.
    """
    clean, _ = validate_audio_signal(samples)
    target_snr = validate_float_range(snr_db, "snr_db", -30.0, 80.0)
    seed_val = validate_int_range(seed, "seed", -2**31, 2**31 - 1)

    sig_power = sum(x * x for x in clean) / len(clean)
    if sig_power <= EPSILON:
        raise ValidationError("Cannot calibrate noise SNR on a zero-energy signal.")

    noise_power = sig_power / (10.0 ** (target_snr / 10.0))
    noise_std = math.sqrt(noise_power)
    rng = random.Random(seed_val)
    return [x + rng.gauss(0.0, noise_std) for x in clean]


def generate_noisy_demo_audio(
    *,
    duration_seconds: float = 0.5,
    sample_rate: int = 8000,
    snr_db: float = 5.0,
    seed: int = 42,
) -> tuple[list[float], list[float], int]:
    """Generate a built-in clean + noisy melodic chord demo for Tab 3.

    Returns:
        Tuple ``(clean_signal, noisy_signal, sample_rate)``.
    """
    clean = generate_tone_signal(
        [330.0, 440.0, 660.0],
        duration_seconds=duration_seconds,
        sample_rate=sample_rate,
        amplitudes=[0.4, 0.35, 0.25],
    )
    noisy = add_white_noise(clean, snr_db=snr_db, seed=seed)
    return clean, noisy, sample_rate


def generate_cocktail_party_demo(
    *,
    duration_seconds: float = 0.5,
    sample_rate: int = 8000,
    seed: int = 42,
) -> tuple[list[float], list[float], list[float], list[float], int]:
    """Generate a built-in stereo two-speaker Cocktail Party demo for Tab 4.

    Source 1 is a harmonic chord modulated with a slow amplitude envelope panned
    toward the left microphone; Source 2 is a higher-pitched modulated tone
    panned toward the right microphone, plus mild ambient noise.

    Returns:
        Tuple ``(left_mix, right_mix, source_1, source_2, sample_rate)``.
    """
    rate = validate_int_range(sample_rate, "sample_rate", 1, 384000)
    duration = validate_float_range(
        duration_seconds, "duration_seconds", 0.0, 60.0, inclusive_min=False
    )
    seed_val = validate_int_range(seed, "seed", -2**31, 2**31 - 1)
    n_samples = max(1, int(round(duration * rate)))
    rng = random.Random(seed_val)

    source_1: list[float] = []
    source_2: list[float] = []
    left_mix: list[float] = []
    right_mix: list[float] = []

    for n in range(n_samples):
        t = n / rate
        env_1 = 0.55 + 0.45 * math.sin(2.0 * math.pi * 3.0 * t)
        env_2 = 0.55 + 0.45 * math.cos(2.0 * math.pi * 4.5 * t)
        s1 = env_1 * (
            0.5 * math.sin(2.0 * math.pi * 260.0 * t)
            + 0.25 * math.sin(2.0 * math.pi * 520.0 * t)
        )
        s2 = env_2 * (
            0.45 * math.sin(2.0 * math.pi * 780.0 * t)
            + 0.2 * math.sin(2.0 * math.pi * 1170.0 * t)
        )
        source_1.append(s1)
        source_2.append(s2)
        left_mix.append(0.85 * s1 + 0.30 * s2 + rng.gauss(0.0, 0.015))
        right_mix.append(0.25 * s1 + 0.85 * s2 + rng.gauss(0.0, 0.015))

    return left_mix, right_mix, source_1, source_2, rate
