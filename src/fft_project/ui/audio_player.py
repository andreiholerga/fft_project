"""Reusable Qt6 PCM audio playback helper for Layer 3 audio tabs."""

from __future__ import annotations

from collections.abc import Callable, Sequence
import struct

from PySide6.QtCore import QBuffer, QByteArray, QIODevice, QObject
from PySide6.QtMultimedia import QAudioFormat, QAudioSink, QMediaDevices


class QtAudioPlayer(QObject):
    """Plays normalized mono ``[-1.0, 1.0]`` float buffers via ``QAudioSink``."""

    def __init__(
        self,
        *,
        on_status: Callable[[str], None] | None = None,
        parent: QObject | None = None,
    ) -> None:
        super().__init__(parent)
        self._on_status = on_status
        self._sink: QAudioSink | None = None
        self._buffer: QBuffer | None = None

    def stop(self) -> None:
        """Stop any currently active audio playback."""
        if self._sink is not None:
            self._sink.stop()
            self._sink.deleteLater()
            self._sink = None
        if self._buffer is not None:
            self._buffer.close()
            self._buffer.deleteLater()
            self._buffer = None

    def play(
        self,
        samples: Sequence[float],
        sample_rate: int,
        *,
        label: str = "audio",
    ) -> bool:
        """Play a mono float audio buffer, returning ``False`` if unavailable."""
        self.stop()
        if not samples:
            return False

        device = QMediaDevices.defaultAudioOutput()
        if device.isNull():
            if self._on_status is not None:
                self._on_status(
                    f"No audio output device detected for '{label}' playback; WAV export remains available."
                )
            return False

        fmt = QAudioFormat()
        fmt.setSampleRate(sample_rate)
        fmt.setChannelCount(1)
        fmt.setSampleFormat(QAudioFormat.SampleFormat.Int16)

        peak = max(1.0, max(abs(x) for x in samples))
        pcm = [
            int(round(max(-1.0, min(1.0, x / peak)) * 32767.0))
            for x in samples
        ]
        raw_bytes = struct.pack(f"<{len(pcm)}h", *pcm)

        buf = QBuffer(self)
        buf.setData(QByteArray(raw_bytes))
        buf.open(QIODevice.OpenModeFlag.ReadOnly)

        sink = QAudioSink(device, fmt, self)
        self._buffer = buf
        self._sink = sink
        sink.start(buf)
        if self._on_status is not None:
            self._on_status(f"Playing '{label}' ({len(samples)} samples @ {sample_rate} Hz).")
        return True
