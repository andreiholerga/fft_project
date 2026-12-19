"""Tab 3: STFT Audio Denoiser (Layer 3).

Provides WAV file loading, built-in noisy demo synthesis, waveform and
magnitude-spectrum plots, an interactive noise-threshold slider, method
selection (Wiener vs. spectral subtraction), Qt audio playback, and WAV export.
"""

from __future__ import annotations

from collections.abc import Callable

from PySide6.QtCore import Qt
from PySide6.QtGui import QColor, QPainter, QPainterPath, QPen
from PySide6.QtWidgets import (
    QComboBox,
    QFileDialog,
    QGroupBox,
    QHBoxLayout,
    QLabel,
    QPushButton,
    QSlider,
    QSplitter,
    QVBoxLayout,
    QWidget,
)

from fft_project.services.audio_denoiser import AudioDenoiseResult, denoise_audio
from fft_project.services.audio_io import (
    compute_snr_db,
    generate_noisy_demo_audio,
    read_wav,
    write_wav,
)
from fft_project.services.validation import ValidationError
from fft_project.ui.audio_player import QtAudioPlayer


def _downsample_series(values: list[float], max_points: int = 400) -> list[float]:
    """Subsample a long 1D waveform deterministically for fast UI painting."""
    if len(values) <= max_points:
        return values
    step = len(values) / max_points
    return [values[int(i * step)] for i in range(max_points)]


class WaveformPlotWidget(QWidget):
    """QPainter waveform comparison plot (noisy input vs. denoised output)."""

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setMinimumSize(460, 200)
        self._noisy: list[float] = []
        self._denoised: list[float] = []

    def set_waveforms(self, noisy: list[float], denoised: list[float]) -> None:
        """Update displayed noisy and denoised time-domain signals."""
        self._noisy = _downsample_series(noisy)
        self._denoised = _downsample_series(denoised)
        self.update()

    def paintEvent(self, event: object) -> None:
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing, True)
        painter.fillRect(self.rect(), QColor("#fcfdff"))

        w = float(self.width())
        h = float(self.height())
        pad_x, pad_y = 18.0, 28.0
        plot_w = max(10.0, w - 2 * pad_x)
        plot_h = max(10.0, h - pad_y - 16.0)
        mid_y = pad_y + plot_h / 2.0

        painter.setPen(QPen(QColor("#cbd5e1"), 1.0))
        painter.drawRect(int(pad_x), int(pad_y), int(plot_w), int(plot_h))
        painter.drawLine(int(pad_x), int(mid_y), int(pad_x + plot_w), int(mid_y))

        painter.setPen(QColor("#1e293b"))
        painter.drawText(
            int(pad_x),
            18,
            "Time-Domain Waveform (Gray = Noisy Input, Blue = Denoised Output)",
        )

        if not self._noisy:
            return
        peak = max(1e-6, max(abs(x) for x in self._noisy))

        def _draw(series: list[float], color: QColor, width: float) -> None:
            if len(series) < 2:
                return
            painter.setPen(QPen(color, width))
            path = QPainterPath()
            n_pts = len(series)
            for idx, val in enumerate(series):
                x_px = pad_x + (idx / (n_pts - 1)) * plot_w
                y_px = mid_y - (val / peak) * (plot_h * 0.44)
                if idx == 0:
                    path.moveTo(x_px, y_px)
                else:
                    path.lineTo(x_px, y_px)
            painter.drawPath(path)

        _draw(self._noisy, QColor(148, 163, 184, 175), 1.3)
        _draw(self._denoised, QColor("#2563eb"), 1.8)


class SpectrumPlotWidget(QWidget):
    """QPainter magnitude-spectrum plot (noisy, denoised, and noise floor)."""

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setMinimumSize(460, 200)
        self._input_spec: list[float] = []
        self._output_spec: list[float] = []
        self._noise_floor: list[float] = []

    def set_spectra(self, result: AudioDenoiseResult) -> None:
        """Update displayed spectral curves from :class:`AudioDenoiseResult`."""
        self._input_spec = list(result.input_spectrum_magnitudes)
        self._output_spec = list(result.output_spectrum_magnitudes)
        self._noise_floor = list(result.estimated_noise_floor)
        self.update()

    def paintEvent(self, event: object) -> None:
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing, True)
        painter.fillRect(self.rect(), QColor("#fcfdff"))

        w = float(self.width())
        h = float(self.height())
        pad_x, pad_y = 18.0, 28.0
        plot_w = max(10.0, w - 2 * pad_x)
        plot_h = max(10.0, h - pad_y - 16.0)
        base_y = pad_y + plot_h

        painter.setPen(QPen(QColor("#cbd5e1"), 1.0))
        painter.drawRect(int(pad_x), int(pad_y), int(plot_w), int(plot_h))
        painter.setPen(QColor("#1e293b"))
        painter.drawText(
            int(pad_x),
            18,
            "STFT Magnitude Spectrum (Gray = Noisy, Green = Denoised, Red Dashed = Noise Floor)",
        )

        if len(self._input_spec) < 2:
            return
        max_mag = max(1e-6, max(self._input_spec))

        def _draw(series: list[float], pen: QPen) -> None:
            painter.setPen(pen)
            path = QPainterPath()
            n_pts = len(series)
            for idx, val in enumerate(series):
                x_px = pad_x + (idx / (n_pts - 1)) * plot_w
                y_px = base_y - min(1.0, val / max_mag) * (plot_h * 0.92)
                if idx == 0:
                    path.moveTo(x_px, y_px)
                else:
                    path.lineTo(x_px, y_px)
            painter.drawPath(path)

        _draw(self._input_spec, QPen(QColor(148, 163, 184, 185), 1.5))
        _draw(self._output_spec, QPen(QColor("#16a34a"), 2.0))
        if len(self._noise_floor) == len(self._input_spec):
            _draw(
                self._noise_floor,
                QPen(QColor("#dc2626"), 1.4, Qt.PenStyle.DashLine),
            )


class DenoiserTab(QWidget):
    """Tab 3: Interactive STFT Audio Denoiser with playback and WAV I/O."""

    def __init__(
        self,
        *,
        on_error: Callable[[str], None] | None = None,
        on_status: Callable[[str], None] | None = None,
        parent: QWidget | None = None,
    ) -> None:
        super().__init__(parent)
        self._on_error = on_error
        self._on_status = on_status
        self._player = QtAudioPlayer(on_status=self._emit_status, parent=self)

        self._noisy_samples: list[float] = []
        self._clean_reference: list[float] | None = None
        self._sample_rate: int = 8000
        self._last_result: AudioDenoiseResult | None = None

        root_layout = QVBoxLayout(self)

        # Controls card
        ctrl_group = QGroupBox("Audio Source, Spectral Threshold && Playback", self)
        ctrl_layout = QVBoxLayout(ctrl_group)

        row1 = QHBoxLayout()
        self.demo_btn = QPushButton("Load Built-in Noisy Demo", ctrl_group)
        self.demo_btn.clicked.connect(self.load_builtin_demo)
        row1.addWidget(self.demo_btn)

        self.upload_btn = QPushButton("Upload WAV...", ctrl_group)
        self.upload_btn.setProperty("secondary", True)
        self.upload_btn.clicked.connect(self._browse_open_wav)
        row1.addWidget(self.upload_btn)

        self.export_btn = QPushButton("Export Denoised WAV...", ctrl_group)
        self.export_btn.setProperty("secondary", True)
        self.export_btn.clicked.connect(self._browse_save_wav)
        row1.addWidget(self.export_btn)

        row1.addStretch()

        self.play_noisy_btn = QPushButton("Play Noisy", ctrl_group)
        self.play_noisy_btn.setProperty("secondary", True)
        self.play_noisy_btn.clicked.connect(self.play_noisy)
        row1.addWidget(self.play_noisy_btn)

        self.play_denoised_btn = QPushButton("Play Denoised", ctrl_group)
        self.play_denoised_btn.clicked.connect(self.play_denoised)
        row1.addWidget(self.play_denoised_btn)

        self.stop_btn = QPushButton("Stop", ctrl_group)
        self.stop_btn.setProperty("secondary", True)
        self.stop_btn.clicked.connect(self._player.stop)
        row1.addWidget(self.stop_btn)
        ctrl_layout.addLayout(row1)

        row2 = QHBoxLayout()
        row2.addWidget(QLabel("Noise Threshold:", ctrl_group))
        self.threshold_slider = QSlider(Qt.Orientation.Horizontal, ctrl_group)
        self.threshold_slider.setRange(0, 400)
        self.threshold_slider.setValue(180)
        self.threshold_value_label = QLabel("1.80x", ctrl_group)
        self.threshold_slider.valueChanged.connect(lambda _v: self.run_denoise())
        row2.addWidget(self.threshold_slider, stretch=1)
        row2.addWidget(self.threshold_value_label)

        row2.addWidget(QLabel("Method:", ctrl_group))
        self.method_combo = QComboBox(ctrl_group)
        self.method_combo.addItems(["wiener", "spectral_subtraction"])
        self.method_combo.currentTextChanged.connect(lambda _t: self.run_denoise())
        row2.addWidget(self.method_combo)

        row2.addWidget(QLabel("STFT Window:", ctrl_group))
        self.window_combo = QComboBox(ctrl_group)
        self.window_combo.addItems(["128", "256", "512"])
        self.window_combo.setCurrentText("256")
        self.window_combo.currentTextChanged.connect(lambda _t: self.run_denoise())
        row2.addWidget(self.window_combo)
        ctrl_layout.addLayout(row2)

        self.metrics_label = QLabel("No audio loaded.", ctrl_group)
        self.metrics_label.setStyleSheet("font-weight: 600; color: #1d4ed8;")
        ctrl_layout.addWidget(self.metrics_label)
        root_layout.addWidget(ctrl_group)

        # Plots splitter
        splitter = QSplitter(Qt.Orientation.Vertical, self)
        self.waveform_plot = WaveformPlotWidget(splitter)
        self.spectrum_plot = SpectrumPlotWidget(splitter)
        splitter.addWidget(self.waveform_plot)
        splitter.addWidget(self.spectrum_plot)
        root_layout.addWidget(splitter, stretch=1)

        self.load_builtin_demo()

    def _emit_error(self, message: str) -> None:
        if self._on_error is not None:
            self._on_error(message)

    def _emit_status(self, message: str) -> None:
        if self._on_status is not None:
            self._on_status(message)

    def load_builtin_demo(self) -> None:
        """Load the built-in noisy harmonic chord demo and denoise it."""
        clean, noisy, sr = generate_noisy_demo_audio(
            duration_seconds=0.5, sample_rate=8000, snr_db=5.0, seed=42
        )
        self._clean_reference = clean
        self._noisy_samples = noisy
        self._sample_rate = sr
        self.run_denoise()

    def load_wav_file(self, file_path: str) -> bool:
        """Load a mono/stereo WAV file via Layer 2 :func:`read_wav`."""
        try:
            samples, sr = read_wav(file_path)
        except (ValidationError, TypeError, OSError) as exc:
            self._emit_error(str(exc))
            return False

        self._clean_reference = None
        self._noisy_samples = samples
        self._sample_rate = sr
        return self.run_denoise()

    def save_denoised_wav(self, file_path: str) -> bool:
        """Export the current denoised buffer to a 16-bit PCM WAV file."""
        if self._last_result is None:
            self._emit_error("Run denoising on an audio signal before exporting.")
            return False
        try:
            write_wav(
                file_path,
                self._last_result.denoised_samples,
                sample_rate=self._last_result.sample_rate,
            )
        except (ValidationError, TypeError, OSError) as exc:
            self._emit_error(str(exc))
            return False

        self._emit_status(f"Exported denoised WAV to {file_path}.")
        return True

    def run_denoise(self) -> bool:
        """Apply STFT denoising with current slider/method controls."""
        threshold = self.threshold_slider.value() / 100.0
        self.threshold_value_label.setText(f"{threshold:.2f}x")
        if not self._noisy_samples:
            return False

        win = int(self.window_combo.currentText())
        hop = win // 4
        try:
            result = denoise_audio(
                self._noisy_samples,
                sample_rate=self._sample_rate,
                window_size=win,
                hop_size=hop,
                threshold=threshold,
                method=self.method_combo.currentText(),
            )
        except (ValidationError, TypeError, ValueError) as exc:
            self._emit_error(str(exc))
            return False

        self._last_result = result
        self.waveform_plot.set_waveforms(self._noisy_samples, result.denoised_samples)
        self.spectrum_plot.set_spectra(result)

        snr_info = ""
        if self._clean_reference is not None:
            in_snr = compute_snr_db(self._clean_reference, self._noisy_samples)
            out_snr = compute_snr_db(self._clean_reference, result.denoised_samples)
            snr_info = f"  |  SNR: {in_snr:.1f} dB -> {out_snr:.1f} dB (+{out_snr - in_snr:.1f} dB)"

        duration = len(self._noisy_samples) / self._sample_rate
        self.metrics_label.setText(
            f"{len(self._noisy_samples)} samples @ {self._sample_rate} Hz ({duration:.2f}s)"
            f"  |  Spectral attenuation: {result.noise_reduction_db:.1f} dB{snr_info}"
        )
        self._emit_status(
            f"Denoised {len(self._noisy_samples)} samples ({result.noise_reduction_db:.1f} dB attenuation)."
        )
        return True

    def play_noisy(self) -> bool:
        """Play the original noisy audio buffer."""
        return self._player.play(
            self._noisy_samples, self._sample_rate, label="noisy input"
        )

    def play_denoised(self) -> bool:
        """Play the denoised output audio buffer."""
        if self._last_result is None:
            return False
        return self._player.play(
            self._last_result.denoised_samples,
            self._last_result.sample_rate,
            label="denoised output",
        )

    def _browse_open_wav(self) -> None:
        path, _ = QFileDialog.getOpenFileName(
            self, "Open WAV Audio File", "", "WAV Audio (*.wav)"
        )
        if path:
            self.load_wav_file(path)

    def _browse_save_wav(self) -> None:
        path, _ = QFileDialog.getSaveFileName(
            self, "Export Denoised WAV", "denoised.wav", "WAV Audio (*.wav)"
        )
        if path:
            self.save_denoised_wav(path)
