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
    QFrame,
    QHBoxLayout,
    QLabel,
    QPushButton,
    QSlider,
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
from fft_project.ui.layout_helpers import (
    create_divider,
    create_metric_banner,
    create_section_label,
    create_sidebar,
)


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
        painter.fillRect(self.rect(), QColor("#ffffff"))

        w = float(self.width())
        h = float(self.height())
        pad_x, pad_y = 18.0, 32.0
        plot_w = max(10.0, w - 2 * pad_x)
        plot_h = max(10.0, h - pad_y - 16.0)
        mid_y = pad_y + plot_h / 2.0

        painter.setPen(QPen(QColor("#f1f5f9"), 1.0))
        painter.drawLine(int(pad_x), int(mid_y), int(pad_x + plot_w), int(mid_y))
        painter.setPen(QPen(QColor("#e2e8f0"), 1.0))
        painter.setBrush(Qt.BrushStyle.NoBrush)
        painter.drawRoundedRect(int(pad_x), int(pad_y), int(plot_w), int(plot_h), 4, 4)

        painter.setPen(QColor("#0f172a"))
        painter.drawText(
            int(pad_x),
            20,
            "Time-Domain Waveform   —   Gray: Noisy Input   |   Blue: Denoised Output",
        )

        if not self._noisy:
            return
        peak = max(1e-6, max(abs(x) for x in self._noisy))

        def _draw(series: list[float], color: QColor, width: float) -> None:
            if len(series) < 2:
                return
            painter.setPen(QPen(color, width))
            painter.setBrush(Qt.BrushStyle.NoBrush)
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
        painter.fillRect(self.rect(), QColor("#ffffff"))

        w = float(self.width())
        h = float(self.height())
        pad_x, pad_y = 18.0, 32.0
        plot_w = max(10.0, w - 2 * pad_x)
        plot_h = max(10.0, h - pad_y - 16.0)
        base_y = pad_y + plot_h

        painter.setPen(QPen(QColor("#e2e8f0"), 1.0))
        painter.setBrush(Qt.BrushStyle.NoBrush)
        painter.drawRoundedRect(int(pad_x), int(pad_y), int(plot_w), int(plot_h), 4, 4)
        painter.setPen(QColor("#0f172a"))
        painter.drawText(
            int(pad_x),
            20,
            "STFT Magnitude Spectrum   —   Gray: Noisy   |   Green: Denoised   |   Red Dashed: Noise Floor",
        )

        if len(self._input_spec) < 2:
            return
        max_mag = max(1e-6, max(self._input_spec))

        def _draw(series: list[float], pen: QPen) -> None:
            painter.setPen(pen)
            painter.setBrush(Qt.BrushStyle.NoBrush)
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

        root_layout = QHBoxLayout(self)
        root_layout.setContentsMargins(0, 0, 0, 0)
        root_layout.setSpacing(0)

        # Left inspector sidebar
        sidebar, side_layout = create_sidebar(self, width=290)

        side_layout.addWidget(create_section_label("Audio Source", sidebar))
        self.demo_btn = QPushButton("Load Built-in Demo", sidebar)
        self.demo_btn.setProperty("secondary", True)
        self.demo_btn.clicked.connect(self.load_builtin_demo)
        side_layout.addWidget(self.demo_btn)

        self.upload_btn = QPushButton("Upload WAV File...", sidebar)
        self.upload_btn.setProperty("secondary", True)
        self.upload_btn.clicked.connect(self._browse_open_wav)
        side_layout.addWidget(self.upload_btn)

        side_layout.addWidget(create_divider(sidebar))
        side_layout.addWidget(create_section_label("Spectral Filter", sidebar))

        side_layout.addWidget(QLabel("Method", sidebar))
        self.method_combo = QComboBox(sidebar)
        self.method_combo.addItems(["wiener", "spectral_subtraction"])
        self.method_combo.currentTextChanged.connect(lambda _t: self.run_denoise())
        side_layout.addWidget(self.method_combo)

        side_layout.addWidget(QLabel("STFT Window Size", sidebar))
        self.window_combo = QComboBox(sidebar)
        self.window_combo.addItems(["128", "256", "512"])
        self.window_combo.setCurrentText("256")
        self.window_combo.currentTextChanged.connect(lambda _t: self.run_denoise())
        side_layout.addWidget(self.window_combo)

        thresh_hdr = QHBoxLayout()
        thresh_hdr.addWidget(QLabel("Noise Threshold", sidebar))
        thresh_hdr.addStretch()
        self.threshold_value_label = QLabel("1.80x", sidebar)
        self.threshold_value_label.setStyleSheet("color: #2563eb; font-weight: 600;")
        thresh_hdr.addWidget(self.threshold_value_label)
        side_layout.addLayout(thresh_hdr)

        self.threshold_slider = QSlider(Qt.Orientation.Horizontal, sidebar)
        self.threshold_slider.setRange(0, 400)
        self.threshold_slider.setValue(180)
        self.threshold_slider.valueChanged.connect(lambda _v: self.run_denoise())
        side_layout.addWidget(self.threshold_slider)

        side_layout.addWidget(create_divider(sidebar))
        side_layout.addWidget(create_section_label("Playback & Export", sidebar))

        self.play_denoised_btn = QPushButton("Play Denoised", sidebar)
        self.play_denoised_btn.clicked.connect(self.play_denoised)
        side_layout.addWidget(self.play_denoised_btn)

        play_row = QHBoxLayout()
        play_row.setSpacing(8)
        self.play_noisy_btn = QPushButton("Play Noisy", sidebar)
        self.play_noisy_btn.setProperty("secondary", True)
        self.play_noisy_btn.clicked.connect(self.play_noisy)
        play_row.addWidget(self.play_noisy_btn, stretch=1)

        self.stop_btn = QPushButton("Stop", sidebar)
        self.stop_btn.setProperty("secondary", True)
        self.stop_btn.clicked.connect(self._player.stop)
        play_row.addWidget(self.stop_btn)
        side_layout.addLayout(play_row)

        self.export_btn = QPushButton("Export Denoised WAV...", sidebar)
        self.export_btn.setProperty("secondary", True)
        self.export_btn.clicked.connect(self._browse_save_wav)
        side_layout.addWidget(self.export_btn)

        side_layout.addStretch()
        root_layout.addWidget(sidebar)

        # Right clean visualization stage
        stage = QWidget(self)
        stage_layout = QVBoxLayout(stage)
        stage_layout.setContentsMargins(18, 16, 18, 16)
        stage_layout.setSpacing(12)

        self.metrics_label = create_metric_banner("No audio loaded.", stage)
        stage_layout.addWidget(self.metrics_label)

        wave_card = QFrame(stage)
        wave_card.setStyleSheet(
            "QFrame { background: #ffffff; border: 1px solid #e2e8f0; border-radius: 8px; }"
        )
        wave_layout = QVBoxLayout(wave_card)
        wave_layout.setContentsMargins(6, 6, 6, 6)
        self.waveform_plot = WaveformPlotWidget(wave_card)
        wave_layout.addWidget(self.waveform_plot)
        stage_layout.addWidget(wave_card, stretch=1)

        spec_card = QFrame(stage)
        spec_card.setStyleSheet(
            "QFrame { background: #ffffff; border: 1px solid #e2e8f0; border-radius: 8px; }"
        )
        spec_layout = QVBoxLayout(spec_card)
        spec_layout.setContentsMargins(6, 6, 6, 6)
        self.spectrum_plot = SpectrumPlotWidget(spec_card)
        spec_layout.addWidget(self.spectrum_plot)
        stage_layout.addWidget(spec_card, stretch=1)

        root_layout.addWidget(stage, stretch=1)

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
