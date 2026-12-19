"""Tab 4: Cocktail Party Source Separator (Layer 3).

Provides built-in two-speaker cocktail party demo synthesis, mono/stereo WAV
upload, STFT spectrogram heatmaps for the mixture and isolated sources, and
per-source Qt audio playback and WAV export.
"""

from __future__ import annotations

from collections.abc import Callable
import math

from PySide6.QtCore import Qt
from PySide6.QtGui import QColor, QImage, QPixmap
from PySide6.QtWidgets import (
    QComboBox,
    QFileDialog,
    QFrame,
    QHBoxLayout,
    QLabel,
    QPushButton,
    QSpinBox,
    QVBoxLayout,
    QWidget,
)

from fft_project.services.audio_io import (
    generate_cocktail_party_demo,
    read_wav_channels,
    write_wav,
)
from fft_project.services.cocktail_party import (
    SourceSeparationResult,
    compute_correlation,
    separate_mono_sources,
    separate_stereo_sources,
)
from fft_project.services.validation import ValidationError
from fft_project.ui.audio_player import QtAudioPlayer
from fft_project.ui.layout_helpers import (
    create_divider,
    create_metric_banner,
    create_section_label,
    create_sidebar,
)


def _spectrogram_to_qimage(spec: list[list[float]]) -> QImage:
    """Render a ``frames x freq_bins`` magnitude spectrogram into a color ``QImage``."""
    n_frames = len(spec)
    n_bins = len(spec[0]) if n_frames else 0
    if n_frames == 0 or n_bins == 0:
        return QImage()

    log_vals = [[math.log1p(v) for v in row] for row in spec]
    max_val = max(1e-6, max(val for row in log_vals for val in row))

    img = QImage(n_frames, n_bins, QImage.Format.Format_RGB32)
    for t_idx in range(n_frames):
        for f_idx in range(n_bins):
            norm = min(1.0, log_vals[t_idx][f_idx] / max_val)
            # Slate -> Blue -> Amber -> Bright Cream intensity ramp
            r = int(round(min(255.0, 20.0 + 235.0 * (norm**0.85))))
            g = int(round(min(255.0, 30.0 + 190.0 * (norm**1.3))))
            b = int(round(min(255.0, 80.0 + 140.0 * (1.0 - abs(norm - 0.35) * 2.0))))
            y_px = n_bins - 1 - f_idx  # low frequencies at bottom
            img.setPixelColor(t_idx, y_px, QColor(r, max(0, g), max(0, b)))
    return img


class SpectrogramCardWidget(QFrame):
    """Clean titled heatmap card displaying a single time-frequency spectrogram."""

    def __init__(self, title: str, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setMinimumSize(220, 160)
        self.setStyleSheet(
            "SpectrogramCardWidget { background-color: #ffffff; border: 1px solid #e2e8f0; border-radius: 8px; }"
        )
        layout = QVBoxLayout(self)
        layout.setContentsMargins(10, 10, 10, 10)
        layout.setSpacing(6)

        self.title_label = QLabel(title, self)
        self.title_label.setStyleSheet("font-size: 12px; font-weight: 600; color: #475569; border: none;")

        self.image_label = QLabel(self)
        self.image_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.image_label.setMinimumHeight(110)
        self.image_label.setStyleSheet(
            "background-color: #0f172a; border: 1px solid #e2e8f0; border-radius: 6px;"
        )
        layout.addWidget(self.title_label)
        layout.addWidget(self.image_label, stretch=1)
        self._pixmap: QPixmap | None = None

    def set_spectrogram(self, title: str, spec: list[list[float]]) -> None:
        """Render and display ``spec`` with the given title."""
        self.title_label.setText(title)
        qimg = _spectrogram_to_qimage(spec)
        if qimg.isNull():
            self._pixmap = None
            self.image_label.clear()
            return
        self._pixmap = QPixmap.fromImage(qimg)
        self._refresh_pixmap()

    def _refresh_pixmap(self) -> None:
        if self._pixmap is None or self._pixmap.isNull():
            return
        scaled = self._pixmap.scaled(
            max(10, self.image_label.width() - 4),
            max(10, self.image_label.height() - 4),
            Qt.AspectRatioMode.IgnoreAspectRatio,
            Qt.TransformationMode.SmoothTransformation,
        )
        self.image_label.setPixmap(scaled)

    def resizeEvent(self, event: object) -> None:
        super().resizeEvent(event)
        self._refresh_pixmap()


class CocktailTab(QWidget):
    """Tab 4: Interactive FFT/STFT Cocktail Party Source Separator."""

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

        self._channels: list[list[float]] = []
        self._sample_rate: int = 8000
        self._truth_sources: tuple[list[float], list[float]] | None = None
        self._result: SourceSeparationResult | None = None

        root_layout = QHBoxLayout(self)
        root_layout.setContentsMargins(0, 0, 0, 0)
        root_layout.setSpacing(0)

        # Left inspector sidebar
        sidebar, side_layout = create_sidebar(self, width=290)

        side_layout.addWidget(create_section_label("Mixture Input", sidebar))
        self.demo_btn = QPushButton("Load Built-in Demo", sidebar)
        self.demo_btn.setProperty("secondary", True)
        self.demo_btn.clicked.connect(self.load_builtin_demo)
        side_layout.addWidget(self.demo_btn)

        self.upload_btn = QPushButton("Upload WAV (Mono/Stereo)...", sidebar)
        self.upload_btn.setProperty("secondary", True)
        self.upload_btn.clicked.connect(self._browse_open_wav)
        side_layout.addWidget(self.upload_btn)

        side_layout.addWidget(create_divider(sidebar))
        side_layout.addWidget(create_section_label("Separation Settings", sidebar))

        src_row = QHBoxLayout()
        src_row.addWidget(QLabel("Target Sources", sidebar))
        src_row.addStretch()
        self.num_sources_spin = QSpinBox(sidebar)
        self.num_sources_spin.setRange(2, 4)
        self.num_sources_spin.setValue(2)
        self.num_sources_spin.setFixedWidth(72)
        src_row.addWidget(self.num_sources_spin)
        side_layout.addLayout(src_row)

        side_layout.addWidget(QLabel("Algorithm Mode", sidebar))
        self.mode_combo = QComboBox(sidebar)
        self.mode_combo.addItems(["Auto (Stereo DUET / Mono NMF)", "Force NMF Mono"])
        side_layout.addWidget(self.mode_combo)

        self.separate_btn = QPushButton("Separate Sources", sidebar)
        self.separate_btn.clicked.connect(self.run_separation)
        side_layout.addWidget(self.separate_btn)

        side_layout.addWidget(create_divider(sidebar))
        side_layout.addWidget(create_section_label("Isolated Tracks", sidebar))

        side_layout.addWidget(QLabel("Selected Track", sidebar))
        self.track_combo = QComboBox(sidebar)
        side_layout.addWidget(self.track_combo)

        play_row = QHBoxLayout()
        play_row.setSpacing(8)
        self.play_source_btn = QPushButton("Play Track", sidebar)
        self.play_source_btn.setProperty("secondary", True)
        self.play_source_btn.clicked.connect(self.play_selected_source)
        play_row.addWidget(self.play_source_btn, stretch=1)

        self.play_mix_btn = QPushButton("Play Mix", sidebar)
        self.play_mix_btn.setProperty("secondary", True)
        self.play_mix_btn.clicked.connect(self.play_mix)
        play_row.addWidget(self.play_mix_btn, stretch=1)
        side_layout.addLayout(play_row)

        action_row = QHBoxLayout()
        action_row.setSpacing(8)
        self.export_source_btn = QPushButton("Export WAV...", sidebar)
        self.export_source_btn.setProperty("secondary", True)
        self.export_source_btn.clicked.connect(self._browse_save_source)
        action_row.addWidget(self.export_source_btn, stretch=1)

        self.stop_btn = QPushButton("Stop", sidebar)
        self.stop_btn.setProperty("secondary", True)
        self.stop_btn.clicked.connect(self._player.stop)
        action_row.addWidget(self.stop_btn)
        side_layout.addLayout(action_row)

        side_layout.addStretch()
        root_layout.addWidget(sidebar)

        # Right clean workspace stage
        stage = QWidget(self)
        stage_layout = QVBoxLayout(stage)
        stage_layout.setContentsMargins(18, 16, 18, 16)
        stage_layout.setSpacing(12)

        self.metrics_label = create_metric_banner("No mixture loaded.", stage)
        stage_layout.addWidget(self.metrics_label)

        self.mix_spec_card = SpectrogramCardWidget("Input Mixture Spectrogram", stage)
        stage_layout.addWidget(self.mix_spec_card, stretch=1)

        self.sources_row_layout = QHBoxLayout()
        self.sources_row_layout.setSpacing(12)
        self._source_cards: list[SpectrogramCardWidget] = []
        stage_layout.addLayout(self.sources_row_layout, stretch=1)

        root_layout.addWidget(stage, stretch=1)

        self.load_builtin_demo()

    def _emit_error(self, message: str) -> None:
        if self._on_error is not None:
            self._on_error(message)

    def _emit_status(self, message: str) -> None:
        if self._on_status is not None:
            self._on_status(message)

    def load_builtin_demo(self) -> None:
        """Load the built-in stereo two-speaker demo and separate it."""
        left, right, s1, s2, sr = generate_cocktail_party_demo(
            duration_seconds=0.35, sample_rate=8000, seed=42
        )
        self._channels = [left, right]
        self._sample_rate = sr
        self._truth_sources = (s1, s2)
        self.num_sources_spin.setValue(2)
        self.run_separation()

    def load_wav_file(self, file_path: str) -> bool:
        """Load a mono or stereo WAV file and separate its sources."""
        try:
            channels, sr = read_wav_channels(file_path)
        except (ValidationError, TypeError, OSError) as exc:
            self._emit_error(str(exc))
            return False

        self._channels = channels
        self._sample_rate = sr
        self._truth_sources = None
        return self.run_separation()

    def save_source_wav(self, source_index: int, file_path: str) -> bool:
        """Export an isolated source track to a 16-bit PCM WAV file."""
        if self._result is None or not (0 <= source_index < len(self._result.sources)):
            self._emit_error("Select a valid isolated source track before exporting.")
            return False
        try:
            write_wav(
                file_path,
                self._result.sources[source_index],
                sample_rate=self._result.sample_rate,
            )
        except (ValidationError, TypeError, OSError) as exc:
            self._emit_error(str(exc))
            return False

        self._emit_status(
            f"Exported Source {source_index + 1} to {file_path}."
        )
        return True

    def run_separation(self) -> bool:
        """Separate the currently loaded mixture into isolated tracks."""
        if not self._channels:
            self._emit_error("Load a WAV file or built-in demo first.")
            return False

        k_sources = self.num_sources_spin.value()
        force_mono = self.mode_combo.currentText() == "Force NMF Mono"

        try:
            if len(self._channels) >= 2 and not force_mono:
                res = separate_stereo_sources(
                    self._channels[0],
                    self._channels[1],
                    sample_rate=self._sample_rate,
                    num_sources=k_sources,
                    window_size=256,
                    hop_size=64,
                )
            else:
                if len(self._channels) >= 2:
                    mono = [
                        0.5 * (a + b)
                        for a, b in zip(
                            self._channels[0], self._channels[1], strict=True
                        )
                    ]
                else:
                    mono = self._channels[0]
                res = separate_mono_sources(
                    mono,
                    sample_rate=self._sample_rate,
                    num_sources=k_sources,
                    window_size=256,
                    hop_size=64,
                    iterations=25,
                )
        except (ValidationError, TypeError, ValueError) as exc:
            self._emit_error(str(exc))
            return False

        self._result = res
        self._update_spectrogram_cards(res)

        self.track_combo.clear()
        for idx in range(len(res.sources)):
            self.track_combo.addItem(f"Source {idx + 1}")

        corr_text = ""
        if self._truth_sources is not None and len(res.sources) >= 2:
            s1, s2 = self._truth_sources
            c1 = max(
                compute_correlation(res.sources[0], s1),
                compute_correlation(res.sources[0], s2),
            )
            c2 = max(
                compute_correlation(res.sources[1], s1),
                compute_correlation(res.sources[1], s2),
            )
            corr_text = f"  |  Source correlations: {c1:.2f}, {c2:.2f}"

        self.metrics_label.setText(
            f"Method: {res.method}  |  {len(res.sources)} isolated tracks @ "
            f"{res.sample_rate} Hz{corr_text}"
        )
        self._emit_status(
            f"Separated {len(res.sources)} sources via {res.method}."
        )
        return True

    def _update_spectrogram_cards(self, res: SourceSeparationResult) -> None:
        self.mix_spec_card.set_spectrogram(
            f"Input Mixture ({res.method})", res.mix_spectrogram
        )
        while self._source_cards:
            card = self._source_cards.pop()
            self.sources_row_layout.removeWidget(card)
            card.deleteLater()

        for idx, spec in enumerate(res.source_spectrograms):
            card = SpectrogramCardWidget(f"Isolated Source {idx + 1}", self)
            card.set_spectrogram(f"Isolated Source {idx + 1}", spec)
            self.sources_row_layout.addWidget(card, stretch=1)
            self._source_cards.append(card)

    def play_mix(self) -> bool:
        """Play the loaded mixture (left channel or mono)."""
        if not self._channels:
            return False
        return self._player.play(
            self._channels[0], self._sample_rate, label="input mix"
        )

    def play_selected_source(self) -> bool:
        """Play the currently selected isolated source track."""
        if self._result is None:
            return False
        idx = self.track_combo.currentIndex()
        if not (0 <= idx < len(self._result.sources)):
            return False
        return self._player.play(
            self._result.sources[idx],
            self._result.sample_rate,
            label=f"source {idx + 1}",
        )

    def _browse_open_wav(self) -> None:
        path, _ = QFileDialog.getOpenFileName(
            self, "Open Mono or Stereo WAV Audio", "", "WAV Audio (*.wav)"
        )
        if path:
            self.load_wav_file(path)

    def _browse_save_source(self) -> None:
        idx = max(0, self.track_combo.currentIndex())
        path, _ = QFileDialog.getSaveFileName(
            self,
            f"Export Isolated Source {idx + 1}",
            f"isolated_source_{idx + 1}.wav",
            "WAV Audio (*.wav)",
        )
        if path:
            self.save_source_wav(idx, path)
