"""Tab 5: FFT Image Compression Studio (Layer 3).

Provides built-in test image presets and PNG/JPG loading, a keep-% coefficient
thresholding slider, side-by-side Original / Centered Log-Magnitude Spectrum /
Reconstructed views, and live MSE, PSNR (dB), and compression-ratio readouts.
"""

from __future__ import annotations

from collections.abc import Callable
import math

from PySide6.QtCore import Qt
from PySide6.QtGui import QImage
from PySide6.QtWidgets import (
    QComboBox,
    QFileDialog,
    QHBoxLayout,
    QLabel,
    QPushButton,
    QSlider,
    QVBoxLayout,
    QWidget,
)

from fft_project.services.image_compressor import (
    ImageCompressionResult,
    compress_image_fft,
    generate_test_image,
)
from fft_project.services.validation import ValidationError
from fft_project.ui.image_widgets import (
    ImagePanelWidget,
    qimage_to_grayscale_matrix,
)
from fft_project.ui.layout_helpers import (
    create_divider,
    create_metric_banner,
    create_section_label,
    create_sidebar,
)


class CompressionTab(QWidget):
    """Tab 5: 2D FFT Image Compression via top-k% spectral thresholding."""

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

        self._original_image: list[list[float]] = []
        self._last_result: ImageCompressionResult | None = None

        root_layout = QHBoxLayout(self)
        root_layout.setContentsMargins(0, 0, 0, 0)
        root_layout.setSpacing(0)

        # Left inspector sidebar
        sidebar, side_layout = create_sidebar(self, width=290)

        side_layout.addWidget(create_section_label("Image Source", sidebar))
        side_layout.addWidget(QLabel("Built-in Test Pattern", sidebar))
        self.preset_combo = QComboBox(sidebar)
        self.preset_combo.addItems(["Rings", "Checkerboard", "Gradient"])
        self.preset_combo.currentTextChanged.connect(self.load_preset)
        side_layout.addWidget(self.preset_combo)

        self.load_btn = QPushButton("Load PNG / JPG Image...", sidebar)
        self.load_btn.setProperty("secondary", True)
        self.load_btn.clicked.connect(self._browse_image_file)
        side_layout.addWidget(self.load_btn)

        side_layout.addWidget(create_divider(sidebar))
        side_layout.addWidget(create_section_label("Spectral Thresholding", sidebar))

        keep_hdr = QHBoxLayout()
        keep_hdr.addWidget(QLabel("Keep FFT Coefficients", sidebar))
        keep_hdr.addStretch()
        self.keep_label = QLabel("15%", sidebar)
        self.keep_label.setStyleSheet("color: #2563eb; font-weight: 700;")
        keep_hdr.addWidget(self.keep_label)
        side_layout.addLayout(keep_hdr)

        self.keep_slider = QSlider(Qt.Orientation.Horizontal, sidebar)
        self.keep_slider.setRange(1, 100)
        self.keep_slider.setValue(15)
        self.keep_slider.valueChanged.connect(lambda _v: self.run_compression())
        side_layout.addWidget(self.keep_slider)

        quick_row = QHBoxLayout()
        quick_row.setSpacing(6)
        for pct in (5, 15, 50, 100):
            btn = QPushButton(f"{pct}%", sidebar)
            btn.setProperty("secondary", True)
            btn.clicked.connect(
                lambda _checked=False, target=pct: self.keep_slider.setValue(target)
            )
            quick_row.addWidget(btn)
        side_layout.addLayout(quick_row)

        side_layout.addWidget(create_divider(sidebar))
        note = QLabel(
            "Keeping only the largest-magnitude 2D FFT coefficients discards high-frequency "
            "noise while preserving global structure after the inverse 2D FFT.",
            sidebar,
        )
        note.setWordWrap(True)
        note.setStyleSheet("color: #64748b; font-size: 12px;")
        side_layout.addWidget(note)

        side_layout.addStretch()
        root_layout.addWidget(sidebar)

        # Right clean comparison gallery
        stage = QWidget(self)
        stage_layout = QVBoxLayout(stage)
        stage_layout.setContentsMargins(18, 16, 18, 16)
        stage_layout.setSpacing(14)

        self.metrics_label = create_metric_banner("No image loaded.", stage)
        stage_layout.addWidget(self.metrics_label)

        gallery_row = QHBoxLayout()
        gallery_row.setSpacing(14)
        self.original_panel = ImagePanelWidget("Original Image", stage)
        self.spectrum_panel = ImagePanelWidget("Centered 2D FFT Spectrum", stage)
        self.reconstructed_panel = ImagePanelWidget("Reconstructed (IFFT2D)", stage)
        gallery_row.addWidget(self.original_panel, stretch=1)
        gallery_row.addWidget(self.spectrum_panel, stretch=1)
        gallery_row.addWidget(self.reconstructed_panel, stretch=1)
        stage_layout.addLayout(gallery_row, stretch=1)

        root_layout.addWidget(stage, stretch=1)

        self.load_preset("Rings")

    def _emit_error(self, message: str) -> None:
        if self._on_error is not None:
            self._on_error(message)

    def _emit_status(self, message: str) -> None:
        if self._on_status is not None:
            self._on_status(message)

    def load_preset(self, name: str) -> None:
        """Load one of the built-in 32x32 grayscale test images."""
        try:
            self._original_image = generate_test_image(name.lower(), size=32)
        except (ValidationError, TypeError) as exc:
            self._emit_error(str(exc))
            return
        self.run_compression()

    def load_image_file(self, file_path: str) -> bool:
        """Load a PNG/JPG/BMP image from disk and compress it."""
        if not file_path:
            return False
        return self.load_qimage(QImage(file_path), source_name=file_path)

    def load_qimage(self, qimg: QImage, *, source_name: str = "image") -> bool:
        """Convert a ``QImage`` to grayscale and run FFT compression."""
        if qimg.isNull():
            self._emit_error(f"Could not decode image file: {source_name}")
            return False
        self._original_image = qimage_to_grayscale_matrix(qimg, max_dimension=48)
        return self.run_compression()

    def run_compression(self) -> bool:
        """Compress the loaded image at the slider's keep-% threshold."""
        keep_pct = float(self.keep_slider.value())
        self.keep_label.setText(f"{int(keep_pct)}%")
        if not self._original_image:
            return False

        try:
            res = compress_image_fft(self._original_image, keep_percent=keep_pct)
        except (ValidationError, TypeError, ValueError) as exc:
            self._emit_error(str(exc))
            return False

        self._last_result = res
        rows = len(self._original_image)
        cols = len(self._original_image[0])

        self.original_panel.set_matrix(
            self._original_image, title=f"Original ({rows}x{cols})"
        )
        self.spectrum_panel.set_matrix(
            res.log_magnitude_spectrum,
            title="Centered Log-Magnitude Spectrum",
            auto_normalize=True,
        )
        self.reconstructed_panel.set_matrix(
            res.reconstructed_image,
            title=f"Reconstructed ({int(keep_pct)}% kept)",
        )

        psnr_str = "inf dB (Lossless)" if math.isinf(res.psnr_db) else f"{res.psnr_db:.2f} dB"
        self.metrics_label.setText(
            f"Image: {rows}x{cols}  |  Kept: {res.kept_coefficients}/{res.total_coefficients} "
            f"coeffs ({res.compression_ratio:.2f}x)  |  MSE: {res.mse:.2f}  |  PSNR: {psnr_str}"
        )
        self._emit_status(
            f"Compressed {rows}x{cols} image keeping {int(keep_pct)}% FFT coefficients (PSNR: {psnr_str})."
        )
        return True

    def _browse_image_file(self) -> None:
        path, _ = QFileDialog.getOpenFileName(
            self,
            "Open Image for FFT Compression",
            "",
            "Images (*.png *.jpg *.jpeg *.bmp)",
        )
        if path:
            self.load_image_file(path)
