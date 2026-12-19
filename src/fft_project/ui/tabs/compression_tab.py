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
    QGroupBox,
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

        root_layout = QVBoxLayout(self)

        ctrl_group = QGroupBox("Image Source && Spectral Keep-Percentage", self)
        ctrl_layout = QVBoxLayout(ctrl_group)

        row1 = QHBoxLayout()
        row1.addWidget(QLabel("Test Image:", ctrl_group))
        self.preset_combo = QComboBox(ctrl_group)
        self.preset_combo.addItems(["Rings", "Checkerboard", "Gradient"])
        self.preset_combo.currentTextChanged.connect(self.load_preset)
        row1.addWidget(self.preset_combo)

        self.load_btn = QPushButton("Load PNG/JPG Image...", ctrl_group)
        self.load_btn.setProperty("secondary", True)
        self.load_btn.clicked.connect(self._browse_image_file)
        row1.addWidget(self.load_btn)

        row1.addWidget(QLabel("Keep FFT Coefficients (%):", ctrl_group))
        self.keep_slider = QSlider(Qt.Orientation.Horizontal, ctrl_group)
        self.keep_slider.setRange(1, 100)
        self.keep_slider.setValue(15)
        self.keep_label = QLabel("15%", ctrl_group)
        self.keep_slider.valueChanged.connect(lambda _v: self.run_compression())
        row1.addWidget(self.keep_slider, stretch=1)
        row1.addWidget(self.keep_label)
        ctrl_layout.addLayout(row1)

        self.metrics_label = QLabel("No image loaded.", ctrl_group)
        self.metrics_label.setStyleSheet("font-weight: 600; color: #1d4ed8;")
        ctrl_layout.addWidget(self.metrics_label)
        root_layout.addWidget(ctrl_group)

        # Side-by-side 3-panel visualization
        view_group = QGroupBox(
            "Side-by-Side Comparison: Original | 2D FFT Spectrum | Reconstructed",
            self,
        )
        view_layout = QHBoxLayout(view_group)
        self.original_panel = ImagePanelWidget("Original Image", view_group)
        self.spectrum_panel = ImagePanelWidget("Centered 2D FFT Log-Spectrum", view_group)
        self.reconstructed_panel = ImagePanelWidget("Reconstructed (IFFT2D)", view_group)
        view_layout.addWidget(self.original_panel, stretch=1)
        view_layout.addWidget(self.spectrum_panel, stretch=1)
        view_layout.addWidget(self.reconstructed_panel, stretch=1)
        root_layout.addWidget(view_group, stretch=1)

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
