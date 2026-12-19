"""Tab 6: 2D FFT Convolution Lab (Layer 3).

Provides built-in test images and PNG/JPG loading, convolution kernel presets
(Gaussian, Box, Sharpen, Sobel) plus an editable custom kernel matrix, side-by-side
Spatial vs. 2D FFT convolution outputs, timing/operation metrics, and a written
explanation of the O(N^2 log N) Convolution Theorem speedup.
"""

from __future__ import annotations

from collections.abc import Callable

from PySide6.QtCore import Qt
from PySide6.QtGui import QImage
from PySide6.QtWidgets import (
    QComboBox,
    QFileDialog,
    QGroupBox,
    QHBoxLayout,
    QLabel,
    QPlainTextEdit,
    QPushButton,
    QSplitter,
    QTextEdit,
    QVBoxLayout,
    QWidget,
)

from fft_project.services.conv2d_service import (
    Conv2dComparisonResult,
    compare_conv2d_methods,
    get_kernel_preset,
    list_kernel_presets,
)
from fft_project.services.image_compressor import generate_test_image
from fft_project.services.validation import (
    ValidationError,
    validate_convolution_kernel,
    validate_float_range,
)
from fft_project.ui.image_widgets import (
    ImagePanelWidget,
    qimage_to_grayscale_matrix,
)

_SPEEDUP_EXPLANATION_TEXT = (
    "Why 2D FFT Convolution Achieves O(N^2 log N) Speedup:\n"
    "1. Direct Spatial Cost O(N^2 * K^2): For an N x N image and a K x K kernel, "
    "direct convolution performs K^2 multiply-accumulate operations per pixel. "
    "Doubling the kernel side length quadruples the runtime.\n"
    "2. Convolution Theorem: Spatial linear convolution equals pointwise spectral "
    "multiplication in the frequency domain: I * K = IFFT2D(FFT2D(I_pad) * FFT2D(K_pad)).\n"
    "3. Zero-Padding Prevents Aliasing: Both arrays are zero-padded to power-of-two "
    "dimensions P_H x P_W >= (H + K_h - 1) x (W + K_w - 1) so circular FFT convolution "
    "matches exact linear convolution.\n"
    "4. Kernel-Independent Scaling O(N^2 log N): Row-column 2D Cooley-Tukey FFT costs "
    "O(P_H * P_W * log(P_H * P_W)) regardless of kernel size K, overtaking direct "
    "spatial loops cleanly as kernel dimensions grow."
)


def _format_kernel_text(kernel: list[list[float]]) -> str:
    """Format a 2D kernel matrix into aligned editable text rows."""
    return "\n".join(
        "  ".join(f"{val:.4g}" for val in row) for row in kernel
    )


def _parse_kernel_text(text: str) -> list[list[float]]:
    """Parse multiline numeric text into a validated odd-sized 2D kernel."""
    lines = [line.strip() for line in text.splitlines() if line.strip()]
    if not lines:
        raise ValidationError("Custom kernel must contain at least one numeric row.")

    matrix: list[list[float]] = []
    for row_idx, line in enumerate(lines):
        tokens = line.replace(",", " ").split()
        row: list[float] = []
        for col_idx, tok in enumerate(tokens):
            try:
                raw = float(tok)
            except ValueError as exc:
                raise ValidationError(
                    f"Kernel entry ({row_idx}, {col_idx}) ({tok!r}) is not a valid number."
                ) from exc
            row.append(
                validate_float_range(raw, f"kernel[{row_idx}][{col_idx}]", -1e6, 1e6)
            )
        matrix.append(row)

    return validate_convolution_kernel(matrix, require_odd_size=True)


class ConvolutionTab(QWidget):
    """Tab 6: Interactive 2D Spatial vs. 2D FFT Convolution Laboratory."""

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

        self._image: list[list[float]] = []
        self._last_result: Conv2dComparisonResult | None = None

        root_layout = QVBoxLayout(self)

        # Top controls bar
        ctrl_group = QGroupBox("Image, Kernel Preset && Custom Kernel Editor", self)
        ctrl_layout = QVBoxLayout(ctrl_group)

        row1 = QHBoxLayout()
        row1.addWidget(QLabel("Test Image:", ctrl_group))
        self.image_combo = QComboBox(ctrl_group)
        self.image_combo.addItems(["Rings", "Checkerboard", "Gradient"])
        self.image_combo.currentTextChanged.connect(self.load_image_preset)
        row1.addWidget(self.image_combo)

        self.load_img_btn = QPushButton("Load PNG/JPG...", ctrl_group)
        self.load_img_btn.setProperty("secondary", True)
        self.load_img_btn.clicked.connect(self._browse_image_file)
        row1.addWidget(self.load_img_btn)

        row1.addWidget(QLabel("Kernel Preset:", ctrl_group))
        self.kernel_combo = QComboBox(ctrl_group)
        self.kernel_combo.addItems(list_kernel_presets())
        self.kernel_combo.setCurrentText("sobel")
        self.kernel_combo.currentTextChanged.connect(self.select_kernel_preset)
        row1.addWidget(self.kernel_combo)

        self.apply_btn = QPushButton("Apply && Benchmark", ctrl_group)
        self.apply_btn.clicked.connect(self.run_convolution)
        row1.addWidget(self.apply_btn)
        row1.addStretch()
        ctrl_layout.addLayout(row1)

        editor_splitter = QSplitter(Qt.Orientation.Horizontal, ctrl_group)

        kernel_box = QWidget(editor_splitter)
        kernel_box_layout = QVBoxLayout(kernel_box)
        kernel_box_layout.setContentsMargins(0, 0, 0, 0)
        kernel_box_layout.addWidget(
            QLabel("Custom Odd-Sized Kernel Matrix (space/comma-separated rows):", kernel_box)
        )
        self.kernel_editor = QPlainTextEdit(kernel_box)
        self.kernel_editor.setMaximumHeight(96)
        self.kernel_editor.setStyleSheet("font-family: monospace; font-size: 12px;")
        kernel_box_layout.addWidget(self.kernel_editor)
        editor_splitter.addWidget(kernel_box)

        explain_box = QWidget(editor_splitter)
        explain_layout = QVBoxLayout(explain_box)
        explain_layout.setContentsMargins(0, 0, 0, 0)
        explain_layout.addWidget(QLabel("Asymptotic O(N^2 log N) Speedup Explanation:", explain_box))
        self.explanation_view = QTextEdit(explain_box)
        self.explanation_view.setReadOnly(True)
        self.explanation_view.setMaximumHeight(96)
        self.explanation_view.setPlainText(_SPEEDUP_EXPLANATION_TEXT)
        explain_layout.addWidget(self.explanation_view)
        editor_splitter.addWidget(explain_box)
        editor_splitter.setSizes([360, 620])
        ctrl_layout.addWidget(editor_splitter)

        self.metrics_label = QLabel("Ready.", ctrl_group)
        self.metrics_label.setStyleSheet("font-weight: 600; color: #1d4ed8;")
        ctrl_layout.addWidget(self.metrics_label)
        root_layout.addWidget(ctrl_group)

        # Bottom image panels: Input | Spatial Output | FFT Output
        view_group = QGroupBox(
            "Convolution Output Comparison (Input | Direct Spatial | 2D FFT)",
            self,
        )
        view_layout = QHBoxLayout(view_group)
        self.input_panel = ImagePanelWidget("Input Image", view_group)
        self.spatial_panel = ImagePanelWidget("Direct Spatial Output", view_group)
        self.fft_panel = ImagePanelWidget("2D FFT Output", view_group)
        view_layout.addWidget(self.input_panel, stretch=1)
        view_layout.addWidget(self.spatial_panel, stretch=1)
        view_layout.addWidget(self.fft_panel, stretch=1)
        root_layout.addWidget(view_group, stretch=1)

        self._image = generate_test_image("rings", size=24)
        self.select_kernel_preset("sobel")

    def _emit_error(self, message: str) -> None:
        if self._on_error is not None:
            self._on_error(message)

    def _emit_status(self, message: str) -> None:
        if self._on_status is not None:
            self._on_status(message)

    def load_image_preset(self, name: str) -> None:
        """Load a built-in 24x24 grayscale test image and run convolution."""
        try:
            self._image = generate_test_image(name.lower(), size=24)
        except (ValidationError, TypeError) as exc:
            self._emit_error(str(exc))
            return
        self.run_convolution()

    def load_image_file(self, file_path: str) -> bool:
        """Load a PNG/JPG/BMP image from disk and run 2D convolution."""
        if not file_path:
            return False
        return self.load_qimage(QImage(file_path), source_name=file_path)

    def load_qimage(self, qimg: QImage, *, source_name: str = "image") -> bool:
        """Decode a ``QImage`` into a bounded grayscale matrix and convolve."""
        if qimg.isNull():
            self._emit_error(f"Could not decode image file: {source_name}")
            return False
        self._image = qimage_to_grayscale_matrix(qimg, max_dimension=32)
        return self.run_convolution()

    def select_kernel_preset(self, preset_name: str) -> None:
        """Load a built-in kernel into the editor and run convolution."""
        try:
            kernel = get_kernel_preset(preset_name)
        except (ValidationError, TypeError) as exc:
            self._emit_error(str(exc))
            return
        self.kernel_editor.setPlainText(_format_kernel_text(kernel))
        self.run_convolution()

    def run_convolution(self) -> bool:
        """Parse custom kernel editor, run spatial vs. FFT convolution, and update UI."""
        if not self._image:
            self._emit_error("Load an image before running 2D convolution.")
            return False
        try:
            kernel = _parse_kernel_text(self.kernel_editor.toPlainText())
            res = compare_conv2d_methods(self._image, kernel)
        except (ValidationError, TypeError, ValueError) as exc:
            self._emit_error(str(exc))
            return False

        self._last_result = res
        rows, cols = res.image_shape
        k_rows, k_cols = res.kernel_shape
        p_rows, p_cols = res.padded_shape

        self.input_panel.set_matrix(self._image, title=f"Input ({rows}x{cols})")
        self.spatial_panel.set_matrix(
            res.spatial_output,
            title=f"Direct Spatial ({res.spatial_seconds * 1000.0:.2f} ms)",
            auto_normalize=True,
        )
        self.fft_panel.set_matrix(
            res.fft_output,
            title=f"2D FFT ({res.fft_seconds * 1000.0:.2f} ms)",
            auto_normalize=True,
        )

        self.metrics_label.setText(
            f"Image: {rows}x{cols}  |  Kernel: {k_rows}x{k_cols}  |  "
            f"FFT Grid: {p_rows}x{p_cols}  |  Spatial: {res.spatial_seconds * 1000.0:.2f} ms "
            f"({res.spatial_ops_estimate:,} ops)  |  FFT: {res.fft_seconds * 1000.0:.2f} ms "
            f"({res.fft_ops_estimate:,} ops)  |  Max Diff: {res.max_abs_error:.2e}"
        )
        self.explanation_view.setPlainText(
            f"{res.complexity_explanation}\n\n{_SPEEDUP_EXPLANATION_TEXT}"
        )
        self._emit_status(
            f"2D Convolution complete ({rows}x{cols} * {k_rows}x{k_cols}); max |Spatial - FFT| = {res.max_abs_error:.2e}."
        )
        return True

    def _browse_image_file(self) -> None:
        path, _ = QFileDialog.getOpenFileName(
            self,
            "Open Image for 2D Convolution",
            "",
            "Images (*.png *.jpg *.jpeg *.bmp)",
        )
        if path:
            self.load_image_file(path)
