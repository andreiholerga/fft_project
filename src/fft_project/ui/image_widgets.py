"""Reusable grayscale matrix <-> QImage display widgets for Layer 3 image tabs."""

from __future__ import annotations

from PySide6.QtCore import Qt
from PySide6.QtGui import QColor, QImage, QPixmap
from PySide6.QtWidgets import QFrame, QLabel, QVBoxLayout, QWidget


def qimage_to_grayscale_matrix(
    qimg: QImage,
    *,
    max_dimension: int = 48,
) -> list[list[float]]:
    """Convert a non-null ``QImage`` into a bounded grayscale ``list[list[float]]``."""
    gray = qimg.convertToFormat(QImage.Format.Format_Grayscale8)
    if max(gray.width(), gray.height()) > max_dimension:
        gray = gray.scaled(
            max_dimension,
            max_dimension,
            Qt.AspectRatioMode.KeepAspectRatio,
            Qt.TransformationMode.SmoothTransformation,
        )
    width = gray.width()
    height = gray.height()
    return [
        [float(gray.pixelColor(col, row).red()) for col in range(width)]
        for row in range(height)
    ]


def matrix_to_qimage(
    matrix: list[list[float]],
    *,
    auto_normalize: bool = False,
) -> QImage:
    """Render a 2D numeric matrix into a grayscale ``QImage``."""
    rows = len(matrix)
    cols = len(matrix[0]) if rows else 0
    if rows == 0 or cols == 0:
        return QImage()

    if auto_normalize:
        lo = min(val for row in matrix for val in row)
        hi = max(val for row in matrix for val in row)
        span = max(1e-9, hi - lo)
    else:
        lo = 0.0
        span = 255.0

    img = QImage(cols, rows, QImage.Format.Format_RGB32)
    for r in range(rows):
        for c in range(cols):
            if auto_normalize:
                gray_val = int(round(max(0.0, min(255.0, ((matrix[r][c] - lo) / span) * 255.0))))
            else:
                gray_val = int(round(max(0.0, min(255.0, matrix[r][c]))))
            img.setPixelColor(c, r, QColor(gray_val, gray_val, gray_val))
    return img


class ImagePanelWidget(QFrame):
    """Clean titled image preview card with aspect-preserving scaling."""

    def __init__(self, title: str, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setMinimumSize(200, 220)
        self.setStyleSheet(
            "ImagePanelWidget { background-color: #ffffff; border: 1px solid #e2e8f0; border-radius: 8px; }"
        )
        layout = QVBoxLayout(self)
        layout.setContentsMargins(10, 10, 10, 10)
        layout.setSpacing(8)

        self.title_label = QLabel(title, self)
        self.title_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.title_label.setStyleSheet("font-size: 12px; font-weight: 600; color: #475569; border: none;")

        self.image_label = QLabel(self)
        self.image_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.image_label.setMinimumSize(170, 170)
        self.image_label.setStyleSheet(
            "background-color: #f1f5f9; border: 1px solid #e2e8f0; border-radius: 6px; padding: 6px;"
        )

        layout.addWidget(self.title_label)
        layout.addWidget(self.image_label, stretch=1)
        self._pixmap: QPixmap | None = None

    def set_matrix(
        self,
        matrix: list[list[float]],
        *,
        title: str | None = None,
        auto_normalize: bool = False,
    ) -> None:
        """Render ``matrix`` into this panel."""
        if title is not None:
            self.title_label.setText(title)
        qimg = matrix_to_qimage(matrix, auto_normalize=auto_normalize)
        if qimg.isNull():
            self._pixmap = None
            self.image_label.clear()
            return
        self._pixmap = QPixmap.fromImage(qimg)
        self._refresh()

    def _refresh(self) -> None:
        if self._pixmap is None or self._pixmap.isNull():
            return
        scaled = self._pixmap.scaled(
            max(16, self.image_label.width() - 14),
            max(16, self.image_label.height() - 14),
            Qt.AspectRatioMode.KeepAspectRatio,
            Qt.TransformationMode.FastTransformation,
        )
        self.image_label.setPixmap(scaled)

    def resizeEvent(self, event: object) -> None:
        super().resizeEvent(event)
        self._refresh()
