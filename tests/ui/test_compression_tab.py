"""Headless Qt tests for Tab 5: FFT Image Compression."""

from __future__ import annotations

import os

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from PySide6.QtGui import QColor, QImage, QPainter
from PySide6.QtWidgets import QApplication
import pytest

from fft_project.ui.main_window import MainWindow
from fft_project.ui.tabs.compression_tab import CompressionTab


@pytest.fixture(scope="module")
def qapp() -> QApplication:
    app = QApplication.instance()
    if app is None:
        app = QApplication([])
    return app


def test_compression_tab_presets_slider_qimage_and_validation(
    qapp: QApplication,
) -> None:
    window = MainWindow()
    window.show()
    tab: CompressionTab = window.compression_tab

    # Initial Rings 32x32 preset at 15% keep
    assert tab._last_result is not None
    assert "32x32" in tab.metrics_label.text()
    assert "PSNR:" in tab.metrics_label.text()
    assert tab.original_panel._pixmap is not None
    assert tab.spectrum_panel._pixmap is not None
    assert tab.reconstructed_panel._pixmap is not None

    # Moving keep-% slider to 100% achieves lossless PSNR
    tab.keep_slider.setValue(100)
    assert "Lossless" in tab.metrics_label.text()

    # Switching test image preset updates cleanly
    tab.preset_combo.setCurrentText("Checkerboard")
    assert tab._last_result is not None

    # Loading a valid QImage scales & compresses cleanly
    qimg = QImage(64, 48, QImage.Format.Format_RGB32)
    qimg.fill(QColor(240, 240, 240))
    painter = QPainter(qimg)
    painter.fillRect(16, 12, 32, 24, QColor(30, 30, 30))
    painter.end()

    assert tab.load_qimage(qimg, source_name="test.png") is True
    assert window.validation_banner.isVisible() is False

    # Null image triggers non-crashing validation banner
    assert tab.load_qimage(QImage(), source_name="broken.png") is False
    assert window.validation_banner.isVisible() is True

    window.close()
