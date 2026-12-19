"""Headless Qt tests for Tab 6: 2D FFT Convolution Lab."""

from __future__ import annotations

import os

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from PySide6.QtGui import QColor, QImage
from PySide6.QtWidgets import QApplication
import pytest

from fft_project.ui.main_window import MainWindow
from fft_project.ui.tabs.convolution_tab import ConvolutionTab


@pytest.fixture(scope="module")
def qapp() -> QApplication:
    app = QApplication.instance()
    if app is None:
        app = QApplication([])
    return app


def test_convolution_tab_presets_custom_kernel_explanation_and_validation(
    qapp: QApplication,
) -> None:
    window = MainWindow()
    window.show()
    tab: ConvolutionTab = window.convolution_tab

    # Initializes cleanly with sobel on 24x24 Rings test image
    assert tab._last_result is not None
    assert tab._last_result.image_shape == (24, 24)
    assert tab._last_result.kernel_shape == (3, 3)
    assert tab._last_result.max_abs_error < 1e-7
    assert "O(N^2 * K^2)" in tab.explanation_view.toPlainText()
    assert "Convolution Theorem" in tab.explanation_view.toPlainText()

    # Switching preset to gaussian_5x5 updates editor and recomputes
    tab.kernel_combo.setCurrentText("gaussian_5x5")
    assert tab._last_result.kernel_shape == (5, 5)
    assert tab._last_result.max_abs_error < 1e-7

    # Custom odd kernel editor works
    tab.kernel_editor.setPlainText("0 -1 0\n-1 5 -1\n0 -1 0")
    assert tab.run_convolution() is True
    assert window.validation_banner.isVisible() is False

    # Invalid custom kernels report non-crashing validation errors
    tab.kernel_editor.setPlainText("1 2\n3 4")  # even dimensions
    assert tab.run_convolution() is False
    assert window.validation_banner.isVisible() is True
    assert "odd" in window.validation_label.text()

    tab.kernel_editor.setPlainText("1 bad 3")
    assert tab.run_convolution() is False
    assert "not a valid number" in window.validation_label.text()

    tab.kernel_editor.setPlainText("")
    assert tab.run_convolution() is False
    assert "at least one numeric row" in window.validation_label.text()

    # Valid QImage loading recovers cleanly
    img = QImage(32, 24, QImage.Format.Format_RGB32)
    img.fill(QColor(120, 120, 120))
    tab.kernel_combo.setCurrentText("box")
    assert tab.load_qimage(img, source_name="custom.png") is True
    assert window.validation_banner.isVisible() is False

    window.close()
