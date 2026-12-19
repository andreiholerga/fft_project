"""Comprehensive headless Qt smoke tests across all 6 FFT Signal Studio tabs.

Verifies that every tab initializes inside :class:`MainWindow`, switches and
repaints cleanly offscreen, and handles invalid inputs via the non-crashing
shared validation banner without raising unhandled exceptions.
"""

from __future__ import annotations

import os
from pathlib import Path

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from PySide6.QtCore import QPointF, Qt
from PySide6.QtGui import QColor, QImage, QMouseEvent
from PySide6.QtWidgets import QApplication
import pytest

from fft_project.ui.main_window import MainWindow
from fft_project.ui.tabs import (
    CocktailTab,
    CompressionTab,
    ConvolutionTab,
    DenoiserTab,
    EpicycleTab,
    PolynomialTab,
)


@pytest.fixture(scope="module")
def qapp() -> QApplication:
    app = QApplication.instance()
    if app is None:
        app = QApplication([])
    return app


def test_all_six_tabs_initialize_render_and_switch_cleanly(qapp: QApplication) -> None:
    window = MainWindow()
    window.resize(1200, 800)
    window.show()

    expected_types = (
        EpicycleTab,
        PolynomialTab,
        DenoiserTab,
        CocktailTab,
        CompressionTab,
        ConvolutionTab,
    )
    assert window.tab_widget.count() == 6
    for idx, expected_cls in enumerate(expected_types):
        window.tab_widget.setCurrentIndex(idx)
        widget = window.tab_widget.currentWidget()
        assert isinstance(widget, expected_cls)
        widget.repaint()

    assert window.validation_banner.isVisible() is False
    window.close()


def test_every_tab_handles_invalid_inputs_without_crashing(
    qapp: QApplication, tmp_path: Path
) -> None:
    window = MainWindow()
    window.show()

    # Tab 1: Epicycles — single-point click stroke, blank image, invalid harmonic count
    tab1 = window.epicycle_tab
    press = QMouseEvent(
        QMouseEvent.Type.MouseButtonPress,
        QPointF(20.0, 20.0),
        QPointF(20.0, 20.0),
        Qt.MouseButton.LeftButton,
        Qt.MouseButton.LeftButton,
        Qt.KeyboardModifier.NoModifier,
    )
    release = QMouseEvent(
        QMouseEvent.Type.MouseButtonRelease,
        QPointF(20.0, 20.0),
        QPointF(20.0, 20.0),
        Qt.MouseButton.LeftButton,
        Qt.MouseButton.NoButton,
        Qt.KeyboardModifier.NoModifier,
    )
    tab1.canvas.mousePressEvent(press)
    tab1.canvas.mouseReleaseEvent(release)
    assert window.validation_banner.isVisible() is True

    tab1.set_harmonic_count(0)
    assert window.validation_banner.isVisible() is True
    tab1.load_preset("Heart")
    assert window.validation_banner.isVisible() is False

    # Tab 2: Polynomial Benchmark — invalid text / Inf
    tab2 = window.polynomial_tab
    tab2.poly_b_edit.setText("1, inf")
    assert tab2.run_polynomial_multiply() is False
    assert window.validation_banner.isVisible() is True
    tab2.poly_b_edit.setText("1, 2")
    assert tab2.run_polynomial_multiply() is True
    assert window.validation_banner.isVisible() is False

    # Tab 3: Audio Denoiser — corrupt WAV and directory export target
    tab3 = window.denoiser_tab
    corrupt_wav = tmp_path / "corrupt.wav"
    corrupt_wav.write_bytes(b"BAD_WAV_HEADER")
    assert tab3.load_wav_file(str(corrupt_wav)) is False
    assert window.validation_banner.isVisible() is True
    assert tab3.save_denoised_wav(str(tmp_path)) is False
    assert window.validation_banner.isVisible() is True
    tab3.load_builtin_demo()
    assert window.validation_banner.isVisible() is False

    # Tab 4: Cocktail Party — missing WAV and invalid source index export
    tab4 = window.cocktail_tab
    assert tab4.load_wav_file(str(tmp_path / "does_not_exist.wav")) is False
    assert window.validation_banner.isVisible() is True
    assert tab4.save_source_wav(99, str(tmp_path / "out.wav")) is False
    assert window.validation_banner.isVisible() is True
    tab4.load_builtin_demo()
    assert window.validation_banner.isVisible() is False

    # Tab 5: Image Compression — unknown preset and null image
    tab5 = window.compression_tab
    tab5.load_preset("nonexistent")
    assert window.validation_banner.isVisible() is True
    assert tab5.load_qimage(QImage()) is False
    assert window.validation_banner.isVisible() is True
    tab5.load_preset("Gradient")
    assert window.validation_banner.isVisible() is False

    # Tab 6: 2D Convolution — jagged kernel, null image, unknown kernel preset
    tab6 = window.convolution_tab
    tab6.kernel_editor.setPlainText("1 2 3\n4 5")
    assert tab6.run_convolution() is False
    assert window.validation_banner.isVisible() is True
    assert tab6.load_qimage(QImage()) is False
    assert window.validation_banner.isVisible() is True
    tab6.select_kernel_preset("unknown_kernel")
    assert window.validation_banner.isVisible() is True
    tab6.select_kernel_preset("sharpen")
    assert window.validation_banner.isVisible() is False

    # Also test blank image recovery on Tab 5/6 using valid QImage
    valid_img = QImage(16, 16, QImage.Format.Format_RGB32)
    valid_img.fill(QColor(100, 150, 200))
    assert tab5.load_qimage(valid_img) is True
    assert tab6.load_qimage(valid_img) is True
    assert window.validation_banner.isVisible() is False

    window.close()
