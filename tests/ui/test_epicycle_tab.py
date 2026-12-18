"""Headless Qt tests for Tab 1: Fourier Epicycles & 1D Heat Equation."""

from __future__ import annotations

import os

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from PySide6.QtGui import QColor, QImage, QPainter
from PySide6.QtWidgets import QApplication
import pytest

from fft_project.ui.main_window import MainWindow
from fft_project.ui.tabs.epicycle_tab import EpicycleTab


@pytest.fixture(scope="module")
def qapp() -> QApplication:
    app = QApplication.instance()
    if app is None:
        app = QApplication([])
    return app


def test_epicycle_tab_presets_harmonics_freehand_and_heat_demo(
    qapp: QApplication,
) -> None:
    errors: list[str] = []
    statuses: list[str] = []
    tab = EpicycleTab(on_error=errors.append, on_status=statuses.append)
    tab.resize(1000, 680)
    tab.show()

    # Initialized with Star preset and 50 harmonics
    assert tab.harmonic_slider.minimum() == 1
    assert tab.harmonic_slider.maximum() == 300
    assert tab.harmonic_slider.value() == 50
    assert len(tab.canvas._active_terms) == 50

    # Harmonic count slider up to 300 switches to 512 samples cleanly
    tab.set_harmonic_count(280)
    assert tab.harmonic_spin.value() == 280
    assert len(tab.canvas._active_terms) == 280

    # Out-of-bounds harmonic count triggers non-crashing error callback
    tab.set_harmonic_count(999)
    assert errors and "n_harmonics" in errors[-1]

    # Freehand stroke updates epicycles
    stroke = [(10.0, 10.0), (110.0, 10.0), (110.0, 110.0), (10.0, 110.0)]
    tab.load_freehand_points(stroke)
    assert len(tab.canvas._all_terms) == 512

    # Advance animation & render paintEvent offscreen without errors
    tab.canvas.step_animation(0.05)
    tab.canvas.repaint()
    tab.heat_time_slider.setValue(40)
    tab.heat_alpha_slider.setValue(25)
    tab.heat_canvas.repaint()

    # Pause/resume toggle works cleanly
    tab.toggle_animation()
    assert tab.play_btn.text() == "Play"
    tab.toggle_animation()
    assert tab.play_btn.text() == "Pause"

    tab.close()


def test_epicycle_tab_black_on_white_image_loader_and_invalid_image_handling(
    qapp: QApplication,
) -> None:
    window = MainWindow()
    window.show()
    tab = window.epicycle_tab

    # Blank white image reports validation error cleanly without crashing
    blank = QImage(32, 32, QImage.Format.Format_RGB32)
    blank.fill(QColor(255, 255, 255))
    assert tab.load_qimage(blank, source_name="blank.png") is False
    assert window.validation_banner.isVisible() is True
    assert "no foreground" in window.validation_label.text()

    # Null image also handled gracefully
    assert tab.load_qimage(QImage(), source_name="missing.png") is False
    assert window.validation_banner.isVisible() is True

    # Black rectangle on white background extracts contour & clears validation banner
    shape = QImage(40, 40, QImage.Format.Format_RGB32)
    shape.fill(QColor(255, 255, 255))
    painter = QPainter(shape)
    painter.fillRect(10, 10, 20, 20, QColor(0, 0, 0))
    painter.end()

    assert tab.load_qimage(shape, source_name="square.png") is True
    assert window.validation_banner.isVisible() is False
    assert "Extracted" in window.statusBar().currentMessage()

    window.close()
