"""Headless Qt tests for Tab 2: Fast Polynomial Multiplication Benchmark."""

from __future__ import annotations

import os

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from PySide6.QtWidgets import QApplication
import pytest

from fft_project.ui.main_window import MainWindow
from fft_project.ui.tabs.polynomial_tab import PolynomialTab


@pytest.fixture(scope="module")
def qapp() -> QApplication:
    app = QApplication.instance()
    if app is None:
        app = QApplication([])
    return app


def test_polynomial_tab_multiplication_benchmark_and_validation(
    qapp: QApplication,
) -> None:
    window = MainWindow()
    window.show()
    tab: PolynomialTab = window.polynomial_tab

    # Initial multiplication and benchmark table populated cleanly
    assert tab.results_table.rowCount() == 4
    assert "Max |Naive - FFT|" in tab.error_metric_label.text()
    tab.curve_widget.repaint()

    # Valid custom polynomials succeed and clear errors
    tab.poly_a_edit.setText("2, 0, -1")
    tab.poly_b_edit.setText("3, 4")
    assert tab.run_polynomial_multiply() is True
    assert "6 + 8x" in tab.fft_result_label.text()
    assert window.validation_banner.isVisible() is False

    # Invalid polynomial inputs trigger non-crashing validation banner
    tab.poly_a_edit.setText("")
    assert tab.run_polynomial_multiply() is False
    assert window.validation_banner.isVisible() is True

    tab.poly_a_edit.setText("1, abc")
    assert tab.run_polynomial_multiply() is False
    assert "not a valid number" in window.validation_label.text()

    tab.poly_a_edit.setText("1, nan")
    assert tab.run_polynomial_multiply() is False
    assert "must be finite" in window.validation_label.text()

    window.close()
