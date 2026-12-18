"""Headless Qt smoke tests for the PySide6 Tabbed Studio shell."""

from __future__ import annotations

import os

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from PySide6.QtWidgets import QApplication, QLabel, QMessageBox
import pytest

from fft_project.ui.main_window import MainWindow


@pytest.fixture(scope="module")
def qapp() -> QApplication:
    app = QApplication.instance()
    if app is None:
        app = QApplication([])
    return app


def test_main_window_initializes_six_tabs_and_handles_validation_banner(
    qapp: QApplication, monkeypatch: pytest.MonkeyPatch
) -> None:
    window = MainWindow()
    window.show()
    assert window.tab_widget.count() == 6
    assert window.validation_banner.isVisible() is False
    assert "Ready" in window.statusBar().currentMessage()

    # Non-crashing inline validation banner + status bar update
    window.report_validation_error("Harmonic count must be between 1 and 300.")
    assert window.validation_banner.isVisible() is True
    assert "Harmonic count" in window.validation_label.text()
    assert "Validation error" in window.statusBar().currentMessage()

    # Optional dialog path delegates cleanly without crashing
    called: list[tuple[str, str]] = []
    monkeypatch.setattr(
        QMessageBox,
        "warning",
        lambda _parent, title, text: called.append((title, text)),
    )
    window.report_validation_error("Bad image", title="Load Error", show_dialog=True)
    assert called == [("Load Error", "Bad image")]

    # Clearing / reporting status hides banner
    window.report_status("Loaded contour preset.")
    assert window.validation_banner.isVisible() is False
    assert window.statusBar().currentMessage() == "Loaded contour preset."

    # Replacing a tab preserves index and selection
    custom = QLabel("Custom Tab")
    window.tab_widget.setCurrentIndex(0)
    window.set_tab_widget(0, custom, "1. Custom")
    assert window.tab_widget.widget(0) is custom
    assert window.tab_widget.tabText(0) == "1. Custom"
    assert window.tab_widget.currentIndex() == 0

    with pytest.raises(IndexError):
        window.set_tab_widget(99, QLabel("Out of bounds"))

    window.close()
