"""Main application window and GUI entry point (Layer 3).

Provides the PySide6 Tabbed Studio shell with clean modern styling, a shared
non-crashing validation error banner, optional modal error dialog helper, and
status bar feedback. All numerical and domain logic is delegated to Layer 2
services.
"""

from __future__ import annotations

from collections.abc import Sequence
import sys

from PySide6.QtCore import Qt
from PySide6.QtWidgets import (
    QApplication,
    QFrame,
    QHBoxLayout,
    QLabel,
    QMainWindow,
    QMessageBox,
    QPushButton,
    QStatusBar,
    QTabWidget,
    QVBoxLayout,
    QWidget,
)

from fft_project.services.app_metadata import AppMetadata, get_app_metadata
from fft_project.ui.tabs.cocktail_tab import CocktailTab
from fft_project.ui.tabs.compression_tab import CompressionTab
from fft_project.ui.tabs.denoiser_tab import DenoiserTab
from fft_project.ui.tabs.epicycle_tab import EpicycleTab
from fft_project.ui.tabs.polynomial_tab import PolynomialTab

_STUDIO_STYLESHEET = """
QMainWindow {
    background-color: #f3f6fb;
}
QWidget {
    color: #1e293b;
    font-size: 13px;
}
QTabWidget::pane {
    border: 1px solid #d5deeb;
    border-radius: 8px;
    background-color: #ffffff;
    padding: 8px;
}
QTabBar::tab {
    background-color: #e6ecf5;
    color: #334155;
    border: 1px solid #d5deeb;
    border-bottom: none;
    border-top-left-radius: 6px;
    border-top-right-radius: 6px;
    padding: 8px 14px;
    margin-right: 4px;
    font-weight: 500;
}
QTabBar::tab:selected {
    background-color: #ffffff;
    color: #1d4ed8;
    font-weight: 600;
}
QGroupBox {
    border: 1px solid #dce4f0;
    border-radius: 6px;
    margin-top: 10px;
    padding: 10px 8px 8px 8px;
    font-weight: 600;
    background-color: #f8fafd;
}
QGroupBox::title {
    subcontrol-origin: margin;
    left: 10px;
    padding: 0 4px;
    color: #1e3a8a;
}
QPushButton {
    background-color: #2563eb;
    color: #ffffff;
    border: none;
    border-radius: 5px;
    padding: 6px 12px;
    font-weight: 500;
}
QPushButton:hover {
    background-color: #1d4ed8;
}
QPushButton:disabled {
    background-color: #94a3b8;
}
QPushButton[secondary="true"] {
    background-color: #e2e8f0;
    color: #1e293b;
}
QPushButton[secondary="true"]:hover {
    background-color: #cbd5e1;
}
QFrame#ValidationBanner {
    background-color: #fef2f2;
    border: 1px solid #ef4444;
    border-radius: 6px;
    padding: 6px 10px;
}
QLabel#ValidationBannerText {
    color: #991b1b;
    font-weight: 500;
}
QStatusBar {
    background-color: #e9eef6;
    border-top: 1px solid #d5deeb;
    color: #334155;
}
"""


def _build_placeholder_tab(title: str, description: str) -> QWidget:
    """Create a clean placeholder panel for tabs scheduled in upcoming builds."""
    panel = QWidget()
    layout = QVBoxLayout(panel)
    layout.setAlignment(Qt.AlignmentFlag.AlignCenter)

    heading = QLabel(title, panel)
    heading.setAlignment(Qt.AlignmentFlag.AlignCenter)
    heading.setStyleSheet("font-size: 18px; font-weight: 600; color: #1e3a8a;")

    body = QLabel(description, panel)
    body.setAlignment(Qt.AlignmentFlag.AlignCenter)
    body.setWordWrap(True)
    body.setStyleSheet("font-size: 13px; color: #64748b; max-width: 520px;")

    layout.addWidget(heading)
    layout.addWidget(body)
    return panel


class MainWindow(QMainWindow):
    """Top-level tabbed desktop window shell for the FFT Signal Studio."""

    def __init__(self, metadata: AppMetadata | None = None) -> None:
        """Initialize the studio shell, styling, validation banner, and tabs.

        Args:
            metadata: Optional metadata override. Defaults to
                :func:`fft_project.services.app_metadata.get_app_metadata`.
        """
        super().__init__()
        self._metadata = metadata if metadata is not None else get_app_metadata()
        self.setWindowTitle(f"{self._metadata.name} v{self._metadata.version}")
        self.setMinimumSize(1120, 740)
        self.setStyleSheet(_STUDIO_STYLESHEET)

        central = QWidget(self)
        root_layout = QVBoxLayout(central)
        root_layout.setContentsMargins(12, 10, 12, 10)
        root_layout.setSpacing(8)

        # Header bar
        header_row = QHBoxLayout()
        title_label = QLabel(self._metadata.name, central)
        title_label.setStyleSheet("font-size: 18px; font-weight: 700; color: #0f172a;")
        version_label = QLabel(f"v{self._metadata.version}  |  3-Tier From-Scratch FFT", central)
        version_label.setStyleSheet("font-size: 12px; color: #475569;")
        header_row.addWidget(title_label)
        header_row.addStretch()
        header_row.addWidget(version_label)
        root_layout.addLayout(header_row)

        # Shared non-crashing inline validation error banner
        self.validation_banner = QFrame(central)
        self.validation_banner.setObjectName("ValidationBanner")
        banner_layout = QHBoxLayout(self.validation_banner)
        banner_layout.setContentsMargins(8, 4, 8, 4)

        self.validation_label = QLabel("", self.validation_banner)
        self.validation_label.setObjectName("ValidationBannerText")
        self.validation_label.setWordWrap(True)

        dismiss_btn = QPushButton("Dismiss", self.validation_banner)
        dismiss_btn.setProperty("secondary", True)
        dismiss_btn.setFixedWidth(84)
        dismiss_btn.clicked.connect(self.clear_validation_error)

        banner_layout.addWidget(self.validation_label, stretch=1)
        banner_layout.addWidget(dismiss_btn)
        self.validation_banner.setVisible(False)
        root_layout.addWidget(self.validation_banner)

        # Tabbed studio workspace
        self.tab_widget = QTabWidget(central)
        root_layout.addWidget(self.tab_widget, stretch=1)

        self._init_default_tabs()
        self.setCentralWidget(central)

        status_bar = QStatusBar(self)
        self.setStatusBar(status_bar)
        self.report_status("Ready — select a tab or load a signal to begin.")

    def _init_default_tabs(self) -> None:
        """Populate the 6 studio tab slots."""
        self.epicycle_tab = EpicycleTab(
            on_error=self.report_validation_error,
            on_status=self.report_status,
            parent=self,
        )
        self.tab_widget.addTab(self.epicycle_tab, "1. Epicycles & Heat")

        self.polynomial_tab = PolynomialTab(
            on_error=self.report_validation_error,
            on_status=self.report_status,
            parent=self,
        )
        self.tab_widget.addTab(self.polynomial_tab, "2. Poly Benchmark")

        self.denoiser_tab = DenoiserTab(
            on_error=self.report_validation_error,
            on_status=self.report_status,
            parent=self,
        )
        self.tab_widget.addTab(self.denoiser_tab, "3. Audio Denoiser")

        self.cocktail_tab = CocktailTab(
            on_error=self.report_validation_error,
            on_status=self.report_status,
            parent=self,
        )
        self.tab_widget.addTab(self.cocktail_tab, "4. Cocktail Party")

        self.compression_tab = CompressionTab(
            on_error=self.report_validation_error,
            on_status=self.report_status,
            parent=self,
        )
        self.tab_widget.addTab(self.compression_tab, "5. Image Compression")

        placeholder_tabs = [
            ("6. 2D Convolution", "Spatial vs. 2D FFT convolution timing & complexity lab."),
        ]
        for label, desc in placeholder_tabs:
            self.tab_widget.addTab(_build_placeholder_tab(label, desc), label)

    def set_tab_widget(self, index: int, widget: QWidget, label: str | None = None) -> None:
        """Replace a studio tab slot at ``index`` with a concrete tab widget.

        Args:
            index: Zero-based tab index to replace.
            widget: Concrete ``QWidget`` tab implementation.
            label: Optional updated tab title.
        """
        if index < 0 or index >= self.tab_widget.count():
            raise IndexError(f"Tab index {index} out of range.")
        tab_title = label if label is not None else self.tab_widget.tabText(index)
        was_current = self.tab_widget.currentIndex() == index
        self.tab_widget.removeTab(index)
        self.tab_widget.insertTab(index, widget, tab_title)
        if was_current:
            self.tab_widget.setCurrentIndex(index)

    def report_status(self, message: str) -> None:
        """Display an informational message in the status bar and clear errors."""
        self.clear_validation_error()
        self.statusBar().showMessage(message)

    def report_validation_error(
        self,
        message: str,
        *,
        title: str = "Input Validation Error",
        show_dialog: bool = False,
    ) -> None:
        """Display a non-crashing validation error in the banner, status bar, and optional dialog.

        Args:
            message: Clear user-facing description of the validation failure.
            title: Dialog title when ``show_dialog=True``.
            show_dialog: When ``True``, also displays a warning ``QMessageBox``.
        """
        self.validation_label.setText(f"{title}: {message}")
        self.validation_banner.setVisible(True)
        self.statusBar().showMessage(f"Validation error: {message}")
        if show_dialog:
            QMessageBox.warning(self, title, message)

    def clear_validation_error(self) -> None:
        """Hide the shared validation error banner."""
        self.validation_banner.setVisible(False)
        self.validation_label.setText("")


def main(argv: Sequence[str] | None = None) -> int:
    """Launch the PySide6 desktop application.

    Args:
        argv: Optional command-line arguments passed to ``QApplication``.
            Defaults to ``sys.argv``.

    Returns:
        Qt event loop exit status code.
    """
    args = list(sys.argv) if argv is None else list(argv)
    app = QApplication.instance() or QApplication(args)
    window = MainWindow()
    window.show()
    return app.exec()


if __name__ == "__main__":
    raise SystemExit(main())
