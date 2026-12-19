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
from PySide6.QtGui import QColor, QPalette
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
from fft_project.ui.tabs.convolution_tab import ConvolutionTab
from fft_project.ui.tabs.denoiser_tab import DenoiserTab
from fft_project.ui.tabs.epicycle_tab import EpicycleTab
from fft_project.ui.tabs.polynomial_tab import PolynomialTab

_STUDIO_STYLESHEET = """
QMainWindow {
    background-color: #f8fafc;
}
QWidget {
    color: #1e293b;
    font-size: 13px;
}
QFrame#StudioHeader {
    background-color: #ffffff;
    border-bottom: 1px solid #e2e8f0;
}
QFrame#StudioSidebar {
    background-color: #f8fafc;
    border-right: 1px solid #e2e8f0;
}
QFrame#SidebarDivider {
    background-color: #e2e8f0;
    border: none;
}
QLabel#SectionHeader {
    color: #64748b;
    font-size: 11px;
    font-weight: 700;
    letter-spacing: 0.6px;
    padding-top: 4px;
}
QLabel#MetricBanner {
    background-color: #eff6ff;
    color: #1e40af;
    border: 1px solid #dbeafe;
    border-radius: 6px;
    padding: 8px 12px;
    font-weight: 600;
}
QTabWidget#MainStudioTabs::pane {
    border: none;
    border-top: 1px solid #e2e8f0;
    background-color: #ffffff;
}
QTabWidget#MainStudioTabs > QTabBar::tab {
    background-color: transparent;
    color: #64748b;
    border: none;
    border-bottom: 2px solid transparent;
    padding: 10px 16px;
    margin-right: 2px;
    font-weight: 500;
}
QTabWidget#MainStudioTabs > QTabBar::tab:hover {
    color: #0f172a;
    background-color: #f1f5f9;
}
QTabWidget#MainStudioTabs > QTabBar::tab:selected {
    color: #2563eb;
    border-bottom: 2px solid #2563eb;
    font-weight: 600;
}
QTabWidget#SubViewTabs::pane {
    border: 1px solid #e2e8f0;
    border-radius: 8px;
    background-color: #ffffff;
}
QTabWidget#SubViewTabs > QTabBar::tab {
    background-color: #f1f5f9;
    color: #475569;
    border: 1px solid #e2e8f0;
    border-bottom: none;
    border-top-left-radius: 6px;
    border-top-right-radius: 6px;
    padding: 6px 14px;
    margin-right: 4px;
    font-weight: 500;
}
QTabWidget#SubViewTabs > QTabBar::tab:selected {
    background-color: #ffffff;
    color: #1d4ed8;
    font-weight: 600;
}
QPushButton {
    background-color: #2563eb;
    color: #ffffff;
    border: 1px solid #2563eb;
    border-radius: 6px;
    padding: 6px 12px;
    font-weight: 500;
}
QPushButton:hover {
    background-color: #1d4ed8;
    border-color: #1d4ed8;
}
QPushButton:disabled {
    background-color: #94a3b8;
    border-color: #94a3b8;
}
QPushButton[secondary="true"] {
    background-color: #ffffff;
    color: #334155;
    border: 1px solid #cbd5e1;
}
QPushButton[secondary="true"]:hover {
    background-color: #f1f5f9;
    border-color: #94a3b8;
}
QLineEdit, QPlainTextEdit, QTextEdit, QSpinBox, QDoubleSpinBox {
    background-color: #ffffff;
    color: #0f172a;
    border: 1px solid #cbd5e1;
    border-radius: 6px;
    padding: 5px 8px;
    selection-background-color: #2563eb;
    selection-color: #ffffff;
}
QLineEdit:focus, QPlainTextEdit:focus, QTextEdit:focus, QSpinBox:focus, QDoubleSpinBox:focus {
    border: 1px solid #2563eb;
}
QComboBox {
    background-color: #ffffff;
    color: #0f172a;
    border: 1px solid #cbd5e1;
    border-radius: 6px;
    padding: 5px 10px;
}
QComboBox:hover {
    border-color: #94a3b8;
}
QComboBox QAbstractItemView {
    background-color: #ffffff;
    color: #0f172a;
    border: 1px solid #cbd5e1;
    selection-background-color: #dbeafe;
    selection-color: #1e3a8a;
}
QTableWidget, QTableView {
    background-color: #ffffff;
    alternate-background-color: #f8fafc;
    color: #0f172a;
    gridline-color: #e2e8f0;
    border: 1px solid #e2e8f0;
    border-radius: 6px;
    selection-background-color: #dbeafe;
    selection-color: #1e3a8a;
}
QTableWidget::item, QTableView::item {
    color: #0f172a;
    padding: 4px 8px;
}
QHeaderView::section {
    background-color: #f8fafc;
    color: #475569;
    border: none;
    border-right: 1px solid #e2e8f0;
    border-bottom: 1px solid #e2e8f0;
    padding: 6px 8px;
    font-weight: 600;
}
QTableCornerButton::section {
    background-color: #f8fafc;
    border: none;
    border-right: 1px solid #e2e8f0;
    border-bottom: 1px solid #e2e8f0;
}
QCheckBox {
    color: #334155;
    spacing: 6px;
}
QSlider::groove:horizontal {
    height: 5px;
    background: #e2e8f0;
    border-radius: 3px;
}
QSlider::sub-page:horizontal {
    background: #2563eb;
    border-radius: 3px;
}
QSlider::handle:horizontal {
    background: #ffffff;
    border: 1px solid #94a3b8;
    width: 14px;
    height: 14px;
    margin: -5px 0;
    border-radius: 7px;
}
QScrollBar:vertical {
    background: #f1f5f9;
    width: 9px;
    border-radius: 4px;
}
QScrollBar::handle:vertical {
    background: #cbd5e1;
    min-height: 24px;
    border-radius: 4px;
}
QFrame#ValidationBanner {
    background-color: #fef2f2;
    border-bottom: 1px solid #fecaca;
    padding: 4px 12px;
}
QLabel#ValidationBannerText {
    color: #991b1b;
    font-weight: 500;
}
QStatusBar {
    background-color: #f8fafc;
    border-top: 1px solid #e2e8f0;
    color: #64748b;
    font-size: 12px;
}
"""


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
        self._apply_light_palette()
        self.setStyleSheet(_STUDIO_STYLESHEET)

        central = QWidget(self)
        root_layout = QVBoxLayout(central)
        root_layout.setContentsMargins(0, 0, 0, 0)
        root_layout.setSpacing(0)

        # Compact studio header bar
        header = QFrame(central)
        header.setObjectName("StudioHeader")
        header_row = QHBoxLayout(header)
        header_row.setContentsMargins(18, 10, 18, 10)
        title_label = QLabel(self._metadata.name, header)
        title_label.setStyleSheet("font-size: 16px; font-weight: 700; color: #0f172a;")
        version_label = QLabel(f"v{self._metadata.version}  ·  From-Scratch FFT", header)
        version_label.setStyleSheet(
            "font-size: 12px; color: #64748b; background: #f1f5f9; "
            "border-radius: 10px; padding: 3px 10px;"
        )
        header_row.addWidget(title_label)
        header_row.addStretch()
        header_row.addWidget(version_label)
        root_layout.addWidget(header)

        # Shared non-crashing inline validation error banner
        self.validation_banner = QFrame(central)
        self.validation_banner.setObjectName("ValidationBanner")
        banner_layout = QHBoxLayout(self.validation_banner)
        banner_layout.setContentsMargins(16, 6, 16, 6)

        self.validation_label = QLabel("", self.validation_banner)
        self.validation_label.setObjectName("ValidationBannerText")
        self.validation_label.setWordWrap(True)

        dismiss_btn = QPushButton("Dismiss", self.validation_banner)
        dismiss_btn.setProperty("secondary", True)
        dismiss_btn.setFixedWidth(78)
        dismiss_btn.clicked.connect(self.clear_validation_error)

        banner_layout.addWidget(self.validation_label, stretch=1)
        banner_layout.addWidget(dismiss_btn)
        self.validation_banner.setVisible(False)
        root_layout.addWidget(self.validation_banner)

        # Clean underline-style tabbed workspace
        self.tab_widget = QTabWidget(central)
        self.tab_widget.setObjectName("MainStudioTabs")
        self.tab_widget.setDocumentMode(True)
        root_layout.addWidget(self.tab_widget, stretch=1)

        self._init_default_tabs()
        self.setCentralWidget(central)

        status_bar = QStatusBar(self)
        self.setStatusBar(status_bar)
        self.report_status("Ready — select a workspace tab to begin.")

    def _apply_light_palette(self) -> None:
        """Apply Fusion style and explicit light palette so controls stay readable in OS Dark Mode."""
        app = QApplication.instance()
        if isinstance(app, QApplication):
            app.setStyle("Fusion")
        palette = QPalette()
        palette.setColor(QPalette.ColorRole.Window, QColor("#f8fafc"))
        palette.setColor(QPalette.ColorRole.WindowText, QColor("#1e293b"))
        palette.setColor(QPalette.ColorRole.Base, QColor("#ffffff"))
        palette.setColor(QPalette.ColorRole.AlternateBase, QColor("#f8fafc"))
        palette.setColor(QPalette.ColorRole.Text, QColor("#0f172a"))
        palette.setColor(QPalette.ColorRole.Button, QColor("#ffffff"))
        palette.setColor(QPalette.ColorRole.ButtonText, QColor("#0f172a"))
        palette.setColor(QPalette.ColorRole.Highlight, QColor("#2563eb"))
        palette.setColor(QPalette.ColorRole.HighlightedText, QColor("#ffffff"))
        if isinstance(app, QApplication):
            app.setPalette(palette)
        self.setPalette(palette)

    def _init_default_tabs(self) -> None:
        """Populate the 6 studio tab slots."""
        self.epicycle_tab = EpicycleTab(
            on_error=self.report_validation_error,
            on_status=self.report_status,
            parent=self,
        )
        self.tab_widget.addTab(self.epicycle_tab, "Epicycles && Heat")

        self.polynomial_tab = PolynomialTab(
            on_error=self.report_validation_error,
            on_status=self.report_status,
            parent=self,
        )
        self.tab_widget.addTab(self.polynomial_tab, "Polynomial FFT")

        self.denoiser_tab = DenoiserTab(
            on_error=self.report_validation_error,
            on_status=self.report_status,
            parent=self,
        )
        self.tab_widget.addTab(self.denoiser_tab, "Audio Denoiser")

        self.cocktail_tab = CocktailTab(
            on_error=self.report_validation_error,
            on_status=self.report_status,
            parent=self,
        )
        self.tab_widget.addTab(self.cocktail_tab, "Cocktail Party")

        self.compression_tab = CompressionTab(
            on_error=self.report_validation_error,
            on_status=self.report_status,
            parent=self,
        )
        self.tab_widget.addTab(self.compression_tab, "Image Compression")

        self.convolution_tab = ConvolutionTab(
            on_error=self.report_validation_error,
            on_status=self.report_status,
            parent=self,
        )
        self.tab_widget.addTab(self.convolution_tab, "2D Convolution")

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
