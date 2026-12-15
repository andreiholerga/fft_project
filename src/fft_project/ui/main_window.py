"""Main application window and GUI entry point (Layer 3)."""

from __future__ import annotations

from collections.abc import Sequence
import sys

from PySide6.QtCore import Qt
from PySide6.QtWidgets import QApplication, QLabel, QMainWindow, QVBoxLayout, QWidget

from fft_project.services.app_metadata import AppMetadata, get_app_metadata


class MainWindow(QMainWindow):
    """Minimal top-level desktop window shell for the FFT Signal Studio."""

    def __init__(self, metadata: AppMetadata | None = None) -> None:
        """Initialize the main window using Layer 2 application metadata.

        Args:
            metadata: Optional metadata override. Defaults to
                :func:`fft_project.services.app_metadata.get_app_metadata`.
        """
        super().__init__()
        self._metadata = metadata if metadata is not None else get_app_metadata()
        self.setWindowTitle(f"{self._metadata.name} v{self._metadata.version}")
        self.setMinimumSize(960, 640)

        container = QWidget(self)
        layout = QVBoxLayout(container)

        heading = QLabel(self._metadata.name, container)
        heading.setAlignment(Qt.AlignmentFlag.AlignCenter)
        heading.setStyleSheet("font-size: 20px; font-weight: 600;")

        subtitle = QLabel(
            f"Version {self._metadata.version} — Core & signal workspace shell",
            container,
        )
        subtitle.setAlignment(Qt.AlignmentFlag.AlignCenter)
        subtitle.setStyleSheet("font-size: 13px; color: #555;")

        layout.addStretch()
        layout.addWidget(heading)
        layout.addWidget(subtitle)
        layout.addStretch()

        self.setCentralWidget(container)


def main(argv: Sequence[str] | None = None) -> int:
    """Launch the PySide6 desktop application.

    Args:
        argv: Optional command-line arguments passed to ``QApplication``.
            Defaults to ``sys.argv``.

    Returns:
        Qt event loop exit status code.
    """
    args = list(sys.argv) if argv is None else list(argv)
    app = QApplication(args)
    window = MainWindow()
    window.show()
    return app.exec()


if __name__ == "__main__":
    raise SystemExit(main())
