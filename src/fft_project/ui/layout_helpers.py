"""Shared clean layout building blocks for Layer 3 studio tabs."""

from __future__ import annotations

from PySide6.QtCore import Qt
from PySide6.QtWidgets import QFrame, QLabel, QVBoxLayout, QWidget


def create_sidebar(parent: QWidget | None = None, width: int = 300) -> tuple[QFrame, QVBoxLayout]:
    """Create a calm, fixed-width left inspector sidebar panel."""
    sidebar = QFrame(parent)
    sidebar.setObjectName("StudioSidebar")
    sidebar.setFixedWidth(width)
    layout = QVBoxLayout(sidebar)
    layout.setContentsMargins(16, 16, 16, 16)
    layout.setSpacing(10)
    return sidebar, layout


def create_section_label(text: str, parent: QWidget | None = None) -> QLabel:
    """Create an uppercase muted section heading inside a sidebar."""
    label = QLabel(text.upper(), parent)
    label.setObjectName("SectionHeader")
    return label


def create_divider(parent: QWidget | None = None) -> QFrame:
    """Create a subtle horizontal rule separating sidebar sections."""
    line = QFrame(parent)
    line.setObjectName("SidebarDivider")
    line.setFrameShape(QFrame.Shape.HLine)
    line.setFixedHeight(1)
    return line


def create_metric_banner(text: str, parent: QWidget | None = None) -> QLabel:
    """Create a clean, pill-like metric summary banner for a tab workspace."""
    label = QLabel(text, parent)
    label.setObjectName("MetricBanner")
    label.setWordWrap(True)
    label.setAlignment(Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter)
    return label
