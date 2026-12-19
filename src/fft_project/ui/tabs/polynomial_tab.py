"""Tab 2: Fast Polynomial Multiplication Benchmark (Layer 3).

Compares schoolbook O(N^2) polynomial multiplication against our from-scratch
Cooley-Tukey FFT O(N log N) implementation with interactive coefficient
multiplication, timing table, and live scaling curves.
"""

from __future__ import annotations

from collections.abc import Callable

from PySide6.QtCore import Qt
from PySide6.QtGui import QColor, QPainter, QPainterPath, QPen
from PySide6.QtWidgets import (
    QComboBox,
    QGroupBox,
    QHBoxLayout,
    QHeaderView,
    QLabel,
    QLineEdit,
    QPushButton,
    QSplitter,
    QTableWidget,
    QTableWidgetItem,
    QVBoxLayout,
    QWidget,
)

from fft_project.core.polynomial import (
    PolynomialBenchmarkResult,
    benchmark_polynomial_multiplication,
    multiply_polynomials_fft,
    multiply_polynomials_naive,
)
from fft_project.services.validation import ValidationError, validate_float_range


def _parse_polynomial_text(text: str, field_name: str) -> list[float]:
    """Parse comma- or whitespace-separated real coefficients with Layer 2 bounds."""
    cleaned = text.replace(",", " ").strip()
    if not cleaned:
        raise ValidationError(f"{field_name} must contain at least one coefficient.")
    tokens = cleaned.split()
    coeffs: list[float] = []
    for idx, token in enumerate(tokens):
        try:
            raw = float(token)
        except ValueError as exc:
            raise ValidationError(
                f"{field_name} token {idx + 1} ({token!r}) is not a valid number."
            ) from exc
        coeffs.append(
            validate_float_range(raw, f"{field_name}[{idx}]", -1e9, 1e9)
        )
    return coeffs


def _format_polynomial(coeffs: list[float], max_terms: int = 12) -> str:
    """Format polynomial coefficients cleanly for UI summary display."""
    terms: list[str] = []
    for power, coeff in enumerate(coeffs[:max_terms]):
        rounded = round(coeff, 6)
        if abs(rounded) < 1e-9:
            rounded = 0.0
        if power == 0:
            terms.append(f"{rounded:g}")
        elif power == 1:
            terms.append(f"{rounded:g}x")
        else:
            terms.append(f"{rounded:g}x^{power}")
    suffix = " + ..." if len(coeffs) > max_terms else ""
    return " + ".join(terms) + suffix


class TimingCurveWidget(QWidget):
    """QPainter chart comparing Naive O(N^2) vs. FFT O(N log N) runtimes."""

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setMinimumSize(420, 280)
        self._results: list[PolynomialBenchmarkResult] = []

    def set_results(self, results: list[PolynomialBenchmarkResult]) -> None:
        """Update displayed benchmark points and trigger repaint."""
        self._results = list(results)
        self.update()

    def paintEvent(self, event: object) -> None:
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing, True)
        painter.fillRect(self.rect(), QColor("#fcfdff"))

        w = float(self.width())
        h = float(self.height())
        pad_left, pad_right, pad_top, pad_bottom = 58.0, 42.0, 32.0, 36.0
        plot_w = max(10.0, w - pad_left - pad_right)
        plot_h = max(10.0, h - pad_top - pad_bottom)

        # Frame & axes
        painter.setPen(QPen(QColor("#cbd5e1"), 1.0))
        painter.drawRect(int(pad_left), int(pad_top), int(plot_w), int(plot_h))

        painter.setPen(QColor("#1e293b"))
        painter.drawText(
            int(pad_left),
            int(pad_top - 10),
            "Runtime Scaling: Naive O(N^2) vs. Cooley-Tukey FFT O(N log N)",
        )

        # Legend (top-left inside plot where curves are lowest)
        painter.setPen(QPen(QColor("#dc2626"), 2.5))
        painter.drawLine(int(pad_left + 12), int(pad_top + 14), int(pad_left + 36), int(pad_top + 14))
        painter.setPen(QColor("#334155"))
        painter.drawText(int(pad_left + 42), int(pad_top + 18), "Naive O(N^2)")

        painter.setPen(QPen(QColor("#2563eb"), 2.5))
        painter.drawLine(int(pad_left + 130), int(pad_top + 14), int(pad_left + 154), int(pad_top + 14))
        painter.setPen(QColor("#334155"))
        painter.drawText(int(pad_left + 160), int(pad_top + 18), "FFT O(N log N)")

        if not self._results:
            return

        max_ms = max(
            1e-3,
            max(
                max(r.naive_seconds, r.fft_seconds) * 1000.0
                for r in self._results
            ),
        )
        max_n = max(r.size for r in self._results)
        min_n = min(r.size for r in self._results)
        span_n = max(1, max_n - min_n)

        # Y-axis labels
        painter.setPen(QColor("#64748b"))
        painter.drawText(4, int(pad_top + 10), f"{max_ms:.1f} ms")
        painter.drawText(4, int(pad_top + plot_h), "0.0 ms")

        def _xy(size: int, secs: float) -> tuple[float, float]:
            x_px = pad_left + ((size - min_n) / span_n) * plot_w
            y_px = pad_top + plot_h - ((secs * 1000.0) / max_ms) * plot_h
            return x_px, y_px

        def _draw_series(attr: str, color: QColor) -> None:
            pen = QPen(color, 2.4)
            painter.setPen(pen)
            painter.setBrush(Qt.BrushStyle.NoBrush)
            path = QPainterPath()
            pts: list[tuple[float, float]] = []
            for idx, res in enumerate(self._results):
                x_px, y_px = _xy(res.size, getattr(res, attr))
                pts.append((x_px, y_px))
                if idx == 0:
                    path.moveTo(x_px, y_px)
                else:
                    path.lineTo(x_px, y_px)
            painter.drawPath(path)
            painter.setBrush(color)
            for x_px, y_px in pts:
                painter.drawEllipse(int(x_px - 3), int(y_px - 3), 6, 6)

        _draw_series("naive_seconds", QColor("#dc2626"))
        _draw_series("fft_seconds", QColor("#2563eb"))

        # X-axis labels
        painter.setPen(QColor("#475569"))
        for res in self._results:
            x_px, _ = _xy(res.size, 0.0)
            painter.drawText(int(x_px - 14), int(pad_top + plot_h + 18), f"N={res.size}")


class PolynomialTab(QWidget):
    """Tab 2: Interactive polynomial multiplier and O(N^2) vs. O(N log N) benchmark."""

    def __init__(
        self,
        *,
        on_error: Callable[[str], None] | None = None,
        on_status: Callable[[str], None] | None = None,
        parent: QWidget | None = None,
    ) -> None:
        super().__init__(parent)
        self._on_error = on_error
        self._on_status = on_status
        self._benchmark_results: list[PolynomialBenchmarkResult] = []

        root_layout = QVBoxLayout(self)

        # Top card: Interactive polynomial product verification
        poly_group = QGroupBox(
            "Verify Exact Agreement: Naive vs. Cooley-Tukey FFT Multiplication",
            self,
        )
        poly_layout = QVBoxLayout(poly_group)

        input_row = QHBoxLayout()
        input_row.addWidget(QLabel("P(x) coeffs:", poly_group))
        self.poly_a_edit = QLineEdit("1, 2, 3, -1", poly_group)
        input_row.addWidget(self.poly_a_edit, stretch=1)

        input_row.addWidget(QLabel("Q(x) coeffs:", poly_group))
        self.poly_b_edit = QLineEdit("4, -2, 1, 5", poly_group)
        input_row.addWidget(self.poly_b_edit, stretch=1)

        self.multiply_btn = QPushButton("Multiply Polynomials", poly_group)
        self.multiply_btn.clicked.connect(self.run_polynomial_multiply)
        input_row.addWidget(self.multiply_btn)
        poly_layout.addLayout(input_row)

        self.naive_result_label = QLabel("Naive O(N^2): —", poly_group)
        self.fft_result_label = QLabel("FFT O(N log N): —", poly_group)
        self.error_metric_label = QLabel("Max |Naive - FFT|: —", poly_group)
        self.error_metric_label.setStyleSheet("font-weight: 600; color: #1d4ed8;")

        poly_layout.addWidget(self.naive_result_label)
        poly_layout.addWidget(self.fft_result_label)
        poly_layout.addWidget(self.error_metric_label)
        root_layout.addWidget(poly_group)

        # Bottom card: Scaling benchmark curve + table
        bench_group = QGroupBox("Asymptotic Complexity && Timing Benchmark", self)
        bench_layout = QVBoxLayout(bench_group)

        ctrl_row = QHBoxLayout()
        ctrl_row.addWidget(QLabel("Max Coefficient Count (N):", bench_group))
        self.max_n_combo = QComboBox(bench_group)
        self.max_n_combo.addItems(["256", "512", "1024"])
        self.max_n_combo.setCurrentText("256")
        ctrl_row.addWidget(self.max_n_combo)

        self.benchmark_btn = QPushButton("Run Scaling Benchmark", bench_group)
        self.benchmark_btn.clicked.connect(self.run_scaling_benchmark)
        ctrl_row.addWidget(self.benchmark_btn)
        ctrl_row.addStretch()
        bench_layout.addLayout(ctrl_row)

        splitter = QSplitter(Qt.Orientation.Horizontal, bench_group)
        self.curve_widget = TimingCurveWidget(splitter)
        splitter.addWidget(self.curve_widget)

        self.results_table = QTableWidget(0, 4, splitter)
        self.results_table.setHorizontalHeaderLabels(
            ["Size N", "Naive (ms)", "FFT (ms)", "Max Error"]
        )
        self.results_table.horizontalHeader().setSectionResizeMode(
            QHeaderView.ResizeMode.Stretch
        )
        self.results_table.setEditTriggers(QTableWidget.EditTrigger.NoEditTriggers)
        self.results_table.setAlternatingRowColors(True)
        splitter.addWidget(self.results_table)
        splitter.setSizes([640, 380])
        bench_layout.addWidget(splitter, stretch=1)

        root_layout.addWidget(bench_group, stretch=1)

        self.run_polynomial_multiply()
        self.run_scaling_benchmark()

    def _emit_error(self, message: str) -> None:
        if self._on_error is not None:
            self._on_error(message)

    def _emit_status(self, message: str) -> None:
        if self._on_status is not None:
            self._on_status(message)

    def run_polynomial_multiply(self) -> bool:
        """Parse both polynomial inputs and compare Naive vs. FFT products."""
        try:
            poly_a = _parse_polynomial_text(self.poly_a_edit.text(), "P(x)")
            poly_b = _parse_polynomial_text(self.poly_b_edit.text(), "Q(x)")
            naive_res = multiply_polynomials_naive(poly_a, poly_b)
            fft_res = multiply_polynomials_fft(poly_a, poly_b)
        except (ValidationError, TypeError, ValueError) as exc:
            self._emit_error(str(exc))
            return False

        max_err = max(
            abs(a - b) for a, b in zip(naive_res, fft_res, strict=True)
        )
        self.naive_result_label.setText(f"Naive O(N^2): {_format_polynomial(naive_res)}")
        self.fft_result_label.setText(f"FFT O(N log N): {_format_polynomial(fft_res)}")
        self.error_metric_label.setText(
            f"Degree {len(fft_res) - 1} product  |  Max |Naive - FFT| = {max_err:.3e}"
        )
        self._emit_status(
            f"Multiplied polynomials (len {len(poly_a)} * {len(poly_b)}); max error {max_err:.2e}."
        )
        return True

    def run_scaling_benchmark(self) -> list[PolynomialBenchmarkResult]:
        """Run scaling benchmarks from N=32 up to the selected maximum N."""
        max_n = int(self.max_n_combo.currentText())
        sizes: list[int] = []
        n = 32
        while n <= max_n:
            sizes.append(n)
            n *= 2

        results = [benchmark_polynomial_multiplication(size) for size in sizes]
        self._benchmark_results = results
        self.curve_widget.set_results(results)

        self.results_table.setRowCount(len(results))
        for row_idx, res in enumerate(results):
            self.results_table.setItem(row_idx, 0, QTableWidgetItem(str(res.size)))
            self.results_table.setItem(
                row_idx, 1, QTableWidgetItem(f"{res.naive_seconds * 1000.0:.2f}")
            )
            self.results_table.setItem(
                row_idx, 2, QTableWidgetItem(f"{res.fft_seconds * 1000.0:.2f}")
            )
            self.results_table.setItem(
                row_idx, 3, QTableWidgetItem(f"{res.max_abs_error:.2e}")
            )

        self._emit_status(
            f"Completed polynomial scaling benchmark up to N={max_n}."
        )
        return results
