"""Tab 1: Fourier Epicycles & 1D Heat Equation Visualizer (Layer 3).

Provides:
- Interactive freehand contour drawing canvas
- Black-on-white image loader (PNG/JPG/BMP) via Layer 2 contour extraction
- Harmonic count slider (n = 1 .. 300) and quick presets (n = 10, 50, 250)
- Live animated rotating epicycle vectors ``c_n * exp(2 * pi * i * n * t)``
- Interactive 1D Fourier Heat Equation diffusion & mode-decay visualizer
"""

from __future__ import annotations

from collections.abc import Callable
import math

from PySide6.QtCore import QPointF, Qt, QTimer
from PySide6.QtGui import QColor, QImage, QMouseEvent, QPainter, QPainterPath, QPen
from PySide6.QtWidgets import (
    QCheckBox,
    QComboBox,
    QFileDialog,
    QFrame,
    QHBoxLayout,
    QLabel,
    QPushButton,
    QSlider,
    QSpinBox,
    QTabWidget,
    QVBoxLayout,
    QWidget,
)

from fft_project.core.complex_number import ComplexNumber
from fft_project.services.epicycle_service import (
    EpicycleFrame,
    EpicycleTerm,
    HeatEquationState,
    compute_epicycles,
    default_heat_profile,
    evaluate_epicycle_frame,
    extract_epicycles_from_image,
    sample_contour_preset,
    solve_heat_equation_1d,
    trace_epicycle_path,
)
from fft_project.services.validation import (
    ValidationError,
    validate_harmonic_count,
)
from fft_project.ui.layout_helpers import (
    create_divider,
    create_section_label,
    create_sidebar,
)


class EpicycleCanvasWidget(QWidget):
    """Custom QPainter canvas for freehand drawing and epicycle animation."""

    def __init__(
        self,
        *,
        on_stroke_finished: Callable[[list[tuple[float, float]]], None],
        on_error: Callable[[str], None],
        parent: QWidget | None = None,
    ) -> None:
        super().__init__(parent)
        self._on_stroke_finished = on_stroke_finished
        self._on_error = on_error
        self.setMinimumSize(520, 440)
        self.setMouseTracking(False)

        self._all_terms: list[EpicycleTerm] = []
        self._active_terms: list[EpicycleTerm] = []
        self._reference_points: list[ComplexNumber] = []
        self._traced_path: list[ComplexNumber] = []
        self._current_frame: EpicycleFrame | None = None

        self._t: float = 0.0
        self._show_circles: bool = True
        self._show_reference: bool = True
        self._scale_radius: float = 1.2

        self._drawing: bool = False
        self._raw_stroke: list[tuple[float, float]] = []

    def set_epicycles(
        self,
        all_terms: list[EpicycleTerm],
        harmonic_count: int,
        *,
        reference_contour: list[ComplexNumber] | None = None,
    ) -> None:
        """Load epicycle terms and reset animation state."""
        self._all_terms = list(all_terms)
        self.set_harmonic_count(harmonic_count)
        if reference_contour:
            self._reference_points = list(reference_contour)
        elif self._all_terms:
            self._reference_points = trace_epicycle_path(self._all_terms, num_steps=192)
        else:
            self._reference_points = []
        self._recompute_scale()
        self.reset_trace()

    def set_harmonic_count(self, count: int) -> None:
        """Update the number of active rotating vectors without resetting terms."""
        if not self._all_terms:
            self._active_terms = []
            self._current_frame = None
            self.update()
            return
        clamped = max(1, min(count, len(self._all_terms)))
        self._active_terms = self._all_terms[:clamped]
        self._traced_path = []
        self._current_frame = evaluate_epicycle_frame(self._active_terms, self._t)
        self.update()

    def set_display_options(self, *, show_circles: bool, show_reference: bool) -> None:
        """Toggle visibility of epicycle circles and faint reference contour."""
        self._show_circles = show_circles
        self._show_reference = show_reference
        self.update()

    def reset_trace(self) -> None:
        """Restart the epicycle trace from ``t = 0``."""
        self._t = 0.0
        self._traced_path = []
        if self._active_terms:
            self._current_frame = evaluate_epicycle_frame(self._active_terms, 0.0)
            self._traced_path.append(self._current_frame.tip)
        else:
            self._current_frame = None
        self.update()

    def step_animation(self, dt: float = 0.005) -> None:
        """Advance the rotating vectors by ``dt`` along ``[0, 1)``."""
        if not self._active_terms:
            return
        next_t = self._t + dt
        if next_t >= 1.0:
            next_t %= 1.0
            self._traced_path = []
        self._t = next_t
        self._current_frame = evaluate_epicycle_frame(self._active_terms, self._t)
        self._traced_path.append(self._current_frame.tip)
        self.update()

    def _recompute_scale(self) -> None:
        """Compute bounding radius of current geometry for centered auto-fitting."""
        pts = self._reference_points
        if not pts:
            self._scale_radius = 1.2
            return
        max_coord = max(max(abs(pt.real), abs(pt.imag)) for pt in pts)
        self._scale_radius = max(1e-3, max_coord * 1.25)

    def _to_screen(self, pt: ComplexNumber) -> QPointF:
        """Map complex plane coordinates into pixel coordinates on this widget."""
        half_w = self.width() / 2.0
        half_h = self.height() / 2.0
        pixels_per_unit = min(half_w, half_h) / self._scale_radius
        return QPointF(
            half_w + pt.real * pixels_per_unit,
            half_h + pt.imag * pixels_per_unit,
        )

    def _pixels_per_unit(self) -> float:
        return min(self.width(), self.height()) / (2.0 * self._scale_radius)

    def mousePressEvent(self, event: QMouseEvent) -> None:
        if event.button() == Qt.MouseButton.LeftButton:
            self._drawing = True
            pos = event.position()
            self._raw_stroke = [(pos.x(), pos.y())]
            self.update()
            event.accept()
            return
        super().mousePressEvent(event)

    def mouseMoveEvent(self, event: QMouseEvent) -> None:
        if self._drawing:
            pos = event.position()
            lx, ly = self._raw_stroke[-1]
            if math.hypot(pos.x() - lx, pos.y() - ly) >= 2.0:
                self._raw_stroke.append((pos.x(), pos.y()))
                self.update()
            event.accept()
            return
        super().mouseMoveEvent(event)

    def mouseReleaseEvent(self, event: QMouseEvent) -> None:
        if event.button() == Qt.MouseButton.LeftButton and self._drawing:
            self._drawing = False
            stroke = list(self._raw_stroke)
            self._raw_stroke = []
            if len(stroke) < 2:
                self._on_error(
                    "Freehand contour needs at least 2 points — drag across the canvas."
                )
                self.update()
                return
            self._on_stroke_finished(stroke)
            event.accept()
            return
        super().mouseReleaseEvent(event)

    def paintEvent(self, event: object) -> None:
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing, True)
        painter.fillRect(self.rect(), QColor("#ffffff"))

        w = self.width()
        h = self.height()
        cx, cy = w / 2.0, h / 2.0

        # Subtle background axes
        axis_pen = QPen(QColor("#f1f5f9"), 1.0)
        painter.setPen(axis_pen)
        painter.drawLine(QPointF(0.0, cy), QPointF(float(w), cy))
        painter.drawLine(QPointF(cx, 0.0), QPointF(cx, float(h)))

        # Active mouse stroke preview while drawing
        if self._drawing and len(self._raw_stroke) >= 2:
            draw_pen = QPen(QColor("#0ea5e9"), 2.5)
            painter.setPen(draw_pen)
            painter.setBrush(Qt.BrushStyle.NoBrush)
            path = QPainterPath()
            path.moveTo(self._raw_stroke[0][0], self._raw_stroke[0][1])
            for x_pos, y_pos in self._raw_stroke[1:]:
                path.lineTo(x_pos, y_pos)
            painter.drawPath(path)
            return

        # Faint reference contour
        if self._show_reference and len(self._reference_points) >= 2:
            ref_pen = QPen(QColor("#cbd5e1"), 1.2, Qt.PenStyle.DashLine)
            painter.setPen(ref_pen)
            painter.setBrush(Qt.BrushStyle.NoBrush)
            ref_path = QPainterPath()
            first = self._to_screen(self._reference_points[0])
            ref_path.moveTo(first)
            for pt in self._reference_points[1:]:
                ref_path.lineTo(self._to_screen(pt))
            ref_path.closeSubpath()
            painter.drawPath(ref_path)

        # Rotating epicycle circles & vectors
        ppu = self._pixels_per_unit()
        if self._current_frame is not None:
            circle_pen = QPen(QColor(147, 197, 253, 140), 1.0)
            vector_pen = QPen(QColor(37, 99, 235, 200), 1.5)
            painter.setBrush(Qt.BrushStyle.NoBrush)
            for term, (start_c, end_c) in zip(
                self._active_terms, self._current_frame.vectors, strict=True
            ):
                p_start = self._to_screen(start_c)
                p_end = self._to_screen(end_c)
                radius_px = term.amplitude * ppu
                if self._show_circles and radius_px >= 1.0:
                    painter.setPen(circle_pen)
                    painter.drawEllipse(p_start, radius_px, radius_px)
                painter.setPen(vector_pen)
                painter.drawLine(p_start, p_end)

        # Traced Fourier curve
        if len(self._traced_path) >= 2:
            trace_pen = QPen(QColor("#dc2626"), 2.3)
            painter.setPen(trace_pen)
            painter.setBrush(Qt.BrushStyle.NoBrush)
            trace_path = QPainterPath()
            trace_path.moveTo(self._to_screen(self._traced_path[0]))
            for pt in self._traced_path[1:]:
                trace_path.lineTo(self._to_screen(pt))
            painter.drawPath(trace_path)

        if self._current_frame is not None:
            tip_px = self._to_screen(self._current_frame.tip)
            painter.setPen(Qt.PenStyle.NoPen)
            painter.setBrush(QColor("#ef4444"))
            painter.drawEllipse(tip_px, 4.0, 4.0)


class HeatEquationCanvasWidget(QWidget):
    """Visualizer for 1D Heat Equation temperature diffusion and mode decay."""

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setMinimumSize(400, 320)
        self._initial: list[float] = []
        self._current: list[float] = []
        self._modes: list[float] = []
        self._time: float = 0.0

    def set_state(self, state: HeatEquationState, *, initial: list[float]) -> None:
        """Update displayed snapshot and Fourier mode amplitudes."""
        self._initial = list(initial)
        self._current = list(state.snapshots[-1])
        self._modes = list(state.mode_amplitudes[-1][:16])
        self._time = state.times[-1]
        self.update()

    def paintEvent(self, event: object) -> None:
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing, True)
        painter.fillRect(self.rect(), QColor("#ffffff"))

        w = float(self.width())
        h = float(self.height())
        pad = 20.0
        split_y = h * 0.54

        # Top plot: spatial u(x, t) vs dashed u(x, 0)
        painter.setPen(QPen(QColor("#e2e8f0"), 1.0))
        painter.drawRoundedRect(
            int(pad), int(pad), int(w - 2 * pad), int(split_y - pad - 8), 6, 6
        )
        painter.setPen(QColor("#1e293b"))
        painter.drawText(
            int(pad + 12),
            int(pad + 20),
            f"1D Heat Profile u(x, t={self._time:.3f})   —   Dashed: Initial u(x, 0)   |   Orange: Diffused u(x, t)",
        )

        if len(self._current) >= 2:
            plot_w = max(1.0, w - 2 * pad - 24)
            plot_h = max(1.0, split_y - pad - 44)
            base_y = split_y - 16
            left_x = pad + 12

            def _plot_curve(vals: list[float], pen: QPen) -> None:
                painter.setPen(pen)
                painter.setBrush(Qt.BrushStyle.NoBrush)
                path = QPainterPath()
                n_vals = len(vals)
                for idx, val in enumerate(vals):
                    x_px = left_x + (idx / max(1, n_vals - 1)) * plot_w
                    y_px = base_y - max(-0.08, min(1.08, val)) * plot_h
                    if idx == 0:
                        path.moveTo(x_px, y_px)
                    else:
                        path.lineTo(x_px, y_px)
                painter.drawPath(path)

            if self._initial:
                _plot_curve(
                    self._initial, QPen(QColor("#94a3b8"), 1.5, Qt.PenStyle.DashLine)
                )
            _plot_curve(self._current, QPen(QColor("#ea580c"), 2.4))

        # Bottom plot: decaying spatial Fourier mode amplitudes |u_hat_k(t)|
        bar_top = split_y + 8
        bar_h = max(1.0, h - bar_top - pad)
        painter.setPen(QPen(QColor("#e2e8f0"), 1.0))
        painter.setBrush(Qt.BrushStyle.NoBrush)
        painter.drawRoundedRect(
            int(pad), int(bar_top), int(w - 2 * pad), int(bar_h), 6, 6
        )
        painter.setPen(QColor("#1e293b"))
        painter.drawText(
            int(pad + 12),
            int(bar_top + 20),
            "Decaying Fourier Mode Amplitudes |u_hat_k(t)|   (exp(-4*pi^2*k^2*alpha*t))",
        )

        if self._modes:
            max_mode = max(1e-6, max(self._modes))
            n_bars = len(self._modes)
            inner_w = max(1.0, w - 2 * pad - 24)
            slot_w = inner_w / n_bars
            avail_h = max(1.0, bar_h - 40)
            bottom_y = h - pad - 10
            painter.setPen(Qt.PenStyle.NoPen)
            painter.setBrush(QColor("#3b82f6"))
            for idx, amp in enumerate(self._modes):
                rect_h = (amp / max_mode) * avail_h
                x_px = pad + 12 + idx * slot_w + 3
                painter.drawRoundedRect(
                    int(x_px),
                    int(bottom_y - rect_h),
                    max(4, int(slot_w - 6)),
                    max(2, int(rect_h)),
                    2,
                    2,
                )


class EpicycleTab(QWidget):
    """Tab 1 combining Fourier Epicycle Contour Drawing and 1D Heat Equation."""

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
        self._last_contour: list[ComplexNumber] = []
        self._all_terms: list[EpicycleTerm] = []

        root_layout = QHBoxLayout(self)
        root_layout.setContentsMargins(0, 0, 0, 0)
        root_layout.setSpacing(0)

        # Left inspector sidebar
        sidebar, side_layout = create_sidebar(self, width=290)

        side_layout.addWidget(create_section_label("Contour Source", sidebar))
        self.preset_combo = QComboBox(sidebar)
        self.preset_combo.addItems(["Star", "Heart", "Square"])
        self.preset_combo.currentTextChanged.connect(self.load_preset)
        side_layout.addWidget(self.preset_combo)

        self.load_image_btn = QPushButton("Load B/W Image...", sidebar)
        self.load_image_btn.setProperty("secondary", True)
        self.load_image_btn.clicked.connect(self._browse_image_file)
        side_layout.addWidget(self.load_image_btn)

        thresh_hdr = QHBoxLayout()
        thresh_hdr.addWidget(QLabel("Image Threshold", sidebar))
        thresh_hdr.addStretch()
        self.threshold_label = QLabel("128", sidebar)
        self.threshold_label.setStyleSheet("color: #64748b; font-weight: 600;")
        thresh_hdr.addWidget(self.threshold_label)
        side_layout.addLayout(thresh_hdr)

        self.threshold_slider = QSlider(Qt.Orientation.Horizontal, sidebar)
        self.threshold_slider.setRange(10, 245)
        self.threshold_slider.setValue(128)
        self.threshold_slider.valueChanged.connect(
            lambda val: self.threshold_label.setText(str(val))
        )
        side_layout.addWidget(self.threshold_slider)

        side_layout.addWidget(create_divider(sidebar))
        side_layout.addWidget(create_section_label("Fourier Harmonics", sidebar))

        harm_hdr = QHBoxLayout()
        harm_hdr.addWidget(QLabel("Active vectors (n)", sidebar))
        harm_hdr.addStretch()
        self.harmonic_spin = QSpinBox(sidebar)
        self.harmonic_spin.setRange(1, 300)
        self.harmonic_spin.setValue(50)
        self.harmonic_spin.setFixedWidth(74)
        harm_hdr.addWidget(self.harmonic_spin)
        side_layout.addLayout(harm_hdr)

        self.harmonic_slider = QSlider(Qt.Orientation.Horizontal, sidebar)
        self.harmonic_slider.setRange(1, 300)
        self.harmonic_slider.setValue(50)
        self.harmonic_slider.valueChanged.connect(self._on_harmonic_changed)
        self.harmonic_spin.valueChanged.connect(self._on_harmonic_spin_changed)
        side_layout.addWidget(self.harmonic_slider)

        quick_row = QHBoxLayout()
        quick_row.setSpacing(6)
        for quick_n in (10, 50, 250):
            q_btn = QPushButton(f"n = {quick_n}", sidebar)
            q_btn.setProperty("secondary", True)
            q_btn.clicked.connect(
                lambda _checked=False, target=quick_n: self.set_harmonic_count(target)
            )
            quick_row.addWidget(q_btn)
        side_layout.addLayout(quick_row)

        side_layout.addWidget(create_divider(sidebar))
        side_layout.addWidget(create_section_label("Animation & Display", sidebar))

        play_row = QHBoxLayout()
        play_row.setSpacing(8)
        self.play_btn = QPushButton("Pause", sidebar)
        self.play_btn.clicked.connect(self.toggle_animation)
        play_row.addWidget(self.play_btn, stretch=1)

        reset_btn = QPushButton("Reset", sidebar)
        reset_btn.setProperty("secondary", True)
        reset_btn.clicked.connect(self._reset_canvas_trace)
        play_row.addWidget(reset_btn)
        side_layout.addLayout(play_row)

        speed_row = QHBoxLayout()
        speed_row.addWidget(QLabel("Speed", sidebar))
        self.speed_slider = QSlider(Qt.Orientation.Horizontal, sidebar)
        self.speed_slider.setRange(1, 20)
        self.speed_slider.setValue(5)
        speed_row.addWidget(self.speed_slider, stretch=1)
        side_layout.addLayout(speed_row)

        self.circles_check = QCheckBox("Show rotating circles", sidebar)
        self.circles_check.setChecked(True)
        self.circles_check.toggled.connect(self._sync_display_options)
        side_layout.addWidget(self.circles_check)

        self.ref_check = QCheckBox("Show target contour", sidebar)
        self.ref_check.setChecked(True)
        self.ref_check.toggled.connect(self._sync_display_options)
        side_layout.addWidget(self.ref_check)

        side_layout.addStretch()
        root_layout.addWidget(sidebar)

        # Right clean workspace stage with focused sub-views
        stage = QWidget(self)
        stage_layout = QVBoxLayout(stage)
        stage_layout.setContentsMargins(16, 14, 16, 14)
        stage_layout.setSpacing(10)

        self.sub_tabs = QTabWidget(stage)
        self.sub_tabs.setObjectName("SubViewTabs")

        # Sub-view 1: Fourier Epicycles Canvas
        epi_page = QWidget(self.sub_tabs)
        epi_layout = QVBoxLayout(epi_page)
        epi_layout.setContentsMargins(10, 10, 10, 10)
        epi_layout.setSpacing(8)

        self.canvas = EpicycleCanvasWidget(
            on_stroke_finished=self.load_freehand_points,
            on_error=self._emit_error,
            parent=epi_page,
        )
        epi_layout.addWidget(self.canvas, stretch=1)

        hint_label = QLabel(
            "Tip: Click and drag anywhere on the canvas to draw your own closed contour.",
            epi_page,
        )
        hint_label.setStyleSheet("color: #64748b; font-size: 12px;")
        hint_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        epi_layout.addWidget(hint_label)
        self.sub_tabs.addTab(epi_page, "Fourier Epicycles")

        # Sub-view 2: 1D Heat Equation PDE Motivation
        heat_page = QWidget(self.sub_tabs)
        heat_layout = QVBoxLayout(heat_page)
        heat_layout.setContentsMargins(12, 12, 12, 12)
        heat_layout.setSpacing(10)

        self.heat_canvas = HeatEquationCanvasWidget(heat_page)
        heat_layout.addWidget(self.heat_canvas, stretch=1)

        heat_ctrl = QFrame(heat_page)
        heat_ctrl.setObjectName("HeatControlBar")
        heat_ctrl.setStyleSheet(
            "QFrame#HeatControlBar { background: #f8fafc; border: 1px solid #e2e8f0; border-radius: 6px; }"
        )
        hc_row = QHBoxLayout(heat_ctrl)
        hc_row.setContentsMargins(14, 10, 14, 10)
        hc_row.setSpacing(14)

        hc_row.addWidget(QLabel("Diffusion Time t:", heat_ctrl))
        self.heat_time_slider = QSlider(Qt.Orientation.Horizontal, heat_ctrl)
        self.heat_time_slider.setRange(0, 200)
        self.heat_time_slider.setValue(10)
        self.heat_time_label = QLabel("0.010", heat_ctrl)
        self.heat_time_label.setFixedWidth(42)
        self.heat_time_slider.valueChanged.connect(lambda _v: self._update_heat_demo())
        hc_row.addWidget(self.heat_time_slider, stretch=1)
        hc_row.addWidget(self.heat_time_label)

        hc_row.addWidget(QLabel("Diffusivity alpha:", heat_ctrl))
        self.heat_alpha_slider = QSlider(Qt.Orientation.Horizontal, heat_ctrl)
        self.heat_alpha_slider.setRange(1, 50)
        self.heat_alpha_slider.setValue(15)
        self.heat_alpha_label = QLabel("0.015", heat_ctrl)
        self.heat_alpha_label.setFixedWidth(42)
        self.heat_alpha_slider.valueChanged.connect(lambda _v: self._update_heat_demo())
        hc_row.addWidget(self.heat_alpha_slider, stretch=1)
        hc_row.addWidget(self.heat_alpha_label)
        heat_layout.addWidget(heat_ctrl)

        self.sub_tabs.addTab(heat_page, "1D Heat Equation")
        stage_layout.addWidget(self.sub_tabs, stretch=1)
        root_layout.addWidget(stage, stretch=1)

        self._heat_profile = default_heat_profile(64)
        self._update_heat_demo()

        self._timer = QTimer(self)
        self._timer.setInterval(20)
        self._timer.timeout.connect(self._on_timer_tick)
        self._timer.start()

        self.load_preset("Star")

    def _reset_canvas_trace(self) -> None:
        self.canvas.reset_trace()

    def _emit_error(self, message: str) -> None:
        if self._on_error is not None:
            self._on_error(message)

    def _emit_status(self, message: str) -> None:
        if self._on_status is not None:
            self._on_status(message)

    def _on_timer_tick(self) -> None:
        dt = self.speed_slider.value() * 0.001
        self.canvas.step_animation(dt)

    def toggle_animation(self) -> None:
        """Pause or resume rotating-vector animation."""
        if self._timer.isActive():
            self._timer.stop()
            self.play_btn.setText("Play")
        else:
            self._timer.start()
            self.play_btn.setText("Pause")

    def _sync_display_options(self) -> None:
        self.canvas.set_display_options(
            show_circles=self.circles_check.isChecked(),
            show_reference=self.ref_check.isChecked(),
        )

    def set_harmonic_count(self, count: int) -> None:
        """Validate and set the active harmonic count ``n in [1, 300]``."""
        try:
            validated = validate_harmonic_count(count, max_harmonics=300)
        except (ValidationError, TypeError) as exc:
            self._emit_error(str(exc))
            return
        self.harmonic_slider.blockSignals(True)
        self.harmonic_spin.blockSignals(True)
        self.harmonic_slider.setValue(validated)
        self.harmonic_spin.setValue(validated)
        self.harmonic_slider.blockSignals(False)
        self.harmonic_spin.blockSignals(False)
        self._recompute_or_slice_harmonics(validated)

    def _on_harmonic_changed(self, value: int) -> None:
        self.harmonic_spin.blockSignals(True)
        self.harmonic_spin.setValue(value)
        self.harmonic_spin.blockSignals(False)
        self._recompute_or_slice_harmonics(value)

    def _on_harmonic_spin_changed(self, value: int) -> None:
        self.harmonic_slider.blockSignals(True)
        self.harmonic_slider.setValue(value)
        self.harmonic_slider.blockSignals(False)
        self._recompute_or_slice_harmonics(value)

    def _recompute_or_slice_harmonics(self, n_harmonics: int) -> None:
        """Recompute with 512 FFT samples when ``n > 256`` so up to 300 vectors work."""
        if not self._last_contour:
            return
        needed_samples = 512 if n_harmonics > 256 else 256
        if len(self._all_terms) != needed_samples:
            self._all_terms = compute_epicycles(
                self._last_contour, num_samples=needed_samples, center=True
            )
            self.canvas.set_epicycles(self._all_terms, n_harmonics)
        else:
            self.canvas.set_harmonic_count(n_harmonics)
        self._emit_status(f"Displaying top {n_harmonics} rotating Fourier vectors.")

    def load_preset(self, preset_name: str) -> None:
        """Load a built-in contour preset (Star, Heart, or Square)."""
        try:
            contour = sample_contour_preset(preset_name.lower(), num_points=128)
            self._apply_contour(contour, label=f"Preset '{preset_name}'")
        except (ValidationError, TypeError) as exc:
            self._emit_error(str(exc))

    def load_freehand_points(self, points: list[tuple[float, float]]) -> None:
        """Load a user-drawn freehand stroke into the epicycle decomposition."""
        try:
            contour = [ComplexNumber(x, y) for x, y in points]
            self._apply_contour(contour, label=f"Freehand stroke ({len(points)} pts)")
        except (ValidationError, TypeError, ValueError) as exc:
            self._emit_error(str(exc))

    def load_image_file(self, file_path: str) -> bool:
        """Load a black-on-white image file from disk and trace its contour."""
        if not file_path:
            return False
        qimg = QImage(file_path)
        return self.load_qimage(qimg, source_name=file_path)

    def load_qimage(self, qimg: QImage, *, source_name: str = "image") -> bool:
        """Extract a black-on-white contour from a ``QImage`` and animate epicycles."""
        if qimg.isNull():
            self._emit_error(f"Could not decode image: {source_name}")
            return False

        gray = qimg.convertToFormat(QImage.Format.Format_Grayscale8)
        if max(gray.width(), gray.height()) > 160:
            gray = gray.scaled(
                160,
                160,
                Qt.AspectRatioMode.KeepAspectRatio,
                Qt.TransformationMode.SmoothTransformation,
            )

        width = gray.width()
        height = gray.height()
        pixels: list[list[int]] = [
            [gray.pixelColor(col, row).red() for col in range(width)]
            for row in range(height)
        ]

        try:
            n_harmonics = self.harmonic_slider.value()
            n_samples = 512 if n_harmonics > 256 else 256
            raw_contour, terms = extract_epicycles_from_image(
                pixels,
                threshold=float(self.threshold_slider.value()),
                num_samples=n_samples,
                center=True,
            )
        except (ValidationError, TypeError, ValueError) as exc:
            self._emit_error(str(exc))
            return False

        self._last_contour = raw_contour
        self._all_terms = terms
        self.canvas.set_epicycles(terms, n_harmonics)
        self._emit_status(
            f"Extracted {len(raw_contour)} contour pixels from {source_name} "
            f"(showing {n_harmonics} harmonics)."
        )
        return True

    def _apply_contour(self, contour: list[ComplexNumber], *, label: str) -> None:
        n_harmonics = self.harmonic_slider.value()
        n_samples = 512 if n_harmonics > 256 else 256
        terms = compute_epicycles(contour, num_samples=n_samples, center=True)
        self._last_contour = contour
        self._all_terms = terms
        self.canvas.set_epicycles(terms, n_harmonics)
        self._emit_status(f"Loaded {label} with {n_harmonics} rotating vectors.")

    def _browse_image_file(self) -> None:
        path, _ = QFileDialog.getOpenFileName(
            self,
            "Open Black-on-White Contour Image",
            "",
            "Images (*.png *.jpg *.jpeg *.bmp)",
        )
        if path:
            self.load_image_file(path)

    def _update_heat_demo(self) -> None:
        t_val = self.heat_time_slider.value() * 0.001
        alpha_val = self.heat_alpha_slider.value() * 0.001
        self.heat_time_label.setText(f"{t_val:.3f}")
        self.heat_alpha_label.setText(f"{alpha_val:.3f}")
        state = solve_heat_equation_1d(
            self._heat_profile, [t_val], diffusivity=alpha_val
        )
        self.heat_canvas.set_state(state, initial=self._heat_profile)
