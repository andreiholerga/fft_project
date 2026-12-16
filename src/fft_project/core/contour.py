"""Black-on-white contour extraction and arc-length resampling (Layer 1).

Provides Moore-neighbor boundary tracing (with Jacob's stopping criterion) over
grayscale images and uniform arc-length contour resampling for Fourier epicycle
decomposition.
"""

from __future__ import annotations

from collections import deque
from collections.abc import Sequence

from fft_project.core.complex_number import ComplexNumber
from fft_project.core.constants import EPSILON, _require_int, is_finite_number

# 8-connected Moore neighborhood offsets in clockwise order starting North.
_CLOCKWISE_OFFSETS: tuple[tuple[int, int], ...] = (
    (-1, 0),   # 0: N
    (-1, 1),   # 1: NE
    (0, 1),    # 2: E
    (1, 1),    # 3: SE
    (1, 0),    # 4: S
    (1, -1),   # 5: SW
    (0, -1),   # 6: W
    (-1, -1),  # 7: NW
)
_OFFSET_TO_INDEX: dict[tuple[int, int], int] = {
    offset: idx for idx, offset in enumerate(_CLOCKWISE_OFFSETS)
}


def _validate_grayscale_image(
    image: Sequence[Sequence[int | float]],
) -> list[list[float]]:
    """Validate and convert a 2D grayscale image to ``list[list[float]]``."""
    if isinstance(image, (str, bytes, bytearray)) or not isinstance(image, Sequence):
        raise TypeError(
            f"Expected a 2D sequence of pixel intensities, got {type(image).__name__}."
        )
    if len(image) == 0:
        raise ValueError("Image must contain at least one row.")

    rows: list[list[float]] = []
    expected_cols: int | None = None
    for row_idx, row in enumerate(image):
        if isinstance(row, (str, bytes, bytearray)) or not isinstance(row, Sequence):
            raise TypeError(
                f"Image row {row_idx} must be a sequence of numbers, "
                f"got {type(row).__name__}."
            )
        if len(row) == 0:
            raise ValueError(f"Image row {row_idx} must contain at least one pixel.")
        if expected_cols is None:
            expected_cols = len(row)
        elif len(row) != expected_cols:
            raise ValueError(
                f"Image must be rectangular: row 0 has {expected_cols} pixels, "
                f"but row {row_idx} has {len(row)}."
            )

        converted_row: list[float] = []
        for col_idx, pixel in enumerate(row):
            if isinstance(pixel, bool) or not isinstance(pixel, (int, float)):
                raise TypeError(
                    f"Pixel at ({row_idx}, {col_idx}) must be a real number, "
                    f"got {type(pixel).__name__}."
                )
            if not is_finite_number(pixel):
                raise ValueError(
                    f"Pixel at ({row_idx}, {col_idx}) must be finite, got {pixel!r}."
                )
            converted_row.append(float(pixel))
        rows.append(converted_row)
    return rows


def _find_largest_component(
    foreground: list[list[bool]],
) -> set[tuple[int, int]]:
    """Return the pixel coordinates of the largest 8-connected foreground region."""
    rows = len(foreground)
    cols = len(foreground[0])
    visited = [[False] * cols for _ in range(rows)]
    largest: set[tuple[int, int]] = set()

    for r in range(rows):
        for c in range(cols):
            if not foreground[r][c] or visited[r][c]:
                continue
            component: set[tuple[int, int]] = set()
            queue: deque[tuple[int, int]] = deque([(r, c)])
            visited[r][c] = True
            while queue:
                cr, cc = queue.popleft()
                component.add((cr, cc))
                for dr, dc in _CLOCKWISE_OFFSETS:
                    nr, nc = cr + dr, cc + dc
                    if (
                        0 <= nr < rows
                        and 0 <= nc < cols
                        and foreground[nr][nc]
                        and not visited[nr][nc]
                    ):
                        visited[nr][nc] = True
                        queue.append((nr, nc))
            if len(component) > len(largest):
                largest = component
    return largest


def _moore_next_step(
    pos: tuple[int, int],
    back_dir: int,
    component: set[tuple[int, int]],
) -> tuple[tuple[int, int], int] | None:
    """Advance one step clockwise around ``pos`` starting after ``back_dir``."""
    for step in range(1, 9):
        idx = (back_dir + step) % 8
        dr, dc = _CLOCKWISE_OFFSETS[idx]
        candidate = (pos[0] + dr, pos[1] + dc)
        if candidate in component:
            prev_idx = (idx - 1) % 8
            p_dr, p_dc = _CLOCKWISE_OFFSETS[prev_idx]
            prev_bg = (pos[0] + p_dr, pos[1] + p_dc)
            next_back_dir = _OFFSET_TO_INDEX[
                (prev_bg[0] - candidate[0], prev_bg[1] - candidate[1])
            ]
            return candidate, next_back_dir
    return None


def extract_contour(
    image: Sequence[Sequence[int | float]],
    threshold: float = 128.0,
) -> list[ComplexNumber]:
    """Extract the outer boundary contour of a black-on-white image.

    Pixels with intensity ``<= threshold`` are treated as foreground (black).
    Locates the largest 8-connected foreground component and traces its outer
    boundary clockwise via Moore-neighbor tracing with Jacob's stopping
    criterion. Each boundary pixel ``(row, col)`` is encoded as
    ``ComplexNumber(float(col), float(row))``.

    Args:
        image: Non-empty rectangular 2D sequence of finite grayscale intensities.
        threshold: Finite intensity cutoff; pixels ``<= threshold`` belong to
            the foreground. Defaults to ``128.0``.

    Returns:
        Ordered boundary points as ``list[ComplexNumber]`` where ``real`` is
        the column (x) coordinate and ``imag`` is the row (y) coordinate.

    Raises:
        TypeError: If ``image`` or any pixel has an invalid type.
        ValueError: If ``image`` is empty/jagged/non-finite, ``threshold`` is
            non-finite, or no foreground pixels exist at or below ``threshold``.
    """
    grid = _validate_grayscale_image(image)
    if not is_finite_number(threshold):
        raise ValueError(
            f"Threshold must be a finite real number, got {threshold!r}."
        )

    cutoff = float(threshold)
    foreground = [[pixel <= cutoff for pixel in row] for row in grid]
    component = _find_largest_component(foreground)
    if not component:
        raise ValueError(
            "Image contains no foreground (black) pixels at or below threshold."
        )

    # Top-left-most pixel guarantees West neighbor (index 6) is background.
    start = min(component)
    first_step = _moore_next_step(start, 6, component)
    if first_step is None:
        return [ComplexNumber(float(start[1]), float(start[0]))]

    first_next, back_dir = first_step
    boundary: list[tuple[int, int]] = [start]
    current = first_next
    while True:
        step = _moore_next_step(current, back_dir, component)
        assert step is not None  # component has >= 2 connected pixels
        nxt, next_back_dir = step
        if current == start and nxt == first_next:
            break
        boundary.append(current)
        current = nxt
        back_dir = next_back_dir

    return [ComplexNumber(float(col), float(row)) for row, col in boundary]


def _validate_contour_points(points: Sequence[ComplexNumber]) -> list[ComplexNumber]:
    """Validate that ``points`` is a non-empty sequence of ``ComplexNumber``."""
    if isinstance(points, (str, bytes, bytearray)) or not isinstance(points, Sequence):
        raise TypeError(
            f"Expected a sequence of ComplexNumber points, got {type(points).__name__}."
        )
    if len(points) == 0:
        raise ValueError("Contour must contain at least one point.")

    validated: list[ComplexNumber] = []
    for index, point in enumerate(points):
        if not isinstance(point, ComplexNumber):
            raise TypeError(
                f"Contour point at index {index} must be a ComplexNumber, "
                f"got {type(point).__name__}."
            )
        validated.append(point)
    return validated


def resample_contour(
    points: Sequence[ComplexNumber],
    num_samples: int,
    *,
    closed: bool = True,
) -> list[ComplexNumber]:
    """Resample a 2D contour at uniform arc-length intervals.

    Args:
        points: Non-empty sequence of :class:`ComplexNumber` contour vertices.
        num_samples: Positive integer number of uniformly spaced output points.
        closed: When ``True`` (default), connects the final vertex back to
            ``points[0]`` and distributes samples periodically around the loop
            for Fourier series decomposition. When ``False``, samples along the
            open polyline preserving both endpoints when ``num_samples >= 2``.

    Returns:
        Uniformly arc-length-resampled ``list[ComplexNumber]`` of length
        ``num_samples``.

    Raises:
        TypeError: If ``points`` is invalid, ``num_samples`` is not an ``int``,
            or ``closed`` is not a ``bool``.
        ValueError: If ``points`` is empty or ``num_samples <= 0``.
    """
    vertices = _validate_contour_points(points)
    _require_int(num_samples, "num_samples")
    if num_samples <= 0:
        raise ValueError(
            f"Expected a positive integer for 'num_samples', got {num_samples!r}."
        )
    if not isinstance(closed, bool):
        raise TypeError(
            f"Expected a bool for 'closed', got {type(closed).__name__}."
        )

    if num_samples == 1:
        return [vertices[0]]

    segments: list[tuple[ComplexNumber, ComplexNumber]] = [
        (vertices[i], vertices[i + 1]) for i in range(len(vertices) - 1)
    ]
    if closed:
        segments.append((vertices[-1], vertices[0]))

    cumulative: list[float] = [0.0]
    for start_pt, end_pt in segments:
        cumulative.append(cumulative[-1] + (end_pt - start_pt).magnitude())

    total_length = cumulative[-1]
    if total_length <= EPSILON:
        return [vertices[0]] * num_samples

    denominator = num_samples if closed else num_samples - 1
    resampled: list[ComplexNumber] = []
    seg_idx = 0
    for k in range(num_samples):
        target_s = total_length * (k / denominator)
        while seg_idx + 1 < len(segments) and cumulative[seg_idx + 1] < target_s:
            seg_idx += 1
        seg_start_s = cumulative[seg_idx]
        seg_end_s = cumulative[seg_idx + 1]
        seg_len = seg_end_s - seg_start_s
        start_pt, end_pt = segments[seg_idx]
        t = 0.0 if seg_len <= EPSILON else (target_s - seg_start_s) / seg_len
        resampled.append(
            ComplexNumber(
                start_pt.real + t * (end_pt.real - start_pt.real),
                start_pt.imag + t * (end_pt.imag - start_pt.imag),
            )
        )
    return resampled
