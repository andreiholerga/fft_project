"""Layer 2 Fourier Series Epicycle & 1D Heat Equation service.

Bridges Assignment 3's Fourier PDE motivation (DE2/DE3/DE4) with Layer 1
contour extraction, resampling, and Cooley-Tukey FFT primitives.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
import math

from fft_project.core.complex_number import ComplexNumber
from fft_project.core.constants import is_power_of_two
from fft_project.core.contour import extract_contour, resample_contour
from fft_project.core.fft import fft, ifft
from fft_project.services.validation import (
    ContourInputPoint,
    ValidationError,
    validate_contour_points,
    validate_float_range,
    validate_grayscale_image,
    validate_harmonic_count,
    validate_int_range,
)


@dataclass(frozen=True)
class EpicycleTerm:
    """Single rotating vector term ``c_n * exp(2 * pi * i * n * t)``.

    Attributes:
        frequency: Signed integer harmonic frequency ``n``.
        coefficient: Complex Fourier series coefficient ``c_n``.
        amplitude: Radius ``|c_n|`` of the rotating circle.
        phase: Initial phase angle ``arg(c_n)`` in radians.
    """

    frequency: int
    coefficient: ComplexNumber
    amplitude: float
    phase: float


@dataclass(frozen=True)
class EpicycleFrame:
    """Snapshot of all tip-to-tail rotating vectors at parameter ``t``.

    Attributes:
        t: Normalized curve parameter (typically in ``[0, 1)``).
        vectors: Sequence of ``(start, end)`` endpoints for every rotating vector.
        tip: Final pen position equal to the sum of all rotating vectors.
    """

    t: float
    vectors: list[tuple[ComplexNumber, ComplexNumber]]
    tip: ComplexNumber


@dataclass(frozen=True)
class HeatEquationState:
    """Solution snapshots of the 1D periodic Fourier Heat Equation over time.

    Attributes:
        x_coords: Spatial grid coordinates in ``[0, 1)``.
        times: Evaluated non-negative time instants.
        snapshots: Temperature profile ``u(x, t)`` for each time instant.
        mode_amplitudes: Normalized spectral amplitudes ``|u_hat_k(t)| / N``
            for frequencies ``k = 0, ..., N // 2`` at each time instant.
    """

    x_coords: list[float]
    times: list[float]
    snapshots: list[list[float]]
    mode_amplitudes: list[list[float]]


def _signed_frequency(bin_index: int, n_samples: int) -> int:
    """Map DFT bin index ``0..N-1`` to symmetric signed frequency ``-N/2..N/2-1``."""
    return bin_index if bin_index < n_samples // 2 else bin_index - n_samples


def compute_epicycles(
    points: Sequence[ContourInputPoint],
    *,
    num_samples: int = 256,
    max_harmonics: int | None = None,
    center: bool = True,
) -> list[EpicycleTerm]:
    """Compute sorted Fourier series rotating vectors for a closed contour.

    Args:
        points: Sequence of 2D contour coordinates (``ComplexNumber`` or
            ``(x, y)`` pairs).
        num_samples: Power-of-two resampling count in ``[2, 4096]``.
            Defaults to ``256``.
        max_harmonics: Optional upper cap on returned epicycle terms in
            ``[1, num_samples]``. When ``None``, returns all ``num_samples``
            terms.
        center: When ``True`` (default), translates the resampled contour so
            its centroid lies at the origin.

    Returns:
        List of :class:`EpicycleTerm` sorted by descending ``amplitude``.

    Raises:
        TypeError: If arguments have invalid types.
        ValidationError: If contour points, ``num_samples``, or
            ``max_harmonics`` fail validation.
    """
    validated_points = validate_contour_points(points, min_points=1)
    n_samples = validate_int_range(num_samples, "num_samples", 2, 4096)
    if not is_power_of_two(n_samples):
        raise ValidationError(
            f"num_samples must be a power of two in [2, 4096], got {n_samples}."
        )
    if not isinstance(center, bool):
        raise TypeError(f"center must be a bool, got {type(center).__name__}.")
    if max_harmonics is not None:
        max_harmonics = validate_harmonic_count(
            max_harmonics, max_harmonics=n_samples
        )

    resampled = resample_contour(validated_points, n_samples, closed=True)
    if center:
        mean_x = sum(pt.real for pt in resampled) / n_samples
        mean_y = sum(pt.imag for pt in resampled) / n_samples
        centroid = ComplexNumber(mean_x, mean_y)
        resampled = [pt - centroid for pt in resampled]

    spectrum = fft(resampled)
    scale = ComplexNumber(float(n_samples), 0.0)
    terms: list[EpicycleTerm] = []
    for k, bin_val in enumerate(spectrum):
        coeff = bin_val / scale
        terms.append(
            EpicycleTerm(
                frequency=_signed_frequency(k, n_samples),
                coefficient=coeff,
                amplitude=coeff.magnitude(),
                phase=coeff.phase(),
            )
        )

    terms.sort(key=lambda term: (-term.amplitude, abs(term.frequency), term.frequency))
    return terms[:max_harmonics] if max_harmonics is not None else terms


def evaluate_epicycle_frame(
    terms: Sequence[EpicycleTerm],
    t: float,
) -> EpicycleFrame:
    """Evaluate tip-to-tail rotating vector positions at parameter ``t``.

    Args:
        terms: Non-empty sequence of :class:`EpicycleTerm`.
        t: Finite curve parameter (one full period spans ``[0, 1)``).

    Returns:
        :class:`EpicycleFrame` containing every vector segment and final tip.

    Raises:
        TypeError: If ``terms`` or any element is invalid, or ``t`` is non-numeric.
        ValidationError: If ``terms`` is empty or ``t`` is non-finite / out of range.
    """
    if isinstance(terms, (str, bytes, bytearray)) or not isinstance(terms, Sequence):
        raise TypeError(
            f"terms must be a sequence of EpicycleTerm, got {type(terms).__name__}."
        )
    if len(terms) == 0:
        raise ValidationError("terms must contain at least one EpicycleTerm.")
    t_val = validate_float_range(t, "t", -1e6, 1e6)

    vectors: list[tuple[ComplexNumber, ComplexNumber]] = []
    cursor = ComplexNumber(0.0, 0.0)
    for index, term in enumerate(terms):
        if not isinstance(term, EpicycleTerm):
            raise TypeError(
                f"Element at index {index} must be an EpicycleTerm, "
                f"got {type(term).__name__}."
            )
        rotated = term.coefficient * ComplexNumber.from_polar(
            1.0, 2.0 * math.pi * term.frequency * t_val
        )
        nxt = cursor + rotated
        vectors.append((cursor, nxt))
        cursor = nxt

    return EpicycleFrame(t=t_val, vectors=vectors, tip=cursor)


def trace_epicycle_path(
    terms: Sequence[EpicycleTerm],
    num_steps: int = 256,
) -> list[ComplexNumber]:
    """Trace the closed curve drawn by ``terms`` over ``t in [0, 1)``.

    Args:
        terms: Non-empty sequence of :class:`EpicycleTerm`.
        num_steps: Number of curve evaluation steps in ``[1, 16384]``.
            Defaults to ``256``.

    Returns:
        List of traced tip positions as ``list[ComplexNumber]``.
    """
    steps = validate_int_range(num_steps, "num_steps", 1, 16384)
    return [evaluate_epicycle_frame(terms, k / steps).tip for k in range(steps)]


def extract_epicycles_from_image(
    image: Sequence[Sequence[int | float]],
    *,
    threshold: float = 128.0,
    num_samples: int = 256,
    max_harmonics: int | None = None,
    center: bool = True,
) -> tuple[list[ComplexNumber], list[EpicycleTerm]]:
    """Extract a black-on-white contour from an image and decompose into epicycles.

    Args:
        image: Validated 2D grayscale image matrix.
        threshold: Foreground cutoff in ``[-1e6, 1e6]``. Defaults to ``128.0``.
        num_samples: Power-of-two resampling count in ``[2, 4096]``.
        max_harmonics: Optional maximum number of epicycle terms to return.
        center: Whether to center the extracted contour around the origin.

    Returns:
        Tuple ``(raw_contour, epicycle_terms)``.

    Raises:
        TypeError: If inputs have invalid types.
        ValidationError: If image, threshold, or contour fails validation.
    """
    grid = validate_grayscale_image(image)
    cutoff = validate_float_range(threshold, "threshold", -1e6, 1e6)
    try:
        contour = extract_contour(grid, threshold=cutoff)
    except ValueError as exc:
        raise ValidationError(str(exc)) from exc

    terms = compute_epicycles(
        contour,
        num_samples=num_samples,
        max_harmonics=max_harmonics,
        center=center,
    )
    return contour, terms


def sample_contour_preset(
    name: str = "star",
    num_points: int = 128,
) -> list[ComplexNumber]:
    """Generate a built-in closed contour preset for Tab 1 demos.

    Args:
        name: Preset identifier: ``"star"``, ``"heart"``, or ``"square"``.
        num_points: Number of generated vertices in ``[8, 4096]``.

    Returns:
        Closed contour vertices as ``list[ComplexNumber]``.

    Raises:
        TypeError: If ``name`` is not a ``str`` or ``num_points`` is not an ``int``.
        ValidationError: If ``name`` is unknown or ``num_points`` is out of range.
    """
    if not isinstance(name, str):
        raise TypeError(f"Preset name must be a string, got {type(name).__name__}.")
    count = validate_int_range(num_points, "num_points", 8, 4096)
    key = name.strip().lower()

    if key == "star":
        corners = [
            ComplexNumber(
                (1.0 if i % 2 == 0 else 0.42) * math.cos(-math.pi / 2.0 + math.pi * i / 5.0),
                (1.0 if i % 2 == 0 else 0.42) * math.sin(-math.pi / 2.0 + math.pi * i / 5.0),
            )
            for i in range(10)
        ]
        return resample_contour(corners, count, closed=True)
    if key == "heart":
        points: list[ComplexNumber] = []
        for i in range(count):
            theta = 2.0 * math.pi * i / count
            x = 16.0 * (math.sin(theta) ** 3)
            y = -(
                13.0 * math.cos(theta)
                - 5.0 * math.cos(2.0 * theta)
                - 2.0 * math.cos(3.0 * theta)
                - math.cos(4.0 * theta)
            )
            points.append(ComplexNumber(x / 18.0, y / 18.0))
        return points
    if key == "square":
        corners = [
            ComplexNumber(-1.0, -1.0),
            ComplexNumber(1.0, -1.0),
            ComplexNumber(1.0, 1.0),
            ComplexNumber(-1.0, 1.0),
        ]
        return resample_contour(corners, count, closed=True)
    raise ValidationError(
        f"Unknown contour preset {name!r}. Choose 'star', 'heart', or 'square'."
    )


def default_heat_profile(num_points: int = 64) -> list[float]:
    """Generate a piecewise-step 1D rod temperature profile for the Heat Equation demo.

    Args:
        num_points: Power-of-two spatial grid size in ``[4, 1024]``.

    Returns:
        Initial temperature distribution ``list[float]`` of length ``num_points``.
    """
    n_pts = validate_int_range(num_points, "num_points", 4, 1024)
    if not is_power_of_two(n_pts):
        raise ValidationError(
            f"num_points must be a power of two in [4, 1024], got {n_pts}."
        )
    profile: list[float] = []
    for i in range(n_pts):
        x = i / n_pts
        if 0.2 <= x < 0.45:
            profile.append(1.0)
        elif 0.65 <= x < 0.8:
            profile.append(0.6)
        else:
            profile.append(0.0)
    return profile


def solve_heat_equation_1d(
    initial_profile: Sequence[int | float],
    times: Sequence[int | float],
    *,
    diffusivity: float = 0.01,
) -> HeatEquationState:
    """Solve the 1D periodic Heat Equation ``du/dt = alpha * d^2u/dx^2`` via FFT.

    Each spatial Fourier mode ``n`` decays exponentially as
    ``exp(-4 * pi^2 * n^2 * alpha * t)``, demonstrating how sharp high-frequency
    discontinuities smooth out rapidly while the DC mean temperature is conserved.

    Args:
        initial_profile: Power-of-two length sequence (``>= 4``) of finite real
            initial temperatures on ``[0, 1)``.
        times: Non-empty sequence of non-negative evaluation times in ``[0, 1000]``.
        diffusivity: Positive thermal diffusivity ``alpha`` in ``(0, 10]``.
            Defaults to ``0.01``.

    Returns:
        :class:`HeatEquationState` with spatial grid, snapshots, and decaying
        spectral mode amplitudes.

    Raises:
        TypeError: If any input container or scalar has an invalid type.
        ValidationError: If profile length is not a power of two ``>= 4``,
            values are non-finite, ``times`` is empty/out of range, or
            ``diffusivity`` is out of bounds.
    """
    if isinstance(initial_profile, (str, bytes, bytearray)) or not isinstance(
        initial_profile, Sequence
    ):
        raise TypeError(
            f"initial_profile must be a sequence of numbers, got {type(initial_profile).__name__}."
        )
    n_pts = len(initial_profile)
    if n_pts < 4 or not is_power_of_two(n_pts):
        raise ValidationError(
            f"initial_profile length must be a power of two >= 4, got {n_pts}."
        )
    validated_profile = [
        validate_float_range(val, f"initial_profile[{i}]", -1e6, 1e6)
        for i, val in enumerate(initial_profile)
    ]

    alpha = validate_float_range(
        diffusivity, "diffusivity", 0.0, 10.0, inclusive_min=False
    )

    if isinstance(times, (str, bytes, bytearray)) or not isinstance(times, Sequence):
        raise TypeError(
            f"times must be a sequence of non-negative numbers, got {type(times).__name__}."
        )
    if len(times) == 0:
        raise ValidationError("times must contain at least one time instant.")
    validated_times = [
        validate_float_range(t_val, f"times[{i}]", 0.0, 1000.0)
        for i, t_val in enumerate(times)
    ]

    initial_modes = fft(validated_profile)
    x_coords = [i / n_pts for i in range(n_pts)]
    snapshots: list[list[float]] = []
    mode_amplitudes: list[list[float]] = []

    for t_val in validated_times:
        damped: list[ComplexNumber] = []
        for k, mode in enumerate(initial_modes):
            freq = _signed_frequency(k, n_pts)
            decay = math.exp(-4.0 * (math.pi**2) * (freq**2) * alpha * t_val)
            damped.append(ComplexNumber(mode.real * decay, mode.imag * decay))

        spatial = ifft(damped)
        snapshots.append([sample.real for sample in spatial])
        mode_amplitudes.append(
            [damped[k].magnitude() / n_pts for k in range(n_pts // 2 + 1)]
        )

    return HeatEquationState(
        x_coords=x_coords,
        times=validated_times,
        snapshots=snapshots,
        mode_amplitudes=mode_amplitudes,
    )
