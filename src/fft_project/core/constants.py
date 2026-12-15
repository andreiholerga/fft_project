"""Numerical constants and low-level validation predicates for Layer 1."""

from __future__ import annotations

import math

EPSILON: float = 1e-9
"""Default absolute tolerance for floating-point equality comparisons."""


def is_finite_number(value: object) -> bool:
    """Check whether ``value`` is a real, finite numeric scalar.

    Booleans are explicitly rejected even though ``bool`` subclasses ``int``
    in Python. Integers too large to be represented as finite IEEE-754
    floats are also rejected.

    Args:
        value: Arbitrary object to inspect.

    Returns:
        ``True`` if ``value`` is an ``int`` or ``float`` (excluding ``bool``)
        and represents a finite IEEE-754 floating-point number; otherwise
        ``False``.
    """
    if isinstance(value, bool):
        return False
    if not isinstance(value, (int, float)):
        return False
    try:
        return math.isfinite(value)
    except OverflowError:
        return False


def approx_equal(a: float, b: float, tolerance: float = EPSILON) -> bool:
    """Compare two finite real numbers within an absolute tolerance.

    Args:
        a: First numeric operand.
        b: Second numeric operand.
        tolerance: Non-negative maximum allowed absolute difference.
            Defaults to :data:`EPSILON`.

    Returns:
        ``True`` if ``abs(a - b) <= tolerance``, otherwise ``False``.

    Raises:
        ValueError: If ``a``, ``b``, or ``tolerance`` is not a finite real
            number, or if ``tolerance`` is negative.
    """
    if not is_finite_number(a):
        raise ValueError(f"First operand 'a' must be a finite real number, got {a!r}.")
    if not is_finite_number(b):
        raise ValueError(f"Second operand 'b' must be a finite real number, got {b!r}.")
    if not is_finite_number(tolerance) or tolerance < 0.0:
        raise ValueError(
            f"Tolerance must be a non-negative finite real number, got {tolerance!r}."
        )
    return abs(float(a) - float(b)) <= float(tolerance)


def _require_int(value: object, name: str) -> int:
    """Validate that ``value`` is a true ``int`` (excluding ``bool``).

    Args:
        value: Arbitrary object to check.
        name: Parameter name used in error messages.

    Returns:
        Validated integer value.

    Raises:
        TypeError: If ``value`` is a ``bool`` or not an ``int``.
    """
    if isinstance(value, bool) or not isinstance(value, int):
        raise TypeError(f"Expected an integer for '{name}', got {type(value).__name__}.")
    return value


def is_power_of_two(n: int) -> bool:
    """Determine whether an integer is a strictly positive power of two.

    Args:
        n: Integer value to test (for example, an FFT length).

    Returns:
        ``True`` if ``n == 2**k`` for some integer ``k >= 0``, otherwise
        ``False`` (including for zero and negative integers).

    Raises:
        TypeError: If ``n`` is not an ``int`` (booleans are rejected).
    """
    _require_int(n, "n")
    return n > 0 and (n & (n - 1)) == 0


def next_power_of_two(n: int) -> int:
    """Return the smallest power of two greater than or equal to ``n``.

    Args:
        n: Strictly positive integer length ``n >= 1``.

    Returns:
        Smallest integer ``2**k >= n`` for some ``k >= 0``.

    Raises:
        TypeError: If ``n`` is not an ``int`` (booleans are rejected).
        ValueError: If ``n <= 0``.
    """
    _require_int(n, "n")
    if n <= 0:
        raise ValueError(f"Expected a positive integer for 'n', got {n!r}.")
    return 1 << (n - 1).bit_length()
