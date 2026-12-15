"""From-scratch complex number value type and basic arithmetic (Layer 1)."""

from __future__ import annotations

from dataclasses import dataclass

from fft_project.core.constants import is_finite_number


@dataclass(frozen=True)
class ComplexNumber:
    """Immutable complex number ``real + imag * i`` with validated components.

    Attributes:
        real: Finite real component stored as a ``float``.
        imag: Finite imaginary component stored as a ``float``. Defaults to
            ``0.0``.
    """

    real: float
    imag: float = 0.0

    def __post_init__(self) -> None:
        """Validate that both components are finite real numbers and normalize to ``float``.

        Raises:
            ValueError: If ``real`` or ``imag`` is not a finite real number
                (booleans, ``NaN``, ``Inf``, non-numeric values, and
                float-overflowing integers are rejected).
        """
        if not is_finite_number(self.real):
            raise ValueError(
                f"Real component must be a finite real number, got {self.real!r}."
            )
        if not is_finite_number(self.imag):
            raise ValueError(
                f"Imaginary component must be a finite real number, got {self.imag!r}."
            )
        object.__setattr__(self, "real", float(self.real))
        object.__setattr__(self, "imag", float(self.imag))

    def __neg__(self) -> ComplexNumber:
        """Return the additive inverse ``-self``."""
        return ComplexNumber(-self.real, -self.imag)

    def __add__(self, other: object) -> ComplexNumber:
        """Return the component-wise sum ``self + other``.

        Args:
            other: Another :class:`ComplexNumber`.

        Returns:
            Sum as a new :class:`ComplexNumber`, or ``NotImplemented`` if
            ``other`` is not a :class:`ComplexNumber`.
        """
        if not isinstance(other, ComplexNumber):
            return NotImplemented
        return ComplexNumber(self.real + other.real, self.imag + other.imag)

    def __sub__(self, other: object) -> ComplexNumber:
        """Return the component-wise difference ``self - other``.

        Args:
            other: Another :class:`ComplexNumber`.

        Returns:
            Difference as a new :class:`ComplexNumber`, or ``NotImplemented``
            if ``other`` is not a :class:`ComplexNumber`.
        """
        if not isinstance(other, ComplexNumber):
            return NotImplemented
        return ComplexNumber(self.real - other.real, self.imag - other.imag)

    def __mul__(self, other: object) -> ComplexNumber:
        """Return the complex product ``(a + bi)(c + di) = (ac - bd) + (ad + bc)i``.

        Args:
            other: Another :class:`ComplexNumber`.

        Returns:
            Product as a new :class:`ComplexNumber`, or ``NotImplemented`` if
            ``other`` is not a :class:`ComplexNumber`.
        """
        if not isinstance(other, ComplexNumber):
            return NotImplemented
        real = self.real * other.real - self.imag * other.imag
        imag = self.real * other.imag + self.imag * other.real
        return ComplexNumber(real, imag)

    def __truediv__(self, other: object) -> ComplexNumber:
        """Return the complex quotient ``self / other`` using Smith's scaling formula.

        Scaling by the larger denominator component avoids spurious overflow
        and underflow when dividing complex numbers with very large or very
        small magnitudes.

        Args:
            other: Non-zero :class:`ComplexNumber` divisor.

        Returns:
            Quotient as a new :class:`ComplexNumber`, or ``NotImplemented`` if
            ``other`` is not a :class:`ComplexNumber`.

        Raises:
            ZeroDivisionError: If ``other`` is ``0 + 0i``.
        """
        if not isinstance(other, ComplexNumber):
            return NotImplemented
        if other.real == 0.0 and other.imag == 0.0:
            raise ZeroDivisionError("Cannot divide by zero ComplexNumber (0 + 0i).")

        if abs(other.real) >= abs(other.imag):
            ratio = other.imag / other.real
            denom = other.real + other.imag * ratio
            real = (self.real + self.imag * ratio) / denom
            imag = (self.imag - self.real * ratio) / denom
        else:
            ratio = other.real / other.imag
            denom = other.imag + other.real * ratio
            real = (self.real * ratio + self.imag) / denom
            imag = (self.imag * ratio - self.real) / denom
        return ComplexNumber(real, imag)
