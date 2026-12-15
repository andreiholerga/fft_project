"""Application metadata service for Layer 2."""

from __future__ import annotations

from dataclasses import dataclass

from fft_project import __version__


@dataclass(frozen=True)
class AppMetadata:
    """Immutable metadata describing the application.

    Attributes:
        name: Human-readable application display name.
        version: Semantic version string of the application.
    """

    name: str
    version: str

    def __post_init__(self) -> None:
        """Validate that metadata fields are non-empty strings.

        Raises:
            ValueError: If ``name`` or ``version`` is not a non-empty string.
        """
        if not isinstance(self.name, str) or not self.name.strip():
            raise ValueError("Application name must be a non-empty string.")
        if not isinstance(self.version, str) or not self.version.strip():
            raise ValueError("Application version must be a non-empty string.")


def get_app_metadata() -> AppMetadata:
    """Return the canonical metadata for this application.

    Returns:
        Frozen :class:`AppMetadata` instance with the application name and
        package version.
    """
    return AppMetadata(
        name="Fourier Epicycles & FFT Signal Studio",
        version=__version__,
    )
