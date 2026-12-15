"""Layer 2: Application services, orchestration, and input validation.

This package has zero UI dependencies and bridges Layer 1 core algorithms
with Layer 3 presentation modules.
"""

from fft_project.services.app_metadata import AppMetadata, get_app_metadata

__all__ = [
    "AppMetadata",
    "get_app_metadata",
]
