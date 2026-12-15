"""Unit tests for Layer 2 application metadata service."""

from __future__ import annotations

from dataclasses import FrozenInstanceError

import pytest

from fft_project import __version__
from fft_project.services.app_metadata import AppMetadata, get_app_metadata


class TestAppMetadata:
    """Tests for :class:`AppMetadata` and :func:`get_app_metadata`."""

    def test_get_app_metadata_returns_expected_values(self) -> None:
        metadata = get_app_metadata()
        assert isinstance(metadata, AppMetadata)
        assert metadata.name == "Fourier Epicycles & FFT Signal Studio"
        assert metadata.version == __version__

    def test_app_metadata_is_immutable(self) -> None:
        metadata = get_app_metadata()
        with pytest.raises(FrozenInstanceError):
            metadata.version = "9.9.9"  # type: ignore[misc]

    @pytest.mark.parametrize("bad_name", ["", "   ", 123, None])
    def test_rejects_invalid_name(self, bad_name: object) -> None:
        with pytest.raises(ValueError, match="Application name"):
            AppMetadata(name=bad_name, version="0.1.0")  # type: ignore[arg-type]

    @pytest.mark.parametrize("bad_version", ["", "   ", 1.0, None])
    def test_rejects_invalid_version(self, bad_version: object) -> None:
        with pytest.raises(ValueError, match="Application version"):
            AppMetadata(name="Valid App", version=bad_version)  # type: ignore[arg-type]
