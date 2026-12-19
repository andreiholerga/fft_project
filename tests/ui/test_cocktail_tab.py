"""Headless Qt tests for Tab 4: Cocktail Party Source Separator."""

from __future__ import annotations

import os
from pathlib import Path

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from PySide6.QtWidgets import QApplication
import pytest

from fft_project.services import read_wav, write_wav
from fft_project.ui.main_window import MainWindow
from fft_project.ui.tabs.cocktail_tab import CocktailTab


@pytest.fixture(scope="module")
def qapp() -> QApplication:
    app = QApplication.instance()
    if app is None:
        app = QApplication([])
    return app


def test_cocktail_tab_demo_mono_wav_export_and_validation(
    qapp: QApplication, tmp_path: Path
) -> None:
    window = MainWindow()
    window.show()
    tab: CocktailTab = window.cocktail_tab

    # Built-in stereo demo initializes 2 isolated sources + correlation readout
    assert tab._result is not None
    assert tab._result.method == "duet_stereo"
    assert len(tab._source_cards) == 2
    assert "Source correlations" in tab.metrics_label.text()

    # Force NMF mono mode works cleanly on stereo mix
    tab.mode_combo.setCurrentText("Force NMF Mono")
    assert tab.run_separation() is True
    assert tab._result.method == "nmf_mono"

    # Export isolated track 0
    out_wav = tmp_path / "source1.wav"
    assert tab.save_source_wav(0, str(out_wav)) is True
    samples, sr = read_wav(out_wav)
    assert sr == 8000
    assert len(samples) == len(tab._channels[0])

    # Load mono WAV file via read_wav_channels
    mono_in = tmp_path / "mono_mix.wav"
    write_wav(mono_in, [0.5, -0.4, 0.3, -0.2] * 64, sample_rate=16000)
    assert tab.load_wav_file(str(mono_in)) is True
    assert tab._result.method == "nmf_mono"
    assert window.validation_banner.isVisible() is False

    # Missing WAV file triggers non-crashing validation banner
    assert tab.load_wav_file(str(tmp_path / "missing.wav")) is False
    assert window.validation_banner.isVisible() is True

    # Playback never crashes headlessly
    tab.play_mix()
    tab.play_selected_source()
    tab._player.stop()

    window.close()
