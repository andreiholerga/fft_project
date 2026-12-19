"""Headless Qt tests for Tab 3: STFT Audio Denoiser."""

from __future__ import annotations

import os
from pathlib import Path

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from PySide6.QtWidgets import QApplication
import pytest

from fft_project.services import read_wav, write_wav
from fft_project.ui.main_window import MainWindow
from fft_project.ui.tabs.denoiser_tab import DenoiserTab


@pytest.fixture(scope="module")
def qapp() -> QApplication:
    app = QApplication.instance()
    if app is None:
        app = QApplication([])
    return app


def test_denoiser_tab_demo_slider_wav_round_trip_and_validation(
    qapp: QApplication, tmp_path: Path
) -> None:
    window = MainWindow()
    window.show()
    tab: DenoiserTab = window.denoiser_tab

    # Built-in noisy demo loads with SNR improvement readout
    assert "SNR:" in tab.metrics_label.text()
    assert tab._last_result is not None
    tab.waveform_plot.repaint()
    tab.spectrum_plot.repaint()

    # Threshold slider & method change recompute cleanly
    tab.method_combo.setCurrentText("spectral_subtraction")
    tab.threshold_slider.setValue(220)
    assert tab.threshold_value_label.text() == "2.20x"
    assert tab._last_result is not None

    # WAV export writes readable audio file
    export_path = tmp_path / "denoised_out.wav"
    assert tab.save_denoised_wav(str(export_path)) is True
    assert export_path.is_file()
    exported, sr = read_wav(export_path)
    assert sr == 8000
    assert len(exported) == len(tab._noisy_samples)

    # Valid WAV upload works cleanly
    input_path = tmp_path / "custom_in.wav"
    write_wav(input_path, [0.2, -0.3, 0.4, -0.1] * 64, sample_rate=16000)
    assert tab.load_wav_file(str(input_path)) is True
    assert "16000 Hz" in tab.metrics_label.text()
    assert window.validation_banner.isVisible() is False

    # Missing WAV upload reports non-crashing validation error
    assert tab.load_wav_file(str(tmp_path / "nonexistent.wav")) is False
    assert window.validation_banner.isVisible() is True

    # Playback calls never crash even in headless environment
    tab.play_noisy()
    tab.play_denoised()
    tab._player.stop()

    window.close()
