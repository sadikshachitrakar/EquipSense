"""Plotting helpers."""
from __future__ import annotations

import librosa
import librosa.display
import matplotlib.pyplot as plt
import numpy as np

from .config import SAMPLE_RATE, CLIP_DURATION_SEC


def waveform_and_spectrogram(file_path: str):
    y, sr = librosa.load(file_path, sr=SAMPLE_RATE, duration=CLIP_DURATION_SEC)
    fig, axes = plt.subplots(2, 1, figsize=(9, 5), gridspec_kw={"height_ratios": [1, 2]})

    t = np.linspace(0, len(y) / sr, num=len(y))
    axes[0].plot(t, y, linewidth=0.6)
    axes[0].set_title("Waveform")
    axes[0].set_xlabel("Time (s)")
    axes[0].set_ylabel("Amplitude")
    axes[0].set_xlim(0, len(y) / sr)

    S = librosa.feature.melspectrogram(y=y, sr=sr, n_mels=64)
    S_db = librosa.power_to_db(S, ref=np.max)
    img = librosa.display.specshow(
        S_db, sr=sr, x_axis="time", y_axis="mel", ax=axes[1]
    )
    axes[1].set_title("Log-Mel Spectrogram")
    fig.colorbar(img, ax=axes[1], format="%+2.0f dB")

    fig.tight_layout()
    return fig
