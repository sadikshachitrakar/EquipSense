"""Audio feature extraction. Must match the layout used in the training notebook."""
from __future__ import annotations

import numpy as np
import librosa

from .config import SAMPLE_RATE, CLIP_DURATION_SEC, N_MFCC, N_FEATURES


def extract_features(file_path: str) -> np.ndarray:
    """Extract a fixed-length 74-dim feature vector from a WAV file.

    Layout (must mirror the training notebook):
      mfcc(20) + chroma(12) + spec_centroid(1) + spec_bandwidth(1)
      + spec_rolloff(1) + zcr(1) + rms(1)  = 37 features
      ...each summarised by [mean, std] -> 74-dim vector.
    """
    audio, sr = librosa.load(file_path, sr=SAMPLE_RATE, duration=CLIP_DURATION_SEC)
    if audio.size == 0:
        raise ValueError("Empty audio clip.")

    blocks = [
        librosa.feature.mfcc(y=audio, sr=sr, n_mfcc=N_MFCC),
        librosa.feature.chroma_stft(y=audio, sr=sr),
        librosa.feature.spectral_centroid(y=audio, sr=sr),
        librosa.feature.spectral_bandwidth(y=audio, sr=sr),
        librosa.feature.spectral_rolloff(y=audio, sr=sr),
        librosa.feature.zero_crossing_rate(audio),
        librosa.feature.rms(y=audio),
    ]

    summary = []
    for b in blocks:
        summary.append(np.mean(b, axis=1))
        summary.append(np.std(b, axis=1))

    vec = np.concatenate(summary).astype(np.float32)
    if vec.shape[0] != N_FEATURES:
        raise RuntimeError(
            f"Feature length mismatch: got {vec.shape[0]}, expected {N_FEATURES}."
        )
    return vec
