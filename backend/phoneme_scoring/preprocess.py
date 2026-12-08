"""Preprocessing for audio recorded in the app.

Mirrors the preprocessing applied to the training data (scripts/08_preprocess_audio.py,
PREPROCESS_VERSION ``handoff-16k-rms25-peak1-edge500-v1``) so the scorer sees the same
loudness and edge silence it was calibrated on:

1. remove DC offset;
2. keep at most ``MAX_EDGE_SIL`` seconds of silence at the start and end
   (silence = frames more than ``VAD_DB`` dB below the loudest frame);
3. apply gain so RMS = ``TARGET_RMS_DB`` dBFS without the peak exceeding ``PEAK_CEIL_DB`` dBFS.
"""
from __future__ import annotations

import numpy as np

from .common import ScoringError

SAMPLE_RATE = 16_000
TARGET_RMS_DB = -25.0
PEAK_CEIL_DB = -1.0
MAX_EDGE_SIL = 0.5
VAD_DB = 35.0
WIN, HOP = 0.025, 0.010
# Same floor the scorer uses to reject "no usable signal energy".
NO_SPEECH_STD = 10 ** (-65 / 20)


def _db(value: float) -> float:
    return float(20 * np.log10(value + 1e-10))


def _frame_db(x: np.ndarray, sample_rate: int) -> np.ndarray:
    n, h = int(WIN * sample_rate), int(HOP * sample_rate)
    if len(x) < n:
        x = np.pad(x, (0, n - len(x)))
    frames = 1 + (len(x) - n) // h
    idx = np.arange(n)[None, :] + h * np.arange(frames)[:, None]
    return 20 * np.log10(np.sqrt((x[idx] ** 2).mean(1)) + 1e-12)


def prepare_audio(audio, sample_rate: int = SAMPLE_RATE) -> np.ndarray:
    """Return float32 mono audio prepared like the training data.

    Raises ScoringError("invalid_audio") for unusable input and ScoringError("no_speech")
    when the recording carries no usable signal energy.
    """
    if sample_rate != SAMPLE_RATE:
        raise ScoringError("invalid_audio", f"Audio must be {SAMPLE_RATE} Hz before preparation")
    x = np.asarray(audio, dtype=np.float64)
    if x.ndim != 1 or x.size == 0 or not np.isfinite(x).all():
        raise ScoringError("invalid_audio", "Use finite mono audio with at least one sample")

    x = x - x.mean()
    if np.std(x) < NO_SPEECH_STD:
        raise ScoringError("no_speech", "No usable signal energy")

    frame_db = _frame_db(x, sample_rate)
    voiced = np.where(frame_db > frame_db.max() - VAD_DB)[0]
    start_s = voiced[0] * HOP
    end_s = voiced[-1] * HOP + WIN
    start = max(0, int((start_s - MAX_EDGE_SIL) * sample_rate))
    end = min(len(x), int((end_s + MAX_EDGE_SIL) * sample_rate))
    y = x[start:end]

    rms, peak = float(np.sqrt((y ** 2).mean())), float(np.abs(y).max())
    gain_db = min(TARGET_RMS_DB - _db(rms), PEAK_CEIL_DB - _db(peak))
    return (y * 10 ** (gain_db / 20)).astype(np.float32)
