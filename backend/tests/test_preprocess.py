from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
from fastapi.testclient import TestClient

from backend.app import Settings, create_app
from phoneme_scoring.common import ScoringError
from phoneme_scoring.preprocess import PEAK_CEIL_DB, TARGET_RMS_DB, prepare_audio
from test_backend import FakeScorer, FakeStreamingSession

SR = 16_000


def db(v: float) -> float:
    return 20 * np.log10(v + 1e-10)


def speech_like(amplitude: float, lead: float = 1.0, voiced: float = 1.5, trail: float = 1.0, dc: float = 0.0):
    t = np.arange(int(voiced * SR)) / SR
    tone = amplitude * np.sin(2 * np.pi * 200 * t) * (0.6 + 0.4 * np.sin(2 * np.pi * 3 * t))
    return np.r_[np.zeros(int(lead * SR)), tone, np.zeros(int(trail * SR))] + dc


class PrepareAudioTests(unittest.TestCase):
    def test_quiet_recording_is_brought_to_training_loudness(self):
        y = prepare_audio(speech_like(0.01), SR)
        self.assertEqual(y.dtype, np.float32)
        self.assertAlmostEqual(db(np.sqrt((y.astype(float) ** 2).mean())), TARGET_RMS_DB, delta=0.1)
        self.assertLessEqual(db(np.abs(y).max()), PEAK_CEIL_DB + 0.01)

    def test_loud_recording_is_limited_by_peak_ceiling(self):
        y = prepare_audio(speech_like(0.99), SR)
        self.assertLessEqual(db(np.abs(y).max()), PEAK_CEIL_DB + 0.01)

    def test_edge_silence_is_limited_to_half_a_second(self):
        x = speech_like(0.1, lead=1.0, voiced=1.5, trail=1.0)
        y = prepare_audio(x, SR)
        self.assertLess(len(y), len(x))
        self.assertAlmostEqual(len(y) / SR, 0.5 + 1.5 + 0.5, delta=0.1)

    def test_short_edge_silence_is_untouched(self):
        x = speech_like(0.1, lead=0.2, voiced=1.0, trail=0.2)
        self.assertAlmostEqual(len(prepare_audio(x, SR)) / SR, len(x) / SR, delta=0.05)

    def test_dc_offset_is_removed(self):
        y = prepare_audio(speech_like(0.05, dc=0.05), SR).astype(float)
        self.assertLess(abs(y.mean()), 0.01)

    def test_silence_is_rejected_instead_of_amplified(self):
        with self.assertRaises(ScoringError) as ctx:
            prepare_audio(np.zeros(SR), SR)
        self.assertEqual(ctx.exception.code, "no_speech")

    def test_invalid_input_is_rejected(self):
        for bad in (np.array([]), np.array([np.nan, 0.1]), np.zeros((2, 2))):
            with self.assertRaises(ScoringError) as ctx:
                prepare_audio(bad, SR)
            self.assertEqual(ctx.exception.code, "invalid_audio")
        with self.assertRaises(ScoringError):
            prepare_audio(np.ones(10), 8000)

    def test_does_not_modify_input(self):
        x = speech_like(0.05)
        before = x.copy()
        prepare_audio(x, SR)
        np.testing.assert_array_equal(x, before)


class WebSocketNormalizationTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        levels = Path(self.temp.name) / "levels.json"
        levels.write_text(
            json.dumps({"Easy": [{"id": "E0001", "text": "BYE", "ref_phones": [["B", "AY"]]}]}),
            encoding="utf-8",
        )
        self.levels = levels
        self.scorer = FakeScorer()

    def _run(self, pcm: np.ndarray, **settings):
        app = create_app(Settings(levels_path=self.levels, **settings), asr=object(), scorer=self.scorer)
        data = (np.clip(pcm, -1, 1) * 32767).astype("<i2").tobytes()
        messages = []
        with patch("backend.app.StreamingASRSession", FakeStreamingSession):
            with TestClient(app) as client:
                with client.websocket_connect("/ws/practice/E0001") as ws:
                    ws.receive_json()
                    for i in range(0, len(data), 32_000):
                        ws.send_bytes(data[i : i + 32_000])
                        ws.receive_json()
                    ws.send_text(json.dumps({"type": "finish"}))
                    messages.append(ws.receive_json())  # final transcript
                    messages.append(ws.receive_json())  # result or error
        return messages

    def test_scorer_receives_normalized_audio_by_default(self):
        messages = self._run(speech_like(0.01))
        self.assertEqual(messages[1]["type"], "pronunciation_result")
        audio, sample_rate, _ = self.scorer.call
        self.assertEqual(sample_rate, SR)
        self.assertAlmostEqual(db(np.sqrt((audio.astype(float) ** 2).mean())), TARGET_RMS_DB, delta=0.2)
        self.assertLess(len(audio), len(speech_like(0.01)))

    def test_normalization_can_be_disabled(self):
        pcm = speech_like(0.01)
        self._run(pcm, normalize_audio=False)
        audio, _, _ = self.scorer.call
        self.assertEqual(len(audio), len(pcm))

    def test_silent_recording_returns_no_speech_error_without_scoring(self):
        messages = self._run(np.zeros(SR))
        self.assertEqual(messages[1]["type"], "error")
        self.assertEqual(messages[1]["code"], "no_speech")
        self.assertEqual(self.scorer.calls, [])


if __name__ == "__main__":
    unittest.main()
