from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
from fastapi.testclient import TestClient

from backend.app import MAX_AUDIO_BYTES, MAX_CHUNK_BYTES, Settings, create_app
from phoneme_scoring import PronunciationScorer
from phoneme_scoring.model import RidgeCalibrator
from test_scoring import fixture_artifact, fixture_evidence


class FakeStreamingSession:
    def __init__(self, _asr):
        self.chunks: list[bytes] = []
        self.finished = False

    def process_chunk(self, chunk: bytes):
        self.chunks.append(chunk)
        if len(self.chunks) == 2:
            return {"type": "final_segment", "text": "hello", "segment": "hello"}
        return {"type": "partial", "text": f"chunk-{len(self.chunks)}"}

    def finish(self):
        self.finished = True
        return {"type": "final", "text": f"final-{len(self.chunks)}"}


class FakeScorer:
    def __init__(self, response=None, error: Exception | None = None):
        self.calls: list[tuple[np.ndarray, int, list[dict]]] = []
        self.response = response
        self.error = error

    @property
    def call(self):
        return self.calls[-1] if self.calls else None

    def score_pronunciation(self, audio, sample_rate, reference_words):
        self.calls.append((audio.copy(), sample_rate, reference_words))
        if self.error is not None:
            raise self.error
        if self.response is not None:
            return self.response
        return {
            "status": "ok",
            "phoneme_accuracy_summary": 90.0,
            "words": [],
            "error": None,
        }


class FailingStreamingSession(FakeStreamingSession):
    def __init__(self, _asr, *, fail_on: str):
        super().__init__(_asr)
        self.fail_on = fail_on

    def process_chunk(self, chunk: bytes):
        if self.fail_on == "chunk":
            raise RuntimeError("Vosk chunk error")
        return super().process_chunk(chunk)

    def finish(self):
        if self.fail_on == "finish":
            raise RuntimeError("Vosk finish error")
        return super().finish()


class FixtureAcousticBackend:
    extractor_id = "synthetic-test-only"

    def extract(self, audio, words):
        return fixture_evidence(audio, words)


class BackendTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.levels_path = Path(self.temp.name) / "levels.json"
        self.levels_path.write_text(
            json.dumps(
                {
                    "Easy": [
                        {
                            "id": "E0001",
                            "text": "HELLO WORLD",
                            "ref_phones": [["HH", "AH", "L", "OW"], ["W", "ER", "L", "D"]],
                        },
                        {
                            "id": "E0002",
                            "text": "BYE",
                            "ref_phones": [["B", "AY"]],
                        },
                    ]
                }
            ),
            encoding="utf-8",
        )
        self.scorer = FakeScorer()
        self.app = create_app(
            Settings(levels_path=self.levels_path, normalize_audio=False),
            asr=object(),
            scorer=self.scorer,
        )

    def test_rest_lists_levels_audio_config_and_hides_internal_phoneme_targets(self):
        with TestClient(self.app) as client:
            self.assertEqual(client.get("/health/live").json(), {"status": "alive"})
            self.assertEqual(client.get("/health/ready").json()["status"], "ready")
            self.assertEqual(
                client.get("/api/v1/audio-config").json(),
                {
                    "format": "pcm_s16le",
                    "channels": 1,
                    "sample_rate": 16000,
                    "sample_width_bytes": 2,
                    "max_duration_seconds": 60,
                    "max_chunk_bytes": 128 * 1024,
                },
            )
            self.assertEqual(
                client.get("/api/v1/levels").json(),
                [{"level": "Easy", "exercise_count": 2}],
            )
            response = client.get("/api/v1/levels/Easy/exercises")
            self.assertEqual(
                response.json(),
                [
                    {"id": "E0001", "text": "HELLO WORLD"},
                    {"id": "E0002", "text": "BYE"},
                ],
            )
            self.assertNotIn("ref_phones", response.text)
            self.assertEqual(client.get("/api/v1/exercises/E0001").json()["text"], "HELLO WORLD")
            self.assertEqual(client.get("/api/v1/exercises/missing").status_code, 404)

    def test_websocket_streams_partial_final_segment_final_and_scores_full_audio(self):
        first_chunk = np.array([-32768, 0], dtype="<i2").tobytes()
        second_chunk = np.array([16384, 32767], dtype="<i2").tobytes()
        with patch("backend.app.StreamingASRSession", FakeStreamingSession):
            with TestClient(self.app) as client:
                with client.websocket_connect("/ws/practice/E0001") as websocket:
                    ready = websocket.receive_json()
                    self.assertEqual(ready["type"], "ready")
                    self.assertTrue(ready["session_id"])
                    self.assertEqual(ready["audio"]["format"], "pcm_s16le")
                    self.assertEqual(ready["audio"]["channels"], 1)
                    self.assertEqual(ready["audio"]["sample_rate"], 16000)
                    self.assertEqual(len(self.app.state.active_sessions), 1)

                    websocket.send_text(
                        json.dumps(
                            {
                                "type": "start",
                                "audio": {
                                    "format": "pcm_s16le",
                                    "channels": 1,
                                    "sample_rate": 16000,
                                },
                            }
                        )
                    )
                    started = websocket.receive_json()
                    self.assertEqual(started["type"], "started")
                    self.assertEqual(started["session_id"], ready["session_id"])

                    websocket.send_bytes(first_chunk)
                    self.assertEqual(
                        websocket.receive_json(),
                        {"type": "transcript", "event": "partial", "text": "chunk-1"},
                    )
                    websocket.send_bytes(second_chunk)
                    self.assertEqual(
                        websocket.receive_json(),
                        {
                            "type": "transcript",
                            "event": "final_segment",
                            "text": "hello",
                            "segment": "hello",
                        },
                    )

                    websocket.send_text(json.dumps({"type": "finish"}))
                    self.assertEqual(
                        websocket.receive_json(),
                        {"type": "transcript", "event": "final", "text": "final-2"},
                    )
                    result = websocket.receive_json()
                    self.assertEqual(result["type"], "pronunciation_result")
                    self.assertEqual(result["result"]["status"], "ok")
                    self.assertEqual(websocket.receive()["code"], 1000)

        self.assertEqual(self.app.state.active_sessions, {})
        audio, sample_rate, reference = self.scorer.call
        np.testing.assert_allclose(
            audio,
            np.array([-1.0, 0.0, 0.5, 32767 / 32768], dtype=np.float32),
        )
        self.assertEqual(sample_rate, 16000)
        self.assertEqual(
            reference,
            [
                {"word": "HELLO", "phones": ["HH", "AH", "L", "OW"]},
                {"word": "WORLD", "phones": ["W", "ER", "L", "D"]},
            ],
        )

    def test_concurrent_sessions_keep_audio_transcript_and_target_isolated(self):
        chunk_a = np.array([1000, 2000], dtype="<i2").tobytes()
        chunk_b1 = np.array([-4000, -3000], dtype="<i2").tobytes()
        chunk_b2 = np.array([-2000, -1000], dtype="<i2").tobytes()
        with patch("backend.app.StreamingASRSession", FakeStreamingSession):
            with TestClient(self.app) as client:
                with (
                    client.websocket_connect("/ws/practice/E0001") as ws_a,
                    client.websocket_connect("/ws/practice/E0002") as ws_b,
                ):
                    ready_a = ws_a.receive_json()
                    ready_b = ws_b.receive_json()
                    self.assertNotEqual(ready_a["session_id"], ready_b["session_id"])
                    self.assertEqual(len(self.app.state.active_sessions), 2)

                    ws_a.send_bytes(chunk_a)
                    ws_b.send_bytes(chunk_b1)
                    self.assertEqual(ws_a.receive_json()["text"], "chunk-1")
                    self.assertEqual(ws_b.receive_json()["text"], "chunk-1")

                    ws_b.send_bytes(chunk_b2)
                    self.assertEqual(ws_b.receive_json()["event"], "final_segment")

                    ws_a.send_text(json.dumps({"type": "finish"}))
                    self.assertEqual(ws_a.receive_json()["text"], "final-1")
                    self.assertEqual(ws_a.receive_json()["type"], "pronunciation_result")

                    ws_b.send_text(json.dumps({"type": "finish"}))
                    self.assertEqual(ws_b.receive_json()["text"], "final-2")
                    self.assertEqual(ws_b.receive_json()["type"], "pronunciation_result")

        self.assertEqual(self.app.state.active_sessions, {})
        self.assertEqual(len(self.scorer.calls), 2)
        audio_a, _, ref_a = self.scorer.calls[0]
        audio_b, _, ref_b = self.scorer.calls[1]
        np.testing.assert_allclose(audio_a, np.array([1000 / 32768, 2000 / 32768], dtype=np.float32))
        np.testing.assert_allclose(
            audio_b,
            np.array([-4000 / 32768, -3000 / 32768, -2000 / 32768, -1000 / 32768], dtype=np.float32),
        )
        self.assertEqual([w["word"] for w in ref_a], ["HELLO", "WORLD"])
        self.assertEqual([w["word"] for w in ref_b], ["BYE"])

    def test_websocket_rejects_invalid_audio_and_cleans_up_session(self):
        invalid_cases = [
            ("empty_chunk", b"", "invalid_audio_chunk", 1003),
            ("incomplete_pcm", b"\x00", "invalid_audio_chunk", 1003),
            ("wav_container", b"RIFF\x24\x00\x00\x00WAVEfmt ", "unsupported_audio_format", 1003),
            ("webm_container", b"\x1a\x45\xdf\xa3\x00\x00", "unsupported_audio_format", 1003),
            ("chunk_too_large", b"\x00\x00" * (MAX_CHUNK_BYTES // 2 + 1), "audio_chunk_too_large", 1009),
        ]
        with patch("backend.app.StreamingASRSession", FakeStreamingSession):
            with TestClient(self.app) as client:
                for label, payload, expected_code, expected_close in invalid_cases:
                    with self.subTest(case=label):
                        with client.websocket_connect("/ws/practice/E0001") as websocket:
                            websocket.receive_json()
                            websocket.send_bytes(payload)
                            error_msg = websocket.receive_json()
                            self.assertEqual(error_msg["type"], "error")
                            self.assertEqual(error_msg["code"], expected_code)
                            self.assertEqual(websocket.receive()["code"], expected_close)
                        self.assertEqual(self.app.state.active_sessions, {})
        self.assertEqual(self.scorer.calls, [])

    def test_websocket_rejects_audio_exceeding_max_duration(self):
        full_chunk = b"\x01\x00" * (MAX_CHUNK_BYTES // 2)
        n_full_chunks = MAX_AUDIO_BYTES // MAX_CHUNK_BYTES
        remainder = MAX_AUDIO_BYTES % MAX_CHUNK_BYTES
        with patch("backend.app.StreamingASRSession", FakeStreamingSession):
            with TestClient(self.app) as client:
                with client.websocket_connect("/ws/practice/E0001") as websocket:
                    websocket.receive_json()
                    for _ in range(n_full_chunks):
                        websocket.send_bytes(full_chunk)
                        websocket.receive_json()
                    if remainder:
                        websocket.send_bytes(b"\x01\x00" * (remainder // 2))
                        websocket.receive_json()
                    websocket.send_bytes(b"\x01\x00")
                    error_msg = websocket.receive_json()
                    self.assertEqual(error_msg["code"], "audio_too_long")
                    self.assertEqual(websocket.receive()["code"], 1009)
        self.assertEqual(self.app.state.active_sessions, {})
        self.assertEqual(self.scorer.calls, [])

    def test_websocket_rejects_invalid_start_config_and_invalid_control_messages(self):
        cases = [
            (
                "wrong_sample_rate",
                json.dumps({"type": "start", "sample_rate": 44100}),
                "unsupported_audio_format",
            ),
            (
                "stereo_channels",
                json.dumps({"type": "start", "channels": 2}),
                "unsupported_audio_format",
            ),
            (
                "compressed_format",
                json.dumps({"type": "start", "format": "webm"}),
                "unsupported_audio_format",
            ),
            ("malformed_json", "{not-json", "invalid_message"),
            ("unsupported_command", json.dumps({"type": "pause"}), "invalid_message"),
        ]
        with patch("backend.app.StreamingASRSession", FakeStreamingSession):
            with TestClient(self.app) as client:
                for label, payload, expected_code in cases:
                    with self.subTest(case=label):
                        with client.websocket_connect("/ws/practice/E0001") as websocket:
                            websocket.receive_json()
                            websocket.send_text(payload)
                            error_msg = websocket.receive_json()
                            self.assertEqual(error_msg["type"], "error")
                            self.assertEqual(error_msg["code"], expected_code)
                            self.assertEqual(websocket.receive()["code"], 1003)
                        self.assertEqual(self.app.state.active_sessions, {})

    def test_websocket_handles_empty_session_and_disconnect_without_scoring(self):
        with patch("backend.app.StreamingASRSession", FakeStreamingSession):
            with TestClient(self.app) as client:
                with client.websocket_connect("/ws/practice/E0001") as websocket:
                    websocket.receive_json()
                    websocket.send_text(json.dumps({"type": "finish"}))
                    error_msg = websocket.receive_json()
                    self.assertEqual(error_msg["code"], "no_audio")
                    self.assertEqual(websocket.receive()["code"], 1008)
                self.assertEqual(self.app.state.active_sessions, {})

                with client.websocket_connect("/ws/practice/E0001") as websocket:
                    websocket.receive_json()
                    websocket.send_bytes(b"\x10\x00\x20\x00")
                    self.assertEqual(websocket.receive_json()["event"], "partial")
                    self.assertEqual(len(self.app.state.active_sessions), 1)
                self.assertEqual(self.app.state.active_sessions, {})

        self.assertEqual(self.scorer.calls, [])

    def test_websocket_reports_missing_exercise_and_unready_backend(self):
        with TestClient(self.app) as client:
            with client.websocket_connect("/ws/practice/MISSING") as websocket:
                error_msg = websocket.receive_json()
                self.assertEqual(error_msg["code"], "exercise_not_found")
                self.assertEqual(websocket.receive()["code"], 1008)

        unready_app = create_app(
            Settings(
                levels_path=self.levels_path,
                asr_model_path=Path(self.temp.name) / "missing-asr",
                calibrator_path=Path(self.temp.name) / "missing-calibrator.json",
                kaldi_config_path=Path(self.temp.name) / "missing-kaldi.json",
            )
        )
        with TestClient(unready_app) as client:
            ready_resp = client.get("/health/ready")
            self.assertEqual(ready_resp.status_code, 503)
            self.assertEqual(ready_resp.json()["detail"]["status"], "not_ready")
            with client.websocket_connect("/ws/practice/E0001") as websocket:
                error_msg = websocket.receive_json()
                self.assertEqual(error_msg["code"], "backend_not_ready")
                self.assertIn("asr", error_msg["message"])
                self.assertIn("scorer", error_msg["message"])
                self.assertEqual(websocket.receive()["code"], 1013)

    def test_websocket_reports_asr_and_scorer_failures_and_cleans_up(self):
        pcm_chunk = np.array([1000, -1000, 2000, -2000], dtype="<i2").tobytes()

        with patch(
            "backend.app.StreamingASRSession",
            lambda asr: FailingStreamingSession(asr, fail_on="chunk"),
        ):
            with TestClient(self.app) as client:
                with client.websocket_connect("/ws/practice/E0001") as websocket:
                    websocket.receive_json()
                    websocket.send_bytes(pcm_chunk)
                    error_msg = websocket.receive_json()
                    self.assertEqual(error_msg["code"], "asr_failed")
                    self.assertEqual(websocket.receive()["code"], 1011)
        self.assertEqual(self.app.state.active_sessions, {})

        with patch(
            "backend.app.StreamingASRSession",
            lambda asr: FailingStreamingSession(asr, fail_on="finish"),
        ):
            with TestClient(self.app) as client:
                with client.websocket_connect("/ws/practice/E0001") as websocket:
                    websocket.receive_json()
                    websocket.send_bytes(pcm_chunk)
                    websocket.receive_json()
                    websocket.send_text(json.dumps({"type": "finish"}))
                    error_msg = websocket.receive_json()
                    self.assertEqual(error_msg["code"], "asr_failed")
                    self.assertEqual(websocket.receive()["code"], 1011)
        self.assertEqual(self.app.state.active_sessions, {})

        error_scorer_app = create_app(
            Settings(levels_path=self.levels_path, normalize_audio=False),
            asr=object(),
            scorer=FakeScorer(
                response={
                    "status": "error",
                    "method_version": "gop-hgb-mae-v2",
                    "phoneme_accuracy_summary": None,
                    "words": [],
                    "preprocessing": None,
                    "warnings": [],
                    "error": {"code": "no_speech", "message": "No usable signal energy"},
                }
            ),
        )
        with patch("backend.app.StreamingASRSession", FakeStreamingSession):
            with TestClient(error_scorer_app) as client:
                with client.websocket_connect("/ws/practice/E0001") as websocket:
                    websocket.receive_json()
                    websocket.send_bytes(pcm_chunk)
                    websocket.receive_json()
                    websocket.send_text(json.dumps({"type": "finish"}))
                    self.assertEqual(websocket.receive_json()["event"], "final")
                    error_msg = websocket.receive_json()
                    self.assertEqual(error_msg["type"], "error")
                    self.assertEqual(error_msg["code"], "no_speech")
                    self.assertEqual(error_msg["result"]["status"], "error")
                    self.assertEqual(websocket.receive()["code"], 1008)
        self.assertEqual(error_scorer_app.state.active_sessions, {})

        raising_scorer_app = create_app(
            Settings(levels_path=self.levels_path, normalize_audio=False),
            asr=object(),
            scorer=FakeScorer(error=RuntimeError("Kaldi crashed")),
        )
        with patch("backend.app.StreamingASRSession", FakeStreamingSession):
            with TestClient(raising_scorer_app) as client:
                with client.websocket_connect("/ws/practice/E0001") as websocket:
                    websocket.receive_json()
                    websocket.send_bytes(pcm_chunk)
                    websocket.receive_json()
                    websocket.send_text(json.dumps({"type": "finish"}))
                    self.assertEqual(websocket.receive_json()["event"], "final")
                    error_msg = websocket.receive_json()
                    self.assertEqual(error_msg["code"], "scoring_failed")
                    self.assertEqual(websocket.receive()["code"], 1011)
        self.assertEqual(raising_scorer_app.state.active_sessions, {})

    def test_websocket_runs_pronunciation_scorer_with_complete_recording(self):
        scorer = PronunciationScorer(
            FixtureAcousticBackend(),
            RidgeCalibrator(fixture_artifact()),
        )
        app = create_app(
            Settings(levels_path=self.levels_path, normalize_audio=False),
            asr=object(),
            scorer=scorer,
        )
        samples = np.arange(16_000) / 16_000
        pcm_audio = (0.1 * np.sin(2 * np.pi * 220 * samples) * 32767).astype("<i2")
        with patch("backend.app.StreamingASRSession", FakeStreamingSession):
            with TestClient(app) as client:
                with client.websocket_connect("/ws/practice/E0001") as websocket:
                    websocket.receive_json()
                    websocket.send_bytes(pcm_audio.tobytes())
                    websocket.receive_json()
                    websocket.send_text(json.dumps({"type": "finish"}))
                    websocket.receive_json()
                    response = websocket.receive_json()

        self.assertEqual(response["type"], "pronunciation_result")
        self.assertEqual(response["result"]["status"], "ok")
        self.assertEqual(response["result"]["phoneme_accuracy_summary"], 80.0)
        self.assertEqual(
            [word["word"] for word in response["result"]["words"]],
            ["HELLO", "WORLD"],
        )
        self.assertEqual(
            [phone["target"] for word in response["result"]["words"] for phone in word["phones"]],
            ["HH", "AH", "L", "OW", "W", "ER", "L", "D"],
        )
        self.assertEqual(app.state.active_sessions, {})


if __name__ == "__main__":
    unittest.main()
