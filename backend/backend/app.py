from __future__ import annotations

import asyncio
import json
import logging
import os
import subprocess
from contextlib import asynccontextmanager
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any
from uuid import uuid4

import numpy as np
from fastapi import FastAPI, HTTPException, WebSocket, WebSocketDisconnect
from fastapi.middleware.cors import CORSMiddleware

from asr.recognizer import LocalASR
from asr.streaming import StreamingASRSession
from phoneme_scoring.backend import create_backend
from phoneme_scoring.boosting import load_calibrator
from phoneme_scoring.common import ScoringError, normalize_reference
from phoneme_scoring.preprocess import prepare_audio
from phoneme_scoring.service import PronunciationScorer

logger = logging.getLogger(__name__)

AUDIO_FORMAT = "pcm_s16le"
AUDIO_CHANNELS = 1
SAMPLE_RATE = 16_000
SAMPLE_WIDTH_BYTES = 2
MAX_DURATION_SECONDS = 60
MAX_AUDIO_BYTES = SAMPLE_RATE * MAX_DURATION_SECONDS * SAMPLE_WIDTH_BYTES
MAX_CHUNK_BYTES = 128 * 1024
AUDIO_SPEC: dict[str, Any] = {
    "format": AUDIO_FORMAT,
    "channels": AUDIO_CHANNELS,
    "sample_rate": SAMPLE_RATE,
    "sample_width_bytes": SAMPLE_WIDTH_BYTES,
    "max_duration_seconds": MAX_DURATION_SECONDS,
    "max_chunk_bytes": MAX_CHUNK_BYTES,
}
PROJECT_ROOT = Path(__file__).resolve().parents[1]


class WebSocketSessionError(Exception):
    def __init__(self, code: str, message: str, close_code: int = 1003):
        super().__init__(message)
        self.code = code
        self.close_code = close_code


def _detect_container_format(chunk: bytes) -> str | None:
    if len(chunk) >= 12 and chunk[:4] == b"RIFF" and chunk[8:12] == b"WAVE":
        return "WAV"
    if len(chunk) >= 5 and chunk[:5] == b"OggS\x00":
        return "Ogg"
    if len(chunk) >= 4 and chunk[:4] == b"\x1a\x45\xdf\xa3":
        return "WebM/Matroska"
    if len(chunk) >= 4 and chunk[:4] == b"fLaC":
        return "FLAC"
    if len(chunk) >= 3 and chunk[:3] == b"ID3":
        return "MP3"
    return None


def validate_start_config(command: dict[str, Any]) -> None:
    config = command.get("audio", command)
    if not isinstance(config, dict):
        raise WebSocketSessionError(
            "invalid_message",
            "Start command audio field must be a JSON object",
            1003,
        )
    audio_format = config.get("format")
    if audio_format is not None and audio_format != AUDIO_FORMAT:
        raise WebSocketSessionError(
            "unsupported_audio_format",
            f"Unsupported audio format {audio_format!r}; convert to {AUDIO_FORMAT} mono {SAMPLE_RATE} Hz on frontend",
            1003,
        )
    channels = config.get("channels")
    if channels is not None and (isinstance(channels, bool) or channels != AUDIO_CHANNELS):
        raise WebSocketSessionError(
            "unsupported_audio_format",
            f"Audio must be mono ({AUDIO_CHANNELS} channel); downmix on frontend before streaming",
            1003,
        )
    sample_rate = config.get("sample_rate")
    if sample_rate is not None and (isinstance(sample_rate, bool) or sample_rate != SAMPLE_RATE):
        raise WebSocketSessionError(
            "unsupported_audio_format",
            f"Audio sample_rate must be {SAMPLE_RATE} Hz; resample on frontend before streaming",
            1003,
        )


@dataclass
class PracticeSession:
    session_id: str
    exercise_id: str
    asr_session: StreamingASRSession | None
    audio_chunks: list[bytes] = field(default_factory=list)
    audio_bytes: int = 0
    started: bool = False
    closed: bool = False

    def append_chunk(self, chunk: bytes) -> None:
        if not chunk or len(chunk) % SAMPLE_WIDTH_BYTES:
            raise WebSocketSessionError(
                "invalid_audio_chunk",
                "Audio chunks must contain nonempty, complete 16-bit PCM samples",
                1003,
            )
        if self.audio_bytes == 0:
            container = _detect_container_format(chunk)
            if container is not None:
                raise WebSocketSessionError(
                    "unsupported_audio_format",
                    f"Detected {container} container bytes; send raw {AUDIO_FORMAT} mono {SAMPLE_RATE} Hz PCM frames",
                    1003,
                )
        if len(chunk) > MAX_CHUNK_BYTES:
            raise WebSocketSessionError(
                "audio_chunk_too_large",
                f"Audio chunks must not exceed {MAX_CHUNK_BYTES} bytes",
                1009,
            )
        if self.audio_bytes + len(chunk) > MAX_AUDIO_BYTES:
            raise WebSocketSessionError(
                "audio_too_long",
                f"Audio must not exceed {MAX_DURATION_SECONDS} seconds",
                1009,
            )
        self.audio_chunks.append(chunk)
        self.audio_bytes += len(chunk)

    def take_pcm_float32(self) -> np.ndarray:
        raw = b"".join(self.audio_chunks)
        self.audio_chunks.clear()
        return np.frombuffer(raw, dtype="<i2").astype(np.float32) / 32768

    def cleanup(self) -> None:
        self.audio_chunks.clear()
        self.audio_bytes = 0
        self.asr_session = None
        self.closed = True


def _scorer_error_close_code(error_code: str) -> int:
    if error_code in {"model_not_ready", "backend_unavailable"}:
        return 1013
    if error_code in {"invalid_audio", "invalid_reference", "no_speech"}:
        return 1008
    return 1011


@dataclass(frozen=True)
class Settings:
    levels_path: Path = PROJECT_ROOT / "handoff" / "levels.json"
    asr_model_path: Path = PROJECT_ROOT / "models" / "asr" / "vosk-model-small-en-us-0.15"
    calibrator_path: Path = PROJECT_ROOT / "models" / "calibrator.json"
    kaldi_config_path: Path = PROJECT_ROOT / "config" / "kaldi.native.local.json"
    normalize_audio: bool = True
    cors_origins: tuple[str, ...] = (
        "http://localhost:3000",
        "http://127.0.0.1:3000",
        "http://localhost:5173",
        "http://127.0.0.1:5173",
        "http://localhost:8501",
        "http://127.0.0.1:8501",
    )

    @classmethod
    def from_env(cls) -> Settings:
        defaults = cls()

        def path_setting(name: str, default: Path) -> Path:
            return Path(os.environ.get(name, str(default))).expanduser().resolve()

        origins = os.environ.get("SPEECH_CORS_ORIGINS")
        normalize = os.environ.get("SPEECH_NORMALIZE_AUDIO", "1").strip().lower() not in {"0", "false", "no"}
        return cls(
            normalize_audio=normalize,
            levels_path=path_setting("SPEECH_LEVELS_PATH", defaults.levels_path),
            asr_model_path=path_setting("SPEECH_ASR_MODEL_PATH", defaults.asr_model_path),
            calibrator_path=path_setting("SPEECH_CALIBRATOR_PATH", defaults.calibrator_path),
            kaldi_config_path=path_setting("SPEECH_KALDI_CONFIG_PATH", defaults.kaldi_config_path),
            cors_origins=(
                tuple(origin.strip() for origin in origins.split(",") if origin.strip())
                if origins is not None
                else defaults.cors_origins
            ),
        )


def load_exercises(path: Path) -> tuple[dict[str, dict[str, Any]], dict[str, list[str]]]:
    try:
        levels = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as error:
        raise ValueError(f"Unable to load exercise levels from {path}: {error}") from error
    if not isinstance(levels, dict) or not levels:
        raise ValueError("Exercise levels must be a nonempty JSON object")

    exercises: dict[str, dict[str, Any]] = {}
    exercise_ids_by_level: dict[str, list[str]] = {}
    for level, items in levels.items():
        if not isinstance(level, str) or not level or not isinstance(items, list):
            raise ValueError("Each exercise level must map to a list")
        ids: list[str] = []
        for item in items:
            if not isinstance(item, dict):
                raise ValueError(f"Invalid exercise in level {level}")
            exercise_id, text = item.get("id"), item.get("text")
            phonemes = item.get("ref_phones")
            words = text.split() if isinstance(text, str) else []
            if (
                not isinstance(exercise_id, str)
                or not exercise_id
                or exercise_id in exercises
                or not words
                or not isinstance(phonemes, list)
                or len(words) != len(phonemes)
            ):
                raise ValueError(f"Invalid or duplicate exercise in level {level}")
            reference = normalize_reference(
                [{"word": word, "phones": phones} for word, phones in zip(words, phonemes)]
            )
            exercises[exercise_id] = {
                "id": exercise_id,
                "level": level,
                "text": text,
                "reference_words": reference,
            }
            ids.append(exercise_id)
        exercise_ids_by_level[level] = ids
    return exercises, exercise_ids_by_level


def _load_asr(settings: Settings) -> LocalASR:
    return LocalASR(settings.asr_model_path, sample_rate=SAMPLE_RATE)


def _load_scorer(settings: Settings) -> PronunciationScorer:
    calibrator = load_calibrator(settings.calibrator_path)
    acoustic_backend = create_backend(settings.kaldi_config_path)
    return PronunciationScorer(acoustic_backend, calibrator)


def create_app(
    settings: Settings | None = None,
    *,
    asr: Any | None = None,
    scorer: Any | None = None,
) -> FastAPI:
    configured = settings or Settings.from_env()
    exercises, exercise_ids_by_level = load_exercises(configured.levels_path)

    @asynccontextmanager
    async def lifespan(application: FastAPI):
        application.state.component_errors = {}
        if application.state.asr is None:
            try:
                application.state.asr = _load_asr(configured)
            except (FileNotFoundError, ImportError, OSError, RuntimeError, ValueError) as error:
                logger.exception("Unable to initialize the local ASR model")
                application.state.component_errors["asr"] = str(error)
        if application.state.scorer is None:
            try:
                application.state.scorer = _load_scorer(configured)
            except (
                FileNotFoundError,
                ImportError,
                KeyError,
                OSError,
                RuntimeError,
                ScoringError,
                subprocess.SubprocessError,
                ValueError,
            ) as error:
                logger.exception("Unable to initialize pronunciation scoring")
                application.state.component_errors["scorer"] = str(error)
        yield

    application = FastAPI(
        title="Speech Practice Backend",
        description="Streaming local speech recognition and pronunciation scoring.",
        version="1.0.0",
        lifespan=lifespan,
    )
    application.state.asr = asr
    application.state.scorer = scorer
    application.state.exercises = exercises
    application.state.exercise_ids_by_level = exercise_ids_by_level
    application.state.component_errors = {}
    application.state.active_sessions = {}

    application.add_middleware(
        CORSMiddleware,
        allow_origins=list(configured.cors_origins),
        allow_credentials=False,
        allow_methods=["GET"],
        allow_headers=["*"],
    )

    @application.get("/health/live")
    async def health_live() -> dict[str, str]:
        return {"status": "alive"}

    @application.get("/health/ready")
    async def health_ready() -> dict[str, Any]:
        errors = application.state.component_errors
        components = {
            "asr": {"ready": application.state.asr is not None, "error": errors.get("asr")},
            "scorer": {
                "ready": application.state.scorer is not None,
                "error": errors.get("scorer"),
            },
        }
        ready = all(component["ready"] for component in components.values())
        response = {"status": "ready" if ready else "not_ready", "components": components}
        if not ready:
            raise HTTPException(status_code=503, detail=response)
        return response

    @application.get("/api/v1/audio-config")
    async def get_audio_config() -> dict[str, Any]:
        return dict(AUDIO_SPEC)

    @application.get("/api/v1/levels")
    async def list_levels() -> list[dict[str, Any]]:
        return [
            {"level": level, "exercise_count": len(ids)}
            for level, ids in application.state.exercise_ids_by_level.items()
        ]

    @application.get("/api/v1/levels/{level}/exercises")
    async def list_level_exercises(level: str) -> list[dict[str, Any]]:
        if level not in application.state.exercise_ids_by_level:
            raise HTTPException(status_code=404, detail="Level not found")
        return [
            {
                "id": exercise_id,
                "text": application.state.exercises[exercise_id]["text"],
            }
            for exercise_id in application.state.exercise_ids_by_level[level]
        ]

    @application.get("/api/v1/exercises/{exercise_id}")
    async def get_exercise(exercise_id: str) -> dict[str, Any]:
        exercise = application.state.exercises.get(exercise_id)
        if exercise is None:
            raise HTTPException(status_code=404, detail="Exercise not found")
        return {
            "id": exercise["id"],
            "level": exercise["level"],
            "text": exercise["text"],
        }

    @application.websocket("/ws/practice/{exercise_id}")
    async def practice(websocket: WebSocket, exercise_id: str) -> None:
        await websocket.accept()
        exercise = application.state.exercises.get(exercise_id)
        if exercise is None:
            await websocket.send_json(
                {"type": "error", "code": "exercise_not_found", "message": "Exercise not found"}
            )
            await websocket.close(code=1008)
            return

        asr_model = application.state.asr
        pronunciation_scorer = application.state.scorer
        if asr_model is None or pronunciation_scorer is None:
            errors = application.state.component_errors
            missing = []
            for name, instance in (("asr", asr_model), ("scorer", pronunciation_scorer)):
                if instance is None:
                    detail = errors.get(name)
                    missing.append(f"{name} ({detail})" if detail else name)
            await websocket.send_json(
                {
                    "type": "error",
                    "code": "backend_not_ready",
                    "message": f"Backend components not ready: {', '.join(missing)}",
                }
            )
            await websocket.close(code=1013)
            return

        async def send_error(
            code: str,
            message: str,
            close_code: int,
            *,
            extra: dict[str, Any] | None = None,
        ) -> None:
            payload: dict[str, Any] = {"type": "error", "code": code, "message": message}
            if extra:
                payload.update(extra)
            try:
                await websocket.send_json(payload)
                await websocket.close(code=close_code)
            except (WebSocketDisconnect, RuntimeError):
                pass

        practice_session: PracticeSession | None = None
        try:
            practice_session = PracticeSession(
                session_id=uuid4().hex,
                exercise_id=exercise_id,
                asr_session=StreamingASRSession(asr_model),
            )
        except (OSError, RuntimeError, TypeError, ValueError) as error:
            logger.exception("Unable to initialize streaming ASR session")
            await send_error("asr_failed", str(error), 1011)
            return

        application.state.active_sessions[practice_session.session_id] = practice_session
        try:
            await websocket.send_json(
                {
                    "type": "ready",
                    "session_id": practice_session.session_id,
                    "exercise": {
                        "id": exercise["id"],
                        "level": exercise["level"],
                        "text": exercise["text"],
                    },
                    "audio": dict(AUDIO_SPEC),
                }
            )

            while True:
                message = await websocket.receive()
                if message["type"] == "websocket.disconnect":
                    return

                chunk = message.get("bytes")
                if chunk is not None:
                    try:
                        practice_session.append_chunk(chunk)
                    except WebSocketSessionError as error:
                        await send_error(error.code, str(error), error.close_code)
                        return
                    try:
                        transcript = await asyncio.to_thread(
                            practice_session.asr_session.process_chunk, chunk
                        )
                    except (json.JSONDecodeError, OSError, RuntimeError, TypeError, ValueError) as error:
                        logger.exception("ASR failed while processing a WebSocket audio chunk")
                        await send_error("asr_failed", str(error), 1011)
                        return
                    await websocket.send_json(
                        {
                            "type": "transcript",
                            "event": transcript["type"],
                            "text": transcript["text"],
                            **({"segment": transcript["segment"]} if "segment" in transcript else {}),
                        }
                    )
                    continue

                text = message.get("text")
                if text is None:
                    await send_error(
                        "invalid_message",
                        "Send binary audio or a JSON control command",
                        1003,
                    )
                    return
                try:
                    command = json.loads(text)
                except json.JSONDecodeError:
                    await send_error("invalid_message", "Text messages must be valid JSON", 1003)
                    return
                if not isinstance(command, dict):
                    await send_error(
                        "invalid_message",
                        "Control messages must be JSON objects",
                        1003,
                    )
                    return

                command_type = command.get("type")
                if command_type == "start":
                    if practice_session.started or practice_session.audio_bytes > 0:
                        await send_error(
                            "invalid_message",
                            "Start command must be sent at most once before audio chunks",
                            1003,
                        )
                        return
                    try:
                        validate_start_config(command)
                    except WebSocketSessionError as error:
                        await send_error(error.code, str(error), error.close_code)
                        return
                    practice_session.started = True
                    await websocket.send_json(
                        {
                            "type": "started",
                            "session_id": practice_session.session_id,
                            "audio": dict(AUDIO_SPEC),
                        }
                    )
                    continue

                if command_type != "finish":
                    await send_error(
                        "invalid_message",
                        'Supported commands are {"type":"start"} and {"type":"finish"}',
                        1003,
                    )
                    return

                if practice_session.audio_bytes == 0:
                    await send_error(
                        "no_audio",
                        "Send audio before finishing the session",
                        1008,
                    )
                    return

                try:
                    final_transcript = await asyncio.to_thread(practice_session.asr_session.finish)
                except (json.JSONDecodeError, OSError, RuntimeError, TypeError, ValueError) as error:
                    logger.exception("ASR failed while finalizing a WebSocket session")
                    await send_error("asr_failed", str(error), 1011)
                    return
                await websocket.send_json(
                    {"type": "transcript", "event": "final", "text": final_transcript["text"]}
                )

                audio = practice_session.take_pcm_float32()
                if configured.normalize_audio:
                    # Same loudness/edge-silence preparation as the training data.
                    try:
                        audio = await asyncio.to_thread(prepare_audio, audio, SAMPLE_RATE)
                    except ScoringError as error:
                        await send_error(error.code, str(error), _scorer_error_close_code(error.code))
                        return
                try:
                    result = await asyncio.to_thread(
                        pronunciation_scorer.score_pronunciation,
                        audio,
                        SAMPLE_RATE,
                        exercise["reference_words"],
                    )
                except (
                    OSError,
                    RuntimeError,
                    ScoringError,
                    subprocess.SubprocessError,
                    TimeoutError,
                    TypeError,
                    ValueError,
                ) as error:
                    logger.exception("Pronunciation scoring failed for a WebSocket session")
                    await send_error("scoring_failed", str(error), 1011)
                    return

                if isinstance(result, dict) and result.get("status") == "error":
                    error_info = result.get("error") or {}
                    error_code = str(error_info.get("code") or "scoring_failed")
                    error_message = str(error_info.get("message") or "Pronunciation scoring failed")
                    await send_error(
                        error_code,
                        error_message,
                        _scorer_error_close_code(error_code),
                        extra={"result": result},
                    )
                    return

                await websocket.send_json({"type": "pronunciation_result", "result": result})
                await websocket.close(code=1000)
                return
        except WebSocketDisconnect:
            logger.debug("WebSocket disconnected for session %s", practice_session.session_id)
        finally:
            practice_session.cleanup()
            application.state.active_sessions.pop(practice_session.session_id, None)

    return application


app = create_app()
