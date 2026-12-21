"""
Sarvam AI Speech-to-Text service for Cortex Analytics.

Sends only the user's recorded audio and STT parameters to Sarvam AI.
Never stores audio permanently, never logs audio/transcripts/API keys,
and never sends database records or candidate PII to Sarvam.
"""

import os
from pathlib import Path
from typing import Any

import requests
from dotenv import load_dotenv

load_dotenv(Path(__file__).parent / ".env")

SARVAM_STT_URL = "https://api.sarvam.ai/speech-to-text"
DEFAULT_SARVAM_MODEL = "saaras:v4"
MAX_AUDIO_BYTES = 5 * 1024 * 1024  # 5 MB cap (covers <= 30s browser audio easily)
MIN_AUDIO_BYTES = 256
REQUEST_TIMEOUT_SECONDS = 25

ALLOWED_AUDIO_EXTENSIONS = {
    ".webm", ".ogg", ".opus", ".wav", ".mp3", ".m4a", ".mp4", ".aac", ".flac",
}

ALLOWED_MIME_PREFIXES = (
    "audio/webm",
    "video/webm",
    "audio/ogg",
    "audio/opus",
    "audio/wav",
    "audio/wave",
    "audio/x-wav",
    "audio/mpeg",
    "audio/mp3",
    "audio/mp4",
    "audio/x-m4a",
    "audio/aac",
    "audio/flac",
    "application/octet-stream",
)


class SpeechConfigError(RuntimeError):
    """Raised when Sarvam AI API credentials are missing."""


class SpeechValidationError(ValueError):
    """Raised when uploaded audio fails format or size validation."""


class SpeechTranscriptionError(RuntimeError):
    """Raised when Sarvam AI transcription fails or times out."""


def _normalize_mime(content_type: str | None, filename: str | None) -> str:
    ct = (content_type or "").split(";", 1)[0].strip().lower()
    if ct and any(ct.startswith(p) for p in ALLOWED_MIME_PREFIXES):
        return "audio/webm" if ct == "video/webm" else ct

    ext = Path(filename or "").suffix.lower()
    ext_map = {
        ".webm": "audio/webm",
        ".ogg": "audio/ogg",
        ".opus": "audio/opus",
        ".wav": "audio/wav",
        ".mp3": "audio/mpeg",
        ".m4a": "audio/mp4",
        ".mp4": "audio/mp4",
        ".aac": "audio/aac",
        ".flac": "audio/flac",
    }
    if ext in ext_map:
        return ext_map[ext]
    raise SpeechValidationError(
        "Unsupported audio format. Please record using WebM, OGG, WAV, MP3, or M4A."
    )


def transcribe_audio(
    audio_bytes: bytes,
    filename: str = "recording.webm",
    content_type: str | None = "audio/webm",
) -> dict[str, Any]:
    """
    Validate recorded audio bytes and transcribe via Sarvam AI Speech-to-Text REST API.
    Supports English, Telugu, and mixed Telugu-English via language_code='unknown' (auto-detect).
    """
    api_key = (os.getenv("SARVAM_API_KEY") or "").strip()
    if not api_key:
        raise SpeechConfigError(
            "Sarvam AI speech-to-text is not configured. Set SARVAM_API_KEY in the backend .env."
        )

    if not audio_bytes or len(audio_bytes) < MIN_AUDIO_BYTES:
        raise SpeechValidationError("Recording is empty or too short. Please speak and try again.")
    if len(audio_bytes) > MAX_AUDIO_BYTES:
        raise SpeechValidationError(
            f"Audio file exceeds the {MAX_AUDIO_BYTES // (1024 * 1024)} MB limit."
        )

    safe_name = Path(filename or "recording.webm").name or "recording.webm"
    ext = Path(safe_name).suffix.lower()
    if ext and ext not in ALLOWED_AUDIO_EXTENSIONS:
        raise SpeechValidationError("Unsupported audio file extension.")

    mime_type = _normalize_mime(content_type, safe_name)
    model = (os.getenv("SARVAM_STT_MODEL") or DEFAULT_SARVAM_MODEL).strip()
    language_code = (os.getenv("SARVAM_STT_LANGUAGE") or "unknown").strip()

    headers = {
        "api-subscription-key": api_key,
    }
    data = {
        "model": model,
        "language_code": language_code,
    }
    if model.startswith("saaras:v3") or model.startswith("saaras:v4"):
        data["mode"] = "transcribe"

    files = {
        "file": (safe_name, audio_bytes, mime_type),
    }

    try:
        resp = requests.post(
            SARVAM_STT_URL,
            headers=headers,
            data=data,
            files=files,
            timeout=REQUEST_TIMEOUT_SECONDS,
        )
    except requests.Timeout as exc:
        raise SpeechTranscriptionError(
            "Speech transcription timed out. Please try a shorter recording."
        ) from exc
    except requests.RequestException as exc:
        raise SpeechTranscriptionError(
            "Network error while contacting the speech-to-text service."
        ) from exc

    if resp.status_code in (401, 403):
        raise SpeechConfigError("Sarvam AI authentication failed. Check SARVAM_API_KEY.")
    if resp.status_code == 413:
        raise SpeechValidationError("Recording is too large for the speech-to-text service.")
    if not resp.ok:
        raise SpeechTranscriptionError(
            "Unable to transcribe the audio. Please try again."
        )

    try:
        payload = resp.json()
    except ValueError as exc:
        raise SpeechTranscriptionError("Invalid response from speech-to-text service.") from exc

    transcript = (payload.get("transcript") or "").strip()
    if not transcript:
        raise SpeechValidationError(
            "No speech was detected in the recording. Please try again."
        )

    return {
        "success": True,
        "transcript": transcript,
        "language_code": payload.get("language_code"),
    }
