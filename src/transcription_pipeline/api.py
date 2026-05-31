from __future__ import annotations

import tempfile
from pathlib import Path
from typing import Any

import uvicorn
from fastapi import FastAPI, File, HTTPException, Query, UploadFile, status

from transcription_pipeline.pipeline import TranscriptionPipeline
from transcription_pipeline.providers import build_provider


ALLOWED_MIME_TYPES = {
    "audio/aac",
    "audio/flac",
    "audio/m4a",
    "audio/mp4",
    "audio/mpeg",
    "audio/ogg",
    "audio/wav",
    "audio/wave",
    "audio/webm",
    "audio/x-m4a",
    "audio/x-wav",
    "audio/vnd.wave",
    "application/ogg",
}


app = FastAPI(
    title="Transcription Pipeline",
    version="0.1.0",
    description="Simple API for converting uploaded audio into processed transcript JSON.",
)


@app.get("/health")
def health() -> dict[str, str]:
    return {"status": "ok"}


@app.post("/transcribe")
def transcribe_audio(
    file: UploadFile = File(...),
    provider: str = Query("mock", enum=["mock", "whisper"]),
    model: str = Query("base"),
) -> dict[str, Any]:
    mime_type = _validate_audio_upload(file)
    suffix = Path(file.filename or "audio.wav").suffix or ".wav"
    temp_path = _save_upload_to_temp_file(file, suffix)

    try:
        pipeline = TranscriptionPipeline(provider=build_provider(provider, model_name=model))
        result = pipeline.run(temp_path).to_dict()
        result["metadata"]["mime_type"] = mime_type
        return result
    except RuntimeError as exc:
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=str(exc),
        ) from exc
    finally:
        temp_path.unlink(missing_ok=True)


def _validate_audio_upload(file: UploadFile) -> str:
    header = file.file.read(4096)
    file.file.seek(0)

    mime_type = _detect_mime_type(header, file.filename)
    if mime_type not in ALLOWED_MIME_TYPES:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=f"Invalid audio file. Detected type: {mime_type}",
        )

    return mime_type


def _detect_mime_type(header: bytes, filename: str | None) -> str:
    try:
        import magic

        return magic.from_buffer(header, mime=True)
    except ImportError:
        return _detect_mime_type_from_header(header, filename)


def _detect_mime_type_from_header(header: bytes, filename: str | None) -> str:
    if header.startswith(b"RIFF") and header[8:12] == b"WAVE":
        return "audio/x-wav"
    if header.startswith(b"ID3") or header[:2] in {b"\xff\xfb", b"\xff\xf3", b"\xff\xf2"}:
        return "audio/mpeg"
    if header.startswith(b"OggS"):
        return "audio/ogg"
    if header.startswith(b"fLaC"):
        return "audio/flac"
    if len(header) > 12 and header[4:8] == b"ftyp":
        return "audio/mp4"

    suffix = Path(filename or "").suffix.lower()
    return {
        ".aac": "audio/aac",
        ".flac": "audio/flac",
        ".m4a": "audio/x-m4a",
        ".mp3": "audio/mpeg",
        ".mp4": "audio/mp4",
        ".ogg": "audio/ogg",
        ".wav": "audio/x-wav",
        ".webm": "audio/webm",
    }.get(suffix, "application/octet-stream")


def _save_upload_to_temp_file(file: UploadFile, suffix: str) -> Path:
    with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as output:
        while chunk := file.file.read(1024 * 1024):
            output.write(chunk)
        return Path(output.name)


def main() -> None:
    uvicorn.run("transcription_pipeline.api:app", host="0.0.0.0", port=8000, reload=True)
