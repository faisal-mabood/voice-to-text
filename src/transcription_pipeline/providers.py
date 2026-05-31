from __future__ import annotations

from abc import ABC, abstractmethod
from pathlib import Path
from subprocess import CalledProcessError
from typing import Any

from transcription_pipeline.models import TranscriptResult, TranscriptSegment


class TranscriptionProvider(ABC):
    name: str

    @abstractmethod
    def transcribe(self, audio_path: Path) -> TranscriptResult:
        """Convert audio into text."""


class MockTranscriptionProvider(TranscriptionProvider):
    name = "mock"

    def __init__(self, text: str | None = None) -> None:
        self.text = text or (
            "Hello world. This is a sample transcript produced by the mock provider. "
            "It lets the pipeline run without downloading a speech model."
        )

    def transcribe(self, audio_path: Path) -> TranscriptResult:
        return TranscriptResult(
            source=audio_path,
            provider=self.name,
            text=self.text,
            language="en",
            metadata={"note": "mock provider for local demos and tests"},
        )


class WhisperTranscriptionProvider(TranscriptionProvider):
    name = "whisper"

    def __init__(self, model_name: str = "base", options: dict[str, Any] | None = None) -> None:
        self.model_name = model_name
        self.options = options or {}

    def transcribe(self, audio_path: Path) -> TranscriptResult:
        try:
            import whisper
        except ImportError as exc:
            raise RuntimeError(
                "openai-whisper is not installed. Install it with: "
                'python -m pip install -e ".[whisper]"'
            ) from exc
        except OSError as exc:
            raise RuntimeError(
                "Whisper could not load its runtime dependencies. On Windows, install the "
                "Microsoft Visual C++ Redistributable, then restart the API server."
            ) from exc

        model = whisper.load_model(self.model_name)
        try:
            result = model.transcribe(str(audio_path), **self.options)
        except FileNotFoundError as exc:
            raise RuntimeError(
                "Whisper could not find ffmpeg. Install ffmpeg and make sure it is available "
                "on your PATH, then restart the API server."
            ) from exc
        except CalledProcessError as exc:
            raise RuntimeError(
                "Whisper could not decode the uploaded audio with ffmpeg. Check that the file "
                "is a supported audio format."
            ) from exc
        except RuntimeError as exc:
            if "failed to load audio" in str(exc).lower():
                raise RuntimeError(
                    "Whisper could not decode the uploaded file. Use a real audio file, not the "
                    "placeholder sample used for mock-provider demos."
                ) from exc
            raise
        segments = [
            TranscriptSegment(
                index=index,
                text=segment.get("text", "").strip(),
                start_seconds=segment.get("start"),
                end_seconds=segment.get("end"),
            )
            for index, segment in enumerate(result.get("segments", []))
        ]
        duration_seconds = segments[-1].end_seconds if segments else None

        return TranscriptResult(
            source=audio_path,
            provider=self.name,
            text=result.get("text", "").strip(),
            language=result.get("language"),
            duration_seconds=duration_seconds,
            segments=segments,
            metadata={"model": self.model_name},
        )


def build_provider(provider: str = "mock", model_name: str = "base") -> TranscriptionProvider:
    if provider == "mock":
        return MockTranscriptionProvider()
    if provider == "whisper":
        return WhisperTranscriptionProvider(model_name=model_name)
    raise ValueError(f"Unsupported provider: {provider}")
