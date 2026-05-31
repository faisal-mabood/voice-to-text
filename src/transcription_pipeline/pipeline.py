from __future__ import annotations

from pathlib import Path

from transcription_pipeline.models import ProcessedTranscript
from transcription_pipeline.processor import TranscriptProcessor
from transcription_pipeline.providers import TranscriptionProvider


class TranscriptionPipeline:
    def __init__(
        self,
        provider: TranscriptionProvider,
        processor: TranscriptProcessor | None = None,
    ) -> None:
        self.provider = provider
        self.processor = processor or TranscriptProcessor()

    def run(self, audio_path: Path) -> ProcessedTranscript:
        if not audio_path.exists():
            raise FileNotFoundError(f"Audio file does not exist: {audio_path}")
        if not audio_path.is_file():
            raise ValueError(f"Audio path must be a file: {audio_path}")

        transcript = self.provider.transcribe(audio_path)
        return self.processor.process(transcript)
