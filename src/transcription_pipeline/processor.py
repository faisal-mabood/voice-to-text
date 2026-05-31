from __future__ import annotations

import re

from transcription_pipeline.models import ProcessedTranscript, TranscriptResult, TranscriptSegment

_SENTENCE_BOUNDARY = re.compile(r"(?<=[.!?])\s+")
_WHITESPACE = re.compile(r"\s+")


class TranscriptProcessor:
    def process(self, transcript: TranscriptResult) -> ProcessedTranscript:
        normalized_text = self._normalize_text(transcript.text)
        sentences = transcript.segments or self._split_sentences(normalized_text)

        return ProcessedTranscript(
            source=transcript.source,
            provider=transcript.provider,
            language=transcript.language,
            duration_seconds=transcript.duration_seconds,
            raw_text=transcript.text,
            normalized_text=normalized_text,
            sentences=sentences,
            word_count=self._count_words(normalized_text),
            metadata=transcript.metadata,
        )

    @staticmethod
    def _normalize_text(text: str) -> str:
        return _WHITESPACE.sub(" ", text).strip()

    @staticmethod
    def _split_sentences(text: str) -> list[TranscriptSegment]:
        if not text:
            return []
        return [
            TranscriptSegment(index=index, text=sentence)
            for index, sentence in enumerate(_SENTENCE_BOUNDARY.split(text))
            if sentence
        ]

    @staticmethod
    def _count_words(text: str) -> int:
        return len(re.findall(r"\b[\w']+\b", text))
