from __future__ import annotations

from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any


@dataclass(frozen=True)
class TranscriptSegment:
    index: int
    text: str
    start_seconds: float | None = None
    end_seconds: float | None = None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class TranscriptResult:
    source: Path
    provider: str
    text: str
    language: str | None = None
    duration_seconds: float | None = None
    segments: list[TranscriptSegment] = field(default_factory=list)
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class ProcessedTranscript:
    source: Path
    provider: str
    language: str | None
    duration_seconds: float | None
    raw_text: str
    normalized_text: str
    sentences: list[TranscriptSegment]
    word_count: int
    metadata: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "source": str(self.source),
            "provider": self.provider,
            "language": self.language,
            "duration_seconds": self.duration_seconds,
            "raw_text": self.raw_text,
            "normalized_text": self.normalized_text,
            "sentences": [sentence.to_dict() for sentence in self.sentences],
            "word_count": self.word_count,
            "metadata": self.metadata,
        }
