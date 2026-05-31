from pathlib import Path
from types import SimpleNamespace
import sys
import tempfile
import unittest
from unittest.mock import patch

from transcription_pipeline.providers import WhisperTranscriptionProvider


class FakeWhisperModel:
    def transcribe(self, audio_path: str) -> dict:
        return {
            "text": "Hello world.",
            "language": "en",
            "segments": [
                {"text": "Hello", "start": 0.0, "end": 1.25},
                {"text": "world.", "start": 1.25, "end": 2.5},
            ],
        }


class WhisperTranscriptionProviderTest(unittest.TestCase):
    def test_duration_is_taken_from_last_segment_end_time(self) -> None:
        fake_whisper = SimpleNamespace(load_model=lambda model_name: FakeWhisperModel())

        with tempfile.TemporaryDirectory() as directory:
            audio = Path(directory) / "sample.wav"
            audio.write_bytes(b"audio")

            with patch.dict(sys.modules, {"whisper": fake_whisper}):
                result = WhisperTranscriptionProvider().transcribe(audio)

        self.assertEqual(result.duration_seconds, 2.5)


if __name__ == "__main__":
    unittest.main()
