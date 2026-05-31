from pathlib import Path
import tempfile
import unittest

from transcription_pipeline.pipeline import TranscriptionPipeline
from transcription_pipeline.providers import MockTranscriptionProvider


class TranscriptionPipelineTest(unittest.TestCase):
    def test_pipeline_runs_with_provider(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            audio = Path(directory) / "sample.wav"
            audio.write_bytes(b"audio bytes")
            pipeline = TranscriptionPipeline(
                provider=MockTranscriptionProvider("Hello from audio.")
            )

            processed = pipeline.run(audio)

            self.assertEqual(processed.source, audio)
            self.assertEqual(processed.provider, "mock")
            self.assertEqual(processed.normalized_text, "Hello from audio.")
            self.assertEqual(processed.word_count, 3)

    def test_pipeline_rejects_missing_audio(self) -> None:
        pipeline = TranscriptionPipeline(provider=MockTranscriptionProvider())

        with self.assertRaises(FileNotFoundError):
            pipeline.run(Path("missing.wav"))


if __name__ == "__main__":
    unittest.main()
