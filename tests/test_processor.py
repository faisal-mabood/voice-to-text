from pathlib import Path
import unittest

from transcription_pipeline.models import TranscriptResult, TranscriptSegment
from transcription_pipeline.processor import TranscriptProcessor


class TranscriptProcessorTest(unittest.TestCase):
    def test_processor_normalizes_text_and_splits_sentences(self) -> None:
        transcript = TranscriptResult(
            source=Path("audio.wav"),
            provider="whisper",
            text=" Hello   world.  This is a test! ",
            language="en",
        )

        processed = TranscriptProcessor().process(transcript)

        self.assertEqual(processed.normalized_text, "Hello world. This is a test!")
        self.assertEqual(
            [sentence.text for sentence in processed.sentences],
            ["Hello world.", "This is a test!"],
        )
        self.assertEqual(processed.word_count, 6)

    def test_processor_preserves_provider_segments_when_available(self) -> None:
        transcript = TranscriptResult(
            source=Path("audio.wav"),
            provider="whisper",
            text="Hello world.",
            segments=[TranscriptSegment(index=0, text="Hello world.", start_seconds=0, end_seconds=1.2)],
        )

        processed = TranscriptProcessor().process(transcript)

        self.assertEqual(processed.sentences, transcript.segments)


if __name__ == "__main__":
    unittest.main()
