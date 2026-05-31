# Transcription Pipeline

A simple FastAPI transcription pipeline that accepts an audio file, converts it to text, and returns a processed JSON response for downstream use.

This project is intentionally small. The goal is to show clean engineering decisions around separation of concerns, testability, and provider flexibility, not to train a speech model from scratch.

## Features

- FastAPI endpoint for audio upload and transcription.
- MIME type validation for uploaded audio.
- Pluggable transcription providers.
- Mock provider for quick review without downloading a model.
- Optional Whisper provider for real speech-to-text.
- Transcript post-processing:
  - whitespace normalization
  - sentence-like chunking
  - word count
  - structured metadata
- Unit tests for the pipeline and processor.

## Architecture

```text
POST /transcribe
   |
   v
TranscriptionPipeline
   |
   v
TranscriptionProvider
   |
   v
TranscriptProcessor
   |
   v
ProcessedTranscript JSON
```

Key files:

- `src/transcription_pipeline/api.py`: FastAPI endpoints.
- `src/transcription_pipeline/pipeline.py`: pipeline orchestration.
- `src/transcription_pipeline/providers.py`: mock and Whisper providers.
- `src/transcription_pipeline/processor.py`: transcript normalization and chunking.
- `src/transcription_pipeline/models.py`: structured data models.

## Setup

```bash
uv sync
```

Start the API:

```bash
uv run uvicorn transcription_pipeline.api:app --reload
```

Or:

```bash
uv run transcription-api
```

Open API docs:

```text
http://localhost:8000/docs
```

## API Usage

Health check:

```bash
curl http://localhost:8000/health
```

Transcribe with the mock provider:

```bash
curl -F "file=@examples/sample.wav" "http://localhost:8000/transcribe?provider=mock"
```

The mock provider is useful for review and testing. It does not inspect the audio content, but it exercises the upload, provider, pipeline, processor, and JSON response flow.

Uploads are validated with `python-magic` when native `libmagic` is available. On Windows, where `libmagic` can be harder to install, the API falls back to lightweight audio header detection. Non-audio files return `400 Bad Request` before the pipeline runs.

## Real Transcription With Whisper

Install the optional Whisper dependency:

```bash
uv sync --extra whisper
```

Then call the same endpoint:

```bash
curl -F "file=@path/to/audio.wav" "http://localhost:8000/transcribe?provider=whisper&model=base"
```

Whisper requires `ffmpeg` to decode audio files. On Windows, one simple option is:

```powershell
winget install Gyan.FFmpeg
```

After installing, restart the terminal/API server and confirm it is available:

```bash
ffmpeg -version
```

The first Whisper request downloads the selected model.

On Windows, Whisper/PyTorch may also require the Microsoft Visual C++ Redistributable. If you see an error about `c10.dll` or a missing DLL, install it from:

```text
https://aka.ms/vs/17/release/vc_redist.x64.exe
```

Then restart the API server.

## Response Shape

```json
{
  "source": "/tmp/tmp_audio.wav",
  "provider": "mock",
  "language": "en",
  "duration_seconds": null,
  "raw_text": "Hello world. This is a sample transcript.",
  "normalized_text": "Hello world. This is a sample transcript.",
  "sentences": [
    {
      "index": 0,
      "text": "Hello world.",
      "start_seconds": null,
      "end_seconds": null
    }
  ],
  "word_count": 7,
  "metadata": {
    "note": "mock provider for local demos and tests",
    "mime_type": "audio/x-wav"
  }
}
```

## Tests

Linux/macOS:

```bash
uv run python -m unittest discover -s tests
```

Windows PowerShell:

```powershell
uv run python -m unittest discover -s tests
```

## Engineering Decisions

The transcription provider is isolated behind a small interface. That makes the pipeline easy to test with mock data and easy to switch to a real speech-to-text engine such as Whisper.

The FastAPI layer is deliberately thin. It handles HTTP upload concerns, saves the uploaded file temporarily, calls the reusable pipeline, and returns the processed result.

The post-processing is intentionally practical and lightweight. For a larger production system, natural next steps would include background jobs for long audio, persistent storage, speaker diarization, word-level timestamps, confidence scores, and sensitive-data redaction.
