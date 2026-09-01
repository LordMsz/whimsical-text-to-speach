# whimsical-text-to-speach

Transcribe audio files to text, defaulting to Czech. Runs in Docker — no local Python required. Two interchangeable engines:

- **local** — [faster-whisper](https://github.com/SYSTRAN/faster-whisper), runs on your own GPU/CPU, free, works offline.
- **api** — OpenAI's `gpt-transcribe` model, costs per minute of audio, requires an API key.

Put source audio in `input/` and find transcripts in `output/` — both are git-ignored.

## Requirements

- [Docker Desktop](https://www.docker.com/products/docker-desktop/)
- [NVIDIA Container Toolkit](https://docs.nvidia.com/datacenter/cloud-native/container-toolkit/install-guide.html) (for the local engine's GPU support)

## Setup

```bat
copy .env.example .env
docker build -t whimsical-transcribe .
```

Edit `.env` and set `OPENAI_API_KEY` (only needed for `--engine api`). `transcribe.bat` always passes `.env` into the container, so the file must exist even if empty.

Local-engine model weights (~1.5 GB) download on first run and are cached in a Docker volume.

## Usage

```bat
transcribe.bat input\file.mp3
transcribe.bat input\file.mp3 --model small
transcribe.bat input\file.mp3 --engine api
```

Output is printed to the console and saved as `output\<filename>.txt`. Progress messages stream to Docker Desktop and are appended to `logs\transcribe.log` on the host; the `logs` directory is git-ignored.

The API engine automatically splits recordings longer than five minutes (and inputs over 25 MB) into 16 kHz mono MP3 chunks. Adjacent chunks overlap by two seconds to preserve speech at their boundary, and the overlapping transcript text is removed when results are combined. The temporary chunks are deleted automatically. Use the local engine for fully offline transcription.

## Options

| Flag | Default | Description |
|------|---------|--------------|
| `--engine` | `local` | `local` (faster-whisper) or `api` (OpenAI) |
| `--language` | `cs` | Language code (e.g. `cs`, `en`, `de`) |
| `--output-dir` | `output` | Where the `.txt` transcript is written |
| `--model` | `medium` | *(local only)* `tiny` `base` `small` `medium` `large-v2` `large-v3` |
| `--device` | `auto` | *(local only)* `auto`, `cuda`, or `cpu` |
| `--api-model` | `gpt-transcribe` | *(api only)* OpenAI transcription model, e.g. `whisper-1`, `gpt-4o-mini-transcribe` |
| `--prompt` | `None` | *(api only)* Text to guide the transcription's style/vocabulary |
| `--keywords` | `None` | *(api only)* One or more keywords to bias the transcription toward, e.g. `--keywords foo bar` |
| `--chunk-minutes` | `5` | *(api only)* Split recordings longer than this duration |
| `--chunk-overlap-seconds` | `2` | *(api only)* Seconds of overlap between chunks to preserve boundary speech |
