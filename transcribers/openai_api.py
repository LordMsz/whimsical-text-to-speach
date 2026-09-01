import logging
import math
import os
import re
import subprocess
import tempfile
from pathlib import Path

from openai import OpenAI

LOGGER = logging.getLogger("transcribe")

DEFAULT_MODEL = "gpt-transcribe"
DEFAULT_CHUNK_MINUTES = 5
DEFAULT_CHUNK_OVERLAP_SECONDS = 2

# Models that take a "languages" array (extra_body) instead of the legacy singular
# "language" field. Sending both is rejected: https://developers.openai.com/api/docs/guides/transcription
LANGUAGES_ARRAY_MODEL_PREFIXES = ("gpt-transcribe", "gpt-live-transcribe")

# Hard API limit as of writing: https://platform.openai.com/docs/guides/speech-to-text
MAX_FILE_SIZE_BYTES = 25 * 1024 * 1024


def _audio_duration_seconds(audio_path: str) -> float:
    LOGGER.info("Reading audio duration with ffprobe")
    try:
        result = subprocess.run(
            [
                "ffprobe",
                "-v", "error",
                "-show_entries", "format=duration",
                "-of", "default=noprint_wrappers=1:nokey=1",
                audio_path,
            ],
            capture_output=True,
            check=True,
            text=True,
        )
    except subprocess.CalledProcessError as error:
        raise RuntimeError(f"ffprobe could not read audio duration: {error.stderr.strip()}") from error
    try:
        duration_seconds = float(result.stdout.strip())
    except ValueError as error:
        raise RuntimeError(f"ffprobe did not return a valid duration for: {audio_path}") from error
    if not math.isfinite(duration_seconds) or duration_seconds <= 0:
        raise RuntimeError(f"ffprobe returned an invalid duration for: {audio_path}")
    return duration_seconds


def _create_chunk(source_path: str, chunk_path: Path, start_seconds: float, duration_seconds: float) -> None:
    LOGGER.info(
        "Creating chunk %s (%.1fs to %.1fs)",
        chunk_path.name,
        start_seconds,
        start_seconds + duration_seconds,
    )
    try:
        subprocess.run(
            [
                "ffmpeg",
                "-nostdin",
                "-hide_banner",
                "-loglevel", "error",
                "-ss", str(start_seconds),
                "-t", str(duration_seconds),
                "-i", source_path,
                "-vn",
                "-ac", "1",
                "-ar", "16000",
                "-c:a", "libmp3lame",
                "-b:a", "64k",
                str(chunk_path),
            ],
            capture_output=True,
            check=True,
            text=True,
        )
    except subprocess.CalledProcessError as error:
        raise RuntimeError(f"ffmpeg could not create audio chunk: {error.stderr.strip()}") from error


def _merge_transcripts(transcripts: list[str]) -> str:
    merged_words: list[str] = []
    for transcript in transcripts:
        words = transcript.split()
        maximum_overlap = min(30, len(merged_words), len(words))
        overlap = 0
        for length in range(maximum_overlap, 0, -1):
            previous = merged_words[-length:]
            following = words[:length]
            if all(_normalize_word(left) == _normalize_word(right) for left, right in zip(previous, following)):
                overlap = length
                break
        merged_words.extend(words[overlap:])
    return " ".join(merged_words)


def _normalize_word(word: str) -> str:
    return re.sub(r"^\W+|\W+$", "", word, flags=re.UNICODE).casefold()


def _transcribe_file(client: OpenAI, audio_path: str, create_kwargs: dict, label: str) -> str:
    file_size = os.path.getsize(audio_path)
    if file_size > MAX_FILE_SIZE_BYTES:
        raise RuntimeError(
            f"File is {file_size / 1024 / 1024:.1f} MB, which exceeds the OpenAI API's 25 MB limit."
        )

    LOGGER.info("Submitting %s to OpenAI (%.1f MB)", label, file_size / 1024 / 1024)
    with open(audio_path, "rb") as audio_file:
        result = client.audio.transcriptions.create(file=audio_file, **create_kwargs)
    text = result.text.strip()
    LOGGER.info("Completed %s (%d characters)", label, len(text))
    return text


def transcribe(
    audio_path: str,
    language: str = "cs",
    model: str = DEFAULT_MODEL,
    prompt: str | None = None,
    keywords: list[str] | None = None,
    chunk_minutes: int = DEFAULT_CHUNK_MINUTES,
    chunk_overlap_seconds: int = DEFAULT_CHUNK_OVERLAP_SECONDS,
) -> str:
    api_key = os.environ.get("OPENAI_API_KEY")
    if not api_key:
        raise RuntimeError("OPENAI_API_KEY is not set. Add it to a .env file (see .env.example).")

    if chunk_minutes < 1:
        raise ValueError("chunk_minutes must be at least 1.")
    if chunk_overlap_seconds < 0:
        raise ValueError("chunk_overlap_seconds cannot be negative.")
    if chunk_overlap_seconds >= chunk_minutes * 60:
        raise ValueError("chunk_overlap_seconds must be shorter than chunk_minutes.")

    client = OpenAI(api_key=api_key)
    uses_languages_array = model.startswith(LANGUAGES_ARRAY_MODEL_PREFIXES)
    create_kwargs = {"model": model, "prompt": prompt or ""}
    if uses_languages_array:
        extra_body = {"languages": [language]}
        if keywords:
            extra_body["keywords"] = keywords
        create_kwargs["extra_body"] = extra_body
    else:
        create_kwargs["language"] = language
        if keywords:
            LOGGER.warning("--keywords is not supported by '%s'; ignoring.", model)

    duration_seconds = _audio_duration_seconds(audio_path)
    chunk_seconds = chunk_minutes * 60
    source_size = os.path.getsize(audio_path)
    should_chunk = duration_seconds > chunk_seconds or source_size > MAX_FILE_SIZE_BYTES
    LOGGER.info(
        "Input is %.1f seconds and %.1f MB; chunking threshold is %d minutes",
        duration_seconds,
        source_size / 1024 / 1024,
        chunk_minutes,
    )
    if not should_chunk:
        LOGGER.info("Transcribing one file with '%s'", model)
        text = _transcribe_file(client, audio_path, create_kwargs, "input file")
        print(text)
        return text + "\n"

    chunk_specs = []
    start_seconds = 0.0
    while start_seconds < duration_seconds:
        current_duration = min(chunk_seconds, duration_seconds - start_seconds)
        chunk_specs.append((start_seconds, current_duration))
        start_seconds += chunk_seconds - chunk_overlap_seconds

    LOGGER.info(
        "Transcribing %d chunks with '%s' (%d-second chunks, %d-second overlap)",
        len(chunk_specs),
        model,
        chunk_seconds,
        chunk_overlap_seconds,
    )
    transcripts = []
    with tempfile.TemporaryDirectory(prefix="transcription-") as temp_dir:
        for index, (start_seconds, current_duration) in enumerate(chunk_specs, start=1):
            chunk_path = Path(temp_dir) / f"chunk-{index:03d}.mp3"
            _create_chunk(audio_path, chunk_path, start_seconds, current_duration)
            transcripts.append(
                _transcribe_file(
                    client,
                    str(chunk_path),
                    create_kwargs,
                    f"chunk {index}/{len(chunk_specs)}",
                )
            )

    LOGGER.info("Merging %d chunk transcripts and removing overlap", len(transcripts))
    text = _merge_transcripts(transcripts)
    print(text)
    return text + "\n"
