import os
import sys

from openai import OpenAI

DEFAULT_MODEL = "gpt-transcribe"

# Models that take a "languages" array (extra_body) instead of the legacy singular
# "language" field. Sending both is rejected: https://developers.openai.com/api/docs/guides/transcription
LANGUAGES_ARRAY_MODEL_PREFIXES = ("gpt-transcribe", "gpt-live-transcribe")

# Hard API limit as of writing: https://platform.openai.com/docs/guides/speech-to-text
MAX_FILE_SIZE_BYTES = 25 * 1024 * 1024


def transcribe(audio_path: str, language: str = "cs", model: str = DEFAULT_MODEL, prompt: str | None = None, keywords: list[str] | None = None) -> str:
    api_key = os.environ.get("OPENAI_API_KEY")
    if not api_key:
        raise RuntimeError("OPENAI_API_KEY is not set. Add it to a .env file (see .env.example).")

    file_size = os.path.getsize(audio_path)
    if file_size > MAX_FILE_SIZE_BYTES:
        raise RuntimeError(
            f"File is {file_size / 1024 / 1024:.1f} MB, which exceeds the OpenAI API's 25 MB limit. "
            "Split or compress it first, or use --engine local."
        )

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
            print(f"[api] Warning: --keywords is not supported by '{model}', ignoring.", file=sys.stderr)

    print(f"[api] Transcribing with '{model}': {audio_path}")
    with open(audio_path, "rb") as f:
        result = client.audio.transcriptions.create(file=f, **create_kwargs)

    text = result.text.strip()
    print(text)
    return text + "\n"
