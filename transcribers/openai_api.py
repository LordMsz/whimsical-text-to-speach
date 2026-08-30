import os

from openai import OpenAI

DEFAULT_MODEL = "gpt-4o-transcribe"

# Hard API limit as of writing: https://platform.openai.com/docs/guides/speech-to-text
MAX_FILE_SIZE_BYTES = 25 * 1024 * 1024


def transcribe(audio_path: str, language: str = "cs", model: str = DEFAULT_MODEL) -> str:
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

    print(f"[api] Transcribing with '{model}': {audio_path}")
    with open(audio_path, "rb") as f:
        result = client.audio.transcriptions.create(
            model=model,
            file=f,
            language=language,
        )

    text = result.text.strip()
    print(text)
    return text + "\n"
