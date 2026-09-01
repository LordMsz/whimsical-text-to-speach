import argparse
import logging
import sys
from pathlib import Path

from dotenv import load_dotenv

from transcribers import local_whisper, openai_api

LOGGER = logging.getLogger("transcribe")


def _configure_logging() -> None:
    log_dir = Path("logs")
    log_dir.mkdir(parents=True, exist_ok=True)
    formatter = logging.Formatter("%(asctime)s %(levelname)s %(message)s", "%Y-%m-%d %H:%M:%S")

    stdout_handler = logging.StreamHandler(sys.stdout)
    stdout_handler.setFormatter(formatter)
    file_handler = logging.FileHandler(log_dir / "transcribe.log", encoding="utf-8")
    file_handler.setFormatter(formatter)

    LOGGER.setLevel(logging.INFO)
    LOGGER.handlers.clear()
    LOGGER.addHandler(stdout_handler)
    LOGGER.addHandler(file_handler)
    LOGGER.propagate = False


def main():
    parser = argparse.ArgumentParser(description="Transcribe an audio file using a local Whisper model or the OpenAI API")
    parser.add_argument("audio", help="Path to the audio file (mp3, wav, mp4, ...)")
    parser.add_argument("--engine", default="local", choices=["local", "api"],
                        help="Transcription engine: 'local' (faster-whisper) or 'api' (OpenAI) (default: local)")
    parser.add_argument("--language", default="cs", help="Language code (default: cs for Czech)")
    parser.add_argument("--output-dir", default="output", help="Directory the .txt transcript is written to (default: output)")

    local_group = parser.add_argument_group("local engine options")
    local_group.add_argument("--model", default=local_whisper.DEFAULT_MODEL,
                              choices=["tiny", "base", "small", "medium", "large-v2", "large-v3"],
                              help=f"Whisper model size (default: {local_whisper.DEFAULT_MODEL})")
    local_group.add_argument("--device", default="auto", choices=["auto", "cuda", "cpu"],
                              help="Device to use (default: auto)")

    api_group = parser.add_argument_group("api engine options")
    api_group.add_argument("--api-model", default=openai_api.DEFAULT_MODEL,
                            help=f"OpenAI transcription model (default: {openai_api.DEFAULT_MODEL})")
    api_group.add_argument("--prompt", default=None, help="Prompt to guide the transcription (default: None)")
    api_group.add_argument("--keywords", default=None, nargs="+", help="Keywords to guide the transcription (default: None)")
    api_group.add_argument("--chunk-minutes", type=int, default=openai_api.DEFAULT_CHUNK_MINUTES,
                           help=f"Split API inputs longer than this many minutes (default: {openai_api.DEFAULT_CHUNK_MINUTES})")
    api_group.add_argument("--chunk-overlap-seconds", type=int, default=openai_api.DEFAULT_CHUNK_OVERLAP_SECONDS,
                           help=f"Overlap API chunks to preserve boundary speech (default: {openai_api.DEFAULT_CHUNK_OVERLAP_SECONDS})")

    args = parser.parse_args()

    audio_path = Path(args.audio)
    if not audio_path.exists():
        print(f"Error: file not found: {audio_path}", file=sys.stderr)
        sys.exit(1)

    if args.engine == "local" and (args.prompt or args.keywords):
        print("Error: --prompt and --keywords are only supported with --engine api", file=sys.stderr)
        sys.exit(1)
    if args.engine == "api" and args.chunk_minutes < 1:
        print("Error: --chunk-minutes must be at least 1", file=sys.stderr)
        sys.exit(1)
    if args.engine == "api" and args.chunk_overlap_seconds < 0:
        print("Error: --chunk-overlap-seconds cannot be negative", file=sys.stderr)
        sys.exit(1)
    if args.engine == "api" and args.chunk_overlap_seconds >= args.chunk_minutes * 60:
        print("Error: --chunk-overlap-seconds must be shorter than --chunk-minutes", file=sys.stderr)
        sys.exit(1)

    _configure_logging()
    load_dotenv()

    if args.engine == "local":
        LOGGER.info("Starting local transcription for %s", audio_path)
        text = local_whisper.transcribe(str(audio_path), model_size=args.model, language=args.language, device=args.device)
    else:
        LOGGER.info("Starting API transcription for %s", audio_path)
        text = openai_api.transcribe(
            str(audio_path),
            language=args.language,
            model=args.api_model,
            prompt=args.prompt,
            keywords=args.keywords,
            chunk_minutes=args.chunk_minutes,
            chunk_overlap_seconds=args.chunk_overlap_seconds,
        )

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    output_path = output_dir / audio_path.with_suffix(".txt").name
    output_path.write_text(text, encoding="utf-8")

    LOGGER.info("Transcript saved to: %s", output_path)


if __name__ == "__main__":
    main()
