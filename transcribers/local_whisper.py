from faster_whisper import WhisperModel

DEFAULT_MODEL = "medium"


def transcribe(audio_path: str, model_size: str = DEFAULT_MODEL, language: str = "cs", device: str = "auto") -> str:
    if device == "auto":
        try:
            import torch
            device = "cuda" if torch.cuda.is_available() else "cpu"
        except ImportError:
            device = "cpu"

    print(f"[local] Loading model '{model_size}' on {device}...")
    model = WhisperModel(model_size, device=device, compute_type="int8")

    print(f"[local] Transcribing: {audio_path}")
    segments, info = model.transcribe(audio_path, language=language, beam_size=5)

    print(f"[local] Detected language: {info.language} (probability: {info.language_probability:.2f})")
    print(f"[local] Duration: {info.duration:.1f}s\n")
    print("=" * 60)

    lines = []
    for segment in segments:
        line = f"[{segment.start:6.1f}s -> {segment.end:6.1f}s]  {segment.text.strip()}"
        print(line)
        lines.append(line)
    print("=" * 60)

    return "\n".join(lines) + "\n"
