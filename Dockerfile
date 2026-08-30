# CUDA 12.1 base — compatible with GTX 1060 (Pascal, compute 6.1)
FROM nvidia/cuda:12.1.1-cudnn8-runtime-ubuntu22.04

ENV DEBIAN_FRONTEND=noninteractive

RUN apt-get update && apt-get install -y \
    python3 \
    python3-pip \
    ffmpeg \
    && rm -rf /var/lib/apt/lists/*

RUN pip3 install --no-cache-dir faster-whisper openai python-dotenv
RUN pip3 install --no-cache-dir torch --index-url https://download.pytorch.org/whl/cu121

WORKDIR /audio

COPY transcribe.py /app/transcribe.py
COPY transcribers /app/transcribers

ENTRYPOINT ["python3", "/app/transcribe.py"]
CMD ["--help"]
