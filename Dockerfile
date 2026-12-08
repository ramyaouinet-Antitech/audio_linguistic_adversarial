# ling-adv-mcp — MCP server for testing deepfake speech detectors.
# CPU PyTorch; attacks are detector-bound, and Kokoro TTS runs fine on CPU.
FROM python:3.12-slim

RUN apt-get update && apt-get install -y --no-install-recommends \
        libsndfile1 espeak-ng ffmpeg git \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app
COPY . /app

# Install CPU torch first (smaller, no CUDA), then the package.
RUN pip install --no-cache-dir torch --index-url https://download.pytorch.org/whl/cpu \
    && pip install --no-cache-dir . \
    && python -c "import nltk; [nltk.download(r, quiet=True) for r in \
        ['averaged_perceptron_tagger_eng','stopwords','wordnet','omw-1.4','punkt','punkt_tab']]"

# Targets and job state persist in a mounted volume.
ENV LING_ADV_CACHE_DIR=/data
VOLUME /data

# stdio by default (for MCP clients); override CMD for HTTP.
ENTRYPOINT ["ling-adv-mcp"]
