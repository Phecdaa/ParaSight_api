# ============================================================
# Stage 1: Builder (konversi .keras -> .tflite ringan + siapkan direktori models/)
# ============================================================
FROM python:3.11-slim AS builder

WORKDIR /build

RUN pip install --no-cache-dir --upgrade pip && \
    pip install --no-cache-dir \
      "tensorflow-cpu>=2.16; platform_machine != 'aarch64' and platform_machine != 'arm64'" \
      "tensorflow>=2.16; platform_machine == 'aarch64' or platform_machine == 'arm64'" \
      ai-edge-litert \
      numpy

COPY models/ /build/models/
COPY scripts/convert_to_litert.py /build/scripts/convert_to_litert.py

# Konversi malaria_model.keras -> malaria_backbone.tflite + head_weights.npz,
# lalu hapus file .keras besar agar hanya file ringan (.tflite & .npz, termasuk malaria_yolo.tflite) yang ikut ke runtime
RUN python /build/scripts/convert_to_litert.py && rm -f /build/models/*.keras


# ============================================================
# Stage 2: Runtime ringan (< 140 MB RAM untuk Dual-Model LiteRT, TANPA TensorFlow!)
# ============================================================
FROM python:3.11-slim AS runtime

RUN apt-get update && apt-get install -y --no-install-recommends \
    libglib2.0-0 \
    libgomp1 \
    libxcb1 \
    libgl1 \
    libsm6 \
    libxext6 \
    libxrender1 \
    && rm -rf /var/lib/apt/lists/*

RUN useradd -m -u 1000 user

ENV HOME=/home/user \
    PATH=/home/user/.local/bin:$PATH \
    PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    LITERT_THREADS=2

WORKDIR $HOME/app

COPY --chown=user requirements-runtime.txt $HOME/app/
RUN pip install --no-cache-dir --upgrade pip && \
    pip install --no-cache-dir -r requirements-runtime.txt

COPY --chown=user app $HOME/app/app
COPY --from=builder --chown=user /build/models/ $HOME/app/models/

USER user

EXPOSE 8000

CMD ["sh", "-c", "uvicorn app.main:app --host 0.0.0.0 --port ${PORT:-8000}"]
