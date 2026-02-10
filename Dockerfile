# =========================
# BASE IMAGE (CUDA)
# =========================
FROM nvidia/cuda:12.1.1-cudnn8-runtime-ubuntu22.04

# =========================
# ENV
# =========================
ENV DEBIAN_FRONTEND=noninteractive
ENV PYTHONUNBUFFERED=1
ENV PIP_NO_CACHE_DIR=1
ENV HF_HOME=/workspace/.cache/huggingface
ENV TRANSFORMERS_CACHE=/workspace/.cache/huggingface
ENV TORCH_CUDA_ARCH_LIST="7.5;8.0;8.6;8.9+PTX"

# =========================
# SYSTEM DEPS
# =========================
RUN apt-get update && apt-get install -y \
    python3 \
    python3-pip \
    git \
    curl \
    ca-certificates \
    && rm -rf /var/lib/apt/lists/*

# =========================
# PYTHON DEPS
# =========================
RUN pip3 install --upgrade pip

# vLLM + RunPod
RUN pip3 install \
    vllm==0.3.3 \
    runpod \
    transformers \
    accelerate \
    sentencepiece

# =========================
# WORKDIR
# =========================
WORKDIR /workspace

# =========================
# COPY HANDLER
# =========================
COPY handler.py /workspace/handler.py

# =========================
# RUN
# =========================
CMD ["python3", "handler.py"]
