# ============================================================
# 🐳 CutMind Dockerfile — Ollama + CUDA + FFmpeg
# ============================================================

# ---- 1️⃣ Base : Ubuntu 24.04 + CUDA 13.1 runtime ----
FROM nvidia/cuda:13.1.2-cudnn-runtime-ubuntu24.04


# --- 1️⃣ Configuration de base ---
ENV DEBIAN_FRONTEND=noninteractive
WORKDIR /app

# --- 2️⃣ Installation dépendances système ---
RUN apt-get update && apt-get install -y \
    software-properties-common \
    apt-transport-https \
    ca-certificates \
    curl \
    gnupg \
    python3 python3-pip python3-dev \
    tzdata \
    libvulkan1 \
    vulkan-tools \
    pciutils \
    mesa-utils \
    && ln -snf /usr/share/zoneinfo/Europe/Paris /etc/localtime \
    && echo "Europe/Paris" > /etc/timezone \
    && add-apt-repository -y ppa:ubuntuhandbook1/ffmpeg8 \
    && apt-get update \
    && apt-get install -y ffmpeg \
    && apt-get clean && rm -rf /var/lib/apt/lists/*

    # WARNING:
        # Do not install mesa-vulkan-drivers or libvulkan-dev.
        # These packages caused Vulkan/NVIDIA ICD issues in Docker
        # and broke GPU detection for RIFE/Real-ESRGAN.

ENV PIP_BREAK_SYSTEM_PACKAGES=1
# ---- 4️⃣ Vérification de ffmpeg ---
#RUN python3 -m pip install --upgrade pip setuptools wheel

# ---- 5️⃣ Installation des dépendances Python ----
ARG REQUIREMENTS_FILE=requirements-ollama.txt
COPY ${REQUIREMENTS_FILE} /tmp/requirements.txt
RUN pip install --no-cache-dir -r /tmp/requirements.txt

ARG IA_BACKEND=ollama
ENV KEYWORDS_BACKEND=${IA_BACKEND} \
    KEYWORD_NORMALIZER_BACKEND=${IA_BACKEND} \
    CONFIDENCE_BACKEND=${IA_BACKEND}
COPY entrypoint.sh /usr/local/bin/entrypoint.sh
RUN chmod +x /usr/local/bin/entrypoint.sh
# ---- 6️⃣ Copie du code source ----
COPY . .

# ---- 7️⃣ Préparation des répertoires ----
RUN mkdir -p /basedir/input /basedir/output

# ---- 8️⃣ Variables d’environnement ----
ENV PYTHONUNBUFFERED=1

# ---- 9️⃣ Commande par défaut ----
ENTRYPOINT ["/usr/local/bin/entrypoint.sh"]
CMD ["python3", "-m", "main"]
