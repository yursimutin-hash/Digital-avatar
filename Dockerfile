# ============================================================
# Digital Avatar Generator — Docker для RunPod
# ============================================================
# Сборка: docker build -t digital-avatar .
# Запуск: docker run --gpus all -p 7860:7860 digital-avatar
#
# Или загрузить на Docker Hub и использовать как шаблон RunPod.
# ============================================================

FROM nvidia/cuda:12.1.0-runtime-ubuntu22.04

ENV DEBIAN_FRONTEND=noninteractive
ENV PYTHONUNBUFFERED=1
ENV SONIC_DIR=/workspace/Sonic

# Системные зависимости
RUN apt-get update && apt-get install -y --no-install-recommends \
    python3 python3-pip python3-dev \
    git wget ffmpeg libgl1-mesa-glx libglib2.0-0 \
    && rm -rf /var/lib/apt/lists/*

# Рабочая директория
WORKDIR /workspace

# Клонируем Sonic
RUN git clone https://github.com/jixiaozhong/Sonic.git /workspace/Sonic

# Устанавливаем зависимости Sonic
WORKDIR /workspace/Sonic
RUN pip3 install --no-cache-dir -r requirements.txt

# Устанавливаем доп. зависимости
RUN pip3 install --no-cache-dir \
    edge-tts \
    gradio \
    python-dotenv \
    pydub \
    huggingface-hub

# Скачиваем модели (кешируется в Docker image)
RUN huggingface-cli download LeonJoe13/Sonic --local-dir checkpoints/ && \
    huggingface-cli download openai/whisper-tiny --local-dir checkpoints/whisper-tiny/ && \
    huggingface-cli download stabilityai/stable-video-diffusion-img2vid-xt \
        --local-dir checkpoints/stable-video-diffusion-img2vid-xt/

# Копируем приложение
WORKDIR /workspace/digital-avatar
COPY app.py .
COPY .env.example .
RUN mkdir -p outputs

# Создаём .env
RUN echo "SONIC_DIR=/workspace/Sonic" > .env

EXPOSE 7860

CMD ["python3", "app.py"]
