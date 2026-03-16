#!/bin/bash
# ============================================================
# Digital Avatar Generator — Setup для RunPod
# ============================================================
# Запуск: bash setup.sh
#
# Требования:
#   - RunPod Pod с GPU (A100 40GB рекомендуется)
#   - Или любой Linux-сервер с NVIDIA GPU 32+ GB VRAM
#
# Что делает:
#   1. Клонирует Sonic
#   2. Устанавливает зависимости
#   3. Скачивает модели (~5 GB)
#   4. Запускает Gradio UI на порту 7860
# ============================================================

set -e

echo "============================================"
echo "  Digital Avatar Generator — Установка"
echo "============================================"
echo ""

# --- Проверка GPU ---
echo "[1/5] Проверяю GPU..."
if ! nvidia-smi > /dev/null 2>&1; then
    echo "ОШИБКА: GPU не найден! Нужен NVIDIA GPU с 32+ GB VRAM."
    echo "На RunPod выберите Pod с A100, A40 или RTX 4090."
    exit 1
fi

GPU_NAME=$(nvidia-smi --query-gpu=name --format=csv,noheader | head -1)
GPU_VRAM=$(nvidia-smi --query-gpu=memory.total --format=csv,noheader,nounits | head -1)
echo "  GPU: $GPU_NAME ($GPU_VRAM MB VRAM)"

if [ "$GPU_VRAM" -lt 20000 ]; then
    echo "  ВНИМАНИЕ: Рекомендуется 32+ GB VRAM. Текущий: ${GPU_VRAM} MB."
    echo "  Sonic может работать медленнее или с ограничениями."
fi
echo ""

# --- Директория ---
WORKSPACE=${WORKSPACE:-/workspace}
SONIC_DIR="$WORKSPACE/Sonic"
APP_DIR="$WORKSPACE/digital-avatar"

# --- Клонируем Sonic ---
echo "[2/5] Клонирую Sonic..."
if [ -d "$SONIC_DIR" ]; then
    echo "  Sonic уже клонирован, обновляю..."
    cd "$SONIC_DIR" && git pull --quiet
else
    git clone https://github.com/jixiaozhong/Sonic.git "$SONIC_DIR"
fi
echo ""

# --- Устанавливаем зависимости ---
echo "[3/5] Устанавливаю зависимости..."
cd "$SONIC_DIR"
pip install -q -r requirements.txt
pip install -q edge-tts gradio python-dotenv pydub
echo ""

# --- Скачиваем модели ---
echo "[4/5] Скачиваю модели Sonic (~5 GB)..."
if [ -d "$SONIC_DIR/checkpoints/whisper-tiny" ]; then
    echo "  Модели уже скачаны, пропускаю."
else
    # Sonic использует свой скрипт или huggingface-cli
    cd "$SONIC_DIR"

    # Основные чекпоинты Sonic
    mkdir -p checkpoints

    # Скачиваем через huggingface-cli
    if command -v huggingface-cli > /dev/null 2>&1; then
        echo "  Скачиваю через huggingface-cli..."
        huggingface-cli download LeonJoe13/Sonic --local-dir checkpoints/
    else
        pip install -q huggingface-hub
        huggingface-cli download LeonJoe13/Sonic --local-dir checkpoints/
    fi

    # Whisper-tiny для аудио
    if [ ! -d "checkpoints/whisper-tiny" ]; then
        huggingface-cli download openai/whisper-tiny --local-dir checkpoints/whisper-tiny/
    fi

    # Stable Video Diffusion
    if [ ! -d "checkpoints/stable-video-diffusion-img2vid-xt" ]; then
        huggingface-cli download stabilityai/stable-video-diffusion-img2vid-xt \
            --local-dir checkpoints/stable-video-diffusion-img2vid-xt/
    fi
fi
echo ""

# --- Копируем приложение ---
echo "[5/5] Настраиваю приложение..."
mkdir -p "$APP_DIR/outputs"

# Копируем app.py если его нет в workspace
if [ ! -f "$APP_DIR/app.py" ]; then
    SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
    cp "$SCRIPT_DIR/app.py" "$APP_DIR/"
    cp "$SCRIPT_DIR/.env.example" "$APP_DIR/" 2>/dev/null || true
fi

# Создаём .env если нет
if [ ! -f "$APP_DIR/.env" ]; then
    echo "SONIC_DIR=$SONIC_DIR" > "$APP_DIR/.env"
fi

echo ""
echo "============================================"
echo "  Установка завершена!"
echo "============================================"
echo ""
echo "  GPU: $GPU_NAME ($GPU_VRAM MB)"
echo "  Sonic: $SONIC_DIR"
echo "  App:   $APP_DIR"
echo ""
echo "  Запуск:"
echo "    cd $APP_DIR && python app.py"
echo ""
echo "  Gradio UI будет доступен на порту 7860"
echo "  На RunPod: через прокси-ссылку в интерфейсе"
echo "============================================"
echo ""

# --- Запускаем ---
cd "$APP_DIR"
export SONIC_DIR="$SONIC_DIR"
python app.py
