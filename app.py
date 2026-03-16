"""
Digital Avatar Generator — аналог HeyGen
Запускается на RunPod (GPU A100/A40/3090) с прямым запуском Sonic.

Пайплайн:
1. Текст → Edge-TTS → аудио (бесплатно)
2. Фото + аудио → Sonic (локально на GPU) → видео

Деплой на RunPod:
  1. Создать Pod с GPU (A100 40GB рекомендуется)
  2. Запустить: bash setup.sh
  3. Открыть Gradio UI по ссылке RunPod
"""

import asyncio
import hashlib
import os
import subprocess
import time
from pathlib import Path

import edge_tts
import gradio as gr
import numpy as np
from dotenv import load_dotenv
from PIL import Image
from pydub import AudioSegment

load_dotenv()

# --- Конфигурация ---
SONIC_DIR = Path(os.getenv("SONIC_DIR", "/workspace/Sonic"))
OUTPUT_DIR = Path(__file__).parent / "outputs"
OUTPUT_DIR.mkdir(exist_ok=True)

# Edge-TTS голоса (бесплатные, от Microsoft)
VOICE_OPTIONS = {
    "Русский (мужской) — Dmitri": "ru-RU-DmitryNeural",
    "Русский (женский) — Svetlana": "ru-RU-SvetlanaNeural",
    "English (male) — Guy": "en-US-GuyNeural",
    "English (female) — Jenny": "en-US-JennyNeural",
    "English (male) — Andrew": "en-US-AndrewMultilingualNeural",
    "Español (mujer) — Elena": "es-ES-ElviraNeural",
    "Deutsch (Frau) — Katja": "de-DE-KatjaNeural",
    "Français (femme) — Denise": "fr-FR-DeniseNeural",
    "中文 (女) — Xiaoxiao": "zh-CN-XiaoxiaoNeural",
    "日本語 (女) — Nanami": "ja-JP-NanamiNeural",
    "한국어 (여) — SunHi": "ko-KR-SunHiNeural",
}

# --- Sonic Pipeline (инициализируется один раз) ---
sonic_pipeline = None


def init_sonic():
    """Загружает Sonic модель в GPU. Вызывается один раз при старте."""
    global sonic_pipeline
    if sonic_pipeline is not None:
        return

    import sys
    sys.path.insert(0, str(SONIC_DIR))
    from sonic import Sonic

    print("Загружаю Sonic модель в GPU...")
    start = time.time()
    sonic_pipeline = Sonic(device_id=0)
    print(f"Sonic загружен за {time.time() - start:.1f} сек")


def get_file_hash(path: str) -> str:
    """MD5 хеш файла для кеширования."""
    with open(path, "rb") as f:
        return hashlib.md5(f.read()).hexdigest()[:12]


async def text_to_speech(text: str, voice: str, rate: str = "+0%", pitch: str = "+0Hz") -> str:
    """Генерирует аудио из текста через Edge-TTS (бесплатно, Microsoft)."""
    output_path = OUTPUT_DIR / f"tts_{int(time.time())}.mp3"
    communicate = edge_tts.Communicate(text, voice, rate=rate, pitch=pitch)
    await communicate.save(str(output_path))
    return str(output_path)


def generate_avatar_video(
    image_path: str,
    audio_path: str,
    dynamic_scale: float = 0.5,
    min_resolution: int = 512,
    inference_steps: int = 25,
    seed: int = -1,
    progress=gr.Progress(track_tqdm=True),
) -> str:
    """Генерирует видео через Sonic локально на GPU."""
    init_sonic()

    progress(0.1, desc="Подготовка...")

    # Определяем путь для выходного видео
    img_hash = get_file_hash(image_path)
    aud_hash = get_file_hash(audio_path)
    timestamp = int(time.time())
    output_path = str(OUTPUT_DIR / f"avatar_{img_hash}_{aud_hash}_{timestamp}.mp4")

    # Определяем seed
    actual_seed = seed if seed >= 0 else None

    progress(0.2, desc="Генерирую видео через Sonic (GPU)...")

    # Запускаем Sonic
    ret = sonic_pipeline.process(
        image_path=image_path,
        audio_path=audio_path,
        output_path=output_path,
        min_resolution=min_resolution,
        inference_steps=inference_steps,
        dynamic_scale=dynamic_scale,
        keep_resolution=False,
        seed=actual_seed,
    )

    progress(0.95, desc="Видео готово!")

    if ret != 0 or not os.path.exists(output_path):
        return None

    return output_path


def full_pipeline(
    image,
    text,
    voice_name,
    audio_file,
    use_text_input,
    dynamic_scale,
    min_resolution,
    inference_steps,
    seed,
    speech_rate,
    speech_pitch,
    progress=gr.Progress(track_tqdm=True),
):
    """Полный пайплайн: текст/аудио + фото → видео."""
    if image is None:
        raise gr.Error("Загрузите фотографию!")

    # Шаг 1: Получаем аудио
    if use_text_input:
        if not text or not text.strip():
            raise gr.Error("Введите текст для озвучки!")

        progress(0.05, desc="Генерирую речь из текста...")
        voice_id = VOICE_OPTIONS.get(voice_name, "ru-RU-DmitryNeural")
        rate_str = f"{speech_rate:+d}%"
        pitch_str = f"{speech_pitch:+d}Hz"
        audio_path = asyncio.run(text_to_speech(text, voice_id, rate_str, pitch_str))
        progress(0.15, desc="Речь сгенерирована!")
    else:
        if audio_file is None:
            raise gr.Error("Загрузите аудио файл!")
        audio_path = audio_file

    # Шаг 2: Генерируем видео
    progress(0.2, desc="Запускаю Sonic на GPU...")
    video_path = generate_avatar_video(
        image, audio_path, dynamic_scale,
        min_resolution, inference_steps, seed, progress,
    )

    if video_path is None:
        raise gr.Error(
            "Ошибка генерации. Возможные причины:\n"
            "- Лицо не обнаружено на фото (нужно фронтальное фото)\n"
            "- Фото слишком маленькое (мин. 256x256)\n"
            "Попробуйте другое фото."
        )

    return video_path, audio_path


def toggle_input_mode(use_text):
    """Переключает между текстовым вводом и загрузкой аудио."""
    return (
        gr.update(visible=use_text),
        gr.update(visible=not use_text),
    )


# --- Gradio UI ---
with gr.Blocks(
    title="Digital Avatar Generator",
    theme=gr.themes.Soft(primary_hue="blue"),
    css="""
    .main-title { text-align: center; margin-bottom: 0.5em; }
    .subtitle { text-align: center; color: #666; margin-bottom: 1.5em; }
    .gpu-badge {
        text-align: center;
        padding: 6px 12px;
        background: #1a7f37;
        color: white;
        border-radius: 6px;
        display: inline-block;
        font-size: 14px;
        margin-bottom: 1em;
    }
    """,
) as app:
    gr.HTML("<h1 class='main-title'>Digital Avatar Generator</h1>")
    gr.HTML(
        "<p class='subtitle'>"
        "Sonic (Tencent, CVPR 2025) &mdash; прямой запуск на GPU. "
        "Качество 8.5/10, без очередей, без лимитов."
        "</p>"
    )
    gr.HTML("<div style='text-align:center'><span class='gpu-badge'>GPU: прямой запуск Sonic</span></div>")

    with gr.Row():
        # --- Левая колонка: входные данные ---
        with gr.Column(scale=1):
            gr.Markdown("### Входные данные")

            image_input = gr.Image(
                label="Фото (портрет, фронтально)",
                type="filepath",
                height=300,
            )

            use_text_input = gr.Checkbox(
                label="Использовать текст (TTS)",
                value=True,
                info="Вкл — ввод текста, Выкл — загрузка аудио",
            )

            # Группа текстового ввода
            with gr.Group(visible=True) as text_group:
                text_input = gr.Textbox(
                    label="Текст для озвучки",
                    placeholder="Привет! Я — ваш цифровой аватар...",
                    lines=4,
                    max_lines=10,
                )
                voice_select = gr.Dropdown(
                    label="Голос",
                    choices=list(VOICE_OPTIONS.keys()),
                    value="Русский (мужской) — Dmitri",
                )
                with gr.Row():
                    speech_rate = gr.Slider(
                        label="Скорость речи (%)",
                        minimum=-50,
                        maximum=50,
                        value=0,
                        step=5,
                    )
                    speech_pitch = gr.Slider(
                        label="Высота голоса (Hz)",
                        minimum=-50,
                        maximum=50,
                        value=0,
                        step=5,
                    )

            # Группа загрузки аудио
            with gr.Group(visible=False) as audio_group:
                audio_input = gr.Audio(
                    label="Аудио файл",
                    type="filepath",
                )

            with gr.Accordion("Настройки генерации", open=False):
                dynamic_scale = gr.Slider(
                    label="Интенсивность анимации",
                    minimum=0.1,
                    maximum=2.0,
                    value=1.0,
                    step=0.05,
                    info="0.5 = спокойно, 1.0 = норма, 2.0 = выразительно",
                )
                min_resolution = gr.Slider(
                    label="Минимальное разрешение (px)",
                    minimum=256,
                    maximum=1024,
                    value=512,
                    step=64,
                    info="Выше = качественнее, но медленнее",
                )
                inference_steps = gr.Slider(
                    label="Шаги генерации",
                    minimum=10,
                    maximum=50,
                    value=25,
                    step=5,
                    info="Больше = качественнее, но медленнее (25 оптимально)",
                )
                seed = gr.Number(
                    label="Seed (-1 = случайный)",
                    value=-1,
                    precision=0,
                    info="Фиксированный seed = воспроизводимый результат",
                )

            generate_btn = gr.Button(
                "Сгенерировать видео",
                variant="primary",
                size="lg",
            )

        # --- Правая колонка: результат ---
        with gr.Column(scale=1):
            gr.Markdown("### Результат")

            video_output = gr.Video(
                label="Сгенерированное видео",
                height=400,
            )
            audio_output = gr.Audio(
                label="Аудио (TTS)",
                visible=True,
            )

    # --- Информация ---
    with gr.Accordion("Как это работает?", open=False):
        gr.Markdown("""
**Пайплайн генерации (всё на GPU, без внешних API):**

1. **Текст → Речь** — Edge-TTS (Microsoft, бесплатно, 100+ языков)
2. **Фото + Речь → Видео** — Sonic (Tencent, CVPR 2025) на GPU

**Советы для лучшего качества:**
- Фронтальное фото с нейтральным выражением лица
- Разрешение фото минимум 512x512 px, идеально 1024x1024
- Однотонный фон
- Лицо занимает 30-70% кадра
- Для длинных видео разбивайте текст на части по 30-60 секунд

**Настройки:**
- Интенсивность 1.0 — оптимально для разговорного видео
- Шаги 25 — баланс качество/скорость
- Разрешение 512 — стандарт, 768+ для крупных планов
        """)

    with gr.Accordion("Сравнение качества моделей", open=False):
        gr.Markdown("""
| Модель | Качество | GPU | Стоимость | Лучше для |
|--------|----------|-----|-----------|-----------|
| **HeyGen** | 9/10 | Облако | $29+/мес | Профессиональный контент |
| **Sonic** (этот app) | 8.5/10 | 32 GB | ~$0.50/час | Соцсети, контент |
| **HunyuanVideo-Avatar** | 9/10 | 24-96 GB | ~$1/час | Макс. качество |
| **LivePortrait+LatentSync** | 7.5/10 | 4-8 GB | $0 | M1/M2/M3 Mac |
| **Ditto** | 8/10 | 16 GB | ~$0.30/час | Realtime |
| **SadTalker** | 5.5/10 | 4 GB | $0 | Быстрые прототипы |
        """)

    # --- Events ---
    use_text_input.change(
        fn=toggle_input_mode,
        inputs=[use_text_input],
        outputs=[text_group, audio_group],
    )

    generate_btn.click(
        fn=full_pipeline,
        inputs=[
            image_input,
            text_input,
            voice_select,
            audio_input,
            use_text_input,
            dynamic_scale,
            min_resolution,
            inference_steps,
            seed,
            speech_rate,
            speech_pitch,
        ],
        outputs=[video_output, audio_output],
    )


if __name__ == "__main__":
    # Предзагрузка модели при старте
    print("=" * 50)
    print("Digital Avatar Generator — Sonic на GPU")
    print("=" * 50)
    try:
        init_sonic()
    except Exception as e:
        print(f"Sonic не загружен (нет GPU?): {e}")
        print("UI запустится, но генерация не будет работать без GPU.")
    print("Запускаю Gradio UI...")

    app.launch(
        server_name="0.0.0.0",
        server_port=7860,
        share=True,  # share=True для доступа через RunPod
        show_error=True,
    )
