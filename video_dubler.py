import sys
import asyncio
import os
import tempfile
import time
import random
from datetime import timedelta

import whisper
#from moviepy.editor import VideoFileClip, AudioFileClip, CompositeAudioClip
from moviepy.video.io.VideoFileClip import VideoFileClip
from moviepy.audio.io.AudioFileClip import AudioFileClip
from moviepy.audio.AudioClip import CompositeAudioClip

from edge_tts import Communicate
from edge_tts.exceptions import NoAudioReceived
from pydub import AudioSegment
from googletrans import Translator


model = None


async def generate_tts(text: str, voice: str = "ru-RU-SvetlanaNeural", max_retries: int = 4) -> str | None:
    """Генерирует TTS с несколькими попытками и fallback на тишину"""
    text = text.strip()
    if not text or len(text) < 2:
        print(f"Пропуск пустого/короткого текста: '{text}'")
        return None

    for attempt in range(max_retries):
        try:
            communicate = Communicate(text, voice)
            with tempfile.NamedTemporaryFile(delete=False, suffix=".mp3") as tmp_file:
                await communicate.save(tmp_file.name)
            return tmp_file.name

        except NoAudioReceived:
            print(f"NoAudioReceived: '{text[:60]}...' (попытка {attempt+1}/{max_retries})")
            await asyncio.sleep(1.5 + attempt * 1.8)

        except Exception as e:
            print(f"edge_tts ошибка: {type(e).__name__} → {e}")
            await asyncio.sleep(2.0)

    print(f"Не удалось сгенерировать TTS после {max_retries} попыток → вставляем тишину")
    silence_path = tempfile.NamedTemporaryFile(delete=False, suffix=".mp3").name
    duration_sec = 1.2 if len(text) > 40 else 0.8
    os.system(
        f'ffmpeg -f lavfi -i anullsrc=r=44100:cl=mono -t {duration_sec} '
        f'-c:a libmp3lame -y "{silence_path}" >nul 2>&1'
    )
    return silence_path


def adjust_speed_to_fit(tts_path: str | None, target_duration_sec: float) -> str | None:
    if tts_path is None or not os.path.exists(tts_path):
        return None

    try:
        audio = AudioSegment.from_mp3(tts_path)
        current_ms = len(audio)
        if current_ms < 50:
            return tts_path  # почти тишина — оставляем как есть

        target_ms = int(target_duration_sec * 1000)
        speed_factor = current_ms / target_ms
        speed_factor = max(0.70, min(1.45, speed_factor))

        new_fr = int(audio.frame_rate * speed_factor)
        adjusted = audio._spawn(audio.raw_data, overrides={"frame_rate": new_fr})
        adjusted = adjusted.set_frame_rate(44100)

        # Жёсткая подгонка длительности
        if len(adjusted) > target_ms:
            adjusted = adjusted[:target_ms]
        elif len(adjusted) < target_ms - 80:
            silence = AudioSegment.silent(duration=target_ms - len(adjusted))
            adjusted = adjusted + silence

        out_path = tts_path.replace(".mp3", "_adj.mp3")
        adjusted.export(out_path, format="mp3", bitrate="96k")
        return out_path

    except Exception as e:
        print(f"Ошибка adjust_speed: {e}")
        return tts_path  # на всякий случай возвращаем оригинал


def transcribe_audio(audio_path: str):
    global model
    if model is None:
        print("Загружаем модель whisper small...")
        model = whisper.load_model("small")

    print(f"Транскрипция → {audio_path}")
    result = model.transcribe(audio_path, language="en", fp16=False)
    segments = [(s["start"], s["end"], s["text"].strip()) for s in result["segments"] if s["text"].strip()]
    return segments


def translate_segments(segments):
    translator = Translator()
    translated = []

    for start, end, text in segments:
        if not text:
            continue
        for attempt in range(3):
            try:
                tr = translator.translate(text, src="en", dest="ru").text.strip()
                translated.append((start, end, tr))
                time.sleep(random.uniform(0.4, 1.2))
                break
            except Exception as e:
                print(f"Перевод ошибка (попытка {attempt+1}): {e}")
                time.sleep(1.8 + attempt)
        else:
            print("Перевод не удался → оставляем английский")
            translated.append((start, end, text))

    return translated


async def create_dubbed_audio(video_path: str, translated_segments, output_audio_path: str, voice: str):
    video = VideoFileClip(video_path)
    audio_clips = []

    print(f"Генерация озвучки — {len(translated_segments)} сегментов")

    for i, (start, end, text) in enumerate(translated_segments, 1):
        print(f"  {i:2d}/{len(translated_segments)} | {start:5.1f}→{end:5.1f} | {text[:68]}...")
        target_dur = end - start

        tts_path = await generate_tts(text, voice=voice)
        if tts_path is None:
            tts_path = tempfile.NamedTemporaryFile(delete=False, suffix=".mp3").name
            os.system(
                f'ffmpeg -f lavfi -i anullsrc -t {target_dur:.2f} -c:a libmp3lame -y "{tts_path}" >nul 2>&1'
            )

        adjusted_path = adjust_speed_to_fit(tts_path, target_dur)

        if adjusted_path and os.path.exists(adjusted_path) and os.path.getsize(adjusted_path) > 800:
            try:
                clip = AudioFileClip(adjusted_path)

                # Обрезаем, если TTS вышел длиннее
                actual_dur = clip.duration
                if actual_dur is None:
                    print(f"   Сегмент {i}: duration is None → пропуск")
                    continue

                if actual_dur > target_dur + 0.05:
                    clip = clip.subclipped(0, target_dur)
                elif actual_dur < target_dur - 0.1:
                    # можно добавить тишину, но для простоты оставим как есть или дополним позже в Composite
                    pass

                # Самое важное — позиционирование
                clip = clip.with_start(start)

                audio_clips.append(clip)

            except Exception as e:
                print(f"   Ошибка загрузки/обработки аудио сегмента {i}: {type(e).__name__} → {e}")
        else:
            print(f"   Пропущен сегмент {i} — пустой/битый файл")

        # Уборка временных файлов
        for p in (tts_path, adjusted_path):
            if p and p != adjusted_path and os.path.exists(p):
                try:
                    os.unlink(p)
                except:
                    pass

    if not audio_clips:
        print("Критическая ошибка: не создано ни одного аудио-клипа!")
        video.close()
        raise RuntimeError("Нет аудио для дубляжа")

    print("Компонуем аудио-дорожку...")
    dubbed = CompositeAudioClip(audio_clips)
    dubbed = dubbed.with_duration(video.duration)  # важный фикс!

    print(f"Сохраняем дубляж → {output_audio_path}")
    try:
        dubbed.write_audiofile(
            output_audio_path,
            codec="libmp3lame",
            bitrate="128k",
            fps=44100,
            logger=None
        )
    except Exception as e:
        print(f"Ошибка при записи dubbed_audio: {e}")
        raise

    size_kb = os.path.getsize(output_audio_path) / 1024
    print(f"Создан файл {output_audio_path}  ({size_kb:.1f} KB)")

    if size_kb < 4:
        raise RuntimeError(f"Файл {output_audio_path} слишком маленький — дубляж не удался")

    # очистка
    for clip in audio_clips:
        clip.close()
    dubbed.close()
    video.close()


async def main():
    start_time = time.time()

    print("\n=== Видео-дубляж EN → RU  (2025 edition) ===\n")

    if len(sys.argv) < 3:
        print("Использование: python video_dubber.py input.mp4 output.mp4 [--voice ru-RU-DmitryNeural]")
        sys.exit(1)

    input_video  = sys.argv[1]
    output_video = sys.argv[2]
    voice = "ru-RU-SvetlanaNeural"

    if "--voice" in sys.argv:
        idx = sys.argv.index("--voice") + 1
        if idx < len(sys.argv):
            voice = sys.argv[idx]

    print(f"Вход  : {input_video}")
    print(f"Выход : {output_video}")
    print(f"Голос : {voice}\n")

    if not os.path.isfile(input_video):
        print(f"Файл не найден: {input_video}")
        sys.exit(2)

    # ─── 1. Получаем длительность ─────────────────────────────────────
    video = VideoFileClip(input_video)
    duration = video.duration
    print(f"Длительность видео: {timedelta(seconds=int(duration))} ({duration:.1f} с)")
    video.close()

    # ─── 2. Извлечение аудио ──────────────────────────────────────────
    temp_audio = "temp_audio.wav"
    print("Извлечение оригинальной аудиодорожки...")
    video = VideoFileClip(input_video)
    video.audio.write_audiofile(temp_audio, codec="pcm_s16le", logger=None)
    video.close()

    # ─── 3. Транскрипция ──────────────────────────────────────────────
    print("Whisper → транскрипция (en)...")
    segments = transcribe_audio(temp_audio)
    print(f"Найдено сегментов: {len(segments)}")

    # ─── 4. Перевод ───────────────────────────────────────────────────
    print("Перевод на русский (Google Translate)...")
    translated = translate_segments(segments)

    # ─── 5. Дубляж ────────────────────────────────────────────────────
    dubbed_path = "dubbed_audio.mp3"
    print("\nГенерация русской озвучки (edge-tts)...")
    await create_dubbed_audio(input_video, translated, dubbed_path, voice)

    # ─── 6. Финальное видео ───────────────────────────────────────────
    print("\nСборка финального видео...")
    video = VideoFileClip(input_video)
    new_audio = AudioFileClip(dubbed_path)
    final = video.with_audio(new_audio)

    print(f"Запись → {output_video}")
    final.write_videofile(
        output_video,
        codec="libx264",
        audio_codec="aac",
        bitrate="2500k",
        logger=None,
        preset="medium"
    )

    # ─── Cleanup ──────────────────────────────────────────────────────
    for f in (temp_audio, dubbed_path):
        if os.path.exists(f):
            try:
                os.unlink(f)
            except:
                pass

    video.close()
    new_audio.close()
    final.close()

    took = time.time() - start_time
    print("\n" + "═" * 70)
    print("ГОТОВО!")
    print(f"Время обработки : {timedelta(seconds=int(took))} ({took:.1f} сек)")
    print(f"Скорость         : ×{took / duration:.2f}")
    print("═" * 70)


if __name__ == "__main__":
    try:
        asyncio.run(main())
    except KeyboardInterrupt:
        print("\nПрервано пользователем.")
    except Exception as e:
        print(f"\nКритическая ошибка:\n{type(e).__name__}: {e}")
        sys.exit(1)