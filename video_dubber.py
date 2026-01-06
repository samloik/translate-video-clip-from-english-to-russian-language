import sys
import whisper
from moviepy.editor import VideoFileClip, AudioFileClip, CompositeAudioClip
from edge_tts import Communicate
import asyncio
from pydub import AudioSegment
from googletrans import Translator
from datetime import timedelta
import os
import tempfile

model = None  # Глобальная модель Whisper


# async def generate_tts(text, voice="ru-RU-SvetlanaNeural", rate="+0%"):
#     """Генерирует TTS и возвращает путь к временному файлу"""
#     if not text.strip():
#         return None
#
#     communicate = Communicate(text, voice, rate=rate)
#     tmp_file = tempfile.NamedTemporaryFile(delete=False, suffix=".mp3")
#     await communicate.save(tmp_file.name)
#     return tmp_file.name


async def generate_tts(text, voice="ru-RU-SvetlanaNeural", target_duration=None):
    if not text.strip():
        return None

    rate = "+0%"  # по умолчанию
    if target_duration:
        # Примерный расчёт: сначала генерируем без rate, измеряем, потом подгоняем
        # Но проще: генерируем с базовым, потом adjust как раньше
        # Или используй SSML для rate (см. ниже)
        pass

    communicate = Communicate(text, voice, rate=rate)
    tmp_file = tempfile.NamedTemporaryFile(delete=False, suffix=".mp3")
    await communicate.save(tmp_file.name)
    tmp_file.close()  # Важно закрыть
    return tmp_file.name



def adjust_speed_to_fit(tts_path, target_duration_sec):
    """Ускоряет/замедляет аудио, чтобы оно ровно уместилось в target_duration_sec"""
    if tts_path is None:
        return None

    audio = AudioSegment.from_mp3(tts_path)
    current_duration = len(audio) / 1000.0  # в секундах

    if current_duration == 0:
        return tts_path

    speed_factor = current_duration / target_duration_sec
    # Ограничиваем изменение скорости (±40%), чтобы голос не искажался сильно
    speed_factor = max(0.7, min(1.4, speed_factor))

    new_rate = int(audio.frame_rate * speed_factor)
    adjusted_audio = audio._spawn(audio.raw_data, overrides={"frame_rate": new_rate})
    adjusted_audio = adjusted_audio.set_frame_rate(44100)  # Нормализуем

    adjusted_path = tts_path.replace(".mp3", "_adjusted.mp3")
    adjusted_audio.export(adjusted_path, format="mp3")

    # НЕ удаляем оригинал здесь — он может быть ещё открыт pydub
    # os.unlink(tts_path)  # Убрали эту строку

    return adjusted_path


def transcribe_audio(audio_path):
    global model
    if model is None:
        model = whisper.load_model("small")  # Или "medium" для лучшей точности
    result = model.transcribe(audio_path, language="en")

    segments = []
    for seg in result['segments']:
        start = seg['start']
        end = seg['end']
        text = seg['text'].strip()
        segments.append((start, end, text))
    return segments


def translate_segments(segments):
    translator = Translator()
    translated = []
    for start, end, text in segments:
        if text:
            trans_text = translator.translate(text, src='en', dest='ru').text
            translated.append((start, end, trans_text))
    return translated


async def create_dubbed_audio(video_path, translated_segments, output_audio_path):
    video = VideoFileClip(video_path)
    original_audio = video.audio

    # Создаём пустой трек
    dub_clips = []

    for start, end, text in translated_segments:
        target_duration = end - start

        # Сначала генерируем без изменения скорости
        tts_path = await generate_tts(text)

        # Затем подгоняем скорость
        adjusted_path = adjust_speed_to_fit(tts_path, target_duration)

        if adjusted_path:
            dub_clip = AudioFileClip(adjusted_path).set_start(start).set_end(end)
            dub_clips.append(dub_clip)

    # Компонуем дубляж
    dubbed_audio = CompositeAudioClip(dub_clips)

    # Миксуем с оригиналом (тише оригинал, если хочешь сохранить фон) или полностью заменяем
    # Вариант 1: Полная замена
    final_audio = dubbed_audio

    # Вариант 2: Микс (оригинал тихо на фоне)
    # final_audio = CompositeAudioClip([dubbed_audio.volumex(1.0), original_audio.volumex(0.2)])

    final_audio.write_audiofile(output_audio_path, codec='aac')

    # Очистка временных файлов
    for clip in dub_clips:
        if clip.reader and hasattr(clip.reader, 'close'):
            clip.reader.close_proc()


async def main():
    # if len(sys.argv) != 3:
    #     print("Использование: python video_dubber.py input_video.mp4 output_video.mp4")
    #     sys.exit(1)

    # input_video = sys.argv[1]
    # output_video = sys.argv[2]
    input_video = 'input_video.mp4'
    output_video = 'output_video.mp4'

    # Извлекаем аудио
    video = VideoFileClip(input_video)
    audio_path = "temp_audio.wav"
    video.audio.write_audiofile(audio_path, codec='pcm_s16le')

    print("Транскрипция...")
    segments = transcribe_audio(audio_path)

    print("Перевод...")
    translated_segments = translate_segments(segments)

    print("Генерация озвучки (это займёт время)...")
    dubbed_audio_path = "dubbed_audio.aac"
    await create_dubbed_audio(input_video, translated_segments, dubbed_audio_path)

    print("Сборка финального видео...")
    dubbed_audio = AudioFileClip(dubbed_audio_path)
    final_video = video.set_audio(dubbed_audio)
    final_video.write_videofile(output_video, codec='libx264', audio_codec='aac')

    # # Очистка
    # os.unlink(audio_path)
    # os.unlink(dubbed_audio_path)
    # print(f"Готово! Дубляж в {output_video}")
    #


    # Очистка (опционально, в конце)
    try:
        os.unlink(audio_path)
        os.unlink(dubbed_audio_path)
        # Если хочешь удалить все временные MP3 от TTS (их будет много)
        import glob
        for temp_mp3 in glob.glob("tmp*_adjusted.mp3") + glob.glob("tmp*.mp3"):
            try:
                os.unlink(temp_mp3)
            except:
                pass  # Если всё ещё занят — оставим
    except:
        pass

    print(f"Готово! Дубляж в {output_video}")


if __name__ == "__main__":
    asyncio.run(main())
