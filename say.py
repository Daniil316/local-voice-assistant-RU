# ------------------ Озвучка (Silero TTS) -------------------
from __future__ import annotations

import os
import re
import threading
import time
import warnings

import numpy as np
import sounddevice as sd
import torch
from num2words import num2words

SAMPLE_RATE = 24_000

_model_lock = threading.Lock()
_play_lock = threading.Lock()
_stop_event = threading.Event()
_model = None

# Базовый словарь транслитерации, чтобы Silero не глотала популярные английские слова
EN_TO_RU = {
    "python": "пайтон",
    "windows": "виндоус",
    "google": "гугл",
    "youtube": "ютуб",
    "discord": "дискорд",
    "telegram": "телеграм",
    "steam": "стим",
    "chrome": "хром",
    "ollama": "оллама",
    "gemma": "джемма",
    "vosk": "воск",
    "silero": "силеро",
    "media": "медиа",
    "ok": "окей",
    "okay": "окей",
    "error": "эррор",
    "cpu": "цэ пэ у",
    "gpu": "джи пи ю",
    "ram": "оперативка",
    "vram": "видеопамять",
    "fps": "фпс",
    "ping": "пинг",
    "wi-fi": "вайфай",
    "wifi": "вайфай",
    "bluetooth": "блютуз",
    "nvidia": "энвидиа",
    "rtx": "эр тэ икс",
    "png": "пэ эн гэ",
    "mp4": "эм пэ четыре",
}

_EN_PATTERN = re.compile(
    r"\b(" + "|".join(re.escape(k) for k in sorted(EN_TO_RU, key=len, reverse=True)) + r")\b",
    re.IGNORECASE,
)


def _replace_en(match: re.Match[str]) -> str:
    return EN_TO_RU.get(match.group(0).lower(), match.group(0))


def clean_for_speech(text: str) -> str:
    """Убирает код и лишние символы, транслитерирует частые англ. слова, заменяет числа словами."""

    text = re.sub(r"```[\s\S]*?```", " ", text)
    text = re.sub(r"`([^`]*)`", r"\1", text)

    # Переводим частые английские термины на кириллицу до очистки латиницы
    text = _EN_PATTERN.sub(_replace_en, text)

    def number_to_words(match: re.Match[str]) -> str:
        try:
            return num2words(int(match.group()), lang="ru")
        except (ValueError, OverflowError):
            return match.group()

    text = re.sub(r"\d+", number_to_words, text)
    text = re.sub(r"[^А-Яа-яЁё\s.,!?;:()\-]", " ", text)
    text = re.sub(r"\s+", " ", text).strip()

    if len(text) > 850:
        shortened = text[:850]
        last_sentence = max(
            shortened.rfind("."),
            shortened.rfind("!"),
            shortened.rfind("?"),
        )
        text = shortened[:last_sentence + 1] if last_sentence > 300 else shortened

    return text


def _load_model():
    """Потокобезопасно загружает модель Silero один раз."""
    global _model

    if _model is None:
        with _model_lock:
            if _model is None:
                torch.set_num_threads(max(1, min(4, os.cpu_count() or 1)))

                with warnings.catch_warnings():
                    warnings.filterwarnings(
                        "ignore",
                        message=r"TypedStorage is deprecated.*",
                        category=UserWarning,
                    )

                    model, _ = torch.hub.load(
                        repo_or_dir="snakers4/silero-models",
                        model="silero_tts",
                        language="ru",
                        speaker="v5_ru",
                        trust_repo=True,
                        verbose=False,
                    )

                model.to(torch.device("cpu"))
                _model = model

    return _model


def synthesize_speech(text: str) -> np.ndarray | None:
    """Генерирует аудиомассив (float32) из текста без воспроизведения."""
    clean_text = clean_for_speech(text)
    if not clean_text:
        return None

    model = _load_model()
    with torch.inference_mode():
        audio = model.apply_tts(
            text=clean_text,
            speaker="xenia",
            sample_rate=SAMPLE_RATE,
        )

    if hasattr(audio, "detach"):
        audio = audio.detach().cpu().numpy()

    return np.asarray(audio, dtype=np.float32).squeeze()


def stop_speech() -> None:
    """Мгновенно останавливает текущее воспроизведение речи."""
    _stop_event.set()
    try:
        sd.stop()
    except Exception:
        pass


def play_audio(audio: np.ndarray | None) -> None:
    """Воспроизводит готовый аудиомассив через выделенный OutputStream с поддержкой прерывания."""
    if audio is None or audio.size == 0:
        return

    with _play_lock:
        _stop_event.clear()

        try:
            with sd.OutputStream(
                samplerate=SAMPLE_RATE,
                channels=1,
                dtype="float32",
            ) as stream:
                chunk_size = 2400  # 0.1 сек на чанк для мгновенной реакции на stop_speech()
                total = len(audio)
                pos = 0

                while pos < total and not _stop_event.is_set():
                    end = min(pos + chunk_size, total)
                    chunk = np.ascontiguousarray(audio[pos:end].reshape(-1, 1))
                    stream.write(chunk)
                    pos = end

                if not _stop_event.is_set():
                    # Небольшая пауза, чтобы буфер драйвера успел доиграть хвост фразы
                    time.sleep(0.05)

        except Exception as exc:
            print(f"[Озвучка недоступна: {exc}]")


def say(text: str, print_text: bool = True) -> None:
    """Совместимая обёртка: синтезирует и сразу произносит текст."""
    text = (text or "").strip()
    if not text:
        return

    if print_text:
        print(f"\nИИ: {text}")

    try:
        audio = synthesize_speech(text)
        play_audio(audio)
    except Exception as exc:
        print(f"[Озвучка недоступна: {exc}]")
