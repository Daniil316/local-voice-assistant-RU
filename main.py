# -------------------- Импорты --------------------

from __future__ import annotations

import ctypes
import json
import queue
import re
import subprocess
import threading
import time
import webbrowser
from collections import deque
from datetime import datetime
from pathlib import Path
from urllib.parse import quote_plus

import cv2
import keyboard
import mss
import numpy as np
import sounddevice as sd
from ollama import chat
from vosk import KaldiRecognizer, Model, SetLogLevel

from gui import AssistantWindow
from say import _load_model, play_audio, stop_speech, synthesize_speech

# -------------------- Настройки --------------------

BASE_DIR = Path(__file__).resolve().parent
MODEL_DIR = BASE_DIR / "vosk-model-ru-0.42"
HISTORY_FILE = BASE_DIR / "chat_history.txt"
MEDIA_DIR = BASE_DIR / "Media"

OLLAMA_MODEL = "gemma4:e2b"
SAMPLE_RATE = 16_000
MIC_DEVICE = None
HOTKEY_SCAN_CODE = 41  # Клавиша Ё

SYSTEM_PROMPT = (
    "Ты — локальный голосовой ассистент на компьютере Windows. "
    "Общайся мирно, дружелюбно, простым языком, максимально лаконично и кратко (1-2 предложения), на 'ты'. "
    "Если пользователь просит написать код, скрипт или программу — пиши полноценный рабочий код в тройных обратных кавычках. "
    "Выполняй всё, что тебе говорят. У тебя есть доступ к инструментам управления компьютером — "
    "обязательно вызывай их, если пользователь просит открыть программу, изменить громкость, "
    "сделать скриншот, записать экран, поставить таймер, найти что-то в интернете или управлять окном. "
    "Если пользователь просто болтает, задаёт вопрос или просит написать код — отвечай текстом без вызова инструментов. "
    "Пользователь использует голосовой ввод, поэтому некоторые слова могут распознаваться с ошибками "
    "или заменяться похожими по звучанию — старайся понимать смысл из контекста."
)

OLLAMA_OPTIONS = {
    "temperature": 0.4,
    "num_ctx": 4096,
    "num_predict": 2048,
}

MEDIA_DIR.mkdir(exist_ok=True)
SetLogLevel(-1)

# -------------------- Состояние программы --------------------

ui: AssistantWindow | None = None
ui_lock = threading.Lock()

history: deque[dict[str, str]] = deque(maxlen=80)
history_lock = threading.Lock()

request_queue: queue.Queue[tuple[str, str | None] | None] = queue.Queue()
speech_text_queue: queue.Queue[str | None] = queue.Queue()
speech_audio_queue: queue.Queue[np.ndarray | None] = queue.Queue(maxsize=4)

shutdown_event = threading.Event()
speech_ready = threading.Event()
speech_cancel_event = threading.Event()

voice_pressed = threading.Event()
listen_lock = threading.Lock()

pre_roll_blocks: deque[bytes] = deque(maxlen=4)
active_audio_queue: queue.Queue[bytes] | None = None
capture_active = False

audio_stream = None
keyboard_hook = None

recorder_lock = threading.Lock()
recorder_thread: threading.Thread | None = None
recorder_stop = threading.Event()
recorder_path: Path | None = None


# -------------------- Безопасное общение с GUI --------------------

def set_status(text: str) -> None:
    with ui_lock:
        if ui is not None:
            ui.set_status(text)


def show_message(role: str, text: str) -> None:
    with ui_lock:
        if ui is not None:
            ui.add_message(role, text)


def ui_stream_start() -> None:
    with ui_lock:
        if ui is not None and hasattr(ui, "stream_start"):
            ui.stream_start()


def ui_stream_piece(piece: str) -> None:
    with ui_lock:
        if ui is not None and hasattr(ui, "stream_piece"):
            ui.stream_piece(piece)


def ui_stream_end() -> None:
    with ui_lock:
        if ui is not None and hasattr(ui, "stream_end"):
            ui.stream_end()


# -------------------- История чата --------------------

def load_history() -> None:
    if not HISTORY_FILE.exists():
        return

    try:
        lines = HISTORY_FILE.read_text(encoding="utf-8").splitlines()

        with history_lock:
            for line in lines[-80:]:
                item = json.loads(line)

                if (
                    item.get("role") in {"user", "assistant"}
                    and isinstance(item.get("content"), str)
                    and item["content"].strip()
                ):
                    history.append(item)

    except (OSError, json.JSONDecodeError):
        pass


def remember(role: str, content: str) -> None:
    item = {"role": role, "content": content}

    with history_lock:
        history.append(item)

    try:
        with HISTORY_FILE.open("a", encoding="utf-8") as file:
            file.write(json.dumps(item, ensure_ascii=False) + "\n")
    except OSError:
        pass


# -------------------- Распознавание чисел для быстрых команд --------------------

NUMBER_WORDS = {
    "ноль": 0,
    "один": 1, "одна": 1, "одно": 1,
    "два": 2, "две": 2,
    "три": 3, "четыре": 4, "пять": 5,
    "шесть": 6, "семь": 7, "восемь": 8, "девять": 9,
    "десять": 10, "одиннадцать": 11, "двенадцать": 12,
    "тринадцать": 13, "четырнадцать": 14, "пятнадцать": 15,
    "шестнадцать": 16, "семнадцать": 17, "восемнадцать": 18,
    "девятнадцать": 19, "двадцать": 20, "тридцать": 30,
    "сорок": 40, "пятьдесят": 50, "шестьдесят": 60,
    "семьдесят": 70, "восемьдесят": 80, "девяносто": 90,
    "сто": 100,
}

NUMBER_PATTERN = (
    r"\d+|ноль|один|одна|одно|два|две|три|четыре|пять|шесть|семь|"
    r"восемь|девять|десять|одиннадцать|двенадцать|тринадцать|"
    r"четырнадцать|пятнадцать|шестнадцать|семнадцать|восемнадцать|"
    r"девятнадцать|двадцать|тридцать|сорок|пятьдесят|шестьдесят|"
    r"семьдесят|восемьдесят|девяносто|сто"
)


def find_number(text: str, default: int | None = None) -> int | None:
    match = re.search(
        rf"\b({NUMBER_PATTERN})(?:[\s-]+({NUMBER_PATTERN}))*\b",
        text,
    )
    if not match:
        return default

    words = match.group(0).replace("-", " ").split()

    if len(words) == 1 and words[0].isdigit():
        return int(words[0])

    result = 0
    for word in words:
        result += int(word) if word.isdigit() else NUMBER_WORDS.get(word, 0)

    return result


# -------------------- Конвейер озвучки без пауз + Barge-in --------------------

def enqueue_speech(text: str) -> None:
    text = text.strip()
    if text:
        speech_cancel_event.clear()
        speech_text_queue.put(text)


def interrupt_speech() -> None:
    """Мгновенно прерывает текущую озвучку и очищает очереди фраз."""
    speech_cancel_event.set()
    stop_speech()

    while True:
        try:
            speech_text_queue.get_nowait()
        except queue.Empty:
            break

    while True:
        try:
            speech_audio_queue.get_nowait()
        except queue.Empty:
            break


def tts_synth_worker() -> None:
    """Поток 1: заранее синтезирует аудио для следующих фраз, пока звучит текущая."""
    while not shutdown_event.is_set():
        try:
            text = speech_text_queue.get(timeout=0.1)
        except queue.Empty:
            continue

        if text is None:
            speech_audio_queue.put(None)
            break

        speech_ready.wait()
        if shutdown_event.is_set():
            break

        if speech_cancel_event.is_set():
            continue

        try:
            audio = synthesize_speech(text)
            if audio is not None and not speech_cancel_event.is_set():
                while not shutdown_event.is_set() and not speech_cancel_event.is_set():
                    try:
                        speech_audio_queue.put(audio, timeout=0.1)
                        break
                    except queue.Full:
                        continue
        except Exception as exc:
            show_message("assistant", f"Ошибка синтеза речи: {exc}")


def tts_play_worker() -> None:
    """Поток 2: непрерывно воспроизводит уже готовые аудиофрагменты."""
    while not shutdown_event.is_set():
        try:
            audio = speech_audio_queue.get(timeout=0.1)
        except queue.Empty:
            continue

        if audio is None:
            break

        if speech_cancel_event.is_set():
            continue

        try:
            play_audio(audio)
        except Exception as exc:
            show_message("assistant", f"Ошибка воспроизведения: {exc}")


def warm_up_silero() -> None:
    try:
        _load_model()
    except Exception as exc:
        show_message("assistant", f"Не удалось подготовить озвучку: {exc}")
    finally:
        speech_ready.set()


def warm_up_ollama() -> None:
    try:
        chat(
            model=OLLAMA_MODEL,
            messages=[],
            keep_alive="30m",
        )
    except Exception:
        pass


class SpeechChunker:
    """
    Выделяет предложения и короткие смысловые фразы из потока ответа.
    Текст внутри тройных обратных кавычек не отправляется в озвучку.
    """

    def __init__(self) -> None:
        self.pending = ""
        self.sentence_buffer = ""
        self.in_code = False

    def feed(self, text: str, final: bool = False) -> list[str]:
        self.pending += text
        ready: list[str] = []

        while self.pending:
            fence_index = self.pending.find("```")

            if fence_index >= 0:
                before_fence = self.pending[:fence_index]
                self.pending = self.pending[fence_index + 3:]

                if not self.in_code:
                    ready.extend(self._feed_visible(before_fence))
                self.in_code = not self.in_code
                continue

            if final:
                remaining = self.pending
                self.pending = ""

                if not self.in_code:
                    ready.extend(self._feed_visible(remaining, final=True))
                break

            if len(self.pending) > 2:
                safe = self.pending[:-2]
                self.pending = self.pending[-2:]

                if not self.in_code:
                    ready.extend(self._feed_visible(safe))
            break

        return ready

    def _feed_visible(self, text: str, final: bool = False) -> list[str]:
        ready: list[str] = []
        self.sentence_buffer += text

        while self.sentence_buffer:
            match = re.search(r"[.!?\n](?:\s+|$)", self.sentence_buffer)

            if match:
                end = match.end()
                sentence = self.sentence_buffer[:end].strip()
                self.sentence_buffer = self.sentence_buffer[end:]

                if sentence:
                    ready.append(sentence)
                continue

            if len(self.sentence_buffer) >= 75:
                soft_match = re.search(r"[;:,](?:\s+)", self.sentence_buffer[45:])
                if soft_match:
                    end = 45 + soft_match.end()
                    part = self.sentence_buffer[:end].strip()
                    self.sentence_buffer = self.sentence_buffer[end:]
                    if part:
                        ready.append(part)
                    continue

            if len(self.sentence_buffer) > 180:
                split_at = self.sentence_buffer.rfind(" ", 0, 160)
                if split_at > 50:
                    part = self.sentence_buffer[:split_at].strip()
                    self.sentence_buffer = self.sentence_buffer[split_at + 1:]
                    if part:
                        ready.append(part)
                    continue

            break

        if final and self.sentence_buffer.strip():
            ready.append(self.sentence_buffer.strip())
            self.sentence_buffer = ""

        return ready


# -------------------- Инструменты управления ПК (Tools для Ollama) --------------------

APP_ALIASES = {
    "блокнот": "notepad.exe",
    "калькулятор": "calc.exe",
    "проводник": "explorer.exe",
    "диспетчер задач": "taskmgr.exe",
    "командная строка": "cmd.exe",
}


def open_app(name: str) -> str:
    """
    Открывает приложение или браузер на компьютере.
    Args:
        name: Название программы на русском в нижнем регистре: 'блокнот', 'калькулятор', 'проводник', 'браузер', 'диспетчер задач', 'командная строка'.
    """
    normalized = name.lower().strip()
    if normalized == "браузер":
        webbrowser.open("about:blank")
        return "Открываю браузер."

    executable = APP_ALIASES.get(normalized)
    if not executable:
        return f"Не знаю приложение {name}."

    try:
        creation_flags = getattr(subprocess, "DETACHED_PROCESS", 0)
        subprocess.Popen([executable], shell=False, creationflags=creation_flags)
        return f"Открываю {normalized}."
    except OSError as exc:
        return f"Не получилось открыть {normalized}: {exc}"


def set_volume(action: str, amount: int = 5) -> str:
    """
    Управляет системной громкостью звука на компьютере Windows.
    Args:
        action: Действие со звуком: 'up' (увеличить), 'down' (уменьшить), 'mute' (выключить звук), 'unmute' (включить звук).
        amount: На сколько процентов изменить громкость (целое число от 1 до 100, по умолчанию 5).
    """
    initialized = False

    try:
        import comtypes

        comtypes.CoInitialize()
        initialized = True

        from pycaw.pycaw import AudioUtilities

        device = AudioUtilities.GetSpeakers()
        endpoint = device.EndpointVolume

        if action == "mute":
            endpoint.SetMute(1, None)
            return "Звук выключен."

        if action == "unmute":
            endpoint.SetMute(0, None)
            return "Звук включён."

        current = int(round(endpoint.GetMasterVolumeLevelScalar() * 100))
        step = max(1, min(100, int(amount)))

        if action == "up":
            target = min(100, current + step)
        else:
            target = max(0, current - step)

        endpoint.SetMasterVolumeLevelScalar(target / 100.0, None)
        return f"Громкость — {target} процентов."

    except Exception as exc:
        return f"Не получилось изменить громкость: {exc}"

    finally:
        if initialized:
            try:
                comtypes.CoUninitialize()
            except Exception:
                pass


def take_screenshot() -> str:
    """
    Делает скриншот (снимок) экрана и сохраняет его в папку Media.
    """
    try:
        filename = MEDIA_DIR / f"скриншот_{datetime.now():%Y%m%d_%H%M%S}.png"

        with mss.MSS() as screen:
            screen.shot(output=str(filename))

        return f"Скриншот сохранён: {filename.name}."

    except Exception as exc:
        return f"Не получилось сделать скриншот: {exc}"


def _record_screen() -> None:
    global recorder_path

    filename = MEDIA_DIR / f"запись_{datetime.now():%Y%m%d_%H%M%S}.mp4"
    recorder_path = filename
    target_fps = 12.0
    frame_interval = 1.0 / target_fps

    try:
        with mss.MSS() as screen:
            monitor = screen.monitors[1]
            width = monitor["width"]
            height = monitor["height"]

            writer = cv2.VideoWriter(
                str(filename),
                cv2.VideoWriter_fourcc(*"mp4v"),
                target_fps,
                (width, height),
            )

            if not writer.isOpened():
                show_message("assistant", "Не получилось создать файл записи экрана.")
                return

            try:
                while not recorder_stop.is_set():
                    t_start = time.perf_counter()
                    frame = np.asarray(screen.grab(monitor))[:, :, :3]
                    writer.write(frame)
                    elapsed = time.perf_counter() - t_start
                    sleep_time = frame_interval - elapsed
                    if sleep_time > 0:
                        time.sleep(sleep_time)
            finally:
                writer.release()

    except Exception as exc:
        show_message("assistant", f"Ошибка записи экрана: {exc}")


def start_screen_recording() -> str:
    """
    Запускает запись видео с экрана компьютера.
    """
    global recorder_thread

    with recorder_lock:
        if recorder_thread and recorder_thread.is_alive():
            return "Запись экрана уже идёт."

        recorder_stop.clear()
        recorder_thread = threading.Thread(target=_record_screen, daemon=True)
        recorder_thread.start()

    return "Запись экрана начата."


def stop_screen_recording() -> str:
    """
    Останавливает текущую запись экрана и сохраняет видеофайл.
    """
    with recorder_lock:
        if not recorder_thread or not recorder_thread.is_alive():
            return "Сейчас запись экрана не идёт."

        recorder_stop.set()
        thread = recorder_thread

    thread.join(timeout=3)

    if recorder_path:
        return f"Запись сохранена: {recorder_path.name}."

    return "Запись остановлена."


def manage_window(action: str) -> str:
    """
    Управляет текущим активным окном в Windows.
    Args:
        action: Действие с окном: 'minimize' (свернуть окно) или 'close' (закрыть окно).
    """
    try:
        hwnd = ctypes.windll.user32.GetForegroundWindow()
        if action == "minimize":
            ctypes.windll.user32.ShowWindow(hwnd, 6)
            return "Активное окно свёрнуто."
        if action == "close":
            ctypes.windll.user32.PostMessageW(hwnd, 0x0010, 0, 0)
            return "Закрываю активное окно."
        return "Неизвестное действие с окном."
    except Exception as exc:
        return f"Не получилось выполнить действие с окном: {exc}"


def set_timer(seconds: int, description: str = "") -> str:
    """
    Ставит таймер на заданное количество секунд.
    Args:
        seconds: Длительность таймера в секундах (например, для 5 минут передай 300).
        description: Краткое название или причина таймера, если пользователь её назвал.
    """
    seconds = int(seconds)
    if seconds <= 0:
        return "Скажи, на сколько минут или секунд поставить таймер."

    def timer_finished() -> None:
        note = f": {description}" if description else "."
        message = f"Таймер завершён{note}"
        show_message("assistant", message)
        enqueue_speech(message)

    timer = threading.Timer(seconds, timer_finished)
    timer.daemon = True
    timer.start()

    if seconds >= 3600 and seconds % 3600 == 0:
        return f"Таймер поставлен на {seconds // 3600} часов."
    if seconds >= 60 and seconds % 60 == 0:
        return f"Таймер поставлен на {seconds // 60} минут."
    return f"Таймер поставлен на {seconds} секунд."


def web_search(query: str) -> str:
    """
    Открывает браузер и ищет информацию в Google по заданному запросу.
    Args:
        query: Поисковый запрос пользователя.
    """
    clean_query = query.strip()
    if not clean_query:
        return "Непонятно, что именно нужно найти."

    webbrowser.open("https://www.google.com/search?q=" + quote_plus(clean_query))
    return f"Ищу в браузере: {clean_query}."


AVAILABLE_TOOLS = {
    "open_app": open_app,
    "set_volume": set_volume,
    "take_screenshot": take_screenshot,
    "start_screen_recording": start_screen_recording,
    "stop_screen_recording": stop_screen_recording,
    "manage_window": manage_window,
    "set_timer": set_timer,
    "web_search": web_search,
}

# Регулярка для перехвата «сырых» вызовов функций, если Gemma 4 выплюнула их в текст (напр. web_search{query:<|"|>...<|"|>})
_RAW_TOOL_RE = re.compile(
    r"^\s*(?:<\|call:)?(" + "|".join(re.escape(k) for k in AVAILABLE_TOOLS) + r")\s*\{(.*)\}\s*(?:<call\|>)?\s*$",
    re.DOTALL,
)


def _try_parse_raw_tool_call(text: str) -> tuple[str, dict] | None:
    match = _RAW_TOOL_RE.match(text.strip())
    if not match:
        return None

    func_name = match.group(1)
    body = match.group(2).strip()
    args: dict = {}

    if not body:
        return func_name, args

    cleaned = body.replace('<|"|>', '"')
    json_candidate = "{" + re.sub(r"([a-zA-Z_][a-zA-Z0-9_]*)\s*:", r'"\1":', cleaned) + "}"
    try:
        parsed = json.loads(json_candidate)
        if isinstance(parsed, dict):
            return func_name, parsed
    except json.JSONDecodeError:
        pass

    for part in cleaned.split(","):
        if ":" not in part:
            continue
        k, v = part.split(":", 1)
        k = k.strip().strip('"\'')
        v = v.strip().strip('"\'')
        if v.isdigit():
            args[k] = int(v)
        else:
            args[k] = v

    return func_name, args


# -------------------- Быстрый перехват команд (0 мс, без LLM) --------------------

def fast_command(text: str) -> str | None:
    """
    Мгновенно выполняет чёткие команды без обращения к нейросети.
    Всё нестандартное, сленговое или составное уходит в Ollama с tools.
    """
    command = re.sub(r"\s+", " ", text.lower().strip(" .,!?"))
    if not command:
        return None

    if re.search(
        r"\b(не|не надо|не нужно|не делай|не снимай|не закрывай|"
        r"не открывай|не запускай|не включай|не выключай)\b",
        command,
    ):
        return None

    if (
        re.search(
            r"\b(сделай|сними|сфотографируй|зафиксируй)\b.*"
            r"\b(скрин\w*|снимок экрана|экран)\b",
            command,
        )
        or command in {"скрин", "скриншот", "снимок экрана"}
    ):
        return take_screenshot()

    if re.search(
        r"\b(начни|запусти|включи)\b.*\b(запись экрана|записывать экран)\b",
        command,
    ):
        return start_screen_recording()

    if re.search(
        r"\b(останови|закончи|выключи)\b.*\b(запись|записывать)\b",
        command,
    ):
        return stop_screen_recording()

    if re.search(r"\b(выключи|отключи)\b.*\b(звук|звук на компьютере)\b", command) or command == "мут":
        return set_volume("mute")

    if re.search(r"\b(включи|восстанови|верни)\b.*\b(звук|звук на компьютере)\b", command):
        return set_volume("unmute")

    if re.search(r"\b(увеличь|прибавь|подними)\b.*\b(громкост\w*|звук)\b", command):
        return set_volume("up", find_number(command, 5) or 5)

    if re.search(r"\b(уменьши|убавь|понизь)\b.*\b(громкост\w*|звук)\b", command):
        return set_volume("down", find_number(command, 5) or 5)

    if re.search(r"\b(сверни|минимизируй)\b.*\b(окно|текущее окно)\b", command):
        return manage_window("minimize")

    if re.search(r"\b(закрой)\b.*\b(окно|текущее окно)\b", command):
        return manage_window("close")

    if re.search(r"\b(поставь|запусти|создай)\b.*\bтаймер\b", command):
        amount = find_number(command)
        if amount is not None and amount > 0:
            seconds = amount
            if re.search(r"\b(минут|минуту|минуты)\b", command):
                seconds *= 60
            elif re.search(r"\b(час|часа|часов)\b", command):
                seconds *= 3600
            return set_timer(seconds, "")

    search_match = re.search(
        r"^(?:найди|поищи|загугли)(?:\s+в интернете)?\s+(.+)",
        command,
    )
    if search_match:
        return web_search(search_match.group(1))

    open_match = re.search(
        r"^(?:открой|запусти)\s+(блокнот|калькулятор|проводник|браузер|диспетчер задач|командную строку|командная строка)$",
        command,
    )
    if open_match:
        target = open_match.group(1)
        if target == "командную строку":
            target = "командная строка"
        return open_app(target)

    return None


# -------------------- Ollama: Tool Calling + Безопасный стриминг --------------------

def _execute_tool(func_name: str, func_args: dict) -> str:
    func = AVAILABLE_TOOLS.get(func_name)
    if not func:
        return f"Неизвестная команда: {func_name}."
    try:
        return str(func(**func_args))
    except Exception as exc:
        return f"Ошибка при выполнении {func_name}: {exc}"


def _open_ollama_stream(messages: list[dict], image_path: str | None):
    tools = None if image_path else list(AVAILABLE_TOOLS.values())
    try:
        return chat(
            model=OLLAMA_MODEL,
            messages=messages,
            tools=tools,
            stream=True,
            think=False,
            keep_alive="30m",
            options=OLLAMA_OPTIONS,
        )
    except TypeError:
        # На случай старой версии библиотеки ollama без параметра think
        return chat(
            model=OLLAMA_MODEL,
            messages=messages,
            tools=tools,
            stream=True,
            keep_alive="30m",
            options=OLLAMA_OPTIONS,
        )


def ollama_respond(text: str, image_path: str | None = None) -> str:
    with history_lock:
        previous = list(history)

    if previous and previous[-1]["role"] == "user":
        previous = previous[:-1]

    messages: list[dict] = [{"role": "system", "content": SYSTEM_PROMPT}]
    messages.extend(previous[-12:])

    user_msg: dict = {"role": "user", "content": text or "Что на этом изображении?"}
    if image_path:
        user_msg["images"] = [image_path]
    messages.append(user_msg)

    try:
        stream = _open_ollama_stream(messages, image_path)

        collected: list[str] = []
        chunker = SpeechChunker()
        streaming_started = False
        suppressed_raw_tool = False
        tool_calls = []

        for chunk in stream:
            if shutdown_event.is_set():
                break

            if chunk.message.tool_calls:
                tool_calls.extend(chunk.message.tool_calls)

            piece = chunk.message.content or ""
            if not piece:
                continue

            collected.append(piece)
            full_so_far = "".join(collected).lstrip()

            if not streaming_started:
                if not full_so_far:
                    continue

                # Прячем вывод только если точно пошёл спецтег Gemma или полное имя функции со скобкой
                looks_like_tool = (
                    full_so_far.startswith("<|")
                    or any(
                        full_so_far.startswith(name + "{") or full_so_far.startswith(name + "(")
                        for name in AVAILABLE_TOOLS
                    )
                )
                if looks_like_tool:
                    suppressed_raw_tool = True
                    continue

                streaming_started = True
                ui_stream_start()
                ui_stream_piece(full_so_far)
                for sentence in chunker.feed(full_so_far):
                    enqueue_speech(sentence)
            else:
                ui_stream_piece(piece)
                for sentence in chunker.feed(piece):
                    enqueue_speech(sentence)

        raw_answer = "".join(collected).strip()

        # Проверяем, не выплюнула ли Gemma сырой вызов инструмента в текст
        if not tool_calls and raw_answer:
            parsed_raw = _try_parse_raw_tool_call(raw_answer)
            if parsed_raw is not None:
                func_name, func_args = parsed_raw
                final_reply = _execute_tool(func_name, func_args)
                show_message("assistant", final_reply)
                enqueue_speech(final_reply)
                return final_reply

        # Обычный текстовый ответ без вызова инструментов
        if not tool_calls:
            if suppressed_raw_tool and not streaming_started and raw_answer:
                show_message("assistant", raw_answer)
                enqueue_speech(raw_answer)
                return raw_answer

            for sentence in chunker.feed("", final=True):
                enqueue_speech(sentence)

            answer = raw_answer or "Не получилось получить ответ от модели."

            if not streaming_started:
                show_message("assistant", answer)
            else:
                ui_stream_end()

            return answer

        # Официальный вызов инструментов через Ollama tool_calls
        if streaming_started:
            ui_stream_end()

        results: list[str] = []
        for tool in tool_calls:
            func_name = tool.function.name
            func_args = tool.function.arguments or {}
            results.append(_execute_tool(func_name, func_args))

        final_reply = " ".join(results).strip() or "Готово."
        show_message("assistant", final_reply)
        enqueue_speech(final_reply)
        return final_reply

    except Exception as exc:
        error_text = (
            "Не получилось связаться с Ollama. Проверь, что Ollama запущена "
            f"и модель {OLLAMA_MODEL} скачана. Подробности: {exc}"
        )
        show_message("assistant", error_text)
        enqueue_speech(error_text)
        return error_text


# -------------------- Обработка запросов --------------------

def process_request(text: str, image_path: str | None = None) -> None:
    text = text.strip()
    if not text and not image_path:
        return

    display_text = f"[Изображение: {Path(image_path).name}]\n{text}".strip() if image_path else text
    show_message("user", display_text)
    remember("user", display_text)
    set_status("Обрабатываю запрос…")

    # 1. Мгновенный перехват (0 мс) — только для текстовых/голосовых команд без картинки
    if not image_path:
        instant_reply = fast_command(text)
        if instant_reply is not None:
            show_message("assistant", instant_reply)
            remember("assistant", instant_reply)
            enqueue_speech(instant_reply)
            set_status("Готов · удерживай Ё и говори")
            return

    # 2. Нейросеть с инструментами
    set_status("ИИ отвечает…")
    answer = ollama_respond(text, image_path=image_path)
    remember("assistant", answer)
    set_status("Готов · удерживай Ё и говори")


def request_worker() -> None:
    while not shutdown_event.is_set():
        try:
            item = request_queue.get(timeout=0.05)
        except queue.Empty:
            continue

        if item is None:
            break

        text, image_path = item
        try:
            process_request(text, image_path)
        except Exception as exc:
            message = f"Ошибка обработки запроса: {exc}"
            show_message("assistant", message)
            enqueue_speech(message)
            set_status("Ошибка · можно попробовать ещё раз")


def submit_text(text: str, image_path: str | None = None) -> None:
    text = text.strip()
    if text or image_path:
        interrupt_speech()
        request_queue.put((text, image_path))
        set_status("Запрос принят…")


# -------------------- Vosk и микрофон --------------------

def audio_callback(indata, frames, callback_time, status) -> None:
    data = bytes(indata)
    pre_roll_blocks.append(data)

    q = active_audio_queue
    if capture_active and q is not None:
        try:
            q.put_nowait(data)
        except Exception:
            pass


def listen_while_held(
    model: Model,
    audio_queue: queue.Queue[bytes],
) -> None:
    recognized_parts: list[str] = []
    recognizer = KaldiRecognizer(model, SAMPLE_RATE)

    try:
        while voice_pressed.is_set() or not audio_queue.empty():
            try:
                data = audio_queue.get(timeout=0.02)
            except queue.Empty:
                continue

            if recognizer.AcceptWaveform(data):
                part = json.loads(recognizer.Result()).get("text", "").strip()
                if part:
                    recognized_parts.append(part)

        final_text = json.loads(recognizer.FinalResult()).get("text", "").strip()
        if final_text:
            recognized_parts.append(final_text)

    except Exception as exc:
        show_message("assistant", f"Ошибка распознавания речи: {exc}")

    finally:
        listen_lock.release()

    text = " ".join(recognized_parts).strip()

    if text:
        submit_text(text)
    else:
        set_status("Речь не распознана · попробуй ещё раз")


def on_key_event(event, model: Model) -> None:
    global active_audio_queue, capture_active

    if event.scan_code != HOTKEY_SCAN_CODE:
        return

    if event.event_type == "down" and not voice_pressed.is_set():
        if not listen_lock.acquire(blocking=False):
            set_status("Ещё обрабатываю предыдущую голосовую запись…")
            return

        interrupt_speech()

        new_queue: queue.Queue[bytes] = queue.Queue()
        for block in list(pre_roll_blocks):
            new_queue.put_nowait(block)

        active_audio_queue = new_queue
        capture_active = True
        voice_pressed.set()

        set_status("Слушаю…")

        threading.Thread(
            target=listen_while_held,
            args=(model, new_queue),
            daemon=True,
        ).start()

    elif event.event_type == "up":
        voice_pressed.clear()
        capture_active = False
        active_audio_queue = None


# -------------------- Запуск и завершение --------------------

def main() -> None:
    global ui, audio_stream, keyboard_hook, capture_active, active_audio_queue

    try:
        ctypes.windll.shell32.SetCurrentProcessExplicitAppUserModelID("local.voice.assistant.1")
    except Exception:
        pass

    if not MODEL_DIR.exists():
        raise FileNotFoundError(
            f"Не найдена папка модели Vosk:\n{MODEL_DIR}"
        )

    load_history()

    window = AssistantWindow(on_send=submit_text)
    with ui_lock:
        ui = window

    with history_lock:
        saved_messages = list(history)

    window.add_messages(saved_messages)

    threading.Thread(target=request_worker, daemon=True).start()
    threading.Thread(target=tts_synth_worker, daemon=True).start()
    threading.Thread(target=tts_play_worker, daemon=True).start()

    threading.Thread(target=warm_up_silero, daemon=True).start()
    threading.Thread(target=warm_up_ollama, daemon=True).start()

    def load_voice_system() -> None:
        global audio_stream, keyboard_hook

        try:
            set_status("Загружаю Vosk…")
            model = Model(str(MODEL_DIR))
            sd.check_input_settings(
                device=MIC_DEVICE,
                channels=1,
                dtype="int16",
                samplerate=SAMPLE_RATE,
            )

            audio_stream = sd.RawInputStream(
                samplerate=SAMPLE_RATE,
                blocksize=1600,
                device=MIC_DEVICE,
                dtype="int16",
                channels=1,
                callback=audio_callback,
            )
            audio_stream.start()

            keyboard_hook = keyboard.hook_key(
                HOTKEY_SCAN_CODE,
                lambda event: on_key_event(event, model),
                suppress=True,
            )

            set_status("Готов · удерживай Ё и говори")

        except Exception as exc:
            show_message("assistant", f"Не удалось запустить микрофон или Vosk: {exc}")
            set_status("Ошибка запуска голосового ввода")

    threading.Thread(target=load_voice_system, daemon=True).start()

    try:
        window.run()
    finally:
        shutdown_event.set()
        voice_pressed.clear()
        speech_ready.set()
        interrupt_speech()

        with ui_lock:
            ui = None

        request_queue.put(None)
        speech_text_queue.put(None)

        capture_active = False
        active_audio_queue = None

        if keyboard_hook is not None:
            try:
                keyboard.unhook(keyboard_hook)
            except Exception:
                pass

        if audio_stream is not None:
            try:
                audio_stream.stop()
                audio_stream.close()
            except Exception:
                pass

        if recorder_thread and recorder_thread.is_alive():
            recorder_stop.set()
            recorder_thread.join(timeout=3)


if __name__ == "__main__":
    main()
