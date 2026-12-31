# -------------------- Интерфейс помощника --------------------

from __future__ import annotations

import inspect
import queue
import re
import sys
import threading
import tkinter as tk
from collections import deque
from collections.abc import Callable
from pathlib import Path
from tkinter import filedialog

import customtkinter as ctk
import pystray
from PIL import Image, ImageDraw, ImageTk

# -------------------- Палитра --------------------

BG = "#0A1018"
HEADER_BG = "#0D1724"
FOOTER_BG = "#0D1724"

USER_BUBBLE = "#183653"
ASSISTANT_BUBBLE = "#111E2D"
CODE_BG = "#0A131E"

TEXT = "#EAF1F8"
MUTED = "#91A1B5"
ACCENT = "#86BDF4"
BORDER = "#24364A"

GREEN = "#62D3A0"
YELLOW = "#E5B55F"
RED = "#FF7979"

CODE_RE = re.compile(r"```([^\n`]*)\n(.*?)```", re.DOTALL)
OPEN_CODE_RE = re.compile(r"```([^\n`]*)\n(.*)$", re.DOTALL)

IMAGE_TYPES = [
    ("Изображения", "*.png *.jpg *.jpeg *.webp *.bmp"),
    ("Все файлы", "*.*"),
]


def build_wave_icon(size: int = 128) -> Image.Image:
    """Рисует минималистичную иконку голосовой волны с градиентом и мягким свечением."""
    scale = 2
    s = size * scale
    img = Image.new("RGBA", (s, s), (0, 0, 0, 0))
    draw = ImageDraw.Draw(img)

    pad = int(s * 0.06)
    radius = int(s * 0.26)

    # Тёмно-синяя подложка со скруглёнными углами
    draw.rounded_rectangle(
        (pad, pad, s - pad, s - pad),
        radius=radius,
        fill=(14, 26, 42, 255),
        outline=(44, 78, 114, 255),
        width=max(2, scale * 2),
    )

    # Внутреннее мягкое свечение
    glow_pad = int(s * 0.14)
    draw.rounded_rectangle(
        (glow_pad, glow_pad, s - glow_pad, s - glow_pad),
        radius=int(radius * 0.78),
        fill=(22, 43, 68, 180),
    )

    # 5 полос эквалайзера с плавным переходом оттенка
    heights = [0.24, 0.44, 0.62, 0.44, 0.24]
    colors = [
        (98, 158, 224, 255),
        (120, 182, 245, 255),
        (158, 212, 255, 255),
        (120, 182, 245, 255),
        (98, 158, 224, 255),
    ]

    bar_w = int(s * 0.075)
    gap = int(s * 0.055)
    total_w = len(heights) * bar_w + (len(heights) - 1) * gap
    start_x = (s - total_w) // 2
    center_y = s // 2

    for idx, (h_ratio, color) in enumerate(zip(heights, colors)):
        bar_h = int(s * h_ratio)
        x0 = start_x + idx * (bar_w + gap)
        y0 = center_y - bar_h // 2
        x1 = x0 + bar_w
        y1 = center_y + bar_h // 2
        draw.rounded_rectangle((x0, y0, x1, y1), radius=bar_w // 2, fill=color)

    return img.resize((size, size), Image.Resampling.LANCZOS)


class AssistantWindow:
    """
    Интерфейс чата и голосового помощника для main.py с поддержкой системного трея.
    """

    def __init__(self, on_send: Callable[..., None], start_minimized: bool = False) -> None:
        ctk.set_appearance_mode("dark")
        ctk.set_default_color_theme("blue")

        self.on_send = on_send
        self.events: queue.Queue[tuple[str, object]] = queue.Queue()
        self.pending: deque[tuple[str, object]] = deque()

        self.root = ctk.CTk()
        self.root.title("Ассистент")
        self.root.configure(fg_color=BG)
        self.root.geometry(self._right_geometry(440, 640))
        self.root.minsize(380, 500)
        self.root.resizable(False, False)

        self.root.grid_columnconfigure(0, weight=1)
        self.root.grid_rowconfigure(1, weight=1)

        self._closing = False
        self._poll_id = None
        self._scroll_job_pending = False

        self._stream_active = False
        self._stream_text = ""
        self._stream_widget: tk.Text | None = None
        self._stream_content = None

        self._attached_image: Path | None = None
        self._tray_icon: pystray.Icon | None = None
        self._window_icon_ref = None
        self._header_icon_ref = None

        self._apply_window_icon()
        self._build_header()
        self._build_chat()
        self._build_input()
        self._start_tray()

        self.root.protocol("WM_DELETE_WINDOW", self._hide_to_tray)
        self._poll_id = self.root.after(25, self._process_events)

        if start_minimized or "--minimized" in sys.argv:
            self.root.withdraw()

    def _apply_window_icon(self) -> None:
        try:
            pil_icon = build_wave_icon(64)
            self._window_icon_ref = ImageTk.PhotoImage(pil_icon)
            self.root.iconphoto(True, self._window_icon_ref)
        except Exception:
            pass

    # -------------------- Системный трей --------------------

    def _start_tray(self) -> None:
        menu = pystray.Menu(
            pystray.MenuItem("Открыть чат", self._on_tray_open, default=True),
            pystray.MenuItem("Свернуть в трей", self._on_tray_hide),
            pystray.Menu.SEPARATOR,
            pystray.MenuItem("Выход", self._on_tray_exit),
        )
        self._tray_icon = pystray.Icon(
            name="VoiceAssistant",
            icon=build_wave_icon(64),
            title="Ассистент (удерживай Ё)",
            menu=menu,
        )
        threading.Thread(target=self._tray_icon.run, daemon=True).start()

    def _on_tray_open(self, _icon=None, _item=None) -> None:
        if not self._closing:
            self.root.after(0, self._restore_window)

    def _on_tray_hide(self, _icon=None, _item=None) -> None:
        if not self._closing:
            self.root.after(0, self._hide_to_tray)

    def _on_tray_exit(self, _icon=None, _item=None) -> None:
        self._closing = True
        if self._tray_icon is not None:
            try:
                self._tray_icon.stop()
            except Exception:
                pass
        self.root.after(0, self._destroy_window)

    def _hide_to_tray(self) -> None:
        try:
            self.root.withdraw()
        except tk.TclError:
            pass

    def _restore_window(self) -> None:
        try:
            self.root.deiconify()
            self.root.state("normal")
            self.root.lift()
            self.root.focus_force()
            self._schedule_scroll_bottom()
        except tk.TclError:
            pass

    def show_window(self) -> None:
        """Публичный метод для разворачивания окна из других модулей."""
        if not self._closing:
            self.root.after(0, self._restore_window)

    # -------------------- Окно --------------------

    def _right_geometry(self, width: int, height: int) -> str:
        screen_width = self.root.winfo_screenwidth()
        screen_height = self.root.winfo_screenheight()

        x = max(0, screen_width - width)
        y = max(0, screen_height - height - 48)
        return f"{width}x{height}+{x}+{y}"

    def _destroy_window(self) -> None:
        self._closing = True

        if self._poll_id is not None:
            try:
                self.root.after_cancel(self._poll_id)
            except tk.TclError:
                pass

        try:
            self.root.unbind_all("<MouseWheel>")
            self.root.unbind_all("<Button-4>")
            self.root.unbind_all("<Button-5>")
        except tk.TclError:
            pass

        try:
            self.root.destroy()
        except tk.TclError:
            pass

    # -------------------- Верхняя панель --------------------

    def _build_header(self) -> None:
        header = ctk.CTkFrame(
            self.root,
            fg_color=HEADER_BG,
            corner_radius=0,
            height=74,
        )
        header.grid(row=0, column=0, sticky="ew")
        header.grid_columnconfigure(1, weight=1)
        header.grid_propagate(False)

        self._header_icon_ref = ctk.CTkImage(
            light_image=build_wave_icon(84),
            dark_image=build_wave_icon(84),
            size=(42, 42),
        )
        ctk.CTkLabel(
            header,
            text="",
            image=self._header_icon_ref,
        ).grid(row=0, column=0, rowspan=2, padx=(17, 12), pady=16)

        ctk.CTkLabel(
            header,
            text="Ассистент",
            text_color=TEXT,
            font=("Segoe UI", 17, "bold"),
            anchor="w",
        ).grid(row=0, column=1, sticky="sw", pady=(10, 0))

        self.status_label = ctk.CTkLabel(
            header,
            text="Запускаюсь…",
            text_color=MUTED,
            font=("Segoe UI", 10),
            anchor="w",
        )
        self.status_label.grid(row=1, column=1, sticky="nw", pady=(2, 12))

        self.status_dot = ctk.CTkLabel(
            header,
            text="●",
            text_color=YELLOW,
            font=("Segoe UI", 12),
            width=18,
        )
        self.status_dot.grid(row=0, column=2, rowspan=2, padx=(5, 16))

    # -------------------- Чат --------------------

    def _build_chat(self) -> None:
        outer = ctk.CTkFrame(self.root, fg_color=BG, corner_radius=0)
        outer.grid(row=1, column=0, sticky="nsew", padx=9, pady=8)
        outer.grid_columnconfigure(0, weight=1)
        outer.grid_rowconfigure(0, weight=1)

        self.canvas = tk.Canvas(
            outer,
            bg=BG,
            highlightthickness=0,
            bd=0,
            yscrollincrement=24,
        )
        self.canvas.grid(row=0, column=0, sticky="nsew")

        self.scrollbar = tk.Scrollbar(
            outer,
            orient="vertical",
            command=self.canvas.yview,
            bg=HEADER_BG,
            troughcolor=BG,
            activebackground="#526982",
            relief="flat",
            borderwidth=0,
            width=10,
        )
        self.scrollbar.grid(row=0, column=1, sticky="ns", padx=(4, 0))
        self.canvas.configure(yscrollcommand=self.scrollbar.set)

        self.messages_frame = tk.Frame(self.canvas, bg=BG)
        self.messages_frame.grid_columnconfigure(0, weight=1)

        self.canvas_window = self.canvas.create_window(
            (0, 0),
            window=self.messages_frame,
            anchor="nw",
        )

        self.messages_frame.bind("<Configure>", self._on_messages_resize)
        self.canvas.bind("<Configure>", self._on_canvas_resize)

        self.empty_label = ctk.CTkLabel(
            self.messages_frame,
            text="Привет!\n\nНапиши сообщение или удерживай Ё,\nчтобы поговорить голосом.",
            text_color=MUTED,
            font=("Segoe UI", 14),
            justify="center",
        )
        self.empty_label.pack(padx=16, pady=72)

        self.root.bind_all("<MouseWheel>", self._on_mousewheel)
        self.root.bind_all("<Button-4>", self._on_mousewheel_linux)
        self.root.bind_all("<Button-5>", self._on_mousewheel_linux)

    def _on_messages_resize(self, _event=None) -> None:
        try:
            self.canvas.configure(scrollregion=self.canvas.bbox("all"))
        except tk.TclError:
            pass

    def _on_canvas_resize(self, event) -> None:
        try:
            self.canvas.itemconfigure(self.canvas_window, width=event.width)
        except tk.TclError:
            pass

    def _pointer_over_chat(self) -> bool:
        try:
            x, y = self.root.winfo_pointerx(), self.root.winfo_pointery()
            left, top = self.canvas.winfo_rootx(), self.canvas.winfo_rooty()
            right = left + self.canvas.winfo_width()
            bottom = top + self.canvas.winfo_height()
            return left <= x <= right and top <= y <= bottom
        except tk.TclError:
            return False

    def _on_mousewheel(self, event) -> None:
        if self._pointer_over_chat():
            direction = -1 if event.delta > 0 else 1
            self.canvas.yview_scroll(direction * 3, "units")

    def _on_mousewheel_linux(self, event) -> None:
        if not self._pointer_over_chat():
            return

        if event.num == 4:
            self.canvas.yview_scroll(-3, "units")
        elif event.num == 5:
            self.canvas.yview_scroll(3, "units")

    def _is_at_bottom(self) -> bool:
        try:
            _top, bottom = self.canvas.yview()
            return bottom >= 0.98
        except tk.TclError:
            return True

    def _schedule_scroll_bottom(self) -> None:
        if self._scroll_job_pending or self._closing:
            return

        self._scroll_job_pending = True

        def scroll() -> None:
            self._scroll_job_pending = False
            try:
                self.canvas.yview_moveto(1.0)
            except tk.TclError:
                pass

        try:
            self.root.after_idle(scroll)
        except tk.TclError:
            self._scroll_job_pending = False

    # -------------------- Ввод и вложение фото --------------------

    def _build_input(self) -> None:
        footer = ctk.CTkFrame(
            self.root,
            fg_color=FOOTER_BG,
            corner_radius=0,
            border_width=1,
            border_color=BORDER,
        )
        footer.grid(row=2, column=0, sticky="ew")
        footer.grid_columnconfigure(0, weight=1)

        self.attachment_bar = ctk.CTkFrame(
            footer,
            fg_color="#142235",
            corner_radius=9,
        )
        self.attachment_bar.grid(
            row=0,
            column=0,
            sticky="ew",
            padx=12,
            pady=(9, 0),
        )
        self.attachment_bar.grid_columnconfigure(0, weight=1)
        self.attachment_bar.grid_remove()

        self.attachment_name = ctk.CTkLabel(
            self.attachment_bar,
            text="",
            text_color=TEXT,
            font=("Segoe UI", 10),
            anchor="w",
        )
        self.attachment_name.grid(row=0, column=0, sticky="ew", padx=10, pady=7)

        ctk.CTkButton(
            self.attachment_bar,
            text="×",
            command=self._remove_image,
            width=30,
            height=28,
            corner_radius=8,
            fg_color="transparent",
            hover_color="#28384D",
            text_color=MUTED,
            font=("Segoe UI", 18),
        ).grid(row=0, column=1, padx=5)

        row = ctk.CTkFrame(footer, fg_color="transparent")
        row.grid(row=1, column=0, sticky="ew", padx=12, pady=(10, 5))
        row.grid_columnconfigure(1, weight=1)

        ctk.CTkButton(
            row,
            text="＋",
            command=self._choose_image,
            width=42,
            height=48,
            corner_radius=13,
            fg_color="#192A3E",
            hover_color="#263D57",
            text_color=ACCENT,
            font=("Segoe UI", 21),
        ).grid(row=0, column=0, padx=(0, 8), sticky="s")

        self.entry = ctk.CTkTextbox(
            row,
            height=58,
            wrap="word",
            corner_radius=13,
            fg_color="#142236",
            border_width=1,
            border_color="#263B55",
            text_color=TEXT,
            font=("Segoe UI", 13),
            activate_scrollbars=False,
        )
        self.entry.grid(row=0, column=1, sticky="ew", padx=(0, 8))
        self.entry.bind("<Return>", self._on_enter)

        ctk.CTkButton(
            row,
            text="➤",
            command=self._send,
            width=48,
            height=48,
            corner_radius=14,
            fg_color="#74AEEA",
            hover_color="#96C5F5",
            text_color="#101A27",
            font=("Segoe UI Symbol", 19, "bold"),
        ).grid(row=0, column=2, sticky="s")

        ctk.CTkLabel(
            footer,
            text="Enter — отправить    Shift + Enter — новая строка    Ё — голосом",
            text_color=MUTED,
            font=("Segoe UI", 9),
            anchor="w",
        ).grid(row=2, column=0, sticky="w", padx=15, pady=(0, 9))

    def _on_enter(self, event):
        if event.state & 0x0001:
            return None

        self._send()
        return "break"

    def _send(self) -> None:
        try:
            text = self.entry.get("1.0", "end-1c").strip()
        except tk.TclError:
            return

        image = self._attached_image
        if not text and image is None:
            return

        if image is not None and not self._callback_accepts_image():
            self._set_status("Для отправки фото нужно подключить main.py")
            return

        try:
            if image is None:
                self.on_send(text)
            else:
                self.on_send(text, str(image))
        except Exception as exc:
            self._set_status(f"Не удалось отправить: {exc}")
            return

        self.entry.delete("1.0", "end")
        self._remove_image()
        self.entry.focus_set()

    def _callback_accepts_image(self) -> bool:
        try:
            inspect.signature(self.on_send).bind("", "image.png")
            return True
        except TypeError:
            return False
        except (ValueError, AttributeError):
            return True

    def _choose_image(self) -> None:
        filename = filedialog.askopenfilename(
            parent=self.root,
            title="Выбери изображение",
            filetypes=IMAGE_TYPES,
        )
        if not filename:
            return

        self._attached_image = Path(filename)
        self.attachment_name.configure(text=f"📎  {self._attached_image.name}")
        self.attachment_bar.grid()

    def _remove_image(self) -> None:
        self._attached_image = None
        try:
            self.attachment_name.configure(text="")
            self.attachment_bar.grid_remove()
        except tk.TclError:
            pass

    # -------------------- Методы для main.py --------------------

    def add_message(self, role: str, text: str) -> None:
        if not self._closing:
            self.events.put(("message", (role, text)))

    def add_messages(self, messages: list[dict[str, str]]) -> None:
        if not self._closing:
            self.events.put(("history", messages))

    def set_status(self, text: str) -> None:
        if not self._closing:
            self.events.put(("status", text))

    def stream_start(self) -> None:
        if not self._closing:
            self.events.put(("stream_start", ""))

    def stream_piece(self, text: str) -> None:
        if not self._closing:
            self.events.put(("stream_piece", text))

    def stream_end(self) -> None:
        if not self._closing:
            self.events.put(("stream_end", ""))

    def run(self) -> None:
        self.root.mainloop()

    # -------------------- Очередь событий --------------------

    def _process_events(self) -> None:
        if self._closing:
            return

        try:
            while True:
                self.pending.append(self.events.get_nowait())
        except queue.Empty:
            pass

        was_at_bottom = self._is_at_bottom()
        messages_this_tick = 0
        changed = False
        stream_chunks: list[str] = []

        try:
            while self.pending:
                event_type, value = self.pending[0]

                if event_type in ("message", "history_message"):
                    if messages_this_tick >= 5:
                        break

                    self.pending.popleft()
                    role, text = value

                    self._show_message(str(role), str(text))
                    messages_this_tick += 1
                    changed = True
                    continue

                self.pending.popleft()

                if event_type == "history":
                    items = self._valid_history(value)
                    for item in reversed(items):
                        self.pending.appendleft(("history_message", item))

                elif event_type == "status":
                    self._set_status(str(value))

                elif event_type == "stream_start":
                    self._flush_stream_chunks(stream_chunks, was_at_bottom)
                    self._start_stream()
                    changed = True

                elif event_type == "stream_piece":
                    stream_chunks.append(str(value))

                elif event_type == "stream_end":
                    self._flush_stream_chunks(stream_chunks, was_at_bottom)
                    self._finish_stream()
                    changed = True

            self._flush_stream_chunks(stream_chunks, was_at_bottom)

            if changed and was_at_bottom and not self.pending and self.events.empty():
                self._schedule_scroll_bottom()

        except (tk.TclError, TypeError, ValueError) as exc:
            self._set_status(f"Ошибка интерфейса: {exc}")

        delay = 1 if self.pending or not self.events.empty() else 25
        try:
            self._poll_id = self.root.after(delay, self._process_events)
        except tk.TclError:
            pass

    @staticmethod
    def _valid_history(value: object) -> list[tuple[str, str]]:
        if not isinstance(value, list):
            return []

        result = []
        for item in value:
            if not isinstance(item, dict):
                continue

            role = item.get("role")
            text = item.get("content")

            if role in ("user", "assistant") and isinstance(text, str):
                result.append((role, text))

        return result

    def _flush_stream_chunks(
        self,
        chunks: list[str],
        was_at_bottom: bool,
    ) -> None:
        if not chunks:
            return

        text = "".join(chunks)
        chunks.clear()
        self._append_stream(text, was_at_bottom)

    # -------------------- Сообщения --------------------

    def _show_message(self, role: str, text: str) -> None:
        content, bubble_color = self._create_message(role)
        self._render_content(content, text, bubble_color)

    def _create_message(self, role: str):
        if self.empty_label is not None:
            try:
                self.empty_label.destroy()
            except tk.TclError:
                pass
            self.empty_label = None

        is_user = role == "user"
        bubble_color = USER_BUBBLE if is_user else ASSISTANT_BUBBLE

        row = tk.Frame(self.messages_frame, bg=BG)
        row.pack(fill="x", padx=4, pady=(5, 7))
        row.grid_columnconfigure(0, weight=1)
        row.grid_columnconfigure(1, weight=1)

        bubble = ctk.CTkFrame(
            row,
            fg_color=bubble_color,
            corner_radius=15,
            border_width=1,
            border_color="#31577D" if is_user else BORDER,
        )
        bubble.grid(
            row=0,
            column=1 if is_user else 0,
            sticky="e" if is_user else "w",
            padx=4,
        )
        bubble.grid_columnconfigure(0, weight=1)

        ctk.CTkLabel(
            bubble,
            text="Ты" if is_user else "Ассистент",
            text_color="#D0E4F8" if is_user else ACCENT,
            font=("Segoe UI", 10, "bold"),
            anchor="w",
        ).grid(row=0, column=0, sticky="w", padx=13, pady=(9, 4))

        content = ctk.CTkFrame(bubble, fg_color="transparent")
        content.grid(row=1, column=0, sticky="ew", padx=10, pady=(0, 10))
        content.grid_columnconfigure(0, weight=1)

        return content, bubble_color

    def _render_content(
        self,
        parent,
        text: str,
        bubble_color: str,
    ) -> None:
        for child in parent.winfo_children():
            child.destroy()

        position = 0
        row = 0

        for match in CODE_RE.finditer(text):
            before = text[position:match.start()]
            if before:
                self._add_text(parent, before, row, bubble_color)
                row += 1

            language = match.group(1).strip() or "Код"
            code = match.group(2).rstrip("\n")
            self._add_code_block(parent, code, language, row)
            row += 1
            position = match.end()

        remainder = text[position:]
        open_match = OPEN_CODE_RE.search(remainder)

        if open_match:
            before = remainder[:open_match.start()]
            if before:
                self._add_text(parent, before, row, bubble_color)
                row += 1

            language = open_match.group(1).strip() or "Код"
            code = open_match.group(2).rstrip("\n")
            self._add_code_block(parent, code, language, row)
        elif remainder:
            self._add_text(parent, remainder, row, bubble_color)

    def _add_text(self, parent, text: str, row: int, background: str) -> None:
        widget = self._make_selectable_text(
            parent,
            text=text,
            background=background,
            font=("Segoe UI", 12),
            width=40,
        )
        widget.grid(row=row, column=0, sticky="ew", padx=3, pady=2)
        self._fit_text_height_later(widget)

    def _add_code_block(self, parent, code: str, language: str, row: int) -> None:
        block = ctk.CTkFrame(
            parent,
            fg_color=CODE_BG,
            corner_radius=10,
            border_width=1,
            border_color="#2A3D52",
        )
        block.grid(row=row, column=0, sticky="ew", padx=2, pady=6)
        block.grid_columnconfigure(0, weight=1)

        title_row = ctk.CTkFrame(block, fg_color="transparent")
        title_row.grid(row=0, column=0, sticky="ew", padx=10, pady=(7, 3))
        title_row.grid_columnconfigure(0, weight=1)

        ctk.CTkLabel(
            title_row,
            text=language,
            text_color=MUTED,
            font=("Segoe UI", 10, "bold"),
            anchor="w",
        ).grid(row=0, column=0, sticky="w")

        ctk.CTkButton(
            title_row,
            text="⧉",
            command=lambda value=code: self._copy_code(value),
            width=34,
            height=28,
            corner_radius=8,
            fg_color="#1B2B40",
            hover_color="#304966",
            text_color=TEXT,
            font=("Segoe UI Symbol", 16),
        ).grid(row=0, column=1, sticky="e")

        code_widget = self._make_selectable_text(
            block,
            text=code,
            background=CODE_BG,
            font=("Consolas", 10),
            width=40,
        )
        code_widget.grid(row=1, column=0, sticky="ew", padx=9, pady=(3, 9))
        self._fit_text_height_later(code_widget)

    # -------------------- Текст без внутренней прокрутки --------------------

    def _make_selectable_text(
        self,
        parent,
        text: str,
        background: str,
        font: tuple,
        width: int,
    ) -> tk.Text:
        widget = tk.Text(
            parent,
            wrap="word",
            width=width,
            height=1,
            padx=0,
            pady=1,
            bd=0,
            relief="flat",
            highlightthickness=0,
            bg=background,
            fg=TEXT,
            insertbackground=TEXT,
            selectbackground="#42688E",
            selectforeground="#FFFFFF",
            font=font,
            cursor="xterm",
            takefocus=True,
            exportselection=False,
            undo=False,
        )

        if text:
            widget.insert("1.0", text)

        widget.configure(state="disabled")
        widget.bind("<Control-c>", self._copy_selection)
        widget.bind("<Control-C>", self._copy_selection)
        widget.bind("<Control-Insert>", self._copy_selection)

        return widget

    def _fit_text_height_later(self, widget: tk.Text) -> None:
        try:
            widget.after_idle(lambda current=widget: self._fit_text_height(current))
        except tk.TclError:
            pass

    @staticmethod
    def _fit_text_height(widget: tk.Text) -> None:
        try:
            if not widget.winfo_exists():
                return

            widget.update_idletasks()

            result = widget.count("1.0", "end-1c", "displaylines")
            if isinstance(result, tuple):
                lines = int(result[0]) if result else 1
            elif result is None:
                lines = 1
            else:
                lines = int(result)

            # Запасная строка исключает обрезание нижней строки при переносах на Windows
            widget.configure(height=max(1, lines + 1))
        except (tk.TclError, TypeError, ValueError):
            pass

    def _copy_selection(self, event=None):
        widget = event.widget if event is not None else self.root.focus_get()
        if not isinstance(widget, tk.Text):
            return "break"

        try:
            selected = widget.get("sel.first", "sel.last")
            self.root.clipboard_clear()
            self.root.clipboard_append(selected)
        except tk.TclError:
            pass

        return "break"

    def _copy_code(self, code: str) -> None:
        try:
            self.root.clipboard_clear()
            self.root.clipboard_append(code)
            self._set_status("Код скопирован")
        except tk.TclError:
            pass

    # -------------------- Потоковый ответ --------------------

    def _start_stream(self) -> None:
        if self._stream_active:
            self._finish_stream()

        self._stream_active = True
        self._stream_text = ""

        self._stream_content, _bubble_color = self._create_message("assistant")
        self._stream_widget = self._make_selectable_text(
            self._stream_content,
            text="",
            background=ASSISTANT_BUBBLE,
            font=("Segoe UI", 12),
            width=40,
        )
        self._stream_widget.grid(row=0, column=0, sticky="ew", padx=3, pady=2)

    def _append_stream(self, text: str, follow_chat: bool) -> None:
        if not self._stream_active or self._stream_widget is None or not text:
            return

        self._stream_text += text

        try:
            self._stream_widget.configure(state="normal")
            self._stream_widget.insert("end", text)
            self._stream_widget.configure(state="disabled")
            self._fit_text_height_later(self._stream_widget)

            if follow_chat:
                self.canvas.after_idle(lambda: self.canvas.yview_moveto(1.0))
        except tk.TclError:
            self._stream_widget = None

    def _finish_stream(self) -> None:
        if not self._stream_active:
            return

        content = self._stream_content
        text = self._stream_text

        self._stream_active = False
        self._stream_text = ""
        self._stream_content = None
        self._stream_widget = None

        if content is not None:
            self._render_content(content, text, ASSISTANT_BUBBLE)

    # -------------------- Статус --------------------

    def _set_status(self, text: str) -> None:
        try:
            self.status_label.configure(text=text)

            lowered = text.lower()
            if "ошиб" in lowered or "не удалось" in lowered:
                color = RED
            elif any(word in lowered for word in (
                "слушаю", "думаю", "обрабатываю", "отвеч"
            )):
                color = YELLOW
            else:
                color = GREEN

            self.status_dot.configure(text_color=color)
        except tk.TclError:
            pass
