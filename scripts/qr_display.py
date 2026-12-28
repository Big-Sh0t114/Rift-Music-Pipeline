"""Display a login ticket in memory while the CLI polls the account service."""

from __future__ import annotations

import asyncio
import os
import sys
import tkinter as tk


def _qr_lines(image: tk.PhotoImage, box_size: int) -> list[str]:
    # One console cell represents two square modules, upper half first.
    centers = range(box_size // 2, image.width(), box_size)
    rows = [[image.get(x, y)[0] < 128 for x in centers] for y in centers]
    if len(rows) % 2:
        rows.append([False] * len(centers))
    return [
        "".join(" ▀▄█"[top + 2 * bottom] for top, bottom in zip(upper, lower))
        for upper, lower in zip(rows[::2], rows[1::2])
    ]


def _enable_console() -> bool:
    if os.name != "nt":
        return os.environ.get("TERM") != "dumb"
    import ctypes
    import msvcrt

    handle = ctypes.c_void_p(msvcrt.get_osfhandle(sys.stdout.fileno()))
    mode = ctypes.c_ulong()
    kernel = ctypes.windll.kernel32
    if not kernel.GetConsoleMode(handle, ctypes.byref(mode)):
        return False
    return bool(kernel.SetConsoleMode(handle, mode.value | 0x0004))  # ENABLE_VIRTUAL_TERMINAL_PROCESSING


class QRDisplay:
    def __init__(self, png: bytes, message: str, *, interactive: bool):
        self.root = tk.Tk()
        self.root.withdraw()
        self.closed = False
        self.terminal = False
        try:
            self.image = tk.PhotoImage(master=self.root, data=png, format="png")
            if interactive and sys.stdout.isatty() and self._show_terminal(message):
                return
            self.root.title("Rift | 网易云音乐扫码登录")
            self.root.configure(background="white")
            tk.Label(self.root, image=self.image, background="white", borderwidth=0).pack(padx=32, pady=(32, 8))
            self.caption = tk.Label(
                self.root, text=message, background="white", foreground="#202124",
                font=("Microsoft YaHei UI", 11), wraplength=self.image.width(),
            )
            self.caption.pack(padx=16, pady=(0, 20))
            self.root.protocol("WM_DELETE_WINDOW", self.close)
            self.root.update_idletasks()
            x = max(0, (self.root.winfo_screenwidth() - self.root.winfo_reqwidth()) // 2)
            y = max(0, (self.root.winfo_screenheight() - self.root.winfo_reqheight()) // 2)
            self.root.geometry(f"+{x}+{y}")
            self.root.deiconify()
            self.root.attributes("-topmost", True)
            self.root.after(1500, self.root.attributes, "-topmost", False)
        except Exception:
            self.close()
            raise

    def _show_terminal(self, message: str) -> bool:
        from music_runtime.workers.netease_qr_login import QR_BOX_SIZE

        try:
            size = os.get_terminal_size(sys.stdout.fileno())
            "▀▄█".encode(sys.stdout.encoding or "ascii")
        except (OSError, UnicodeError):
            return False
        lines = _qr_lines(self.image, QR_BOX_SIZE)
        if size.columns <= len(lines[0]) or size.lines < len(lines) + 1 or not _enable_console():
            return False
        # Leave the ticket out of scrollback and restore the previous screen on exit.
        self.terminal = True
        self.status_row = len(lines) + 1
        self.message_limit = (size.columns - 1) // 2
        print("\033[?1049h\033[2J\033[H\033[?25l", end="")
        for line in lines:
            print(f"\033[30;107m{line}\033[0m")
        self.set_message(message)
        return True

    def set_message(self, message: str) -> None:
        if self.closed:
            return
        if self.terminal:
            print(f"\033[{self.status_row};1H\033[J{message[:self.message_limit]}", end="", flush=True)
        else:
            self.caption.configure(text=message)

    async def wait_for_poll(self) -> None:
        if self.closed or self.terminal:
            await asyncio.sleep(0.4)
            return
        # Keep the window responsive without increasing the account polling rate.
        for _ in range(10):
            if self.closed:
                break
            self.root.update()
            await asyncio.sleep(0.04)

    def close(self) -> None:
        if not self.closed:
            self.closed = True
            if self.terminal:
                print("\033[0m\033[?25h\033[?1049l", end="", flush=True)
            self.root.destroy()
