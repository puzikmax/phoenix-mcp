# -*- coding: utf-8 -*-
"""NPU-RAG Monitor: маленькое read-only окно статистики с иконкой в трее.

Только стандартная библиотека Python (tkinter + ctypes Win32). Вся логика
сбора вынесена в ``tools/monitor_core.py`` (тесты — ``tests/test_monitor.py``).
Монитор не запускает движок и не вызывает NPU: он лишь читает GET /health,
engine.log, index.sqlite/vectors.bin, read-only проверки rag_doctor и сведения
о процессах npu-rag.
"""

from __future__ import annotations

import argparse
import base64
import ctypes
import json
import os
import queue
import re
import struct
import sys
import threading
import time
from pathlib import Path

try:
    import tkinter as tk
    from tkinter import font as tkfont
except Exception:  # pragma: no cover - only when tkinter is unavailable
    tk = None
    tkfont = None

if sys.platform == "win32":
    import ctypes.wintypes as wt
else:  # pragma: no cover
    wt = None

from monitor_core import (  # noqa: E402
    Alert,
    AlertEngine,
    Collector,
    CollectorThread,
    EngineLogMonitor,
    HealthChecker,
    HistoryStore,
    IndexMonitor,
    ProcessSampler,
    clip_middle,
    data_home,
    detect_projects_root,
    engine_url,
    expected_models,
    fmt_bytes,
    fmt_clock,
    fmt_duration,
    fmt_ms,
    fmt_tokens,
    fmt_ts,
    npuignore_info,
    percentile,
    read_history,
    sample_from_snapshot,
    sparkline,
    workspace_key,
    _env_bool,
)

APP_TITLE = "NPU-RAG — статистика"
TRAY_TIP = "NPU-RAG Monitor"
REPO_ROOT = Path(__file__).resolve().parents[1]


# ---------------------------------------------------------------------------
# Programmatic tray / window icon (no external .ico file)
# ---------------------------------------------------------------------------

def icon_pixels(size: int = 32) -> list[tuple[int, int, int, int]]:
    """Small RGBA bar-chart icon drawn procedurally."""
    px: list[tuple[int, int, int, int]] = [(0, 0, 0, 0)] * (size * size)
    margin = max(1.0, size * 0.06)
    radius = max(2.0, size * 0.22)
    bars = ((0.25, 0.30), (0.43, 0.50), (0.61, 0.38), (0.79, 0.62))
    bar_w = max(2.0, size * 0.125)
    bottom_y = size * 0.80

    def inside_round_rect(x: float, y: float) -> bool:
        if x < margin or x >= size - margin or y < margin or y >= size - margin:
            return False
        cx = min(max(x, margin + radius), size - margin - radius)
        cy = min(max(y, margin + radius), size - margin - radius)
        return (x - cx) ** 2 + (y - cy) ** 2 <= radius * radius + 0.01

    for y in range(size):
        for x in range(size):
            fx, fy = x + 0.5, y + 0.5
            if not inside_round_rect(fx, fy):
                continue
            # Dark blue diagonal gradient background.
            t = (fx + fy) / (2.0 * size)
            bg = (
                int(17 + (10 - 17) * t),
                int(35 + (65 - 35) * t),
                int(58 + (92 - 58) * t),
                255,
            )
            r, g, b, a = bg
            for i, (cx_f, height_f) in enumerate(bars):
                bx = size * cx_f
                top = bottom_y - size * height_f
                if abs(fx - bx) <= bar_w / 2.0 and top <= fy <= bottom_y:
                    if i == len(bars) - 1:
                        r, g, b = 69, 212, 131
                    else:
                        r, g, b = 92, 200, 255
                    break
            px[y * size + x] = (r, g, b, a)
    return px


def icon_png(size: int = 32) -> bytes:
    px = icon_pixels(size)
    rows = bytearray()
    for y in range(size):
        rows.append(0)  # filter type 0
        for x in range(size):
            r, g, b, a = px[y * size + x]
            rows.extend((r, g, b, a))

    def chunk(tag: bytes, data: bytes) -> bytes:
        return (struct.pack(">I", len(data)) + tag + data
                + struct.pack(">I", zlib.crc32(tag + data) & 0xFFFFFFFF))

    return (b"\x89PNG\r\n\x1a\n"
            + chunk(b"IHDR", struct.pack(">IIBBBBB", size, size, 8, 6, 0, 0, 0))
            + chunk(b"IDAT", zlib.compress(bytes(rows), 9))
            + chunk(b"IEND", b""))


if sys.platform == "win32":
    LRESULT = ctypes.c_ssize_t
    WPARAM = ctypes.c_size_t
    LPARAM = ctypes.c_ssize_t
    WNDPROC = ctypes.WINFUNCTYPE(LRESULT, wt.HWND, wt.UINT, WPARAM, LPARAM)
    HICON = getattr(wt, "HICON", wt.HANDLE)
    HBITMAP = getattr(wt, "HBITMAP", wt.HANDLE)
    HBRUSH = getattr(wt, "HBRUSH", wt.HANDLE)
    HCURSOR = getattr(wt, "HCURSOR", wt.HANDLE)
    HINSTANCE = getattr(wt, "HINSTANCE", wt.HANDLE)
    HMENU = getattr(wt, "HMENU", wt.HANDLE)
    HDC = getattr(wt, "HDC", wt.HANDLE)

    class GUID(ctypes.Structure):
        _fields_ = [
            ("Data1", wt.DWORD),
            ("Data2", wt.WORD),
            ("Data3", wt.WORD),
            ("Data4", ctypes.c_ubyte * 8),
        ]

    class NOTIFYICONDATAW(ctypes.Structure):
        _fields_ = [
            ("cbSize", wt.DWORD),
            ("hWnd", wt.HWND),
            ("uID", wt.UINT),
            ("uFlags", wt.UINT),
            ("uCallbackMessage", wt.UINT),
            ("hIcon", HICON),
            ("szTip", wt.WCHAR * 128),
            ("dwState", wt.DWORD),
            ("dwStateMask", wt.DWORD),
            ("szInfo", wt.WCHAR * 256),
            ("uVersion", wt.UINT),
            ("szInfoTitle", wt.WCHAR * 64),
            ("dwInfoFlags", wt.DWORD),
            ("guidItem", GUID),
            ("hBalloonIcon", HICON),
        ]

    class WNDCLASSEXW(ctypes.Structure):
        _fields_ = [
            ("cbSize", wt.UINT),
            ("style", wt.UINT),
            ("lpfnWndProc", WNDPROC),
            ("cbClsExtra", ctypes.c_int),
            ("cbWndExtra", ctypes.c_int),
            ("hInstance", HINSTANCE),
            ("hIcon", HICON),
            ("hCursor", HCURSOR),
            ("hbrBackground", HBRUSH),
            ("lpszMenuName", wt.LPCWSTR),
            ("lpszClassName", wt.LPCWSTR),
            ("hIconSm", HICON),
        ]

    class ICONINFO(ctypes.Structure):
        _fields_ = [
            ("fIcon", wt.BOOL),
            ("xHotspot", wt.DWORD),
            ("yHotspot", wt.DWORD),
            ("hbmMask", HBITMAP),
            ("hbmColor", HBITMAP),
        ]

    class BITMAPINFOHEADER(ctypes.Structure):
        _fields_ = [
            ("biSize", wt.DWORD),
            ("biWidth", wt.LONG),
            ("biHeight", wt.LONG),
            ("biPlanes", wt.WORD),
            ("biBitCount", wt.WORD),
            ("biCompression", wt.DWORD),
            ("biSizeImage", wt.DWORD),
            ("biXPelsPerMeter", wt.LONG),
            ("biYPelsPerMeter", wt.LONG),
            ("biClrUsed", wt.DWORD),
            ("biClrImportant", wt.DWORD),
        ]


def create_hicon(size: int = 32):
    if sys.platform != "win32":
        return None
    try:
        k32 = ctypes.windll.kernel32
        user32 = ctypes.windll.user32
        gdi32 = ctypes.windll.gdi32
        gdi32.CreateDIBSection.argtypes = [
            HDC, ctypes.POINTER(BITMAPINFOHEADER), wt.UINT,
            ctypes.POINTER(ctypes.c_void_p), wt.HANDLE, wt.DWORD,
        ]
        gdi32.CreateDIBSection.restype = HBITMAP
        gdi32.CreateBitmap.argtypes = [ctypes.c_int, ctypes.c_int, wt.UINT, wt.UINT, ctypes.c_void_p]
        gdi32.CreateBitmap.restype = HBITMAP
        gdi32.CreateIconIndirect.argtypes = [ctypes.POINTER(ICONINFO)]
        gdi32.CreateIconIndirect.restype = HICON
        gdi32.DeleteObject.argtypes = [wt.HANDLE]
        user32.GetDC.argtypes = [wt.HWND]
        user32.GetDC.restype = HDC
        user32.ReleaseDC.argtypes = [wt.HWND, HDC]

        hdc = user32.GetDC(None)
        if not hdc:
            return None
        hbmp = None
        mask = None
        hicon = None
        try:
            bmi = BITMAPINFOHEADER()
            bmi.biSize = ctypes.sizeof(BITMAPINFOHEADER)
            bmi.biWidth = size
            bmi.biHeight = -size  # top-down DIB
            bmi.biPlanes = 1
            bmi.biBitCount = 32
            bmi.biCompression = 0  # BI_RGB
            bits = ctypes.c_void_p()
            hbmp = gdi32.CreateDIBSection(hdc, ctypes.byref(bmi), 0, ctypes.byref(bits), None, 0)
            if not hbmp or not bits.value:
                return None
            px = icon_pixels(size)
            raw = bytearray()
            for r, g, b, a in px:
                raw.extend((b, g, r, a))  # BGRA for 32-bit DIB
            ctypes.memmove(bits.value, bytes(raw), len(raw))
            stride = ((size + 31) // 32) * 4
            mask_buf = ctypes.create_string_buffer(stride * size)
            mask = gdi32.CreateBitmap(
                size, size, 1, 1, ctypes.cast(mask_buf, ctypes.c_void_p)
            )
            if not mask:
                return None
            ii = ICONINFO()
            ii.fIcon = True
            ii.hbmMask = mask
            ii.hbmColor = hbmp
            hicon = gdi32.CreateIconIndirect(ctypes.byref(ii))
            return hicon
        finally:
            if mask:
                gdi32.DeleteObject(mask)
            if hbmp:
                gdi32.DeleteObject(hbmp)
            user32.ReleaseDC(None, hdc)
    except Exception:
        return None


# ---------------------------------------------------------------------------
# System tray icon (Shell_NotifyIconW in dedicated Win32 message-loop thread)
# ---------------------------------------------------------------------------

class TrayIcon:
    WM_TRAYICON = 0x8001
    NIM_ADD = 0
    NIM_MODIFY = 1
    NIM_DELETE = 2
    NIF_MESSAGE = 0x01
    NIF_ICON = 0x02
    NIF_TIP = 0x04
    NIF_INFO = 0x10
    NIIF_INFO = 0x01
    NIIF_WARNING = 0x02
    WM_NULL = 0x0000
    WM_CLOSE = 0x0010
    WM_DESTROY = 0x0002
    WM_COMMAND = 0x0111
    WM_LBUTTONUP = 0x0202
    WM_LBUTTONDBLCLK = 0x0203
    WM_RBUTTONUP = 0x0205
    WM_CONTEXTMENU = 0x007B
    ID_OPEN = 1
    ID_REFRESH = 2
    ID_EXIT = 3
    MF_STRING = 0x0000
    MF_SEPARATOR = 0x0800
    TPM_RIGHTBUTTON = 0x0002
    TPM_RETURNCMD = 0x0100

    def __init__(self, events_q: queue.Queue) -> None:
        self.events_q = events_q
        self.thread: threading.Thread | None = None
        self.hwnd = None
        self.error: str | None = None
        self.ready = False
        self._ready_event = threading.Event()
        self._wndproc = None
        self._hicon = None
        self._nid = None
        self._added = False
        self._class_name = ""
        self._hinst = None
        self._user32 = None
        self._reg_taskbar = 0

    def start(self, timeout: float = 2.0) -> bool:
        if sys.platform != "win32":
            self.error = "трей доступен только в Windows"
            return False
        self.thread = threading.Thread(target=self._run, name="npu-rag-tray", daemon=True)
        self.thread.start()
        self._ready_event.wait(timeout)
        self.ready = bool(self.hwnd and self._added)
        return self.ready

    def _setup_api(self) -> None:
        user32 = ctypes.windll.user32
        k32 = ctypes.windll.kernel32
        shell32 = ctypes.windll.shell32
        k32.GetModuleHandleW.argtypes = [wt.LPCWSTR]
        k32.GetModuleHandleW.restype = HINSTANCE
        user32.DefWindowProcW.argtypes = [wt.HWND, wt.UINT, WPARAM, LPARAM]
        user32.DefWindowProcW.restype = LRESULT
        user32.RegisterClassExW.argtypes = [ctypes.POINTER(WNDCLASSEXW)]
        user32.RegisterClassExW.restype = wt.ATOM
        user32.UnregisterClassW.argtypes = [wt.LPCWSTR, HINSTANCE]
        user32.CreateWindowExW.argtypes = [
            wt.DWORD, wt.LPCWSTR, wt.LPCWSTR, wt.DWORD,
            ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int,
            wt.HWND, HMENU, HINSTANCE, ctypes.c_void_p,
        ]
        user32.CreateWindowExW.restype = wt.HWND
        user32.DestroyWindow.argtypes = [wt.HWND]
        user32.PostMessageW.argtypes = [wt.HWND, wt.UINT, WPARAM, LPARAM]
        user32.PostMessageW.restype = wt.BOOL
        user32.GetMessageW.argtypes = [ctypes.POINTER(wt.MSG), wt.HWND, wt.UINT, wt.UINT]
        user32.GetMessageW.restype = ctypes.c_int
        user32.TranslateMessage.argtypes = [ctypes.POINTER(wt.MSG)]
        user32.DispatchMessageW.argtypes = [ctypes.POINTER(wt.MSG)]
        user32.DispatchMessageW.restype = LRESULT
        user32.RegisterWindowMessageW.argtypes = [wt.LPCWSTR]
        user32.RegisterWindowMessageW.restype = wt.UINT
        user32.CreatePopupMenu.restype = HMENU
        user32.AppendMenuW.argtypes = [HMENU, wt.UINT, ctypes.c_size_t, wt.LPCWSTR]
        user32.AppendMenuW.restype = wt.BOOL
        user32.TrackPopupMenu.argtypes = [
            HMENU, wt.UINT, ctypes.c_int, ctypes.c_int, ctypes.c_int,
            wt.HWND, ctypes.c_void_p,
        ]
        user32.TrackPopupMenu.restype = wt.UINT
        user32.DestroyMenu.argtypes = [HMENU]
        user32.SetForegroundWindow.argtypes = [wt.HWND]
        user32.GetCursorPos.argtypes = [ctypes.POINTER(wt.POINT)]
        user32.LoadIconW.argtypes = [HINSTANCE, ctypes.c_void_p]
        user32.LoadIconW.restype = HICON
        user32.DestroyIcon.argtypes = [HICON]
        shell32.Shell_NotifyIconW.argtypes = [wt.DWORD, ctypes.POINTER(NOTIFYICONDATAW)]
        shell32.Shell_NotifyIconW.restype = wt.BOOL
        self._user32 = user32
        self._shell32 = shell32
        self._k32 = k32

    def _make_nid(self) -> NOTIFYICONDATAW:
        nid = NOTIFYICONDATAW()
        nid.cbSize = ctypes.sizeof(NOTIFYICONDATAW)
        nid.hWnd = self.hwnd
        nid.uID = 1
        nid.uFlags = self.NIF_MESSAGE | self.NIF_ICON | self.NIF_TIP
        nid.uCallbackMessage = self.WM_TRAYICON
        nid.hIcon = self._hicon
        nid.szTip = TRAY_TIP
        return nid

    def _add_icon(self) -> None:
        if not self._nid or not self._hicon:
            return
        try:
            self._added = bool(self._shell32.Shell_NotifyIconW(self.NIM_ADD, ctypes.byref(self._nid)))
        except Exception:
            self._added = False

    def _delete_icon(self) -> None:
        if self._added and self._nid:
            try:
                self._shell32.Shell_NotifyIconW(self.NIM_DELETE, ctypes.byref(self._nid))
            except Exception:
                pass
            self._added = False

    def notify(self, title: str, text: str) -> None:
        if not self.hwnd or not self._added or sys.platform != "win32":
            return
        try:
            nid = NOTIFYICONDATAW()
            nid.cbSize = ctypes.sizeof(NOTIFYICONDATAW)
            nid.hWnd = self.hwnd
            nid.uID = 1
            nid.uFlags = self.NIF_INFO
            nid.szInfoTitle = title[:63]
            nid.szInfo = text[:255]
            nid.dwInfoFlags = self.NIIF_INFO
            self._shell32.Shell_NotifyIconW(self.NIM_MODIFY, ctypes.byref(nid))
        except Exception:
            pass

    def update_tip(self, text: str) -> None:
        if not self.hwnd or not self._added or sys.platform != "win32":
            return
        try:
            nid = NOTIFYICONDATAW()
            nid.cbSize = ctypes.sizeof(NOTIFYICONDATAW)
            nid.hWnd = self.hwnd
            nid.uID = 1
            nid.uFlags = self.NIF_TIP
            nid.szTip = text[:127]
            self._shell32.Shell_NotifyIconW(self.NIM_MODIFY, ctypes.byref(nid))
        except Exception:
            pass

    def _show_menu(self, hwnd) -> None:
        user32 = self._user32
        menu = user32.CreatePopupMenu()
        if not menu:
            return
        try:
            user32.AppendMenuW(menu, self.MF_STRING, self.ID_OPEN, "Открыть")
            user32.AppendMenuW(menu, self.MF_STRING, self.ID_REFRESH, "Обновить")
            user32.AppendMenuW(menu, self.MF_SEPARATOR, 0, None)
            user32.AppendMenuW(menu, self.MF_STRING, self.ID_EXIT, "Выход")
            pt = wt.POINT()
            user32.GetCursorPos(ctypes.byref(pt))
            user32.SetForegroundWindow(hwnd)
            cmd = user32.TrackPopupMenu(
                menu,
                self.TPM_RETURNCMD | self.TPM_RIGHTBUTTON,
                pt.x, pt.y, 0, hwnd, None,
            )
            user32.PostMessageW(hwnd, self.WM_NULL, 0, 0)
            if cmd == self.ID_OPEN:
                self.events_q.put(("show",))
            elif cmd == self.ID_REFRESH:
                self.events_q.put(("refresh",))
            elif cmd == self.ID_EXIT:
                self.events_q.put(("exit",))
        finally:
            user32.DestroyMenu(menu)

    def _wndproc_impl(self, hwnd, msg, wparam, lparam):
        try:
            if msg == self.WM_TRAYICON:
                ev = int(lparam) & 0xFFFF
                if ev in (self.WM_LBUTTONUP, self.WM_LBUTTONDBLCLK):
                    self.events_q.put(("show",))
                elif ev in (self.WM_RBUTTONUP, self.WM_CONTEXTMENU):
                    self._show_menu(hwnd)
                return 0
            if self._reg_taskbar and msg == self._reg_taskbar:
                self._add_icon()
                return 0
            if msg == self.WM_CLOSE:
                self._delete_icon()
                self._user32.DestroyWindow(hwnd)
                return 0
            if msg == self.WM_DESTROY:
                self._user32.PostQuitMessage(0)
                return 0
        except Exception:
            pass
        return self._user32.DefWindowProcW(hwnd, msg, wparam, lparam)

    def _run(self) -> None:
        try:
            self._setup_api()
            self._hinst = self._k32.GetModuleHandleW(None)
            self._class_name = f"NpuRagMonitorTray_{os.getpid()}"
            self._wndproc = WNDPROC(self._wndproc_impl)
            wc = WNDCLASSEXW()
            wc.cbSize = ctypes.sizeof(WNDCLASSEXW)
            wc.lpfnWndProc = self._wndproc
            wc.hInstance = self._hinst
            wc.lpszClassName = self._class_name
            atom = self._user32.RegisterClassExW(ctypes.byref(wc))
            if not atom:
                raise OSError("RegisterClassExW failed")
            hwnd = self._user32.CreateWindowExW(
                0, self._class_name, TRAY_TIP, 0, 0, 0, 0, 0,
                None, None, self._hinst, None,
            )
            if not hwnd:
                raise OSError("CreateWindowExW failed")
            self.hwnd = hwnd
            self._reg_taskbar = self._user32.RegisterWindowMessageW("TaskbarCreated")
            self._hicon = create_hicon(32)
            if not self._hicon:
                self._hicon = self._user32.LoadIconW(None, ctypes.c_void_p(32512))
            if not self._hicon:
                raise OSError("cannot create tray icon")
            self._nid = self._make_nid()
            self._add_icon()
            if not self._added:
                raise OSError("Shell_NotifyIconW(NIM_ADD) failed")
            self._ready_event.set()
            msg = wt.MSG()
            while self._user32.GetMessageW(ctypes.byref(msg), None, 0, 0) > 0:
                self._user32.TranslateMessage(ctypes.byref(msg))
                self._user32.DispatchMessageW(ctypes.byref(msg))
        except Exception as exc:  # noqa: BLE001
            self.error = f"{type(exc).__name__}: {exc}"
            self._ready_event.set()
        finally:
            try:
                self._delete_icon()
                if self.hwnd and self._user32:
                    self._user32.DestroyWindow(self.hwnd)
            except Exception:
                pass
            if self._hicon and sys.platform == "win32":
                try:
                    ctypes.windll.user32.DestroyIcon(self._hicon)
                except Exception:
                    pass
            self.hwnd = None

    def stop(self) -> None:
        if sys.platform == "win32" and self.hwnd:
            try:
                self._user32.PostMessageW(self.hwnd, self.WM_CLOSE, 0, 0)
            except Exception:
                pass
        if self.thread and self.thread.is_alive():
            self.thread.join(timeout=1.5)


# ---------------------------------------------------------------------------
# Tkinter statistics window
# ---------------------------------------------------------------------------

BG = "#0f171e"
CARD = "#17232d"
BORDER = "#253541"
TEXT = "#e6edf3"
MUTED = "#8aa0b4"
ACCENT = "#4fd3a5"
WARN = "#e3b341"
ERROR = "#f85149"
BLUE = "#58c4ff"
ROW_SELECTED = "#22384a"
ROW_HOVER = "#1d2d3a"

_STATE_STYLE = {
    "online": ("онлайн", ACCENT),
    "busy": ("занят запросом", WARN),
    "starting": ("запускается…", WARN),
    "offline": ("выключен", MUTED),
    "error": ("ошибка сбора", ERROR),
}


def fmt_pct(value: float | None) -> str:
    if value is None:
        return "—"
    return f"{float(value):.1f}%"


class MonitorApp:
    def __init__(
        self,
        root,
        collector: Collector,
        collector_thread: CollectorThread,
        tray: TrayIcon,
        events_q: queue.Queue,
        out_q: queue.Queue,
        workspace: Path,
        interval: float,
        tray_ready: bool,
        history: HistoryStore | None = None,
    ) -> None:
        self.root = root
        self.collector = collector
        self.collector_thread = collector_thread
        self.tray = tray
        self.events_q = events_q
        self.out_q = out_q
        self.workspace = workspace
        self.interval = interval
        self.tray_ready = tray_ready
        self.history = history if history is not None else HistoryStore()
        self.alerts = AlertEngine(
            enabled=_env_bool("NPU_RAG_MONITOR_ALERTS", True)
        )
        self._hidden = False
        self._closing = False
        self._paused = False
        self._last_snap: dict | None = None
        self._last_tip = ""
        self._ws_rows: dict[str, dict] = {}
        self._ws_order: list[str] = []
        self._ws_empty_lbl = None
        self._ws_items_last: list[dict] = []
        self._ws_filter = ""
        self._checks_lines: list[str] = []
        self._hist_window = 3600.0
        self._hist_last_draw = 0.0
        self._alert_clear_job = None

        self.scale = 1.0
        try:
            self.scale = max(1.0, float(root.winfo_fpixels("1i")) / 96.0)
        except Exception:
            self.scale = 1.0

        self.f_small = tkfont.Font(family="Segoe UI", size=8)
        self.f_base = tkfont.Font(family="Segoe UI", size=9)
        self.f_bold = tkfont.Font(family="Segoe UI", size=9, weight="bold")
        self.f_title = tkfont.Font(family="Segoe UI", size=11, weight="bold")
        self.f_mono = tkfont.Font(family="Consolas", size=9)

        root.title(APP_TITLE)
        root.configure(bg=BG)
        try:
            png_b64 = base64.b64encode(icon_png(32)).decode("ascii")
            self._icon_img = tk.PhotoImage(data=png_b64, format="png")
            root.iconphoto(True, self._icon_img)
        except Exception:
            self._icon_img = None

        self._build_ui()
        self._fit_window()
        root.resizable(False, False)
        root.protocol("WM_DELETE_WINDOW", self.on_close)
        root.bind("<Unmap>", self._on_unmap)
        root.bind_all("<MouseWheel>", self._on_main_mousewheel, add="+")
        root.after(100, self._poll_snapshot)
        root.after(120, self._poll_tray_events)

    # -- layout -----------------------------------------------------------

    def _fit_window(self) -> None:
        self.root.update_idletasks()
        min_width = int(round(630 * self.scale))
        width = max(min_width, self.main.winfo_reqwidth())
        content_h = max(1, self.main.winfo_reqheight())
        try:
            screen_h = int(self.root.winfo_screenheight())
        except Exception:
            screen_h = 900
        margin = int(round(90 * self.scale))
        max_h = max(int(round(280 * self.scale)), screen_h - margin)
        height = min(content_h, max_h)
        overflow = content_h > height
        self.main_scroll_visible = overflow
        if overflow:
            self.main_scroll.grid(row=0, column=1, sticky="ns")
        else:
            self.main_scroll.grid_remove()
        try:
            sb_w = int(self.main_scroll.winfo_reqwidth()) if overflow else 0
        except Exception:
            sb_w = 16 if overflow else 0
        try:
            self.scroll_canvas.configure(
                scrollregion=self.scroll_canvas.bbox("all")
            )
        except tk.TclError:
            pass
        self.root.geometry(f"{width + sb_w}x{height}")

    def _on_main_frame_configure(self, _event=None) -> None:
        try:
            self.scroll_canvas.configure(scrollregion=self.scroll_canvas.bbox("all"))
        except tk.TclError:
            pass
        self._update_main_scrollbar()

    def _on_main_canvas_configure(self, event) -> None:
        try:
            self.scroll_canvas.itemconfigure(self._main_window_id, width=event.width)
            self.scroll_canvas.configure(scrollregion=self.scroll_canvas.bbox("all"))
        except tk.TclError:
            pass
        self._update_main_scrollbar()

    def _update_main_scrollbar(self) -> None:
        try:
            content_h = self.main.winfo_reqheight()
            view_h = max(1, self.scroll_canvas.winfo_height())
            overflow = content_h > view_h + 1
            if overflow != self.main_scroll_visible:
                self.main_scroll_visible = overflow
                if overflow:
                    self.main_scroll.grid(row=0, column=1, sticky="ns")
                else:
                    self.main_scroll.grid_remove()
                    self.scroll_canvas.yview_moveto(0)
        except tk.TclError:
            pass

    def _on_main_mousewheel(self, event):
        try:
            if self._closing:
                return "break"
            if self.main.winfo_reqheight() <= self.scroll_canvas.winfo_height():
                return None
            delta = getattr(event, "delta", 0)
            if not delta:
                return None
            if abs(delta) >= 120:
                step = -int(delta / 120)
            else:
                step = -1 if delta > 0 else 1
            if step == 0:
                step = -1 if delta > 0 else 1
            self.scroll_canvas.yview_scroll(step * 3, "units")
        except tk.TclError:
            return None
        return "break"

    def _build_ui(self) -> None:
        self.root.grid_rowconfigure(0, weight=1)
        self.root.grid_columnconfigure(0, weight=1)
        self.scroll_canvas = tk.Canvas(
            self.root, bg=BG, highlightthickness=0, bd=0, width=1, height=1,
            yscrollincrement=max(12, int(round(18 * self.scale))),
        )
        self.scroll_canvas.grid(row=0, column=0, sticky="nsew")
        self.main_scroll = tk.Scrollbar(
            self.root, orient="vertical", command=self.scroll_canvas.yview,
        )
        self.main_scroll.grid(row=0, column=1, sticky="ns")
        self.main_scroll.grid_remove()
        self.scroll_canvas.configure(yscrollcommand=self.main_scroll.set)
        self.main = tk.Frame(self.scroll_canvas, bg=BG, padx=12, pady=10)
        self._main_window_id = self.scroll_canvas.create_window(
            (0, 0), window=self.main, anchor="nw",
        )
        self.main.bind("<Configure>", self._on_main_frame_configure)
        self.scroll_canvas.bind("<Configure>", self._on_main_canvas_configure)
        self.main_scroll_visible = False
        main = self.main

        header = tk.Frame(main, bg=BG)
        header.pack(fill="x", pady=(0, 8))
        top = tk.Frame(header, bg=BG)
        top.pack(fill="x")
        self.dot_lbl = tk.Label(top, text="●", bg=BG, fg=MUTED,
                                font=("Segoe UI", 13, "bold"))
        self.dot_lbl.pack(side="left")
        tk.Label(top, text="NPU-RAG", bg=BG, fg=TEXT, font=self.f_title).pack(
            side="left", padx=(4, 0)
        )
        self.state_var = tk.StringVar(value="запуск…")
        self.state_lbl = tk.Label(top, textvariable=self.state_var, bg=BG, fg=MUTED,
                                  font=self.f_bold)
        self.state_lbl.pack(side="right")
        self.sub_var = tk.StringVar(value="сбор статистики…")
        tk.Label(header, textvariable=self.sub_var, bg=BG, fg=MUTED,
                 font=self.f_small, anchor="w").pack(fill="x", pady=(3, 0))
        self.alert_var = tk.StringVar(value="")
        self.alert_lbl = tk.Label(header, textvariable=self.alert_var, bg=BG,
                                  fg=WARN, font=self.f_small, anchor="w",
                                  justify="left")
        self.alert_lbl.pack(fill="x", pady=(1, 0))

        # Workspaces card (clickable, scrollable list)
        self.ws_title = tk.StringVar(value="WORKSPACE")
        ws_card = self._card(main, self.ws_title)
        ws_tools = tk.Frame(ws_card, bg=CARD)
        ws_tools.pack(fill="x", pady=(0, 4))
        self.ws_filter_var = tk.StringVar(value="")
        ws_filter = tk.Entry(
            ws_tools, textvariable=self.ws_filter_var, bg=BG, fg=TEXT,
            insertbackground=TEXT, relief="flat", font=self.f_small,
        )
        ws_filter.pack(side="left", fill="x", expand=True, ipady=2)
        ws_filter.insert(0, "")
        self.ws_filter_var.trace_add("write", self._on_filter_change)
        self.pause_var = tk.StringVar(value="⏸ пауза")
        tk.Button(
            ws_tools, textvariable=self.pause_var, command=self._toggle_pause,
            bg=BG, fg=TEXT, activebackground=ROW_HOVER, activeforeground=TEXT,
            relief="flat", font=self.f_small, padx=8, pady=1, bd=0,
        ).pack(side="right", padx=(6, 0))
        self.ws_wrap = tk.Frame(ws_card, bg=CARD)
        self.ws_wrap.pack(fill="x")
        self.ws_wrap.grid_columnconfigure(0, weight=1)
        self.ws_wrap.grid_rowconfigure(0, weight=1)
        self.ws_canvas = tk.Canvas(
            self.ws_wrap, bg=CARD, highlightthickness=0, bd=0, height=18
        )
        self.ws_canvas.grid(row=0, column=0, sticky="ew")
        self.ws_scroll = tk.Scrollbar(
            self.ws_wrap, orient="vertical", command=self.ws_canvas.yview
        )
        self.ws_canvas.configure(yscrollcommand=self.ws_scroll.set)
        self.ws_list_frame = tk.Frame(self.ws_canvas, bg=CARD)
        self._ws_window_id = self.ws_canvas.create_window(
            (0, 0), window=self.ws_list_frame, anchor="nw"
        )
        self.ws_list_frame.bind("<Configure>", self._on_ws_frame_configure)
        self.ws_canvas.bind("<Configure>", self._on_ws_canvas_configure)
        self.ws_canvas.bind("<MouseWheel>", self._on_ws_mousewheel)

        # Engine card
        eng = self._card(main, "ДВИЖОК")
        self.v_model = tk.StringVar(value="—")
        self.v_rerank_model = tk.StringVar(value="—")
        self.v_npu = tk.StringVar(value="—")
        self.v_rerank = tk.StringVar(value="—")
        self.v_engine_proc = tk.StringVar(value="—")
        self._kv_row(eng, "Модель", self.v_model)
        self._kv_row(eng, "Модель реранка", self.v_rerank_model)
        self._kv_row(eng, "NPU", self.v_npu)
        self._kv_row(eng, "Реранкер", self.v_rerank)
        self._kv_row(eng, "Процесс", self.v_engine_proc)

        # Config checks card
        chk = self._card(main, "ПРОВЕРКА КОНФИГУРАЦИИ")
        self.v_checks = tk.StringVar(value="—")
        self.checks_lbl = tk.Label(
            chk, textvariable=self.v_checks, bg=CARD, fg=MUTED,
            font=self.f_small, anchor="w", justify="left",
            wraplength=int(500 * self.scale),
        )
        self.checks_lbl.pack(fill="x")
        self.checks_lbl.configure(cursor="hand2")
        self.checks_lbl.bind("<Button-1>", self._copy_problem)

        # Index card
        ws_name = self.workspace.name or str(self.workspace)
        self.idx_title = tk.StringVar(value=f"ИНДЕКС · {ws_name}")
        idx = self._card(main, self.idx_title)
        self.v_idx_path = tk.StringVar(value="—")
        self.v_idx_counts = tk.StringVar(value="—")
        self.v_idx_vectors = tk.StringVar(value="—")
        self.v_idx_size = tk.StringVar(value="—")
        self.v_idx_model = tk.StringVar(value="—")
        self.v_idx_cache = tk.StringVar(value="—")
        self.v_idx_ignore = tk.StringVar(value="—")
        self.v_idx_updated = tk.StringVar(value="—")
        self._kv_row(idx, "Путь", self.v_idx_path, self.f_small)
        self._kv_row(idx, "Файлы", self.v_idx_counts)
        self._kv_row(idx, "Векторы", self.v_idx_vectors, self.f_base)
        self._kv_row(idx, "Размер", self.v_idx_size, self.f_base)
        self._kv_row(idx, "Embed", self.v_idx_model)
        self._kv_row(idx, "Кэш реранка", self.v_idx_cache)
        self._kv_row(idx, ".npuignore", self.v_idx_ignore, self.f_small)
        self._kv_row(idx, "Обновлён", self.v_idx_updated, self.f_base)

        # Requests card
        req = self._card(main, "ЗАПРОСЫ · ЖУРНАЛ ДВИЖКА")
        table = tk.Frame(req, bg=CARD)
        table.pack(fill="x")
        headers = [
            ("", 8, "w"), ("запр", 6, "e"), ("ошиб", 5, "e"), ("ср.", 8, "e"),
            ("p50", 8, "e"), ("p90", 8, "e"), ("p99", 8, "e"),
            ("посл", 8, "e"), ("NPU", 8, "e"), ("тренд", 13, "w"),
        ]
        for col, (text, width, anchor) in enumerate(headers):
            tk.Label(table, text=text, bg=CARD, fg=MUTED, font=self.f_small,
                     width=width, anchor=anchor).grid(
                row=0, column=col, sticky="ew", padx=(0, 2)
            )
        self.req_vars: dict[str, list[tk.StringVar]] = {}
        for row_i, (kind, label) in enumerate(
            (("search", "поиск"), ("embed", "embed"), ("rerank", "rerank")), start=1
        ):
            tk.Label(table, text=label, bg=CARD, fg=TEXT, font=self.f_small,
                     width=headers[0][1], anchor="w").grid(
                row=row_i, column=0, sticky="ew", padx=(0, 2)
            )
            vals: list[tk.StringVar] = []
            for col, (_, width, anchor) in enumerate(headers[1:], start=1):
                var = tk.StringVar(value="—")
                vals.append(var)
                cell_font = self.f_small if col == len(headers) - 1 else self.f_mono
                tk.Label(table, textvariable=var, bg=CARD, fg=TEXT,
                         font=cell_font, width=width, anchor=anchor).grid(
                    row=row_i, column=col, sticky="ew", padx=(0, 2)
                )
            self.req_vars[kind] = vals
        self.last_req_var = tk.StringVar(value="последний запрос: —")
        tk.Label(req, textvariable=self.last_req_var, bg=CARD, fg=TEXT,
                 font=self.f_small, anchor="w").pack(fill="x", pady=(6, 0))
        self.last_ev_var = tk.StringVar(value="событие: —")
        self.last_ev_lbl = tk.Label(req, textvariable=self.last_ev_var, bg=CARD,
                                    fg=MUTED, font=self.f_small, anchor="w")
        self.last_ev_lbl.pack(fill="x", pady=(2, 0))

        # History card
        hist = self._card(main, "ИСТОРИЯ")
        hist_top = tk.Frame(hist, bg=CARD)
        hist_top.pack(fill="x")
        self.hist_info_var = tk.StringVar(value="накопление истории…")
        tk.Label(hist_top, textvariable=self.hist_info_var, bg=CARD, fg=MUTED,
                 font=self.f_small, anchor="w").pack(side="left", fill="x", expand=True)
        self.hist_range_var = tk.StringVar(value="1 ч")
        tk.Button(
            hist_top, textvariable=self.hist_range_var, command=self._toggle_hist_range,
            bg=BG, fg=TEXT, activebackground=ROW_HOVER, activeforeground=TEXT,
            relief="flat", font=self.f_small, padx=8, pady=0, bd=0,
        ).pack(side="right")
        self.hist_canvas = tk.Canvas(
            hist, bg=CARD, highlightthickness=0, bd=0,
            height=max(48, int(round(64 * self.scale))),
        )
        self.hist_canvas.pack(fill="x", pady=(3, 0))

        # Token savings card (rough estimate from MCP usage log)
        toks = self._card(main, "ЭКОНОМИЯ ТОКЕНОВ · ОЦЕНКА")
        self.v_tokens = tk.StringVar(value="—")
        self.tokens_lbl = tk.Label(
            toks, textvariable=self.v_tokens, bg=CARD, fg=TEXT,
            font=self.f_base, anchor="w", justify="left",
            wraplength=int(500 * self.scale),
        )
        self.tokens_lbl.pack(fill="x")
        tk.Label(
            toks,
            text="≈4 символа = 1 токен · файлы без повторов · "
            "низ: чтение лучшего файла на запрос, верх: всех найденных целиком",
            bg=CARD, fg=MUTED, font=self.f_small, anchor="w", justify="left",
            wraplength=int(500 * self.scale),
        ).pack(fill="x", pady=(2, 0))

        # Processes card
        procs = self._card(main, "ПРОЦЕССЫ NPU-RAG")
        self.v_mcp = tk.StringVar(value="—")
        self.v_total = tk.StringVar(value="—")
        self._kv_row(procs, "MCP / helper", self.v_mcp, self.f_base)
        self._kv_row(procs, "Всего", self.v_total, self.f_base)

        footer = tk.Frame(main, bg=BG)
        footer.pack(fill="x", pady=(2, 0))
        self.footer_var = tk.StringVar(value="обновлено —")
        tk.Label(footer, textvariable=self.footer_var, bg=BG, fg=MUTED,
                 font=self.f_small).pack(side="left")
        tk.Label(
            footer,
            text="закрыть → в трей" if self.tray_ready else "закрыть → выход",
            bg=BG, fg=MUTED, font=self.f_small,
        ).pack(side="right")

    def _card(self, parent, title):
        outer = tk.Frame(parent, bg=CARD, highlightthickness=1,
                         highlightbackground=BORDER)
        outer.pack(fill="x", pady=(0, 8))
        inner = tk.Frame(outer, bg=CARD)
        inner.pack(fill="x", padx=10, pady=8)
        if isinstance(title, tk.StringVar):
            tk.Label(inner, textvariable=title, bg=CARD, fg=MUTED,
                     font=self.f_small).pack(anchor="w", pady=(0, 4))
        else:
            tk.Label(inner, text=title, bg=CARD, fg=MUTED,
                     font=self.f_small).pack(anchor="w", pady=(0, 4))
        return inner

    def _kv_row(self, parent, label: str, var: tk.StringVar,
                value_font=None) -> None:
        row = tk.Frame(parent, bg=CARD)
        row.pack(fill="x", pady=1)
        tk.Label(row, text=label, bg=CARD, fg=MUTED, font=self.f_small,
                 width=14, anchor="w").pack(side="left")
        tk.Label(row, textvariable=var, bg=CARD, fg=TEXT,
                 font=value_font or self.f_base, anchor="w",
                 justify="left").pack(side="left", fill="x", expand=True)

    # -- workspace list --------------------------------------------------

    def _on_ws_canvas_configure(self, event) -> None:
        try:
            self.ws_canvas.itemconfigure(self._ws_window_id, width=event.width)
        except tk.TclError:
            pass

    def _on_ws_frame_configure(self, _event) -> None:
        try:
            self.ws_canvas.configure(scrollregion=self.ws_canvas.bbox("all"))
        except tk.TclError:
            pass

    def _on_ws_mousewheel(self, event):
        try:
            total = self.ws_list_frame.winfo_reqheight()
            height = self.ws_canvas.winfo_height()
            if total > height and event.delta:
                step = -int(event.delta / 120) if abs(event.delta) >= 120 else (-1 if event.delta > 0 else 1)
                if step == 0:
                    step = -1 if event.delta > 0 else 1
                self.ws_canvas.yview_scroll(step * 2, "units")
                return "break"
        except tk.TclError:
            pass
        return None

    def _fit_ws_canvas(self) -> None:
        if self._closing:
            return
        try:
            self.ws_list_frame.update_idletasks()
            heights = [
                r["frame"].winfo_reqheight()
                for r in self._ws_rows.values()
                if r["frame"].winfo_exists()
            ]
            heights = [h for h in heights if h > 1]
            row_h = max(heights) if heights else 18
            total = self.ws_list_frame.winfo_reqheight()
            visible = min(total, row_h * 6) if self._ws_rows else total
            self.ws_canvas.configure(height=max(1, visible))
            self.ws_canvas.configure(scrollregion=self.ws_canvas.bbox("all"))
            if total > visible:
                self.ws_scroll.grid(row=0, column=1, sticky="ns")
            else:
                self.ws_scroll.grid_forget()
                self.ws_canvas.yview_moveto(0)
        except tk.TclError:
            pass

    def _set_ws_bg(self, row: dict, bg: str) -> None:
        for key in ("frame", "mark", "text_lbl", "warn_lbl"):
            try:
                row[key].configure(bg=bg)
            except tk.TclError:
                pass

    def _hover_ws(self, key: str, entering: bool) -> None:
        row = self._ws_rows.get(key)
        if row is None:
            return
        if row.get("selected"):
            bg = ROW_SELECTED
        else:
            bg = ROW_HOVER if entering else CARD
        self._set_ws_bg(row, bg)

    def _select_workspace(self, key: str) -> None:
        row = self._ws_rows.get(key)
        if row is not None and row.get("selected"):
            return
        self.collector.select_workspace(key)
        try:
            self.collector_thread.refresh()
        except Exception:
            pass

    def _on_filter_change(self, *_args) -> None:
        self._ws_filter = self.ws_filter_var.get()
        if self._ws_items_last:
            self._render_workspaces(self._ws_items_last)

    def _toggle_pause(self) -> None:
        self._paused = not self._paused
        try:
            self.collector_thread.set_paused(self._paused)
        except Exception:
            pass
        self.pause_var.set("▶ продолжить" if self._paused else "⏸ пауза")
        if not self._paused:
            try:
                self.collector_thread.refresh()
            except Exception:
                pass

    def _toggle_hist_range(self) -> None:
        self._hist_window = 86400.0 if self._hist_window <= 3600.0 else 3600.0
        self.hist_range_var.set("24 ч" if self._hist_window >= 86400.0 else "1 ч")
        self._draw_history()

    def _copy_problem(self, _event=None) -> None:
        lines = [ln.strip() for ln in self._checks_lines if ln.strip()]
        if not lines:
            return
        pick = ""
        for ln in lines:
            if "⚠" in ln and "rag_doctor:" not in ln:
                pick = ln
                break
        if not pick:
            pick = lines[0]
        pick = pick.lstrip("⚠").strip()
        try:
            self.root.clipboard_clear()
            self.root.clipboard_append(pick)
            self.root.update_idletasks()
        except Exception:
            pass
        self._set_alert("info", "скопировано: " + clip_middle(pick, 120), transient=True)

    def _set_alert(self, level: str, text: str, transient: bool = False) -> None:
        color = {"error": ERROR, "warn": WARN, "info": ACCENT}.get(level, MUTED)
        self.alert_var.set(text)
        self.alert_lbl.config(fg=color)
        if self._alert_clear_job is not None:
            try:
                self.root.after_cancel(self._alert_clear_job)
            except Exception:
                pass
            self._alert_clear_job = None
        if transient:
            self._alert_clear_job = self.root.after(3000, self._clear_transient_alert)

    def _clear_transient_alert(self) -> None:
        self._alert_clear_job = None
        self.alert_var.set("")

    def _handle_alerts(self, snap: dict) -> None:
        try:
            alerts = self.alerts.update(snap)
        except Exception:
            return
        for alert in alerts:
            self._set_alert(alert.level, f"⚠ {alert.title}: {alert.text}")
            try:
                self.tray.notify(alert.title, alert.text)
            except Exception:
                pass

    def _maybe_draw_history(self, snap: dict) -> None:
        now = time.time()
        if now - self._hist_last_draw < 5.0:
            return
        self._hist_last_draw = now
        self._draw_history()

    def _draw_history(self) -> None:
        c = self.hist_canvas
        try:
            c.delete("all")
            w = max(220, int(c.winfo_width()))
            h = max(44, int(c.winfo_height()))
        except tk.TclError:
            return
        try:
            samples = self.history.read(since_seconds=self._hist_window)
        except Exception:
            samples = []
        if len(samples) < 2:
            c.create_text(
                8, h // 2, anchor="w", text="история: пока мало данных",
                fill=MUTED, font=self.f_small,
            )
            self.hist_info_var.set(f"история {self.hist_range_var.get()}: 0 точек")
            return
        now = time.time()
        t0 = now - self._hist_window
        left, right, top, bottom = 6, w - 6, 6, h - 8
        plot_w = max(1, right - left)
        plot_h = max(1, bottom - top)

        def x_of(ts: float) -> float:
            return left + max(0.0, min(1.0, (ts - t0) / self._hist_window)) * plot_w

        # subtle baseline
        c.create_line(left, bottom, right, bottom, fill=BORDER)

        # coverage (%) — green
        cov_pts = []
        for s in samples:
            cov = s.get("coverage")
            if cov is None:
                continue
            try:
                ts = float(s.get("ts") or 0)
                y = bottom - max(0.0, min(100.0, float(cov))) / 100.0 * plot_h
            except (TypeError, ValueError):
                continue
            cov_pts.append((x_of(ts), y))
        if len(cov_pts) >= 2:
            flat = [v for p in cov_pts for v in p]
            c.create_line(*flat, fill=ACCENT, width=1.4, tag="coverage")
        elif cov_pts:
            c.create_oval(cov_pts[0][0] - 2, cov_pts[0][1] - 2,
                          cov_pts[0][0] + 2, cov_pts[0][1] + 2,
                          fill=ACCENT, outline=ACCENT)

        # latency (ms) — blue, scaled to max in window
        lat_vals = []
        for s in samples:
            v = s.get("search_ms")
            if v is None:
                continue
            try:
                lat_vals.append((float(s.get("ts") or 0), float(v)))
            except (TypeError, ValueError):
                continue
        lat_max = max((v for _, v in lat_vals), default=0.0)
        if lat_max <= 0:
            lat_max = 1000.0
        if len(lat_vals) >= 2:
            flat = []
            for ts, v in lat_vals:
                y = bottom - max(0.0, min(1.0, v / lat_max)) * plot_h
                flat.extend((x_of(ts), y))
            c.create_line(*flat, fill=BLUE, width=1.4, tag="latency")
        elif lat_vals:
            ts, v = lat_vals[0]
            y = bottom - max(0.0, min(1.0, v / lat_max)) * plot_h
            c.create_oval(x_of(ts) - 2, y - 2, x_of(ts) + 2, y + 2,
                          fill=BLUE, outline=BLUE)

        # error markers — red vertical ticks on increases
        prev_errors = None
        new_errors = 0
        for s in samples:
            try:
                errs = int(s.get("errors") or 0)
                ts = float(s.get("ts") or 0)
            except (TypeError, ValueError):
                continue
            if prev_errors is not None and errs > prev_errors:
                delta = errs - prev_errors
                new_errors += delta
                x = x_of(ts)
                c.create_line(x, top, x, bottom, fill=ERROR, width=1.2)
            prev_errors = errs

        last = samples[-1]
        cov_last = last.get("coverage")
        cov_s = f"{float(cov_last):.0f}%" if cov_last is not None else "—"
        lat_last = lat_vals[-1][1] if lat_vals else None
        lat_s = fmt_ms(lat_last) if lat_last is not None else "—"
        legend = f"синий — поиск ({lat_s}), макс {fmt_ms(lat_max)} · зелёный — покрытие ({cov_s})"
        if new_errors:
            legend += f" · красный — ошибки (+{new_errors})"
        self.hist_info_var.set(
            f"{self.hist_range_var.get()} · точек {len(samples)} · {legend}"
        )

    def _render_workspaces(self, items) -> None:
        clean: list[dict] = []
        if isinstance(items, list):
            for item in items:
                if isinstance(item, dict) and item.get("key"):
                    clean.append(item)
        self._ws_items_last = list(clean)
        needle = self._ws_filter.strip().casefold()
        if needle:
            visible = [
                it for it in clean
                if needle in str(it.get("name") or "").casefold()
                or needle in str(it.get("workspace") or "").casefold()
            ]
        else:
            visible = clean
        keys = [str(item["key"]) for item in visible]
        orphans = [it for it in clean if it.get("orphan")]
        ws_title = f"WORKSPACE ({len(clean)})" if clean else "WORKSPACE"
        if needle:
            ws_title += f" · фильтр {len(visible)}/{len(clean)}"
        if orphans:
            orphan_bytes = sum(int(it.get("index_bytes") or 0) for it in orphans)
            ws_title += f" · ⚠ очистка: {len(orphans)} ({fmt_bytes(orphan_bytes)})"
        self.ws_title.set(ws_title)

        if keys != self._ws_order:
            for row in self._ws_rows.values():
                try:
                    row["frame"].destroy()
                except tk.TclError:
                    pass
            self._ws_rows.clear()
            self._ws_order = keys
            if not visible:
                if self._ws_empty_lbl is None:
                    self._ws_empty_lbl = tk.Label(
                        self.ws_list_frame, text="индексы не найдены",
                        bg=CARD, fg=MUTED, font=self.f_small, anchor="w",
                    )
                self._ws_empty_lbl.config(
                    text="ничего не найдено" if needle else "индексы не найдены"
                )
                self._ws_empty_lbl.pack(fill="x")
            else:
                if self._ws_empty_lbl is not None:
                    self._ws_empty_lbl.pack_forget()
                for key in keys:
                    frame = tk.Frame(self.ws_list_frame, bg=CARD)
                    frame.pack(fill="x")
                    mark = tk.Label(
                        frame, text=" ", bg=CARD, fg=ACCENT,
                        font=self.f_bold, width=2, anchor="w",
                    )
                    mark.pack(side="left")
                    text_var = tk.StringVar(value="—")
                    text_lbl = tk.Label(
                        frame, textvariable=text_var, bg=CARD, fg=TEXT,
                        font=self.f_small, anchor="w",
                    )
                    text_lbl.pack(side="left", fill="x", expand=True)
                    warn_var = tk.StringVar(value="")
                    warn_lbl = tk.Label(
                        frame, textvariable=warn_var, bg=CARD, fg=WARN,
                        font=self.f_bold,
                    )
                    warn_lbl.pack(side="right")
                    row = {
                        "frame": frame, "mark": mark,
                        "text_var": text_var, "text_lbl": text_lbl,
                        "warn_var": warn_var, "warn_lbl": warn_lbl,
                        "selected": False,
                    }
                    for widget in (frame, mark, text_lbl, warn_lbl):
                        widget.configure(cursor="hand2")
                        widget.bind(
                            "<Button-1>",
                            lambda _e, k=key: self._select_workspace(k),
                        )
                        widget.bind(
                            "<Enter>",
                            lambda _e, k=key: self._hover_ws(k, True),
                        )
                        widget.bind(
                            "<Leave>",
                            lambda _e, k=key: self._hover_ws(k, False),
                        )
                        widget.bind("<MouseWheel>", self._on_ws_mousewheel)
                    self._ws_rows[key] = row
            self.root.after_idle(self._fit_ws_canvas)

        for item in visible:
            key = str(item["key"])
            row = self._ws_rows.get(key)
            if row is None:
                continue
            selected = bool(item.get("selected"))
            row["selected"] = selected
            present = bool(item.get("present", True))
            name = clip_middle(str(item.get("name") or "?"), 26)
            if item.get("orphan"):
                size_s = fmt_bytes(int(item.get("index_bytes") or 0))
                text = f"{name}  осиротевший · {size_s}"
            elif not present:
                text = f"{name}  не индексирован"
            elif item.get("empty"):
                text = f"{name}  пуст · rebuild/скан"
            else:
                files_n = int(item.get("files") or 0)
                chunks_n = int(item.get("chunks") or 0)
                cov = item.get("coverage")
                cov_s = f"{float(cov):.0f}%" if cov is not None else "—"
                text = f"{name}  {files_n} ф · {chunks_n} ч · {cov_s}"
            row["text_var"].set(text)
            row["text_lbl"].config(fg=TEXT if present else MUTED)
            row["mark"].config(
                text="●" if selected else " ",
                fg=ACCENT if selected else CARD,
            )
            row["warn_var"].set("⚠" if item.get("warn") else "")
            self._set_ws_bg(row, ROW_SELECTED if selected else CARD)

    # -- snapshot rendering ----------------------------------------------

    def _poll_snapshot(self) -> None:
        if self._closing:
            return
        latest = None
        try:
            while True:
                latest = self.out_q.get_nowait()
        except queue.Empty:
            pass
        if latest is not None:
            self._last_snap = latest
            try:
                self._apply_snapshot(latest)
            except Exception:
                pass
        self.root.after(120, self._poll_snapshot)

    def _poll_tray_events(self) -> None:
        if self._closing:
            return
        while True:
            try:
                ev = self.events_q.get_nowait()
            except queue.Empty:
                break
            action = ev[0] if ev else None
            if action == "show":
                self.show_window()
            elif action == "refresh":
                if self._paused:
                    self._toggle_pause()
                self.collector_thread.refresh()
            elif action == "exit":
                self.quit_app()
                return
        self.root.after(120, self._poll_tray_events)

    def _apply_snapshot(self, snap: dict) -> None:
        state = snap.get("state") or "offline"
        label, color = _STATE_STYLE.get(state, (str(state), MUTED))
        self.dot_lbl.config(fg=color)
        self.state_var.set(label)
        self.state_lbl.config(fg=color)

        health = snap.get("health")
        if not isinstance(health, dict):
            health = {}
        proc = snap.get("engine_proc")

        header_parts = []
        pid = health.get("pid") or (proc or {}).get("pid")
        if pid:
            header_parts.append(f"pid {pid}")
        url = (snap.get("url") or "").replace("http://", "").replace("https://", "")
        if url:
            header_parts.append(url)
        if isinstance(proc, dict) and proc.get("uptime") is not None:
            header_parts.append("uptime " + fmt_duration(proc.get("uptime")))
        if not health and state in ("offline", "error"):
            header_parts = ["движок не запущен", url] if url else ["движок не запущен"]
        self.sub_var.set(" · ".join(p for p in header_parts if p) or "—")

        # Engine card
        if health:
            model_parts = [str(health.get("model") or "—")]
            if health.get("dim"):
                model_parts.append(f"dim {health.get('dim')}")
            if health.get("init_ms") is not None:
                model_parts.append("init " + fmt_ms(float(health.get("init_ms"))))
            if health.get("loaded") is False:
                model_parts.append("загрузка…")
            self.v_model.set(" · ".join(model_parts))

            npu_parts = []
            device = str(health.get("device") or "")
            short_dev = device.split("(", 1)[0].strip()
            if short_dev:
                npu_parts.append(short_dev)
            ctx = health.get("npu_contexts")
            if ctx is None:
                ctx = health.get("contexts")
            if ctx is not None:
                npu_parts.append(f"контекстов {ctx}")
            if health.get("modes") is not None:
                npu_parts.append(f"режимов {health.get('modes')}")
            self.v_npu.set(" · ".join(npu_parts) or "—")

            rr = health.get("reranker")
            rr_model = str(rr.get("model") or "—") if isinstance(rr, dict) else "—"
            self.v_rerank_model.set(rr_model)
            if isinstance(rr, dict) and rr.get("loaded"):
                shared = (health.get("arch") == "qwen3"
                          and health.get("npu_contexts") == 1)
                rr_text = "загружен"
                if rr.get("init_ms") is not None:
                    rr_text += " · init " + fmt_ms(float(rr.get("init_ms")))
                if shared:
                    rr_text += " · общий контекст"
                self.v_rerank.set(rr_text)
            else:
                self.v_rerank.set("не загружен")
        else:
            if state in ("busy", "starting"):
                self.v_model.set("ожидание ответа /health…")
            else:
                self.v_model.set("—")
            self.v_rerank_model.set("—")
            self.v_npu.set("—")
            self.v_rerank.set("—")

        # Config checks card
        chk = snap.get("checks")
        if not isinstance(chk, dict):
            chk = {}
        issues = chk.get("issues") if isinstance(chk.get("issues"), list) else []
        checked = bool(chk.get("checked"))
        doctor = chk.get("doctor") if isinstance(chk.get("doctor"), dict) else None
        if doctor:
            verdict = str(doctor.get("verdict") or "WARN")
            d_ok = int(doctor.get("ok") or 0)
            d_warn = int(doctor.get("warn") or 0)
            d_fail = int(doctor.get("fail") or 0)
            d_checks = doctor.get("checks") if isinstance(doctor.get("checks"), list) else []
            problems: list[str] = []
            for c in d_checks:
                if not isinstance(c, dict):
                    continue
                st = str(c.get("status") or "")
                if st == "OK":
                    continue
                line = f"⚠ [{st}] {c.get('name')}: {c.get('detail')}"
                hint = c.get("hint")
                if hint:
                    line += f" — {hint}"
                problems.append(line)
            problems.extend("⚠ " + str(i) for i in issues)
            header = (
                f"rag_doctor: {verdict} · {d_ok} OK · "
                f"{d_warn} WARN · {d_fail} FAIL"
            )
            if problems:
                self.v_checks.set("\n".join(["⚠ " + header] + problems))
                self.checks_lbl.config(fg=ERROR if verdict == "FAIL" else WARN)
            else:
                exp = chk.get("expected") if isinstance(chk.get("expected"), dict) else {}
                embed_name = exp.get("embed_name") or "—"
                rr_name = exp.get("rerank_name") or "—"
                rr_part = f" + {rr_name}" if exp.get("rerank_enabled", True) else " (без реранкера)"
                self.v_checks.set(
                    f"✓ {header}\n"
                    f"✓ всё согласовано: {embed_name}{rr_part}"
                )
                self.checks_lbl.config(fg=ACCENT)
        elif issues:
            self.v_checks.set("\n".join("⚠ " + str(i) for i in issues))
            self.checks_lbl.config(fg=WARN)
        elif checked:
            exp = chk.get("expected") if isinstance(chk.get("expected"), dict) else {}
            embed_name = exp.get("embed_name") or "—"
            rr_name = exp.get("rerank_name") or "—"
            rr_part = f" + {rr_name}" if exp.get("rerank_enabled", True) else " (без реранкера)"
            self.v_checks.set(f"✓ всё согласовано: {embed_name}{rr_part}")
            self.checks_lbl.config(fg=ACCENT)
        else:
            self.v_checks.set("—")
            self.checks_lbl.config(fg=MUTED)
        self._checks_lines = self.v_checks.get().splitlines()

        if isinstance(proc, dict):
            mem = float(proc.get("mem_mb") or 0.0)
            cpu = proc.get("cpu_pct")
            text = f"RSS {mem:.1f} МБ"
            if cpu is not None:
                text += " · CPU " + fmt_pct(cpu)
            self.v_engine_proc.set(text)
        elif state in ("busy", "starting"):
            self.v_engine_proc.set("запускается…")
        elif health and health.get("pid"):
            self.v_engine_proc.set(f"pid {health.get('pid')} (нет данных)")
        else:
            self.v_engine_proc.set("не запущен")

        # Workspaces card
        self._render_workspaces(snap.get("workspaces"))

        # Index card
        idx = snap.get("index")
        if not isinstance(idx, dict):
            idx = {}
        sel_ws = str(
            snap.get("selected_workspace")
            or idx.get("workspace")
            or snap.get("workspace")
            or self.workspace
        )
        sel_name = Path(sel_ws).name or sel_ws
        self.idx_title.set(f"ИНДЕКС · {sel_name}")
        self.v_idx_path.set(clip_middle(sel_ws, 68))
        ign = idx.get("npuignore") if isinstance(idx.get("npuignore"), dict) else {}
        if ign.get("present"):
            ign_text = f"{int(ign.get('rules') or 0)} правил"
            if ign.get("mtime"):
                ign_text += " · изменён " + fmt_ts(ign.get("mtime"))
            if ign.get("error"):
                ign_text += " · ошибка: " + str(ign.get("error"))
            elif ign.get("stale"):
                ign_text += " · ⚠ изменён после индексации — нужен rag_index"
            self.v_idx_ignore.set(ign_text)
        elif idx.get("workspace"):
            self.v_idx_ignore.set("нет")
        else:
            self.v_idx_ignore.set("—")
        if idx.get("present"):
            files_n = int(idx.get("files") or 0)
            chunks_n = int(idx.get("chunks") or 0)
            if idx.get("empty"):
                suffix = "rebuild/скан…" if idx.get("rebuild_hint") else "первичный скан/пусто"
                self.v_idx_counts.set(f"{files_n} файлов · {chunks_n} чанков · {suffix}")
            else:
                self.v_idx_counts.set(f"{files_n} файлов · {chunks_n} чанков")
            vectors_n = idx.get("vectors")
            if vectors_n is None:
                self.v_idx_vectors.set("нет vectors.bin")
            else:
                vectors_n = int(vectors_n)
                dim = idx.get("vec_dim") or idx.get("embed_dim")
                pct = (100.0 * vectors_n / chunks_n) if chunks_n else 0.0
                self.v_idx_vectors.set(
                    f"{vectors_n}/{chunks_n} ({pct:.1f}%) · dim {dim or '—'}"
                )
            db_b = int(idx.get("db_bytes") or 0)
            vec_b = int(idx.get("vectors_bytes") or 0)
            self.v_idx_size.set(f"БД {fmt_bytes(db_b)} · vectors {fmt_bytes(vec_b)}")
            self.v_idx_model.set(str(idx.get("embed_model") or "—"))
            cache_n = idx.get("rerank_cache")
            cache_enabled = idx.get("rerank_cache_enabled", True)
            if not cache_enabled:
                self.v_idx_cache.set("выключен (NPU_RAG_RERANK_CACHE=0)")
            elif cache_n is None:
                self.v_idx_cache.set("—")
            else:
                n = int(cache_n)
                limit = int(idx.get("rerank_cache_max") or 50000)
                reused = int(idx.get("rerank_cache_reused") or 0)
                fill = (100.0 * n / limit) if limit else 0.0
                reuse_pct = (100.0 * reused / n) if n else 0.0
                parts = [f"{n}/{limit} ({fill:.0f}%)", f"повтор {reuse_pct:.0f}%"]
                last_hit = idx.get("rerank_cache_last_hit")
                if last_hit:
                    parts.append("hit " + fmt_ts(last_hit, with_date=False))
                self.v_idx_cache.set(" · ".join(parts))
            self.v_idx_updated.set(fmt_ts(idx.get("updated_at")))
        else:
            err = idx.get("error")
            self.v_idx_counts.set("индекс не найден")
            self.v_idx_vectors.set("—")
            self.v_idx_size.set(clip_middle(str(err), 68) if err else "—")
            self.v_idx_model.set("—")
            self.v_idx_cache.set("—")
            self.v_idx_updated.set("—")

        # Requests card
        log = snap.get("log")
        if not isinstance(log, dict):
            log = {}
        stats = log.get("stats") if isinstance(log.get("stats"), dict) else {}
        for kind, vals in self.req_vars.items():
            st = stats.get(kind) if isinstance(stats.get(kind), dict) else {}
            req_n = int(st.get("requests") or 0)
            vals[0].set(str(req_n) if req_n else "—")
            err_n = int(st.get("errors") or 0)
            vals[1].set(str(err_n) if err_n else "—")
            ms_count = int(st.get("ms_count") or 0)
            avg_ms = (float(st.get("total_ms") or 0.0) / ms_count) if ms_count else None
            vals[2].set(fmt_ms(avg_ms))
            vals[3].set(fmt_ms(st.get("p50_ms")))
            vals[4].set(fmt_ms(st.get("p90_ms")))
            vals[5].set(fmt_ms(st.get("p99_ms")))
            vals[6].set(fmt_ms(st.get("last_ms")))
            vals[7].set(fmt_ms(st.get("last_npu_ms")))
            recent = st.get("recent_ms") if isinstance(st.get("recent_ms"), list) else []
            vals[8].set(sparkline(recent, 11))

        lr = log.get("last_request")
        if isinstance(lr, dict):
            kind = str(lr.get("kind") or "?")
            count = lr.get("count") or 0
            cnt = f" ×{count}" if count else ""
            status = lr.get("status")
            ms_s = fmt_ms(lr.get("ms"))
            npu = lr.get("npu_ms")
            npu_s = f" (NPU {fmt_ms(npu)})" if npu is not None else ""
            at = lr.get("at")
            when = fmt_ts(at, with_date=False) if at else "журнал"
            text = f"посл.: {kind}{cnt} → {status} · {ms_s}{npu_s} · {when}"
            self.last_req_var.set(clip_middle(text, 104))
        else:
            self.last_req_var.set("последний запрос: —")

        le = log.get("last_event")
        if isinstance(le, dict):
            at = le.get("at")
            when = fmt_ts(at, with_date=False) if at else "журнал"
            ev_text = f"событие: {le.get('text') or '—'} · {when}"
            self.last_ev_var.set(clip_middle(ev_text, 110))
            self.last_ev_lbl.config(fg=ERROR if le.get("error") else MUTED)
        else:
            self.last_ev_var.set("событие: —")
            self.last_ev_lbl.config(fg=MUTED)

        # Token savings card
        us = snap.get("usage")
        if not isinstance(us, dict):
            us = {}
        token_calls = int(us.get("calls") or 0)
        legacy_calls = int(us.get("legacy_calls") or 0)
        if token_calls <= 0:
            self.v_tokens.set(
                "пока нет данных — статистика копится по вызовам MCP"
            )
            self.tokens_lbl.config(fg=MUTED)
        elif legacy_calls >= token_calls:
            self.v_tokens.set(
                f"пока нет проверяемых данных — {legacy_calls} старых вызовов "
                "без списка файлов исключены; новые поиски дадут оценку"
            )
            self.tokens_lbl.config(fg=MUTED)
        else:
            saved = int(us.get("saved_tokens") or 0)
            low_saved = int(us.get("low_saved_tokens", saved) or 0)
            mcp_tok = int(us.get("mcp_tokens") or 0)
            base_tok = int(us.get("baseline_tokens") or 0)
            low_base = int(us.get("low_baseline_tokens", base_tok) or 0)
            searches = int(us.get("searches") or 0)
            unique_files = int(us.get("unique_files") or 0)
            pct = us.get("saved_pct")
            low_pct = us.get("low_saved_pct", pct)
            pct_s = f" ({float(pct):.1f}%)" if isinstance(pct, (int, float)) else ""
            if low_saved == saved:
                if saved >= 0:
                    head = f"сэкономлено ≈ {fmt_tokens(saved)} токенов{pct_s}"
                else:
                    head = f"перерасход ≈ {fmt_tokens(abs(saved))} токенов{pct_s}"
            elif low_saved >= 0:
                if isinstance(pct, (int, float)) and isinstance(low_pct, (int, float)):
                    pct_range = f" (от {float(low_pct):.1f}% до {float(pct):.1f}%)"
                else:
                    pct_range = ""
                head = (
                    f"сэкономлено ≈ от {fmt_tokens(low_saved)} до "
                    f"{fmt_tokens(saved)} токенов{pct_range}"
                )
            elif saved >= 0:
                pct_range = ""
                if isinstance(pct, (int, float)) and isinstance(low_pct, (int, float)):
                    pct_range = f" ({float(low_pct):.1f}%..{float(pct):.1f}%)"
                head = (
                    f"оценка: от перерасхода ≈ {fmt_tokens(abs(low_saved))} "
                    f"до экономии ≈ {fmt_tokens(saved)} токенов{pct_range}"
                )
            else:
                head = (
                    f"перерасход ≈ от {fmt_tokens(abs(low_saved))} "
                    f"до {fmt_tokens(abs(saved))} токенов{pct_s}"
                )
            base_s = (
                f"{fmt_tokens(low_base)}–{fmt_tokens(base_tok)}"
                if low_base != base_tok else fmt_tokens(base_tok)
            )
            files_s = f" · файлов {unique_files}" if unique_files else ""
            legacy_s = (
                f" · старых без файлов: {legacy_calls}" if legacy_calls else ""
            )
            self.v_tokens.set(
                f"{head}\nMCP {fmt_tokens(mcp_tok)} vs без MCP {base_s} · "
                f"вызовов {token_calls} (поисков {searches}){files_s}{legacy_s}"
            )
            if low_saved >= 0:
                self.tokens_lbl.config(fg=ACCENT)
            elif saved >= 0:
                self.tokens_lbl.config(fg=TEXT)
            else:
                self.tokens_lbl.config(fg=WARN)

        # Processes card
        mcp_n = int(snap.get("mcp_count") or 0)
        mcp_mem = float(snap.get("mcp_mem_mb") or 0.0)
        mcp_cpu = snap.get("mcp_cpu_pct")
        mcp_text = f"{mcp_n} проц. · {mcp_mem:.1f} МБ"
        if mcp_cpu is not None:
            mcp_text += " · CPU " + fmt_pct(mcp_cpu)
        self.v_mcp.set(mcp_text)
        total_mem = float(snap.get("total_mem_mb") or 0.0)
        total_cpu = snap.get("total_cpu_pct")
        total_text = f"{total_mem:.1f} МБ"
        if total_cpu is not None:
            total_text += " · CPU " + fmt_pct(total_cpu)
        self.v_total.set(total_text)

        # Footer / tray tooltip
        footer_text = "обновлено " + fmt_ts(snap.get("ts"), with_date=False)
        lat = snap.get("health_latency_ms")
        if health and lat is not None:
            footer_text += f" · /health {float(lat):.2f} мс"
        self.footer_var.set(footer_text)

        tip_parts = [f"NPU-RAG: {label}"]
        if idx.get("present"):
            tip_parts.append(f"{int(idx.get('chunks') or 0)} чанков")
        if health and health.get("pid"):
            tip_parts.append(f"pid {health.get('pid')}")
        tip = " · ".join(tip_parts)
        if tip != self._last_tip:
            self._last_tip = tip
            self.tray.update_tip(tip)

        self._handle_alerts(snap)
        self._maybe_draw_history(snap)

    # -- window / tray lifecycle -----------------------------------------

    def _on_unmap(self, event) -> None:
        if event.widget is not self.root or self._closing or self._hidden:
            return
        self.root.after(30, self._check_minimized)

    def _check_minimized(self) -> None:
        if self._closing or self._hidden:
            return
        try:
            if self.root.state() == "iconic":
                self.hide_window()
        except tk.TclError:
            pass

    def hide_window(self) -> None:
        if self._closing:
            return
        if not self.tray_ready:
            self.quit_app()
            return
        self._hidden = True
        try:
            self.root.withdraw()
        except tk.TclError:
            pass

    def show_window(self) -> None:
        if self._closing:
            return
        self._hidden = False
        try:
            self.root.deiconify()
            self.root.state("normal")
            self.root.lift()
            self.root.attributes("-topmost", True)
            self.root.after(120, self._drop_topmost)
            self.root.focus_force()
        except tk.TclError:
            pass

    def _drop_topmost(self) -> None:
        if self._closing:
            return
        try:
            self.root.attributes("-topmost", False)
        except tk.TclError:
            pass

    def on_close(self) -> None:
        self.hide_window()

    def quit_app(self) -> None:
        if self._closing:
            return
        self._closing = True
        try:
            self.collector_thread.stop()
        except Exception:
            pass
        try:
            self.tray.stop()
        except Exception:
            pass
        try:
            self.root.quit()
        except Exception:
            pass
        try:
            self.root.destroy()
        except Exception:
            pass


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

def enable_dpi_awareness() -> None:
    if sys.platform != "win32":
        return
    try:
        ctypes.windll.shcore.SetProcessDpiAwareness(1)
    except Exception:
        try:
            ctypes.windll.user32.SetProcessDPIAware()
        except Exception:
            pass


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="NPU-RAG Monitor: маленькое окно статистики npu-rag с иконкой в трее"
    )
    parser.add_argument(
        "--workspace",
        default=str(REPO_ROOT),
        help="стартовый workspace; показываются все найденные индексы, клик переключает",
    )
    parser.add_argument(
        "--projects-root",
        default=None,
        help="папка с проектами для списка workspace (по умолчанию — ближайшая IdeaProjects)",
    )
    parser.add_argument(
        "--interval",
        type=float,
        default=1.0,
        help="интервал обновления в секундах (по умолчанию 1.0)",
    )
    parser.add_argument(
        "--start-hidden",
        action="store_true",
        help="запуститься сразу свёрнутым в трей",
    )
    parser.add_argument(
        "--no-tray",
        action="store_true",
        help="не создавать иконку в трее (отладка)",
    )
    parser.add_argument(
        "--once",
        action="store_true",
        help="напечатать один снимок статистики в JSON и выйти",
    )
    parser.add_argument(
        "--record",
        action="store_true",
        help="с --once: записать снимок в историю монитора",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    workspace = Path(args.workspace).expanduser().resolve()
    projects_root = (
        Path(args.projects_root).expanduser().resolve()
        if args.projects_root else None
    )
    interval = max(0.5, float(args.interval))

    if args.once:
        try:
            sys.stdout.reconfigure(encoding="utf-8", errors="replace")
        except Exception:
            pass
        collector = Collector(
            workspace, interval=interval, projects_root=projects_root
        )
        snap = collector.collect(force_health=True)
        if args.record:
            HistoryStore().record(snap, force=True)
        print(json.dumps(snap, ensure_ascii=False, indent=2))
        return 0

    if tk is None:
        print("tkinter недоступен в этом Python", file=sys.stderr)
        return 2

    enable_dpi_awareness()
    root = tk.Tk()
    root.withdraw()

    collector = Collector(
        workspace, interval=interval, projects_root=projects_root
    )
    out_q: queue.Queue = queue.Queue(maxsize=8)
    history = HistoryStore()
    collector_thread = CollectorThread(collector, interval, out_q, history=history)
    collector_thread.start()

    events_q: queue.Queue = queue.Queue()
    tray = TrayIcon(events_q)
    tray_ready = False
    if not args.no_tray:
        tray_ready = tray.start()

    app = MonitorApp(
        root, collector, collector_thread, tray, events_q, out_q,
        workspace, interval, tray_ready, history=history,
    )
    if args.start_hidden and tray_ready:
        app._hidden = True
        root.withdraw()
    else:
        app.show_window()

    try:
        root.mainloop()
    finally:
        collector_thread.stop()
        tray.stop()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
