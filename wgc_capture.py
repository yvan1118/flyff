"""通过 Windows.Graphics.Capture 按窗口句柄读取客户区，允许其他窗口遮挡。"""

import ctypes as ct
from ctypes import wintypes as wt
import sys
import threading
import time

import cv2
import numpy as np

import win_game as win

_dpi = win._bind(win._user, "GetDpiForWindow", wt.UINT, wt.HWND)
_metric = win._bind(win._user, "GetSystemMetricsForDpi", ct.c_int, ct.c_int, wt.UINT)


def _bounds(window):
    """以 DWM 可见边框为原点，同时验证句柄仍属于指定的进程。"""
    hwnd = window.hwnd
    pid = wt.DWORD()
    if not hwnd or not win._window_pid(hwnd, ct.byref(pid)) or pid.value != window.pid:
        return None
    if not win._visible(hwnd) or win._minimized(hwnd):
        return None
    bounds, client, origin = wt.RECT(), wt.RECT(), wt.POINT()
    if (win._attribute(hwnd, 9, ct.byref(bounds), ct.sizeof(bounds)) != 0
            or not win._client_rect(hwnd, ct.byref(client))
            or not win._to_screen(hwnd, ct.byref(origin))):
        return None
    width, height = bounds.right - bounds.left, bounds.bottom - bounds.top
    x, y = origin.x - bounds.left, origin.y - bounds.top
    # 最大化时部分客户区可能落在 DWM 可见画面之外，只允许缺失系统边框。
    missing = max(-x, -y, x + client.right - width, y + client.bottom - height)
    if missing > 0:
        dpi = _dpi(hwnd)
        if not dpi or missing > _metric(32, dpi) + _metric(92, dpi):
            return None
    return width, height, x, y, client.right, client.bottom


def _client_image(pixels, bounds):
    width, height, x, y, cw, ch = bounds
    if pixels.shape != (height, width, 4):
        return None
    left, top = max(x, 0), max(y, 0)
    right, bottom = min(width, x + cw), min(height, y + ch)
    if left >= right or top >= bottom:
        return None
    image = cv2.cvtColor(pixels[top:bottom, left:right], cv2.COLOR_BGRA2BGR)
    if image.shape[:2] != (ch, cw):
        # 补齐不可见边缘，保证所有坐标都以完整客户区为基准。
        image = cv2.copyMakeBorder(image, top - y, y + ch - bottom, left - x,
                                   x + cw - right, cv2.BORDER_CONSTANT)
    return image


class Stream:
    """在同一个工作线程创建、读取和关闭。切换目标时须重建。"""

    def __init__(self, window: win.Window):
        if _bounds(window) is None:
            raise RuntimeError("目标窗口不可用或已最小化")
        self._window = window
        self._lock = threading.Lock()
        self._ready = threading.Event()
        self._pending = None
        self._closed = False
        self._timestamp = -1
        self._control = None
        try:
            from windows_capture import WindowsCapture

            # 让新画面更早替换缓存。识别线程仍只取最新帧，不排队追赶旧画面。
            interval = 16 if sys.getwindowsversion().build >= 26100 else None
            self._capture = WindowsCapture(window_hwnd=window.hwnd, cursor_capture=False,
                                           minimum_update_interval=interval)
            self._capture.frame_handler = self._receive
            self._capture.closed_handler = self._invalidate
            self._control = self._capture.start_free_threaded()
        except Exception as exc:
            self.close()
            raise RuntimeError(f"无法启动系统窗口捕获：{exc}") from exc

    def _receive(self, frame, control):
        # 仅缓存一帧。此版本的 Frame 持有映射缓冲区，取用时才复制并转换为 BGR。
        with self._lock:
            if not self._closed and frame.timespan > self._timestamp:
                self._timestamp = frame.timespan
                self._pending = (time.monotonic(), frame)
                self._ready.set()

    def _invalidate(self):
        with self._lock:
            self._pending = None
            self._closed = True
            self._ready.set()

    def wait_for_frame(self, timeout):
        """新帧到达即可继续处理，断流时按超时返回以执行重连。"""
        return self._ready.wait(timeout)

    @property
    def closed(self):
        with self._lock:
            return self._closed

    def read(self) -> np.ndarray | None:
        """只需图像时仍可直接读取最新帧。"""
        sample = self.read_timed()
        return None if sample is None else sample[1]

    def read_timed(self) -> tuple[float, np.ndarray] | None:
        """同一帧的回调收帧时刻和客户区图像一起返回，避免把缓存等待时间抹掉。"""
        with self._lock:
            pending, self._pending = self._pending, None
            self._ready.clear()
        if pending is None:
            return None
        received, frame = pending
        bounds = _bounds(self._window)
        if bounds is None or time.monotonic() - received > 0.3:
            return None
        image = _client_image(frame.frame_buffer, bounds)
        if image is None or self._closed or _bounds(self._window) != bounds:
            return None
        return received, image

    def close(self):
        self._invalidate()
        control, self._control = self._control, None
        try:
            if control is not None:
                control.stop()
        finally:
            # 原生对象持有 Python 回调，显式解除双向引用。
            capture = getattr(self, "_capture", None)
            if capture is not None:
                capture.frame_handler = capture.closed_handler = None
                capture.capture = None
                self._capture = None
