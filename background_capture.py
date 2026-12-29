"""请求指定窗口绘制客户区，不读取桌面像素。"""

from __future__ import annotations

import ctypes as ct
from ctypes import wintypes as wt
import struct
from typing import TYPE_CHECKING

import numpy as np

if TYPE_CHECKING:
    from win_game import Window


def _bind(library, name, result, *args):
    proc = getattr(library, name)
    proc.argtypes = args
    proc.restype = result
    return proc


_user = ct.WinDLL("user32")
_gdi = ct.WinDLL("gdi32")
_get_pid = _bind(_user, "GetWindowThreadProcessId", wt.DWORD, wt.HWND, wt.LPDWORD)
_visible = _bind(_user, "IsWindowVisible", wt.BOOL, wt.HWND)
_minimized = _bind(_user, "IsIconic", wt.BOOL, wt.HWND)
_client_rect = _bind(_user, "GetClientRect", wt.BOOL, wt.HWND, wt.LPRECT)
_client_origin = _bind(_user, "ClientToScreen", wt.BOOL, wt.HWND, wt.LPPOINT)
_window_rect = _bind(_user, "GetWindowRect", wt.BOOL, wt.HWND, wt.LPRECT)
_print_window = _bind(_user, "PrintWindow", wt.BOOL, wt.HWND, wt.HDC, wt.UINT)
_memory_dc = _bind(_gdi, "CreateCompatibleDC", wt.HDC, wt.HDC)
_create_dib = _bind(_gdi, "CreateDIBSection", wt.HBITMAP, wt.HDC, wt.LPVOID,
                   wt.UINT, ct.POINTER(wt.LPVOID), wt.HANDLE, wt.DWORD)
_select = _bind(_gdi, "SelectObject", wt.HGDIOBJ, wt.HDC, wt.HGDIOBJ)
_delete = _bind(_gdi, "DeleteObject", wt.BOOL, wt.HGDIOBJ)
_delete_dc = _bind(_gdi, "DeleteDC", wt.BOOL, wt.HDC)
_flush = _bind(_gdi, "GdiFlush", wt.BOOL)

_PW_CLIENTONLY = 1
_PW_RENDERFULLCONTENT = 2


def _matches(window: Window) -> bool:
    hwnd = window.hwnd
    if not hwnd or not _visible(hwnd) or _minimized(hwnd):
        return False
    pid = wt.DWORD()
    rect, point = wt.RECT(), wt.POINT()
    return bool(
        _get_pid(hwnd, ct.byref(pid)) and pid.value == window.pid
        and _client_rect(hwnd, ct.byref(rect)) and _client_origin(hwnd, ct.byref(point))
        and (point.x, point.y, rect.right, rect.bottom)
        == (window.x, window.y, window.width, window.height)
    )


def _paint(window: Window, dc, pixels, left, top):
    width, height = window.width, window.height
    # 有的窗口会忽略“只绘制客户区”。在多出来的边框写入标记，发现被覆盖时
    # 重新请求整窗渲染，再按客户区真实偏移裁切，避免把标题栏当成游戏。
    marker = (19, 241, 87)
    # 某些非合成窗口带完整渲染标志时返回成功却不绘制。最后再请求普通客户区。
    for flags in (_PW_CLIENTONLY | _PW_RENDERFULLCONTENT, _PW_RENDERFULLCONTENT, _PW_CLIENTONLY):
        if not _matches(window):
            return None
        pixels[:] = 0
        if flags & _PW_CLIENTONLY:
            pixels[height:] = marker
            pixels[:, width:] = marker
        if not _print_window(window.hwnd, dc, flags) or not _flush():
            continue
        if flags & _PW_CLIENTONLY:
            if not np.all(pixels[height:] == marker) or not np.all(pixels[:, width:] == marker):
                continue
            client = pixels[:height, :width]
        else:
            client = pixels[top:top + height, left:left + width]
        if client.any():
            return client.copy()
    return None


def grab_client(window: Window) -> np.ndarray | None:
    """同步返回 BGR 客户区；目标不可用、画面全黑或窗口变化时返回空值。"""
    if window.width <= 0 or window.height <= 0 or not _matches(window):
        return None
    outer = wt.RECT()
    if not _window_rect(window.hwnd, ct.byref(outer)):
        return None
    left, top = window.x - outer.left, window.y - outer.top
    width, height = outer.right - outer.left, outer.bottom - outer.top
    if left < 0 or top < 0 or left + window.width > width or top + window.height > height:
        return None

    # 使用独立内存位图。负高度指定从上至下存放，24 位每行按四字节对齐。
    header = ct.create_string_buffer(struct.pack("<IiiHH", 40, width, -height, 1, 24), 44)
    stride = (width * 3 + 3) & ~3
    dc = _memory_dc(None)
    if not dc:
        return None
    bitmap = previous = None
    try:
        bits = wt.LPVOID()
        bitmap = _create_dib(dc, header, 0, ct.byref(bits), None, 0)
        if not bitmap or not bits.value:
            return None
        previous = _select(dc, bitmap)
        if not previous:
            return None
        storage = (ct.c_ubyte * (stride * height)).from_address(bits.value)
        pixels = np.ndarray((height, width, 3), np.uint8, storage, strides=(stride, 3, 1))
        frame = _paint(window, dc, pixels, left, top)
        return frame if _matches(window) else None
    finally:
        if previous:
            _select(dc, previous)
        if bitmap:
            _delete(bitmap)
        _delete_dc(dc)
