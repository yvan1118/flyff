"""识别和绑定独立的 Chrome 游戏窗口，提供前台输入及状态浮窗。"""

import ctypes as ct
from ctypes import wintypes as wt
from dataclasses import dataclass, field
import os
import re
import sys
import time

import numpy as np


class _Mouse(ct.Structure):
    _fields_ = [
        ("dx", wt.LONG), ("dy", wt.LONG), ("mouseData", wt.DWORD),
        ("dwFlags", wt.DWORD), ("time", wt.DWORD), ("extra", ct.c_size_t),
    ]


class _Keyboard(ct.Structure):
    _fields_ = [
        ("vk", wt.WORD), ("scan", wt.WORD), ("flags", wt.DWORD),
        ("time", wt.DWORD), ("extra", ct.c_size_t),
    ]


class _Payload(ct.Union):
    _fields_ = [("mouse", _Mouse), ("keyboard", _Keyboard)]


class _Input(ct.Structure):
    _fields_ = [("kind", wt.DWORD), ("event", _Payload)]


class _BitmapHeader(ct.Structure):
    _fields_ = [
        ("size", wt.DWORD), ("width", wt.LONG), ("height", wt.LONG),
        ("planes", wt.WORD), ("bits", wt.WORD), ("compression", wt.DWORD),
        ("image_size", wt.DWORD), ("horizontal", wt.LONG), ("vertical", wt.LONG),
        ("colors", wt.DWORD), ("important", wt.DWORD),
    ]


def _bind(library, name, result, *arguments):
    function = getattr(library, name)
    function.restype = result
    function.argtypes = arguments
    return function


_user = ct.WinDLL("user32")
_kernel = ct.WinDLL("kernel32")
_gdi = ct.WinDLL("gdi32")
_dwm = ct.WinDLL("dwmapi")
_foreground = _bind(_user, "GetForegroundWindow", wt.HWND)
_request_foreground = _bind(_user, "SetForegroundWindow", wt.BOOL, wt.HWND)
_show_async = _bind(_user, "ShowWindowAsync", wt.BOOL, wt.HWND, ct.c_int)
_visible = _bind(_user, "IsWindowVisible", wt.BOOL, wt.HWND)
_minimized = _bind(_user, "IsIconic", wt.BOOL, wt.HWND)
_window_text = _bind(_user, "GetWindowTextW", ct.c_int, wt.HWND, wt.LPWSTR, ct.c_int)
_window_pid = _bind(_user, "GetWindowThreadProcessId", wt.DWORD, wt.HWND, wt.LPDWORD)
_window_class = _bind(_user, "GetClassNameW", ct.c_int, wt.HWND, wt.LPWSTR, ct.c_int)
_enum_callback = ct.WINFUNCTYPE(wt.BOOL, wt.HWND, wt.LPARAM)
_enumerate = _bind(_user, "EnumWindows", wt.BOOL, _enum_callback, wt.LPARAM)
_enabled = _bind(_user, "IsWindowEnabled", wt.BOOL, wt.HWND)
_client_rect = _bind(_user, "GetClientRect", wt.BOOL, wt.HWND, wt.LPRECT)
_to_screen = _bind(_user, "ClientToScreen", wt.BOOL, wt.HWND, wt.LPPOINT)
_window_rect = _bind(_user, "GetWindowRect", wt.BOOL, wt.HWND, wt.LPRECT)
_other_window = _bind(_user, "GetWindow", wt.HWND, wt.HWND, wt.UINT)
_attribute = _bind(_dwm, "DwmGetWindowAttribute", wt.LONG, wt.HWND, wt.DWORD, wt.LPVOID, wt.DWORD)
_metrics = _bind(_user, "GetSystemMetrics", ct.c_int, ct.c_int)
_cursor = _bind(_user, "GetCursorPos", wt.BOOL, wt.LPPOINT)
_at_point = _bind(_user, "WindowFromPoint", wt.HWND, wt.POINT)
_ancestor = _bind(_user, "GetAncestor", wt.HWND, wt.HWND, wt.UINT)
_get_style = _bind(_user, "GetWindowLongW", wt.LONG, wt.HWND, ct.c_int)
_set_style = _bind(_user, "SetWindowLongW", wt.LONG, wt.HWND, ct.c_int, wt.LONG)
_layer_alpha = _bind(_user, "SetLayeredWindowAttributes", wt.BOOL, wt.HWND,
                    wt.DWORD, ct.c_ubyte, wt.DWORD)
_position = _bind(_user, "SetWindowPos", wt.BOOL, wt.HWND, wt.HWND, ct.c_int,
                 ct.c_int, ct.c_int, ct.c_int, wt.UINT)
_key_state = _bind(_user, "GetAsyncKeyState", wt.SHORT, ct.c_int)
_map_key = _bind(_user, "MapVirtualKeyW", wt.UINT, wt.UINT, wt.UINT)
_send_input = _bind(_user, "SendInput", wt.UINT, wt.UINT, ct.POINTER(_Input), ct.c_int)
_open_process = _bind(_kernel, "OpenProcess", wt.HANDLE, wt.DWORD, wt.BOOL, wt.DWORD)
_process_path = _bind(_kernel, "QueryFullProcessImageNameW", wt.BOOL, wt.HANDLE,
                     wt.DWORD, wt.LPWSTR, wt.LPDWORD)
_close = _bind(_kernel, "CloseHandle", wt.BOOL, wt.HANDLE)
_mutex = _bind(ct.WinDLL("kernel32", use_last_error=True), "CreateMutexW",
               wt.HANDLE, wt.LPVOID, wt.BOOL, wt.LPCWSTR)
_get_dc = _bind(_user, "GetDC", wt.HDC, wt.HWND)
_release_dc = _bind(_user, "ReleaseDC", ct.c_int, wt.HWND, wt.HDC)
_create_dc = _bind(_gdi, "CreateCompatibleDC", wt.HDC, wt.HDC)
_delete_dc = _bind(_gdi, "DeleteDC", wt.BOOL, wt.HDC)
_create_bitmap = _bind(_gdi, "CreateCompatibleBitmap", wt.HBITMAP, wt.HDC, ct.c_int, ct.c_int)
_select = _bind(_gdi, "SelectObject", wt.HGDIOBJ, wt.HDC, wt.HGDIOBJ)
_delete = _bind(_gdi, "DeleteObject", wt.BOOL, wt.HGDIOBJ)
_blit = _bind(_gdi, "BitBlt", wt.BOOL, wt.HDC, ct.c_int, ct.c_int, ct.c_int, ct.c_int,
             wt.HDC, ct.c_int, ct.c_int, wt.DWORD)
_read_bitmap = _bind(_gdi, "GetDIBits", ct.c_int, wt.HDC, wt.HBITMAP, wt.UINT,
                    wt.UINT, wt.LPVOID, ct.POINTER(_BitmapHeader), wt.UINT)
_GAME_TITLE = re.compile(r"(?:^|[-–—]\s*)飞飞[:：]?无限宇宙(?:\s*[-–—].*)?$")


@dataclass(frozen=True)
class Binding:
    """选择列表的每一项对应一个独立窗口，同一进程可有多个同名角色。"""
    hwnd: int
    pid: int
    thread: int
    title: str

    @property
    def label(self):
        match = _GAME_TITLE.search(self.title)
        name = self.title[:match.start()].strip() if match else self.title
        return f"{name or '飞飞无限宇宙'}   ·   窗口 {self.hwnd:06X}"


@dataclass(frozen=True)
class Window:
    hwnd: int
    pid: int
    title: str
    x: int
    y: int
    width: int
    height: int
    timestamp: float = field(default_factory=time.monotonic, compare=False)
    # 只有当前帧识别到了游戏面板，才允许定位重叠的网页子窗口。
    view_origin: tuple[int, int] | None = field(default=None, compare=False)


def enable_dpi():
    """在创建界面之前调用，让截图和输入统一使用物理像素。"""
    if hasattr(_user, "SetProcessDpiAwarenessContext"):
        _user.SetProcessDpiAwarenessContext(ct.c_void_p(-4))
    else:
        _user.SetProcessDPIAware()


def acquire_instance(name=r"Local\FFlyAssistant_6AF837CB"):
    """互斥句柄由进程持有至退出，避免两个助手重复点击或同时吃药。"""
    handle = _mutex(None, False, name)
    if not handle:
        raise ct.WinError(ct.get_last_error())
    if ct.get_last_error() == 183:
        _close(handle)
        return False
    return True


def _executable(pid, capacity=1024):
    """只查询进程可执行文件的完整路径。"""
    process = _open_process(0x1000, False, pid)
    if not process:
        return ""
    try:
        path = ct.create_unicode_buffer(capacity)
        size = wt.DWORD(len(path))
        return path.value if _process_path(process, 0, path, ct.byref(size)) else ""
    finally:
        _close(process)


def _is_chrome(pid):
    return _executable(pid).lower().endswith("\\chrome.exe")


def restore_assistant(title: str) -> bool:
    """再次启动时恢复同一安装路径下的助手。系统拒绝切换焦点不影响恢复结果。"""
    # 源码运行时，可执行文件只是通用的 Python 解释器，不能据此辨认助手。
    if not getattr(sys, "frozen", False) or not title or not sys.executable:
        return False
    expected = os.path.normcase(os.path.normpath(sys.executable))

    def identity(hwnd):
        kind = ct.create_unicode_buffer(64)
        if (not _visible(hwnd) or not _window_class(hwnd, kind, len(kind))
                or kind.value != "TkTopLevel"):
            return None
        # 多留空间，防止较长的窗口标题被截断后与目标标题相同。
        text = ct.create_unicode_buffer(2 * len(title) + 2)
        if not _window_text(hwnd, text, len(text)) or text.value != title:
            return None
        pid = wt.DWORD()
        thread = _window_pid(hwnd, ct.byref(pid))
        if not thread or not pid.value or pid.value == os.getpid():
            return None
        path = _executable(pid.value, 32768)
        if not path or os.path.normcase(os.path.normpath(path)) != expected:
            return None
        return pid.value, thread

    matches = []

    @_enum_callback
    def collect(hwnd, _):
        owner = identity(hwnd)
        if owner is not None:
            matches.append((hwnd, owner))
        return True

    if not _enumerate(collect, 0) or len(matches) != 1:
        return False
    hwnd, owner = matches[0]
    if identity(hwnd) != owner:
        return False
    if _minimized(hwnd):
        # 跨进程异步请求还原，防止已有窗口无响应时新进程一直等待。
        if not _show_async(hwnd, 9):  # SW_RESTORE
            return False
        for _ in range(25):
            if not _minimized(hwnd):
                break
            time.sleep(0.02)
    if _minimized(hwnd) or identity(hwnd) != owner:
        return False
    _request_foreground(hwnd)
    return True


def _desktop():
    # 虚拟桌面的左、上、宽、高，兼容位于主显示器左边或上方的副屏。
    return tuple(_metrics(index) for index in (76, 77, 78, 79))


_overlay_hwnd = None
_EX_STYLE = -20
# 不激活、分层、鼠标穿透、工具窗口。
_OVERLAY_STYLE = 0x08000000 | 0x00080000 | 0x00000020 | 0x00000080
_SHOW_INACTIVE = 0x0040 | 0x0010  # 显示窗口且不激活


def _is_overlay(hwnd):
    if not hwnd or hwnd != _overlay_hwnd:
        return False
    pid = wt.DWORD()
    _window_pid(hwnd, ct.byref(pid))
    return (pid.value == os.getpid()
            and _get_style(hwnd, _EX_STYLE) & _OVERLAY_STYLE == _OVERLAY_STYLE)


def prepare_overlay(widget) -> None:
    """在主线程中初始化尚未显示的 Tk 计时浮层。"""
    global _overlay_hwnd
    widget.withdraw()
    widget.overrideredirect(True)
    widget.attributes("-topmost", True)
    widget.update_idletasks()
    # Tk 的客户区和顶层包装窗口有不同句柄；扩展样式需写在外层。
    child = widget.winfo_id()
    hwnd = _ancestor(child, 2)
    if not hwnd or hwnd == child:
        raise RuntimeError("无法获取计时浮层窗口")
    style = _get_style(hwnd, _EX_STYLE)
    _set_style(hwnd, _EX_STYLE, style | _OVERLAY_STYLE)
    alpha = round(255 * float(widget.attributes("-alpha")))
    if not _layer_alpha(hwnd, 0, alpha, 2):
        raise RuntimeError("无法设置计时浮层透明度")
    _overlay_hwnd = hwnd
    if not _is_overlay(hwnd):
        _overlay_hwnd = None
        raise RuntimeError("无法设置计时浮层鼠标穿透")

    def unregister(event):
        global _overlay_hwnd
        if event.widget is widget and _overlay_hwnd == hwnd:
            _overlay_hwnd = None

    widget.bind("<Destroy>", unregister, add="+")


def show_overlay(widget, x: int, y: int) -> None:
    """以物理屏幕坐标显示计时浮层，保持游戏窗口焦点。"""
    widget.update_idletasks()
    child = widget.winfo_id()
    hwnd = _ancestor(child, 2)
    if not _is_overlay(hwnd):
        return
    width, height = widget.winfo_reqwidth(), widget.winfo_reqheight()
    # Tk 在 Windows 上调用 deiconify 可能激活应用，因此两层均采用非激活显示。
    _position(child, None, 0, 0, width, height, _SHOW_INACTIVE | 0x0004)
    _position(hwnd, -1, x, y, width, height, _SHOW_INACTIVE | 0x0200)


def hide_overlay(widget) -> None:
    """隐藏浮层，保留其尺寸、位置及层级。"""
    hwnd = _ancestor(widget.winfo_id(), 2)
    if _is_overlay(hwnd) and _visible(hwnd):
        _position(hwnd, None, 0, 0, 0, 0, 0x0080 | 0x0010 | 0x0007)


def _unobstructed(window):
    # 从游戏窗口向上扫描，过滤其他虚拟桌面中不可见的窗口。
    hwnd = _other_window(window.hwnd, 3)  # GW_HWNDPREV
    seen = set()
    while hwnd:
        if hwnd in seen:
            return False
        seen.add(hwnd)
        if _visible(hwnd) and not _minimized(hwnd) and not _is_overlay(hwnd):
            rect = wt.RECT()
            if not _window_rect(hwnd, ct.byref(rect)):
                return False
            if (rect.left < window.x + window.width and rect.right > window.x
                    and rect.top < window.y + window.height and rect.bottom > window.y
                    and rect.right > rect.left and rect.bottom > rect.top):
                cloaked = wt.DWORD()
                _attribute(hwnd, 14, ct.byref(cloaked), ct.sizeof(cloaked))
                if not cloaked.value:
                    return False
        hwnd = _other_window(hwnd, 3)
    return True


def identify(hwnd: int) -> Binding | None:
    """只接受 Chrome 主窗口。按句柄验明进程、所属线程以及当前游戏标题。"""
    if not hwnd or not _visible(hwnd):
        return None
    kind = ct.create_unicode_buffer(64)
    if not _window_class(hwnd, kind, len(kind)) or kind.value != "Chrome_WidgetWin_1":
        return None
    title = ct.create_unicode_buffer(512)
    if not _window_text(hwnd, title, len(title)) or not _GAME_TITLE.search(title.value):
        return None
    pid = wt.DWORD()
    thread = _window_pid(hwnd, ct.byref(pid))
    if not thread or not _is_chrome(pid.value):
        return None
    return Binding(hwnd, pid.value, thread, title.value)


def list_games() -> list[Binding]:
    games = []

    @_enum_callback
    def collect(hwnd, _):
        entry = identify(hwnd)
        if entry is not None:
            games.append(entry)
        return True

    _enumerate(collect, 0)
    return sorted(games, key=lambda item: item.hwnd)


def foreground_game():
    return identify(_foreground())


def is_front(hwnd):
    return _foreground() == hwnd


def modifiers_down():
    return any(hotkey(key) for key in (16, 17, 18, 91, 92))


def client_window(binding: Binding) -> Window | None:
    """后台图像按完整客户区定位，不受桌面位置和窗口叠放顺序影响。"""
    hwnd = binding.hwnd
    if _minimized(hwnd) or not _enabled(hwnd) or identify(hwnd) != binding:
        return None
    rect, origin = wt.RECT(), wt.POINT()
    if not _client_rect(hwnd, ct.byref(rect)) or not _to_screen(hwnd, ct.byref(origin)):
        return None
    if rect.right < 640 or rect.bottom < 400:
        return None
    return Window(hwnd, binding.pid, binding.title, origin.x, origin.y, rect.right, rect.bottom)


def _active_window(binding):
    hwnd = binding.hwnd
    if not is_front(hwnd):
        return None
    client = client_window(binding)
    if client is None:
        return None
    # 最大化的窗口可能包含屏幕外的不可见边框。
    bounds = wt.RECT()
    x, y = client.x, client.y
    right, bottom = x + client.width, y + client.height
    if _attribute(hwnd, 9, ct.byref(bounds), ct.sizeof(bounds)) == 0:
        x, y = max(x, bounds.left), max(y, bounds.top)
        right, bottom = min(right, bounds.right), min(bottom, bounds.bottom)
    left, top, width, height = _desktop()
    if x < left or y < top or right > left + width or bottom > top + height:
        return None
    if right - x < 640 or bottom - y < 400:
        return None
    window = Window(hwnd, binding.pid, binding.title, x, y, right - x, bottom - y)
    return window if _unobstructed(window) and hwnd == _foreground() else None


def _grab(window):
    width, height = window.width, window.height
    screen = _get_dc(None)
    if not screen:
        return None
    memory = bitmap = None
    try:
        memory = _create_dc(screen)
        bitmap = _create_bitmap(screen, width, height)
        if not memory or not bitmap:
            return None
        previous = _select(memory, bitmap)
        if not previous:
            return None
        try:
            if not _blit(memory, 0, 0, width, height, screen, window.x, window.y, 0x40CC0020):
                return None
        finally:
            _select(memory, previous)
        # 负高度使首行对应屏幕顶部，24 位位图的每行按四字节对齐。
        header = _BitmapHeader(ct.sizeof(_BitmapHeader), width, -height, 1, 24)
        data = np.empty((height, (width * 3 + 3) & ~3), np.uint8)
        copied = _read_bitmap(screen, bitmap, 0, height, data.ctypes.data, ct.byref(header), 0)
        if copied != height:
            return None
        return data[:, :width * 3].reshape(height, width, 3)
    finally:
        if bitmap:
            _delete(bitmap)
        if memory:
            _delete_dc(memory)
        _release_dc(None, screen)


def capture(binding: Binding) -> tuple[Window, np.ndarray] | None:
    """取得前台游戏的客户区和 BGR 画面，切换窗口时丢弃这一帧。"""
    window = _active_window(binding)
    if window is None:
        return None
    frame = _grab(window)
    if frame is None or _active_window(binding) != window:
        return None
    return window, frame


def hotkey(vk: int) -> bool:
    return bool(_key_state(vk) & 0x8000)


def _send(binding, window, inputs):
    # 不打断拖拽或组合键，不使用旧帧点击刚切换的窗口。
    if any(hotkey(vk) for vk in (1, 2, 4, 16, 17, 18, 91, 92, 0x78)):
        return False
    if time.monotonic() - window.timestamp > 1.0 or _active_window(binding) != window:
        return False
    events = (_Input * len(inputs))(*inputs)
    return _send_input(len(inputs), events, ct.sizeof(_Input)) == len(inputs)


def press(binding, window: Window, vk: int) -> bool:
    if not 1 <= vk <= 254 or hotkey(vk):
        return False
    scan = _map_key(vk, 0)
    return _send(binding, window, [
        _Input(1, _Payload(keyboard=_Keyboard(vk, scan, 0))),
        _Input(1, _Payload(keyboard=_Keyboard(vk, scan, 2))),
    ])


def click(binding, window: Window, x: int, y: int, count: int = 1) -> bool:
    """坐标相对于刚捕获的画面。移动、点击和归位同批提交。"""
    if count not in (1, 2) or not (0 <= x < window.width and 0 <= y < window.height):
        return False
    target = wt.POINT(window.x + int(x), window.y + int(y))
    if _ancestor(_at_point(target), 2) != window.hwnd:
        return False
    original = wt.POINT()
    left, top, width, height = _desktop()
    if not _cursor(ct.byref(original)) or width <= 0 or height <= 0:
        return False

    def move(point):
        dx = ((point.x - left) * 65536 + 32768) // width
        dy = ((point.y - top) * 65536 + 32768) // height
        return _Input(0, _Payload(mouse=_Mouse(dx, dy, 0, 0xC001)))

    down = _Input(0, _Payload(mouse=_Mouse(dwFlags=2)))
    up = _Input(0, _Payload(mouse=_Mouse(dwFlags=4)))
    return _send(binding, window, [move(target), *([down, up] * count), move(original)])
