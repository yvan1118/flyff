"""把鼠标、数字键、短步、跳跃和转向消息投递给绑定的窗口，不改变前台窗口或系统光标。

返回值只表示消息是否已入队，动作是否生效仍需核对后续游戏画面。
"""

from __future__ import annotations

import ctypes as ct
from ctypes import wintypes as wt
import time
from typing import TYPE_CHECKING, Callable

if TYPE_CHECKING:
    from win_game import Window


_user = ct.WinDLL("user32", use_last_error=True)


def _bind(name, result, *arguments):
    function = getattr(_user, name)
    function.restype = result
    function.argtypes = arguments
    return function


_visitor = ct.WINFUNCTYPE(wt.BOOL, wt.HWND, wt.LPARAM)
_enum = _bind("EnumChildWindows", wt.BOOL, wt.HWND, _visitor, wt.LPARAM)
_class_name = _bind("GetClassNameW", ct.c_int, wt.HWND, wt.LPWSTR, ct.c_int)
_class_style = _bind("GetClassLongW", wt.DWORD, wt.HWND, ct.c_int)
_owner = _bind("GetWindowThreadProcessId", wt.DWORD, wt.HWND, wt.LPDWORD)
_root = _bind("GetAncestor", wt.HWND, wt.HWND, wt.UINT)
_visible = _bind("IsWindowVisible", wt.BOOL, wt.HWND)
_enabled = _bind("IsWindowEnabled", wt.BOOL, wt.HWND)
_minimized = _bind("IsIconic", wt.BOOL, wt.HWND)
_rect = _bind("GetClientRect", wt.BOOL, wt.HWND, wt.LPRECT)
_to_screen = _bind("ClientToScreen", wt.BOOL, wt.HWND, wt.LPPOINT)
_to_client = _bind("ScreenToClient", wt.BOOL, wt.HWND, wt.LPPOINT)
_child_at = _bind("ChildWindowFromPointEx", wt.HWND, wt.HWND, wt.POINT, wt.UINT)
_map_key = _bind("MapVirtualKeyW", wt.UINT, wt.UINT, wt.UINT)
_post = _bind("PostMessageW", wt.BOOL, wt.HWND, wt.UINT, wt.WPARAM, wt.LPARAM)

_RENDER_CLASS = "Chrome_RenderWidgetHostHWND"
_WM_MOUSEMOVE, _WM_LBUTTONDOWN, _WM_LBUTTONUP, _WM_LBUTTONDBLCLK = range(0x200, 0x204)
_WM_RBUTTONDOWN, _WM_RBUTTONUP = 0x204, 0x205
_MK_RBUTTON = 0x0002
_WM_KEYDOWN, _WM_KEYUP = 0x100, 0x101
_VK_LEFT, _VK_RIGHT = 0x25, 0x27
_CS_DBLCLKS = 0x0008
# 让单击的按下和松开分处不同的游戏采样时刻，仍然只投递一对消息。
CLICK_HOLD = .042


class Delivery:
    """一次动作独享检查记录。首次中断原因和最终释放结果分开保存。"""

    def __init__(self, issue: Callable[[], str]):
        self.issue = issue
        self.reason = ""
        self.fatal = False
        self.released = False
        self.key_recipient = None

    @classmethod
    def wrap(cls, valid):
        # 兼容原有的布尔检查回调，调用方仍只接收动作成功与否。
        if isinstance(valid, cls):
            return valid
        return cls(lambda: "" if valid() else "条件不符")

    def fail(self, reason, *, fatal=False):
        if not self.reason:
            self.reason = reason
        elif fatal:
            self.reason += "，" + reason
        self.fatal |= fatal
        return False

    def __call__(self, stage="按下前"):
        issue = self.issue()
        return not issue or self.fail(f"{stage}，{issue}")

    def post(self, hwnd, message, key, param, stage, *, release=False):
        # 只读取本次调用的系统错误。后续检查窗口和松键会改写错误码。
        ct.set_last_error(0)
        try:
            sent = _post(hwnd, message, key, param)
        except Exception:
            self.fail(f"{stage}异常，投递状态不明", fatal=True)
            raise
        if sent:
            return True
        code = ct.get_last_error()
        detail = "系统拒绝访问" if code == 5 else "消息未入队"
        return self.fail(f"{stage}失败，{detail}（错误码 {code}）", fatal=release or code == 5)

    def release(self, window, hwnd, message, key, param):
        # 不向新的接收窗口补发。中断时也必须确认原窗口的松开消息入队。
        if not _owned(hwnd, window):
            return self.fail("松开失败，原接收窗口已失效", fatal=True)
        self.released = self.post(hwnd, message, key, param, "松开", release=True)
        return self.released


def _owned(hwnd: int, window: Window) -> bool:
    pid = wt.DWORD()
    return bool(hwnd and _owner(hwnd, ct.byref(pid)) and pid.value == window.pid
                and _root(hwnd, 2) == window.hwnd)


def _belongs(hwnd: int, window: Window) -> bool:
    return bool(_owned(hwnd, window) and _visible(hwnd) and _enabled(hwnd))


def _renderers(window: Window):
    """只检查绑定窗口的子树。窗口移动或身份变化时拒绝使用上一帧的坐标。"""
    top = window.hwnd
    bounds, origin = wt.RECT(), wt.POINT()
    if (not _belongs(top, window) or _minimized(top) or not _rect(top, ct.byref(bounds))
            or not _to_screen(top, ct.byref(origin))
            or (origin.x, origin.y, bounds.right, bounds.bottom)
            != (window.x, window.y, window.width, window.height)):
        return None
    renderers = []
    name = ct.create_unicode_buffer(128)

    @_visitor
    def visit(child, _):
        if _class_name(child, name, len(name)) and name.value == _RENDER_CLASS:
            renderers.append(child)
        return True

    _enum(top, visit, 0)
    return renderers


def _page_at(window: Window, x: int, y: int):
    # 只在绑定窗口内部按层次查找，其他程序挡在上方时也无需移动系统鼠标。
    return _child_at(window.hwnd, wt.POINT(x, y), 1 | 2 | 4)


def _probes(window: Window):
    x, y = window.view_origin
    return ((x + 60, y + 38), (window.width - 100, y + 85),
            ((x + window.width) // 2, (y + window.height) // 2))


def _matches_view(window: Window, hwnd: int):
    if not _belongs(hwnd, window):
        return False
    origin, rect = wt.POINT(), wt.RECT()
    if not _to_screen(hwnd, ct.byref(origin)) or not _rect(hwnd, ct.byref(rect)):
        return False
    x, y = window.view_origin
    left, top = origin.x - window.x, origin.y - window.y
    # 最大化时客户区可能多出系统边框。
    return max(abs(left - x), abs(top - y), abs(left + rect.right - window.width),
               abs(top + rect.bottom - window.height)) <= 16


def _recipient(window: Window) -> int | None:
    """部分版本直接在顶层处理消息，避免同时投递两处。"""
    renderers = _renderers(window)
    if renderers is None:
        return None
    if not renderers:
        return window.hwnd
    visible = [child for child in renderers if _visible(child)]
    if not visible:
        return None
    if window.view_origin is None:
        return visible[0] if len(visible) == 1 and _belongs(visible[0], window) else None
    # Chrome 切换标签页后可能同时保留多个同尺寸可见子窗口。生命条、小地图、
    # 场景中心必须落在同一个最上层的网页，且网页边界必须与识别到的游戏区一致。
    hits = {_page_at(window, x, y) for x, y in _probes(window)}
    if len(hits) != 1:
        return None
    hwnd = hits.pop()
    if hwnd == window.hwnd:
        # 透明的渲染子窗口不参与系统命中。仅在确有与游戏区对齐的网页时，
        # 直接向已绑定的 Chrome 主窗口发送一次，坐标保留浏览器工具栏偏移。
        return hwnd if any(_matches_view(window, child) for child in visible) else None
    return hwnd if hwnd in visible and _matches_view(window, hwnd) else None


def ready(window: Window) -> bool:
    """在战斗决策前排除正在切换的网页，避免消费一次尚未发出的动作。"""
    return _recipient(window) is not None


def check_route(window: Window, point=None) -> str:
    """只读自检。只报告投递条件，不记录网页标题、句柄或画面。"""
    renderers = _renderers(window)
    if renderers is None:
        return "游戏窗口尺寸或状态改变"
    visible = [child for child in renderers if _visible(child)]
    sizes = []
    for child in visible:
        rect, origin = wt.RECT(), wt.POINT()
        if _rect(child, ct.byref(rect)) and _to_screen(child, ct.byref(origin)):
            sizes.append(f"{origin.x-window.x},{origin.y-window.y} {rect.right}×{rect.bottom} 可用{int(_belongs(child,window))}")
    hwnd = _recipient(window)
    if not hwnd:
        hits = []
        if window.view_origin is not None:
            for flags in (1, 3, 7):
                for x, y in _probes(window):
                    hit = _child_at(window.hwnd, wt.POINT(x, y), flags)
                    hits.append(visible.index(hit) if hit in visible else '主' if hit == window.hwnd else '其他')
        return f"网页无法唯一定位，可见 {len(visible)}/{len(renderers)}，区域 {sizes}，命中 {hits}"
    if point and _mouse_position(window, hwnd, *point) is None:
        return f"落点超出网页，区域 {sizes}"
    return ""


def _mouse_position(window: Window, hwnd: int, x: int, y: int) -> int | None:
    point = wt.POINT(x, y)
    if window.view_origin is not None:
        left, top = window.view_origin
        if x < left or y < top or _page_at(window, x, y) != hwnd:
            return None
    if hwnd != window.hwnd:
        if not _to_screen(window.hwnd, ct.byref(point)) or not _to_client(hwnd, ct.byref(point)):
            return None
    rect = wt.RECT()
    if not _rect(hwnd, ct.byref(rect)):
        return None
    # 鼠标消息的两个坐标都是有符号的 16 位整数。
    if not (0 <= point.x < min(rect.right, 32768) and 0 <= point.y < min(rect.bottom, 32768)):
        return None
    return point.x | (point.y << 16)


def hover(window: Window, x: int, y: int, valid: Callable[[], bool]) -> bool:
    """仅向目标窗口投递一次不带按键的移动消息，供下一帧复核目标。"""
    if not (0 <= x < window.width and 0 <= y < window.height and valid()):
        return False
    hwnd = _recipient(window)
    if hwnd is None:
        return False
    pos = _mouse_position(window, hwnd, x, y)
    return bool(pos is not None and valid() and _post(hwnd, _WM_MOUSEMOVE, 0, pos))


def click(window: Window, x: int, y: int, count: int, valid: Callable[[], bool]) -> bool:
    """以完整客户区为原点，向同一个窗口发送单击或双击。"""
    if count not in (1, 2) or not (0 <= x < window.width and 0 <= y < window.height):
        return False
    if not valid():
        return False
    hwnd = _recipient(window)
    if hwnd is None:
        return False
    pos = _mouse_position(window, hwnd, x, y)
    if pos is None or not _post(hwnd, _WM_MOUSEMOVE, 0, pos):
        return False
    for index in range(count):
        if index:
            # 让两次点击拥有不同时间戳。第二次按下前再次核对网页和坐标。
            time.sleep(0.032)
        if _recipient(window) != hwnd or _mouse_position(window, hwnd, x, y) != pos:
            return False
        down = _WM_LBUTTONDOWN
        if index and _class_style(hwnd, -26) & _CS_DBLCLKS:
            down = _WM_LBUTTONDBLCLK
        # 窗口和坐标复核也会消耗时间，临近按下再检查画面时效、绑定与停止键。
        if not valid():
            return False
        if not _post(hwnd, down, 1, pos):
            return False
        try:
            if count == 1:
                time.sleep(CLICK_HOLD)
        finally:
            # 停止、切页时也只释放原接收窗口，绝不向新页面补点。
            released = _owned(hwnd, window) and _post(hwnd, _WM_LBUTTONUP, 0, pos)
        if not released:
            return False
    return True


def _key_param(vk):
    scan = _map_key(vk, 0)
    if not scan:
        return None
    param = 1 | ((scan & 0xFF) << 16)
    if vk in (_VK_LEFT, _VK_RIGHT):
        # 方向键使用扩展扫描码，与小键盘上的同位置按键区分。
        param |= 1 << 24
    return param


def release_camera(window, direction, recipient):
    """仅补发本次转向的松键，拒绝转交到新页面或新的接收窗口。"""
    if direction not in (-1, 1) or not recipient or _recipient(window) != recipient:
        return False
    vk = _VK_LEFT if direction == -1 else _VK_RIGHT
    param = _key_param(vk)
    return bool(param and _owned(recipient, window)
                and _post(recipient, _WM_KEYUP, vk, param | 0xC0000000))


def _key(window: Window, vk: int, valid: Callable[[], bool], duration: float = 0) -> bool:
    delivery = Delivery.wrap(valid)
    if not delivery():
        return False
    hwnd = _recipient(window)
    if hwnd is None:
        return delivery.fail("按下前无法定位接收窗口")
    param = _key_param(vk)
    if param is None:
        return delivery.fail("按下前无法确定扫描码")
    if not delivery.post(hwnd, _WM_KEYDOWN, vk, param, "按键按下"):
        return False
    delivery.key_recipient = hwnd
    try:
        deadline = time.monotonic() + duration
        while (remaining := deadline - time.monotonic()) > 0:
            time.sleep(min(0.015, remaining))
            if not delivery("按住期间"):
                break
            if _recipient(window) != hwnd:
                delivery.fail("按住期间接收窗口变化")
                break
    finally:
        delivery.release(window, hwnd, _WM_KEYUP, vk, param | 0xC0000000)
    return delivery.released and not delivery.reason


def press(window: Window, vk: int, valid: Callable[[], bool]) -> bool:
    """只接受主键盘数字键，按下和释放使用同一扫描码。"""
    return 0x30 <= vk <= 0x39 and _key(window, vk, valid)


def jump(window: Window, valid: Callable[[], bool]) -> bool:
    """向绑定窗口投递一次空格按下与释放。"""
    return _key(window, 0x20, valid, 0.12)


def stride(window: Window, direction: str, valid: Callable[[], bool]) -> bool:
    """仅用 W 或 S 短步移动，复用按住期间的窗口检查及配对松键。"""
    return direction in ("W", "S") and _key(window, ord(direction), valid, 0.18)


def clear_target(window: Window, valid: Callable[[], bool]) -> bool:
    """只向绑定窗口发送一次取消锁定，避免追怪越界。"""
    return _key(window, 0x1B, valid, 0.07)


def camera(window: Window, direction: int, valid: Callable[[], bool], seconds: float = 0.21) -> bool:
    """用方向键短暂旋转镜头，-1 向左，1 向右。超出安全时长时直接拒绝投递。"""
    if direction not in (-1, 1) or not 0.07 <= seconds <= 0.35:
        return False
    vk = _VK_LEFT if direction == -1 else _VK_RIGHT
    return _key(window, vk, valid, seconds)


def turn(window: Window, x: int, y: int, dx: int, valid: Callable[[], bool]) -> bool:
    """在同一客户区内水平右键拖动，正值向右，负值向左。"""
    delivery = Delivery.wrap(valid)
    if not (2 <= abs(dx) <= min(480, window.width // 2)
            and 0 <= x < window.width and 0 <= x + dx < window.width
            and 0 <= y < window.height):
        return delivery.fail("拖动前坐标超出范围")
    if not delivery("拖动前"):
        return False
    hwnd = _recipient(window)
    if hwnd is None:
        return delivery.fail("拖动前无法定位接收窗口")
    start = _mouse_position(window, hwnd, x, y)
    if start is None or _mouse_position(window, hwnd, x + dx, y) != start + dx:
        return delivery.fail("拖动前起点或终点被遮挡")

    def still_valid(offset):
        stage = "拖动期间" if offset else "右键按下前"
        if not delivery(stage):
            return False
        if _recipient(window) != hwnd:
            return delivery.fail(stage + "接收窗口变化")
        if _mouse_position(window, hwnd, x + offset, y) != start + offset:
            return delivery.fail(stage + "坐标变化")
        return True

    began = time.monotonic()
    if not delivery.post(hwnd, _WM_MOUSEMOVE, 0, start, "移至拖动起点") or not still_valid(0):
        return False
    if not delivery.post(hwnd, _WM_RBUTTONDOWN, _MK_RBUTTON, start, "右键按下"):
        return False
    last = start
    try:
        steps = min(5, abs(dx))
        for step in range(1, steps + 1):
            # 按起始时间安排每步，防止校验开销和系统调度延迟逐次累积。
            delay = began + 0.055 * step / steps - time.monotonic()
            if delay > 0:
                time.sleep(delay)
            offset = round(dx * step / steps)
            if not still_valid(offset):
                break
            if time.monotonic() - began > 0.085:
                delivery.fail("拖动超时")
                break
            pos = start + offset
            if not delivery.post(hwnd, _WM_MOUSEMOVE, _MK_RBUTTON, pos, "右键拖动"):
                break
            last = pos
    finally:
        # 即使停止或原页面隐藏，释放仍发给按下时的句柄；绝不改投新页面。
        delivery.release(window, hwnd, _WM_RBUTTONUP, 0, last)
    return delivery.released and not delivery.reason
