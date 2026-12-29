"""使用本进程的屏幕外窗口验证输入消息，不向浏览器或其他程序投递。"""

import ctypes as ct
from ctypes import wintypes as wt
import os

import background_input as bg
from win_game import Window


_create = bg._bind("CreateWindowExW", wt.HWND, wt.DWORD, wt.LPCWSTR, wt.LPCWSTR,
                   wt.DWORD, ct.c_int, ct.c_int, ct.c_int, ct.c_int,
                   wt.HWND, wt.HMENU, wt.HINSTANCE, wt.LPVOID)
_destroy = bg._bind("DestroyWindow", wt.BOOL, wt.HWND)
_peek = bg._bind("PeekMessageW", wt.BOOL, ct.POINTER(wt.MSG), wt.HWND,
                 wt.UINT, wt.UINT, wt.UINT)
_move = bg._bind("MoveWindow", wt.BOOL, wt.HWND, ct.c_int, ct.c_int, ct.c_int, ct.c_int, wt.BOOL)


def _messages(hwnd):
    """只取指定测试窗口的鼠标与键盘消息，不处理或分派任何桌面事件。"""
    result = []
    item = wt.MSG()
    while _peek(ct.byref(item), hwnd, 0x100, 0x205, 1):
        if item.message in (0x100, 0x101, 0x200, 0x201, 0x202, 0x203, 0x204, 0x205):
            result.append((item.hWnd, item.message, item.wParam, item.lParam & 0xFFFFFFFF))
    return result


def check_single_click(action, shape):
    """核对后台消息的坐标和次数，防止单击被再次解释成双击。"""
    if not action.attack or not action.point or action.clicks != 1:
        return False
    height, width = shape[:2]
    hwnd = _create(0x08000080, "Static", "", 0x90000000, -30000, -30000,
                   width, height, None, None, None, None)
    if not hwnd:
        return False
    try:
        window = Window(hwnd, os.getpid(), "", -30000, -30000, width, height)
        if not bg.click(window, *action.point, action.clicks, lambda: bg._owned(hwnd, window)):
            return False
        pos = action.point[0] | (action.point[1] << 16)
        return _messages(hwnd) == [
            (hwnd, 0x200, 0, pos), (hwnd, 0x201, 1, pos), (hwnd, 0x202, 0, pos),
        ]
    finally:
        _destroy(hwnd)


def check_turn_interruption():
    """在本进程的隔离窗口模拟右转中断，验证松键和下一次独立转向。"""
    hwnd = _create(0x08000080, "Static", "", 0x90000000, -30000, -30000,
                   960, 640, None, None, None, None)
    if not hwnd:
        return False
    try:
        window = Window(hwnd, os.getpid(), "", -30000, -30000, 960, 640)
        checks = iter(("", "模拟组合键按下"))
        delivery = bg.Delivery(lambda: next(checks, "测试中断"))
        if bg.camera(window, 1, delivery) or not delivery.released or delivery.fatal:
            return False
        if not bg.camera(window, -1, lambda: bg._owned(hwnd, window), .07):
            return False
        return [(msg, key) for _, msg, key, _ in _messages(hwnd)] == [
            (0x100, 0x27), (0x101, 0x27), (0x100, 0x25), (0x101, 0x25),
        ]
    finally:
        _destroy(hwnd)


def check_food_click(image, key, point):
    """在隔离窗口核验低血量的组合栏投递，游戏画面只在内存中修改。"""
    import cv2
    from battle import Battle, Options
    from food_slot import combo_slot
    from game_session import Result, Session
    from hud import Hud
    from win_game import Binding

    if combo_slot(image, 1, key) != (point, True):
        return False
    view = image.copy()
    x, y = point
    # 把已有的数字栏图标复制到待测格，留出键名和边框；模拟浏览器顶部留白。
    view[y-7:y+15, x-15:x+15] = image[-51:-29, -632:-602]
    battle = Battle(Options(food_key=key))
    if battle.food_missing(view, 1) or battle._heal(.60, 1).has_input:
        return False
    action = battle._heal(.60, 1.1)
    if action.key != key:
        return False
    frame = cv2.copyMakeBorder(view, 90, 0, 0, 0, cv2.BORDER_CONSTANT)
    height, width = frame.shape[:2]
    hwnd = _create(0x08000080, "Static", "", 0x90000000, -30000, -30000,
                   width, height, None, None, None, None)
    if not hwnd:
        return False
    try:
        session = Session(Binding(hwnd, os.getpid(), 0, ""), True)
        hud = Hud((0, 90), 1, .60, ())
        window = Window(hwnd, os.getpid(), "", -30000, -30000, width, height, view_origin=hud.origin)
        session.latest_capture = Result(window, frame, hud=hud)
        if not session._click_food(window, window, action.key, lambda: bg._owned(hwnd, window)):
            return False
        pos = x | ((y + 90) << 16)
        return _messages(hwnd) == [
            (hwnd, 0x200, 0, pos), (hwnd, 0x201, 1, pos), (hwnd, 0x202, 0, pos),
        ]
    finally:
        _destroy(hwnd)
