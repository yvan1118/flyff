"""只用测试线程独有的不可见桌面验证窗口截图，不访问实际浏览器。"""

from concurrent.futures import ThreadPoolExecutor
import ctypes as ct
from ctypes import wintypes as wt
from dataclasses import replace
import os
import unittest
from unittest.mock import patch
import uuid

import numpy as np

import background_capture as capture
from win_game import Window


_bind = capture._bind
_user = ct.WinDLL("user32", use_last_error=True)
_kernel = ct.WinDLL("kernel32")
_thread_id = _bind(_kernel, "GetCurrentThreadId", wt.DWORD)
_get_desktop = _bind(_user, "GetThreadDesktop", wt.HDESK, wt.DWORD)
_new_desktop = _bind(_user, "CreateDesktopW", wt.HDESK, wt.LPCWSTR, wt.LPCWSTR,
                     wt.LPVOID, wt.DWORD, wt.DWORD, wt.LPVOID)
_use_desktop = _bind(_user, "SetThreadDesktop", wt.BOOL, wt.HDESK)
_close_desktop = _bind(_user, "CloseDesktop", wt.BOOL, wt.HDESK)
_create = _bind(_user, "CreateWindowExW", wt.HWND, wt.DWORD, wt.LPCWSTR, wt.LPCWSTR,
                wt.DWORD, ct.c_int, ct.c_int, ct.c_int, ct.c_int,
                wt.HWND, wt.HMENU, wt.HINSTANCE, wt.LPVOID)
_destroy = _bind(_user, "DestroyWindow", wt.BOOL, wt.HWND)
_above = _bind(_user, "GetWindow", wt.HWND, wt.HWND, wt.UINT)
_show = _bind(_user, "ShowWindow", wt.BOOL, wt.HWND, ct.c_int)
_fill = _bind(_user, "FillRect", ct.c_int, wt.HDC, wt.LPRECT, wt.HBRUSH)
_new_brush = _bind(capture._gdi, "CreateSolidBrush", wt.HBRUSH, wt.DWORD)


class BackgroundCaptureTest(unittest.TestCase):
    def test_isolated_windows(self):
        # 新桌面仅对这个线程可见，不切换交互用户所在的桌面。
        with ThreadPoolExecutor(max_workers=1) as executor:
            executor.submit(self._on_private_desktop).result()

    def _on_private_desktop(self):
        previous = _get_desktop(_thread_id())
        desktop = _new_desktop("FFlyTest" + uuid.uuid4().hex, None, None, 0, 0x0083, None)
        if not desktop:
            raise ct.WinError(ct.get_last_error())
        try:
            if not _use_desktop(desktop):
                raise ct.WinError(ct.get_last_error())
            self._test_overlap()
        finally:
            _use_desktop(previous)
            _close_desktop(desktop)

    def _test_overlap(self):
        windows = []

        def make_window(style):
            # 标准静态矩形控件用作带标题栏的顶层窗口，宽度故意取奇数。
            hwnd = _create(0x08000080, "STATIC", "测试", 0x80C00000 | style,
                           37, 43, 417, 251, None, None, None, None)
            if not hwnd:
                raise ct.WinError(ct.get_last_error())
            windows.append(hwnd)
            _show(hwnd, 4)
            rect, pos = wt.RECT(), wt.POINT()
            self.assertTrue(capture._client_rect(hwnd, ct.byref(rect)))
            self.assertTrue(capture._client_origin(hwnd, ct.byref(pos)))
            return Window(hwnd, os.getpid(), "测试", pos.x, pos.y, rect.right, rect.bottom)

        try:
            lower = make_window(6)  # 白色
            upper = make_window(5)  # 灰色
            self.assertEqual(_above(lower.hwnd, 3), upper.hwnd)
            self.assertEqual(replace(upper, hwnd=lower.hwnd), lower)
            white = capture.grab_client(lower)
            gray = capture.grab_client(upper)
            self.assertIsNotNone(white)
            self.assertIsNotNone(gray)
            self.assertEqual(white.shape, (lower.height, lower.width, 3))
            self.assertEqual(gray.shape, white.shape)
            self.assertTrue(white.flags.c_contiguous)
            self.assertTrue(np.all(white == 255))
            self.assertLess(gray.mean(), 245)
            self.assertGreater(gray.mean(), 10)
            self.assertTrue(np.all(gray == gray[0, 0]))
            self._test_crop(lower)
            self.assertIsNone(capture.grab_client(replace(lower, pid=lower.pid + 1)))
            self.assertIsNone(capture.grab_client(replace(lower, width=lower.width + 1)))
            self.assertIsNone(capture.grab_client(replace(lower, x=lower.x + 1)))
            with patch.object(capture, "_print_window", return_value=True):
                self.assertIsNone(capture.grab_client(lower))
            with patch.object(capture, "_print_window", return_value=False):
                self.assertIsNone(capture.grab_client(lower))
            # 截图过程中窗口被隐藏，应丢弃刚画好的图。
            draw = capture._print_window

            def hide_after_draw(hwnd, dc, flags):
                result = draw(hwnd, dc, 1)
                _show(hwnd, 0)
                return result

            with patch.object(capture, "_print_window", side_effect=hide_after_draw):
                self.assertIsNone(capture.grab_client(lower))
            self.assertIsNone(capture.grab_client(lower))
        finally:
            for hwnd in reversed(windows):
                _destroy(hwnd)

    def _test_crop(self, window):
        # 模拟仅支持整窗绘制的程序，验证排除标题栏及左右边界和 BGR 顺序。
        outer = wt.RECT()
        self.assertTrue(capture._window_rect(window.hwnd, ct.byref(outer)))
        left, top = window.x - outer.left, window.y - outer.top
        self.assertGreater(top, 0)
        client = wt.RECT(left, top, left + window.width, top + window.height)

        def full_only(hwnd, dc, flags):
            self.assertEqual(hwnd, window.hwnd)
            self.assertIn(flags, (2, 3))
            brush = _new_brush(0x2659CA)
            try:
                return _fill(dc, ct.byref(client), brush)
            finally:
                capture._delete(brush)

        with patch.object(capture, "_print_window", side_effect=full_only) as draw:
            result = capture.grab_client(window)
        self.assertEqual([call.args[2] for call in draw.call_args_list], [3, 2])
        self.assertIsNotNone(result)
        self.assertTrue(np.all(result == [0x26, 0x59, 0xCA]))


if __name__ == "__main__":
    unittest.main()
