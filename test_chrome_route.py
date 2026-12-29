"""用本进程的屏幕外控件复现游戏网页窗口叠放，只读取测试窗口消息。"""

from dataclasses import replace
import os
import unittest
from unittest.mock import patch

import background_input as bg
from input_check import _create, _destroy, _messages
from win_game import Window, _position


class ChromeRouteTests(unittest.TestCase):
    def setUp(self):
        # 顶层工具窗口不可激活，不枚举桌面或访问浏览器。
        self.top = _create(0x08000080, "Static", "", 0x90000000, -31000, -31000,
                           1920, 1032, None, None, None, None)
        self.assertTrue(self.top)
        self.addCleanup(_destroy, self.top)
        self.enterContext(patch.object(bg, "_RENDER_CLASS", "Static"))
        self.window = Window(self.top, os.getpid(), "", -31000, -31000, 1920, 1032,
                             view_origin=(0, 177))
        self.valid = lambda: True
        # 纵坐标高于网页自身的高度，用于发现误扣工具栏高度或混淆坐标系。
        self.point = (1390, 962)

    def child(self, bounds=(0, 177, 1920, 855), transparent=False, kind="Static"):
        style = 0x20 if transparent else 0
        handle = _create(style, kind, "", 0x50000000, *bounds, self.top, None, None, None)
        self.assertTrue(handle)
        self.raise_child(handle)
        return handle

    def raise_child(self, handle):
        # 仅改变测试父窗口内的子控件顺序，保持位置、尺寸和焦点不变。
        self.assertTrue(_position(handle, None, 0, 0, 0, 0, 0x0001 | 0x0002 | 0x0010))

    def transparent_pages(self):
        pages = [self.child(transparent=True), self.child(transparent=True),
                 self.child((0, 0, 1920, 855), transparent=True)]
        self.assertTrue(all(bg._visible(child) and bg._enabled(child) for child in pages))
        self.assertCountEqual(bg._renderers(self.window), pages)
        return pages

    def assert_rejected(self, window):
        self.assertIsNone(bg._recipient(window))
        self.assertFalse(bg.hover(window, *self.point, self.valid))
        self.assertFalse(bg.click(window, *self.point, 1, self.valid))
        self.assertFalse(bg.camera(window, 1, self.valid, 0.07))
        self.assertEqual(_messages(self.top), [])

    def assert_input(self, expected, top_offset):
        self.assertEqual(bg._recipient(self.window), expected)
        x, y = self.point
        position = x | ((y - top_offset) << 16)
        self.assertTrue(bg.hover(self.window, *self.point, self.valid))
        self.assertEqual(_messages(self.top), [(expected, 0x200, 0, position)])
        self.assertTrue(bg.click(self.window, *self.point, 2, self.valid))
        self.assertTrue(bg.camera(self.window, -1, self.valid, 0.07))
        key = 1 | ((bg._map_key(0x25, 0) & 0xff) << 16) | (1 << 24)
        # 读取父窗口及全部子窗口的队列，确保没有向另一层重复投递。
        self.assertEqual(_messages(self.top), [
            (expected, 0x200, 0, position), (expected, 0x201, 1, position),
            (expected, 0x202, 0, position), (expected, 0x203, 1, position),
            (expected, 0x202, 0, position),
            (expected, 0x100, 0x25, key), (expected, 0x101, 0x25, key | 0xC0000000),
        ])

    def test_three_transparent_pages_keep_full_parent_coordinates(self):
        self.transparent_pages()
        self.assert_input(self.top, 0)

    def test_top_opaque_page_receives_local_coordinates_once(self):
        self.child()
        current = self.child()
        self.child((0, 0, 1920, 855), transparent=True)
        self.assert_input(current, 177)

    def test_reported_911_viewport_uses_its_own_origin(self):
        self.window = replace(self.window, view_origin=(0, 121))
        active = self.child((0, 121, 1920, 911))
        # 报告图的咚咚菇中心和四次真实日志落点，网页只能各收到一对按下、松开。
        for x, y in ((1318, 479), (1279, 431), (1420, 464), (888, 328), (1423, 453)):
            self.assertTrue(bg.click(self.window, x, y, 1, self.valid))
            pos = x | ((y-121) << 16)
            self.assertEqual(_messages(self.top), [
                (active, 0x200, 0, pos), (active, 0x201, 1, pos), (active, 0x202, 0, pos)])

    def test_no_view_origin_rejects_ambiguous_pages(self):
        self.transparent_pages()
        self.assert_rejected(replace(self.window, view_origin=None))
        self.child()
        self.assert_rejected(replace(self.window, view_origin=None))

    def test_page_does_not_match_hud_bounds(self):
        self.transparent_pages()
        wrong_origin = replace(self.window, view_origin=(0, 237))
        self.assert_rejected(wrong_origin)
        self.child()
        self.assert_rejected(wrong_origin)

    def test_reject_wrong_top_page_even_with_matching_page_underneath(self):
        self.child()
        self.child((0, 0, 1920, 855))
        self.assert_rejected(self.window)

    def test_parent_route_does_not_click_browser_toolbar(self):
        self.transparent_pages()
        self.assertEqual(bg._recipient(self.window), self.top)
        self.assertFalse(bg.hover(self.window, 640, 176, self.valid))
        self.assertFalse(bg.click(self.window, 640, 176, 1, self.valid))
        self.assertEqual(_messages(self.top), [])

    def test_blocked_click_does_not_send_mouse_move(self):
        self.transparent_pages()
        self.child((1350, 925, 90, 80), kind="Button")
        self.assertFalse(bg.hover(self.window, *self.point, self.valid))
        self.assertFalse(bg.click(self.window, *self.point, 2, self.valid))
        self.assertEqual(_messages(self.top), [])

    def test_probes_on_different_windows_reject_click_and_camera(self):
        self.transparent_pages()
        # 左上角角色面板被盖住，小地图和场景中心仍在原窗口。
        self.child((0, 177, 220, 90))
        self.assert_rejected(self.window)

    def test_page_changes_between_clicks(self):
        other = self.child()
        current = self.child()
        with patch.object(bg.time, "sleep", side_effect=lambda _: self.raise_child(other)):
            self.assertFalse(bg.click(self.window, *self.point, 2, self.valid))
        self.assertEqual(bg._recipient(self.window), other)
        self.assertEqual([event[:2] for event in _messages(self.top)],
                         [(current, 0x200), (current, 0x201), (current, 0x202)])

    def test_camera_releases_original_window_after_switch(self):
        self.transparent_pages()
        with patch.object(bg.time, "sleep", side_effect=lambda _: self.child()):
            self.assertFalse(bg.camera(self.window, 1, self.valid, 0.07))
        self.assertEqual([event[:3] for event in _messages(self.top)],
                         [(self.top, 0x100, 0x27), (self.top, 0x101, 0x27)])

    def test_same_parent_with_changed_binding_drops_second_click(self):
        self.transparent_pages()
        # 透明网页切换时父句柄可能保持不变，仍需遵守调用方的绑定复核。
        checks = iter((True, True, False))
        self.assertFalse(bg.click(self.window, *self.point, 2, lambda: next(checks)))
        self.assertEqual([event[:2] for event in _messages(self.top)],
                         [(self.top, 0x200), (self.top, 0x201), (self.top, 0x202)])


if __name__ == "__main__":
    unittest.main()
