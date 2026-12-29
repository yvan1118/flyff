"""仅向本进程自建的屏幕外测试窗口投递，读取这些窗口自己的消息队列。"""

import ctypes as ct
from ctypes import wintypes as wt
from dataclasses import replace
import os
import unittest
from unittest.mock import Mock, patch

import background_input as bg
from input_check import _create, _destroy, _messages, _move
from win_game import Window


class BackgroundInputTests(unittest.TestCase):
    def setUp(self):
        # 工具窗口位于屏幕外且不能被激活。测试中的子窗口使用系统静态控件类。
        self.top = _create(0x08000080, "Static", "", 0x90000000, -31000, -31000,
                           800, 600, None, None, None, None)
        self.assertTrue(self.top)
        self.addCleanup(_destroy, self.top)
        self.window = Window(self.top, os.getpid(), "", -31000, -31000, 800, 600)
        self.valid = Mock(return_value=True)
        renderer = patch.object(bg, "_RENDER_CLASS", "Static")
        renderer.start()
        self.addCleanup(renderer.stop)

    def child(self, visible=True):
        style = 0x40000000 | (0x10000000 if visible else 0)
        child = _create(0, "Static", "", style, 25, 75, 700, 500, self.top, None, None, None)
        self.assertTrue(child)
        return child

    def test_double_click_translates_coordinates_only_once(self):
        child = self.child()
        with patch.object(bg, "_class_style", return_value=8):
            self.assertTrue(bg.click(self.window, 125, 275, 2, self.valid))
        pos = 100 | (200 << 16)
        self.assertEqual(_messages(self.top), [
            (child, 0x200, 0, pos), (child, 0x201, 1, pos), (child, 0x202, 0, pos),
            (child, 0x203, 1, pos), (child, 0x202, 0, pos),
        ])

    def test_single_click_spans_frames_and_releases_original_page(self):
        child = self.child()
        events = []

        def during_press(delay):
            self.assertTrue(.035 <= delay < .06)
            events.extend(_messages(self.top))
            self.assertEqual([row[1] for row in events], [0x200, 0x201])
            self.child()

        with patch.object(bg.time, "sleep", side_effect=during_press) as pause:
            self.assertTrue(bg.click(self.window, 125, 275, 1, self.valid))
        pause.assert_called_once()
        self.assertEqual(_messages(self.top), [(child, 0x202, 0, 100 | (200 << 16))])

    def test_interrupted_single_click_does_not_leave_button_down(self):
        child = self.child()
        with patch.object(bg.time, "sleep", side_effect=InterruptedError), self.assertRaises(InterruptedError):
            bg.click(self.window, 125, 275, 1, self.valid)
        self.assertEqual([(e[0], e[1]) for e in _messages(self.top)],
                         [(child, 0x200), (child, 0x201), (child, 0x202)])

    def test_top_level_without_renderer(self):
        with patch.object(bg, "_class_style", return_value=0):
            self.assertTrue(bg.click(self.window, 0, 0, 2, self.valid))
        self.assertEqual(_messages(self.top), [
            (self.top, 0x200, 0, 0), (self.top, 0x201, 1, 0), (self.top, 0x202, 0, 0),
            (self.top, 0x201, 1, 0), (self.top, 0x202, 0, 0),
        ])

    def test_number_key_includes_scan_and_release_flags(self):
        child = self.child()
        self.assertTrue(bg.press(self.window, 0x31, self.valid))
        param = 1 | (bg._map_key(0x31, 0) << 16)
        self.assertEqual(_messages(self.top), [
            (child, 0x100, 0x31, param), (child, 0x101, 0x31, param | 0xC0000000),
        ])

    def test_jump_only_sends_one_space_pair(self):
        child = self.child()
        self.assertFalse(bg.press(self.window, 0x20, self.valid))
        self.assertTrue(bg.jump(self.window, self.valid))
        param = 1 | (bg._map_key(0x20, 0) << 16)
        self.assertEqual(_messages(self.top), [
            (child, 0x100, 0x20, param), (child, 0x101, 0x20, param | 0xC0000000),
        ])

    def test_stride_only_holds_w_or_s_for_180_ms(self):
        child = self.child()
        for invalid in ("", "A", "D", "w", "WS", 0x57, None):
            self.assertFalse(bg.stride(self.window, invalid, self.valid))
        for direction in ("W", "S"):
            key = ord(direction)
            self.assertFalse(bg.press(self.window, key, self.valid))
            elapsed = 0.0

            def wait(delay):
                nonlocal elapsed
                self.assertGreater(delay, 0)
                self.assertLessEqual(delay, 0.02)
                elapsed += delay

            self.valid.reset_mock()
            with patch.object(bg.time, "monotonic", side_effect=lambda: elapsed), \
                    patch.object(bg.time, "sleep", side_effect=wait) as sleep:
                self.assertTrue(bg.stride(self.window, direction, self.valid))
            self.assertAlmostEqual(elapsed, 0.18)
            self.assertEqual(self.valid.call_count, sleep.call_count + 1)
            param = 1 | (bg._map_key(key, 0) << 16)
            self.assertEqual(_messages(self.top), [
                (child, 0x100, key, param), (child, 0x101, key, param | 0xC0000000),
            ])

    def test_stride_releases_original_renderer_on_page_change(self):
        child = self.child()
        with patch.object(bg.time, "sleep", side_effect=lambda _: self.child()):
            self.assertFalse(bg.stride(self.window, "W", self.valid))
        self.assertEqual([item[:3] for item in _messages(self.top)], [
            (child, 0x100, ord("W")), (child, 0x101, ord("W")),
        ])

    def test_camera_extended_keys_and_hold_intervals(self):
        child = self.child()
        for direction, key, seconds in [(-1, 0x25, 0.21), (1, 0x27, 0.21), (0, 0x20, 0.12)]:
            elapsed = 0.0

            def wait(delay):
                nonlocal elapsed
                self.assertGreater(delay, 0)
                self.assertLessEqual(delay, 0.02)
                elapsed += delay

            self.valid.reset_mock()
            with patch.object(bg.time, "monotonic", side_effect=lambda: elapsed), \
                    patch.object(bg.time, "sleep", side_effect=wait) as sleep:
                if direction:
                    self.assertTrue(bg.camera(self.window, direction, self.valid))
                else:
                    self.assertTrue(bg.jump(self.window, self.valid))
            self.assertAlmostEqual(elapsed, seconds)
            self.assertEqual(self.valid.call_count, sleep.call_count + 1)
            param = 1 | (bg._map_key(key, 0) << 16)
            if direction:
                param |= 1 << 24
            self.assertEqual(_messages(self.top), [
                (child, 0x100, key, param), (child, 0x101, key, param | 0xC0000000),
            ])

    def test_camera_cancel_and_jump_cancel_release_key(self):
        for action, key in [(lambda: bg.camera(self.window, 1, self.valid), 0x27),
                            (lambda: bg.jump(self.window, self.valid), 0x20)]:
            self.valid.side_effect = [True, False]
            self.assertFalse(action())
            self.assertEqual([item[1:3] for item in _messages(self.top)], [(0x100, key), (0x101, key)])

    def test_camera_rejects_invalid_and_changed_window(self):
        child = self.child()
        for direction in (0, 2, -2):
            self.assertFalse(bg.camera(self.window, direction, self.valid))
        self.assertFalse(bg.camera(replace(self.window, x=self.window.x + 2), 1, self.valid))
        self.assertEqual(_messages(self.top), [])
        with patch.object(bg.time, "sleep", side_effect=lambda _: self.child()):
            self.assertFalse(bg.camera(self.window, -1, self.valid))
        self.assertEqual([item[:3] for item in _messages(self.top)], [
            (child, 0x100, 0x25), (child, 0x101, 0x25),
        ])

    def test_drag_both_directions_stays_on_target(self):
        child = self.child()
        start = 200 | (100 << 16)
        for dx in (103, -113):
            self.assertTrue(bg.turn(self.window, 225, 175, dx, self.valid))
            events = _messages(self.top)
            self.assertEqual(events[:2], [(child, 0x200, 0, start), (child, 0x204, 2, start)])
            self.assertEqual(events[-1], (child, 0x205, 0, start + dx))
            moves = events[2:-1]
            self.assertGreaterEqual(len(moves), 2)
            self.assertTrue(all(event[:3] == (child, 0x200, 2) for event in moves))
            offsets = [event[3] - start for event in moves]
            self.assertEqual(offsets, sorted(set(offsets), reverse=dx < 0))
            self.assertEqual(offsets[-1], dx)

    def test_ineligible_actions_send_nothing(self):
        self.child()
        for x, y, dx in [(25, 80, -1), (125, 100, 0), (150, 100, 401), (105, 80, -81),
                         (700, 80, 25), (200, 74, 20), (800, 80, -100)]:
            self.assertFalse(bg.turn(self.window, x, y, dx, self.valid))
        invalid = replace(self.window, pid=0)
        self.assertFalse(bg.jump(invalid, self.valid))
        self.assertFalse(bg.turn(invalid, 220, 110, 40, self.valid))
        self.valid.return_value = False
        self.assertFalse(bg.turn(self.window, 220, 110, 40, self.valid))
        self.assertFalse(bg.jump(self.window, self.valid))
        self.assertEqual(_messages(self.top), [])

    def test_drag_cancellation_releases_at_last_position(self):
        self.valid.side_effect = [True, True, True, False]
        self.assertFalse(bg.turn(self.window, 200, 175, -90, self.valid))
        events = _messages(self.top)
        self.assertEqual([item[1] for item in events], [0x200, 0x204, 0x200, 0x205])
        self.assertEqual(events[-1], (self.top, 0x205, 0, events[-2][3]))

    def test_renderer_moves_during_drag(self):
        child = self.child()
        with patch.object(bg.time, "sleep", side_effect=lambda _: _move(child, 45, 75, 700, 500, 0)):
            self.assertFalse(bg.turn(self.window, 100, 100, 50, self.valid))
        pos = 75 | (25 << 16)
        self.assertEqual(_messages(self.top), [
            (child, 0x200, 0, pos), (child, 0x204, 2, pos), (child, 0x205, 0, pos),
        ])

    def test_drag_releases_original_renderer_on_tab_change(self):
        child = self.child()
        show = bg._bind("ShowWindow", wt.BOOL, wt.HWND, ct.c_int)

        def switch(_):
            show(child, 0)
            self.child()

        # 固定刚按下的时刻，让切页一定发生在第一次拖动前，避免系统调度跳过首次等待。
        with patch.object(bg.time, "monotonic", return_value=0), patch.object(bg.time, "sleep", side_effect=switch):
            self.assertFalse(bg.turn(self.window, 200, 175, 40, self.valid))
        events = _messages(self.top)
        self.assertEqual([item[1] for item in events], [0x200, 0x204, 0x205])
        self.assertTrue(all(item[0] == child for item in events))

    def test_drag_times_out_without_further_motion(self):
        delivery = bg.Delivery(lambda: "")
        with patch.object(bg.time, "monotonic", side_effect=[0, 0.09, 0.09]):
            self.assertFalse(bg.turn(self.window, 200, 175, 40, delivery))
        self.assertEqual([item[1] for item in _messages(self.top)], [0x200, 0x204, 0x205])
        self.assertEqual(delivery.reason, "拖动超时")
        self.assertTrue(delivery.released)
        self.assertFalse(delivery.fatal)

    def test_drag_release_failure_overrides_interruption(self):
        checks = iter(("", "", "组合键按下"))
        delivery = bg.Delivery(lambda: next(checks))
        with patch.object(bg, "_post", side_effect=[True, True, False]) as post:
            self.assertFalse(bg.turn(self.window, 200, 175, 40, delivery))
        self.assertEqual([item.args[1] for item in post.call_args_list], [0x200, 0x204, 0x205])
        self.assertIn("拖动期间，组合键按下", delivery.reason)
        self.assertIn("松开失败", delivery.reason)
        self.assertFalse(delivery.released)
        self.assertTrue(delivery.fatal)

    def test_drag_failed_before_down_never_sends_release(self):
        delivery = bg.Delivery(lambda: "")
        with patch.object(bg, "_post", side_effect=[True, False]) as post:
            self.assertFalse(bg.turn(self.window, 200, 175, 40, delivery))
        self.assertEqual([item.args[1] for item in post.call_args_list], [0x200, 0x204])
        self.assertIn("右键按下失败", delivery.reason)
        self.assertFalse(delivery.released)
        self.assertFalse(delivery.fatal)

    def test_changed_owner_cannot_receive_keyup(self):
        delivery = bg.Delivery(lambda: "")
        with patch.object(bg, "_recipient", return_value=self.top), \
                patch.object(bg, "_owned", return_value=False), patch.object(bg, "_post", return_value=True) as post:
            self.assertFalse(bg.camera(self.window, -1, delivery, 0.07))
        self.assertTrue(delivery.fatal)
        self.assertIn("原接收窗口已失效", delivery.reason)
        post.assert_called_once()

    def test_single_click_skips_hidden_child(self):
        self.child(visible=False)
        child = self.child()
        self.assertTrue(bg.click(self.window, 25, 75, 1, self.valid))
        self.assertEqual(_messages(self.top), [
            (child, 0x200, 0, 0), (child, 0x201, 1, 0), (child, 0x202, 0, 0),
        ])

    def test_keyboard_rejects_other_keys_and_stopped_state(self):
        for key in (0, 0x2F, 0x3A, 0x41, 0x70):
            self.assertFalse(bg.press(self.window, key, self.valid))
        self.valid.return_value = False
        self.assertFalse(bg.press(self.window, 0x39, self.valid))
        self.assertFalse(bg.click(self.window, 100, 100, 1, self.valid))
        self.assertEqual(_messages(self.top), [])

    def test_rejects_wrong_owner_stale_dimensions_and_outside_points(self):
        self.child()
        for invalid in (replace(self.window, pid=0), replace(self.window, width=801)):
            self.assertFalse(bg.click(invalid, 100, 100, 1, self.valid))
            self.assertFalse(bg.press(invalid, 0x31, self.valid))
        for x, y in [(-1, 0), (800, 100), (100, 600), (100, 74), (24, 80), (725, 275)]:
            self.assertFalse(bg.click(self.window, x, y, 1, self.valid))
        self.assertFalse(bg.click(self.window, 100, 100, 3, self.valid))
        self.assertEqual(_messages(self.top), [])

    def test_hidden_or_ambiguous_renderer_is_never_replaced_by_top(self):
        self.child(visible=False)
        self.assertFalse(bg.press(self.window, 0x32, self.valid))
        self.child()
        self.child()
        self.assertFalse(bg.press(self.window, 0x32, self.valid))
        self.assertFalse(bg.click(self.window, 100, 100, 1, self.valid))
        self.assertEqual(_messages(self.top), [])

    def test_cancellation_between_clicks_leaves_a_complete_pair(self):
        self.valid.side_effect = [True, True, False]
        self.assertFalse(bg.click(self.window, 200, 175, 2, self.valid))
        self.assertEqual([m[1] for m in _messages(self.top)], [0x200, 0x201, 0x202])

    def test_renderer_moves_between_clicks(self):
        child = self.child()
        with patch.object(bg.time, "sleep", side_effect=lambda _: _move(child, 45, 75, 700, 500, 0)):
            self.assertFalse(bg.click(self.window, 100, 100, 2, self.valid))
        self.assertEqual([m[1] for m in _messages(self.top)], [0x200, 0x201, 0x202])

    def test_failed_delivery_is_not_retried_elsewhere(self):
        child = self.child()
        with patch.object(bg, "_post", return_value=0) as post:
            self.assertFalse(bg.click(self.window, 100, 100, 1, self.valid))
            self.assertFalse(bg.press(self.window, 0x30, self.valid))
        self.assertEqual([call.args[0] for call in post.call_args_list], [child, child])
        self.assertEqual(_messages(self.top), [])


if __name__ == "__main__":
    unittest.main()
