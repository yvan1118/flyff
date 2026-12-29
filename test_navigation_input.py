"""模拟绑定窗口、前台裁剪和消息投递，测试过程不接触真实桌面。"""

import ctypes as ct
from dataclasses import replace
import threading
import time
import unittest
from unittest.mock import ANY, patch

import background_input as bg
from battle import Decision
from game_session import Result, Session, stale_attack
import win_game as game


class NavigationTests(unittest.TestCase):
    def setUp(self):
        self.binding = game.Binding(101, 102, 103, "同名游戏窗口")
        self.raw = game.Window(101, 102, self.binding.title, -8, -4, 1936, 996)
        self.cropped = replace(self.raw, x=0, y=0, width=1920, height=988)
        self.identify = self.enterContext(patch.object(game, "identify", return_value=self.binding))
        self.client = self.enterContext(patch.object(game, "client_window", return_value=self.raw))
        self.front = self.enterContext(patch.object(game, "_active_window", return_value=self.cropped))
        self.hotkey = self.enterContext(patch.object(game, "hotkey", return_value=False))
        self.modifiers = self.enterContext(patch.object(game, "modifiers_down", return_value=False))
        self.click = self.enterContext(patch.object(game, "click", return_value=True))
        self.press = self.enterContext(patch.object(game, "press", return_value=True))
        self.enterContext(patch.object(bg, "_map_key", return_value=1))
        self.recipient = self.enterContext(patch.object(bg, "_recipient", return_value=104))
        self.enterContext(patch.object(bg, "_owned", return_value=True))
        self.post = self.enterContext(patch.object(bg, "_post", return_value=True))
        self.log = []
        self.bg = Session(self.binding, True, log=self.log.append)
        self.fg = Session(self.binding, False)
        self.addCleanup(self.bg.close)
        self.addCleanup(self.fg.close)

    def finish(self, session):
        session._action.join(timeout=1)
        self.assertFalse(session._action.is_alive())
        return session.poll()

    def test_hover_waits_for_new_image_before_attack(self):
        point = (151, 172)
        attack = Decision("单击怪物", point=point, attack=True)
        pos = 151 | 172 << 16
        with patch("time.monotonic", return_value=self.raw.timestamp + 0.040) as clock, \
                patch.object(bg, "_mouse_position", return_value=pos):
            self.assertTrue(self.bg.hover(self.raw, point))
            self.assertFalse(self.bg.hover(self.raw, point))
            self.assertFalse(self.bg.send(self.raw, attack))
            self.bg._publish(Result(replace(self.raw, timestamp=clock.return_value)))
            self.assertIsNone(self.bg.poll())
            self.post.assert_called_once_with(104, bg._WM_MOUSEMOVE, 0, pos)
            clock.return_value += 0.13
            fresh = Result(replace(self.raw, timestamp=clock.return_value))
            self.bg._publish(fresh)
            self.assertIs(self.bg.poll(), fresh)
            self.assertTrue(self.bg.send(fresh.window, attack))
            self.assertEqual([m.args[1] for m in self.post.call_args_list], [512, 512, 513, 514])
        self.click.assert_not_called()
        self.press.assert_not_called()

    def test_hover_rejects_foreground_old_changed_or_stopped_window(self):
        point = (151, 172)
        with patch.object(bg, "hover", return_value=True) as hover:
            self.assertFalse(self.fg.hover(self.cropped, point))
            for frame in (replace(self.raw, hwnd=111), replace(self.raw, pid=111),
                          replace(self.raw, width=111), replace(self.raw, timestamp=self.raw.timestamp - 0.2)):
                self.assertFalse(self.bg.hover(frame, point))
            self.hotkey.side_effect = lambda key: key == 0x78
            self.assertFalse(self.bg.hover(self.raw, point))
            self.hotkey.side_effect = None
            self.modifiers.return_value = True
            with patch.object(game, "is_front", return_value=True):
                self.assertFalse(self.bg.hover(self.raw, point))
            self.modifiers.return_value = False
            self.bg.close()
            self.assertFalse(self.bg.hover(self.raw, point))
            hover.assert_not_called()
        self.click.assert_not_called()
        self.press.assert_not_called()
        self.post.assert_not_called()

    def test_hover_rechecks_age_and_only_records_success(self):
        point = (151, 172)
        with patch("time.monotonic", return_value=self.raw.timestamp + 0.170) as clock:
            def delayed_position(*args):
                clock.return_value += 0.020
                return 151 | 172 << 16

            with patch.object(bg, "_mouse_position", side_effect=delayed_position):
                self.assertFalse(self.bg.hover(self.raw, point))
            self.post.assert_not_called()
            fresh = replace(self.raw, timestamp=clock.return_value)
            with patch.object(bg, "_mouse_position", return_value=151 | 172 << 16):
                self.post.return_value = False
                self.assertFalse(self.bg.hover(fresh, point))
                self.post.return_value = True
                self.assertTrue(self.bg.hover(fresh, point))
            self.assertEqual([m.args[1] for m in self.post.call_args_list], [512, 512])

    def test_only_single_attack_can_click(self):
        attack = Decision("单击怪物", point=(151, 172), attack=True)
        with patch.object(bg, "click", return_value=True) as click:
            for decision in (replace(attack, attack=False), replace(attack, clicks=2),
                             replace(attack, clicks=0), replace(attack, stride="W"),
                             replace(attack, key="1"), replace(attack, point=None)):
                self.assertFalse(self.bg.send(self.raw, decision))
                self.assertFalse(self.fg.send(self.cropped, decision))
            self.assertTrue(self.bg.send(self.raw, attack))
            click.assert_called_once_with(self.raw, 151, 172, 1, ANY)
            self.assertTrue(self.fg.send(self.cropped, attack))
            self.click.assert_called_once_with(self.binding, self.cropped, 151, 172, count=1)
        self.press.assert_not_called()
        self.post.assert_not_called()

    def test_only_attack_uses_shorter_frame_limit(self):
        attack = Decision("单击怪物", point=(151, 172), attack=True)
        with patch("time.monotonic", return_value=self.raw.timestamp + 0.180) as clock, \
                patch.object(bg, "click", return_value=True) as click:
            self.assertTrue(stale_attack(self.raw))
            self.assertFalse(self.bg.send(self.raw, attack))
            self.assertFalse(self.fg.send(self.cropped, attack))
            recent = replace(self.raw, timestamp=self.raw.timestamp + 0.001)
            self.assertFalse(stale_attack(recent))
            self.assertTrue(self.bg.send(recent, attack))
            click.assert_called_once()
            self.click.assert_not_called()
            fresh = replace(self.raw, timestamp=clock.return_value + 0.13)
            clock.return_value = fresh.timestamp + 0.20
            self.assertTrue(stale_attack(fresh))
            self.assertTrue(self.bg.send(fresh, Decision("补血", key="1")))
            with patch.object(bg, "stride", return_value=True) as stride:
                self.assertTrue(self.bg.send(fresh, Decision("走动", stride="W")))
                self.assertIsNone(self.finish(self.bg))
                stride.assert_called_once_with(fresh, "W", ANY)

    def test_click_discards_frames_through_release_in_both_modes(self):
        attack = Decision("单击怪物", point=(151, 172), attack=True)
        with patch("time.monotonic") as clock, patch.object(bg, "click") as click:
            for session, window, deliver in [(self.bg, self.raw, click), (self.fg, self.cropped, self.click)]:
                with self.subTest(background=session.background):
                    clock.return_value = window.timestamp + 0.010
                    released = window.timestamp + 0.050

                    def while_clicking(*args, **kwargs):
                        # 模拟点击期间到达的截图。出队时按下和松开都已完成。
                        session._publish(Result(replace(window, timestamp=window.timestamp + 0.030)))
                        clock.return_value = released
                        return True

                    deliver.side_effect = while_clicking
                    self.assertTrue(session.send(window, attack))
                    self.assertIsNone(session.poll())
                    self.assertFalse(session.send(window, attack))
                    # 与释放同一时刻采集，但晚于点击入队，也要丢弃。
                    boundary = replace(window, timestamp=released)
                    session._publish(Result(boundary))
                    self.assertIsNone(session.poll())
                    self.assertFalse(session.send(boundary, Decision("禁止误走", stride="W")))
                    deliver.assert_called_once()
                    fresh = Result(replace(window, timestamp=released + 0.010))
                    clock.return_value = fresh.window.timestamp
                    session._publish(fresh)
                    self.assertIs(session.poll(), fresh)
                    self.assertTrue(session.send(fresh.window, Decision("补血", key="1")))

    def test_stride_uses_only_bound_window_even_in_foreground(self):
        for session, window, direction in [(self.bg, self.raw, "W"), (self.fg, self.cropped, "S")]:
            self.post.reset_mock()
            self.assertTrue(session.send(window, Decision("短步", stride=direction)))
            self.assertIsNone(self.finish(session))
            self.assertEqual([msg.args[:3] for msg in self.post.call_args_list],
                             [(104, 0x100, ord(direction)), (104, 0x101, ord(direction))])
        self.click.assert_not_called()
        self.press.assert_not_called()

    def test_invalid_stride_never_uses_other_input_routes(self):
        for decision in (Decision("无效方向", stride="A"), Decision("禁止普通按键移动", key="W"),
                         Decision("混合按键", stride="S", key="1"), Decision("混合动作", stride="W", jump=True)):
            self.assertFalse(self.fg.send(self.cropped, decision))
            self.assertFalse(self.bg.send(self.raw, decision))
        self.modifiers.return_value = True
        self.assertFalse(self.bg.send(self.raw, Decision("短步", stride="W")))
        self.click.assert_not_called()
        self.press.assert_not_called()
        self.post.assert_not_called()

    def test_stride_releases_on_interruption(self):
        for reason in ("组合键", "紧急停止", "窗口变化", "关闭"):
            with self.subTest(reason=reason):
                session = Session(self.binding, True)
                self.addCleanup(session.close)
                self.post.reset_mock()
                self.client.return_value = self.raw
                self.modifiers.return_value = self.hotkey.return_value = False

                def interrupt(hwnd, msg, key, param):
                    if msg == 0x100:
                        if reason == "组合键":
                            self.modifiers.return_value = True
                        elif reason == "紧急停止":
                            self.hotkey.return_value = True
                        elif reason == "窗口变化":
                            self.client.return_value = replace(self.raw, x=50)
                        else:
                            session.close()
                    return True

                self.post.side_effect = interrupt
                self.assertTrue(session.send(self.raw, Decision("短步", stride="S")))
                result = self.finish(session)
                if reason == "关闭":
                    self.assertIsNone(result)
                else:
                    self.assertIn("中断", result.reason)
                    self.assertEqual(result.lost, reason == "紧急停止")
                self.assertEqual([msg.args[:3] for msg in self.post.call_args_list],
                                 [(104, 0x100, ord("S")), (104, 0x101, ord("S"))])

    def test_expired_after_mouse_move_does_not_press(self):
        attack = Decision("单击怪物", point=(151, 172), attack=True)
        with patch("time.monotonic", return_value=self.raw.timestamp + 0.170) as clock, \
                patch.object(bg, "_mouse_position", return_value=151 | 172 << 16):
            def delayed_move(*args):
                clock.return_value = self.raw.timestamp + 0.190
                return True

            self.post.side_effect = delayed_move
            self.assertFalse(self.bg.send(self.raw, attack))
            self.post.assert_called_once_with(104, bg._WM_MOUSEMOVE, 0, 151 | 172 << 16)

    def test_expired_during_final_coordinate_check_does_not_press(self):
        attack = Decision("单击怪物", point=(151, 172), attack=True)
        pos = 151 | 172 << 16
        with patch("time.monotonic", return_value=self.raw.timestamp + 0.170) as clock:
            def position(*args):
                if self.post.called:
                    clock.return_value = self.raw.timestamp + 0.190
                return pos

            with patch.object(bg, "_mouse_position", side_effect=position):
                self.assertFalse(self.bg.send(self.raw, attack))
            self.post.assert_called_once_with(104, bg._WM_MOUSEMOVE, 0, pos)

    def test_drag_origin(self):
        decision = Decision("转向", drag=(333, 200, -60))
        with patch.object(bg, "turn", return_value=True) as turn:
            for drag in [(-2, 200, 60), (100, -1, 60), (50, 200, -53), (1899, 200, 22)]:
                self.assertFalse(self.fg.send(self.cropped, Decision("超出画面", drag=drag)))
            self.assertTrue(self.fg.send(self.cropped, decision))
            self.assertIsNone(self.finish(self.fg))
            turn.assert_called_once_with(self.raw, 341, 204, -60, ANY)
            self.front.reset_mock()
            self.assertTrue(self.bg.send(self.raw, decision))
            self.assertIsNone(self.finish(self.bg))
            turn.assert_called_with(self.raw, 333, 200, -60, ANY)
            self.front.assert_not_called()
        self.click.assert_not_called()
        self.press.assert_not_called()

    def test_no_interleaving_or_reuse_of_earlier_frames(self):
        pressing, release = threading.Event(), threading.Event()
        self.addCleanup(release.set)

        def hold(window, direction, valid, seconds):
            pressing.set()
            return release.wait(1) and valid()

        with patch.object(bg, "camera", side_effect=hold) as camera:
            self.assertTrue(self.bg.send(self.raw, Decision("左转", camera=-1)))
            self.assertTrue(pressing.wait(1))
            camera.assert_called_once_with(self.raw, -1, ANY, 0.21)
            self.assertFalse(self.bg.hover(self.raw, (151, 172)))
            old = Result(replace(self.raw, timestamp=time.monotonic()))
            self.bg._publish(old)
            self.assertIsNone(self.bg.poll())
            self.assertFalse(self.bg.send(self.raw, Decision("禁止插入按键", key="1")))
            release.set()
            self.assertIsNone(self.finish(self.bg))
        # 即使截图工作线程在松键后才投递，也必须按截图的采样时刻过滤。
        self.bg._publish(old)
        self.assertIsNone(self.bg.poll())
        self.assertFalse(self.bg.send(old.window, Decision("禁止复用旧帧", key="1")))
        # Windows 时钟在相邻两次读取时可能给出相同时间，模拟下个截图周期。
        fresh = Result(replace(self.raw, timestamp=self.bg._action_end + 0.13))
        self.bg._publish(fresh)
        with patch("time.monotonic", return_value=fresh.window.timestamp):
            self.assertIs(self.bg.poll(), fresh)
        self.post.assert_not_called()

    def test_camera_duration_limits_and_release(self):
        for seconds in (0.07, 0.18, 0.35):
            with self.subTest(seconds=seconds):
                elapsed = 0.0

                def wait(delay):
                    nonlocal elapsed
                    self.assertGreater(delay, 0)
                    self.assertLessEqual(delay, 0.02)
                    elapsed += delay

                self.post.reset_mock()
                with patch.object(bg.time, "monotonic", side_effect=lambda: elapsed), \
                        patch.object(bg.time, "sleep", side_effect=wait):
                    self.assertTrue(bg.camera(self.raw, -1, lambda: True, seconds))
                self.assertAlmostEqual(elapsed, seconds)
                self.assertEqual([msg.args[:3] for msg in self.post.call_args_list],
                                 [(104, 0x100, 0x25), (104, 0x101, 0x25)])

    def test_reject_invalid_duration_without_keydown(self):
        for seconds in (-1, 0, 0.069, 0.351, float("nan"), float("inf")):
            self.assertFalse(bg.camera(self.raw, 1, lambda: True, seconds))
        self.post.assert_not_called()

    def test_short_turn_in_foreground_uses_directed_messages(self):
        with patch.object(bg, "camera", return_value=True) as camera:
            self.assertTrue(self.fg.send(self.cropped, Decision("微调镜头", camera=-1, camera_seconds=0.07)))
            self.assertIsNone(self.finish(self.fg))
            camera.assert_called_once_with(self.raw, -1, ANY, 0.07)
        self.press.assert_not_called()

    def test_close_releases_arrow_on_same_window(self):
        pressed = threading.Event()

        def post(hwnd, msg, key, param):
            if msg == 0x100:
                pressed.set()
            return True

        self.post.side_effect = post
        self.assertTrue(self.bg.send(self.raw, Decision("右转", camera=1, camera_seconds=0.35)))
        self.assertTrue(pressed.wait(1))
        self.bg.close()
        self.assertEqual([msg.args[:3] for msg in self.post.call_args_list],
                         [(104, 0x100, 0x27), (104, 0x101, 0x27)])
        self.assertIsNone(self.bg.poll())
        self.assertFalse(self.bg.send(self.raw, Decision("跳跃", jump=True)))

    def test_jump_losing_focus_releases_space_and_suspends(self):
        def lose_focus(hwnd, msg, key, param):
            self.front.return_value = None
            return True

        self.post.side_effect = lose_focus
        self.assertTrue(self.fg.send(self.cropped, Decision("跳跃", jump=True)))
        result = self.finish(self.fg)
        self.assertTrue(result.reason)
        self.assertFalse(result.lost)
        self.assertEqual([msg.args[:3] for msg in self.post.call_args_list],
                         [(104, 0x100, 0x20), (104, 0x101, 0x20)])
        self.assertFalse(self.fg.send(self.cropped, Decision("禁止再次跳跃", jump=True)))
        self.click.assert_not_called()
        self.press.assert_not_called()

    def test_cancel_target_uses_bound_window_only(self):
        self.front.return_value = None
        self.assertTrue(self.bg.send(self.raw, Decision("中止追击", cancel_target=True)))
        self.assertIsNone(self.finish(self.bg))
        self.assertEqual([msg.args[:3] for msg in self.post.call_args_list],
                         [(104, 0x100, 0x1B), (104, 0x101, 0x1B)])
        self.click.assert_not_called()
        self.press.assert_not_called()

    def test_failed_keydown_drops_old_frames_and_allows_only_a_new_decision(self):
        self.post.return_value = False
        self.assertTrue(self.bg.send(self.raw, Decision("左转", camera=-1)))
        self.bg._publish(Result(self.raw))
        result = self.finish(self.bg)
        self.assertFalse(result.lost)
        self.assertIn("按键按下失败", self.log[-1])
        self.assertIsNone(self.bg.poll())
        self.assertFalse(self.bg.send(self.raw, Decision("禁止旧帧重试", camera=1)))
        self.post.assert_called_once()
        fresh = Result(replace(self.raw, timestamp=self.bg._action_end + 0.13))
        self.bg._publish(fresh)
        self.assertIs(self.bg.poll(), fresh)
        self.post.return_value = True
        self.assertTrue(self.bg.send(fresh.window, Decision("新帧选择右转", camera=1, camera_seconds=0.07)))
        self.assertIsNone(self.finish(self.bg))
        self.assertEqual([m.args[1:3] for m in self.post.call_args_list],
                         [(0x100, 0x25), (0x100, 0x27), (0x101, 0x27)])

    def test_recipient_change_releases_original_then_resumes_from_fresh_frame(self):
        self.recipient.side_effect = [104, 105]
        self.assertTrue(self.bg.send(self.raw, Decision("右转", camera=1)))
        result = self.finish(self.bg)
        self.assertFalse(result.lost)
        self.assertIn("按住期间接收窗口变化", self.log[-1])
        self.assertIn("松开消息已入队", self.log[-1])
        self.assertEqual([m.args[:3] for m in self.post.call_args_list],
                         [(104, 0x100, 0x27), (104, 0x101, 0x27)])
        self.recipient.side_effect = None
        self.recipient.return_value = 105
        fresh = Result(replace(self.raw, timestamp=self.bg._action_end + 0.13))
        self.bg._publish(fresh)
        self.assertIs(self.bg.poll(), fresh)
        self.assertEqual(self.post.call_count, 2)
        self.assertTrue(self.bg.send(fresh.window, Decision("新帧需补血", key="1")))
        self.assertEqual([m.args[:3] for m in self.post.call_args_list[2:]],
                         [(105, 0x100, 0x31), (105, 0x101, 0x31)])

    def test_modifier_may_clear_before_failure_is_reported(self):
        self.modifiers.side_effect = [False, False, True, False]
        self.assertTrue(self.bg.send(self.raw, Decision("转向", camera=1)))
        self.assertFalse(self.finish(self.bg).lost)
        self.assertIn("按住期间，组合键按下", self.log[-1])
        self.assertIn("松开消息已入队", self.log[-1])

    def test_precondition_lost_before_worker_presses_nothing(self):
        self.modifiers.side_effect = [False, True, False]
        self.assertTrue(self.bg.send(self.raw, Decision("跳跃", jump=True)))
        self.assertFalse(self.finish(self.bg).lost)
        self.assertIn("按下前，组合键按下", self.log[-1])
        self.post.assert_not_called()

    def test_three_consecutive_failures_stop_without_automatic_replay(self):
        self.recipient.return_value = None
        self.post.return_value = False
        for attempt in range(1, 4):
            fresh = replace(self.raw, timestamp=max(time.monotonic(), self.bg._action_end + 0.001))
            self.assertTrue(self.bg.send(fresh, Decision("转向", camera=1)))
            result = self.finish(self.bg)
            self.assertEqual(result.lost, attempt == 3)
            self.assertIn(f"连续 {attempt} 次", self.log[-1])
            self.recipient.return_value = 104
        self.assertEqual(self.post.call_count, 2)
        self.assertTrue(self.bg.cancelled.is_set())

    def test_successful_navigation_resets_failure_count(self):
        for sent in (False, False, True, False):
            self.post.return_value = sent
            fresh = replace(self.raw, timestamp=max(time.monotonic(), self.bg._action_end + 0.001))
            self.assertTrue(self.bg.send(fresh, Decision("微调", camera=1, camera_seconds=0.07)))
            result = self.finish(self.bg)
            if sent:
                self.assertIsNone(result)
            else:
                self.assertFalse(result.lost)
        self.assertIn("连续 1 次", self.log[-1])

    def test_permission_denied_never_retries(self):
        def denied(*args):
            ct.set_last_error(5)
            return False

        self.post.side_effect = denied
        self.assertTrue(self.bg.send(self.raw, Decision("转向", camera=1)))
        result = self.finish(self.bg)
        self.assertTrue(result.lost)
        self.assertIn("系统拒绝访问", self.log[-1])
        self.assertIn("错误码 5", self.log[-1])
        self.post.assert_called_once()

    def test_keyup_failure_not_hidden_by_recipient_change(self):
        self.recipient.side_effect = [104, 105]
        self.post.side_effect = [True, False]
        self.assertTrue(self.bg.send(self.raw, Decision("右转", camera=1)))
        self.assertTrue(self.finish(self.bg).lost)
        self.assertIn("接收窗口变化", self.log[-1])
        self.assertIn("松开失败", self.log[-1])
        self.assertTrue(self.bg.cancelled.is_set())

    def test_missing_bound_window_still_stops(self):
        self.recipient.return_value = None
        self.identify.return_value = None
        self.assertTrue(self.bg.send(self.raw, Decision("转向", camera=1)))
        result = self.finish(self.bg)
        self.assertTrue(result.lost)
        self.assertIn("重新绑定", result.reason)
        self.post.assert_not_called()

    def test_unknown_keyup_result_stops_with_stage_in_log(self):
        self.post.side_effect = [True, OSError("模拟异常")]
        self.assertTrue(self.bg.send(self.raw, Decision("转向", camera=1, camera_seconds=0.07)))
        result = self.finish(self.bg)
        self.assertTrue(result.lost)
        self.assertIn("松开异常", self.log[-1])
        self.assertIn("OSError", self.log[-1])
        self.assertEqual(self.post.call_count, 2)

    def test_delivery_exception_becomes_a_result(self):
        with patch.object(bg, "turn", side_effect=OSError("模拟投递异常")):
            self.assertTrue(self.fg.send(self.cropped, Decision("转向", drag=(123, 456, 77))))
            result = self.finish(self.fg)
        self.assertIn("OSError", result.reason)
        self.assertTrue(result.lost)

    def test_reject_changed_binding_old_frame_and_stop_key(self):
        decision = Decision("右转", camera=1)
        for window in (replace(self.raw, hwnd=111), replace(self.raw, pid=111),
                       replace(self.raw, timestamp=time.monotonic() - 1)):
            self.assertFalse(self.bg.send(window, decision))
        self.hotkey.side_effect = lambda vk: vk == 0x78
        self.assertFalse(self.bg.send(self.raw, decision))
        self.assertFalse(self.fg.send(self.cropped, decision))
        self.post.assert_not_called()


if __name__ == "__main__":
    unittest.main()
