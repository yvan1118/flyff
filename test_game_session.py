"""用三个同名测试窗口验证绑定和输入隔离，不接触用户的浏览器。"""

from contextlib import ExitStack
from dataclasses import replace
import json
import os
from pathlib import Path
import time
import tkinter as tk
import unittest
from unittest.mock import Mock, patch

import numpy as np
import cv2

from assistant_app import Assistant, F7, F8, F9, RADII, preferences
from battle import Battle, Decision, Options
from game_session import FROZEN_REASON, Motion, Result, Session
from hud import Hud, read_hud
import win_game as game
from input_check import _create, _destroy, _messages, _move
from test_minimap import _scene


class BackgroundSceneTests(unittest.TestCase):
    """模拟浏览器停止绘制、重复回调和恢复，不接触桌面窗口。"""

    def setUp(self):
        self.vision = Mock()
        self.vision.observe.return_value = ((), 30)
        self.binding = game.Binding(7, 99, 13, "模拟")
        self.session = Session(self.binding, True, vision=self.vision)
        self.addCleanup(self.session.close)
        self.hud = Hud((0, 100), 1, 1, ())
        self.read = self.enterContext(patch("game_session.read_hud", return_value=self.hud))
        self.frame = np.zeros((600, 800, 3), np.uint8)
        self.window = game.Window(7, 99, self.binding.title, 0, 0, 800, 600, timestamp=10.)

    def observe(self, seconds):
        return self.session._observe(Result(replace(self.window, timestamp=10 + seconds), self.frame.copy()))

    def test_duplicate_callbacks_do_not_age_tracks_or_refresh_capture(self):
        first = self.observe(0)
        sample = self.session.latest_capture
        self.assertIsNotNone(first.hud)
        self.frame[:100] = 255
        self.frame[302:318, 675:765] = 255
        for seconds in (.08, .8, 1.7):
            self.assertIsNone(self.observe(seconds))
            self.assertIs(self.session.latest_capture, sample)
        self.vision.observe.assert_called_once()
        self.assertEqual(sample.window.timestamp, 10)
        self.frame[134:142, 380:420] = 80
        self.assertIsNotNone(self.observe(1.75).hud)
        self.assertEqual(self.vision.observe.call_count, 2)
        self.assertIsNone(self.observe(1.7))

    def test_frozen_stream_observes_without_reopening_and_resets_tracks_once(self):
        self.observe(0)
        source = self.session.source
        source.stream, source.log = Mock(), Mock()
        source.failures = 2
        for seconds in (2., 4., 8., 28.):
            self.session.request_refresh()
            waiting = self.observe(seconds)
            self.assertEqual(waiting.reason, FROZEN_REASON)
            self.assertIsNone(waiting.image)
            self.assertFalse(waiting.lost)
            self.assertEqual(self.session.latest_capture.reason, FROZEN_REASON)
            self.assertFalse(self.session._can_begin(self.window, False))
        source.stream.close.assert_not_called()
        source.log.assert_not_called()
        self.assertEqual(source.failures, 2)
        self.vision.observe.assert_called_once()
        self.vision.reset.assert_called_once()
        # 偶然换了一张静止图仍不能恢复。连续收到两帧场景更新才能继续。
        self.frame[350:390] = 40
        self.assertEqual(self.observe(29.).reason, FROZEN_REASON)
        self.assertEqual(self.observe(29.2).reason, FROZEN_REASON)
        self.frame[350:390] = 50
        self.assertEqual(self.observe(30.).reason, FROZEN_REASON)
        self.frame[350:390] = 60
        resumed = self.observe(30.1)
        self.assertIsNotNone(resumed.hud)
        self.assertEqual(resumed.window.timestamp, self.session.latest_capture.window.timestamp)
        self.assertEqual(self.vision.observe.call_count, 2)
        self.vision.reset.assert_called_once()
        source.log.assert_called_once()
        self.assertEqual(source.failures, 0)
        self.assertTrue(self.session._can_begin(resumed.window, False))

    def test_real_gap_discards_first_frame_and_stale_target(self):
        self.observe(0)
        self.frame[275:281] = 100
        self.assertEqual(self.observe(2.5).reason, FROZEN_REASON)
        self.assertFalse(self.session.send(self.window, Decision("跳跃", jump=True)))
        self.assertFalse(self.session.hover(self.window, (120, 240)))
        self.assertIsNone(self.session.latest_capture.window)
        self.frame[275:281] = 60
        self.assertIsNotNone(self.observe(2.6).hud)
        self.assertEqual(self.vision.observe.call_count, 2)
        self.vision.reset.assert_called_once()

    def test_fallback_and_main_capture_are_not_two_live_frames(self):
        self.session.source.stream = Mock()
        self.observe(0)
        self.session.source.stream = None
        self.frame[320:342] = 10
        self.assertEqual(self.observe(2.).reason, FROZEN_REASON)
        self.session.source.stream = Mock()
        self.frame[320:342] = 0
        self.assertEqual(self.observe(2.4).reason, FROZEN_REASON)
        self.assertEqual(self.observe(2.5).reason, FROZEN_REASON)
        self.vision.observe.assert_called_once()
        self.frame[320:342] = 60
        self.assertIsNotNone(self.observe(2.6).hud)

    def test_no_callback_and_repeated_callback_have_distinct_reasons(self):
        self.observe(0)
        self.assertIsNone(self.observe(1.7))
        self.session.updated = 10
        with patch("game_session.time.monotonic", return_value=11.9):
            self.assertEqual(self.session.poll().reason, FROZEN_REASON)
        with patch("game_session.time.monotonic", return_value=14.):
            self.assertIn("重连", self.session.poll().reason)

    def test_foreground_is_not_filtered(self):
        self.session.background = False
        self.assertIsNotNone(self.observe(0).hud)
        self.assertIsNotNone(self.observe(3.).hud)
        self.assertEqual(self.vision.observe.call_count, 2)


class BindingTests(unittest.TestCase):
    def setUp(self):
        self.stack = ExitStack()
        self.addCleanup(self.stack.close)
        self.handles = []
        for i in range(3):
            hwnd = _create(0x08000080, "STATIC", "大刀 - 飞飞无限宇宙 - Google Chrome",
                           0x90000000, -30000, -30000, 800, 600, None, None, None, None)
            self.assertTrue(hwnd)
            self.stack.callback(_destroy, hwnd)
            self.handles.append(hwnd)
        self.keys = set()
        self.front = self.handles[0]

        def classify(hwnd, text, size):
            if hwnd not in self.handles:
                return 0
            text.value = "Chrome_WidgetWin_1"
            return len(text.value)

        def enumerate_own(callback, data):
            for hwnd in self.handles:
                callback(hwnd, data)
            return True

        # 只把本进程的三个临时窗口交给枚举逻辑，底层投递仍走真实系统消息队列。
        for attr, value in {
            "_window_class": classify,
            "_is_chrome": lambda pid: pid == os.getpid(),
            "_foreground": lambda: self.front,
            "_enumerate": enumerate_own,
            "hotkey": lambda key: key in self.keys,
            "acquire_instance": lambda: True,
        }.items():
            self.stack.enter_context(patch.object(game, attr, value))
        self.bindings = [game.identify(hwnd) for hwnd in self.handles]
        self.target = self.bindings[1]
        self.session = Session(self.target, True)
        self.stack.callback(self.session.close)
        self.window = game.client_window(self.target)

    def test_lingering_turn_sends_only_one_release_to_original_background_window(self):
        hud = Hud((0, 100), 1, 1, ())
        raw = replace(self.window, view_origin=hud.origin)
        start = raw.timestamp
        self.session._turn_watch = raw, raw.hwnd, 1, start, None
        picture = np.zeros((600, 800, 3), np.uint8)
        with patch("game_session.heading", side_effect=[(1, 0), (.98, -.2), (.5, -.866)]):
            for offset, retry in ((.12, False), (.31, False), (.43, True)):
                window = replace(self.window, timestamp=start + offset)
                self.session._publish(Result(window, picture, hud=hud))
                self.assertEqual(bool(self.session.poll().reason), retry)
        self.assertIsNone(self.session._turn_watch)
        self.assertEqual([m[:3] for m in _messages(raw.hwnd)], [(raw.hwnd, 0x101, 0x27)])
        self.assertFalse(_messages(self.front))

    def test_stable_turn_or_changed_game_route_does_not_send_keys(self):
        raw = replace(self.window, view_origin=(0, 100))
        picture = np.zeros((600, 800, 3), np.uint8)
        for receiver, direction, origin in [(raw.hwnd, (1, 0), (0, 100)),
                                            (self.front, (0, 1), (0, 100)),
                                            (raw.hwnd, (0, 1), (0, 157))]:
            self.session._turn_watch = raw, receiver, 1, raw.timestamp - .45, (1, 0)
            with patch("game_session.heading", return_value=direction):
                self.assertFalse(self.session._check_turn(Result(raw, picture, hud=Hud(origin, 1, 1, ()))))
            self.assertFalse(_messages(raw.hwnd))
            self.assertFalse(_messages(self.front))

    def test_three_same_title_and_switch_focus(self):
        self.assertEqual(len(set(item.label for item in game.list_games())), 3)
        self.assertEqual(self.target.label, f"大刀   ·   窗口 {self.target.hwnd:06X}")
        with patch.object(game, "_send_input", side_effect=AssertionError("不允许全局输入")):
            hit = Decision("单击攻击", point=(215, 314), attack=True)
            self.assertFalse(self.session.send(self.window, Decision("禁止点地", point=(215, 314))))
            self.assertFalse(self.session.send(self.window, replace(hit, clicks=2)))
            self.assertTrue(self.session.send(self.window, hit))
            self.front = self.handles[2]
            food = Decision("测试", key="1")
            self.assertFalse(self.session.send(self.window, food))
            fresh = replace(self.window, timestamp=self.session._action_end + 0.13)
            with patch("time.monotonic", return_value=fresh.timestamp):
                self.assertTrue(self.session.send(fresh, food))
        self.assertEqual(_messages(self.handles[0]), [])
        self.assertEqual(_messages(self.handles[2]), [])
        events = _messages(self.target.hwnd)
        self.assertEqual([event[1] for event in events], [512, 513, 514, 256, 257])
        self.assertEqual(events[0][3], 215 | 314 << 16)
        self.assertEqual(events[-1][2], ord("1"))

    def test_cannot_follow_other_game_or_old_frame(self):
        decision = Decision("测试", key="2")
        for other in (game.client_window(self.bindings[0]), replace(self.window, pid=0),
                      replace(self.window, timestamp=time.monotonic() - 2)):
            self.assertFalse(self.session.send(other, decision))
        for key in (0x11, F9):
            self.keys.add(key)
            self.assertFalse(self.session.send(self.window, decision))
            self.keys.clear()
        self.session.close()
        self.assertFalse(self.session.send(self.window, decision))
        self.assertIsNone(self.session.poll())
        for hwnd in self.handles:
            self.assertEqual(_messages(hwnd), [])

    def test_single_attack_with_modifiers_in_another_window(self):
        self.keys.add(0x11)
        hit = Decision("单击攻击", point=(215, 314), attack=True)
        self.assertTrue(self.session.send(self.window, hit))
        self.assertEqual([m[1] for m in _messages(self.target.hwnd)], [512, 513, 514])
        self.assertFalse(_messages(self.front))
        # 这里用新帧，只验证组合键和急停对实际投递的拦截。
        fresh = replace(self.window, timestamp=self.session._action_end + 0.13)
        with patch("time.monotonic", return_value=fresh.timestamp):
            self.assertFalse(self.session.send(fresh, Decision("补血", key="1")))
            self.front = self.target.hwnd
            self.assertFalse(self.session.send(fresh, hit))
            self.front = self.handles[2]
            self.keys.add(F9)
            self.assertFalse(self.session.send(fresh, hit))
        self.assertFalse(_messages(self.target.hwnd))

    def test_patrol_never_clicks_ground(self):
        """连续观察四个空旷视角，只准转向或短步，消息仅送达绑定窗口。"""
        self.assertTrue(_move(self.target.hwnd, -30000, -30000, 1280, 810, False))
        battle = Battle(Options(radius=8))
        hud = Hud((0, 90), 1, 1, ())
        terrain = _scene()

        def show(t, color):
            frame = np.full((810, 1280, 3), color, np.uint8)
            frame[90:330, -300:] = terrain
            return battle.decide(frame, hud, t)

        dirt, grass = (60, 115, 145), (73, 182, 120)
        self.assertFalse(show(0, dirt).has_input)
        for i, color in enumerate((dirt, grass, dirt), 1):
            self.assertEqual(show(i, color).camera, 1)
        with patch("patrol.heading", return_value=(0, -1)):
            decision = show(4, grass)
        self.assertIsNone(decision.point)
        self.assertTrue(decision.camera in (-1, 1) or decision.stride in ("W", "S"))
        key = ord(decision.stride) if decision.stride else (0x25 if decision.camera == -1 else 0x27)
        self.front = self.handles[2]
        with patch.object(game, "_send_input", side_effect=AssertionError("不允许全局输入")):
            self.assertTrue(self.session.send(game.client_window(self.target), decision))
            # 测试窗口与动作线程属于同一进程，读取窗口标题时需要主线程处理同步消息。
            events = []
            deadline = time.monotonic() + 1
            while self.session._action.is_alive() and time.monotonic() < deadline:
                events.extend(_messages(self.target.hwnd))
                self.session._action.join(timeout=0.003)
            self.assertFalse(self.session._action.is_alive())
            self.assertIsNone(self.session.poll())
        events.extend(_messages(self.target.hwnd))
        self.assertEqual([m[1:3] for m in events], [(0x100, key), (0x101, key)])
        self.assertFalse(_messages(self.handles[0]))
        self.assertFalse(_messages(self.handles[2]))

    def test_switch_to_different_game_in_foreground_mode(self):
        foreground = Session(self.target, False)
        with patch.object(game, "_grab", side_effect=AssertionError("不应读另一个窗口")):
            self.assertIsNone(foreground._capture(None).image)
            self.assertFalse(foreground.send(self.window, Decision("测试", key="2")))
        self.assertEqual(_messages(self.front), [])
        foreground.close()

    def test_close_and_minimize(self):
        source = Mock()
        source.read.return_value = np.zeros((600, 800, 3), np.uint8)
        result = self.session._capture(source)
        self.assertEqual(result.window.hwnd, self.target.hwnd)
        source.read.assert_called_once_with(self.window)
        with patch.object(game, "_minimized", return_value=True):
            stopped = self.session._capture(source)
            self.assertIsNone(stopped.image)
            self.assertFalse(stopped.lost)
        with patch.object(game, "identify", return_value=None):
            self.assertTrue(self.session._capture(source).lost)
        source.read.assert_called_once()

    def test_latest_only_and_frozen_guard(self):
        image = np.zeros((600, 800, 3), np.uint8)
        motion = Motion()
        self.assertTrue(motion.changed(image, (0, 100), 0))
        image[:100] = 255
        self.assertFalse(motion.changed(image, (0, 100), 3))
        self.assertEqual(motion.last_change, 0)
        image[136:145, 400:510] = 255
        self.assertTrue(motion.changed(image, (0, 100), 3.5))
        image[300:320, 400:420] = 255
        self.assertTrue(motion.changed(image, (0, 100), 4))
        self.session._publish(Result(self.window, image))
        self.session._publish(Result(reason="已关闭", lost=True))
        self.assertTrue(self.session.poll().lost)
        self.assertIsNone(self.session.poll())
        self.session._publish(Result(replace(self.window, timestamp=0), image))
        self.assertIsNone(self.session.poll().image)

    def assert_fixed_battle(self, app, radius, limited=True):
        self.assertTrue(app.running)
        options = app.controller.options
        for name in ("attack", "guided", "scan", "dodge", "patrol"):
            self.assertIs(getattr(options, name), True, name)
        self.assertEqual(options.radius, radius)
        self.assertEqual(app.controller.patrol.radius, radius)
        self.assertIs(options.limited, limited)
        self.assertIs(app.controller.area.limited, limited)
        self.assertFalse(hasattr(app, "radius_box"))

    def test_no_model_cannot_start_an_assistant(self):
        with self.assertRaisesRegex(ValueError, "YOLO"):
            Assistant(Mock(), detector=None)

    def test_settings_have_no_range_controls_or_empty_row(self):
        root = tk.Tk()
        root.withdraw()
        self.stack.callback(root.destroy)
        app = Assistant(root, detector=Mock())

        def descendants(parent):
            for child in parent.winfo_children():
                yield child
                yield from descendants(child)

        widgets = list(descendants(root))
        checks = [w for w in widgets if w.winfo_class() in ("Checkbutton", "TCheckbutton")]
        self.assertCountEqual([w["text"] for w in checks], ["后台运行", "自动补血", "显示浮窗"])
        labels = [w["text"] for w in widgets if w.winfo_class() in ("Label", "TLabel")]
        self.assertNotRegex("\n".join(labels), r"打怪范围|半径|启动点为圆心|优先反击，就近选怪|小地图估算|不限起点")
        self.assertFalse(hasattr(app, "radius_box"))
        # 绑定窗口、补血阈值、增益提醒使用下拉框，回血快捷键可以直接输入。
        self.assertEqual(sum(w.winfo_class() == "TCombobox" for w in widgets), 3)
        self.assertEqual(app.key_entry.winfo_class(), "TEntry")
        self.assertIn("回血快捷键", labels)
        heal = next(w for w in checks if w["text"] == "自动补血")
        self.assertEqual(heal.grid_info()["row"], 0)
        self.assertEqual({w.grid_info()["row"] for w in heal.master.grid_slaves()}, {0, 1, 2})
        self.assertLessEqual(int(app.counts["height"]), 1)

    def test_fixed_battle_settings_after_f8_and_button_restart(self):
        """默认不限起点，按键和按钮均保留原战斗与补给设置。"""
        root = tk.Tk()
        root.withdraw()
        self.stack.callback(root.destroy)
        app = Assistant(root, detector=Mock())
        self.assertIs(app.limited, False)
        self.assertEqual(app.radius, Options.radius)
        self.front = self.target.hwnd
        app.refresh_games(preferred=self.target)
        app.heal.set(False)
        app.threshold.set("85")
        app.key.set("3")
        app.warning.set("关")
        with patch.object(Session, "start"):
            self.keys.add(F8)
            app.tick()
            self.assert_fixed_battle(app, Options.radius, limited=False)
            self.keys.clear()
            app.tick()
            self.keys.add(F8)
            app.tick()
            self.keys.clear()
            self.assertFalse(app.running)
            app.button.invoke()
            self.assert_fixed_battle(app, Options.radius, limited=False)
            options = app.controller.options
            self.assertFalse(options.heal)
            self.assertEqual((options.threshold, options.food_key, options.warn_seconds), (85, "3", 0))
            app.button.invoke()
            self.assertFalse(app.running)

    def test_food_key_entry_and_restart(self):
        root = tk.Tk()
        root.withdraw()
        self.stack.callback(root.destroy)
        settings = {"打怪半径": 16, "限制起点": True, "显示浮窗": False, "自动补血": True,
                    "食物快捷键": "1", "生命阈值": 70}
        with (patch("assistant_app.PREFERENCES") as file, patch("assistant_app.FROZEN", True),
              patch("assistant_app.diagnostic"), patch.object(Session, "start") as start):
            file.read_text.return_value = json.dumps(settings)
            app = Assistant(root, detector=Mock())
            app.refresh_games(preferred=self.target)
            field = app.key_entry
            for text in ("", "Ctrl+", "Ctrl+10", "1、2", "Ctrl+Shift+1", "F9", "Alt+F4", "1 2"):
                app.key.set(text)
                app.toggle()
                self.assertFalse(app.running)
                self.assertIn("无效", app.status["text"])
            start.assert_not_called()
            file.write_text.assert_not_called()
            for typed, expected in (("３", "3"), (" ctrl ＋ １ ", "Ctrl+1"), ("ALT+0", "Alt+0")):
                field.delete(0, "end")
                field.insert(0, typed)
                app.button.invoke()
                self.assertTrue(app.running)
                self.assertEqual(app.controller.options.food_key, expected)
                self.assertEqual(field.get(), expected)
                self.assertTrue(field.instate(["disabled"]))
                app.button.invoke()
                self.assertTrue(field.instate(["!disabled", "!readonly"]))
                stored = json.loads(file.write_text.call_args.args[0])
                self.assertEqual(stored, {**settings, "食物快捷键": expected})
                self.assertEqual(preferences(stored)[3], expected)

    def test_food_key_saved_before_first_start(self):
        root = tk.Tk()
        root.withdraw()
        with (patch("assistant_app.PREFERENCES") as file, patch("assistant_app.FROZEN", True),
              patch("assistant_app.diagnostic"), patch.object(Session, "start") as start):
            file.read_text.return_value = "{}"
            app = Assistant(root, detector=Mock())
            app.key.set(" ctrl + ３ ")
            app.close()
            start.assert_not_called()
            saved = json.loads(file.write_text.call_args.args[0])
            self.assertEqual(saved, {"食物快捷键": "Ctrl+3"})
            self.assertEqual(preferences(saved)[3], "Ctrl+3")
            self.assertEqual(preferences({"食物快捷键": "Ctrl+"})[3], "")

    def test_combo_food_uses_only_bound_window(self):
        hud = Hud((7, 90), 1, .50, ())
        frame = np.zeros((600, 800, 3), np.uint8)
        shot = replace(self.window, timestamp=time.monotonic(), view_origin=hud.origin)
        self.session.latest_capture = Result(shot, frame, hud=hud)
        action = Decision("补血", key="Ctrl+1")
        with (patch("game_session.combo_slot", return_value=((370, 397), False)) as locate,
              patch.object(game, "_send_input", side_effect=AssertionError("不能动全局输入")),
              patch("background_input.press", side_effect=AssertionError("不能把 Ctrl+1 发到浏览器"))):
            for key in ("Ctrl+F1", "12", "Shift+1", "Ctrl+", "ctrl+1", "Alt+Tab"):
                self.assertFalse(self.session.send(shot, replace(action, key=key)))
            for modifier in (0x11, F9):
                self.keys.add(modifier)
                self.assertFalse(self.session.send(shot, action))
                self.keys.clear()
            self.assertFalse(self.session.send(replace(shot, view_origin=(7, 70)), action))
            self.assertFalse(self.session.send(replace(shot, timestamp=shot.timestamp-.25), action))
            self.assertFalse(self.session.send(shot, replace(action, attack=True, point=(100, 100))))
            self.assertTrue(self.session.send(shot, action))
            self.assertEqual(locate.call_args.args[0].shape, (510,793,3))
            self.assertEqual(locate.call_args.args[2], "Ctrl+1")
            self.assertFalse(self.session.send(shot, action))
        events = _messages(self.target.hwnd)
        self.assertEqual([m[1] for m in events], [512,513,514])
        self.assertTrue(all(m[3] == (377 | 487 << 16) for m in events))
        self.assertFalse(_messages(self.handles[0]))
        self.assertFalse(_messages(self.handles[2]))

    def test_empty_or_changed_combo_cannot_fall_back_to_digit(self):
        hud = Hud((0, 90), 1, .5, ())
        frame = np.zeros((600, 800, 3), np.uint8)
        shot = replace(self.window, timestamp=time.monotonic(), view_origin=hud.origin)
        action = Decision("补血", key="Alt+3")
        for result in (None, ((300, 405), True), ((800, 405), False)):
            self.session.latest_capture = Result(shot, frame, hud=hud)
            with patch("game_session.combo_slot", return_value=result):
                self.assertFalse(self.session.send(shot, action))
        self.assertFalse(_messages(shot.hwnd))

    def test_hidden_radius_keeps_valid_numeric_preferences(self):
        self.assertEqual(tuple(RADII), (8, 12, 16, 24))
        with patch("assistant_app.PREFERENCES") as file:
            for value in (*RADII, "大圈", "24", 24.0, 25, 0, True):
                with self.subTest(value=value):
                    file.read_text.return_value = json.dumps({"打怪半径": value, "显示浮窗": False})
                    expected = value if type(value) is int and value in RADII else Options.radius
                    self.assertEqual(preferences()[0], expected)

    def test_hidden_radius_restores_legacy_and_explicit_settings(self):
        settings = {"打怪半径": 24, "自动补血": False, "食物快捷键": "3", "生命阈值": 85}
        for flag, overlay in [(None, False), (False, True), (True, False)]:
            with self.subTest(flag=flag, overlay=overlay), ExitStack() as stack:
                root = tk.Tk()
                root.withdraw()
                stack.callback(root.destroy)
                file = stack.enter_context(patch("assistant_app.PREFERENCES"))
                stack.enter_context(patch("assistant_app.FROZEN", True))
                stack.enter_context(patch("assistant_app.diagnostic"))
                stack.enter_context(patch.object(Session, "start"))
                data = {**settings, "显示浮窗": overlay}
                if flag is not None:
                    data["限制起点"] = flag
                file.read_text.return_value = json.dumps(data)
                self.assertEqual(preferences(), (24, overlay, False, "3", 85))
                app = Assistant(root, detector=Mock())
                self.assertIs(type(app.radius), int)
                self.assertEqual(app.radius, 24)
                self.assertIs(app.limited, flag is True)
                self.assertIs(app.overlay_enabled.get(), overlay)
                app.refresh_games(preferred=self.target)
                app.toggle()
                self.assert_fixed_battle(app, 24, limited=flag is True)
                saved = json.loads(file.write_text.call_args.args[0])
                self.assertEqual(saved, {**data, "限制起点": flag is True})
                self.assertIs(saved["限制起点"], flag is True)
                self.assertIs(saved["显示浮窗"], overlay)
                # 指定本进程的后台测试窗口，避免展示计时浮窗。
                app.window = self.window
                for position in ((12, 0), None):
                    app.controller.area.position = position
                    app.display(Hud((0, 90), 1, 1, ()), "测试")
                    self.assertIn("经验结算", app.counts["text"])
                    self.assertNotRegex(app.counts["text"], r"\n|半径|起点|小地图|%")
                    self.assertLessEqual(int(app.counts["height"]), 1)
                app.stop("测试结束")

    def test_delivery_failure_keeps_selection_until_window_identity_changes(self):
        """投递失败应停止操作，同一窗口可以重启，句柄被另一进程复用时必须重新绑定。"""
        root = tk.Tk()
        root.withdraw()
        self.stack.callback(root.destroy)
        self.stack.enter_context(patch("assistant_app.diagnostic"))
        self.stack.enter_context(patch.object(Session, "start"))
        app = Assistant(root, detector=Mock())
        app.refresh_games(preferred=self.target)
        failure = Result(reason="投递失败", lost=True)
        app.toggle()
        self.assertTrue(app.running)
        app.step(failure)
        self.assertFalse(app.running)
        self.assertIsNone(app.session)
        self.assertEqual(app.status["text"], failure.reason)
        self.assertEqual(app.selection(), self.target)
        self.assertEqual(app.selector.get(), self.target.label)

        app.toggle()
        self.assertEqual(app.session.binding, self.target)
        reused = replace(self.target, pid=self.target.pid + 1)
        with patch.object(game, "identify", return_value=reused):
            app.step(failure)
        self.assertFalse(app.running)
        self.assertIsNone(app.session)
        self.assertIsNone(app.selection())
        self.assertEqual(app.selector.get(), "请重新绑定窗口")

    def test_hotkeys_keep_the_selected_window(self):
        root = tk.Tk()
        root.withdraw()
        self.stack.callback(root.destroy)
        app = Assistant(root, detector=Mock())
        self.assertTrue(app.background.get())
        self.assertEqual(app.radius, Options.radius)
        app.radius = 24
        app.limited = True
        self.assertIsNone(app.selection())
        self.front = self.target.hwnd
        self.keys.update([0x11, 0x12, F7])
        app.tick()
        self.assertEqual(app.selection(), self.target)
        self.keys.clear()
        self.keys.add(F8)
        with patch.object(Session, "start"):
            app.tick()
        self.assert_fixed_battle(app, 24)
        self.assertTrue(app.selector.instate(["disabled"]))
        self.front = self.handles[2]
        self.keys.clear()
        self.keys.update([0x11, 0x12, F7])
        app.tick()
        self.assertEqual(app.session.binding, self.target)
        self.keys.add(F9)
        app.tick()
        self.assertFalse(app.running)
        self.assertTrue(app.selector.instate(["readonly"]))
        self.assertEqual(app.selection(), self.target)

    def test_f8_can_bind_a_new_game_but_never_switches_a_previous_selection(self):
        root = tk.Tk()
        root.withdraw()
        self.stack.callback(root.destroy)
        with patch.object(game, "list_games", return_value=[]):
            app = Assistant(root, detector=Mock())
        self.assertIsNone(app.selection())
        self.front = self.target.hwnd
        self.keys.add(F8)
        with patch.object(Session, "start"):
            app.tick()
            self.assertTrue(app.running)
            self.assertEqual(app.session.binding, self.target)
            app.stop("测试停止")
            self.keys.clear()
            app.tick()
            self.front = self.handles[2]
            self.keys.add(F8)
            app.tick()
            self.assertFalse(app.running)
            self.assertEqual(app.selection(), self.target)
            with patch.object(game, "list_games", return_value=[self.bindings[2]]):
                app.refresh_games()
                app.toggle()
                self.assertFalse(app.running)

    def test_trial_requires_unique_matching_window_and_background_mode(self):
        root = tk.Tk()
        root.withdraw()
        self.stack.callback(root.destroy)
        app = Assistant(root, detector=Mock())
        app.refresh_games(preferred=self.target)
        expected = f"{self.target.hwnd:06X}"
        with patch.object(app, "close"), patch.object(app, "toggle") as launch:
            app.run_trial(expected)
            with patch.object(game, "list_games", return_value=[self.target]):
                app.refresh_games()
            app.run_trial("000000")
            self.keys.add(F9)
            app.run_trial(expected)
            self.keys.clear()
            app.background.set(False)
            app.run_trial(expected)
            app.background.set(True)
            with patch.object(game, "identify", return_value=None):
                app.run_trial(expected)
            launch.assert_not_called()
        with patch.object(Session, "start"), patch.object(root, "after") as timer:
            app.run_trial(expected)
            self.assertTrue(app.running)
            self.assertEqual(app.session.binding, self.target)
            self.assertTrue(app.session.background)
            self.assertEqual(timer.call_args.args[0], 60000)
            timer.call_args.args[1]()
            self.assertFalse(app.running)
            self.assertFalse(app.checked)

    @unittest.skipUnless(Path(".samples/proof_prelock3.png").exists(), "本地没有预选目标实拍")
    def test_preselected_bat_during_background_shortcut(self):
        """复现开启前有满血目标且其他软件正使用快捷键。只向测试句柄发一次按下与松开。"""
        self.stack.enter_context(patch("assistant_app.outlined", return_value=True))
        root = tk.Tk()
        root.withdraw()
        self.stack.callback(root.destroy)
        app = Assistant(root, detector=Mock())
        app.refresh_games(preferred=self.target)
        app.heal.set(False)
        app.radius = 24
        app.limited = True
        self.assertTrue(_move(self.target.hwnd, -30000, -30000, 1920, 1032, False))
        with patch.object(Session, "start"):
            app.toggle()
        self.stack.callback(app.stop, "测试结束")
        self.keys.add(0x11)
        start = time.monotonic()
        for t, name in [(0, "currentattack"), (1, "prelock1"), (1.36, "prelock2"), (1.79, "prelock3")]:
            frame = cv2.imread(f".samples/proof_{name}.png")
            image = cv2.copyMakeBorder(frame, 177, 0, 0, 0, cv2.BORDER_CONSTANT)
            with patch("time.monotonic", return_value=start + t):
                window = replace(game.client_window(self.target), timestamp=start + t)
                # 模型返回前，采集线程已收到下一帧，原本选中的满血目标仍在。
                app.session.latest_capture = Result(window, image, hud=read_hud(image))
                window = replace(window, timestamp=start + t - .045)
                app.step(Result(window, image, hud=read_hud(image)))
            self.assertTrue(app.running, app.status["text"])
        self.assertEqual(app.lock_count, 0)
        self.assertEqual(app.combat.confirmed, 0)
        self.assertIn("单击", app.status["text"])
        events = _messages(self.target.hwnd)
        self.assertTrue(all(m[1] == 512 for m in events[:-2]))
        self.assertEqual([m[1] for m in events[-2:]], [513, 514])
        self.assertEqual(events[-1][3], 1122 | (407 + 177) << 16)
        self.assertFalse(_messages(self.front))

    @unittest.skipUnless(Path(".samples/launch_4.png").exists(), "本地没有启动实拍")
    def test_mushroom_after_bad_first_map_with_overlapping_pages(self):
        """复现实际报错的窗口尺寸、三个透明网页、24 像素半径和关闭浮窗。"""
        self.stack.enter_context(patch("assistant_app.outlined", return_value=True))
        root = tk.Tk()
        root.withdraw()
        self.stack.callback(root.destroy)
        app = Assistant(root, detector=Mock())
        app.refresh_games(preferred=self.target)
        app.radius = 24
        app.limited = True
        app.overlay_enabled.set(False)
        self.assertTrue(_move(self.target.hwnd, -30000, -30000, 1920, 1032, False))
        for top in (177, 177, 0):
            self.assertTrue(_create(0x20, "Static", "", 0x50000000, 0, top, 1920, 855,
                                    self.target.hwnd, None, None, None))
        self.stack.enter_context(patch("background_input._RENDER_CLASS", "Static"))
        self.stack.enter_context(patch.object(game, "_send_input", side_effect=AssertionError("全局输入")))
        with patch.object(Session, "start"):
            app.toggle()
        begin = time.monotonic()

        def feed(index, delta, missing=False):
            frame = cv2.imread(f".samples/launch_{index}.png")
            if missing:
                frame[:220, -240:] = 0
            image = cv2.copyMakeBorder(frame, 177, 0, 0, 0, cv2.BORDER_CONSTANT)
            with patch("time.monotonic", return_value=begin + delta):
                window = replace(game.client_window(self.target), timestamp=begin + delta)
                app.step(Result(window, image, hud=read_hud(image)))
            self.assertTrue(app.running, app.status["text"])

        feed(1, 0, missing=True)
        self.assertEqual(app.state["text"], "起点校准")
        self.assertFalse(app.controller.area.started)
        feed(2, 0.35)
        self.assertFalse(app.controller.area.started)
        self.assertEqual(_messages(self.target.hwnd), [])
        feed(3, 1.1)
        anchor = app.controller.area.anchor
        self.assertIsNotNone(anchor)
        feed(4, 1.3)
        events = _messages(self.target.hwnd)
        self.assertEqual([event[1] for event in events], [512, 512, 513, 514])
        self.assertTrue(all(event[0] == self.target.hwnd for event in events))
        # 只在同一悬停点单击，不能移到未经描边确认的第二帧中心。
        self.assertEqual({event[3] for event in events}, {845 | (445 + 177) << 16})
        self.assertEqual(app.state["text"], "后台运行")
        app.suspend("测试暂停")
        feed(2, 2.1)
        self.assertIs(app.controller.area.anchor, anchor)
        self.assertTrue(all(not _messages(hwnd) for hwnd in self.handles))
        app.stop("测试结束")

    @unittest.skipUnless(Path(".samples/proof_chase_start.png").is_file(), "本地没有悬停回放")
    def test_unconfirmed_hover_never_clicks_or_counts_as_attack(self):
        root = tk.Tk()
        root.withdraw()
        self.stack.callback(root.destroy)
        app = Assistant(root, detector=Mock())
        app.refresh_games(preferred=self.target)
        app.heal.set(False)
        self.assertTrue(_move(self.target.hwnd, -30000, -30000, 1920, 1032, False))
        with patch.object(Session, "start"):
            app.toggle()
        self.stack.callback(app.stop, "测试结束")
        start = time.monotonic()
        frame = cv2.imread(".samples/proof_chase_start.png")
        image = cv2.copyMakeBorder(frame, 177, 0, 0, 0, cv2.BORDER_CONSTANT)
        with patch("game_session.Motion.changed", return_value=True):
            for t in (0, 1, 1.15, 1.36):
                with patch("time.monotonic", return_value=start + t):
                    window = replace(game.client_window(self.target), timestamp=start + t)
                    app.step(Result(window, image, hud=read_hud(image)))
        events = _messages(self.target.hwnd)
        self.assertEqual([e[1] for e in events], [512])
        self.assertFalse(app.controller.owned)
        self.assertEqual(app.controller.misses, 0)
        self.assertIn("未确认怪物轮廓", app.status["text"])

    def test_moving_target_cannot_reset_hover_forever(self):
        """怪每帧漂移十个像素。总时限到达后应改看另一只，期间不能猜点。"""
        app = Assistant.__new__(Assistant)
        app.check = False
        app.session = Mock(background=True)
        app.controller = battle = Battle(Options())
        app.probe = app.settled_at = None
        frame = np.zeros((650, 900, 3), np.uint8)
        hud = Hud((0, 0), 1, 1, ())
        with patch("assistant_app.diagnostic"), patch("assistant_app.outlined", return_value=False):
            for index in range(9):
                now = 1 + index * .1
                battle.candidate = (300 + 10 * index, 260)
                battle.candidate_aim = (300 + 10 * index, 290)
                battle.candidate_at = now
                with patch("time.monotonic", return_value=now):
                    action = app.check_hover(battle, battle, Decision("确认位置"), frame, hud, self.window, now)
                self.assertFalse(action.has_input)
                if battle.deferred:
                    break
        self.assertTrue(battle.deferred)
        self.assertIsNone(battle.candidate)
        self.assertIsNone(app.probe)
        app.session.send.assert_not_called()

    @unittest.skipUnless(Path(".samples/near1a.png").is_file(), "本地没有战斗回放")
    def test_background_replay(self):
        """将实拍截图送入窗口识别和战斗流程，所有输入限定在测试进程内部。"""
        self.stack.enter_context(patch("assistant_app.outlined", return_value=True))
        root = tk.Tk()
        root.withdraw()
        self.stack.callback(root.destroy)
        app = Assistant(root, detector=Mock())
        app.refresh_games(preferred=self.target)
        self.assertTrue(_move(self.target.hwnd, -30000, -30000, 1920, 975, False))
        self.stack.enter_context(patch.object(game, "_send_input", side_effect=AssertionError("全局输入")))
        self.stack.enter_context(patch.object(game, "show_overlay", side_effect=AssertionError("不应置顶")))
        self.stack.enter_context(patch("assistant_app.winsound.MessageBeep"))
        with patch.object(Session, "start"):
            app.toggle()
        self.assertTrue(app.running)
        now = time.monotonic()

        def show(t, name, low=False):
            pic = cv2.imread(f".samples/{name}.png")
            self.assertIsNotNone(pic)
            if low:
                pic[36:47, 165:215] = [45, 48, 55]
            image = cv2.copyMakeBorder(pic, 120, 0, 0, 0, cv2.BORDER_CONSTANT)
            with patch("time.monotonic", return_value=now + t):
                source = Mock()
                source.read.return_value = image
                result = app.session._capture(source)
                frame = replace(result.window, timestamp=now + t)
                app.session._publish(Result(frame, result.image, hud=read_hud(result.image)))
                app.tick()
                self.assertTrue(app.running, app.status["text"])

        show(0, "near0")
        show(1, "near1a")
        self.front = self.handles[2]
        show(1.2, "near1b")
        events = _messages(self.target.hwnd)
        self.assertEqual([event[1] for event in events], [512, 512, 513, 514])
        self.assertEqual({event[3] for event in events}, {664 | 601 << 16})
        show(1.5, "nlock1")
        # 从同一片地形取样，跨地图拼接会触发越界取消追击。
        show(1.8, "near2a", low=True)
        self.front = self.handles[0]
        show(2, "near2b", low=True)
        self.assertEqual(app.heal_count, 1)
        self.assertEqual(app.lock_count, 1)
        self.assertEqual([event[1] for event in _messages(self.target.hwnd)], [256, 257])
        show(4, "near2b", low=True)
        self.assertEqual(app.state["text"], "等待新画面")
        self.assertEqual(app.status["text"], FROZEN_REASON)
        self.assertIsNone(app.probe)
        self.assertIsNone(app.window)
        self.assertTrue(app.running)
        self.assertTrue(all(not _messages(hwnd) for hwnd in self.handles))
        self.keys.add(F9)
        app.tick()
        self.assertFalse(app.running)


if __name__ == "__main__":
    unittest.main()
