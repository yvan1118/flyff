"""只在隐藏窗口测试白边灵敏度，配置、游戏窗口和会话均使用替身。"""

import json
import tkinter as tk
import unittest
from unittest.mock import Mock, patch

import assistant_app as ui
import win_game as game


class SensitivityTests(unittest.TestCase):
    def setUp(self):
        self.data = {"打怪半径": 24, "限制起点": False, "显示浮窗": False, "自动补血": True,
                     "食物快捷键": "Ctrl+3", "生命阈值": 85, "保留设置": "原值"}
        self.file = self.enterContext(patch.object(ui, "PREFERENCES"))
        self.file.read_text.side_effect = lambda **_: json.dumps(self.data)
        self.file.write_text.side_effect = self.write
        self.enterContext(patch.object(ui, "FROZEN", True))
        self.log = self.enterContext(patch.object(ui, "diagnostic"))
        self.binding = game.Binding(77, 99, 13, "模拟")
        self.enterContext(patch.object(game, "list_games", return_value=[self.binding]))
        self.enterContext(patch.object(game, "identify", return_value=self.binding))
        self.enterContext(patch.object(game, "acquire_instance", return_value=True))
        self.enterContext(patch.object(game, "prepare_overlay"))
        self.enterContext(patch.object(ui.Session, "start"))
        self.enterContext(patch.object(ui.Assistant, "tick"))

    def write(self, text, **_):
        self.data = json.loads(text)

    def create(self, *, check=False):
        root = tk.Tk()
        root.withdraw()
        self.addCleanup(root.destroy)
        self.enterContext(patch.object(root, "after"))
        return ui.Assistant(root, check=check, detector=Mock())

    def test_slider_labels_and_legacy_default(self):
        app = self.create()
        self.assertEqual(ui.Assistant.sensitivity, 4)
        slider = app.sensitivity_slider
        self.assertEqual((slider.get(), app.sensitivity, app.sensitivity_label["text"]), (4, 4, "4 档"))
        self.assertEqual((slider["from"], slider["to"], slider["resolution"]), (1, 5, 1))
        self.assertEqual(str(slider["orient"]), "horizontal")
        labels = {item["text"]: item.pack_info()["side"] for item in slider.master.winfo_children()
                  if isinstance(item, tk.Label)}
        self.assertEqual(labels["白边灵敏度"], "left")
        self.assertEqual((labels["严格"], labels["宽松"]), ("left", "right"))
        self.file.write_text.assert_not_called()

    def test_changes_during_combat_do_not_change_binding_or_other_preferences(self):
        app = self.create()
        saved = self.data.copy()
        app.toggle()
        session = app.session
        self.assertTrue(app.running)
        self.assertEqual(str(app.sensitivity_slider["state"]), "normal")
        for level in (1, 2, 3, 4, 5):
            with self.subTest(level=level):
                app.probe = object()
                app.sensitivity_slider.set(level)
                self.assertEqual(app.sensitivity, level)
                self.assertEqual(app.sensitivity_label["text"], f"{level} 档")
                self.assertIsNone(app.probe)
                self.assertIs(app.session, session)
                self.assertTrue(app.running)
                self.assertEqual(self.data, {**saved, "白边灵敏度": level})
                self.assertIn(f"{level} 档", self.log.call_args.args[0])
        app.toggle()
        app.toggle()
        self.assertEqual(self.data, {**saved, "白边灵敏度": 5})
        app.toggle()

    def test_invalid_settings_restore_default(self):
        for value in (1, 5, 0, -1, 6, "3", 1.5, True, None):
            with self.subTest(value=value):
                self.data["白边灵敏度"] = value
                app = self.create()
                expected = value if type(value) is int and 1 <= value <= 5 else 4
                self.assertEqual((app.sensitivity, app.sensitivity_slider.get()), (expected, expected))
        self.file.write_text.assert_not_called()

    def test_trials_and_self_checks_never_write_settings(self):
        for check in (True, False):
            with self.subTest(check=check):
                app = self.create(check=check)
                if not check:
                    app.trial = Mock()
                app.toggle()
                app.sensitivity_slider.set(1)
                self.assertEqual(app.sensitivity, 1)
                app.toggle()
                self.file.write_text.assert_not_called()

    def test_adjust_before_start_and_reload(self):
        saved = self.data.copy()
        self.create().sensitivity_slider.set(2)
        self.assertEqual(self.data, {**saved, "白边灵敏度": 2})
        app = self.create()
        self.assertEqual(app.sensitivity, 2)
        self.assertEqual(app.sensitivity_label["text"], "2 档")


if __name__ == "__main__":
    unittest.main()
