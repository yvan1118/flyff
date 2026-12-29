"""用模拟的进程和窗口验证重复启动，只记录还原与前置请求。"""

import ctypes as ct
from ctypes import wintypes as wt
import os
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import win_game as game
from assistant_app import TITLE


class RestoreAssistantTests(unittest.TestCase):
    def setUp(self):
        self.title = TITLE
        self.runtime = SimpleNamespace(frozen=True, executable=r"D:\工具\飞飞助手.exe")
        self.enterContext(patch.object(game, "sys", self.runtime))
        self.hwnd = 301
        self.pid = os.getpid() + 1
        self.windows = {self.hwnd: ("TkTopLevel", self.title, self.pid)}
        self.paths = {self.pid: r"d:\工具\飞飞助手.EXE"}

        def enumerate_windows(visit, data):
            return all(visit(hwnd, data) for hwnd in self.windows)

        def read_text(hwnd, buffer, size, column):
            buffer.value = self.windows[hwnd][column][:size - 1]
            return len(buffer.value)

        def owner(hwnd, pid):
            ct.cast(pid, wt.LPDWORD)[0] = self.windows[hwnd][2]
            return 123

        def process_path(handle, flags, buffer, size):
            buffer.value = self.paths.get(handle, "")
            return bool(buffer.value)

        self.enterContext(patch.object(game, "_enumerate", side_effect=enumerate_windows))
        self.enterContext(patch.object(game, "_visible", side_effect=lambda hwnd: hwnd in self.windows))
        self.enterContext(patch.object(game, "_window_class", side_effect=lambda *a: read_text(*a, 0)))
        self.enterContext(patch.object(game, "_window_text", side_effect=lambda *a: read_text(*a, 1)))
        self.enterContext(patch.object(game, "_window_pid", side_effect=owner))
        self.opened = self.enterContext(patch.object(game, "_open_process", side_effect=lambda *a: a[2]))
        self.enterContext(patch.object(game, "_process_path", side_effect=process_path))
        self.closed = self.enterContext(patch.object(game, "_close"))
        self.minimized = self.enterContext(patch.object(game, "_minimized", return_value=True))
        self.restore = self.enterContext(patch.object(game, "_show_async", return_value=True))
        self.focus = self.enterContext(patch.object(game, "_request_foreground", return_value=False))
        self.sleep = self.enterContext(patch.object(game.time, "sleep"))

    def test_restore_only_matching_installation(self):
        self.windows.update({
            302: ("TkTopLevel", self.title, self.pid + 1),
            303: ("TkTopLevel", self.title + "旧版", self.pid),
            304: ("Chrome_WidgetWin_1", self.title, self.pid),
            305: ("TkTopLevel", self.title, os.getpid()),
        })
        self.paths[self.pid + 1] = r"E:\工具\飞飞助手.exe"
        self.minimized.side_effect = [True, True, False, False]
        # 系统拒绝前置时，已还原的助手仍视为启动成功。
        self.assertTrue(game.restore_assistant(self.title))
        self.restore.assert_called_once_with(self.hwnd, 9)
        self.focus.assert_called_once_with(self.hwnd)
        self.assertEqual(self.opened.call_count, self.closed.call_count)

    def test_already_visible_does_not_change_window_state(self):
        self.minimized.return_value = False
        self.assertTrue(game.restore_assistant(self.title))
        self.restore.assert_not_called()
        self.focus.assert_called_once_with(self.hwnd)

    def test_refuse_interpreter_ambiguous_or_missing_window(self):
        self.runtime.frozen = False
        self.assertFalse(game.restore_assistant(self.title))
        self.opened.assert_not_called()
        self.runtime.frozen = True
        self.windows[302] = self.windows[self.hwnd]
        self.assertFalse(game.restore_assistant(self.title))
        self.windows.clear()
        self.assertFalse(game.restore_assistant(self.title))
        self.restore.assert_not_called()
        self.focus.assert_not_called()

    def test_path_unavailable_or_different(self):
        for path in ("", r"D:\工具备份\飞飞助手.exe", r"D:\工具\其他助手.exe"):
            self.paths[self.pid] = path
            self.assertFalse(game.restore_assistant(self.title))
        self.assertEqual(self.opened.call_count, self.closed.call_count)
        self.restore.assert_not_called()
        self.focus.assert_not_called()

    def test_handle_reused_while_restoring(self):
        def replace_owner(hwnd, mode):
            self.windows[hwnd] = ("TkTopLevel", self.title, self.pid + 1)
            self.paths[self.pid + 1] = self.runtime.executable
            self.minimized.return_value = False
            return True

        self.restore.side_effect = replace_owner
        self.assertFalse(game.restore_assistant(self.title))
        self.focus.assert_not_called()

    def test_rejected_or_unresponsive_window(self):
        self.restore.return_value = False
        self.assertFalse(game.restore_assistant(self.title))
        self.sleep.assert_not_called()
        self.restore.return_value = True
        self.assertFalse(game.restore_assistant(self.title))
        self.assertLessEqual(sum(call.args[0] for call in self.sleep.call_args_list), 0.51)
        self.focus.assert_not_called()


if __name__ == "__main__":
    unittest.main()
