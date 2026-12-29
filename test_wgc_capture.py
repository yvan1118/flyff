"""后台采集回归测试。设置 FFLY_WGC_TEST=1 可额外运行两个临时模拟窗口。"""

import ctypes as ct
from ctypes import wintypes as wt
from dataclasses import replace
import os
import sys
import threading
import time
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import numpy as np

import win_game as win
import wgc_capture as wgc
from game_session import Session, WindowCapture, stale_attack


class WindowCaptureTests(unittest.TestCase):
    """模拟主采集和备用截图，重连计时不依赖真实窗口或系统时钟。"""

    def setUp(self):
        self.window = win.Window(7, 99, "模拟", 0, 0, 6, 4, timestamp=100.0)
        self.now = self.window.timestamp
        self.image = np.full((4, 6, 3), 33, np.uint8)
        clock = self.enterContext(patch("game_session.time", wraps=time))
        clock.monotonic.side_effect = lambda: self.now
        self.open_stream = self.enterContext(patch.object(wgc, "Stream"))

    def stream(self):
        stream = Mock(closed=False)
        stream.read_timed.side_effect = lambda: (self.now, self.image)
        return stream

    def source(self, *streams, fallback=lambda window: None):
        self.open_stream.side_effect = streams
        source = WindowCapture(fallback=fallback)
        self.addCleanup(source.close)
        return source

    def read_at(self, source, seconds):
        self.now = self.window.timestamp + seconds
        return source.read(replace(self.window, timestamp=self.now))

    def assert_frame(self, source, seconds):
        received, image = self.read_at(source, seconds)
        self.assertEqual(received, self.now)
        np.testing.assert_array_equal(image, self.image)

    def test_normal_frames_keep_one_stream(self):
        stream = self.stream()
        fallback = Mock(return_value=None)
        source = self.source(stream, fallback=fallback)
        for seconds in (0, 0.3, 1.2, 2.2, 3.4, 4.6):
            self.assert_frame(source, seconds)
        self.open_stream.assert_called_once_with(self.window)
        stream.close.assert_not_called()
        fallback.assert_not_called()
        source.close()
        stream.close.assert_called_once_with()

    def test_no_frames_for_1_5_seconds_reopens_same_window(self):
        first, fresh = self.stream(), self.stream()
        source = self.source(first, fresh)
        self.assert_frame(source, 0)
        self.assert_frame(source, 1)
        first.read_timed.side_effect = None
        first.read_timed.return_value = None
        # 以最后收到画面的时刻为准，短暂没有新帧不能触发重启。
        self.assertIsNone(self.read_at(source, 2.45))
        first.close.assert_not_called()
        self.assertIsNone(self.read_at(source, 2.55))
        first.close.assert_called_once_with()
        self.assertIsNone(self.read_at(source, 2.80))
        self.open_stream.assert_called_once_with(self.window)
        self.assert_frame(source, 2.95)
        self.assert_frame(source, 3.10)
        self.assertEqual([item.args for item in self.open_stream.call_args_list], [(self.window,)] * 2)
        source.close()
        first.close.assert_called_once_with()
        fresh.close.assert_called_once_with()

    def test_closed_stream_reconnects_before_frame_timeout(self):
        first, fresh = self.stream(), self.stream()
        source = self.source(first, fresh)
        self.assert_frame(source, 0)
        first.closed = True
        first.read_timed.side_effect = None
        first.read_timed.return_value = None
        self.assertIsNone(self.read_at(source, 0.1))
        first.close.assert_called_once_with()
        self.assertIsNone(self.read_at(source, 0.3))
        self.assert_frame(source, 0.5)
        first.close.assert_called_once_with()

    def test_only_explicit_true_means_closed(self):
        stream = self.stream()
        stream.closed = Mock()
        stream.read_timed.side_effect = None
        stream.read_timed.return_value = None
        source = self.source(stream)
        self.assertIsNone(self.read_at(source, 0))
        stream.close.assert_not_called()
        stream.closed = False
        stream.read_timed.side_effect = lambda: (self.now, self.image)
        self.assert_frame(source, 0.25)
        self.open_stream.assert_called_once_with(self.window)

    def test_read_error_temporarily_uses_fallback(self):
        first, fresh = self.stream(), self.stream()
        fallback = Mock(return_value=None)
        source = self.source(first, fresh, fallback=fallback)
        self.assert_frame(source, 0)
        first.read_timed.side_effect = OSError("临时采集失败")
        self.assertIsNone(self.read_at(source, 0.1))
        self.assertIsNone(self.read_at(source, 0.3))
        fallback.assert_called_with(self.window)
        first.close.assert_called_once_with()
        self.open_stream.assert_called_once_with(self.window)
        self.assert_frame(source, 0.5)
        first.close.assert_called_once_with()

    def test_blocked_fallback_does_not_delay_reconnection(self):
        entered, release, finished = threading.Event(), threading.Event(), threading.Event()

        def blocked(window):
            entered.set()
            release.wait(timeout=1.5)
            finished.set()
            return None

        source = self.source(RuntimeError("暂时无法启动主采集"), self.stream(), fallback=blocked)
        try:
            # 备用截图至多等待约 90 毫秒，给系统调度保留少量余量。
            for seconds in (0, 0.2):
                start = time.perf_counter()
                self.assertIsNone(self.read_at(source, seconds))
                self.assertLess(time.perf_counter() - start, 0.16)
            self.assertTrue(entered.wait(timeout=0.3))
            self.assertFalse(finished.is_set())
            self.assert_frame(source, 0.4)
            self.assertFalse(finished.is_set())
            self.assertEqual([item.args for item in self.open_stream.call_args_list], [(self.window,)] * 2)
        finally:
            release.set()
        self.assertTrue(finished.wait(timeout=0.5))

    def test_repeated_start_failures_back_off_up_to_four_seconds(self):
        attempts = []

        def fail(window):
            attempts.append(self.now)
            raise RuntimeError("主采集持续不可用")

        source = self.source()
        self.open_stream.side_effect = fail
        # 间隔四分之一秒读取一次，允许重试时刻比退避期限晚一个轮询周期。
        for tick in range(85):
            self.assertIsNone(self.read_at(source, tick / 4))
        gaps = [b - a for a, b in zip(attempts, attempts[1:])]
        self.assertGreaterEqual(len(gaps), 6)
        self.assertLessEqual(gaps[0], 0.60)
        self.assertGreater(gaps[2], gaps[0])
        self.assertGreaterEqual(gaps[-1], 4)
        self.assertLessEqual(max(gaps), 4.25)


class CaptureTests(unittest.TestCase):
    def test_refresh_interval_depends_on_windows_build(self):
        window = win.Window(7, 99, "模拟", 0, 0, 6, 4)
        for version, interval in ((22631, None), (26100, 16), (26200, 16)):
            factory = Mock()
            with (self.subTest(version=version),
                  patch.dict(sys.modules, windows_capture=SimpleNamespace(WindowsCapture=factory)),
                  patch.object(wgc, "_bounds", return_value=(6, 4, 0, 0, 6, 4)),
                  patch.object(sys, "getwindowsversion", return_value=SimpleNamespace(build=version))):
                stream = wgc.Stream(window)
                stream.close()
                factory.assert_called_once_with(window_hwnd=7, cursor_capture=False,
                                                minimum_update_interval=interval)

    def test_client_pixels(self):
        pixels = np.arange(6 * 9 * 4, dtype=np.uint8).reshape(6, 9, 4)
        out = wgc._client_image(pixels, (9, 6, 1, 2, 7, 3))
        np.testing.assert_array_equal(out, pixels[2:5, 1:8, :3])
        self.assertIsNone(wgc._client_image(pixels, (10, 6, 1, 2, 7, 3)))
        full = wgc._client_image(pixels, (9, 6, -2, -1, 13, 8))
        np.testing.assert_array_equal(full, np.pad(pixels[:, :, :3], ((1, 1), (2, 2), (0, 0))))

    def test_consume_once(self):
        class Capture:
            def __init__(self, **kwargs):
                self.target = kwargs["window_hwnd"]

            def start_free_threaded(self):
                return SimpleNamespace(stop=lambda: None)

        window = win.Window(7, 99, "模拟", 0, 0, 6, 4)
        with patch.dict(sys.modules, windows_capture=SimpleNamespace(WindowsCapture=Capture)), \
                patch.object(wgc, "_bounds", return_value=(6, 4, 0, 0, 6, 4)):
            stream = wgc.Stream(window)
            self.addCleanup(stream.close)
            self.assertEqual(stream._capture.target, 7)
            self.assertFalse(stream.wait_for_frame(0))
            for i in (1, 3, 2, 3):
                frame = SimpleNamespace(frame_buffer=np.full((4, 6, 4), i, np.uint8), timespan=i)
                stream._receive(frame, None)
            self.assertTrue(stream.wait_for_frame(0))
            self.assertTrue(np.all(stream.read() == 3))
            self.assertFalse(stream.wait_for_frame(0))
            self.assertIsNone(stream.read())
            stream._receive(frame, None)
            self.assertIsNone(stream.read())
            with patch.object(wgc.time, "monotonic", return_value=-1):
                stream._receive(SimpleNamespace(timespan=4), None)
            self.assertIsNone(stream.read())
            stream.close()
            self.assertIsNone(stream.read())

    def test_session_keeps_callback_time_for_cached_frame(self):
        """缓存帧到松键后才被取走，也不能用于松键后的新一轮瞄准。"""
        binding = win.Binding(7, 99, 13, "模拟")
        window = win.Window(7, 99, binding.title, 0, 0, 6, 4, timestamp=10.21)
        source = WindowCapture()
        session = Session(binding, True)
        self.addCleanup(source.close)
        self.addCleanup(session.close)
        with patch.dict(sys.modules, windows_capture=SimpleNamespace(WindowsCapture=Mock())), \
                patch.object(wgc, "_bounds", return_value=(6, 4, 0, 0, 6, 4)), \
                patch.object(win, "identify", return_value=binding), \
                patch.object(win, "_minimized", return_value=False), \
                patch.object(win, "client_window", return_value=window), \
                patch("time.monotonic", return_value=10.0) as clock:
            self.assertIsNone(session._capture(source))
            pixels = np.full((4, 6, 4), 33, np.uint8)
            source.stream._receive(SimpleNamespace(frame_buffer=pixels, timespan=1), None)
            session._action_end = 10.1
            clock.return_value = 10.21
            result = session._capture(source)
            self.assertEqual(result.window.timestamp, 10.0)
            self.assertTrue(stale_attack(result.window))
            session._publish(result)
            self.assertIsNone(session.poll())
            source.stream._receive(SimpleNamespace(frame_buffer=pixels, timespan=2), None)
            session._publish(session._capture(source))
            fresh = session.poll()
            self.assertFalse(stale_attack(fresh.window))
            np.testing.assert_array_equal(fresh.image, pixels[:, :, :3])

    @unittest.skipUnless(os.environ.get("FFLY_WGC_TEST") == "1", "未开启本机窗口测试")
    def test_same_title_covered(self):
        """绘制两个同名、无焦点的模拟窗口，读取被挡窗口更换颜色前后的画面。"""
        win.enable_dpi()
        create = win._bind(win._user, "CreateWindowExW", wt.HWND, wt.DWORD, wt.LPCWSTR,
                           wt.LPCWSTR, wt.DWORD, ct.c_int, ct.c_int, ct.c_int, ct.c_int,
                           wt.HWND, wt.HMENU, wt.HINSTANCE, wt.LPVOID)
        destroy = win._bind(win._user, "DestroyWindow", wt.BOOL, wt.HWND)
        redraw = win._bind(win._user, "RedrawWindow", wt.BOOL, wt.HWND, wt.LPRECT, wt.HRGN, wt.UINT)
        pump = win._bind(win._user, "PeekMessageW", wt.BOOL, ct.POINTER(wt.MSG), wt.HWND,
                         wt.UINT, wt.UINT, wt.UINT)
        dispatch = win._bind(win._user, "DispatchMessageW", ct.c_ssize_t, ct.POINTER(wt.MSG))
        windows = []
        for border, color in [(0, 4), (16, 6)]:
            hwnd = create(0x08040000, "STATIC", "采集测试", 0x10CF0000 | color,
                          60 - border, 60 - border, 240 + 2 * border, 145 + 2 * border,
                          None, None, None, None)
            self.assertTrue(hwnd)
            self.addCleanup(destroy, hwnd)
            windows.append(hwnd)
            redraw(hwnd, None, None, 0x105)
            win._position(hwnd, 0, 0, 0, 0, 0, 0x13)

        target = windows[0]
        rect = wt.RECT()
        self.assertTrue(win._client_rect(target, ct.byref(rect)))
        window = win.Window(target, os.getpid(), "采集测试", 0, 0, rect.right, rect.bottom)
        stream = wgc.Stream(window)
        self.addCleanup(stream.close)
        first = None
        deadline = time.monotonic() + 3
        while time.monotonic() < deadline:
            msg = wt.MSG()
            while pump(ct.byref(msg), None, 0, 0, 1):
                dispatch(ct.byref(msg))
            redraw(target, None, None, 0x105)
            image = stream.read()
            if image is not None:
                self.assertEqual(image.shape, (rect.bottom, rect.right, 3))
                pixel = image[rect.bottom // 2, rect.right // 2]
                if first is None:
                    first = pixel.copy()
                    win._set_style(target, -16, 0x10CF0005)
                elif not np.array_equal(pixel, first):
                    return
            time.sleep(0.02)
        self.fail("未采集到被遮挡目标的颜色变化")


if __name__ == "__main__":
    unittest.main()
