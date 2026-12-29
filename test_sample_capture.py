"""验收游戏视口裁剪、去重、文件落盘和绑定失效保护。"""

import json
import os
from pathlib import Path
import tempfile
import threading
import unittest
from unittest.mock import Mock, patch

import cv2
import numpy as np

import sample_capture as capture


class SampleTests(unittest.TestCase):
    def setUp(self):
        folder = capture.ROOT / "build"
        capture.check_drive(folder)
        folder.mkdir(exist_ok=True)
        tmp = tempfile.TemporaryDirectory(dir=folder)
        self.addCleanup(tmp.cleanup)
        self.folder = Path(tmp.name) / "采集"
        self.image = np.zeros((855, 1920, 3), np.uint8)

    def test_lossless_and_dedup(self):
        batch = capture.Batch(self.folder)
        self.image[30:36, 1000:1030] = (123, 212, 32)
        self.assertTrue(batch.save(self.image, 1., 0))
        self.assertFalse(batch.save(self.image.copy(), 1., 1))
        self.assertEqual((batch.count, batch.skipped), (1, 1))
        row = json.loads((batch.folder / "采集清单.jsonl").read_text(encoding="utf8"))
        self.assertEqual([row["宽"], row["高"]], [1920, 855])
        stored = np.fromfile(batch.folder / row["文件"], np.uint8)
        np.testing.assert_array_equal(cv2.imdecode(stored, cv2.IMREAD_COLOR), self.image)
        self.assertFalse(list(batch.folder.glob("*.tmp")))

    def test_edge_and_body_motion(self):
        empty = capture.fingerprint(self.image)
        for x, y in [(0, 400), (1900, 400), (940, 0), (930, 750), (920, 480)]:
            changed = self.image.copy()
            changed[y:y+20, x:x+20] = 170
            self.assertFalse(capture.similar(empty, capture.fingerprint(changed)), (x, y))
        self.image[80:90, -160:-110] = 140
        self.assertTrue(capture.similar(empty, capture.fingerprint(self.image)))

    def test_missing_hud_and_system_drive(self):
        self.assertIsNone(capture.viewport(self.image))
        with self.assertRaises(OSError):
            capture.check_drive(Path(os.environ["SystemRoot"]))

    def test_real_viewport(self):
        path = capture.ROOT / ".samples" / "chain_H000.png"
        if not path.is_file():
            self.skipTest("当前工作区没有本地游戏回放")
        original = cv2.imdecode(np.fromfile(path, np.uint8), cv2.IMREAD_COLOR)
        full = cv2.copyMakeBorder(original, 177, 0, 0, 0, cv2.BORDER_CONSTANT)
        image, scale = capture.viewport(full)
        self.assertEqual(scale, 1.)
        np.testing.assert_array_equal(image, original)
        side = cv2.copyMakeBorder(full, 0, 0, 0, 300, cv2.BORDER_CONSTANT)
        self.assertIsNone(capture.viewport(side))

    def test_low_space(self):
        batch = capture.Batch(self.folder)
        with patch.object(capture.shutil, "disk_usage", return_value=Mock(free=1)):
            with self.assertRaisesRegex(OSError, "磁盘"):
                batch.save(self.image, 1., 0.)
        self.assertFalse(list(batch.folder.iterdir()))

    def test_window_switch_during_frame(self):
        binding = capture.game.Binding(12, 23, 34, "测试窗口")
        stream = Mock(closed=False)
        stream.read_timed.return_value = (0., self.image)
        with (patch.object(capture.game, "identify", side_effect=[binding, None, None]),
              patch.object(capture.game, "client_window", return_value=Mock()),
              patch.object(capture, "Stream", return_value=stream),
              patch.object(capture, "viewport", return_value=(self.image, 1.))):
            batch, state = capture.collect(binding, self.folder, threading.Event(), Mock(), duration=4)
        stream.close.assert_called_once()
        self.assertIn("窗口已变化", state)
        self.assertEqual(batch.count, 0)
        self.assertFalse(list(batch.folder.iterdir()))


if __name__ == "__main__":
    unittest.main()
