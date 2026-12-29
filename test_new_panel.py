"""实拍目标栏回放和危险名称拦截测试，不读游戏窗口。"""

from pathlib import Path
import unittest

import cv2
import numpy as np

from target_safety import _LETTERS, _glyph, dangerous_target, giant_name, ordinary_target


_BATCHES = ("171108", "172245", "172619")
_SCALES = (.75, .9, 1, 1.25, 1.5, 2)


class NewPanelTests(unittest.TestCase):
    def frame(self, batch, number):
        folder = Path(__file__).resolve().parent / "采集素材"
        name = f"*_{_BATCHES[batch - 1]}_*/play_*_{number:04d}.png"
        path = next(folder.glob(name), None)
        if path is None:
            self.skipTest(f"缺少第 {batch} 批第 {number} 张实拍原图")
        image = cv2.imdecode(np.fromfile(path, np.uint8), cv2.IMREAD_COLOR)
        self.assertIsNotNone(image)
        return image[:80]

    def test_recorded_ordinary_names(self):
        # 含目标栏黄字、主动怪红字、正面及被背景干扰的笔画。
        cases = (
            (1, 74, "邪精灵杂役"), (1, 104, "邪精灵杂役"),
            (1, 128, "邪精灵随从"), (1, 148, "邪精灵随从"),
            (1, 184, "邪精灵首领"), (1, 293, "邪精灵首领"),
            (1, 364, "迪米"), (1, 430, "恶棍迪米"), (1, 512, "坏蛋迪米"),
            (2, 2, "小蓝纹海马"), (2, 11, "小蓝纹海马"), (2, 96, "蓝纹海马"),
            (2, 98, "大蓝纹海马"), (2, 121, "大蓝纹海马"),
            (3, 38, "山岭剑龙"), (3, 39, "小山岭剑龙"),
            (3, 59, "小山岭剑龙"), (3, 95, "大山岭剑龙"),
        )
        for batch, index, name in cases:
            image = self.frame(batch, index)
            for scale in _SCALES:
                scaled = cv2.resize(image, None, fx=scale, fy=scale)
                for padding in (0, 8):
                    with self.subTest(name=name, index=index, scale=scale, padding=padding):
                        frame = cv2.copyMakeBorder(scaled, 0, 0, 0, padding, cv2.BORDER_CONSTANT)
                        self.assertTrue(ordinary_target(frame, scale))
                        self.assertFalse(dangerous_target(frame, scale))

    def test_red_giant_without_numbers(self):
        for batch, index in ((2, 116), (3, 44)):
            image = self.frame(batch, index)
            image[28:] = 0
            for scale in _SCALES:
                with self.subTest(batch=batch, scale=scale):
                    frame = cv2.resize(image, None, fx=scale, fy=scale)
                    self.assertTrue(giant_name(frame, scale))
                    self.assertTrue(dangerous_target(frame, scale))
                    self.assertFalse(ordinary_target(frame, scale))

    def test_activity_and_guide(self):
        for batch, index in ((1, 71), (2, 20), (2, 119)):
            image = self.frame(batch, index)
            for scale in _SCALES:
                frame = cv2.resize(image, None, fx=scale, fy=scale)
                self.assertFalse(ordinary_target(frame, scale))

    def test_king_and_unknown_names(self):
        # 没有王的实拍锁定栏，用独立构造的王字验证前缀、陌生字和附加字均被拒绝。
        letters = dict(_LETTERS)
        letters["王"] = _glyph(0, 0, 8190, 192, 192, 192, 192, 4092, 192, 192, 192, 192, 16383, 0, 0)
        for color in ((0, 0, 255), (94, 201, 231)):
            for name in ("邪精灵", "邪精灵王", "邪精灵首", "邪精灵首王", "邪精灵杂役王",
                         "山岭剑龙王", "蓝纹海马王", "迪米王", "王迪米", "坏迪米"):
                frame = np.zeros((80, 480, 3), dtype=np.uint8)
                for index, ch in enumerate(name):
                    left = 177 + index * 15
                    frame[9:24, left:left+15] = letters[ch][:, :, None] * color
                with self.subTest(name=name, color=color):
                    self.assertFalse(ordinary_target(frame, 1))


if __name__ == "__main__":
    unittest.main()
