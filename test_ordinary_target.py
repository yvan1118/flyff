"""离线核对已有目标栏名称，不连接游戏或操作窗口。"""

from pathlib import Path
import unittest

import cv2
import numpy as np

from target_safety import giant_name, ordinary_target


class TargetNameTests(unittest.TestCase):
    def sample(self, name):
        path = Path(".samples") / f"{name}.png"
        if not path.is_file():
            self.skipTest(f"缺少本地样本 {name}")
        image = cv2.imread(str(path))
        self.assertIsNotNone(image)
        # 保留原图宽度，缩放和右边框会影响名称相对中心的对齐。
        return image[:80].copy()

    def test_unknown_and_number_only(self):
        image = np.zeros((80, 480, 3), np.uint8)
        image[35:47, 195:310:2] = 255
        for frame in (image, image[:15], image[:, :100], image[:, :, 0], None):
            self.assertFalse(giant_name(frame, 1))
            self.assertFalse(ordinary_target(frame, 1))
        for scale in (0, -1, float("nan")):
            self.assertFalse(giant_name(image, scale))
            self.assertFalse(ordinary_target(image, scale))

    def test_known_ordinary_names(self):
        for name in ("proof_currentattack", "proof_currentattack2", "proof_speed2hit9", "battle5", "nlock1",
                     "proof_last_5", "proof_round2_6", "proof_field_2", "proof_normal_1"):
            image = self.sample(name)
            for scale in (.75, .9, 1, 1.25, 1.5, 2):
                scaled = cv2.resize(image, None, fx=scale, fy=scale)
                for margin in (0, 8):
                    with self.subTest(name=name, scale=scale, margin=margin):
                        frame = cv2.copyMakeBorder(scaled, 0, 0, 0, margin, cv2.BORDER_CONSTANT)
                        self.assertTrue(ordinary_target(frame, scale))
                        self.assertFalse(giant_name(frame, scale))

    def test_actual_mushroom_and_beetle_panel(self):
        for name in ("proof_release1", "proof_release5"):
            panel = self.sample(name)
            for scale in (.75, 1, 1.25, 1.5):
                with self.subTest(name=name, scale=scale):
                    image = cv2.resize(panel, None, fx=scale, fy=scale)
                    self.assertTrue(ordinary_target(image, scale))
                    self.assertFalse(giant_name(image, scale))

    def test_giant_still_visible_without_health_and_digits(self):
        for name in ("proof_field_9", "proof_field_10"):
            image = self.sample(name)
            image[28:] = 0
            for scale in (.75, .9, 1, 1.25, 1.5, 2):
                with self.subTest(name=name, scale=scale):
                    scaled = cv2.resize(image, None, fx=scale, fy=scale)
                    self.assertTrue(giant_name(scaled, scale))
                    self.assertFalse(ordinary_target(scaled, scale))

    def test_bright_scenery_without_target(self):
        image = self.sample("launch_3")
        self.assertFalse(giant_name(image, 1))
        self.assertFalse(ordinary_target(image, 1))

    def test_partial_name_unknown_prefix_and_extra_suffix(self):
        original = self.sample("proof_currentattack")
        giant = self.sample("proof_field_9")
        x = original.shape[1] // 2 - 63
        for i in range(4):
            with self.subTest(hidden=i):
                frame = original.copy()
                frame[7:26, x + 15 * i:x + 15 * (i + 1)] = 0
                self.assertFalse(ordinary_target(frame, 1))
        for i in (0, 4):
            with self.subTest(replace_or_append=i):
                frame = original.copy()
                frame[7:26, x + 15 * i:x + 15 * (i + 1)] = giant[7:26, x:x + 15]
                self.assertFalse(ordinary_target(frame, 1))


if __name__ == "__main__":
    unittest.main()
