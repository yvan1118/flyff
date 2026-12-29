"""只使用离线画面验证快捷栏空格判定。"""

from pathlib import Path
import unittest

import cv2
import numpy as np

from food_slot import combo_slot, empty_slot, slot_point


class FoodSlotTests(unittest.TestCase):
    def test_unknown(self):
        for frame in (None, np.zeros((100, 120, 3), np.uint8),
                      np.full((400, 900, 3), 30, np.uint8),
                      np.random.default_rng(3).integers(0, 255, (400, 900, 3), np.uint8)):
            self.assertFalse(empty_slot(frame, 1, "1"))

    def game_bar(self):
        path = Path(__file__).parent / ".samples" / "idle.png"
        if not path.is_file():
            self.skipTest("当前目录未保留组合快捷栏截图")
        image = cv2.imread(str(path))
        return image[-200:, -700:].copy()

    def test_combo_positions_and_empty_slots(self):
        image = self.game_bar()
        for scale in (.75, 1, 1.25, 1.5, 2):
            resized = cv2.resize(image, None, fx=scale, fy=scale)
            for pad in (0, 8, 16):
                frame = cv2.copyMakeBorder(resized, 0, pad, 0, pad, cv2.BORDER_CONSTANT)
                for prefix, y in (("Ctrl", 75), ("Alt", 115)):
                    for i, digit in enumerate("1234567890"):
                        key = f"{prefix}+{digit}"
                        with self.subTest(key=key, scale=scale, pad=pad):
                            x = 206 + i * 36
                            point, empty = combo_slot(frame, scale, key)
                            self.assertTrue(empty)
                            self.assertAlmostEqual(point[0], x * scale, delta=2)
                            self.assertAlmostEqual(point[1], y * scale, delta=2)

    def test_combo_respects_modifier_and_column(self):
        image = self.game_bar()
        # 使用实拍数字栏中的有物品格，模拟把同一图标放上组合栏，保留该格键名。
        self.assertFalse(empty_slot(image, 1, "1"))
        for prefix, y in (("Ctrl", 75), ("Alt", 115)):
            for i in (0, 5, 9):
                frame = image.copy()
                x = 206 + i * 36
                frame[y-7:y+15, x-15:x+15] = image[-51:-29, -632:-602]
                digit = "1234567890"[i]
                self.assertEqual(combo_slot(frame, 1, prefix + "+" + digit), ((x, y), False))
                self.assertFalse(empty_slot(frame, 1, prefix + "+" + digit))
                other = "Alt" if prefix == "Ctrl" else "Ctrl"
                self.assertTrue(empty_slot(frame, 1, other + "+" + digit))
                self.assertTrue(empty_slot(frame, 1, prefix + "+2"))

    def test_combo_rejects_unknown_or_covered_bar(self):
        image = self.game_bar()
        for key in ("", None, "F1", "1", "Ctrl+11", "Shift+1", "Alt+Ctrl+1", "Alt+"):
            self.assertIsNone(slot_point(image, 1, key))
        for bad in (None, image[:50], image[:, :50], np.zeros_like(image),
                    np.random.default_rng(3).integers(0, 255, image.shape, np.uint8)):
            self.assertIsNone(combo_slot(bad, 1, "Ctrl+1"))
        for rows, columns in ((slice(58, 67), slice(190, 216)),
                              (slice(67, 92), slice(187, 193)),
                              (slice(67, 90), slice(192, 221))):
            frame = image.copy()
            frame[rows, columns] = 0
            self.assertIsNone(slot_point(frame, 1, "Ctrl+1"))
        # 快捷栏折叠或挪动后，不能根据行高把 Alt 当成 Ctrl。
        frame = image.copy()
        frame[56:94] = image[96:134]
        self.assertIsNone(slot_point(frame, 1, "Ctrl+1"))

    def test_local_samples(self):
        samples = Path(__file__).parent / ".samples"
        empty = ("proof_town", "proof_town2", "proof_field_10", "proof_down")
        occupied = ("proof_field_7", "proof_field_8", "proof_final_1", "idle")
        if not all((samples / f"{n}.png").is_file() for n in (*empty, *occupied)):
            self.skipTest("当前目录未保留食物栏截图")
        for name in (*empty, *occupied):
            image = cv2.imread(str(samples / f"{name}.png"))
            for key in ("", "F1", "11", None):
                self.assertFalse(empty_slot(image, 1, key))
            for scale in (0.75, 1, 1.25, 1.5, 2):
                scaled = cv2.resize(image[-140:, -800:], None, fx=scale, fy=scale)
                for pad in (0, 8, 16):
                    with self.subTest(name=name, scale=scale, pad=pad):
                        frame = cv2.copyMakeBorder(scaled, 0, pad, 0, pad, cv2.BORDER_CONSTANT)
                        self.assertEqual(empty_slot(frame, scale, "1"), name in empty)
                        self.assertFalse(empty_slot(frame, scale, "2"))
                        self.assertFalse(empty_slot(frame, scale, "3"))
                        self.assertTrue(empty_slot(frame, scale, "0"))


if __name__ == "__main__":
    unittest.main()
