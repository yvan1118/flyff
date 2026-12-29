"""使用合成画面和本地实拍验证最终点击判定，不向窗口发送输入。"""

from math import dist
from pathlib import Path
import unittest

import cv2
import numpy as np

from targets import find_targets, verified_aim


class VerifiedAimTests(unittest.TestCase):
    def test_blank_ground_and_isolated_body_have_no_fallback(self):
        frame = np.full((720, 1280, 3), (60, 96, 122), np.uint8)
        label = (645, 289)
        self.assertIsNone(verified_aim(frame, label))
        cv2.circle(frame, (645, 317), 12, (136, 65, 93), -1)
        self.assertIsNone(verified_aim(frame, label))
        for point in [(0, 0), (1279, 719), (-1, 335), (1280, 350), None]:
            self.assertIsNone(verified_aim(frame, point))

    def frame(self, name):
        path = Path(__file__).parent / ".samples" / f"{name}.png"
        if not path.is_file():
            self.skipTest(f"缺少本地实拍图 {name}")
        return cv2.imread(str(path))

    def test_confirmed_replay_aims_are_unchanged(self):
        for name, label, aim in [
            ("proof_speed2before2", (914, 496), (916, 529)),
            ("proof_evening3", (696, 342), (698, 369)),
            ("proof_prelock3", (1122, 378), (1123, 408)),
            ("launch_4", (851, 399), (846, 445)),
            ("proof_px_latest_start", (698, 221), (701, 247)),
            ("proof_compact_side_3", (583, 708), (588, 766)),
            ("proof_finalstart", (727, 368), (740, 402)),
            ("bearing_ready2", (805, 263), (810, 291)),
        ]:
            with self.subTest(frame=name):
                frame = self.frame(name)
                self.assertEqual(verified_aim(frame, label), aim)

    def test_bodies_remain_visible_at_different_scales(self):
        for name, aim in [
            ("proof_speed2before2", (916, 529)), ("proof_evening3", (698, 369)),
            ("proof_1", (825, 635)),
        ]:
            original = self.frame(name)
            for scale in (0.75, 1.25, 1.5, 2):
                with self.subTest(frame=name, scale=scale):
                    image = cv2.resize(original, None, fx=scale, fy=scale)
                    nearest = find_targets(image, scale)[0]
                    point = verified_aim(image, nearest, scale)
                    self.assertIsNotNone(point)
                    self.assertLess(dist(point, np.multiply(aim, scale)), 5 * scale)

    def test_erased_body_or_stale_label_cannot_be_clicked(self):
        for name in ("proof_speed2before2", "proof_evening3", "launch_4"):
            with self.subTest(frame=name):
                image = self.frame(name)
                x, y = find_targets(image)[0]
                self.assertIsNone(verified_aim(image, (x + 13, y)))
                image[y + 8:y + 70, x - 45:x + 45] = (46, 90, 133)
                self.assertIsNone(verified_aim(image, (x, y)))

    def test_rejects_giant_decorations_branches_and_tiny_distant_fragments(self):
        for name, label in [
            ("proof_field_1", (1571, 313)), ("proof_field_9", (818, 422)),
            ("proof_try4", (1230, 518)), ("proof_try6", (1098, 323)),
            ("bearing_ready1", (1287, 163)),
        ]:
            with self.subTest(frame=name):
                self.assertIsNone(verified_aim(self.frame(name), label))

    def test_empty_center_of_bat_is_not_an_aim_point(self):
        frame = self.frame("proof_speed2before2")
        label, original = (914, 496), (916, 529)
        cv2.circle(frame, original, 2, (46, 90, 133), -1)
        point = verified_aim(frame, label)
        self.assertIsNotNone(point)
        self.assertGreater(dist(point, original), 2)
        self.assertLessEqual(dist(point, original), 4)


if __name__ == "__main__":
    unittest.main()
