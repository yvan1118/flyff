"""离线验证象牙甲虫选怪、实体点击及相似颜色干扰。"""

from dataclasses import replace
from math import dist
from pathlib import Path
import unittest

import cv2
import numpy as np

from targets import _beetle_center, _beetle_name, verified_aim, find_targets, tracked_aims
from yolo_tracker import Track
from hover_outline import hover_patch, outlined


class BeetleTests(unittest.TestCase):
    def test_body_requires_wings_and_name(self):
        frame = np.full((720, 1280, 3), (48, 96, 155), np.uint8)
        point = (606, 275)
        cv2.ellipse(frame, (611, 307), (18, 12), 0, 0, 360, (200, 160, 120), -1)
        self.assertIsNone(_beetle_center(frame, point, 1))
        cv2.ellipse(frame, (601, 306), (8, 5), 0, 0, 360, (182, 168, 157), -1)
        self.assertIsNotNone(_beetle_center(frame, point, 1))
        self.assertFalse(_beetle_name(frame, point, 1))
        self.assertEqual(find_targets(frame), [])


class RecordedBeetleTests(unittest.TestCase):
    def test_grass_does_not_merge_with_beetle_text(self):
        track = Track(2, (1122, 425, 1166, 458), .71, 1, 3, 0, 0)
        for i in (3, 6, 9):
            path = Path(f".samples/beetle_grass_{i:04}.jpg")
            if not path.exists():
                self.skipTest("缺少草地甲虫实拍")
            image = cv2.imread(str(path))
            aims = tracked_aims(image, (track,), 1)
            self.assertIn((1143, 419), aims)
            self.assertLess(dist(aims[(1143, 419)][0], (1140, 438)), 4)
            # 去掉怪名或去掉甲壳，原模型框均不能单独启动攻击。
            for upper, lower in ((408, 426), (426, 463)):
                masked = image.copy()
                masked[upper:lower, 1100:1188] = image[upper:lower, 1000:1088]
                self.assertFalse(tracked_aims(masked, (track,), 1))

    def frame(self, name):
        path = Path(__file__).parent / ".samples" / f"{name}.png"
        if not path.is_file():
            self.skipTest(f"本地没有实拍图 {name}")
        return cv2.imread(str(path))

    def test_closed_wings_and_night_shell_need_independent_confirmation(self):
        for name, label, box in (
                ("chain_pre", (633, 460), (613, 468, 664, 517)),
                ("chain_pre", (1480, 101), (1445, 113, 1499, 155)),
                ("chain_field004", (872, 470), (850, 477, 899, 530)),
                ("chain_field033", (444, 369), (426, 380, 479, 422))):
            with self.subTest(name=name, label=label):
                image = self.frame(name)
                track = Track(2, box, .91, 1, 3, 0, 0)
                self.assertIn(label, tracked_aims(image, (track,), 1))
                for bad in (replace(track, hits=1), replace(track, cls=0), replace(track, confidence=.32)):
                    self.assertFalse(tracked_aims(image, (bad,), 1))
                x, y = label
                image[y+7:y+82, x-50:x+51] = (60, 55, 47)
                self.assertFalse(tracked_aims(image, (track,), 1))

    def test_blue_spill_outside_beetle_box_still_blocks(self):
        image = self.frame("chain_field004")
        track = Track(2, (850, 477, 899, 530), .95, 1, 3, 0, 0)
        image[464:531, 910:924] = (153, 74, 42)
        self.assertFalse(tracked_aims(image, (track,), 1))

    def test_night_cap_next_to_beetle(self):
        image = self.frame("chain_field033")
        cap = Track(3, (1051, 360, 1133, 427), .80, 0, 4, 0, 0)
        insect = Track(2, (426, 380, 479, 422), .85, 1, 4, 0, 0)
        self.assertEqual(set(tracked_aims(image, (cap, insect), 1)), {(444, 369), (1095, 346)})
        image[355:431, 1030:1150] = (40, 50, 60)
        self.assertFalse(tracked_aims(image, (cap,), 1))

    def test_new_shell_highlight_requires_same_body_and_surrounding_light(self):
        plain = self.frame("chain_A014")
        for n, x, y in ((16, 575, 384), (17, 575, 384), (18, 1185, 122),
                        (26, 575, 384), (27, 575, 384), (28, 1184, 122)):
            with self.subTest(frame=n):
                lit = self.frame(f"chain_A{n:03}")
                point = x, y
                before = hover_patch(plain, point, 1)
                self.assertTrue(outlined(lit, point, before=before))
                self.assertFalse(outlined(plain, point, before=hover_patch(lit, point, 1)))
                self.assertFalse(outlined(plain, point, before=before))
                for other in ((x - 28, y), (x + 28, y), (x, y + 29)):
                    self.assertFalse(outlined(lit, other, before=hover_patch(plain, other, 1)))

    def test_small_beetle_is_nearest_across_scales(self):
        for name, body in [
            ("proof_evening", (702, 611)), ("proof_evening2", (701, 371)),
            ("proof_evening3", (698, 369)),
        ]:
            image = self.frame(name)
            for scale in (0.65, 0.75, 1, 1.1, 1.25, 1.5, 2):
                with self.subTest(frame=name, scale=scale):
                    resized = cv2.resize(image, None, fx=scale, fy=scale)
                    nearest = find_targets(resized, scale)[0]
                    self.assertTrue(_beetle_name(resized, nearest, scale))
                    click = verified_aim(resized, nearest, scale)
                    self.assertLess(dist(click, np.multiply(body, scale)), 6 * scale)

    def test_normal_beetle_and_both_mushroom_poses(self):
        image = self.frame("proof_evening")
        points = find_targets(image)
        self.assertIn((229, 456), points)
        self.assertLess(dist(verified_aim(image, (229, 456)), (242, 491)), 9)
        for name in ("proof_evening2", "proof_evening3"):
            targets = find_targets(self.frame(name))
            self.assertIn((958, 223), targets)
            self.assertIn((531, 213), targets)

    def test_hidden_body_and_detached_giant_prefix_are_skipped(self):
        frame = self.frame("proof_evening")
        # 保留普通象牙甲虫的名字与身体，在左侧叠加实拍巨型前缀。
        giant = self.frame("proof_field_1")
        frame[451:462, 177:201] = giant[308:319, 1541:1565]
        self.assertFalse(_beetle_name(frame, (229, 456), 1))
        # 小甲虫只剩名字，蓝绿树丛覆盖身体。
        frame[586:649, 650:737] = (168, 158, 85)
        points = find_targets(frame)
        self.assertNotIn((229, 456), points)
        self.assertNotIn((693, 578), points)


if __name__ == "__main__":
    unittest.main()
