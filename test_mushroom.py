"""离线验证红蘑菇、蝠类与非目标区域的区分。"""

from math import dist
from pathlib import Path
import unittest

import cv2
import numpy as np

from targets import _mushroom_center, _mushroom_name, _oversized_body, find_targets, verified_aim


class MushroomTests(unittest.TestCase):
    def setUp(self):
        self.frame = np.full((720, 1280, 3), (50, 103, 130), np.uint8)
        self.point = (510, 280)
        self.red = (28, 67, 208)

    def test_curved_cap_aims_at_a_real_pixel(self):
        # 菌盖中心有空隙，点击应落在可见的弯曲红色区域上。
        cv2.ellipse(self.frame, (515, 325), (23, 13), 0, 0, 360, self.red, -1)
        cv2.ellipse(self.frame, (515, 325), (13, 6), 0, 0, 360, (35, 96, 116), -1)
        x, y = _mushroom_center(self.frame, self.point, 1)
        self.assertTrue(np.array_equal(self.frame[y, x], self.red))
        self.assertLess(dist((x, y), (515, 325)), 10)

    def test_red_buttons_tiny_dots_and_large_backgrounds_are_not_caps(self):
        for width, height in [(40, 21), (6, 4), (120, 120)]:
            with self.subTest(width=width, height=height):
                frame = self.frame.copy()
                frame[305:305 + height, 490:490 + width] = self.red
                self.assertIsNone(_mushroom_center(frame, self.point, 1))

    def test_body_without_monster_name_does_not_create_a_target(self):
        cv2.ellipse(self.frame, (510, 315), (20, 12), 0, 0, 360, self.red, -1)
        cv2.putText(self.frame, "P1", (500, 284), cv2.FONT_HERSHEY_SIMPLEX,
                    0.45, (255, 255, 255), 1)
        self.assertIsNotNone(_mushroom_center(self.frame, self.point, 1))
        self.assertFalse(_mushroom_name(self.frame, self.point, 1))
        self.assertEqual(find_targets(self.frame), [])

    def test_bright_decorative_rim_and_branches_block_the_click(self):
        # 用同一块红色分别模拟清晰可见、装饰菌盖和树枝间的零碎露出。
        cv2.ellipse(self.frame, (510, 315), (9, 6), 0, 0, 360, self.red, -1)
        self.assertEqual(_mushroom_center(self.frame, self.point, 1), (510, 315))
        self.frame[322:330, 495:525] = (98, 194, 232)
        self.assertIsNone(_mushroom_center(self.frame, self.point, 1))
        self.frame[300:330, 495:525] = (220, 190, 90)
        cv2.ellipse(self.frame, (510, 315), (9, 6), 0, 0, 360, self.red, -1)
        self.assertIsNone(_mushroom_center(self.frame, self.point, 1))

    def test_large_blue_or_red_body_blocks_attack(self):
        for color in ((172, 59, 32), self.red):
            with self.subTest(color=color):
                image = self.frame.copy()
                cv2.ellipse(image, self.point, (9, 8), 0, 0, 360, color, -1)
                self.assertFalse(_oversized_body(image, self.point, 1))
                cv2.ellipse(image, self.point, (67, 45), 0, 0, 360, color, -1)
                self.assertTrue(_oversized_body(image, self.point, 1))


class RecordedMushroomTests(unittest.TestCase):
    def test_nearest_two_caps_not_lost_to_pose_or_size(self):
        original = self.frame("proof_ground_final_start")
        for scale in (.75, 1, 1.25, 1.5, 2):
            image = cv2.resize(original, None, fx=scale, fy=scale)
            points = find_targets(image, scale)
            self.assertGreaterEqual(len(points), 3)
            for p, aim in zip(points, [(1188, 464), (699, 482), (893, 293)]):
                self.assertLess(dist(verified_aim(image, p, scale), np.multiply(aim, scale)), 6 * scale)
        original[495:567, 1136:1201] = (53, 113, 138)
        self.assertIsNone(verified_aim(original, (1168, 437)))

    def frame(self, name):
        path = Path(__file__).parent / ".samples" / f"{name}.png"
        if not path.exists():
            self.skipTest(f"本地没有实拍图 {name}")
        return cv2.imread(str(path))

    def test_nearest_red_cap_across_scales(self):
        # 四个姿势中，名字到菌盖的间距不同，固定向下点 28 像素会漏掉部分怪物。
        for number, name, cap in [
            (1, (859, 406), (852, 431)), (2, (823, 390), (826, 409)),
            (3, (851, 399), (845, 445)), (4, (851, 399), (846, 445)),
        ]:
            image = self.frame(f"launch_{number}")
            for scale in (0.75, 1, 1.25, 1.5, 2):
                with self.subTest(number=number, scale=scale):
                    resized = cv2.resize(image, None, fx=scale, fy=scale)
                    points = find_targets(resized, scale)
                    self.assertTrue(points)
                    self.assertLess(dist(points[0], np.multiply(name, scale)), 3 * scale)
                    self.assertTrue(_mushroom_name(resized, points[0], scale))
                    click = verified_aim(resized, points[0], scale)
                    self.assertLess(dist(click, np.multiply(cap, scale)), 7 * scale)

    def test_hidden_cap_and_matching_ui_label_are_ignored(self):
        image = self.frame("launch_1")
        label = (859, 406)
        self.assertIn(label, find_targets(image))
        image[106:185, 60:160] = image[396:475, 810:910]
        image[415:475, 820:900] = (53, 113, 138)
        points = find_targets(image)
        self.assertNotIn(label, points)
        self.assertFalse(any(x < 200 and y < 190 for x, y in points))

    def test_original_bat_and_blocked_scene(self):
        image = self.frame("near1b")
        nearest = find_targets(image)[0]
        self.assertEqual(nearest, (662, 462))
        self.assertFalse(_mushroom_name(image, nearest, 1))
        self.assertEqual(verified_aim(image, nearest), (663, 482))
        self.assertEqual(find_targets(self.frame("blocked")), [(329, 574)])

    def test_nearest_mushroom_before_bat_with_gold_marker(self):
        # 第二帧的金色标记粘在大独眼蝠名字上，树上仍能看见另外三处被挡住的名字。
        for frame, cap, bat in [
            ("proof_1", (825, 635), (1470, 380)), ("proof_2", (818, 644), (1469, 383)),
        ]:
            original = self.frame(frame)
            for scale in (0.75, 1, 1.25, 1.5):
                with self.subTest(frame=frame, scale=scale):
                    image = cv2.resize(original, None, fx=scale, fy=scale)
                    points = find_targets(image, scale)
                    self.assertEqual(len(points), 2)
                    for point, body in zip(points, (cap, bat)):
                        click = verified_aim(image, point, scale)
                        self.assertLess(dist(click, np.multiply(body, scale)), 7 * scale)

    def test_obstructed_mushroom_and_decorative_cap_are_skipped(self):
        for frame, blocked, visible in [
            ("proof_try4", (1230, 518), (1057, 243)),
            ("proof_try6", (1098, 323), (962, 504)),
        ]:
            with self.subTest(frame=frame):
                image = self.frame(frame)
                self.assertTrue(_mushroom_name(image, blocked, 1))
                points = find_targets(image)
                self.assertNotIn(blocked, points)
                self.assertEqual(points[0], visible)

    def test_giant_mushroom_with_or_without_damage_numbers_is_never_selected(self):
        # 包括独占场景、伤害数字遮字、与角色重叠和倒地后的巨怪。
        for frame, giant in [
            ("proof_field_1", (1571, 313)), ("proof_field_6", (1185, 280)),
            ("proof_field_7", (690, 305)), ("proof_field_8", (361, 456)),
            ("proof_field_9", (818, 422)), ("proof_field_10", (836, 423)),
            ("proof_down", (910, 560)),
        ]:
            original = self.frame(frame)
            for scale in (0.75, 1, 1.25, 1.5, 2):
                with self.subTest(frame=frame, scale=scale):
                    image = cv2.resize(original, None, fx=scale, fy=scale)
                    points = find_targets(image, scale)
                    for point in points:
                        self.assertGreater(dist(point, np.multiply(giant, scale)), 110 * scale)
                    if scale == 1 and frame != "proof_field_6":
                        self.assertTrue(points)

    def test_normal_name_over_blue_giant_is_rejected(self):
        # 普通怪物恰好被巨型怪物挡住时，名字和紫色局部都可能通过初筛。
        image = self.frame("proof_field_1")
        bat = self.frame("proof_1")
        image[305:321, 1542:1600] = bat[346:362, 1445:1503]
        self.assertFalse(any(abs(x - 1571) < 80 for x, y in find_targets(image)))


if __name__ == "__main__":
    unittest.main()
