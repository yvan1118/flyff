"""使用合成地形验证巡逻的方向、步长和障碍物约束。"""

from math import cos, hypot, radians, sin
import unittest
from unittest.mock import patch

import cv2
import numpy as np

from patrol_ground import ground_point


class PatrolGroundTests(unittest.TestCase):
    def setUp(self):
        self.image = np.full((860, 1440, 3), [60, 115, 145], np.uint8)
        self.cx, self.cy = 720, 498

    def test_projected_step_limits_and_heading(self):
        for scale, step in [(0.8, 110), (1, 155), (1.25, 195), (1.5, 500)]:
            image = cv2.resize(self.image, None, fx=scale, fy=scale)
            height, width = image.shape[:2]
            for angle in range(0, 360, 45):
                with self.subTest(scale=scale, step=step, angle=angle):
                    ux, uy = cos(radians(angle)), sin(radians(angle))
                    point = ground_point(image, scale, (ux, uy), step)
                    self.assertIsNotNone(point)
                    x, y = point
                    self.assertTrue(0 <= x < width and 0 <= y < height)
                    dx = x - width // 2
                    dy = y - (height // 2 + round(68 * scale))
                    distance = hypot(dx, dy / 0.70)
                    self.assertLessEqual(distance, min(step, 195) * scale)
                    self.assertGreater(distance, 0.75 * min(step, 195) * scale)
                    self.assertGreaterEqual(dx * ux + dy * uy, cos(radians(35)) * hypot(dx, dy))

    def test_no_click_through_wall_tree_or_rock(self):
        for color in [[28, 102, 135], [125, 137, 140], [150, 127, 93], [20, 70, 200]]:
            with self.subTest(color=color):
                image = self.image.copy()
                image[:, self.cx + 52:self.cx + 76] = color
                self.assertIsNone(ground_point(image, 1, (1, 0), 155))
                self.assertIsNotNone(ground_point(image, 1, (-1, 0), 155))
        self.image[self.cy - 65:self.cy - 45] = [60, 60, 60]
        self.assertIsNone(ground_point(self.image, 1, (0, -1), 155))

    def test_shorter_step_stays_clear_of_item(self):
        item = self.cx + 155, self.cy
        cv2.circle(self.image, item, 12, (255, 255, 255), -1)
        x, y = ground_point(self.image, 1, (1, 0), 155)
        self.assertEqual(y, self.cy)
        self.assertLess(x, item[0] - 20)
        self.assertGreater(x, self.cx + 110)

    def test_nearby_monster_is_avoided(self):
        name = self.cx + 145, self.cy - 26
        with patch("patrol_ground.find_targets", return_value=[name]):
            x, y = ground_point(self.image, 1, (1, 0), 155)
        self.assertGreater(hypot(x - name[0], y - self.cy), 60)
        self.assertLessEqual(abs(y - self.cy), 0.70 * (x - self.cx))

    def test_terrain_obscured_or_overlapping_shortcut_bar(self):
        self.image[:, :] = [42, 117, 68]
        self.assertIsNotNone(ground_point(self.image, 1, (1, 0), 155))
        self.assertIsNone(ground_point(self.image[:505], 1, (0, 1), 155))
        self.image[395:600, 605:835] = [140, 130, 89]
        self.assertIsNone(ground_point(self.image, 1, (1, 0), 155))

    def test_dusk_soil_and_obstacles_in_dim_light(self):
        # 模拟同一片空地的光照逐渐变暗，土路仍有细微纹理。
        rng = np.random.default_rng(19)
        texture = cv2.resize(rng.normal(0, 8, (430, 720)), (1440, 860))
        for soil in ([59, 78, 98], [61, 74, 95], [58, 70, 89]):
            with self.subTest(soil=soil):
                image = np.clip(texture[:, :, None] + soil, 0, 255).astype(np.uint8)
                for direction in [(-1, 0), (1, 0), (0, 1), (0, -1)]:
                    self.assertIsNotNone(ground_point(image, 1, direction, 155))
                for wall in ([28, 102, 135], [110, 119, 126], [130, 112, 81]):
                    image[:, self.cx + 52:self.cx + 76] = wall
                    self.assertIsNone(ground_point(image, 1, (1, 0), 155))

    def test_dusk_color_alone_is_not_enough(self):
        self.image[:] = [61, 74, 95]
        self.assertIsNone(ground_point(self.image, 1, (1, 0), 155))
        # 局部暗色纹理不足以说明整个场景进入傍晚。
        self.image[:] = [60, 115, 145]
        texture = cv2.resize(np.random.default_rng(7).normal(0, 8, (430, 15)), (30, 860))
        self.image[:, self.cx + 52:self.cx + 82] = texture[:, :, None] + [61, 74, 95]
        self.assertIsNone(ground_point(self.image, 1, (1, 0), 155))

    def test_invalid_parameters(self):
        for scale, direction, step in [
            (0, (1, 0), 155), (1, (0, 0), 155), (1, (1, float("nan")), 155),
            (1, (1, 0), -5), (1, (1, 0), float("inf")),
        ]:
            self.assertIsNone(ground_point(self.image, scale, direction, step))
        self.assertIsNone(ground_point(self.image[:160, :320], 1, (1, 0), 155))


if __name__ == "__main__":
    unittest.main()
