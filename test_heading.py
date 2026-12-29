"""只用合成图形与本地游戏截图验证小地图方向。"""

from math import atan2, cos, degrees, hypot, radians, sin
from pathlib import Path
import unittest

import cv2
import numpy as np

from heading import heading


def sketch(angle=0, marker=True, ring=True, grey=True):
    """独立绘制两块三角形，白翼在镜头朝向的左边。"""
    image = np.full((232, 320, 3), (124, 205, 240), np.uint8)
    center = (230, 113)
    if ring:
        cv2.circle(image, center, 75, (16, 18, 20), 2)
        cv2.circle(image, center, 86, (80, 166, 198), 2)
    if marker:
        theta = radians(angle)
        forward = np.array([cos(theta), sin(theta)])
        right = np.array([-sin(theta), cos(theta)])
        origin = center + 2 * forward + (0, 3)
        for side, color in [(1, (166, 145, 150)), (-1, (251, 251, 255))]:
            if side == 1 and not grey:
                continue
            triangle = [origin + 15 * forward, origin, origin - 10 * forward + side * 7.5 * right]
            cv2.fillConvexPoly(image, np.rint(triangle).astype(np.int32), color)
    return image


class HeadingTests(unittest.TestCase):
    def assert_direction(self, vector, expected):
        self.assertIsNotNone(vector)
        x, y = vector
        self.assertAlmostEqual(hypot(x, y), 1.0)
        diff = (degrees(atan2(y, x)) - expected + 180) % 360 - 180
        self.assertLessEqual(abs(diff), 10, (vector, expected))

    def test_all_quadrants(self):
        for angle in range(0, 360, 5):
            with self.subTest(angle=angle):
                self.assert_direction(heading(sketch(angle), 1), angle)

    def test_reject_missing_ring_or_wing_and_other_symbols(self):
        dot = sketch(marker=False)
        cv2.circle(dot, (230, 113), 4, (255, 255, 255), -1)
        for patch in (dot, sketch(marker=False), sketch(grey=False), sketch(ring=False),
                      np.zeros_like(dot), np.full_like(dot, 255)):
            self.assertIsNone(heading(patch, 1))

    def test_incomplete_or_invalid_input(self):
        image = sketch()
        for patch in (None, image[:150], image[:, -120:], image[:, :, 0], image[:, :, :2]):
            self.assertIsNone(heading(patch, 1))
        for scale in (0, -1, float("nan"), float("inf")):
            self.assertIsNone(heading(image, scale))

    def sample(self, name):
        path = Path(".samples") / f"{name}.png"
        if not path.is_file():
            self.skipTest(f"本地没有样本 {name}")
        frame = cv2.imread(str(path))
        self.assertIsNotNone(frame)
        return frame

    def test_right_step_and_camera_turn(self):
        for name in ("patrol_before", "patrol_right"):
            direction = heading(self.sample(name), 1)
            self.assert_direction(direction, 245)
            # 实拍向角色右侧点地后，地图位移为 (+2, -1)，可核对箭头朝向和坐标符号。
            x, y = direction
            self.assertGreater((-2 * y - x) / hypot(2, 1), cos(radians(8)))
        self.assert_direction(heading(self.sample("patrol_turned"), 1), 160)
        self.assert_direction(heading(self.sample("patrol_home"), 1), 220)

    def test_map_edge_and_scaling(self):
        for name, angle in (("patrol_right", 245), ("patrol_turned", 160), ("near1a", 165)):
            corner = self.sample(name)[:240, -240:]
            for scale in (0.75, 0.8, 1, 1.25, 1.5, 2):
                resized = cv2.resize(corner, None, fx=scale, fy=scale)
                for margin in range(9):
                    with self.subTest(sample=name, scale=scale, margin=margin):
                        image = cv2.copyMakeBorder(resized, 0, 0, 0, margin, cv2.BORDER_CONSTANT)
                        self.assert_direction(heading(image, scale), angle)


if __name__ == "__main__":
    unittest.main()
