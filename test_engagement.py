"""验证地图位移投影、固定起点和追怪半径。"""

from math import cos, hypot, radians, sin
from pathlib import Path
import unittest

from engagement import ground_in_range, in_range, screen_to_map


class EngagementTests(unittest.TestCase):
    shape = (855, 1920, 3)
    north = (0, -1)

    def test_origin_and_right_vector_rotate_with_camera(self):
        for angle in range(0, 360, 15):
            x, y = cos(radians(angle)), sin(radians(angle))
            self.assertEqual(screen_to_map((960, 440), self.shape, 1, (x, y)), (0, 0))
            dx, dy = screen_to_map((1115, 440), self.shape, 1, (x, y))
            self.assertAlmostEqual(dx, -y * 155 / 70)
            self.assertAlmostEqual(dy, x * 155 / 70)
            fx, fy = screen_to_map((960, 340), self.shape, 1, (x, y))
            self.assertGreater(fx * x + fy * y, 0)
            self.assertAlmostEqual(fx * y - fy * x, 0)

    def test_perspective_and_scaled_viewports(self):
        far = screen_to_map((1160, 260), self.shape, 1, self.north)
        near = screen_to_map((1160, 620), self.shape, 1, self.north)
        self.assertGreater(far[0], near[0])
        self.assertGreater(-far[1], near[1])
        self.assertGreater(near[1], 0)
        # 距画面中心相同像素的点在较矮的视口中更接近远端。
        short = screen_to_map((1160, 133), (600, 1920), 1, self.north)
        self.assertGreater(hypot(*short), hypot(*far))
        for scale in (0.75, 1, 1.25, 2):
            shape = (round(800 * scale), round(1600 * scale))
            point = (1000 * scale, 233 * scale)
            value = screen_to_map(point, shape, scale, self.north)
            self.assertEqual(value, screen_to_map((1000, 233), (800, 1600), 1, self.north))

    def test_near_edge_only_inward_target_is_accepted(self):
        for radius in (8, 16, 24):
            position = (radius - 1, 0)
            for forward, inside, outside in [
                (self.north, (805, 440), (1115, 440)),
                ((0, 1), (1115, 440), (805, 440)),
            ]:
                self.assertTrue(in_range(inside, self.shape, 1, forward, position, radius))
                self.assertFalse(in_range(outside, self.shape, 1, forward, position, radius))

    def test_margin_rejects_borderline_and_diagonal_targets(self):
        # 预计终点距启动点 7 个像素，加上估计误差将超过 8。
        self.assertFalse(in_range((1100, 440), self.shape, 1, self.north, (5, 0), 8))
        self.assertTrue(in_range((1100, 440), self.shape, 1, self.north, (3, 0), 8))
        self.assertFalse(in_range((1100, 440), self.shape, 1, self.north, (3, 6), 8))

    def test_unknown_heading_uses_worst_direction(self):
        self.assertIsNone(screen_to_map((805, 440), self.shape, 1, None))
        self.assertTrue(in_range((805, 440), self.shape, 1, None, (2, 0), 8))
        self.assertFalse(in_range((805, 440), self.shape, 1, None, (6, 0), 8))
        self.assertFalse(ground_in_range((805, 495), self.shape, 1, None, (6, 0), 8))

    def test_detour_point_is_already_on_ground(self):
        # 相同屏幕坐标作为名字时，还需向下补偿怪物身高。
        args = ((960, 600), self.shape, 1, self.north, (0, 4), 8)
        self.assertTrue(ground_in_range(*args))
        self.assertFalse(in_range(*args))
        self.assertFalse(ground_in_range((1115, 495), self.shape, 1, self.north, (7, 0), 8))

    def test_lost_position_and_invalid_inputs_fail_closed(self):
        for check in (in_range, ground_in_range):
            for position in (None, (0, float("nan")), (0, 17)):
                self.assertFalse(check((960, 440), self.shape, 1, self.north, position, 16))
            for point, scale, forward, radius in [
                ((1920, 440), 1, self.north, 16),
                ((960, -1), 1, self.north, 16),
                ((960, 440), 0, self.north, 16),
                ((960, 440), 1, (0, 0), 16),
                ((960, 440), 1, self.north, float("inf")),
            ]:
                self.assertFalse(check(point, self.shape, scale, forward, (0, 0), radius))

    def test_nearby_battle_replay(self):
        names = ("near0", "near1a", "near1b", "nlock1")
        files = [Path(".samples") / f"{name}.png" for name in names]
        if not all(path.is_file() for path in files):
            self.skipTest("本地没有近战实拍图")
        import cv2
        from heading import heading
        from minimap import offset, take_map
        from targets import find_targets

        frames = [cv2.imread(str(path)) for path in files]
        anchor = take_map(frames[0], 1)
        for name, frame in zip(names, frames):
            with self.subTest(frame=name):
                point = find_targets(frame, 1)[0]
                forward = heading(frame, 1)
                position = offset(anchor, take_map(frame, 1))
                self.assertTrue(in_range(point, frame.shape, 1, forward, position, 16))


if __name__ == "__main__":
    unittest.main()
