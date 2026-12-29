"""使用合成地形和可选的本地实拍测试背景变化，不读取桌面。"""

from pathlib import Path
import unittest

import cv2
import numpy as np

from scene_motion import compare, snapshot, stationary


class SceneMotionTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        # 在缓坡亮度渐变上叠加低对比度地表纹理，每次使用相同的随机种子。
        rng = np.random.default_rng(11)
        texture = rng.normal(0, 17, (120, 240)).astype(np.float32)
        slope = np.linspace(-26, 26, 720)[:, None]
        terrain = cv2.resize(texture, (1280, 720)) + slope
        cls.image = np.clip(terrain[:, :, None] + [62, 120, 150], 0, 255).astype(np.uint8)
        cls.before = snapshot(cls.image)

    def test_snapshot_survives_frame_reuse(self):
        frame = self.image.copy()
        before = snapshot(frame)
        frame.fill(0)
        self.assertEqual(compare(self.before, before), 0.0)
        self.assertEqual(compare(before, snapshot(frame)), 1.0)

    def test_ignore_ui_character_and_local_animation(self):
        frame = self.image.copy()
        frame[:70] = 255
        frame[:170, :240] = 255
        frame[:280, 1070:] = 255
        frame[640:] = 255
        frame[475:560, 420:860] = 255
        frame[245:420, 530:735] = 255
        # 两只怪物移动，位置分散在人物两侧。
        frame[320:380, 320:390] = [160, 30, 120]
        frame[320:370, 920:960] = [160, 30, 120]
        self.assertLess(compare(self.before, snapshot(frame)), 0.12)
        self.assertTrue(stationary(self.before, snapshot(frame)))

    def test_ignore_jpeg_noise_and_small_brightness_shift(self):
        noise = np.random.default_rng(33).normal(0, 5, self.image.shape)
        frame = np.clip(self.image + noise + 6, 0, 255).astype(np.uint8)
        ok, encoded = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, 52])
        self.assertTrue(ok)
        decoded = cv2.imdecode(encoded, cv2.IMREAD_COLOR)
        self.assertLess(compare(self.before, snapshot(decoded)), 0.10)
        self.assertTrue(stationary(self.before, snapshot(decoded)))

    def test_flicker_animated_foliage_and_moving_monster(self):
        # 亮度闪烁、左侧大片树叶移动，中央人物和右侧怪物也发生变化。
        frame = np.clip(self.image.astype(np.int16) + 42, 0, 255).astype(np.uint8)
        frame[:, :460] = np.roll(self.image[:, :460], 30, axis=1)
        frame[245:430, 540:745] = 255
        frame[335:382, 930:984] = (240, 150, 150)
        after = snapshot(frame)
        self.assertGreater(compare(self.before, after), 0.35)
        self.assertTrue(stationary(self.before, after))
        self.assertTrue(stationary(after, self.before))

    def test_tiny_displacements_are_not_stuck(self):
        for axis in (0, 1):
            for shift in (-2, -1, 1, 2):
                with self.subTest(axis=axis, shift=shift):
                    moved = snapshot(np.roll(self.image, shift, axis=axis))
                    self.assertFalse(stationary(self.before, moved))
                    self.assertFalse(stationary(moved, self.before))

    def test_flat_colors(self):
        red = snapshot(np.full_like(self.image, (0, 0, 255)))
        green = snapshot(np.full_like(self.image, (0, 130, 0)))
        self.assertTrue(np.array_equal(red.gray, green.gray))
        self.assertTrue(stationary(red, snapshot(np.full_like(self.image, (0, 0, 255)))))
        self.assertFalse(stationary(red, green))
        self.assertFalse(stationary(red, snapshot(np.zeros_like(self.image))))
        self.assertFalse(stationary(self.before, red))

    def test_pan_both_ways_and_walk_at_different_resolutions(self):
        for size in [(640, 400), (1366, 768), (1920, 855)]:
            with self.subTest(size=size):
                image = cv2.resize(self.image, size)
                before = snapshot(image)
                self.assertLess(compare(self.before, before), 0.10)
                for shift, axis in [(18, 1), (-18, 1), (12, 0)]:
                    after = snapshot(np.roll(image, shift, axis=axis))
                    score = compare(before, after)
                    self.assertGreater(score, 0.60)
                    self.assertLessEqual(score, 1.0)
                    self.assertEqual(score, compare(after, before))
                    self.assertFalse(stationary(before, after))

    def test_perspective_changes_on_sloped_terrain(self):
        # 模拟俯视时前进，近处地面的位移大于远处。
        transform = np.array([[1, 0, -11], [0, 1, -4], [0, -0.00004, 1]], np.float32)
        moved = cv2.warpPerspective(self.image, transform, (1280, 720))
        self.assertGreater(compare(self.before, snapshot(moved)), 0.60)
        self.assertFalse(stationary(self.before, snapshot(moved)))

    def test_local_replays(self):
        def load(name):
            path = Path(".samples") / f"{name}.png"
            if not path.is_file():
                self.skipTest(f"本地没有实拍样本 {name}")
            image = cv2.imread(str(path))
            self.assertIsNotNone(image)
            return snapshot(image)

        for first, second, expected in (
            ("bearing_zero", "bearing_second", True),
            ("bearing_second", "bearing_third", True),
            ("bearing_zero", "bearing_third", True),
            ("near0", "near1a", True),
            ("battle8", "during8", True),
            ("bearing_r16", "bearing_l16", False),
            ("patrol_right", "patrol_turned", False),
            ("patrol_before", "patrol_right", False),
            ("patrol_return_start", "patrol_home", False),
            ("near1a", "afterNear1", False),
            ("r5", "battle5", False),
        ):
            with self.subTest(first=first, second=second):
                a, b = load(first), load(second)
                self.assertEqual(stationary(a, b), expected)
                self.assertEqual(stationary(b, a), expected)


if __name__ == "__main__":
    unittest.main()
