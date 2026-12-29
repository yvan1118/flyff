"""离线核对巨型怪物的脚点估计、遮挡恢复和非目标排除。"""

from math import dist
from pathlib import Path
import unittest

import cv2
import numpy as np

from giant_vision import _PREFIX, find_giants


class SyntheticGiantTests(unittest.TestCase):
    def setUp(self):
        self.image = np.full((720, 1280, 3), (48, 81, 99), dtype=np.uint8)

    def draw_name(self, x, y):
        # 前缀后接三组模拟笔画，不依赖特定怪物的完整名字或身体颜色。
        self.image[y:y + 11, x:x + 24] = np.where(
            (_PREFIX > 0.5)[:, :, None], [145, 244, 248], [20, 20, 24])
        for offset in (25, 37, 49):
            self.image[y:y + 11, x + offset:x + offset + 10:2] = (145, 244, 248)

    def test_other_giant_names_and_hud(self):
        for x, y in [(125, 112), (610, 12), (1040, 168), (308, 559), (708, 668)]:
            self.draw_name(x, y)
        self.assertEqual(find_giants(self.image), [])
        self.draw_name(606, 239)
        points = find_giants(self.image)
        self.assertEqual(len(points), 1)
        self.assertLess(dist(points[0], (636, 335)), 15)

    def test_small_bat_and_blue_sign_are_not_giants(self):
        cv2.ellipse(self.image, (476, 250), (18, 12), 0, 0, 360, (140, 38, 46), -1)
        cv2.rectangle(self.image, (616, 256), (748, 366), (140, 38, 46), -1)
        self.assertEqual(find_giants(self.image), [])
        self.assertEqual(find_giants(self.image[:90]), [])


class RecordedGiantTests(unittest.TestCase):
    def frame(self, name):
        path = Path(__file__).parent / ".samples" / f"{name}.png"
        if not path.is_file():
            self.skipTest(f"本地没有实拍图 {name}")
        return cv2.imread(str(path))

    def test_giant_foot_across_scales_and_occlusion(self):
        # 用可见阴影或脚下地面作参考。攻击特效和伤害数字挡住部分名字时也应只报一次。
        expected = {
            "proof_field_start": (1020, 466), "proof_field_1": (1544, 427),
            "proof_field_5": (1523, 628), "proof_field_6": (1186, 394),
            "proof_field_7": (707, 414), "proof_field_8": (398, 582),
            "proof_field_9": (850, 558), "proof_field_10": (838, 572),
            "proof_down": (918, 697), "proof_last_4": (641, 206),
            "proof_last_5": (617, 295), "proof_last_6": (448, 348),
            "proof_last_7": (395, 352), "proof_final_2": (218, 223),
        }
        for name, foot in expected.items():
            image = self.frame(name)
            for scale in (0.75, 1, 1.25, 1.5, 2):
                with self.subTest(frame=name, scale=scale):
                    points = find_giants(cv2.resize(image, None, fx=scale, fy=scale), scale)
                    self.assertEqual(len(points), 1)
                    self.assertLess(dist(points[0], np.multiply(foot, scale)), 38 * scale)

    def test_blue_cap_without_name(self):
        image = self.frame("proof_field_7")
        image[295:306, 655:730] = (60, 74, 85)
        points = find_giants(image)
        self.assertEqual(len(points), 1)
        self.assertLess(dist(points[0], (707, 414)), 16)

    def test_ordinary_names_do_not_borrow_grass_for_giant_prefix(self):
        # 现场甲虫与原始采集中的迪米，名字左侧都没有“巨”字。
        for name in ("giant_neg_beetle", "giant_neg_dimi"):
            image = self.frame(name)
            for scale in (.75, .95, 1, 1.05, 1.1, 1.25, 1.5, 2):
                with self.subTest(frame=name, scale=scale):
                    self.assertEqual(find_giants(cv2.resize(image, None, fx=scale, fy=scale), scale), [])

    def test_night_cap_at_map_edge(self):
        image = self.frame("giant_mix_night_1")
        # 仅横移小地图左侧的游戏画面，模拟实拍中巨怪走进地图和任务栏间的窄带。
        for shift in (0, 55, 70, 90):
            with self.subTest(offset=shift):
                scene = image.copy()
                scene[:, shift:1710] = image[:, :1710 - shift]
                points = find_giants(scene)
                self.assertEqual(len(points), 1)
                self.assertLess(dist(points[0], (1596 + shift, 232)), 12)

    def test_blue_trees_at_night_do_not_trigger_escape(self):
        trees = self.frame("proof_ground_finish_pre")
        for scale in (.75, 1, 1.25, 1.5, 2):
            self.assertEqual(find_giants(cv2.resize(trees, None, fx=scale, fy=scale), scale), [])

    def test_town_bats_and_ordinary_mushrooms_are_ignored(self):
        for name in ("proof_field_2", "proof_field_3", "proof_field_4", "proof_town",
                     "proof_town2", "proof_safe_end", "proof_1", "proof_2", "near1b", "bearing_lock"):
            image = self.frame(name)
            for scale in (0.75, 1, 1.25):
                with self.subTest(frame=name, scale=scale):
                    self.assertEqual(find_giants(cv2.resize(image, None, fx=scale, fy=scale), scale), [])


if __name__ == "__main__":
    unittest.main()
