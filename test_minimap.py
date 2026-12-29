"""离线验证小地图定位，实拍样本留在本地，不随程序打包。"""

from pathlib import Path
import unittest

import cv2
import numpy as np

from minimap import offset, read_dots, restricted_offset, take_map


def _scene(dx=0, dy=0, seed=1, mode="地形", markers=True):
    """生成静态地形、平移的地图和每次重新分布的怪物点。"""
    rng = np.random.default_rng(seed)
    y, x = np.ogrid[:240, :300]
    r = np.hypot(x - 209.5, y - 113)
    image = rng.integers(0, 180, (240, 300, 3), np.uint8)
    image[r < 89] = (10, 20, 30)
    image[np.abs(r - 85.6) < 1.0] = (64, 175, 240)
    image[r < 74] = (140, 216, 244)
    if mode == "地形":
        xx, yy = x + dx, y + dy
        image[(r < 74) & (xx + 22 * np.sin(yy / 15) < 193)] = (41, 190, 178)
        road = np.abs(xx + yy * 0.7 - 305)
        image[(r < 74) & (road < 5)] = (66, 146, 191)
        river = np.abs(yy - 132 - 20 * np.sin(xx / 21))
        image[(r < 74) & (river < 9)] = (26, 105, 150)
        image[(r < 74) & (river < 6)] = (235, 221, 175)
    if mode == "条纹":
        image[(r < 74) & (x % 12 < 6)] = (65, 135, 145)
    for _ in range(65 if markers else 0):
        px, py = rng.integers(-49, 50, 2)
        cv2.rectangle(image, (208 + px, 111 + py), (211 + px, 115 + py), (25, 175, 235), 1)
    cv2.arrowedLine(image, (210, 113), (210 + seed % 9, 103), (255, 255, 255), 3)
    return image


def _road_scene(dx=0, dy=0, bend=True, seed=1):
    """单一道路的弱地形。每次独立放置移动标记，不能用标记来推断位移。"""
    image = _scene(mode="无地形", markers=False)
    y, x = np.ogrid[:240, :300]
    inside = np.hypot(x - 209.5, y - 113) < 74
    row = y - 113 + dy
    center = x - 209.5 + dx + 0.74 * row + 20
    if bend:
        center -= 0.002 * row * row
    blend = np.clip((np.abs(center) - 11) * 0.38 + 0.5, 0, 1)
    image[inside] = np.array([71, 151, 198]) + blend[inside, None] * np.array([64, 65, 46])
    rng = np.random.default_rng(seed)
    for px, py in rng.integers(-50, 50, (15, 2)):
        cv2.rectangle(image, (208 + px, 116 + py), (212 + px, 120 + py), (55, 178, 233), -1)
        cv2.rectangle(image, (209 + px, 117 + py), (211 + px, 119 + py), (111, 225, 255), -1)
    return take_map(image, 1)


class MinimapTests(unittest.TestCase):
    def test_restricted_road_motion(self):
        anchor = _road_scene()
        self.assertIsNone(offset(anchor, anchor))
        for dx, dy in ((0, 0), (3, -4), (-4, 5), (8, 11), (21, -19)):
            with self.subTest(dx=dx, dy=dy):
                current = _road_scene(dx, dy, seed=77)
                self.assertEqual(restricted_offset(anchor, current), (dx, dy))
                self.assertEqual(restricted_offset(current, anchor), (-dx, -dy))
        self.assertIsNone(restricted_offset(anchor, _road_scene(8, 11, seed=77), 12))

    def test_ambiguous_road(self):
        straight = _road_scene(bend=False)
        self.assertIsNone(restricted_offset(straight, straight))
        self.assertIsNone(restricted_offset(straight, _road_scene(3, -4, bend=False, seed=77)))
        self.assertIsNone(restricted_offset(straight, None))
        stripes = take_map(_scene(mode="条纹"), 1)
        self.assertIsNone(restricted_offset(stripes, stripes))

    def test_bearing_positions(self):
        samples = Path(__file__).parent / ".samples"
        names = ("zero", "r16", "l16", "third", "second", "start")
        paths = [samples / f"bearing_{name}.png" for name in names]
        if not all(path.is_file() for path in paths):
            self.skipTest("当前目录未保留道路定位截图")
        maps = [take_map(cv2.imread(str(path)), 1) for path in paths]
        for current in maps[:-1]:
            self.assertEqual(restricted_offset(maps[0], current), (0, 0))
            self.assertEqual(restricted_offset(maps[-1], current), (17, 8))
        self.assertIsNone(restricted_offset(maps[-1], maps[0], 18))

    def test_dots_without_terrain(self):
        self.assertEqual(read_dots(np.zeros((240, 300, 3), np.uint8), 1), ())
        image = _scene(mode="无地形", markers=False)
        cv2.rectangle(image, (227, 120), (231, 124), (80, 178, 225), -1)
        cv2.rectangle(image, (228, 121), (230, 123), (111, 225, 255), -1)
        self.assertIsNone(take_map(image, 1))
        self.assertEqual(read_dots(image, 1), ((19, 4),))

    def test_bearing_screenshot(self):
        path = Path(__file__).parent / ".samples" / "bearing_start.png"
        if not path.is_file():
            self.skipTest("当前目录未保留直路截图")
        image = cv2.imread(str(path))
        current = take_map(image, 1)
        self.assertIsNone(offset(current, current))
        self.assertEqual(read_dots(image, 1), current.dots)
        self.assertIn((19, 4), current.dots)

    def test_hollow_dots(self):
        image = _scene(markers=False)
        self.assertEqual(take_map(image, 1).dots, ())
        expected = ((-9, 10), (16, -18), (30, 4))
        # 中央箭头区域的橙色痕迹、实心色块和只有两边的线段应被忽略。
        for dx, dy in (*expected, (2, 2), (12, 19), (-35, -10)):
            x, y = 210 + dx, 118 + dy
            cv2.rectangle(image, (x - 2, y - 2), (x + 2, y + 2), (80, 178, 225), -1)
            if (dx, dy) in expected or dx == 2:
                cv2.rectangle(image, (x - 1, y - 1), (x + 1, y + 1), (111, 225, 255), -1)
        cv2.line(image, (169, 97), (169, 101), (80, 178, 225))
        cv2.line(image, (173, 97), (173, 101), (80, 178, 225))
        for scale in (1, 1.5, 2):
            scaled = cv2.resize(image, None, fx=scale, fy=scale)
            padded = cv2.copyMakeBorder(scaled, 0, 0, 0, 8, cv2.BORDER_CONSTANT)
            self.assertEqual(take_map(padded, scale).dots, expected)

    def test_near_dot_needs_clear_outline(self):
        for dx, dy in ((6, 0), (-7, 4), (3, 8)):
            with self.subTest(dx=dx, dy=dy):
                image = _scene(markers=False)
                x, y = 210 + dx, 118 + dy
                cv2.rectangle(image, (x - 2, y - 2), (x + 2, y + 2), (80, 178, 225), -1)
                cv2.rectangle(image, (x - 1, y - 1), (x + 1, y + 1), (111, 225, 255), -1)
                self.assertEqual(take_map(image, 1).dots, ((dx, dy),))
                # 箭头白边或暗色遮挡仅盖住一角时，仍须拒绝该近点。
                for color in ((248, 248, 248), (34, 42, 67)):
                    image[y - 2, x - 2] = color
                    self.assertEqual(take_map(image, 1).dots, ())

    def test_patrol_screenshots(self):
        samples = Path(__file__).parent / ".samples"
        # 取各图中互不重叠的几个方框，不要求数清聚成一团的标记。
        known = {
            "patrol_before": ((-7, -22), (-17, 10), (18, 21)),
            "patrol_right": ((3, 8), (-9, 3), (-17, -1), (0, -21), (11, 7)),
            "patrol_turned": ((7, 16), (-16, 10), (8, -19)),
        }
        if not all((samples / f"{name}.png").is_file() for name in known):
            self.skipTest("当前目录未保留巡逻截图")
        for name, markers in known.items():
            with self.subTest(name=name):
                current = take_map(cv2.imread(str(samples / f"{name}.png")), 1)
                self.assertTrue(set(markers).issubset(current.dots))
                radii = [x * x + y * y for x, y in current.dots]
                self.assertEqual(radii, sorted(radii))
                self.assertGreaterEqual(min(radii), 36 if name == "patrol_right" else 100)
                self.assertEqual(len(current.dots), len(set(current.dots)))

    def test_near_patrol_screenshots(self):
        samples = Path(__file__).parent / ".samples"
        expected = {
            "patrol_home": {(-7, 4)},
            "patrol_return_start": {(2, -9)},
            "patrol_field0": set(),
            "patrol_field1": {(9, 4), (7, -7)},
            "patrol_field2": {(9, 4)},
            "patrol_field3": set(),
        }
        if not all((samples / f"{name}.png").is_file() for name in expected):
            self.skipTest("当前目录未保留近点巡逻截图")
        for name, markers in expected.items():
            with self.subTest(name=name):
                current = take_map(cv2.imread(str(samples / f"{name}.png")), 1)
                near = {(x, y) for x, y in current.dots if x * x + y * y < 100}
                self.assertEqual(near, markers)

    def test_motion_and_sign(self):
        anchor = take_map(_scene(), 1)
        for dx, dy in [(0, 0), (2, -3), (-18, 4), (27, 20), (-32, -24), (0, 40)]:
            with self.subTest(dx=dx, dy=dy):
                current = take_map(_scene(dx, dy, seed=27), 1)
                self.assertEqual(offset(anchor, current), (dx, dy))
                self.assertEqual(offset(current, anchor), (-dx, -dy))

    def test_scale_and_padding(self):
        anchor = take_map(_scene(), 1)
        for s in (0.75, 0.9, 1, 1.25, 1.5, 2):
            with self.subTest(scale=s):
                image = cv2.resize(_scene(6, -8, seed=9), None, fx=s, fy=s)
                image = cv2.copyMakeBorder(image, 0, 8, 0, 8, cv2.BORDER_CONSTANT)
                self.assertEqual(offset(anchor, take_map(image, s)), (6, -8))

    def test_missing_or_ambiguous(self):
        anchor = take_map(_scene(), 1)
        self.assertIsNone(take_map(np.zeros((240, 300, 3), np.uint8), 1))
        self.assertIsNone(take_map(_scene(mode="仅怪物点"), 1))
        self.assertIsNone(offset(None, anchor))
        self.assertIsNone(offset(anchor, take_map(_scene(11, 11), 1), max_radius=15))
        self.assertIsNone(offset(anchor, take_map(_scene(50, -4), 1)))
        stripes = take_map(_scene(mode="条纹"), 1)
        self.assertIsNotNone(stripes)
        self.assertIsNone(offset(stripes, stripes))
        self.assertIsNone(offset(anchor, stripes))

    def test_changed_map_zoom(self):
        # 调整游戏内小地图比例会使地形相对圆框缩放，原锚点应失效。
        image = _scene()
        anchor = take_map(image, 1)
        zoom = cv2.getRotationMatrix2D((209.5, 113), 0, 1.25)
        terrain = cv2.warpAffine(image, zoom, (300, 240))
        y, x = np.ogrid[:240, :300]
        inner = np.hypot(x - 209.5, y - 113) < 74
        image[inner] = terrain[inner]
        current = take_map(image, 1)
        self.assertIsNotNone(current)
        self.assertIsNone(offset(anchor, current))

    def test_local_screenshots(self):
        samples = Path(__file__).parent / ".samples"
        names = ("idle", "before", "fight2", "post", "near1a", "near1b", "near2a")
        if not all((samples / f"{name}.png").is_file() for name in names):
            self.skipTest("当前目录未保留实拍截图")
        maps = {name: take_map(cv2.imread(str(samples / f"{name}.png")), 1) for name in names}
        self.assertEqual(offset(maps["idle"], maps["before"]), (0, 0))
        self.assertEqual(offset(maps["fight2"], maps["post"]), (0, 0))
        self.assertEqual(offset(maps["near1a"], maps["near1b"]), (0, 0))
        self.assertEqual(offset(maps["idle"], maps["fight2"]), (-7, 0))
        self.assertEqual(offset(maps["idle"], maps["near1a"]), (-35, 11))
        self.assertEqual(offset(maps["near1a"], maps["near2a"]), (1, 2))


if __name__ == "__main__":
    unittest.main()
