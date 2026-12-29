"""用离线画面复核悬停描边，不操作鼠标和窗口。"""

from pathlib import Path
import unittest

import cv2
import numpy as np

from hover_outline import hover_patch, outlined


class HoverOutlineTests(unittest.TestCase):
    def test_spirit_disconnected_edges_and_unlit_hat(self):
        for i, x, y, expected in ((95, 1194, 428, True), (121, 908, 547, True),
                                  (125, 803, 532, True), (162, 1048, 458, True), (174, 1212, 401, True),
                                  (179, 962, 472, True), (192, 998, 506, True),
                                  (290, 1267, 691, False), (324, 1210, 453, True),
                                  (325, 1193, 457, True)):
            paths = [Path(f".samples/spirit29_{n:04}.png") for n in (i-1, i)]
            if not all(p.is_file() for p in paths):
                self.skipTest("缺少邪精灵局部白边实拍")
            plain, pic = (cv2.imread(str(path)) for path in paths)
            with self.subTest(frame=i):
                self.assertEqual(outlined(pic, (x, y), before=hover_patch(plain, (x, y), 1),
                                          sensitivity=5), expected)

    def test_fifth_level_accepts_partial_highlight_but_not_adjacent_ground(self):
        paths = [Path(f".samples/beetle_night_{i:04}.jpg") for i in (150, 154)]
        if not all(p.is_file() for p in paths):
            self.skipTest("缺少甲虫白边实拍")
        old, active = (cv2.imread(str(path)) for path in paths)
        for x in (1172, 1175, 1178, 1181):
            point = (x, 640)
            before = hover_patch(old, point, 1)
            self.assertFalse(outlined(active, point, before=before, sensitivity=4))
            self.assertTrue(outlined(active, point, before=before, sensitivity=5))
            self.assertFalse(outlined(active, point, before=hover_patch(active, point, 1), sensitivity=5))
        for point in ((1135, 640), (1215, 640), (1175, 605), (1175, 680)):
            self.assertFalse(outlined(active, point, before=hover_patch(old, point, 1), sensitivity=5))

    def test_daylight_beetle_highlights_and_ground(self):
        for a, b, x, y in ((162, 165, 915, 362), (168, 171, 915, 362), (159, 162, 957, 339),
                           (204, 207, 1040, 361), (213, 216, 1040, 361), (300, 303, 804, 407),
                           (207, 210, 888, 371), (219, 222, 888, 371)):
            paths = [Path(f".samples/beetle_day_{i:04}.jpg") for i in (a, b)]
            if not all(p.is_file() for p in paths):
                self.skipTest("缺少白天灰蓝甲虫实拍")
            plain, active = (cv2.imread(str(path)) for path in paths)
            with self.subTest(frame=b):
                p = x, y
                base = hover_patch(plain, p, 1)
                levels = [outlined(active, p, before=base, sensitivity=n) for n in range(1, 6)]
                self.assertEqual(levels, sorted(levels))
                self.assertTrue(levels[3])
                self.assertFalse(outlined(active, p, before=hover_patch(active, p, 1), sensitivity=5))
                for off in ((x-32, y), (x+32, y), (x, y+30), (x, y-28)):
                    self.assertFalse(outlined(active, off, before=hover_patch(plain, off, 1), sensitivity=5))

    def test_user_beetle_edge_on_shell(self):
        path = Path(".samples/beetle_user_edge.png")
        if not path.exists():
            self.skipTest("缺少用户白边局部截图")
        # 用户只提供了悬停后的截图。在内存中构造移去亮像素的对照图，仅测白边几何。
        pic = cv2.copyMakeBorder(cv2.imread(str(path)), 330, 320, 560, 600, cv2.BORDER_CONSTANT)
        old = pic.copy()
        b, g, r = cv2.split(pic)
        old[(b >= 143) & (g >= 155) & (r >= 168)] = (30, 40, 30)
        for x, y in ((40, 42), (38, 48), (40, 50), (36, 49), (38, 51)):
            point = x + 560, y + 330
            self.assertTrue(outlined(pic, point, before=hover_patch(old, point, 1), sensitivity=4))
        for point in ((569, 380), (627, 396), (628, 350)):
            self.assertFalse(outlined(pic, point, before=hover_patch(old, point, 1), sensitivity=5))

    def test_night_beetle_hover_levels(self):
        for a, b, point in ((116, 118, (1324, 649)), (144, 150, (1175, 544))):
            files = [Path(f".samples/beetle_night_{i:04}.jpg") for i in (a, b)]
            if not all(p.is_file() for p in files):
                self.skipTest("缺少夜间甲虫悬停图")
            old, lit = [cv2.imread(str(p)) for p in files]
            levels = []
            for level in range(1, 6):
                with self.subTest(frame=b, level=level):
                    baseline = hover_patch(old, point, 1)
                    levels.append(outlined(lit, point, before=baseline, sensitivity=level))
                    self.assertFalse(outlined(old, point, before=baseline, sensitivity=level))
                    self.assertFalse(outlined(lit, point, before=hover_patch(lit, point, 1), sensitivity=level))
                    for off in ((point[0] - 35, point[1]), (point[0] + 35, point[1])):
                        self.assertFalse(outlined(lit, off, before=hover_patch(old, off, 1), sensitivity=level))
            self.assertEqual(levels, sorted(levels))
            self.assertTrue(levels[3])
            if a == 116:
                self.assertFalse(levels[0])

    def frame(self, name):
        path = Path(__file__).parent / ".samples" / f"proof_{name}.png"
        if not path.exists():
            self.skipTest(f"本地缺少实拍图 {name}")
        return cv2.imread(str(path))

    def test_beetle_uses_new_edges_on_the_same_shell(self):
        folder = Path(__file__).parent / ".samples"
        frames = {}
        for i in (24, 48, 72, 80, 96):
            path = folder / f"hover_beetle_{i}.{'jpg' if i == 80 else 'png'}"
            if not path.is_file():
                self.skipTest(f"本地缺少甲虫实拍图 {i}")
            frames[i] = cv2.imread(str(path))

        # 同一只大甲虫停在角色右方。先用无损的暗帧与早先的亮帧配对，
        # 再按真实时间顺序复核第二次悬停。后续另一只甲虫跑过并遮住了落点。
        for plain, lit in ((48, 24), (72, 80)):
            old, current = frames[plain], frames[lit]
            for y in (478, 479, 480):
                point = (1086, y)
                with self.subTest(plain=plain, lit=lit, point=point):
                    patch = hover_patch(old, point, 1)
                    self.assertTrue(outlined(current, point, before=patch))
                    self.assertFalse(outlined(current, point))
                    self.assertFalse(outlined(current, point, before=hover_patch(current, point, 1)))
                    self.assertFalse(outlined(current, point, before=np.zeros_like(patch)))
                    self.assertFalse(outlined(old, point, before=hover_patch(current, point, 1)))
                    for dim in (48, 72, 96):
                        self.assertFalse(outlined(frames[dim], point, before=patch))
                    for x in (1056, 1108):
                        off = (x, y)
                        self.assertFalse(outlined(current, off, before=hover_patch(old, off, 1)))
                    clipped = current.copy()
                    clipped[y:y + 40, 1086:1126] = old[y:y + 40, 1086:1126]
                    self.assertFalse(outlined(clipped, point, before=patch))

    def test_small_hover_pairs(self):
        # 来自相同窗口的连续实拍，第一格为悬停前，其后为不同延迟下的新帧。
        for i, ok, moved in [(1, 2, 1), (2, 3, 1), (5, 2, 8), (12, 2, 1), (13, 6, 2),
                             (0, None, 2), (3, None, 2), (7, None, 4), (11, None, 5)]:
            with self.subTest(i=i):
                sheet = self.frame(f"tiny_hover_{i:02}")
                parts = np.hsplit(sheet, 9)
                def highlighted(index, before):
                    frame = cv2.copyMakeBorder(parts[index], 370, 368, 725, 1023, cv2.BORDER_CONSTANT)
                    return outlined(frame, (811, 456), before=before)
                self.assertFalse(highlighted(moved, parts[0]))
                if ok is not None:
                    self.assertTrue(highlighted(ok, parts[0]))
                    self.assertFalse(highlighted(ok, parts[ok]))
                    self.assertFalse(highlighted(ok, np.zeros_like(parts[0])))

    def test_cap_behind_arms_requires_same_body_and_fresh_edges(self):
        before, bright, plain, gone = np.hsplit(self.frame("swing_cap"), 4)
        def lit(patch, old, dx=0):
            image = cv2.copyMakeBorder(patch, 236, 447, 921, 827, cv2.BORDER_CONSTANT)
            return outlined(image, (1007+dx, 322), before=old)
        self.assertTrue(lit(bright, before))
        for frame in (before, plain, gone):
            self.assertFalse(lit(frame, before))
        self.assertFalse(lit(bright, bright))
        self.assertFalse(lit(bright, gone))
        self.assertFalse(lit(bright, before, 18))
        cut = bright.copy()
        cut[86:, 86:] = before[86:, 86:]
        self.assertFalse(lit(cut, before))

    def test_daylight_cap_and_arm_observations(self):
        # 按采集顺序，每行左边是悬停前，右边是新帧。手臂变姿势也须有新白边。
        sheet = self.frame("cap_day")
        lit = {1, 2, 4, 5, 7, 8, 21, 22, 25, 26, 28, 29, 33, 34, 36, 37, 38}
        for i, pair in enumerate(np.vsplit(sheet, 39)):
            before, current = np.hsplit(pair, 2)

            def confirm(after, old):
                image = cv2.copyMakeBorder(after, 292, 256, 526, 582, cv2.BORDER_CONSTANT)
                return outlined(image, (612, 378), before=old)

            with self.subTest(i=i):
                self.assertEqual(confirm(current, before), i in lit)
                if i in (2, 7, 8, 22, 29, 36):
                    self.assertFalse(confirm(current, current))
                    self.assertFalse(confirm(current, np.zeros_like(before)))
                    clipped = current.copy()
                    clipped[86:, 86:] = before[86:, 86:]
                    self.assertFalse(confirm(clipped, before))

    def test_real_outline_from_cursor_or_body_across_scales(self):
        image = self.frame("chase_ready")
        for scale in (.65, .75, .9, 1, 1.1, 1.25, 1.5, 2):
            resized = cv2.resize(image, None, fx=scale, fy=scale)
            for x, y in [(1110, 465), (1066, 448)]:
                with self.subTest(scale=scale, point=(x, y)):
                    self.assertTrue(outlined(resized, (round(x * scale), round(y * scale)), scale))
        self.assertFalse(outlined(image, (960, 450)))
        self.assertFalse(outlined(image, (1148, 440)))

    def test_cursor_in_the_middle_still_has_a_visible_outer_edge(self):
        image = self.frame("chase_ready")
        other = self.frame("chase_hover_base")
        image[438:460, 1056:1078] = other[454:476, 1099:1121]
        self.assertTrue(outlined(image, (1066, 448)))

    def test_sunny_hover_during_actual_chase(self):
        for number, point in ((12, (898, 487)), (17, (917, 574))):
            self.assertTrue(outlined(self.frame(f"outline_live{number}"), point))
        for number, point in ((1, (1008, 351)), (9, (957, 287)), (14, (1114, 308)), (22, (1003, 293))):
            self.assertFalse(outlined(self.frame(f"outline_live{number}"), point))

    def test_small_sunny_mushrooms_need_a_ring_around_the_actual_point(self):
        # 实拍像素不变，只模拟界面尺度估计出现百分之一偏差。
        for number, point, expected in [
            (15, (1252, 127), True), (30, (1168, 194), True),
            (35, (948, 246), True), (20, (999, 174), False),
        ]:
            image = self.frame(f"handoff_live{number}")
            for scale in (1, 1.01):
                with self.subTest(number=number, scale=scale):
                    self.assertEqual(outlined(image, point, scale), expected)
                    # 附近有怪物轮廓，但落点已移到旁边地面，不能继续点击。
                    self.assertFalse(outlined(image, (point[0] + 48, point[1]), scale))

    def test_cursor_without_highlight_and_similar_objects(self):
        for name in ("chase_hover_base", "chase_current", "chase_initial", "chase_after",
                     "chase_hover1", "chase_precheck", "chase_start", "chase_live1",
                     "chase_live2", "chase_live3"):
            image = self.frame(name)
            for point in [(1110, 465), (1066, 448)]:
                with self.subTest(name=name, point=point):
                    self.assertFalse(outlined(image, point))
        for name, point in [
            ("ground_verify1", (826, 193)), ("try8", (692, 190)),
            ("directbat17", (1059, 295)), ("directbat21", (960, 450)),
        ]:
            with self.subTest(name=name):
                self.assertFalse(outlined(self.frame(name), point))

    def test_plain_ground_cursor_text_and_broad_white_regions(self):
        image = np.full((720, 1280, 3), (47, 66, 83), np.uint8)
        center = (625, 340)
        cv2.putText(image, "123", (608, 317), cv2.FONT_HERSHEY_SIMPLEX, .6, (255, 255, 255), 1)
        cv2.circle(image, center, 8, (245, 245, 245), 1)
        self.assertFalse(outlined(image, center))
        cv2.circle(image, center, 36, (238, 238, 238), -1)
        self.assertFalse(outlined(image, center))
        self.assertFalse(outlined(image, (-1, 42)))
        self.assertFalse(outlined(image, center, 0))


if __name__ == "__main__":
    unittest.main()
