"""用实拍复核贴身蘑菇的金边，同时检查附近地面、角色和未高亮的目标。"""

import json
from pathlib import Path
import unittest

import cv2
import numpy as np

from hover_outline import hover_patch, outlined


ROOT = Path(__file__).resolve().parent


class SunnyOutlineTests(unittest.TestCase):
    def frame(self, filename):
        path = ROOT / ".samples" / filename
        if not path.is_file():
            self.skipTest(f"本地缺少实拍图 {filename}")
        return cv2.imdecode(np.fromfile(path, dtype=np.uint8), cv2.IMREAD_COLOR)

    def test_highlight_on_red_cap_including_contact_and_crossed_arms(self):
        # 第 1、9 张使用旧日志中实际被拒的悬停位置。
        for n, x, y in [(1, 284, 286), (4, 797, 240), (5, 584, 244),
                        (9, 794, 398), (11, 701, 216)]:
            frame = self.frame(f"proof_yolo_run{n}.png")
            with self.subTest(frame=n):
                self.assertTrue(outlined(frame, (x, y)))
                for dx, dy in [(-48, 0), (48, 0), (0, -48), (0, 48)]:
                    self.assertFalse(outlined(frame, (x + dx, y + dy)))
                self.assertFalse(outlined(frame, (960, 446)))

    def test_same_spot_needs_visible_highlight_and_solid_cap(self):
        # 同一地点、同一只怪。没有游戏悬停高亮时，红色菌盖本身不能触发攻击。
        self.assertFalse(outlined(self.frame("proof_yolo_run7.png"), (797, 399)))
        self.assertTrue(outlined(self.frame("proof_yolo_run9.png"), (794, 398), 1.01))
        for filename, point in [("proof_reconnect_live4.png", (273, 467)),
                                ("proof_yolo_run10.png", (258, 429)),
                                ("proof_yolo_run3.png", (478, 362))]:
            with self.subTest(frame=filename):
                self.assertFalse(outlined(self.frame(filename), point))

    def test_background_hover_follows_the_highlight_between_two_visible_mushrooms(self):
        # 两只怪一直都在，只有悬停的那只应通过。近处一只的金边在白色分支中更清楚。
        points = ((728, 412), (1590, 191))
        for group, (x, y) in enumerate(points):
            for index in (1, 3, 5):
                frame = self.frame(f"near_dec27_{group}_{index}.png")
                for scale in (1, 1.01):
                    with self.subTest(group=group, frame=index, scale=scale):
                        self.assertTrue(outlined(frame, (x, y), scale))
                        self.assertFalse(outlined(frame, points[1 - group], scale))
                        for dx, dy in [(-48, 0), (48, 0), (0, -48), (0, 48)]:
                            self.assertFalse(outlined(frame, (x + dx, y + dy), scale))
                        self.assertFalse(outlined(frame, (960, 446), scale))

    def test_ground_in_gap_below_raised_arm(self):
        frame = self.frame("proof_yolo_run8.png")
        self.assertTrue(outlined(frame, (797, 399)))
        self.assertFalse(outlined(frame, (845, 399)))
        self.assertFalse(outlined(frame, (845, 392)))

    def test_changed_ring_on_night_caps_and_beetles(self):
        for series, point in (("v3_0", (815, 263)), ("v5_0", (1315, 359)),
                              ("v5_5", (131, 463))):
            base = self.frame(f"hover_near_{series}_base.png")
            empty = hover_patch(base, point, 1)
            for index in (1, 3, 5):
                with self.subTest(series=series, index=index):
                    current = self.frame(f"hover_near_{series}_{index}.png")
                    self.assertTrue(outlined(current, point, before=empty))
                    self.assertFalse(outlined(base, point, before=hover_patch(current, point, 1)))
                    for dx, dy in ((48, 0), (-48, 0), (0, 48), (0, -48)):
                        other = point[0] + dx, point[1] + dy
                        self.assertFalse(outlined(current, other, before=hover_patch(base, other, 1)))

    def test_moved_or_covered_point_never_uses_previous_feedback(self):
        for group, point in ((1, (1051, 330)), (4, (984, 412))):
            before = hover_patch(self.frame(f"hover_near_v5_{group}_base.png"), point, 1)
            if group == 4:
                self.assertTrue(outlined(self.frame("hover_near_v5_4_1.png"), point, before=before))
            self.assertFalse(outlined(self.frame(f"hover_near_v5_{group}_3.png"), point, before=before))
            self.assertFalse(outlined(self.frame(f"hover_near_v5_{group}_5.png"), point, before=before))

    def test_small_bat_uses_body_ring_and_rejects_adjacent_ground(self):
        # 实战日志中的真实悬停热点。翅尖和尾巴拉长了整体轮廓，身体仍被白边包围。
        for n, x, y in ((26, 999, 353), (29, 1025, 319), (42, 802, 318), (77, 1231, 217)):
            frame = self.frame(f"locktest_final{n:03}.png")
            with self.subTest(frame=n):
                self.assertTrue(outlined(frame, (x, y)))
                for d in (12, 16, 26, 36):
                    for dx, dy in ((d, 0), (-d, 0), (0, d), (0, -d)):
                        self.assertFalse(outlined(frame, (x + dx, y + dy)))

    def test_bat_behind_player_or_without_highlight_cannot_use_old_ring(self):
        for n, x, y in ((21, 936, 441), (22, 938, 438), (23, 965, 409),
                        (35, 1037, 297), (49, 1019, 296)):
            frame = self.frame(f"locktest_final{n:03}.png")
            with self.subTest(frame=n):
                self.assertFalse(outlined(frame, (x, y)))

    def test_dark_moving_cap_requires_white_lines_on_the_same_body(self):
        for n, x, y in ((20, 1011, 123), (21, 1011, 123), (28, 1560, 240), (29, 1560, 240)):
            frame = self.frame(f"locktest_liveD{n:03}.png")
            with self.subTest(frame=n):
                self.assertTrue(outlined(frame, (x, y)))
                for dx, dy in ((0, 42), (0, -30), (42, 0), (-42, 0)):
                    self.assertFalse(outlined(frame, (x + dx, y + dy)))
        self.assertFalse(outlined(self.frame("locktest_liveD035.png"), (731, 145)))
        self.assertFalse(outlined(self.frame("locktest_liveD063.png"), (176, 323)))

    def test_name_across_cap_uses_solid_point_on_the_same_monster(self):
        from targets import verified_aim
        for n, label in [(k, (965, 361)) for k in (13, 14, 18, 19, 23, 24)] + [
                (29, (869, 380)), (35, (871, 379))]:
            frame = self.frame(f"locktest_E{n:03}.png")
            with self.subTest(frame=n):
                point = verified_aim(frame, label, 1)
                self.assertIsNotNone(point)
                self.assertTrue(outlined(frame, point))
                self.assertFalse(outlined(frame, (point[0] + 50, point[1])))

    def test_annotated_players_giants_and_npcs(self):
        marks = json.loads((ROOT / "tools" / "yolo_holdout.json").read_text(encoding="utf8"))
        for filename, cases in marks.items():
            if not cases["negatives"]:
                continue
            frame = self.frame(filename)
            for x, y, _, kind in cases["negatives"]:
                with self.subTest(frame=filename, kind=kind, point=(x, y)):
                    self.assertFalse(outlined(frame, (x, y)))


if __name__ == "__main__":
    unittest.main()
