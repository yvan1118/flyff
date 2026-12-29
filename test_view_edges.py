"""实拍复核网页边缘的模型轨迹、遮挡保护和悬停反馈。全程不发送输入。"""

from dataclasses import replace
from pathlib import Path
import unittest

import cv2
import numpy as np

from hover_outline import hover_patch, outlined
from targets import tracked_aims, verified_aim
from yolo_tracker import Track


class ViewEdgeTests(unittest.TestCase):
    # 原始游戏视口、检测框和置信度、完整怪名、复核后的身体落点。
    cases = (
        ("locktest_b075", (46, 294, 111, 329), .86, (73, 287), (76, 304)),
        ("locktest_c003", (66, 281, 124, 322), .94, (85, 269), (92, 307)),
        ("proof_ground_live1", (1803, 511, 1879, 569), .59, (1854, 495), (1843, 549)),
        ("locktest_a002", (1183, 58, 1229, 83), .58, (1208, 51), (1203, 65)),
        ("locktest_a002", (1296, 33, 1333, 71), .53, (1316, 24), (1320, 50)),
    )

    def frame(self, name):
        path = Path(__file__).parent / ".samples" / (name + ".png")
        if not path.is_file():
            self.skipTest(f"缺少实拍画面 {name}")
        return cv2.imdecode(np.fromfile(path, np.uint8), cv2.IMREAD_COLOR)

    def test_only_stable_tracks_recover_full_names_and_bodies(self):
        for name, box, score, label, aim in self.cases:
            with self.subTest(name=name, label=label):
                frame = self.frame(name)
                track = Track(1, box, score, 0, 2, 0, 0)
                self.assertEqual(tracked_aims(frame, [track], 1), {label: (aim, track)})
                self.assertIsNone(verified_aim(frame, label))
                self.assertFalse(outlined(frame, aim, before=hover_patch(frame, aim, 1)))
                steady = replace(track, hits=3, confidence=.45)
                self.assertEqual(tracked_aims(frame, [steady], 1), {label: (aim, steady)})
                for weak in (replace(track, hits=1), replace(track, confidence=.39), replace(track, cls=1)):
                    self.assertFalse(tracked_aims(frame, [weak], 1))
                x, y = label
                l, t, r, b = box
                for area in ((x-32, y-7, x+33, y+8), (l-5, t-2, r+5, b+5)):
                    left, top, right, bottom = area
                    blocked = frame.copy()
                    blocked[top:bottom, left:right] = (43, 100, 140)
                    self.assertFalse(tracked_aims(blocked, [track], 1))

    def test_real_highlight_moved_near_edges_has_no_false_neighbor(self):
        # 平移真实悬停高亮，边缘的判断应与原位置相同。细轮廓在缩放时可能丢失。
        for name, origin in (("proof_handoff_live15", (1252, 127)), ("proof_chase_ready", (1066, 448))):
            frame = self.frame(name)
            self.assertTrue(outlined(frame, origin))
            for scale in (.75, 1, 1.25):
                base = cv2.resize(frame, None, fx=scale, fy=scale)
                expected = outlined(base, tuple(round(v*scale) for v in origin), scale)
                for x, y in ((76, 304), (1843, 549), (1252, 65), (900, 775)):
                    with self.subTest(name=name, point=(x, y), scale=scale):
                        moved = self.move(frame, x, y, origin)
                        scaled = cv2.resize(moved, None, fx=scale, fy=scale)
                        point = (round(x*scale), round(y*scale))
                        self.assertEqual(outlined(scaled, point, scale), expected)
                        dx = 84 if x < 100 else -84
                        self.assertFalse(outlined(scaled, (round((x+dx)*scale), point[1]), scale))

    @staticmethod
    def move(frame, x, y, origin=(1252, 127)):
        matrix = np.float32([[1, 0, x-origin[0]], [0, 1, y-origin[1]]])
        return cv2.warpAffine(frame, matrix, (1920, 855))

    def test_overlay_or_clipped_body_remains_blocked_even_with_highlight(self):
        frame = self.frame("proof_handoff_live15")
        for point in ((145, 95), (24, 335), (960, 62), (1860, 160), (240, 680),
                      (928, 814), (1543, 730), (1910, 451), (1130, 14)):
            with self.subTest(point=point):
                self.assertFalse(outlined(self.move(frame, *point), point))
        for name, box in (("locktest_final147", (220, 604, 325, 684)),
                          ("locktest_a002", (1025, 52, 1056, 85))):
            self.assertFalse(tracked_aims(self.frame(name), [Track(1, box, .98, 0, 5, 0, 0)], 1))

    def test_padding_never_imports_pixels_from_other_side(self):
        frame = np.zeros((855, 1920, 3), np.uint8)
        frame[:, :25] = 255
        frame[:, -25:] = 255
        for x in (50, 1870):
            patch = hover_patch(frame, (x, 440), 1)
            self.assertEqual(patch.shape, (172, 172, 3))
            self.assertFalse(patch[:, :35].any())
            self.assertFalse(patch[:, -35:].any())
            self.assertFalse(outlined(frame, (x, 440)))
        for x in (-1, 0, 1919, 1920):
            self.assertIsNone(hover_patch(frame, (x, 440), 1))
