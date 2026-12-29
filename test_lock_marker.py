"""离线验证近身锁定框的方向、距离、缺角和缩放。"""

from pathlib import Path
import unittest

import cv2
import numpy as np

from lock_marker import near_center


def _scene(dx=0, dy=0, span=140, missing=None, flipped=None, shifted=False):
    """在角色周围绘制四枚朝框心倾斜的粉色角标。"""
    frame = np.zeros((640, 800, 3), np.uint8)
    for i, (sx, sy) in enumerate(((-1, -1), (1, -1), (-1, 1), (1, 1))):
        if i == missing:
            continue
        x, y = 400 + dx + sx * span // 2, 320 + dy + sy * span // 2
        if shifted and i == 1:
            y += 19
        if i == flipped:
            sx = -sx
        cv2.line(frame, (x - sx * 6, y - sy * 6), (x + sx * 6, y + sy * 6), (149, 122, 241), 7)
    return frame


class LockMarkerTests(unittest.TestCase):
    def test_separate_bat_walking_towards_fallen_target(self):
        from battle import Battle, Options, heading
        from hud import Hud
        from targets import near_targets

        paths = [Path(__file__).parent / ".samples" / f"neighbor_bat_{i}.jpg" for i in (92, 99)]
        if not all(p.is_file() for p in paths):
            self.skipTest("未保留并排蝠实拍")
        hit, after = [cv2.imread(str(p)) for p in paths]
        b = Battle(Options(limited=False, heal=False, guided=False))
        b.area.position = (0, 0)
        hud = Hud((0, 0), 1, 1, ())
        b.last_contact = (1., near_center(hit, 1))
        b._preview_next(hit, hud, 1.)
        b._remember_fallen(after, hud, 1.3)
        view = heading(after, 1)
        live = near_targets(after, 1)[0]
        self.assertFalse(b._recently_blocked(live, after, hud, view))
        self.assertTrue(b._recently_blocked((936, 400), after, hud, view))
        self.assertTrue(b._recently_blocked(live, after, hud, (1, 0)))
        self.assertTrue(b._recently_blocked(live, np.zeros_like(after), hud, view))
        b.area.position = (.1, 0)
        self.assertTrue(b._recently_blocked(live, after, hud, view))

    def test_small_markers_still_require_four_corners_and_contact(self):
        self.assertTrue(near_center(_scene(dx=40, span=60), 1))
        self.assertFalse(near_center(_scene(dx=60, span=60), 1))
        self.assertFalse(near_center(_scene(span=50), 1))
        self.assertFalse(near_center(_scene(span=64, missing=2), 1))
        self.assertFalse(near_center(_scene(span=64, flipped=2), 1))

    def test_small_fallen_monster_does_not_hide_live_neighbor(self):
        """实拍俯视下蘑菇倒地，旁边的独眼蝠正移到角色脚边。"""
        from battle import Battle, Options
        from hud import Hud

        def recorded(n):
            path = Path(__file__).parent / ".samples" / f"chain_near_{n}.png"
            if not path.is_file():
                self.skipTest("未保留小锁定框实拍")
            return cv2.imread(str(path))

        hud = Hud((0, 0), 1, 1, ())
        for n, end, label in ((76, 81, (369, 294)), (111, 117, (330, 257))):
            with self.subTest(n=n):
                b = Battle(Options(limited=False, heal=False))
                b.area.position = (0, 0)
                pos = near_center(recorded(n), 1)
                self.assertIsNotNone(pos)
                b.last_contact = (1., pos)
                frame = recorded(end)
                self.assertIsNone(near_center(frame, 1))
                b._remember_fallen(frame, hud, 1.35)
                self.assertTrue(b._recently_blocked(label, frame, hud, (1, 0)))
                if n == 111:
                    self.assertFalse(b._recently_blocked((358, 340), frame, hud, (1, 0)))

    def test_distance_depends_on_box_size(self):
        # 同样的框心偏移，框变小时可能尚在接近。
        self.assertTrue(near_center(_scene(dx=115, span=146), 1))
        self.assertFalse(near_center(_scene(dx=115, span=110), 1))
        self.assertTrue(near_center(_scene(dy=-45), 1))
        self.assertFalse(near_center(_scene(dy=-130), 1))

    def test_incomplete_or_ambiguous_frame(self):
        self.assertTrue(near_center(_scene(), 1))
        for i in range(4):
            self.assertFalse(near_center(_scene(missing=i), 1))
            self.assertFalse(near_center(_scene(flipped=i), 1))
        self.assertFalse(near_center(_scene(shifted=True), 1))
        self.assertFalse(near_center(_scene(dx=95) | _scene(dx=-95), 1))
        self.assertFalse(near_center(None, 1))
        self.assertFalse(near_center(_scene(), 0))
        self.assertFalse(near_center(np.zeros((160, 120, 3), np.uint8), 1))

    def test_recorded_locks(self):
        near = ("stable_hit", "stable_two", "compact_damage", "compact_two",
                "compact_far_two", "compact_side_one")
        far = ("stable_one", "compact_one")
        unlocked = ("stable_start", "stable_two_hit", "stable_result", "compact_start",
                    "compact_result", "compact_far_end", "compact_side_start")
        samples = Path(__file__).parent / ".samples"
        for name in (*near, *far, *unlocked):
            path = samples / f"proof_{name}.png"
            if not path.is_file():
                self.skipTest("本地未保留锁定框实拍图")
            frame = cv2.imread(str(path))
            for scale in (.75, 1, 1.25, 1.5, 2):
                with self.subTest(name=name, scale=scale):
                    image = cv2.resize(frame, None, fx=scale, fy=scale)
                    self.assertEqual(near_center(image, scale) is not None, name in near)


if __name__ == "__main__":
    unittest.main()
