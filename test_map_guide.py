"""验证小地图引导和实测转角。所有判断都在离线画面上运行。"""

from pathlib import Path
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import cv2
import numpy as np

from hud import Hud
from map_guide import MapGuide, angle_between
from navigation import Search


class GuideTests(unittest.TestCase):
    def setUp(self):
        self.guide = MapGuide()
        self.search = Search(1, self.guide)
        self.image = np.zeros((720, 1440, 3), np.uint8)
        self.hud = Hud((0, 0), 1, 1, ())
        self.forward = self.enterContext(patch("map_guide.heading", return_value=(0, -1)))
        self.dots = self.enterContext(patch("map_guide.read_dots", return_value=((9, -9),)))

    def see(self, t, points=(), area=None):
        return self.search.search(self.image, self.hud, points, t, 0, area)

    def test_nearest_in_range_and_negative_keyboard_rotation(self):
        area = SimpleNamespace(position=(4, 0), radius=10, measured_at=None)
        self.dots.return_value = ((7, 0), (-7, -7), (-10, 0))
        self.see(0, area=area)
        self.see(.6, area=area)
        turn = self.see(1, area=area)
        self.assertEqual(turn.camera, 1)
        self.assertAlmostEqual(turn.camera_seconds, 45 / 270)
        self.assertIn("西7北7", turn.message)
        self.assertIsNone(turn.point)

    def test_heading_feedback_and_opposite_turn(self):
        self.see(0)
        self.see(.7)
        turn = self.see(1)
        self.assertEqual(turn.camera, -1)
        self.forward.return_value = (0.5, -0.866)
        self.assertIsNone(self.search.settle(self.image, self.hud, 1.8))
        self.assertLess(self.guide.speed, 270)
        self.assertEqual(self.search.empty_views, 1)
        self.assertAlmostEqual(angle_between((1, -.01), (1, .01)), 1.146, places=2)

    def test_no_marker_only_attack_and_two_turn_cap(self):
        self.dots.return_value = ((-1, 15),)
        self.see(0)
        self.see(.7)
        first = self.see(1)
        self.assertEqual(first.camera_seconds, 0.33)
        self.forward.return_value = (-1, 0)
        self.assertIsNone(self.search.settle(self.image, self.hud, 1.72))
        self.see(1.75)
        second = self.see(2)
        self.assertEqual(second.camera, 1)
        self.forward.return_value = (0, 1)
        self.assertIsNone(self.search.settle(self.image, self.hud, 2.72))
        self.assertIsNone(self.guide.observe(self.image, 1, 3))
        self.assertIsNone(second.point)

    def test_visible_near_first_far_requires_stable_closer_marker(self):
        self.assertIsNone(self.see(0, [(756, 340)]))
        self.dots.assert_not_called()
        self.dots.return_value = ((6, 0),)
        far = [(1390, 130)]
        self.assertFalse(self.see(1, far).has_input)
        self.assertEqual(self.see(1.14, far).camera, -1)

    def test_missing_or_changing_signals_fall_back(self):
        self.forward.return_value = None
        self.assertIsNone(self.guide.observe(self.image, 1, 0))
        self.forward.return_value = (0, -1)
        self.see(.2)
        self.see(.9)
        self.dots.return_value = ((13, 0),)
        turn = self.see(1.2)
        self.assertEqual((turn.camera, turn.camera_seconds), (1, .21))
        self.assertEqual(self.guide.turns, 0)

    def test_confirmed_body_and_settlement_precede_map(self):
        far = [(1390, 130)]
        self.dots.return_value = ((6, 0),)
        self.assertIsNone(self.search.search(self.image, self.hud, far, 1, 0, verified=True))
        self.search.settled_at = 1
        self.assertIsNone(self.see(1.1, far))
        self.dots.assert_not_called()

    def test_scan_keeps_guided_direction_and_budget_after_stride(self):
        self.see(0)
        self.see(.7)
        self.assertEqual(self.see(1).camera, -1)
        self.forward.return_value = (0.5, -0.866)
        self.assertIsNone(self.search.settle(self.image, self.hud, 1.8))
        self.dots.return_value = ()
        self.assertEqual(self.see(2).camera, -1)
        with patch("navigation.compare", return_value=.91):
            self.assertIsNone(self.search.settle(self.image, self.hud, 2.9))
        self.search.after_stride()
        self.assertEqual(self.search.empty_views, 0)
        self.assertEqual(self.guide.turns, 1)
        self.assertFalse(self.see(3).has_input)
        self.assertEqual(self.see(4).camera, -1)

    @unittest.skipUnless(Path(".samples/bearing_l16.png").exists(), "本地没有转向实拍")
    def test_recorded_rotation(self):
        from heading import heading
        def read(name):
            return heading(cv2.imread(f".samples/bearing_{name}.png"), 1)
        self.assertAlmostEqual(angle_between(read("zero"), read("r16")), -40, delta=5)
        self.assertAlmostEqual(angle_between(read("r16"), read("l16")), 45, delta=5)


if __name__ == "__main__":
    unittest.main()
