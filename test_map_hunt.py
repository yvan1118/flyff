"""空视野寻怪只在离线帧上验证，不创建窗口或发送输入。"""

import unittest
from types import SimpleNamespace
from unittest.mock import patch

import cv2
import numpy as np

from battle import Battle, Options
from hud import Hud
from map_hunt import choose_pack
from minimap import _dots, _map_crop, read_dots
from patrol_ground import ground_point
from test_minimap import _scene


class MapHuntTests(unittest.TestCase):
    def setUp(self):
        self.frame = np.full((810, 1280, 3), (60, 115, 145), np.uint8)
        self.hud = Hud((0, 90), 1, 1, ())
        self.map = SimpleNamespace(dots=((0, -21), (-6, -18), (6, -18), (1, -24)))
        self.enterContext(patch("patrol.take_map", return_value=self.map))
        self.shift = self.enterContext(patch("patrol.offset", return_value=(0, 0)))
        self.forward = self.enterContext(patch("map_hunt.heading", return_value=(0, -1)))
        self.enterContext(patch("patrol.heading", return_value=(0, -1)))
        self.enterContext(patch("battle.heading", return_value=(0, -1)))
        self.targets = self.enterContext(patch("battle.find_targets", return_value=[]))
        self.enterContext(patch("battle.verified_aim", return_value=(730, 360)))
        self.enterContext(patch("navigation.compare", return_value=.95))
        self.battle = Battle(Options(limited=False, radius=24))

    def see(self, now):
        return self.battle.decide(self.frame, self.hud, now)

    def test_density_and_continuity_before_nearest_isolated_point(self):
        group = ((23, -21), (26, -19), (25, -17), (20, -23))
        self.assertEqual(choose_pack(((-7, 0), *group), (0, 0)), ((24, -20), 4))
        self.assertIsNone(choose_pack(((-7, 0), (40, 0)), (0, 0)))
        other = tuple((-x, -y) for x, y in self.map.dots)
        self.assertEqual(choose_pack((*group, *other), (0, 0), (22, -20))[0], (24, -20))

    def test_turn_confirm_forward_progress_and_visible_enemy_priority(self):
        self.forward.return_value = (1, 0)
        self.assertFalse(self.see(0).has_input)
        turn = self.see(.12)
        self.assertEqual(turn.camera, 1)
        self.assertFalse(turn.point or turn.stride or turn.jump)
        self.forward.return_value = (0, -1)
        self.assertFalse(self.see(.23).has_input)
        self.assertFalse(self.see(1).has_input)
        step = self.see(1.15)
        self.assertEqual(step.stride, "W")
        self.assertFalse(step.point or step.jump or step.camera)
        self.shift.return_value = (0, -2)
        self.assertFalse(self.see(1.92).has_input)
        self.assertIn("2.0", self.battle.hunt.report)
        self.shift.return_value = (0, 0)
        self.assertEqual(self.see(2.04).stride, "W")
        self.targets.return_value = [(730, 332)]
        self.assertFalse(self.see(2.18).has_input)
        self.assertTrue(self.see(2.30).attack)

    def test_stale_or_disappearing_map_cannot_advance(self):
        self.see(0)
        self.assertFalse(self.see(.7).has_input)
        self.map.dots = ()
        for t in (.75, .8, 1):
            self.assertFalse(self.see(t).stride)
        self.map.dots = ((0, -12), (8, -15))
        self.shift.return_value = None
        for t in (1.2, 1.4, 1.6):
            self.assertFalse(self.see(t).stride)

    def test_two_nonmoving_steps_do_not_jump(self):
        self.see(0)
        self.assertEqual(self.see(.1).stride, "W")
        self.assertFalse(self.see(.9).has_input)
        self.assertTrue(self.see(1).camera)
        self.forward.return_value = (.6, -.8)
        self.see(1.9)
        self.assertEqual(self.see(2).stride, "W")
        stopped = self.see(2.8)
        self.assertFalse(stopped.has_input)
        self.assertIn("连续两步未前进", stopped.message)
        for t in (3, 4, 5, 6, 7):
            self.assertFalse(self.see(t).has_input)

    def test_no_movement_with_unknown_heading_or_unsafe_ground(self):
        self.forward.return_value = None
        for t in (0, .15, .3, .5):
            self.assertFalse(self.see(t).has_input)
        self.forward.return_value = (0, -1)
        self.frame[:] = (143, 121, 74)
        decisions = [self.see(.65 + .2*i) for i in range(50)]
        self.assertFalse(any(d.stride or d.jump or d.point for d in decisions))
        self.assertLessEqual(sum(bool(d.camera) for d in decisions), 4)

    def test_no_endless_scanning_without_route_and_recover_from_hold(self):
        dots, self.map.dots = self.map.dots, ()
        with patch("patrol.ground_point", return_value=None):
            commands = [self.see(t) for t in range(25)]
        self.assertEqual(sum(bool(d.camera) for d in commands), 6)
        self.assertFalse(any(d.has_input for d in commands[-8:]))
        self.map.dots = dots
        self.assertFalse(self.see(25).has_input)
        self.assertEqual(self.see(25.12).stride, "W")

    def test_radius_and_giant_route_rechecked_at_step(self):
        self.battle = Battle(Options(radius=24))
        self.see(0)
        with patch("map_hunt.ground_in_range", return_value=False) as check:
            self.assertFalse(self.see(.15).has_input)
            check.assert_called_once()
        self.battle = Battle(Options(limited=False))
        self.see(1)
        with patch.object(self.battle.danger, "ground_allowed", return_value=False):
            self.assertFalse(self.see(1.15).has_input)
        self.battle = Battle(Options(radius=8))
        self.see(2)
        self.assertFalse(self.see(2.15).stride)

    def test_rounded_orange_markers_and_incomplete_edges(self):
        image = _scene(markers=False)
        for x in (225, 243):
            cv2.rectangle(image, (x - 2, 96), (x + 2, 100), (15, 164, 246), -1)
            cv2.rectangle(image, (x - 1, 97), (x + 1, 99), (95, 228, 251), -1)
            image[96:101:4, x-2:x+3:4] = (33, 166, 169)
        image[96, 243] = (33, 166, 169)
        self.assertEqual(read_dots(image, 1), ((15, -20),))
        self.assertEqual(_dots(_map_crop(image, 1), 1), ())

    def test_guided_grass_does_not_bridge_obstacles(self):
        image = self.frame[90:]
        texture = np.random.default_rng(6).integers(55, 158, (360, 640), np.uint8)
        texture = cv2.resize(texture, (1280, 720))
        image[:] = np.stack((texture // 7, texture, texture * .90), axis=2)
        self.assertIsNotNone(ground_point(image, 1, (0, -1), 195, guided=True))
        image[:] = (image * .60).astype(np.uint8)
        self.assertIsNotNone(ground_point(image, 1, (0, -1), 195, guided=True))
        for color in ((144, 119, 82), (95, 95, 95), (28, 102, 135)):
            image[355:375] = color
            self.assertIsNone(ground_point(image, 1, (0, -1), 195, guided=True))
        image[:] = (10, 51, 46)
        self.assertIsNone(ground_point(image, 1, (0, -1), 195, guided=True))


if __name__ == "__main__":
    unittest.main()
