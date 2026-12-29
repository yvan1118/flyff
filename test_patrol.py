"""模拟连续转向和相对位移，验证短步巡逻、边界停步与战斗抢占。"""

import math
from pathlib import Path
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import cv2
import numpy as np

from battle import Battle, Options
from heading import heading
from hud import Hud, read_hud
from minimap import offset, take_map
from patrol import Patrol, screen_direction
from patrol_ground import ground_point


class PatrolTests(unittest.TestCase):
    def setUp(self):
        self.frame = np.zeros((810, 1285, 3), np.uint8)
        self.hud = Hud((5, 90), 1, 1, ())
        self.battle = Battle(Options(radius=16))
        self.patrol = self.battle.patrol

        def mock(name, result):
            p = patch(name, return_value=result)
            self.addCleanup(p.stop)
            return p.start()

        self.sample = mock("patrol.take_map", SimpleNamespace(dots=()))
        self.position = mock("patrol.offset", (0, 0))
        self.forward = mock("patrol.heading", (0, -1))
        self.ground = mock("patrol.ground_point", None)
        self.ground.side_effect = self.safe_ground
        self.change = mock("navigation.compare", 0.95)
        self.targets = mock("battle.find_targets", [])
        mock("battle.verified_aim", None).side_effect = lambda image, p, s: (p[0], p[1] + 28)
        self.health = mock("battle.target_health", None)

    @staticmethod
    def safe_ground(image, scale, direction, step):
        return image.shape[1] // 2, image.shape[0] // 2 + round((68 + direction[1] * 136) * scale)

    def see(self, now, hp=1):
        return self.battle.decide(self.frame, Hud(self.hud.origin, 1, hp, ()), now)

    def scan(self):
        self.assertFalse(self.see(0).has_input)
        for t in (1, 2, 3):
            self.assertEqual(self.see(t).camera, 1)
        self.assertFalse(self.see(3.5).has_input)
        self.ground.assert_not_called()

    def test_one_stride_then_interrupt_for_nearest_enemy(self):
        self.scan()
        self.battle.misses = 2
        walk = self.see(4)
        self.assertEqual(walk.stride, "W")
        self.assertTrue(walk.has_input)
        self.assertIsNone(walk.point)
        self.assertFalse(self.see(4.12).has_input)
        self.targets.return_value = [(655, 325), (1100, 243)]
        self.assertFalse(self.see(4.24).has_input)
        hit = self.see(4.40)
        self.assertEqual((hit.point, hit.clicks), ((660, 443), 1))
        self.assertTrue(hit.attack)
        self.assertIsNone(hit.stride)
        self.assertIsNone(self.patrol.departure)
        self.ground.assert_called_once()

    def test_heal_and_active_combat_preempt_walking(self):
        self.scan()
        self.assertFalse(self.see(4, 0.55).has_input)
        self.assertEqual(self.see(4.13, 0.55).key, "1")
        self.health.return_value = 1
        self.assertFalse(self.see(5).has_input)
        self.ground.assert_not_called()

    def test_wait_after_step_and_pause_if_stuck(self):
        self.scan()
        self.assertEqual(self.see(4).stride, "W")
        for t in (4.15, 4.55, 5.24):
            self.assertFalse(self.see(t).has_input)
        self.assertTrue(self.see(5.5).jump)
        self.assertFalse(self.see(6.8).has_input)
        for t in (7.8, 8.8, 9.8):
            self.assertEqual(self.see(t).camera, -1)
        self.assertEqual(self.see(10.8).stride, "S")
        self.assertTrue(self.see(12.3).jump)
        self.assertFalse(self.see(13.6).has_input)
        self.assertEqual(self.patrol.blocked_at, (0, 0))
        self.assertIsNone(self.patrol.start_step(self.frame, self.hud, 15))
        self.position.return_value = (2, 1)
        self.assertIsNotNone(self.patrol.start_step(self.frame, self.hud, 16))

    def test_invalid_start_never_follows_player(self):
        self.sample.return_value = None
        self.position.return_value = None
        self.see(0)
        self.battle.reset_tracking()
        self.sample.return_value = SimpleNamespace(dots=())
        self.position.return_value = (0, 0)
        self.assertIsNone(self.patrol.start_step(self.frame, self.hud, 7))
        self.assertIsNone(self.patrol.anchor)
        self.ground.assert_not_called()

    def test_must_recheck_position_on_exact_stride_frame(self):
        self.scan()
        # 分别在转向冷却结束前后模拟定位正常和定位丢失。
        ready = self.battle.search.next_turn
        self.assertLess(ready, 3.8)
        self.assertFalse(self.see(ready - .02).has_input)
        self.position.return_value = None
        self.assertTrue(self.see(ready + .02).camera)
        self.ground.assert_not_called()

    def test_unconfirmed_turns_do_not_count(self):
        self.change.return_value = 0.1
        for t in range(25):
            decision = self.see(t)
            self.assertIsNone(decision.point)
            self.assertIsNone(decision.stride)
        self.assertEqual(self.battle.search.empty_views, 0)
        self.ground.assert_not_called()

    def test_disabled_and_unsafe_ground(self):
        for options in (Options(attack=False), Options(scan=False), Options(patrol=False)):
            self.assertIsNone(Battle(options).patrol)
        self.scan()
        self.ground.side_effect = None
        self.assertTrue(self.see(4).camera)
        self.assertIsNone(self.patrol.departure)

    def test_origin_survives_battle_and_new_capture(self):
        self.see(0)
        anchor = self.patrol.anchor
        self.health.return_value = 0.8
        self.position.return_value = (12, 0)
        self.see(1)
        self.battle.reset_tracking()
        self.sample.return_value = SimpleNamespace(dots=((2, 0),))
        self.assertIs(self.patrol.anchor, anchor)
        self.assertIsNone(self.patrol.start_step(self.frame, self.hud, 10))
        self.assertTrue(self.patrol.near_edge)
        self.ground.assert_not_called()
        self.assertIs(self.position.call_args.args[0], anchor)

    def test_edge_threshold(self):
        for radius, limit in ((8, 4), (16, 9.6), (24, 14.4)):
            with self.subTest(radius=radius):
                patrol = Patrol(radius)
                self.assertFalse(patrol.near_edge)
                patrol.position = (limit - .01, 0)
                self.assertFalse(patrol.near_edge)
                patrol.position = (0, -limit)
                self.assertTrue(patrol.near_edge)
                with self.assertRaises(AttributeError):
                    patrol.near_edge = False

    def test_no_blind_step_near_or_beyond_edge(self):
        self.see(0)
        self.forward.return_value = None
        for i, displacement in enumerate(((9, 8), (16, 0), (0, -25)), 1):
            self.position.return_value = displacement
            self.assertIsNone(self.patrol.start_step(self.frame, self.hud, i))
        self.ground.assert_not_called()

    def test_known_heading_never_forces_step_at_edge(self):
        self.see(0)
        # 即使有朝向、圈内标记和可走的地面，靠近边界后也不发出移动。
        self.sample.return_value = SimpleNamespace(dots=((-3, 0),))
        for i, displacement in enumerate(((10, 0), (13, 0), (15, 1), (18, 0)), 1):
            self.position.return_value = displacement
            self.assertIsNone(self.patrol.start_step(self.frame, self.hud, i * 5))
            self.assertIsNone(self.patrol.departure)
        self.ground.assert_not_called()

    def test_scan_still_turns_without_clicking_at_edge(self):
        self.scan()
        self.position.return_value = (10, 0)
        decisions = [self.see(t) for t in range(4, 13)]
        self.assertTrue(any(d.camera for d in decisions))
        self.assertFalse(any(d.point or d.jump or d.stride for d in decisions))
        self.assertIsNone(self.patrol.departure)
        self.ground.assert_not_called()

    def test_step_requires_in_range_and_permitted_landing(self):
        self.see(0)
        self.position.return_value = (9, 0)
        with patch("patrol.ground_in_range", return_value=False) as check:
            self.assertIsNone(self.patrol.start_step(self.frame, self.hud, 1))
            self.assertEqual(check.call_count, 2)
        self.assertFalse(self.patrol.near_edge)
        self.assertIsNone(self.patrol.departure)
        # 即使距起点尚远，朝向无法确认也不能走；知道朝向后仍须通过巨怪避让检查。
        self.forward.return_value = None
        self.assertIsNone(self.patrol.start_step(self.frame, self.hud, 2))
        self.forward.return_value = (0, -1)
        self.assertIsNone(self.patrol.start_step(self.frame, self.hud, 3, permit=lambda p: False))
        step = self.patrol.start_step(self.frame, self.hud, 4, permit=lambda p: p[1] > 473)
        self.assertEqual(step.stride, "S")
        self.assertIsNone(step.point)

    def test_never_walk_with_an_unknown_or_invalid_heading(self):
        self.see(0)
        for index, direction in enumerate((None, (0, 0), (float("nan"), 0)), 1):
            self.forward.return_value = direction
            self.assertIsNone(self.patrol.start_step(self.frame, self.hud, index))
        self.ground.assert_not_called()

    def test_sideways_and_short_ground_do_not_authorize_an_axial_step(self):
        self.see(0)
        self.ground.side_effect = [(665, 337), (642, 577)]
        self.assertIsNone(self.patrol.start_step(self.frame, self.hud, 1))
        self.assertIsNone(self.patrol.departure)
        self.assertEqual(self.patrol.steps, 0)
        self.ground.side_effect = [(650, 337), (642, 609)]
        action = self.patrol.start_step(self.frame, self.hud, 2)
        self.assertEqual(action.stride, "S")
        self.assertIsNone(action.point)
        self.assertIsNone(self.patrol.start_step(self.frame, self.hud, 10))

    def test_nearest_in_range_marker_only_suggests_direction(self):
        self.see(0)
        self.position.return_value = (7, 0)
        self.sample.return_value = SimpleNamespace(dots=((10, 0), (0, 5), (0, -12)))
        step = self.patrol.start_step(self.frame, self.hud, 1)
        self.assertEqual(step.stride, "S")
        self.assertIsNone(step.point)
        self.assertEqual(self.ground.call_args.args[2], (0, 1))

    def test_map_direction_rotates_with_camera(self):
        for angle in range(0, 360, 15):
            h = (math.cos(math.radians(angle)), math.sin(math.radians(angle)))
            for delta, expected in [(h, (0, -1)), ((-h[1], h[0]), (1, 0))]:
                self.assertAlmostEqual(math.dist(screen_direction(delta, h), expected), 0)

    def test_continuous_patrol_keeps_original_center(self):
        """模拟向外走到边界后多次尝试巡逻，只有重新进入内圈才准继续走。"""
        for radius in (8, 16, 24):
            patrol = Battle(Options(radius=radius)).patrol
            self.position.return_value = (0, 0)
            patrol.observe(self.frame, 1, 0)
            origin = patrol.anchor
            x = 0
            limit = min(radius * .60, radius - 4)
            for i in range(60):
                now = 1 + i * 6
                self.forward.return_value = (1, 0)
                before = self.ground.call_count
                decision = patrol.start_step(self.frame, self.hud, now)
                self.assertIs(patrol.anchor, origin)
                if x >= limit:
                    self.assertIsNone(decision)
                    self.assertEqual(self.ground.call_count, before)
                    self.assertIsNone(patrol.departure)
                    continue
                self.assertIsNone(decision.point)
                self.assertEqual(decision.stride, "W")
                self.assertEqual(self.ground.call_args.args[2], (0, -1))
                x += 2
                self.position.return_value = (x, 0)
                self.assertIsNone(patrol.moving(self.frame, self.hud, now + 1.5))
            self.assertGreaterEqual(patrol.distance, limit)
            self.assertLessEqual(patrol.distance, radius)
            self.position.return_value = (1, 0)
            self.assertIsNotNone(patrol.start_step(self.frame, self.hud, now + 6))
            self.assertIs(patrol.anchor, origin)


class RecordedPatrolTests(unittest.TestCase):
    @unittest.skipUnless(Path(".samples/patrol_home.png").exists(), "本地没有往返实拍")
    def test_walk_turn_return_and_nearby_enemy(self):
        def frame(name):
            return cv2.imread(f".samples/patrol_{name}.png")

        before, right, turned, back, home = map(frame, ("before", "right", "turned", "return_start", "home"))
        anchor = take_map(before, 1)
        for image in (right, turned, back):
            self.assertEqual(offset(anchor, take_map(image, 1)), (2, -1))
        self.assertEqual(offset(anchor, take_map(home, 1)), (0, 0))
        direction = screen_direction((-2, 1), heading(back, 1))
        point = ground_point(back, 1, direction, 155)
        self.assertLess(math.dist(point, (827, 440)), 35)
        battle = Battle(Options())
        battle.patrol.observe(before, 1, 0)
        step = battle.patrol.start_step(before, read_hud(before), 1)
        self.assertEqual(step.stride, "W")
        self.assertIsNone(step.point)
        self.assertFalse(battle.decide(right, read_hud(right), 1.2).has_input)
        hit = battle.decide(right, read_hud(right), 1.4)
        self.assertEqual(hit.clicks, 1)
        self.assertLess(math.dist(hit.point, (1037, 497)), 15)


if __name__ == "__main__":
    unittest.main()
