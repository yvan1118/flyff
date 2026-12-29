"""以模拟山坡、目标血条和真实时间间隔覆盖巡怪与脱困决策。"""

from pathlib import Path
import unittest
from unittest.mock import patch

import cv2
import numpy as np

from battle import Battle, Options
from hud import Hud, read_hud
from test_minimap import _scene


class NavigationTests(unittest.TestCase):
    def setUp(self):
        self.battle = Battle(Options(patrol=False, radius=16))
        self.hud = Hud((5, 90), 1, 1, ())
        self.a = np.full((810, 1285, 3), (77, 143, 170), np.uint8)
        self.b = np.full_like(self.a, (100, 182, 210))
        self.a[90:330, -300:] = self.b[90:330, -300:] = _scene()
        self.near = (655, 325)
        self.far = (1100, 243)

    def see(self, now, points=(), target=None, hp=1, image=None):
        with patch("battle.target_health", return_value=target), \
                patch("battle.find_targets", return_value=list(points)), \
                patch("battle.verified_aim", side_effect=lambda image, p, s: (p[0], p[1]+28)):
            hud = Hud(self.hud.origin, 1, hp, ())
            return self.battle.decide(self.a if image is None else image, hud, now)

    def chase(self):
        self.assertFalse(self.see(0, [self.near]).has_input)
        self.assertIsNotNone(self.see(0.14, [self.near]).point)
        self.assertFalse(self.see(0.35, target=1).has_input)

    def test_empty_view_turns_and_requires_two_new_observations(self):
        self.assertFalse(self.see(0).has_input)
        self.assertEqual(self.see(1).camera, 1)
        self.assertFalse(self.see(1.2, [self.near], image=self.b).has_input)
        self.assertFalse(self.see(1.75, [self.near], image=self.b).has_input)
        hit = self.see(1.91, [self.near], image=self.b)
        self.assertEqual(hit.point, (660, 443))
        self.assertEqual(hit.clicks, 1)

    def test_far_probe_can_find_closer_on_other_side(self):
        self.assertEqual(self.see(0, [self.far]).camera, 1)
        self.assertEqual(self.see(1, [self.far], image=self.b).camera, -1)
        self.assertEqual(self.see(2, [self.far]).camera, -1)
        self.assertFalse(self.see(3, [self.near, self.far], image=self.b).has_input)
        self.assertEqual(self.see(3.15, [self.near, self.far], image=self.b).point, (660, 443))

    def test_far_only_returns_to_original_direction(self):
        actions = [self.see(i, [self.far], image=self.b if i % 2 else self.a) for i in range(5)]
        self.assertEqual([a.camera for a in actions], [1, -1, -1, 1, 0])
        self.assertIsNotNone(self.see(4.2, [self.far]).point)

    def test_turn_no_effect_uses_drag_then_backs_off(self):
        self.see(0)
        self.assertTrue(self.see(1).camera)
        self.assertGreater(self.see(1.8).drag[2], 0)
        self.assertFalse(self.see(2.6).has_input)
        self.assertFalse(self.see(6).has_input)
        self.assertFalse(self.see(6.2, [self.near]).has_input)
        self.assertIsNotNone(self.see(6.4, [self.near]).point)

    def test_empty_area_eventually_reverses(self):
        self.see(0)
        for step in range(1, 13):
            self.assertEqual(self.see(step, image=self.a if step % 2 else self.b).camera, 1)
        self.assertFalse(self.see(13).has_input)
        self.assertFalse(self.see(14).has_input)
        self.assertEqual(self.see(16).camera, -1)

    def test_repeated_misses_change_angle_before_retry(self):
        for t in (0, 1.7):
            self.assertFalse(self.see(t, [self.near]).has_input)
            self.assertIsNotNone(self.see(t + 0.15, [self.near]).point)
        self.assertEqual(self.see(3.2, [self.near]).camera, 1)
        self.assertFalse(self.see(3.4, [self.near]).has_input)

    def test_damage_after_jump_prevents_further_detour(self):
        self.chase()
        self.see(1.15, target=1)
        self.see(1.95, target=1)
        self.assertFalse(self.see(2.75, target=1).has_input)
        self.assertTrue(self.see(3.65, target=1).jump)
        for t in range(4, 10):
            self.assertFalse(self.see(t, target=.55).has_input)

    def test_finished_attack_reselects_in_half_a_second(self):
        self.chase()
        self.see(1.5, target=.22)
        # 原来的名字仍然留在脚边，下一只活怪从另一侧进入可见范围。
        living = (475, 343)
        for now in (1.63, 1.76, 1.89):
            self.assertFalse(self.see(now, [self.near, living, self.far]).has_input)
        hit = self.see(2.02, [self.near, living, self.far])
        self.assertTrue(hit.attack)
        self.assertEqual(hit.point, (480, 461))
        self.assertEqual(hit.clicks, 1)

    def test_after_kill_checks_side_before_chasing_only_distant_monster(self):
        self.chase()
        self.see(1.5, target=.22)
        self.see(1.63)
        self.see(1.76)
        self.assertTrue(self.see(1.89, [self.far]).camera)
        self.assertFalse(self.see(2.32, [self.near], image=self.b).has_input)
        self.assertEqual(self.see(2.48, [self.near], image=self.b).point, (660, 443))

    def test_settled_kill_needs_three_empty_frames_and_two_sightings(self):
        self.chase()
        self.see(1.5, target=.22)
        living = (475, 343)
        self.assertFalse(self.see(1.58, [self.near, living]).has_input)
        self.assertFalse(self.see(1.66, [self.near, living]).has_input)
        self.battle.confirm_settlement(1.66)
        self.assertFalse(self.see(1.74, [self.near, living]).has_input)
        self.assertEqual(self.battle.candidate, living)
        self.assertEqual(self.see(1.82, [self.near, living]).point, (480, 461))

    def test_exp_confirmed_but_health_returned_no_new_attack(self):
        self.chase()
        self.see(1.5, target=.22)
        self.see(1.58)
        self.see(1.66)
        self.battle.confirm_settlement(1.66)
        for t in (1.74, 1.82, 1.96):
            self.assertFalse(self.see(t, [self.near], target=.13).has_input)
        self.assertTrue(self.battle.owned)

    def test_hover_skip_affects_only_one_name(self):
        other = (704, 325)
        self.battle.defer_hover(self.near, 1)
        self.assertFalse(self.see(1.1, [self.near, other]).has_input)
        self.assertEqual(self.see(1.2, [self.near, other]).point, (709, 443))

    def test_brief_loss_never_retargets_a_living_monster(self):
        self.chase()
        self.see(1.5, target=.62)
        for t, hp in [(1.64, None), (1.9, None), (2.02, .5), (2.2, None), (2.42, None)]:
            self.assertFalse(self.see(t, [self.near], target=hp).has_input)
        self.assertTrue(self.battle.owned)

    def test_camera_uses_new_stable_frames_after_turn(self):
        self.see(0)
        self.assertTrue(self.see(1).camera)
        for now in (1.23, 1.39):
            self.assertFalse(self.see(now, [self.near], image=self.b).has_input)
        self.assertTrue(self.see(1.52, [self.near], image=self.b).attack)

    def test_stuck_jump_then_cancel_without_ground_click(self):
        self.chase()
        for t in (1.15, 1.95):
            self.assertFalse(self.see(t, target=1).has_input)
        self.assertFalse(self.see(2.75, target=1).has_input)
        self.assertTrue(self.see(3.65, target=1).jump)
        for t in (4.2, 5.1, 5.9):
            self.assertFalse(self.see(t, target=1).has_input)
        move = self.see(6.7, target=1)
        self.assertTrue(move.cancel_target)
        self.assertIsNone(move.point)
        self.assertFalse(self.see(7.1, [self.near], target=1).has_input)
        self.assertFalse(self.see(7.8, [self.near]).has_input)
        self.assertFalse(self.see(8.0, [self.near]).has_input)
        alternate = (415, 315)
        self.assertFalse(self.see(12.4, [self.near, alternate]).has_input)
        self.assertEqual(self.see(12.6, [self.near, alternate]).point, (420, 433))

    def test_no_jump_while_moving_or_while_target_loses_hp(self):
        self.chase()
        for i in range(1, 6):
            self.assertFalse(self.see(0.35 + i, target=1, image=self.b if i % 2 else self.a).has_input)
        for t in (6, 7, 8, 9):
            self.assertFalse(self.see(t, target=0.6).has_input)

    def test_healing_preempts_navigation_and_window_change_resets(self):
        self.chase()
        self.see(1.15, target=1)
        self.see(1.95, target=1)
        self.assertFalse(self.see(2.75, target=1, hp=0.5).has_input)
        self.assertEqual(self.see(2.9, target=1, hp=0.5).key, "1")
        self.battle.reset_tracking()
        self.assertFalse(self.see(4, target=1).has_input)
        self.assertFalse(self.see(7, target=1).has_input)

    def test_cannot_click_ground_with_or_without_monsters_underfoot(self):
        self.chase()
        for i in range(1, 15):
            result = self.see(.35 + i * .55, [(508, 415), (772, 415)], target=1)
            self.assertIsNone(result.point)
            self.assertIsNone(result.stride)

    def test_disabled_and_monitor_only(self):
        self.battle = Battle(Options(scan=False, dodge=False))
        self.assertFalse(self.see(0).has_input)
        self.assertFalse(self.see(3).has_input)
        self.chase()
        for t in (1.2, 2, 3, 4, 5):
            self.assertFalse(self.see(t, target=1).has_input)
        self.battle = Battle(Options(attack=False))
        for t in (1, 3, 5):
            self.assertFalse(self.see(t, [self.far]).has_input)

    @unittest.skipUnless(Path(".samples/near1b.png").exists(), "本地没有实拍图")
    def test_real_game_replay_after_empty_view(self):
        def frame(name, t):
            image = cv2.imread(f".samples/{name}.png")
            return self.battle.decide(image, read_hud(image), t)
        self.assertFalse(frame("now", 0).has_input)
        self.assertEqual(frame("now", 1).camera, 1)
        self.assertFalse(frame("near1a", 1.85).has_input)
        self.assertEqual(frame("near1b", 2).point, (663, 482))
        self.assertFalse(frame("nlock1", 2.2).has_input)


if __name__ == "__main__":
    unittest.main()
