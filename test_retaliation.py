"""验证受伤时的选怪顺序和不允许补点地面的场景。"""

from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import numpy as np

from assistant_app import Assistant
from battle import Battle, Options
from hud import Hud
from navigation import Decision
from retaliation import Retaliation


class ResponseTests(unittest.TestCase):
    def setUp(self):
        self.image = np.zeros((720, 1280, 3), np.uint8)
        self.battle = Battle(Options(radius=24, heal=False, scan=False))
        self.battle.area.position = (0, 0)
        self.enterContext(patch.object(self.battle.area, "observe"))
        self.enterContext(patch("battle.heading", return_value=(0, -1)))
        self.targets = self.enterContext(patch("battle.find_targets"))
        self.health = self.enterContext(patch("battle.target_health", return_value=None))
        self.aim = self.enterContext(patch("battle.verified_aim", side_effect=lambda f,p,s,**kw: (p[0],p[1]+25)))
        self.near, self.closing, self.far = (565, 373), (760, 373), (1030, 373)

    def see(self, now, hp, *points):
        self.targets.return_value = list(points)
        return self.battle.decide(self.image, Hud((0, 0), 1, hp, ()), now)

    def test_priority_requires_damage_and_stable_body(self):
        self.see(0, 1, self.near, (793, 373))
        self.assertFalse(self.see(.14, .93, self.near, self.closing).has_input)
        action = self.see(.28, .93, self.near, self.closing)
        self.assertIn("反击", action.message)
        self.assertEqual(action.point, (760, 398))
        self.assertTrue(action.attack)

    def test_low_initial_health_and_no_damage_still_selects_nearest(self):
        self.see(0, .7, self.near, (793, 373))
        self.assertEqual(self.see(.14, .7, self.near, self.closing).point, (565, 398))

    def test_recent_hurt_never_bypasses_visibility_or_safety(self):
        self.see(0, 1, self.near, (793, 373))
        self.aim.side_effect = lambda f,p,s,**kw: None if p == self.closing else (565, 398)
        self.assertEqual(self.see(.14, .93, self.near, self.closing).point, (565, 398))

    def test_no_fallback_click_when_bodies_are_obscured(self):
        self.aim.side_effect = None
        self.aim.return_value = None
        for i in range(8):
            self.assertFalse(self.see(i*.15, 1 - i*.03, self.near, self.closing).has_input)

    def test_hurt_during_distant_chase_rechecks_before_switching(self):
        self.see(0, 1, self.far)
        self.assertTrue(self.see(.15, 1, self.far).attack)
        self.health.return_value = 1
        self.assertFalse(self.see(.3, 1, self.far).has_input)
        self.assertFalse(self.see(.45, .94, self.closing, self.far).has_input)
        self.assertTrue(self.see(.59, .94, self.closing, self.far).cancel_target)
        self.health.return_value = None
        self.assertFalse(self.see(.95, .94, self.closing, self.far).has_input)
        self.assertFalse(self.see(1.48, .94, self.closing, self.far).has_input)
        response = self.see(1.62, .94, self.closing, self.far)
        self.assertEqual(response.point, (760, 398))
        self.assertIn("反击", response.message)

    def test_no_retarget_while_engaged(self):
        self.see(0, 1, self.near)
        self.see(.15, 1, self.near)
        for i, health in enumerate((1, .8, .6)):
            self.health.return_value = health
            self.assertFalse(self.see(.3 + i*.15, .9 - i*.03, self.closing).has_input)

    def test_damage_expires_and_session_reset_forgets_it(self):
        tracker = Retaliation()
        tracker.observe(1, 0)
        tracker.observe(.88, .1)
        self.assertTrue(tracker.active(.4))
        self.assertFalse(tracker.active(2))
        tracker.observe(.6, 2)
        self.assertFalse(tracker.active(2))

    def test_contact_exception_only_after_injury_and_inside_limit(self):
        self.battle.area.position = (19, 0)
        self.assertFalse(self.see(0, 1, self.closing).has_input)
        self.assertFalse(self.see(.15, 1, self.closing).has_input)
        self.assertIsNone(self.battle.candidate)
        self.assertFalse(self.see(.30, .90, self.closing).has_input)
        self.battle.area.position = (22, 0)
        self.assertFalse(self.see(.45, .90, self.closing).has_input)
        self.assertIsNone(self.battle.candidate)
        self.battle.area.position = (19, 0)
        self.assertFalse(self.see(.6, .90, self.closing).has_input)
        self.assertTrue(self.see(.75, .90, self.closing).attack)

    def test_giant_exclusion_still_applies_to_counter(self):
        self.see(0, 1, self.near)
        with patch.object(self.battle.danger, "can_start", return_value=False):
            for now in (.15, .3, .45):
                self.assertFalse(self.see(now, .91, self.near).has_input)
                self.assertIsNone(self.battle.candidate)

    def test_hurt_waits_briefly_for_attacker_before_selecting_distant_monster(self):
        self.see(0, 1, self.far)
        for now in (.15, .3, .45, .60):
            self.assertFalse(self.see(now, .92, self.far).has_input)
        self.assertTrue(self.see(.75, .92, self.far).attack)

    def test_last_food_never_causes_a_new_attack_or_an_early_cancel_on_hit(self):
        self.battle.options = Options(radius=24, heal=True)
        self.see(0, 1, self.near)
        self.assertTrue(self.see(.15, .92, self.near).attack)
        self.health.return_value = 1
        self.see(.3, .64, self.near)
        self.health.return_value = .72
        self.assertEqual(self.see(.45, .64, self.near).key, "1")
        with patch("battle.empty_slot", return_value=True):
            stay = self.see(.6, .95, self.near)
            self.assertFalse(stay.has_input or stay.stop)
            self.health.return_value = None
            stop = self.see(.75, .95, self.near, self.closing)
            self.assertTrue(stop.stop)
            self.assertFalse(stop.has_input)

    def test_expired_frame_restores_state_without_marking_miss(self):
        app = Assistant.__new__(Assistant)
        app.check = False
        app.session = Mock()
        app.status = Mock()
        previous = Battle(Options())
        previous.candidate = self.near
        app.controller = self.battle
        action = Decision("攻击", point=self.near, attack=True)
        with patch("assistant_app.stale_attack", return_value=True):
            app.execute(action, SimpleNamespace(timestamp=0), previous)
        app.session.send.assert_not_called()
        self.assertIs(app.controller, previous)
        self.assertIsNone(previous.candidate)
        self.assertEqual(previous.misses, 0)


if __name__ == "__main__":
    unittest.main()
