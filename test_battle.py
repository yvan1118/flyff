"""用模拟识别结果和时间测试战斗决策，无需打开游戏。"""

import unittest
from unittest.mock import DEFAULT, patch

import cv2
import numpy as np

from battle import Battle, Decision, Options
from hud import Hud
from test_minimap import _scene


class BattleTests(unittest.TestCase):
    def setUp(self):
        recognition = patch.multiple(
            "battle", target_health=DEFAULT, find_targets=DEFAULT, verified_aim=DEFAULT
        )
        mocks = recognition.start()
        self.addCleanup(recognition.stop)
        self.health = mocks["target_health"]
        self.targets = mocks["find_targets"]
        self.aim = mocks["verified_aim"]
        self.aim.return_value = (303, 242)
        self.frame = np.zeros((992, 1612, 3), np.uint8)
        self.frame[92:392, -375:] = cv2.resize(_scene(), (375, 300))
        self.battle = Battle(Options(food_key="3", scan=False, dodge=False, radius=16))

    def observe(self, now, *, hp=1.0, target=None, points=()) -> Decision:
        """模拟一帧，目标列表按离角色从近到远排列。"""
        self.health.return_value = target
        self.targets.return_value = list(points)
        hud = Hud(origin=(12, 92), scale=1.25, hp=hp, buffs=())
        return self.battle.decide(self.frame, hud, now)

    def assert_idle(self, decision):
        self.assertFalse(decision.has_input)
        self.assertIsNone(decision.point)
        self.assertIsNone(decision.key)
        self.assertFalse(decision.stop)

    def assert_stopped(self, decision):
        self.assertTrue(decision.stop)
        self.assertIsNone(decision.point)
        self.assertIsNone(decision.key)

    def test_nearest_confirmed_twice_and_mapped_to_window(self):
        """最近的怪略有移动，使用第二帧的点击位置，再加上游戏区域偏移。"""
        far = (700, 250)
        self.assert_idle(self.observe(0, points=[(280, 210), far]))
        # 先比较相邻两帧身体和姓名的位置，变化太大时不得点地，稳定后才点击。
        self.aim.assert_called_once()
        self.assert_idle(self.observe(0.2, points=[(306, 210), far]))
        result = self.observe(0.35, points=[(306, 210), far])
        self.assertEqual(self.aim.call_count, 3)
        self.assertTrue(result.attack)
        self.assertTrue(np.shares_memory(self.frame, self.aim.call_args.args[0]))
        self.assertEqual(self.aim.call_args.args[0].shape, (900, 1600, 3))
        self.assertEqual(self.aim.call_args.args[1:], ((306, 210), 1.25))
        self.assertEqual(result.point, (315, 334))
        self.assert_idle(self.observe(0.5, points=[(306, 210), far]))
        self.assertEqual(self.targets.call_count, 3)

    def test_new_nearest_restarts_confirmation(self):
        first, second = (500, 200), (300, 210)
        self.assert_idle(self.observe(0, points=[first, second]))
        self.assert_idle(self.observe(0.2, points=[second, first]))
        self.assertEqual(self.aim.call_count, 2)
        self.assertIsNotNone(self.observe(0.4, points=[second, first]).point)
        self.assertEqual(self.aim.call_count, 3)
        self.assertEqual(self.aim.call_args.args[1:], (second, 1.25))

    def test_missing_frame_breaks_confirmation(self):
        points = [(300, 210)]
        self.assert_idle(self.observe(0, points=points))
        self.assert_idle(self.observe(0.2))
        self.assert_idle(self.observe(0.4, points=points))
        self.assertIsNotNone(self.observe(0.6, points=points).point)

    def test_healing_requires_confirmation_and_respects_cooldown(self):
        """短暂掉血不触发，连续两次补血无效则在第三次按键前停下。"""
        self.assert_idle(self.observe(0, hp=0.55))
        self.assert_idle(self.observe(0.2, hp=0.70))
        self.assert_idle(self.observe(0.4, hp=0.55))
        self.assertEqual(self.observe(0.6, hp=0.55).key, "3")
        self.assert_idle(self.observe(3.3, hp=0.54))
        self.assertEqual(self.observe(3.5, hp=0.54).key, "3")
        self.assert_idle(self.observe(6.2, hp=0.53))
        self.assert_stopped(self.observe(6.4, hp=0.53))

    def test_healing_progress_resets_failures_during_combat(self):
        self.assert_idle(self.observe(0, hp=0.31, target=1.0))
        for now, hp in [(0.2, 0.31), (3.1, 0.31), (6.0, 0.5)]:
            result = self.observe(now, hp=hp, target=0.8)
            self.assertEqual(result.key, "3")
            self.assertIsNone(result.point)
            self.assertFalse(result.stop)
        self.targets.assert_not_called()

    def test_fighting_waits_for_target_to_disappear_before_switching(self):
        self.assert_idle(self.observe(0, target=1.0))
        self.assert_idle(self.observe(1.5, target=0.4))
        self.assert_idle(self.observe(2.0, target=0.0))
        self.assert_idle(self.observe(3.5))
        self.targets.assert_not_called()
        points = [(300, 210)]
        self.assert_idle(self.observe(3.9, points=points))
        self.assertIsNotNone(self.observe(4.1, points=points).point)

    def test_stall_timer_restarts_when_target_loses_health(self):
        self.assert_idle(self.observe(0, target=1.0))
        self.assert_idle(self.observe(9.0, target=0.8))
        self.assert_idle(self.observe(18.9, target=0.8))
        self.assert_stopped(self.observe(19.1, target=0.8))
        self.targets.assert_not_called()
        self.aim.assert_not_called()

    def test_four_unsuccessful_locks_stop_further_clicks(self):
        points = [(300, 210)]
        for now in (0, 2, 4, 6):
            self.assert_idle(self.observe(now, points=points))
            self.assertIsNotNone(self.observe(now + 0.2, points=points).point)
        self.assert_stopped(self.observe(8, points=points))
        self.assertEqual(self.aim.call_count, 8)
        self.assertEqual(self.battle.misses, 4)

    def test_empty_player_health_stops_without_action(self):
        self.assert_stopped(self.observe(0, hp=0, points=[(300, 210)]))
        self.health.assert_not_called()

    def test_preselected_full_bar_leads_to_one_click_without_repeating(self):
        points = [(500, 300)]
        with patch("battle.ordinary_target", return_value=True):
            self.assert_idle(self.observe(0, target=1, points=points))
            self.assert_idle(self.observe(.32, target=1, points=points))
            click = self.observe(.78, target=1, points=points)
            self.assertTrue(click.attack)
            self.assertEqual((click.point, click.clicks), ((315, 334), 1))
            for t, hp in [(1, 1), (1.25, 1), (1.6, .8), (2, .35)]:
                self.assert_idle(self.observe(t, target=hp, points=points))
            self.assertTrue(self.battle.damage_seen)
            self.assertEqual(self.aim.call_count, 3)

    def test_preselected_monster_already_taking_damage_is_not_reselected(self):
        with patch("battle.ordinary_target", return_value=True):
            for t, hp in [(0, 1), (.45, .9), (.95, .75), (2.5, .75)]:
                self.assert_idle(self.observe(t, target=hp, points=[(500, 300)]))
        self.aim.assert_called_once()
        self.assertFalse(self.battle.owned)

    def test_preselected_target_still_requires_location_and_radius(self):
        self.battle = Battle(Options(heal=False, scan=False, radius=8))
        with patch("battle.ordinary_target", return_value=True):
            for t in (0, .9, 1.3, 11.1):
                self.assert_idle(self.observe(t, target=1, points=[(80, 98)]))
            self.frame[:] = 0
            for t in (12, 13):
                self.assert_idle(self.observe(t, target=1, points=[(760, 440)]))
            self.aim.assert_not_called()


if __name__ == "__main__":
    unittest.main()
