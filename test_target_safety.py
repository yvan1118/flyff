"""保护动作和实拍回放均不需要连接游戏。"""

from pathlib import Path
import unittest
from unittest.mock import patch

import cv2
import numpy as np

from battle import Battle, Options
from hud import Hud
from replay_check import replay
from target_safety import dangerous_target


class TargetSafetyTests(unittest.TestCase):
    def setUp(self):
        self.frame = np.zeros((720, 1280, 3), dtype=np.uint8)
        self.hud = Hud((0, 0), 1, .45, ())
        self.battle = Battle(Options())
        self.health = self.enterContext(patch("battle.target_health", return_value=.99))

    def test_dangerous_lock_is_cancelled_before_healing_or_jumping(self):
        self.battle.owned = True
        with patch("battle.dangerous_target", return_value=True):
            self.assertTrue(self.battle.decide(self.frame, self.hud, 0).cancel_target)
            self.assertFalse(self.battle.decide(self.frame, self.hud, .3).has_input)
            self.health.return_value = None
            self.assertTrue(self.battle.decide(self.frame, self.hud, .9).stop)

    def test_missing_food_does_not_issue_escape_for_user_target(self):
        with patch("battle.empty_slot", return_value=True):
            action = self.battle.decide(self.frame, self.hud, 0)
            self.assertTrue(action.stop)
            self.assertFalse(action.has_input)

    def test_missing_food_while_in_combat_releases_only_own_target(self):
        self.battle.owned = True
        with patch("battle.empty_slot", return_value=True):
            self.assertTrue(self.battle.decide(self.frame, self.hud, 0).cancel_target)
            self.assertFalse(self.battle.decide(self.frame, self.hud, .2).has_input)
            self.health.return_value = None
            self.assertTrue(self.battle.decide(self.frame, self.hud, 1).stop)


class RecordedTargetTests(unittest.TestCase):
    @unittest.skipUnless(Path(".samples/proof_field_10.png").exists(), "缺少实拍样本")
    def test_giant_and_regular_health_bars(self):
        for index in (2, 3, 9, 10):
            image = cv2.imread(f".samples/proof_field_{index}.png")
            for scale in (.75, .9, 1, 1.25, 1.5, 2):
                scaled = cv2.resize(image, None, fx=scale, fy=scale)
                self.assertEqual(dangerous_target(scaled, scale), index >= 9, (index, scale))

    @unittest.skipUnless(Path(".samples/proof_town.png").exists(), "缺少实拍样本")
    def test_offline_replay(self):
        replay(Path(".samples"), lambda line: None)
