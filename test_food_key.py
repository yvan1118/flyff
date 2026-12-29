"""回血键解析与决策保护。"""

import unittest
from unittest.mock import patch

from battle import Battle, Options
from food_key import food_key


class FoodKeyTests(unittest.TestCase):
    def test_single_slot(self):
        for n in "1234567890":
            self.assertEqual(food_key(n), n)
            for prefix in ("Ctrl", "Alt"):
                self.assertEqual(food_key(f" {prefix.upper()} ＋ {n} "), f"{prefix}+{n}")
        for bad in (None, False, 2, "", "11", "1,2", "Ctrl +", "Alt+F4", "Shift+7", "Ctrl+Alt+3"):
            self.assertIsNone(food_key(bad))

    def test_health_threshold_and_cooldown(self):
        battle = Battle(Options(food_key="Ctrl+1", threshold=65))
        self.assertIsNone(battle._heal(.65, 0))
        self.assertFalse(battle._heal(.64, .1).has_input)
        self.assertEqual(battle._heal(.63, .2).key, "Ctrl+1")
        self.assertFalse(battle._heal(.63, .5).has_input)
        self.assertEqual(battle._heal(.63, 3.1).key, "Ctrl+1")
        self.assertTrue(battle._heal(.63, 6).stop)

    def test_only_the_named_slot_may_be_used(self):
        battle = Battle(Options(food_key="Ctrl+1"))
        with patch("battle.combo_slot") as slot, patch("battle.empty_slot") as digit:
            slot.return_value = None
            self.assertIn("展开", battle.food_missing(None, 1))
            slot.return_value = ((100, 100), True)
            self.assertIn("Ctrl+1 快捷格为空", battle.food_missing(None, 1))
            slot.return_value = ((100, 100), False)
            self.assertIsNone(battle.food_missing(None, 1))
            digit.assert_not_called()
        self.assertIsNone(Battle(Options(heal=False, food_key="Alt+1")).food_missing(None, 1))
