"""验证实战验收不能把投递成功、一次掉血或一次闪烁算作完成。"""

from pathlib import Path
import unittest
from unittest.mock import Mock

import cv2
import numpy as np

from combat_check import CombatCheck
from hud import Hud, read_hud
from navigation import Decision
from targets import target_health


class CombatCheckTests(unittest.TestCase):
    @unittest.skipUnless(Path(".samples/proof_handoff_live28.png").exists(), "本地没有黄昏场景实拍")
    def test_sunset_background_cannot_reset_active_hit(self):
        """人物面板旁边的黄天和草地不能改变缩放，导致已掉血的目标漏记结算。"""
        for i in range(22, 29):
            pic = cv2.imread(f".samples/proof_handoff_live{i}.png")
            frame = cv2.copyMakeBorder(pic, 177, 0, 0, 0, cv2.BORDER_CONSTANT)
            hud = read_hud(frame)
            self.assertEqual((hud.origin, hud.scale), ((0, 177), 1.0))
            if i == 22:
                self.check.sent(self.click, frame, hud)
            else:
                self.check.observe(frame, hud, target_health(pic, hud.scale), 0)
        self.assertEqual((self.check.hits, self.check.finished, self.check.confirmed), (1, 1, 1))

    def setUp(self):
        self.check = CombatCheck(Mock())
        self.hud = Hud((0, 0), 1, 1, ())
        self.first = np.zeros((180, 320, 3), np.uint8)
        self.last = self.first.copy()
        self.last[86:94, 160:166, 2] = 255
        self.click = Decision("攻击", point=(88, 114), attack=True)

    def hit(self):
        self.check.sent(self.click, self.first, self.hud)
        for hp in [1, .5]:
            self.check.observe(self.first, self.hud, hp, 1.4)

    def test_only_stable_experience_change_after_damage_counts_once(self):
        self.hit()
        self.assertEqual(self.check.hits, 1)
        for frame in [self.last, self.first, self.last]:
            self.check.observe(frame, self.hud, None, 1.7)
        self.assertEqual(self.check.confirmed, 0)
        for _ in range(4):
            self.check.observe(self.last, self.hud, None, 1.6)
        self.assertEqual(self.check.confirmed, 1)
        self.assertEqual(self.check.max_distance, 1.7)

    def test_full_health_to_zero_needs_three_missing_frames(self):
        self.check.sent(self.click, self.first, self.hud)
        for hp in (1, 0, 0, None, None):
            self.check.observe(self.first, self.hud, hp, 1)
        self.assertEqual((self.check.hits, self.check.finished, self.check.confirmed), (0, 0, 0))
        for _ in range(5):
            self.check.observe(self.first, self.hud, None, 1)
        self.assertEqual((self.check.hits, self.check.finished, self.check.confirmed), (1, 1, 0))
        self.assertTrue(any("降至 0%" in call.args[0] for call in self.check.log.call_args_list))

    def test_instant_kill_keeps_stable_experience_requirement(self):
        self.check.sent(self.click, self.first, self.hud)
        for hp in (1, 0, None, None):
            self.check.observe(self.last, self.hud, hp, 1)
        self.assertEqual(self.check.confirmed, 0)
        # 第三帧经验字样又复原，仅确认目标消失，仍要等待两帧相同的新经验。
        self.check.observe(self.first, self.hud, None, 1)
        self.assertEqual((self.check.hits, self.check.finished, self.check.confirmed), (1, 1, 0))
        self.check.observe(self.last, self.hud, None, 1)
        self.assertEqual(self.check.confirmed, 0)
        self.check.observe(self.last, self.hud, None, 1)
        self.assertEqual((self.check.hits, self.check.finished, self.check.confirmed), (1, 1, 1))

    def test_spurious_zero_or_lost_bar_and_experience_alone_do_not_count(self):
        for values in [(1, 0, 1), (1, 0, None, None, 1), (1, 1), (0, 0)]:
            with self.subTest(values=values):
                self.check.sent(self.click, self.first, self.hud)
                for hp in (*values, None, None, None, None):
                    self.check.observe(self.last, self.hud, hp, 1)
                self.assertEqual((self.check.hits, self.check.finished, self.check.confirmed), (0, 0, 0))

    def test_zero_pending_is_cleared_by_cancel_or_new_attack(self):
        for action in (Decision("取消", cancel_target=True), self.click):
            with self.subTest(action=action.message):
                self.check.sent(self.click, self.first, self.hud)
                for hp in (1, 0, None):
                    self.check.observe(self.last, self.hud, hp, 1)
                self.check.sent(action, self.first, self.hud)
                for hp in (None, None, None):
                    self.check.observe(self.last, self.hud, hp, 1)
                self.assertEqual((self.check.hits, self.check.finished, self.check.confirmed), (0, 0, 0))

    def test_close_vanishing_target_needs_stable_experience_and_three_empty_frames(self):
        self.check.sent(self.click, self.first, self.hud)
        self.check.observe(self.first, self.hud, 1, 4, True)
        for frame in (self.last, self.last, self.first, self.last):
            self.check.observe(frame, self.hud, None, 4)
            self.assertEqual(self.check.confirmed, 0)
        self.check.observe(self.last, self.hud, None, 4)
        self.assertEqual((self.check.hits, self.check.finished, self.check.confirmed), (0, 0, 1))

    def test_distant_or_early_experience_or_cancel_does_not_confirm_instant_kill(self):
        for near, early, cancel in ((False, False, False), (True, True, False), (True, False, True)):
            self.check.sent(self.click, self.first, self.hud)
            self.check.observe(self.last if early else self.first, self.hud, 1, 4, near)
            if cancel:
                self.check.sent(Decision("取消", cancel_target=True), self.first, self.hud)
            for _ in range(4):
                self.check.observe(self.last, self.hud, None, 4)
            self.assertEqual(self.check.confirmed, 0)

    def test_walking_and_retreat_never_count_as_hits(self):
        self.check.sent(Decision("撤离", point=(110, 119), clicks=1), self.first, self.hud)
        for hp in [1, .5, .2, 0, None]:
            self.check.observe(self.last, self.hud, hp, 3)
        self.assertEqual(self.check.hits, 0)
        self.assertEqual(self.check.confirmed, 0)

    def test_no_experience_two_distinct_hits_and_flicker(self):
        for expected in (1, 2):
            self.hit()
            for hp in (None, None, .3, None, None):
                self.check.observe(self.first, self.hud, hp, 2)
            self.assertEqual(self.check.finished, expected - 1)
            for hp in (None, .2, None, None, None):
                self.check.observe(self.first, self.hud, hp, 2)
            self.assertEqual(self.check.finished, expected)
            self.assertEqual(self.check.confirmed, 0)

    def test_unrelated_experience_change_or_cancelled_lock_does_not_count(self):
        self.check.sent(self.click, self.first, self.hud)
        for hp in [1, 1, None, None]:
            self.check.observe(self.last, self.hud, hp, 2)
        self.hit()
        self.check.sent(Decision("取消", cancel_target=True), self.first, self.hud)
        for hp in [0, None, None]:
            self.check.observe(self.last, self.hud, hp, 2)
        self.assertEqual(self.check.confirmed, 0)

    @unittest.skipUnless(Path(".samples/proof_try9.png").is_file(), "本地没有实战截图")
    def test_real_game_two_consecutive_experience_changes(self):
        def frame(index):
            return cv2.imread(f".samples/proof_try{index}.png")

        for before, during, after in [(4, (5, 6), 7), (7, (7, 8), 9)]:
            image = frame(before)
            self.check.sent(self.click, image, read_hud(image))
            for index in during:
                image = frame(index)
                self.check.observe(image, read_hud(image), target_health(image), 5)
            image = frame(after)
            # 下一轮的截图已选中另一只怪，此处仅重放已结束战斗的经验区。
            for _ in range(2):
                self.check.observe(image, read_hud(image), None, 5)
        self.assertEqual(self.check.confirmed, 2)
