"""用连续帧验证锁怪、边界保护和跳跃，避免地面点击中断攻击。"""

from types import SimpleNamespace
from pathlib import Path
import unittest
from unittest.mock import patch

import cv2
import numpy as np

from battle import Battle, Options
from hud import Hud, read_hud
from targets import find_targets


class EngagementLoopTests(unittest.TestCase):
    def setUp(self):
        self.frame = np.full((810, 1280, 3), (60, 115, 145), np.uint8)
        self.hud = Hud((0, 90), 1, 1, ())
        self.near = (750, 373)
        self.far = (1240, 270)
        self.targets = self.enterContext(patch("battle.find_targets", return_value=[self.near]))
        self.enterContext(patch("battle.verified_aim", side_effect=lambda image, p, s: (p[0], p[1]+28)))
        self.health = self.enterContext(patch("battle.target_health", return_value=None))
        self.enterContext(patch("patrol.take_map", return_value=SimpleNamespace(dots=())))
        self.fix = self.enterContext(patch("patrol.offset", return_value=(0, 0)))
        self.direction = self.enterContext(patch("battle.heading", return_value=(0, -1)))
        self.enterContext(patch("patrol.heading", return_value=(0, -1)))
        self.battle = Battle(Options(radius=8))

    def see(self, now, pos=(0, 0), hp=None):
        self.health.return_value = hp
        self.fix.return_value = pos
        return self.battle.decide(self.frame, self.hud, now)

    def chase(self):
        self.assertFalse(self.see(0).has_input)
        self.assertEqual(self.see(.15).point, (750, 491))

    def stall(self, start, label):
        """模拟成功锁怪，直到十秒无伤害并发出一次取消。"""
        self.targets.return_value = [label]
        self.assertFalse(self.see(start).has_input)
        click = self.see(start + .15)
        self.assertEqual(click.point, (label[0], label[1] + 118))
        self.assertTrue(click.attack)
        self.assertEqual(click.clicks, 1)
        self.assertFalse(self.see(start + .4, hp=.8).has_input)
        cancel = self.see(start + 11, hp=.8)
        self.assertTrue(cancel.cancel_target)
        self.assertFalse(cancel.stop)

    def test_stall_excludes_original_and_out_of_range_until_expiry(self):
        self.battle = Battle(Options(radius=8, scan=False))
        self.stall(0, self.near)
        self.targets.return_value = [self.near, self.far]
        for t in (11.3, 12, 12.2, 30.9):
            action = self.see(t)
            self.assertFalse(action.stop or action.has_input)
        # 暂避从发出取消开始，二十秒到期后也要用两帧重新确认。
        self.assertFalse(self.see(31).has_input)
        self.assertEqual(self.see(31.2).point, (750, 491))

    def test_stall_exclusion_follows_map_after_turn_and_move(self):
        self.stall(0, self.near)
        anchor = self.battle.area.anchor
        # 角色向左移动两个地图像素，并转身 180 度，原目标从横坐标 750 移至 390。
        self.direction.return_value = (0, 1)
        self.targets.return_value = [(390, 373)]
        for t in (12, 12.2):
            self.assertFalse(self.see(t, (-2, 0)).has_input)
        # 原屏幕位置出现了另一只怪，不能因为坐标相同而将它排除。
        self.targets.return_value = [self.near, (390, 373)]
        self.assertFalse(self.see(12.4, (-2, 0)).has_input)
        self.assertEqual(self.see(12.6, (-2, 0)).point, (750, 491))
        self.assertIs(self.battle.area.anchor, anchor)

    def test_stall_without_heading_ignores_nearby_label_jitter(self):
        self.direction.return_value = None
        self.stall(0, self.near)
        self.targets.return_value = [(726, 367), (460, 373)]
        self.assertFalse(self.see(12).has_input)
        self.assertEqual(self.see(12.2).point, (460, 491))

    def test_stall_cancellation_must_succeed_before_switch(self):
        self.stall(0, self.near)
        self.targets.return_value = [(460, 373)]
        self.assertFalse(self.see(11.3).has_input)
        self.assertFalse(self.see(11.6, hp=.8).has_input)
        failed = self.see(12, hp=.8)
        self.assertTrue(failed.stop)
        self.assertFalse(failed.has_input)

    def test_stall_cannot_bypass_location_or_two_frame_check(self):
        self.stall(0, self.near)
        # 新目标位于起点另一侧，不能落在刚才受阻目标的暂避范围内。
        self.targets.return_value = [(300, 373)]
        self.assertIsNone(self.see(12, None).point)
        self.assertIsNone(self.see(12.2, None).point)
        self.assertIsNone(self.see(12.4, (4, 0)).point)
        attack = self.see(12.6, (4, 0))
        self.assertTrue(attack.attack)
        self.assertEqual(attack.point, (300, 491))

    def test_three_stalls_pause_then_resume_and_damage_resets_streak(self):
        self.stall(0, self.near)
        self.stall(12, (450, 373))
        self.stall(24, (640, 252))
        # 第一处已过暂避期，连续三次失败的全局休息仍应持续至第 50 秒。
        self.targets.return_value = [self.near]
        for t in (36, 36.2, 49.9):
            action = self.see(t)
            self.assertFalse(action.stop or action.has_input)
        self.assertFalse(self.see(50).has_input)
        self.assertEqual(self.see(50.2).point, (750, 491))
        self.assertFalse(self.see(50.4, hp=1).has_input)
        self.assertEqual(self.battle.stalls, 3)
        self.assertFalse(self.see(50.6, hp=.6).has_input)
        self.assertEqual(self.battle.stalls, 0)
        self.assertTrue(self.see(61, hp=.6).cancel_target)
        self.targets.return_value = [(450, 373)]
        self.assertFalse(self.see(62).has_input)
        self.assertEqual(self.see(62.2).point, (450, 491))

    def test_no_attack_outside_even_without_scan_or_wandering(self):
        for scan in (True, False):
            self.battle = Battle(Options(radius=8, scan=scan, patrol=False))
            self.targets.return_value = [self.far]
            for t in (0, .18, .36, .50, .8, 1, 1.3):
                self.assertIsNone(self.see(t).point)

    def test_recheck_on_second_frame_and_filter_before_sorting(self):
        self.targets.return_value = [(875, 373)]
        self.see(0)
        # 右侧目标已在范围边缘，左边稍远的目标仍在圈里。
        self.targets.return_value = [(875, 373), (370, 373)]
        self.assertIsNone(self.see(.15, (3, 0)).point)
        self.assertEqual(self.see(.30, (3, 0)).point, (370, 491))

    def test_moving_body_needs_stable_aim_before_single_click(self):
        with patch("battle.verified_aim", side_effect=[(750, 400), (768, 400), (771, 401)]):
            self.assertIsNone(self.see(0).point)
            self.assertIsNone(self.see(.15).point)
            attack = self.see(.3)
        self.assertTrue(attack.attack)
        self.assertEqual(attack.point, (771, 491))
        self.assertEqual(attack.clicks, 1)

    def test_cancel_before_boundary_then_target_inward_without_ground_click(self):
        self.chase()
        self.see(.4, (2, 1), .9)
        self.assertTrue(self.see(.6, (6, 0), .9).cancel_target)
        self.assertFalse(self.see(.8, (6, 0), .9).has_input)
        self.assertFalse(self.see(1.1, (6, 0)).has_input)
        self.assertIsNone(self.see(1.5, (6, 0)).point)
        self.targets.return_value = [self.near, (460, 373)]
        self.assertIsNone(self.see(1.6, (6, 0)).point)
        hit = self.see(1.8, (6, 0))
        self.assertTrue(hit.attack)
        self.assertEqual(hit.point, (460, 491))
        self.assertFalse(self.see(2, (6, 0), 1).cancel_target)
        self.assertFalse(self.see(2.3, (5, 0), .8).has_input)

    def test_after_kill_near_edge_never_clicks_ground(self):
        self.chase()
        anchor = self.battle.area.anchor
        self.see(.4, (2, 1), .5)
        self.see(.6, (4, 1), .2)
        self.assertIsNone(self.see(.8, (5, 1)).point)
        for t in (1, 1.2, 1.4, 3, 4, 5):
            self.assertIsNone(self.see(t, (5, 1)).point)
        self.assertIs(self.battle.area.anchor, anchor)
        self.assertEqual(self.battle.misses, 0)

    def test_cancelled_direction_is_avoided_after_turn_but_inward_target_is_allowed(self):
        self.battle = Battle(Options(radius=24, scan=False))
        self.targets.return_value = [(1010, 373)]
        self.see(0)
        self.assertTrue(self.see(.15).attack)
        self.see(.4, (7, 0), 1)
        self.assertTrue(self.see(1, (18, 0), 1).cancel_target)
        # 移动后转身，原先画面右侧的目标如今出现在左边。
        self.direction.return_value = (0, 1)
        self.targets.return_value = [(290, 373)]
        self.assertFalse(self.see(7, (7, 0)).has_input)
        self.assertFalse(self.see(7.2, (7, 0)).has_input)
        self.targets.return_value = [(290, 373), (1000, 373)]
        self.assertFalse(self.see(7.4, (7, 0)).has_input)
        self.assertEqual(self.see(7.6, (7, 0)).point, (1000, 491))

    def test_cancelled_direction_expires_but_still_requires_two_frames(self):
        self.battle = Battle(Options(radius=24, scan=False))
        self.targets.return_value = [(1010, 373)]
        self.see(0)
        self.assertTrue(self.see(.15).attack)
        self.see(.4, (7, 0), 1)
        self.assertTrue(self.see(1, (18, 0), 1).cancel_target)
        for now in (8, 8.2, 20.9, 21):
            self.assertFalse(self.see(now, (7, 0)).has_input)
        self.assertTrue(self.see(21.2, (7, 0)).attack)

    def test_loss_of_map_blocks_attacks_and_cancels_own_target(self):
        self.chase()
        self.see(.4, (0, 0), .95)
        self.assertTrue(self.see(.6, None, .8).cancel_target)
        for t in (1.2, 1.4, 2, 3):
            self.assertIsNone(self.see(t, None).point)
        self.frame[:] = (93, 168, 192)
        self.assertIsNone(self.see(4).point)
        self.assertIsNotNone(self.see(4.2).point)

    def test_no_repeated_esc_if_cancellation_failed(self):
        self.chase()
        self.assertTrue(self.see(.4, (8, 0), .8).cancel_target)
        self.assertFalse(self.see(.6, (9, 0), .8).has_input)
        self.assertTrue(self.see(1.3, (9, 0), .8).stop)

    def test_locked_at_sixteen_out_of_twenty_four_continues_until_hit(self):
        self.battle = Battle(Options(radius=24))
        self.chase()
        for i in (3, 9, 13, 14, 15, 16):
            self.assertFalse(self.see(.4 + .13 * i, (0, -i), 1).has_input)
        for t, hp in ((2.6, .9), (3.4, .6), (4, .3)):
            self.assertFalse(self.see(t, (0, -18), hp).has_input)
            self.assertTrue(self.battle.owned)
        self.assertTrue(self.see(4.2, (0, -24), .2).cancel_target)
        for t in (5.2, 6, 7, 8):
            self.assertIsNone(self.see(t, (0, -22)).point)

    def test_edge_single_grid_change_keeps_inward_lock_until_damage(self):
        # 复现用户记录里同一秒内 20 到 21、21 到 22 的定位变化。
        for start in (20, 21):
            with self.subTest(start=start):
                self.battle = Battle(Options(radius=24))
                self.targets.return_value = []
                self.see(0)
                self.targets.return_value = [(460, 373)]
                self.assertFalse(self.see(.2, (start, 0)).has_input)
                self.assertTrue(self.see(.4, (start, 0)).attack)
                for now, pos, hp in ((.6, (start, 0), 1), (.8, (start+1, 0), 1),
                                     (1, (start+1, 1), 1), (1.2, (start, 0), .7)):
                    self.assertFalse(self.see(now, pos, hp).has_input)
                    self.assertTrue(self.battle.owned)
                self.assertTrue(self.battle.damage_seen)

    def test_close_marker_at_nineteen_allows_hit_but_never_overrides_outer_limit(self):
        self.battle = Battle(Options(radius=24))
        self.chase()
        self.see(.4, (9, 0), 1)
        with patch("battle.near_center", return_value=(700, 372)):
            self.assertFalse(self.see(.6, (19, 0), 1).has_input)
            self.assertFalse(self.see(.8, (19, 0), .7).has_input)
            self.assertTrue(self.see(1, (24, 0), .4).cancel_target)

    def test_outbound_without_contact_still_cancels(self):
        self.battle = Battle(Options(radius=24))
        self.chase()
        self.see(.4, (9, 0), 1)
        self.assertTrue(self.see(.6, (19, 0), 1).cancel_target)
        self.assertTrue(self.battle.failed_directions)
        self.assertFalse(self.battle.blocked)
        self.assertIsNone(self.see(.8, (20, 0)).point)

    def test_normal_chase_at_18_of_24_keeps_lock_in_both_modes(self):
        # 复现 20:38:29 到 20:38:32 的首尾读数，中间位置按匀速补齐。
        for limited in (True, False):
            with self.subTest(limited=limited):
                self.battle = Battle(Options(radius=24, limited=limited, scan=False))
                self.targets.return_value = []
                self.see(0)
                self.targets.return_value = [(1186, 373)]
                self.see(.2, (3, 1))
                self.assertTrue(self.see(.35, (3, 1) if limited else (0, 0)).attack)
                for i in range(1, 16):
                    position = (3 + i, 1 + i // 7) if limited else (1, 0)
                    action = self.see(.35 + .2 * i, position, 1)
                    self.assertFalse(action.has_input or action.stop)
                    self.assertTrue(self.battle.owned)
                self.assertFalse(self.see(3.55, (18, 3) if limited else (0, 0), .75).has_input)
                self.assertTrue(self.battle.damage_seen)

    def test_free_mode_never_cancels_for_origin_or_terrain_and_keeps_safety(self):
        self.battle = Battle(Options(radius=8, limited=False, scan=False))
        self.chase()
        for i, delta in enumerate(((5, 0), (5, 0), (12, 1), (12, 1), None, (0, 0))):
            action = self.see(.4 + .2 * i, delta, 1)
            self.assertFalse(action.has_input or action.stop)
            self.assertTrue(self.battle.owned)
        self.assertGreater(self.battle.area.distance, 24)
        self.assertFalse(self.battle.area.near_edge)
        self.assertFalse(self.see(1.6, (0, 0), .7).has_input)
        with patch("battle.dangerous_target", return_value=True):
            self.assertTrue(self.see(1.8, (0, 0), .7).cancel_target)

    def test_explicit_limit_still_brakes_sustained_movement(self):
        self.battle = Battle(Options(radius=24, limited=True, scan=False))
        self.chase()
        for i in range(1, 21):
            self.assertFalse(self.see(.15 + .2*i, (i, 0), 1).has_input)
        self.assertTrue(self.see(4.35, (21, 0), 1).cancel_target)

    def test_no_escape_on_close_kill_and_map_loss_but_recheck_if_bar_returns(self):
        self.battle = Battle(Options(radius=24))
        self.chase()
        with patch("battle.near_center", return_value=(700, 372)):
            self.assertFalse(self.see(.4, (19, 0), 1).has_input)
        for now, pos in ((.6, None), (.8, (21, 0)), (1, None)):
            self.assertFalse(self.see(now, pos).has_input)
        self.assertTrue(self.see(1.2, (24, 0), 1).cancel_target)

    def test_at_edge_ignore_tangential_until_safe_inward_target(self):
        self.battle = Battle(Options(radius=24, scan=False))
        self.targets.return_value = [(610, 300), (460, 373)]
        self.see(0)
        self.assertFalse(self.see(.2, (21, 0)).has_input)
        self.assertEqual(self.see(.4, (21, 0)).point, (460, 491))
        self.assertFalse(self.see(.6, (22, 0), 1).has_input)
        self.assertTrue(self.see(.8, (23, 0), 1).cancel_target)
        self.assertEqual(self.battle.blocked[-1][1:], self.battle.aimed)

    def test_transient_map_noise_inside_only_waits_and_never_reanchors(self):
        self.battle = Battle(Options(radius=24))
        self.chase()
        anchor = self.battle.area.anchor
        self.see(.4, (4, 7), .8)
        self.assertFalse(self.see(.55, None, .7).has_input)
        self.assertFalse(self.see(.69, (4, 7), .6).has_input)
        self.assertIs(self.battle.area.anchor, anchor)
        self.assertTrue(self.battle.owned)
        self.assertFalse(self.see(.85, None, .55).has_input)
        self.assertFalse(self.see(1.06, None, .55).has_input)
        self.assertTrue(self.see(2.1, None, .55).cancel_target)

    def test_locked_inner_monster_survives_short_map_loss_before_first_hit(self):
        self.battle = Battle(Options(radius=24))
        self.chase()
        self.see(.4, (3, 0), 1)
        anchor = self.battle.area.anchor
        for t in (.56, .81, 1.24):
            self.assertFalse(self.see(t, None, 1).has_input)
        self.assertFalse(self.see(1.35, None, .75).has_input)
        self.assertTrue(self.battle.damage_seen)
        self.assertFalse(self.see(1.65, (4, 0), .6).has_input)
        self.assertIs(self.battle.area.anchor, anchor)

    def test_scarce_terrain_with_visible_ring_has_bounded_grace(self):
        self.battle = Battle(Options(radius=24))
        self.chase()
        self.see(.4, (3, 0), 1)
        with patch("patrol.take_map", return_value=None), patch("battle.map_visible", return_value=True):
            self.assertFalse(self.see(1.3, None, 1).has_input)
            self.assertTrue(self.see(1.65, None, 1).cancel_target)

    def test_map_flicker_during_hits_never_cancels_or_reclicks(self):
        self.battle = Battle(Options(radius=24))
        self.chase()
        self.see(.4, (8, 0), 1)
        self.see(.7, (8, 0), .62)
        with patch("patrol.take_map", return_value=None):
            for t, hp in ((.9, .51), (1.2, .34), (1.8, .24), (2.1, .10)):
                self.assertFalse(self.see(t, None, hp).has_input)
                self.assertTrue(self.battle.owned)
        self.assertFalse(self.see(2.3, (8, 0), .03).has_input)
        self.assertTrue(self.battle.damage_seen)

    def test_unconfirmed_map_has_timeout_even_during_hits(self):
        self.battle = Battle(Options(radius=24))
        self.chase()
        self.see(.4, (8, 0), 1)
        for t, hp in ((.6, .95), (1.2, .8), (2.4, .7)):
            self.assertFalse(self.see(t, None, hp).has_input)
        self.assertTrue(self.see(3, None, .55).cancel_target)

    def test_edge_and_hidden_map_cancel_without_delay(self):
        for position in [(17, 0), (3, 0)]:
            self.battle = Battle(Options(radius=24))
            self.chase()
            self.see(.4, position, .8)
            if position[0] == 17:
                self.assertTrue(self.see(.5, None, .8).cancel_target)
            else:
                with patch("patrol.take_map", return_value=None):
                    self.assertTrue(self.see(.5, None, .8).cancel_target)

    def test_cancel_with_stopping_distance_at_each_radius(self):
        for radius in (8, 12, 16, 24):
            with self.subTest(radius=radius):
                self.battle = Battle(Options(radius=radius))
                self.chase()
                edge = radius * 3 // 4
                self.assertFalse(self.see(.4, (edge - 1, 0), .8).cancel_target)
                self.assertTrue(self.see(.55, (edge, 0), .8).cancel_target)
                self.assertTrue(self.battle.area.near_edge)
                self.assertFalse(self.see(.7, (edge + 1, 0)).has_input)

    def test_cancel_while_waiting_for_lock_and_during_bar_flicker(self):
        self.chase()
        self.assertTrue(self.see(.25, (6, 0)).cancel_target)
        self.assertFalse(self.see(.4, (6, 0)).has_input)
        self.assertFalse(self.see(.55, (6, 0), .8).has_input)
        self.assertTrue(self.see(1.2, (6, 0), .8).stop)

    def test_only_outward_targets_cannot_start_ground_walk(self):
        self.see(0)
        with patch("patrol.ground_point") as ground, patch("navigation.compare", return_value=1):
            actions = [self.see(2*i, (6, 0)) for i in range(1, 21)]
        self.assertTrue(any(a.camera for a in actions))
        self.assertFalse(any(a.point or a.jump for a in actions))
        ground.assert_not_called()

    def test_slow_lock_still_enables_jump(self):
        self.chase()
        for t in (2.2, 2.8, 3.4, 4, 4.6, 5.2):
            self.assertFalse(self.see(t, hp=.85).has_input)
        self.assertTrue(self.see(5.8, hp=.85).jump)

    def test_jump_on_partly_injured_monster_and_no_double_jump(self):
        self.chase()
        for t in (.4, 1, 1.6, 2.2, 2.8, 3.4):
            self.assertFalse(self.see(t, hp=.64).has_input)
        self.assertTrue(self.see(4, hp=.64).jump)
        self.assertFalse(self.see(4.2, hp=.64).has_input)
        self.assertFalse(self.see(5, hp=.59).has_input)

    def test_first_hit_delays_from_log_do_not_jump(self):
        for delay, hp in ((2.28, .98), (2.70, .89)):
            with self.subTest(delay=delay):
                self.battle = Battle(Options(radius=24, limited=False))
                self.chase()
                for dt in (0, .5, 1, 1.5, 2, 2.25):
                    self.assertFalse(self.see(.29 + dt, hp=1).has_input)
                self.assertFalse(self.see(.29 + delay, hp=hp).has_input)
                self.assertTrue(self.battle.damage_seen)
                self.assertFalse(self.see(5, hp=hp).has_input)

    def test_contact_in_one_frame_blocks_jump_until_target_changes(self):
        self.chase()
        with patch("battle.near_center", return_value=(646, 364)):
            self.assertFalse(self.see(.4, hp=1).has_input)
        for t in (1, 1.6, 2.2, 2.8, 3.4, 4, 5, 6, 7, 8, 9):
            self.assertFalse(self.see(t, hp=1).has_input)
        self.assertTrue(self.see(10.6, hp=1).cancel_target)

    def test_reaching_estimated_target_without_lock_corners_prevents_jump(self):
        self.chase()
        for t in (.4, 1, 1.6, 2.2, 2.8, 3.4, 4, 5, 6):
            self.assertFalse(self.see(t, (2, 0), 1).has_input)
        self.assertIsNone(self.battle.approach)

    def test_no_jump_with_map_progress(self):
        self.chase()
        for i in range(5):
            self.assertFalse(self.see(.4 + i * .65, (i, 0), .63).jump)

    def test_jump_for_blocked_walk_without_target_bar(self):
        self.targets.return_value = [(860, 373)]
        self.see(0)
        self.assertIsNotNone(self.see(.15).point)
        self.assertTrue(self.see(1.5).jump)
        self.assertFalse(self.see(1.7).has_input)

    def test_no_jump_or_walk_towards_outside_monsters(self):
        self.see(0)
        for t in (.2, 1.6, 1.8):
            decision = self.see(t, (5, 0))
            self.assertIsNone(decision.point)
            self.assertFalse(decision.jump)

    def test_never_use_unverified_origin_for_a_click(self):
        for i in range(14):
            self.assertIsNone(self.see(i * .2, None if not i else (0, 0)).point)

    def test_lost_map_stops_spinning_and_recovers_at_original_anchor(self):
        self.targets.return_value = []
        self.see(0)
        anchor = self.battle.area.anchor
        for t in range(1, 14):
            action = self.see(t, None)
            if t >= 3:
                self.assertFalse(action.has_input)
        self.targets.return_value = [self.near]
        self.assertFalse(self.see(14).has_input)
        self.assertTrue(self.see(14.2).point)
        self.assertIs(anchor, self.battle.area.anchor)

    def test_oscillation_at_edge_cannot_loop_home_clicks(self):
        self.see(0)
        actions = [self.see(i * 1.6, (6, i % 2)) for i in range(1, 14)]
        self.assertFalse(any(a.jump or a.point for a in actions))
        self.assertIsNone(self.battle.area.departure)


class RecordedAreaTests(unittest.TestCase):
    @unittest.skipUnless(Path(".samples/proof_finalhit3.png").exists(), "缺少边界追击实拍")
    def test_cancelled_mushroom_direction_does_not_block_close_monster(self):
        # 用反复追出内圈时的画面复现同一方向的远怪与近身怪，模拟回到内圈后复查。
        battle = Battle(Options(radius=24, heal=False))
        battle.area.position = (4, 6)
        outward = cv2.imread(".samples/proof_finalhit3.png")
        close = cv2.imread(".samples/proof_finalhit5.png")
        self.assertTrue(battle._allowed(outward, read_hud(outward)))
        battle.failed_directions = [(21, .6, .8)]
        self.assertFalse(battle._allowed(outward, read_hud(outward)))
        self.assertIn((909, 368), battle._allowed(close, read_hud(close)))

    @unittest.skipUnless(Path(".samples/proof_liveclick10.png").exists(), "缺少光标挡路时的实拍图")
    def test_near_edge_recording_never_clicks_ground_when_cursor_clears(self):
        area = Battle(Options(radius=24, heal=False))
        start = cv2.imread(".samples/proof_livesinglestart.png")
        area.area.observe(start, 1, 0)
        frame = cv2.imread(".samples/proof_liveclick10.png")
        hud = read_hud(frame)
        with patch("patrol.ground_point") as ground:
            for i in range(1, 9):
                action = area.decide(frame, hud, i * 2)
                self.assertTrue(action.attack or action.point is None)
        self.assertTrue(area.area.near_edge)
        ground.assert_not_called()
        result = area.decide(frame, hud, 21)
        self.assertTrue(result.attack or result.point is None)

    @unittest.skipUnless(Path(".samples/bearing_ready2.png").exists(), "缺少直路战斗样本")
    def test_filter_distant_candidates_on_real_map(self):
        battle = Battle(Options(radius=8))
        first = cv2.imread(".samples/bearing_ready1.png")
        second = cv2.imread(".samples/bearing_ready2.png")
        hud = read_hud(first)
        self.assertFalse(battle.decide(first, hud, 0).has_input)
        self.assertEqual(battle.area.position, (0, 0))
        self.assertGreater(len(find_targets(first)), 1)
        self.assertEqual(battle._allowed(first, hud), [(802, 271)])
        self.assertEqual(battle.decide(second, read_hud(second), .22).point, (810, 291))


if __name__ == "__main__":
    unittest.main()
