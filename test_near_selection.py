"""近怪和远怪同时出现时，检查战斗决策、悬停和重新选怪。"""

from copy import deepcopy
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import numpy as np

from assistant_app import Assistant, Hover, current_hover
from game_session import Result
from win_game import Window
from dataclasses import replace
from battle import Battle, Options
from hud import Hud
from targets import same_body_point
from yolo_tracker import Track


def observed(point, identity=1, hits=7):
    x, y = point
    return (x, y + 40), Track(identity, (x-35, y+8, x+35, y+72), .94, 0, hits, 0, 0)


class NearSelectionTests(unittest.TestCase):
    def setUp(self):
        self.image = np.zeros((720, 1280, 3), np.uint8)
        self.hud = Hud((0, 0), 1, 1, ())
        self.battle = Battle(Options(limited=False, heal=False, guided=False))
        self.battle.area.position = (0, 0)
        self.enterContext(patch.object(self.battle.area, "observe"))
        self.near, self.middle, self.far = (710, 373), (790, 373), (1120, 373)
        self.tracks = self.enterContext(patch("battle.tracked_aims"))
        self.extra = self.enterContext(patch("battle.near_targets", return_value=[]))
        self.enterContext(patch("battle.find_targets", return_value=[]))
        self.enterContext(patch("battle.target_health", return_value=None))

    def see(self, when, *visible):
        self.tracks.return_value = {point: observed(point, identity) for point, identity in visible}
        tracks = [t for _, t in self.tracks.return_value.values()]
        return self.battle.decide(self.image, self.hud, when, tracks=tracks)

    def test_fifth_level_uses_lit_point_after_same_box_moves(self):
        self.see(1., (self.near, 1))
        point = self.battle.candidate_aim
        shifted = (723, 373)
        aim, t = observed(shifted)
        self.tracks.return_value = {shifted: (aim, t)}
        action = self.battle.decide(self.image, self.hud, 1.1, tracks=(t,),
                                    feedback=(1, self.near, point))
        self.assertTrue(action.attack)
        self.assertEqual(action.point, point)

    def test_fifth_level_uses_capture_time_not_inference_time(self):
        self.see(1., (self.near, 1))
        app = Assistant.__new__(Assistant)
        app.controller, app.check, app.sensitivity = self.battle, False, 5
        app.session = SimpleNamespace(background=True, latest_capture=None)
        app.probe = Hover(1., 1., self.battle.candidate_aim, self.near, 1., 1)
        window = Window(1, 2, "", 0, 0, 1280, 720, timestamp=.97)
        def feedback(latest):
            app.session.latest_capture = Result(latest, self.image, hud=self.hud)
            return app._fast_feedback(self.image, self.hud, window, 1.05)
        with patch("assistant_app.outlined", return_value=True) as check:
            self.assertIsNone(feedback(replace(window, timestamp=.99)))
            self.assertIsNone(feedback(replace(window, timestamp=1.03, hwnd=99)))
            check.assert_not_called()
            self.assertEqual(feedback(replace(window, timestamp=1.03)),
                             (1, self.near, app.probe.point))
            check.assert_called_once()

    def test_fifth_level_never_transfers_white_edge_to_another_track(self):
        self.see(1., (self.near, 1))
        point = self.battle.candidate_aim
        aim, other = observed(self.near, 7)
        self.tracks.return_value = {self.near: (aim, other)}
        action = self.battle.decide(self.image, self.hud, 1.1, tracks=(other,),
                                    feedback=(1, self.near, point))
        self.assertIsNone(self.battle.lit_label)
        self.assertFalse(action.attack)

    def test_lit_candidate_wins_before_reranking_and_needs_no_second_box(self):
        self.see(1., (self.near, 1))
        point = self.battle.candidate_aim
        self.tracks.reset_mock()
        self.tracks.return_value = {}
        wait = self.battle.decide(self.image, self.hud, 1.04, tracks=(), wait_hover=True)
        self.assertFalse(wait.has_input)
        self.assertEqual(self.battle.candidate, self.near)
        action = self.battle.decide(self.image, self.hud, 1.08, tracks=(),
                                    feedback=(1, self.near, point))
        self.tracks.assert_not_called()
        self.assertTrue(action.attack)
        self.assertEqual(action.point, point)
        self.assertFalse(self.battle.decide(self.image, self.hud, 1.12, tracks=()).has_input)

    def test_lit_candidate_cannot_skip_unsafe_route(self):
        self.see(1., (self.near, 1))
        with patch.object(self.battle.danger, "can_start", return_value=False):
            action = self.battle.decide(self.image, self.hud, 1.08, tracks=(),
                                        feedback=(1, self.near, self.battle.candidate_aim))
        self.assertFalse(action.attack)

    def test_multiple_moving_misses_give_other_near_monster_time(self):
        both = ((self.near, 1), (self.middle, 2))
        self.see(1., *both)
        _, track = observed(self.near)
        self.assertTrue(self.battle.alternate)
        self.battle.defer_hover(self.near, 1.1, track=track, near=True, moving=True)
        self.see(1.29, *both)
        self.battle.defer_hover(self.near, 1.4, track=track, near=True, moving=True)
        self.assertFalse(self.see(1.99, *both).has_input)
        self.assertEqual(self.battle.candidate, self.middle)
        self.assertEqual(self.see(2.08, *both).point, (790, 413))

    def test_near_body_supplements_a_tracked_but_less_close_target(self):
        self.extra.return_value = [self.near, self.middle]
        with patch("battle.verified_aim", return_value=(710, 413)):
            self.assertFalse(self.see(1, (self.middle, 2)).has_input)
            self.assertEqual(self.see(1.1, (self.middle, 2)).point, (710, 413))
        self.assertEqual(self.extra.call_count, 2)

    def test_retry_does_not_take_over_when_a_second_hover_is_in_progress(self):
        first, second = (843, 373), (895, 373)
        both = ((first, 4), (second, 5))
        self.see(1., *both)
        self.battle.defer_hover(first, 1.1, near=True)
        self.assertFalse(self.see(1.15, *both).attack)
        self.assertEqual(self.battle.candidate, second)
        # 原轨迹暂时丢框，只有外观补查找回稍微移动的同一只。
        with patch("battle.find_targets", return_value=[(827, 380)]):
            self.assertEqual(self.see(1.28, (second, 5)).point, (895, 413))

    def test_retry_stays_available_when_other_target_leaves(self):
        first, second = (843, 373), (895, 373)
        self.see(1., (first, 4), (second, 5))
        self.battle.defer_hover(first, 1.1, near=True)
        self.assertFalse(self.see(1.24, (first, 4)).attack)
        self.assertEqual(self.see(1.32, (first, 4)).point, (843, 413))

    def test_retry_keeps_close_contact_and_releases_after_timeout(self):
        first, second = (843, 373), (895, 373)
        self.see(1., (first, 4), (second, 5))
        self.battle.defer_hover(first, 1.1, near=True)
        self.see(1.28, (self.near, 4), (second, 5))
        self.assertEqual(self.battle.candidate, self.near)
        self.see(1.82, (first, 4), (second, 5))
        self.assertEqual(self.battle.candidate, first)
        self.assertFalse(self.battle.pending_retry)

    def test_missing_one_frame_does_not_switch_to_far_target(self):
        self.see(1, (self.near, 1))
        self.assertFalse(self.see(1.05, (self.far, 2)).has_input)
        self.assertIsNone(self.battle.candidate)
        self.assertFalse(self.see(1.1, (self.near, 1)).has_input)
        self.assertEqual(self.see(1.15, (self.near, 1)).point, (710, 413))

    def test_only_one_short_retry_before_switching(self):
        self.see(1, (self.near, 1))
        self.battle.defer_hover(self.near, 1.1, near=True)
        both = ((self.near, 1), (self.far, 2))
        self.assertFalse(self.see(1.15, *both).has_input)
        self.assertIsNone(self.battle.candidate)
        self.assertFalse(self.see(1.24, *both).has_input)
        self.assertEqual(self.battle.candidate, self.near)
        self.battle.defer_hover(self.near, 1.4, near=True)
        self.assertFalse(self.see(1.45, *both).has_input)
        self.assertEqual(self.see(1.55, *both).point, (1120, 413))

    def test_failed_one_does_not_exclude_a_neighbor(self):
        other = (735, 373)
        self.see(1, (self.near, 1))
        self.battle.defer_hover(self.near, 1)
        self.see(1.1, (self.near, 1), (other, 2))
        self.assertEqual(self.battle.candidate, other)

    def test_fallen_area_does_not_hide_confirmed_live_neighbor(self):
        self.battle.fallen = [(3.4, None, (660, 373), (0, 0), frozenset([2]), None, ())]
        self.see(1, ((660, 373), 1), (self.near, 2), (self.far, 3))
        self.assertEqual(self.battle.candidate, self.near)

    def test_equal_distance_does_not_oscillate(self):
        self.see(1, (self.near, 1), ((565, 373), 2))
        self.assertEqual(self.see(1.1, (self.near, 1), ((575, 373), 2)).point, (710, 413))

    def test_aim_cannot_cross_the_gap_between_red_objects(self):
        point, track = observed(self.near)
        self.image[390:430, 690:736] = (10, 20, 180)
        self.assertTrue(same_body_point(self.image, point, (722, 413), track, 1))
        self.image[:, 716:718] = 0
        self.assertFalse(same_body_point(self.image, point, (722, 413), track, 1))
        self.assertFalse(same_body_point(self.image, point, (710, 438), track, 1))

    def test_other_identity_cannot_reuse_hover(self):
        app = Assistant.__new__(Assistant)
        app.session = Mock(background=True)
        app.check = False
        app.probe = app.settled_at = None
        app.controller = self.battle
        window = SimpleNamespace(timestamp=1.2)
        initial = self.see(1, (self.near, 1))
        with patch("time.monotonic", return_value=1):
            app.check_hover(self.battle, self.battle, initial, self.image, self.hud, window, 1)
        first = deepcopy(self.battle)
        changed = self.see(1.1, (self.near, 2))
        with patch("assistant_app.outlined", return_value=True) as highlight:
            action = app.check_hover(first, self.battle, changed, self.image, self.hud, window, 1.1)
        self.assertFalse(action.has_input)
        self.assertEqual(app.session.hover.call_count, 2)
        self.assertEqual(app.probe.track_id, 2)
        highlight.assert_not_called()

    def test_missed_moving_track_does_not_get_the_next_click(self):
        self.battle.options = replace(self.battle.options, scan=False, dodge=False)
        self.see(1, (self.near, 10))
        self.assertTrue(self.see(1.1, (self.near, 10)).attack)
        self.assertFalse(self.see(2.5, ((655, 362), 10), (self.middle, 12)).attack)
        self.assertIn(10, self.battle.ignored_ids)
        self.assertEqual(self.battle.candidate, self.middle)

    def test_moving_name_may_keep_only_the_same_visible_body_pixel(self):
        self.image[391:430, 690:743] = (10, 20, 180)
        self.see(1, (self.near, 10))
        self.assertEqual(self.see(1.10, ((724, 373), 10)).point, (710, 413))

    def test_moving_name_with_ground_in_between_needs_a_new_hover(self):
        self.image[391:430, 690:743] = (10, 20, 180)
        self.image[:, 716:720] = 0
        self.see(1, (self.near, 10))
        self.assertFalse(self.see(1.10, ((724, 373), 10)).attack)
        self.assertEqual(self.battle.candidate_aim, (724, 413))

    def test_running_unselected_target_can_be_rechecked_earlier(self):
        _, track = observed(self.far, 5)
        self.battle.defer_hover(self.far, 1, track=track, moving=True)
        self.assertFalse(self.see(1.25, (self.far, 5)).attack)
        self.assertIsNone(self.battle.candidate)
        self.see(1.65, (self.far, 5))
        self.assertEqual(self.battle.candidate, self.far)

    def test_small_body_recheck_is_specific_to_its_class(self):
        point, track = observed(self.near)
        for cls, color in ((1, (194, 124, 76)), (2, (130, 62, 98))):
            self.image[390:430, 690:736] = color
            self.assertTrue(same_body_point(self.image, point, (715, 413), replace(track, cls=cls), 1))
            self.assertFalse(same_body_point(self.image, point, (715, 413), track, 1))
            self.assertFalse(same_body_point(self.image, point, (720, 413), replace(track, cls=cls), 1))

    def test_existing_target_at_twenty_fps_with_newer_frame(self):
        """复现旧版 0.48 秒误超时和新版采集帧否决已有血条的组合问题。"""
        app = Assistant.__new__(Assistant)
        app.session = Mock(background=True)
        app.check = False
        app.probe = app.settled_at = None
        app.controller = self.battle
        with (patch("battle.target_health", return_value=1.),
              patch("battle.ordinary_target", return_value=True),
              patch("assistant_app.target_health", return_value=1.),
              patch("assistant_app.ordinary_identity", return_value=(False, 2)),
              patch("assistant_app.outlined", return_value=True)):
            for i in range(18):
                now = 1 + i / 20
                previous = deepcopy(self.battle)
                decision = self.see(now, (self.near, 1))
                window = Window(1, 2, "", 0, 0, 1280, 720, timestamp=now-.075)
                app.session.latest_capture = Result(replace(window, timestamp=now-.025), self.image, hud=self.hud)
                with patch("assistant_app.time.monotonic", return_value=now):
                    action = app.check_hover(previous, self.battle, decision, self.image, self.hud, window, now)
                self.assertFalse(self.battle.deferred)
                if action.attack:
                    break
        self.assertTrue(action.attack)
        self.assertEqual(action.point, (710, 413))
        self.assertGreaterEqual(i, 13)
        self.assertLessEqual(i, 15)
        app.session.hover.assert_called_once()

    def test_selection_vetoes_new_attack_or_wrong_target(self):
        w = Window(1, 2, "", 0, 0, 1280, 720, timestamp=1)
        probe = Hover(.8, .9, (710, 413), self.near, 1, 1)
        new = Result(replace(w, timestamp=1.04), self.image.copy(), hud=self.hud)
        def allowed():
            return current_hover(new, w, self.hud, probe, selected=self.image)
        with (patch("assistant_app.outlined", return_value=True) as bright,
              patch("assistant_app.target_health", return_value=1.) as health,
              patch("assistant_app.ordinary_identity", return_value=(False, 2)) as identity,
              patch("assistant_app.dangerous_target", return_value=False) as danger,
              patch("assistant_app.near_center", return_value=None) as corners):
            self.assertTrue(allowed())
            for pair in [(None, 1.), (0., 1.), (.95, 1.), (1., .95)]:
                health.side_effect = pair
                self.assertFalse(allowed())
            health.side_effect = None
            danger.return_value = True
            self.assertFalse(allowed())
            danger.return_value = False
            identity.side_effect = [(False, 1), (False, 2)]
            self.assertFalse(allowed())
            identity.side_effect = None
            corners.side_effect = [None, (710, 410)]
            self.assertFalse(allowed())
            corners.side_effect = None
            bright.return_value = False
            self.assertFalse(allowed())

    def test_new_frame_can_only_veto_hover(self):
        w = Window(1, 2, "", 0, 0, 1280, 720, timestamp=1)
        probe = Hover(.8, .9, (710, 413), self.near, 1, 1)
        new = Result(replace(w, timestamp=1.04), self.image, hud=self.hud)
        with patch("assistant_app.outlined", return_value=False) as bright:
            self.assertFalse(current_hover(new, w, self.hud, probe))
            bright.return_value = True
            self.assertTrue(current_hover(new, w, self.hud, probe))
            self.assertFalse(current_hover(replace(new, hud=replace(self.hud, origin=(0, 56))), w, self.hud, probe))
            self.assertFalse(current_hover(replace(new, window=replace(w, hwnd=2)), w, self.hud, probe))
            with patch("assistant_app.target_health", return_value=1):
                self.assertFalse(current_hover(new, w, self.hud, probe))


if __name__ == "__main__":
    unittest.main()
