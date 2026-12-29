"""模拟连续采集和后台悬停，检查结算前后的选怪顺序与点击条件。"""

from copy import deepcopy
from pathlib import Path
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import cv2
import numpy as np

from assistant_app import Assistant
from battle import Battle, Options, Preview
from hover_outline import outlined
from hud import Hud
from navigation import Decision
from yolo_tracker import Track


class PreviewTests(unittest.TestCase):
    def setUp(self):
        self.frame = np.zeros((720, 1280, 3), np.uint8)
        self.hud = Hud((0, 0), 1, 1, ())
        self.battle = Battle(Options(limited=False, heal=False, guided=False))
        self.battle.area.position = (0, 0)
        self.enterContext(patch.object(self.battle.area, "observe"))
        self.track = self.enterContext(patch("battle.tracked_aims"))
        self.enterContext(patch("battle.near_targets", return_value=[]))
        self.enterContext(patch("battle.find_targets", return_value=[]))
        self.hp = self.enterContext(patch("battle.target_health"))
        self.lock = self.enterContext(patch("battle.near_center"))
        self.highlight = self.enterContext(patch("assistant_app.outlined", return_value=True))
        self.enterContext(patch("assistant_app.diagnostic"))
        self.app = Assistant.__new__(Assistant)
        self.app.session = Mock(background=True, latest_capture=None)
        self.app.check = False
        self.app.probe = self.app.settled_at = None
        self.app.controller = self.battle
        self.battle.owned = True
        self.battle.startup = False
        self.battle.target_hp = 1.
        self.battle.track = self.observe(640, 1)[1]

    @staticmethod
    def observe(x, key, hits=4):
        return (x, 413), Track(key, (x-28, 383, x+28, 443), .9, 1, hits, 0, 0)

    def step(self, now, hp, items=((640, 1), (785, 2), (1100, 3)), *, locked=False):
        self.hp.return_value = hp
        self.lock.return_value = (640, 413) if hp or locked else None
        self.track.return_value = {(row[0], 373): self.observe(*row) for row in items}
        tracks = tuple(t for _, t in self.track.return_value.values())
        previous = deepcopy(self.battle)
        action = self.battle.decide(self.frame, self.hud, now, tracks=tracks)
        with patch("assistant_app.time.monotonic", return_value=now):
            return self.app.check_hover(previous, self.battle, action, self.frame, self.hud,
                                        SimpleNamespace(timestamp=now-.01), now)

    def test_fifth_level_preview_does_not_light_another_live_target(self):
        self.app.sensitivity = 5
        for now in (1., 1.1, 1.17):
            self.assertFalse(self.step(now, .50).has_input)
            self.assertEqual(self.battle.preview.track_id, 2)
            self.assertIsNone(self.app.probe)
        self.app.session.hover.assert_not_called()

    def test_live_target_keeps_lock_even_when_next_is_ready(self):
        self.assertFalse(self.step(1, .76).has_input)
        self.app.session.hover.assert_not_called()
        for now in (1.1, 1.16, 1.22):
            self.assertFalse(self.step(now, .75).has_input)
            self.assertIsNone(self.battle.candidate)
            self.assertEqual(self.battle.track.track_id, 1)
            self.assertEqual(self.battle.preview.track_id, 2)
        self.app.session.hover.assert_called_once()
        self.assertFalse(self.step(1.26, None, locked=True).has_input)
        self.assertIsNone(self.app.probe)
        self.assertFalse(self.step(1.34, .35).has_input)
        self.app.session.send.assert_not_called()

    def test_no_experience_still_requires_three_clear_frames(self):
        self.step(1, .30)
        alive = ((785, 2), (1100, 3))
        for now in (1.06, 1.12):
            self.assertFalse(self.step(now, None, alive).has_input)
            self.assertTrue(self.battle.owned)
        self.assertFalse(self.step(1.18, None, alive).has_input)
        self.assertFalse(self.battle.owned)
        self.assertEqual(self.battle.candidate, (785, 373))
        self.assertFalse(self.app.probe.early)
        self.assertEqual(self.step(1.24, None, alive).point, (785, 413))
        self.app.session.hover.assert_called_once()

    def test_brief_missing_box_keeps_reference_but_never_clicks(self):
        self.step(1, .62)
        original = self.app.probe
        self.assertIsNotNone(original)
        self.assertFalse(self.step(1.07, .51, ()).has_input)
        self.assertIs(original, self.app.probe)
        self.assertFalse(self.step(1.16, .42).has_input)
        self.assertIs(original, self.app.probe)
        self.assertFalse(self.step(1.39, .40, ()).has_input)
        self.assertIsNone(self.app.probe)
        self.app.session.send.assert_not_called()

    def test_preview_without_original_track_or_lock_marker(self):
        self.battle.track = None
        self.battle.aimed = (None, (860, 373), (0, 0))
        self.lock.side_effect = lambda *args: None
        result = self.step(1, .7, ((640, 1), (860, 2), (1075, 3)))
        self.assertFalse(result.has_input)
        self.assertEqual(self.battle.preview.track_id, 3)
        self.assertEqual(self.app.probe.point, (1075, 413))
        self.app.session.send.assert_not_called()

    def test_late_hover_requires_current_body_on_matching_window(self):
        from game_session import Result
        from win_game import Window
        original = Window(1, 2, "", 0, 0, 1280, 720, timestamp=1.)
        fresh = Window(1, 2, "", 0, 0, 1280, 720, timestamp=1.19)
        self.app.session.latest_capture = Result(fresh, self.frame, hud=self.hud)
        point = (785, 413)
        with (patch("assistant_app.time.monotonic", return_value=1.20),
              patch("assistant_app.recheck_preview", return_value=point) as locate):
            self.app._send_hover(original, self.hud, (785, 373), point, 1)
            self.assertEqual(self.app.session.hover.call_args.args[0].timestamp, 1.19)
            locate.return_value = (805, 413)
            self.app._send_hover(original, self.hud, (785, 373), point, 1)
            self.assertEqual(self.app.session.hover.call_args.args[0].timestamp, 1.)
        self.app.session.send.assert_not_called()

    def settle(self, items=((785, 2), (1100, 3))):
        self.assertFalse(self.step(1, .2).has_input)
        self.assertFalse(self.step(1.05, None).has_input)
        self.battle.confirm_settlement(1.05)
        self.assertFalse(self.step(1.12, None).has_input)
        self.assertFalse(self.step(1.19, None, items).has_input)

    def test_same_live_track_reuses_hover_only_after_settlement(self):
        self.settle()
        self.assertFalse(self.app.probe.early)
        self.assertEqual(self.app.probe.track_id, 2)
        click = self.step(1.24, None)
        self.assertTrue(click.attack)
        self.assertEqual(click.point, (785, 413))
        self.app.session.hover.assert_called_once()

    def test_nearer_target_or_replaced_identity_gets_a_new_hover(self):
        self.settle(((725, 4), (785, 2)))
        self.assertEqual(self.app.probe.track_id, 4)
        self.assertEqual(self.app.session.hover.call_count, 2)
        self.assertFalse(self.step(1.25, None, ((725, 5),)).attack)
        self.assertEqual(self.app.probe.track_id, 5)

    def test_unconfirmed_highlight_cannot_click(self):
        self.highlight.return_value = False
        self.settle()
        self.assertEqual(self.app.session.hover.call_count, 2)
        self.assertFalse(self.step(1.26, None).attack)

    def test_empty_health_bar_is_not_a_free_target_slot(self):
        self.step(1, .3)
        for now in (1.1, 1.2, 1.5, 1.7, 1.9):
            self.assertFalse(self.step(now, 0.).has_input)
            self.assertIsNone(self.app.probe)

    def test_no_pretarget_for_overlap_weak_blocked_or_missing_track(self):
        self.battle.ignored_ids = {4: 5.}
        self.step(1, .33, ((640, 1), (670, 2), (785, 3, 1), (880, 4)))
        self.step(1.1, .25, ())
        self.assertIsNone(self.battle.preview)
        self.app.session.hover.assert_not_called()

    def test_expired_or_moved_target_never_reuses_old_hover(self):
        self.step(1, .3)
        self.step(1.1, .3, ((805, 2),))
        self.assertEqual(self.app.probe.point, (805, 413))
        self.step(1.7, .2, ((805, 2),))
        self.assertEqual(self.app.session.hover.call_count, 3)
        self.battle.reset_tracking()
        self.assertIsNone(self.battle.preview)

    def test_foreground_and_emergency_never_prepare_input(self):
        self.app.session.background = False
        self.step(1, .3)
        self.app.session.background = True
        self.app.check_hover(self.battle, self.battle, Decision("停止", stop=True),
                             self.frame, self.hud, None, 1)
        self.app.session.hover.assert_not_called()

    def test_danger_blocks_preselection(self):
        with patch.object(self.battle.danger, "can_start", return_value=False):
            self.step(1, .3)
        self.app.session.hover.assert_not_called()
        self.assertIsNone(self.battle.preview)

    def test_moving_cap_keeps_the_actual_unlit_reference(self):
        self.highlight.side_effect = outlined
        app = self.app
        b = self.battle
        label = (1076, 277)
        original = (1071, 321)
        b.track = Track(5, (1041, 291, 1105, 345), .91, 0, 7, 0, 0)
        b.visible_hp = .34
        for n, now, aim in ((26, 1., original), (28, 1.2, (1072, 321)),
                            (30, 1.43, (1062, 320)), (31, 1.55, (1062, 320)),
                            (32, 1.64, (1071, 322))):
            path = Path(__file__).parent / ".samples" / f"chain_D{n:03}.png"
            if not path.is_file():
                self.skipTest("没有挥拳悬停实拍序列")
            image = cv2.imread(str(path))
            b.tracked = {label: (aim, b.track)}
            if n < 32:
                b.preview = Preview(5, label, aim, now)
            else:
                b.visible_hp = None
                b.preview = None
                b.owned = False
                b.candidate, b.candidate_aim, b.candidate_at = label, aim, now
            with patch("assistant_app.time.monotonic", return_value=now):
                action = app.check_hover(b, b, Decision("复核"), image, self.hud,
                                         SimpleNamespace(timestamp=now-.01), now)
            self.assertFalse(action.has_input)
            self.assertEqual(app.probe.point, original)
            self.assertEqual(app.probe.early, n < 32)
        self.assertEqual(app.session.hover.call_count, 2)
        self.assertTrue(outlined(image, original, before=app.probe.before))

    def test_hovered_edge_monster_requires_visible_name_and_body_on_every_frame(self):
        self.highlight.side_effect = outlined
        app, b = self.app, self.battle
        name, point = (1436, 51), (1431, 87)
        b.last_contact = (1., (1072, 454))
        b.preview = Preview(3, name, point, 1., 0, 1.)
        b.visible_hp = .34
        self.track.return_value = {}
        for i, n in enumerate((27, 28, 30, 32, 33, 34, 36, 39)):
            path = Path(__file__).parent / ".samples" / f"chain_G{n:03}.png"
            if not path.is_file():
                self.skipTest("没有上缘悬停实拍序列")
            image = cv2.imread(str(path))
            now = 1. + i*.10
            if i:
                b.last_contact = (now, (1072, 454))
                b._preview_next(image, self.hud, now)
            self.assertEqual(b.preview.seen, now)
            with patch("assistant_app.time.monotonic", return_value=now):
                self.assertFalse(app.check_hover(b, b, Decision("预选"), image, self.hud,
                                                 SimpleNamespace(timestamp=now-.01), now).has_input)
        self.assertEqual(app.probe.point, point)
        b.owned = False
        self.assertEqual(b._allowed(image, self.hud, 1.75), [name])
        self.assertEqual(b.verified[name], point)
        self.assertEqual(b.recovered.track_id, 3)
        self.assertTrue(outlined(image, point, before=app.probe.before))
        self.assertFalse(b._allowed(image, self.hud, 2.1))
        b.current_tracks = (Track(8, (1409, 68, 1454, 106), .88, 0, 1, 0, 0),)
        self.assertFalse(b._allowed(image, self.hud, 1.8))
        b.current_tracks = ()
        for ys in (slice(42, 59), slice(59, 127)):
            erased = image.copy()
            erased[ys, 1385:1480] = 0
            self.assertFalse(b._allowed(erased, self.hud, 1.8))
