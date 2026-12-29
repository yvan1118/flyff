"""用合成地形和模拟识别结果回放巨型怪出现、解除追击、撤离和恢复攻击。"""

from math import dist
from pathlib import Path
import unittest
from unittest.mock import patch

import cv2
import numpy as np

from battle import Battle, Options
from engagement import ground_to_map
from giant_avoidance import Avoidance
from hud import Hud
from patrol import Patrol


class GiantAvoidanceTests(unittest.TestCase):
    def setUp(self):
        # 游戏画面为 1440×860，脚点 (720, 498)，正右方 280 像素即地图上 4 格。
        self.frame = np.full((900, 1450, 3), (60, 115, 145), np.uint8)
        self.hud = Hud((10, 40), 1, 1, ())
        self.battle = Battle(Options(scan=False, heal=False, radius=16))
        self.area = self.battle.area
        self.danger = self.battle.danger
        self.enterContext(patch.object(self.area, "observe"))
        self.area.position = (0, 0)
        self.heading = self.enterContext(patch("giant_avoidance.heading", return_value=(0, -1)))
        self.enterContext(patch("battle.heading", self.heading))
        self.feet = self.enterContext(patch("giant_avoidance.find_giants", return_value=[]))
        self.markers = self.enterContext(patch("giant_avoidance.giant_markers", return_value=[]))
        self.health = self.enterContext(patch("battle.target_health", return_value=None))
        self.enterContext(patch("battle.giant_name", return_value=False))
        self.enterContext(patch("battle.dangerous_target", return_value=False))
        self.enterContext(patch("battle.find_targets", return_value=[(650, 443)]))
        self.aim = self.enterContext(patch("battle.verified_aim", return_value=(650, 498)))

    def step(self, now):
        return self.battle.decide(self.frame, self.hud, now)

    def attack(self):
        self.assertFalse(self.step(0).has_input)
        action = self.step(.2)
        self.assertTrue(action.attack)
        self.assertEqual((action.point, action.clicks), ((660, 538), 1))

    def test_prepared_attack_interrupted_then_two_safe_frames(self):
        self.assertFalse(self.step(0).has_input)
        self.assertIsNotNone(self.battle.candidate)
        before = self.aim.call_count
        self.heading.return_value = (1, 0)
        self.feet.return_value = [(720, 338)]
        retreat = self.step(.2)
        # 巨型怪出现后不得再次瞄准或攻击。
        self.assertEqual(self.aim.call_count, before)
        self.assertFalse(retreat.attack or retreat.cancel_target)
        self.assertIsNone(retreat.point)
        self.assertEqual(retreat.stride, "S")
        self.assertIsNone(self.battle.candidate)
        self.feet.return_value = []
        self.area.position = (-5, 0)
        self.heading.return_value = (0, -1)
        self.assertFalse(self.step(1.4).has_input)
        self.assertTrue(self.danger.active)
        self.assertFalse(self.step(1.6).has_input)
        self.assertFalse(self.danger.active)
        self.assertFalse(self.step(1.8).has_input)
        self.assertFalse(self.step(2.6).has_input)
        resumed = self.step(2.8)
        self.assertTrue(resumed.attack)
        self.assertEqual((resumed.point, resumed.clicks), ((660, 538), 1))

    def test_cancel_before_retreat_and_require_walkable_ground(self):
        self.attack()
        self.feet.return_value = [(720, 338)]
        self.health.return_value = .8
        cancel = self.step(.4)
        self.assertTrue(cancel.cancel_target)
        self.assertIsNone(cancel.point)
        self.health.return_value = None
        self.assertFalse(self.step(.75).has_input)
        self.frame[:] = 0
        self.assertFalse(self.step(.9).has_input)
        self.assertIsNone(self.danger.departure)
        self.frame[:] = (60, 115, 145)
        retreat = self.step(1.5)
        self.assertFalse(retreat.attack or retreat.cancel_target)
        self.assertIsNone(retreat.point)
        self.assertEqual(retreat.stride, "S")
        self.assertFalse(self.step(1.7).has_input)

    def test_cancel_failure_stops_without_moving(self):
        self.attack()
        self.health.return_value = .7
        self.feet.return_value = [(1000, 498)]
        self.assertTrue(self.step(.4).cancel_target)
        stopped = self.step(1.4)
        self.assertTrue(stopped.stop)
        self.assertFalse(stopped.has_input)

    def test_one_frame_giant_without_marker_does_not_break_existing_fight(self):
        self.attack()
        self.health.return_value = 1
        self.assertFalse(self.step(.35).has_input)
        self.feet.return_value = [(720, 338)]
        self.assertFalse(self.step(.5).has_input)
        self.assertFalse(self.danger.tracks)
        self.feet.return_value = []
        self.health.return_value = .8
        self.assertFalse(self.step(.65).has_input)
        self.assertTrue(self.battle.owned and self.battle.damage_seen)
        self.feet.return_value = [(720, 338)]
        self.assertFalse(self.step(.8).has_input)
        self.assertTrue(self.step(.95).cancel_target)

    def test_giant_with_minimap_evidence_still_interrupts_on_first_frame(self):
        self.attack()
        self.health.return_value = 1
        self.assertFalse(self.step(.35).has_input)
        self.feet.return_value = [(1000, 498)]
        self.markers.return_value = [(4, 0)]
        self.assertTrue(self.step(.5).cancel_target)

    def test_camera_turn_keeps_world_position(self):
        self.feet.return_value = [(1000, 498)]
        turn = self.step(0)
        self.assertEqual(turn.camera, 1)
        self.assertAlmostEqual(turn.camera_seconds, .33)
        self.assertIsNone(turn.point)
        self.assertIsNone(turn.stride)
        self.assertFalse(self.step(.2).has_input)
        self.feet.return_value = []
        self.heading.return_value = (-1, 0)
        turned = self.step(1.3)
        self.assertEqual(self.danger.tracks[0][0], (4, 0))
        self.assertFalse(turned.attack)
        self.assertIsNone(turned.point)
        self.assertEqual(turned.stride, "W")
        self.assertEqual(turned.camera, 0)

    def test_obstacles_after_camera_turn_prevent_stride(self):
        self.feet.return_value = [(440, 498)]
        self.assertEqual(self.step(0).camera, -1)
        self.feet.return_value = []
        self.heading.return_value = (1, 0)
        self.frame[:] = 0
        self.assertFalse(self.step(.9).has_input)
        self.frame[:] = (60, 115, 145)
        self.assertEqual(self.step(1.5).stride, "W")

    def test_side_path_cannot_substitute_for_straight_stride(self):
        self.feet.return_value = [(720, 338)]
        # 后侧中轴有岩石，虽有斜向空地也只能先转镜头。
        self.frame[620:692, 711:749] = (125, 137, 140)
        turn = self.step(0)
        self.assertIn(turn.camera, (-1, 1))
        self.assertIsNone(turn.stride)
        self.assertIsNone(turn.point)

    def test_stale_heading_waits_without_blind_stride(self):
        self.feet.return_value = [(1000, 498)]
        for now in (0, .8, 1.6):
            turn = self.step(now)
            self.assertEqual(turn.camera, 1)
            self.assertIsNone(turn.stride)
            self.assertIsNone(turn.point)
        for now in (2.4, 4, 10):
            waiting = self.step(now)
            self.assertFalse(waiting.stop or waiting.has_input)
            self.assertIn("转向未生效", waiting.message)
        self.heading.return_value = (-1, 0)
        self.feet.return_value = []
        self.assertEqual(self.step(10.1).stride, "W")

    def test_boundary_forbids_escape_out_of_range(self):
        self.area.position = (-15, 0)
        self.feet.return_value = [(1000, 498)]
        for now in (0, .6, 1.2, 4.8, 12):
            waiting = self.step(now)
            self.assertFalse(waiting.has_input or waiting.stop)
            self.assertTrue(self.danger.active)
            self.assertIsNone(self.danger.departure)

    def test_lost_position_cancels_and_stops(self):
        self.attack()
        self.area.position = None
        self.feet.return_value = [(1000, 498)]
        self.assertTrue(self.step(.4).cancel_target)
        self.assertFalse(self.step(.9).has_input)
        stopped = self.step(1.4)
        self.assertTrue(stopped.stop)
        self.assertFalse(stopped.has_input)

    def assert_stops_after_three_seconds(self, first):
        for delay in (0, .7, 1.8, 2.99):
            waiting = self.step(first + delay)
            self.assertFalse(waiting.has_input)
            self.assertFalse(waiting.stop)
        stopped = self.step(first + 3)
        self.assertFalse(stopped.has_input)
        self.assertTrue(stopped.stop)

    def test_unlocated_before_first_attack(self):
        self.area.position = None
        self.feet.return_value = [(1000, 498)]
        self.assert_stops_after_three_seconds(0)
        self.aim.assert_not_called()

    def test_lost_giant_before_retreat_confirmed(self):
        self.feet.return_value = [(720, 338)]
        self.assertEqual(self.step(0).stride, "S")
        self.feet.return_value = []
        self.area.position = (0, 5)
        # 只看到一帧安全距离。下一帧巨怪位置记录已过期，从这时开始计时。
        self.assertFalse(self.step(6.9).has_input)
        self.assertTrue(self.danger.active)
        self.assert_stops_after_three_seconds(8)
        self.aim.assert_not_called()

    def test_expired_alert_rechecks_real_field_before_resuming(self):
        self.feet.return_value = [(720, 338)]
        self.assertEqual(self.step(0).stride, "S")
        self.feet.return_value = []
        clear = self.enterContext(patch("giant_avoidance.clear_nearby_field", return_value=False))
        for now in (7.1, 11, 13):
            wait = self.step(now)
            self.assertFalse(wait.has_input or wait.stop)
        clear.return_value = True
        for now in (13.1, 13.2, 14, 14.12):
            self.assertFalse(self.step(now).has_input)
            self.assertTrue(self.danger.active)
        self.assertFalse(self.step(14.25).has_input)
        self.assertFalse(self.danger.active)
        self.assertFalse(self.step(14.7).has_input)
        self.assertTrue(self.step(14.85).attack)

    def test_giant_returning_during_clear_check_blocks_attack(self):
        self.danger.fleeing = True
        self.enterContext(patch("giant_avoidance.clear_nearby_field", return_value=True))
        self.assertFalse(self.step(0).has_input)
        self.assertFalse(self.step(.15).has_input)
        self.feet.return_value = [(720, 338)]
        self.assertEqual(self.step(.25).stride, "S")
        self.assertTrue(self.danger.active)
        self.assertFalse(self.danger.field_checks)
        self.aim.assert_not_called()

    def test_marker_only_corrects_nearby_confirmed_giant(self):
        self.markers.return_value = [(3, 1)]
        self.step(0)
        self.assertFalse(self.danger.known)
        self.feet.return_value = [(1000, 498)]
        self.step(.2)
        self.assertEqual(self.danger.tracks[0][0], (3, 1))
        self.markers.return_value = [(-3, 1)]
        self.step(.4)
        self.assertEqual(self.danger.tracks[0][0], (4, 0))

    def test_route_cannot_cross_distant_giant(self):
        self.danger.position = (0, 0)
        self.danger.tracks = [((10, 0), 0)]
        self.assertFalse(self.danger.permits((20, 0)))
        self.assertTrue(self.danger.permits((0, 10)))
        self.assertTrue(self.danger.permits((-3, 0)))

    def test_unconfirmed_retreat_progress_waits_and_recovers(self):
        self.feet.return_value = [(720, 338)]
        for now in (0, 1.2, 2.4):
            move = self.step(now)
            self.assertIsNone(move.point)
            self.assertEqual(move.stride, "S")
            self.assertFalse(move.attack)
        # 三次短按后原地没动，不能继续尝试或误认为已脱险。
        for now in (3.6, 5.2, 9):
            waiting = self.step(now)
            self.assertFalse(waiting.stop or waiting.has_input)
            self.assertIn("受阻", waiting.message)
        # 巨怪走远，连续两帧确认后能自行恢复，不需要重启。
        self.feet.return_value = []
        self.area.position = (0, 7)
        for now in (9.2, 9.4, 10.5):
            self.assertFalse(self.step(now).has_input)
        self.assertTrue(self.step(10.7).attack)

    def test_wrong_direction_pauses_only_motion(self):
        self.feet.return_value = [(720, 338)]
        self.assertEqual(self.step(0).stride, "S")
        self.area.position = (0, -1)
        for now in (1, 2, 8):
            waiting = self.step(now)
            self.assertFalse(waiting.stop or waiting.has_input)
            self.assertIn("方向异常", waiting.message)

    def test_already_fleeing_safe_outward_then_giant_closes_in(self):
        self.danger.fleeing = True
        self.feet.return_value = [(1287, 498)]
        self.danger.next_step = .25
        self.assertFalse(self.step(0).has_input)
        self.assertIsNone(self.battle.candidate)
        self.assertFalse(self.step(.3).has_input)
        self.assertTrue(self.step(.45).attack)
        self.health.return_value = .9
        self.assertFalse(self.step(.6).has_input)
        self.assertTrue(self.battle.owned)
        self.feet.return_value = [(1190, 498)]
        self.assertTrue(self.step(.8).cancel_target)

    def test_route_changes_before_click(self):
        self.danger.fleeing = True
        self.feet.return_value = [(1287, 498)]
        self.assertFalse(self.step(0).has_input)
        self.assertIsNotNone(self.battle.candidate)
        self.feet.return_value.append((160, 498))
        for now in (.2, .4):
            step = self.step(now)
            self.assertFalse(step.attack or step.stop)
            self.assertIsNone(step.point)
            self.assertIsNone(self.battle.candidate)

    def test_stale_location_cannot_authorize_a_new_chase(self):
        self.danger.fleeing = True
        self.feet.return_value = [(1287, 498)]
        self.assertFalse(self.step(0).has_input)
        self.assertIsNotNone(self.battle.candidate)
        self.feet.return_value = []
        self.assertFalse(self.step(.7).attack)
        self.assertIsNone(self.battle.candidate)

    def test_hold_allows_new_safe_target_without_restart(self):
        self.feet.return_value = [(1190, 498)]
        self.danger.observe(self.frame[40:, 10:], 1, self.area, 0)
        self.danger._pause_motion("撤离转向未生效")
        self.assertFalse(self.step(.1).has_input)
        self.feet.return_value = [(1287, 498)]
        self.assertFalse(self.step(.3).has_input)
        self.assertTrue(self.step(.45).attack)
        self.assertIsNone(self.danger.hold)
        # 已向外接近目标，离开缓冲区第一帧也不能反向取消。
        self.health.return_value = .8
        self.area.position = (-1, 0)
        self.feet.return_value = [(1357, 498)]
        for now in (.6, .75):
            self.assertFalse(self.step(now).has_input)
            self.assertTrue(self.battle.owned)

    def test_name_without_location_cancels_then_stops(self):
        self.attack()
        with patch("battle.giant_name", return_value=True):
            self.assertTrue(self.step(.4).cancel_target)
            stopped = self.step(1.4)
            self.assertTrue(stopped.stop)
            self.assertFalse(stopped.has_input)


class RecordedRetreatTests(unittest.TestCase):
    def test_retreat_in_field(self):
        # 只验证新画面中选择的方向。单张截图不能证明角色已经脱险。
        area = Patrol(24)
        hud = Hud((0, 0), 1, 1, ())
        for name in ("field_5", "field_6", "field_7", "field_8", "field_9", "field_10", "ground_before"):
            path = Path(__file__).parent / ".samples" / f"proof_{name}.png"
            if not path.is_file():
                self.skipTest("本地未保留巨型怪实拍图")
            with self.subTest(frame=name):
                image = cv2.imread(str(path))
                area.position = (4, 5) if name in ("field_9", "field_10") else (1, 10)
                danger = Avoidance()
                danger.observe(image, hud.scale, area, 0)
                self.assertTrue(danger.active)
                self.assertEqual(len(danger.tracks), 1)
                decision = danger.retreat(image, hud, area, 0)
                self.assertIsNone(decision.point)
                self.assertFalse(decision.attack)
                if name not in ("field_6", "ground_before"):
                    self.assertIn(decision.camera, (-1, 1))
                    self.assertTrue(.07 <= decision.camera_seconds <= .33)
                    self.assertIsNone(decision.stride)
                    continue
                self.assertEqual(decision.stride, "S")
                self.assertEqual(decision.camera, 0)
                probe = (image.shape[1] // 2, image.shape[0] // 2 + 68 + 136)
                delta = ground_to_map(probe, image.shape, hud.scale, danger.forward)
                end = tuple(np.add(area.position, delta))
                giant = danger.tracks[0][0]
                self.assertGreater(dist(end, giant), dist(area.position, giant))
                self.assertLess(dist(end, (0, 0)), area.radius)


if __name__ == "__main__":
    unittest.main()
