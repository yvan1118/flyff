"""验证检测器坐标、模型轨迹约束和点击保护，不向游戏发送输入。"""

from pathlib import Path
import unittest
from unittest.mock import patch

import cv2
import numpy as np

from battle import Battle, Options
from hud import read_hud
from targets import tracked_aims
from yolo_tracker import Track
from yolo_vision import Detector, MODEL_PATH, Vision, decode, prepare


class VisionTests(unittest.TestCase):
    def test_restore_padding_and_suppress_overlapping_boxes(self):
        image = np.zeros((855, 1920, 3), np.uint8)
        image[400:440, 960:990] = (20, 40, 240)
        tensor, geo = prepare(image)
        self.assertEqual(tensor.shape, (1, 3, 448, 960))
        self.assertAlmostEqual(float(tensor[0, 0, 220, 485]), 240/255, places=5)
        result = np.array([[480, 224, 20, 20, .92, 0, 0],
                           [481, 225, 20, 20, .70, 0, 0],
                           [100, 3, 22, 22, 0, .95, 0],
                           [np.nan, 210, 20, 20, .99, 0, 0],
                           [300, 330, 20, 20, 0, 0, .13]], np.float32)
        found = decode(result.T[None], geo, .2)
        self.assertEqual(len(found), 1)
        np.testing.assert_allclose(found[0][:4], [940, 407.5, 980, 447.5], atol=.1)
        self.assertEqual(found[0][-1], 0)

    def test_unsupported_output_cannot_be_used_as_locations(self):
        with self.assertRaises(ValueError):
            decode(np.zeros((1, 84, 2100)), (), .4)

    def test_no_name_no_target_even_if_score_is_high(self):
        frame = np.zeros((855, 1920, 3), np.uint8)
        cv2.circle(frame, (875, 390), 30, (10, 20, 179), -1)
        track = Track(5, (839, 358, 911, 425), .99, 0, 10, 0, 0)
        self.assertFalse(tracked_aims(frame, [track], 1))

    @unittest.skipUnless(MODEL_PATH.exists() and Path(".samples/proof_reconnect_start.png").exists(),
                         "本地没有成品权重或独立测试画面")
    def test_detector_drives_click_and_tracks_during_combat(self):
        frame = cv2.imread(".samples/proof_reconnect_start.png")
        hud = read_hud(frame)
        vision = Vision(Detector(log=lambda _: None), lambda _: None)
        b = Battle(Options(heal=False, radius=24, limited=False))
        with patch("battle.find_targets", return_value=[]):
            first, _ = vision.observe(frame, hud, 1)
            self.assertTrue(first)
            self.assertFalse(b.decide(frame, hud, 1, tracks=first).has_input)
            second, _ = vision.observe(frame, hud, 1.1)
            hit = b.decide(frame, hud, 1.1, tracks=second)
            self.assertTrue(hit.attack, hit.message)
            self.assertEqual(b.track.hits, 2)
            x, y = hit.point
            a, c, d, e = b.track.box
            self.assertTrue(a <= x <= d and c <= y <= e)
        vision.reset()
        third, _ = vision.observe(frame, hud, 2.5)
        self.assertTrue(all(t.hits == 1 for t in third))


if __name__ == "__main__":
    unittest.main()

