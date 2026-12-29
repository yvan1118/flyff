"""离线复现巨怪附近开怪后立即取消的问题，验证新追击和现有追击分别检查。"""

from pathlib import Path
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import cv2
import numpy as np

from engagement import screen_to_map
from giant_avoidance import Avoidance
from targets import find_targets


class GiantStartTests(unittest.TestCase):
    def setUp(self):
        self.danger = Avoidance()
        self.danger.position = (0, 0)

    def test_one_step_jitter_does_not_start_chase(self):
        # 同一目标，角色和巨怪各动一格，原追击条件会从允许变成拒绝。
        self.danger.tracks = [((10, 0), 0)]
        self.assertTrue(self.danger.permits((3, 7)))
        self.assertFalse(self.danger.can_start((3, 7), 0))
        self.danger.position = (0, 1)
        self.danger.tracks = [((9, 0), .2)]
        self.assertFalse(self.danger.permits((3, 7)))
        self.assertFalse(self.danger.can_start((3, 7), .2))

    def test_entire_segment_must_keep_margin(self):
        # 两端均在安全范围，路径中段却从巨怪身旁穿过。
        self.danger.tracks = [((8, 10), 0)]
        self.assertTrue(self.danger.permits((16, 0)))
        self.assertFalse(self.danger.can_start((16, 0), 0))
        self.assertTrue(self.danger.can_start((16, -3), 0))
        self.danger.tracks.append(((9, -9), 0))
        self.assertFalse(self.danger.can_start((16, -3), 0))

    def test_only_outward_targets_inside_margin(self):
        self.danger.tracks = [((10, 0), 0)]
        self.assertFalse(self.danger.can_start(None, 0))
        self.assertFalse(self.danger.can_start((0, 6), 0))
        self.assertTrue(self.danger.can_start((-2, 1), 0))
        self.danger.tracks = [((8, 0), 0)]
        self.assertFalse(self.danger.can_start((-.5, 0), 0))
        self.assertTrue(self.danger.can_start((-3, 1), 0))
        self.danger.tracks = [((7, 0), 0)]
        self.assertFalse(self.danger.can_start((-3, 1), 0))
        self.assertTrue(self.danger.permits((-3, 1), retreat=True))

    def test_wait_one_second_after_confirmed_clearance(self):
        area = SimpleNamespace(position=(0, 0))
        image = np.zeros((860, 1440, 3), np.uint8)
        self.enterContext(patch("giant_avoidance.heading", return_value=(0, -1)))
        self.enterContext(patch("giant_avoidance.giant_markers", return_value=[]))
        feet = self.enterContext(patch("giant_avoidance.find_giants", return_value=[(1000, 498)]))
        self.danger.observe(image, 1, area, 0)
        self.assertTrue(self.danger.active)
        self.assertFalse(self.danger.can_start((-6, 0), 0))
        feet.return_value = []
        area.position = (-5, 0)
        self.danger.observe(image, 1, area, .8)
        self.assertTrue(self.danger.active)
        self.danger.observe(image, 1, area, 1)
        self.assertFalse(self.danger.active)
        self.assertTrue(self.danger.permits((-6, 0)))
        self.assertFalse(self.danger.can_start((-6, 0), 1.99))
        self.assertTrue(self.danger.can_start((-6, 0), 2))

    def test_no_giant_or_uncertain_position(self):
        self.assertTrue(self.danger.can_start((2, 3), 0))
        self.danger.uncertain = True
        self.assertFalse(self.danger.can_start((2, 3), 1))
        self.danger.uncertain = False
        self.danger.tracks = [((15, 15), 0)]
        self.danger.position = None
        self.assertFalse(self.danger.can_start((2, 3), 2))

    @unittest.skipUnless(Path(".samples/proof_field_1.png").is_file(), "本地没有野外实拍")
    def test_recorded_outward_target_is_available(self):
        image = cv2.imread(".samples/proof_field_1.png")
        self.danger.observe(image, 1, SimpleNamespace(position=(0, 0)), 0)
        self.assertTrue(self.danger.known)
        targets = [screen_to_map(p, image.shape, 1, self.danger.forward) for p in find_targets(image, 1)]
        self.assertFalse(self.danger.can_start(targets[0], 0))
        self.assertTrue(self.danger.can_start(targets[1], 0))


if __name__ == "__main__":
    unittest.main()
