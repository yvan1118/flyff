"""离线检查相邻小地图零位移的复用和失效条件。"""

import unittest
from unittest.mock import patch

from minimap import restricted_offset
from patrol import Patrol
from test_minimap import _scene


class PatrolCacheTests(unittest.TestCase):
    def test_verified_pair_reuses_zero_until_a_change(self):
        patrol = Patrol(24, limited=False)
        frame = _scene()
        with patch("patrol.offset", wraps=restricted_offset) as match:
            for t in range(4):
                patrol.observe(frame.copy(), 1, t)
                self.assertEqual(patrol.position, (0, 0))
            self.assertEqual(match.call_count, 1)
            # 怪点变动但地形不动，仍要对这张新图单独核验两次。
            changed = _scene(seed=7)
            for t in range(4, 7):
                patrol.observe(changed.copy(), 1, t)
                self.assertEqual(patrol.position, (0, 0))
            self.assertEqual(match.call_count, 3)
            patrol.observe(_scene(3, -4, seed=7), 1, 7)
            self.assertEqual(match.call_count, 4)
            self.assertEqual(patrol.position, (3, -4))

    def test_pause_map_loss_and_ambiguous_positions_require_a_fresh_match(self):
        patrol = Patrol(24, limited=False)
        frame = _scene()
        with patch("patrol.offset", side_effect=[(0, 0), None, (0, 0), (0, 0)]) as match:
            for t in range(3):
                patrol.observe(frame, 1, t)
            self.assertEqual(match.call_count, 1)
            patrol.suspend()
            patrol.observe(frame, 1, 3)
            self.assertIsNone(patrol.position)
            patrol.observe(frame, 1, 4)
            self.assertEqual(match.call_count, 3)
            patrol.observe(_scene(mode="无地形", markers=False), 1, 5)
            self.assertIsNone(patrol.position)
            for t in (6, 7):
                patrol.observe(frame, 1, t)
            self.assertEqual(match.call_count, 4)

    def test_limited_patrol_still_checks_the_anchor_every_time(self):
        patrol = Patrol(24)
        with patch("patrol.offset", wraps=restricted_offset) as match:
            for t in range(4):
                patrol.observe(_scene(), 1, t)
            self.assertEqual(match.call_count, 4)


if __name__ == "__main__":
    unittest.main()
