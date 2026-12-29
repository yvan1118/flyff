"""复现树边移动时路沿被动态标记遮挡，检查复核不能改变起点。"""

from pathlib import Path
import unittest
from unittest.mock import patch

import cv2

from minimap import fragment_offset, restricted_offset, take_map
from patrol import Patrol


class PositionCheckTests(unittest.TestCase):
    @unittest.skipUnless(Path(".samples/proof_px_latest7.png").is_file(), "缺少起点片段实拍")
    def test_partial_origin_confirms_last_frame_without_reset(self):
        area = Patrol(24)
        area.observe(cv2.imread(".samples/proof_px_latest_start.png"), 1, 0)
        anchor = area.anchor
        self.assertIsNotNone(anchor)
        for i in range(1, 7):
            area.observe(cv2.imread(f".samples/proof_px_latest{i}.png"), 1, i)
            self.assertIs(area.anchor, anchor)
        self.assertEqual(area.position, (-10, 14))
        references = area.references.copy()
        area.observe(cv2.imread(".samples/proof_px_latest7.png"), 1, 7)
        self.assertIsNone(restricted_offset(anchor, area.current))
        self.assertEqual(fragment_offset(anchor, area.current), (-10, 14))
        self.assertEqual(area.position, (-10, 14))
        self.assertIs(area.anchor, anchor)
        self.assertEqual(area.references, references)

    def test_partial_origin_needs_independent_majority(self):
        area = Patrol(24)
        area.anchor, area.current = object(), object()
        # 前两处参考都指向 (3, 4)，第三处错误地指向 (4, 4)。
        references = [((3, 0), object()), ((0, 4), object()), ((4, 0), object())]
        deltas = {sample: (0, 4) if x else (3, 0) for (x, _), sample in references}
        with patch("patrol.offset", side_effect=lambda a, b: deltas.get(a)), \
                patch("patrol.fragment_offset", return_value=(3, 4)) as partial:
            self.assertIsNone(area._locate())
            area.references = references[:1]
            self.assertEqual(area._locate(), (3, 4))
            area.references = references[1:]
            self.assertIsNone(area._locate())
            area.references = references.copy()
            self.assertEqual(area._locate(), (3, 4))
            partial.return_value = (4, 4)
            self.assertIsNone(area._locate())
            partial.return_value = None
            self.assertIsNone(area._locate())
            self.assertEqual(area.references, references)

    @unittest.skipUnless(Path(".samples/proof_compact_side_4.png").is_file(), "缺少草地边缘实拍")
    def test_partial_grass_edge_must_agree_with_second_reference(self):
        area = Patrol(24)
        for i, name in enumerate(("start", "one", "two", "3", "4")):
            frame = cv2.imread(f".samples/proof_compact_side_{name}.png")
            area.observe(frame, 1, i)
            if i == 0:
                anchor = area.anchor
            if i >= 3:
                self.assertIsNone(restricted_offset(anchor, area.current))
                self.assertEqual(area.position, (-12, 15))
                self.assertIs(area.anchor, anchor)
                self.assertTrue(area.near_edge)
        self.assertEqual(len(area.references), 2)
        area.references = area.references[:1]
        self.assertIsNone(area._locate())

    def test_one_reference_or_disagreement_cannot_confirm_position(self):
        area = Patrol(24)
        area.anchor, area.current = object(), object()
        area.references = [((3, 0), object())]
        with patch("patrol.offset", return_value=None):
            self.assertIsNone(area._locate())
        area.references.append(((0, 4), object()))
        with patch("patrol.offset", side_effect=[None, (3, 0), None]):
            self.assertIsNone(area._locate())
        with patch("patrol.offset", side_effect=[None, (3, 0), (1, 4)]):
            self.assertIsNone(area._locate())
        with patch("patrol.offset", side_effect=[None, (3, 0), (0, 4)]):
            self.assertEqual(area._locate(), (3, 4))
        self.assertEqual(len(area.references), 2)
        area.current = None
        self.assertIsNone(area._locate())

    @unittest.skipUnless(Path(".samples/proof_round2_9.png").is_file(), "本地没有树边实拍")
    def test_sparse_road_recovered_without_chaining(self):
        area = Patrol(24)
        for i in range(1, 8):
            frame = cv2.imread(f".samples/proof_round2_{i}.png")
            area.observe(frame, 1, i)
        anchor, references = area.anchor, area.references.copy()
        frame = cv2.imread(".samples/proof_round2_8.png")
        with patch("patrol.offset", side_effect=lambda a, b: None if a is anchor else restricted_offset(a, b)):
            area.observe(frame, 1, 8)
        self.assertEqual(area.position, (4, -12))
        self.assertIs(area.anchor, anchor)
        self.assertEqual(area.references, references)
        self.assertLessEqual(len(area.references), 4)
        area.observe(cv2.imread(".samples/proof_round2_9.png"), 1, 9)
        self.assertEqual(area.position, (4, -12))

    @unittest.skipUnless(Path(".samples/proof_final_7.png").is_file(), "本地没有短路沿实拍")
    def test_short_road_at_edge_of_map(self):
        start = take_map(cv2.imread(".samples/proof_final_start.png"), 1)
        for i in range(1, 8):
            current = take_map(cv2.imread(f".samples/proof_final_{i}.png"), 1)
            expected = (2, 1) if i == 1 else (4, 3)
            self.assertEqual(restricted_offset(start, current), expected)
            self.assertEqual(restricted_offset(current, start), tuple(-n for n in expected))
