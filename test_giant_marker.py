"""离线验证小地图粉紫点的位置及拒识条件。"""

from pathlib import Path
import unittest
from unittest.mock import patch

import cv2
import numpy as np

from giant_marker import giant_markers


class GiantMarkerTests(unittest.TestCase):
    @staticmethod
    def round_marker_crop():
        """按巨型蘑菇与普通蘑菇同屏实拍的形状和位置构造归一化小地图。"""
        crop = np.full((145, 144, 3), (128, 210, 252), np.uint8)
        # 这些普通怪标记的橙色边缘在二次锐化后会丢失。
        for x in range(43, 115, 9):
            crop[95:100, x:x + 5] = (15, 168, 252)
            crop[96:99, x + 1:x + 4] = (90, 223, 254)
        marker = crop[63:68, 66:71]
        marker[1:4, :] = marker[:, 1:4] = (205, 150, 210)
        marker[2, 1] = marker[2, 3] = marker[3, 2:4] = (246, 186, 246)
        return crop

    def test_round_marker_with_dark_rim(self):
        crop = self.round_marker_crop()
        with patch("giant_marker._map_crop", return_value=crop):
            # 缩小后右上方可能额外丢失一至两个边缘像素。
            for area, missing in ((21, ()), (20, ((63, 69),)), (19, ((63, 69), (64, 70)))):
                for pixel in missing:
                    crop[pixel] = crop[0, 0]
                for scale in (1, 1.5, 2):
                    with self.subTest(area=area, scale=scale):
                        points = giant_markers(None, scale)
                        self.assertEqual(len(points), 1)
                        np.testing.assert_allclose(points[0], (-4, -7), atol=0.2)

    def test_reject_larger_icons(self):
        for case in ("方形", "箭头粘连", "亮芯过大", "亮边", "中心缺口", "普通怪不足"):
            crop = self.round_marker_crop()
            marker = crop[63:68, 66:71]
            if case == "方形":
                marker[0, 0] = marker[0, 1]
                marker[0, 3] = crop[0, 0]
            elif case == "箭头粘连":
                crop[65, 71] = marker[0, 1]
            elif case == "亮芯过大":
                marker[1:4, 1:4] = (246, 186, 246)
            elif case == "亮边":
                marker[0, 1] = (246, 186, 246)
            elif case == "中心缺口":
                marker[2, 2] = crop[0, 0]
            else:
                crop[95:100, 43:48] = crop[0, 0]
            with self.subTest(case=case), patch("giant_marker._map_crop", return_value=crop):
                self.assertEqual(giant_markers(None, 1.5), [])

    def test_no_map(self):
        for image in (None, np.zeros((100, 120, 3), np.uint8),
                      np.full((400, 800, 3), (246, 186, 246), np.uint8)):
            self.assertEqual(giant_markers(image, 1), [])

    def test_ambiguous_icons(self):
        crop = np.zeros((145, 144, 3), np.uint8)
        with patch("giant_marker._map_crop", return_value=crop), \
                patch("giant_marker._dots", return_value=((20, 10),) * 12):
            for size, color in ((4, (246, 186, 246)), (4, (0, 0, 255)), (9, (205, 150, 210))):
                crop[60:60 + size, 60:60 + size] = color
                self.assertEqual(giant_markers(None, 1), [])
                crop.fill(0)
            # 两个相似标记同时出现时不能猜测跟踪对象。
            for x in (60, 80):
                crop[60:64, x:x + 4] = (205, 150, 210)
                crop[61:63, x + 1:x + 3] = (246, 186, 246)
            self.assertEqual(giant_markers(None, 1), [])

    def test_field_samples(self):
        samples = Path(__file__).parent / ".samples"
        expected = {"proof_field_1": (-7.3, 4.5), "proof_field_5": (-3, -5.6),
                    "proof_field_6": (-2.6, -2.8), "proof_field_7": (-2.6, -2.6),
                    "proof_field_8": (3.5, -5.7)}
        # 巨怪锁定后标记变红，箭头遮挡以及城内图标也要拒绝。
        rejected = ("proof_field_9", "proof_field_10", "proof_field_start",
                    "proof_town", "proof_town2", "proof_safe_end", "patrol_home", "idle")
        if not all((samples / f"{name}.png").is_file() for name in (*expected, *rejected)):
            self.skipTest("当前目录未保留野外实拍截图")
        for name in (*expected, *rejected):
            image = cv2.imread(str(samples / f"{name}.png"))[:220, -220:]
            for scale in (0.75, 1, 1.25, 1.5, 2):
                resized = cv2.resize(image, None, fx=scale, fy=scale)
                for pad in (0, 8, 16):
                    with self.subTest(name=name, scale=scale, pad=pad):
                        frame = cv2.copyMakeBorder(resized, 0, pad, 0, pad, cv2.BORDER_CONSTANT)
                        points = giant_markers(frame, scale)
                        if name in expected:
                            self.assertEqual(len(points), 1)
                            np.testing.assert_allclose(points[0], expected[name], atol=0.5)
                        else:
                            self.assertEqual(points, [])


if __name__ == "__main__":
    unittest.main()
