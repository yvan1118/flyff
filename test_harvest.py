"""七类模型输入、融合与新怪悬停前复核回归。"""

import unittest
from pathlib import Path

import cv2
import numpy as np

from targets import tracked_aims
from yolo_tracker import Track
from yolo_vision import prepare, decode, merge_views


class NewMonsterTests(unittest.TestCase):
    def test_full_resolution(self):
        raw = np.zeros((911, 1920, 3), np.uint8)
        tensor, geo = prepare(raw, (1920, 928))
        self.assertEqual(tensor.shape, (1, 3, 928, 1920))
        output = np.zeros((1, 11, 1), np.float32)
        output[0,:4,0] = (930, 444+geo[1], 32, 26)
        output[0,10,0] = .91
        row, = decode(output, geo, .4)
        self.assertEqual(row[:4], (914, 431, 946, 457))
        self.assertEqual(row[5], 6)

    def test_merge(self):
        a = (30,30,60,60,.85,1)
        b = (31,31,62,62,.91,1)
        c = (100,100,128,148,.86,3)
        self.assertEqual(merge_views([a],[b,c]), [c,a])
        self.assertEqual(merge_views([(30,30,60,60,.22,1)],[b]), [b])

    def test_name_and_body(self):
        folder = Path(__file__).resolve().parent / "采集素材"
        for batch, number, box, kind in (
            ("171108_126509", 76, (993,317,1011,341), 3),
            ("171108_126509", 409, (609,246,629,271), 4),
            ("172619_049684", 29, (1056,274,1088,308), 5),
            ("172245_249133", 1, (1293,292,1308,312), 6),
        ):
            with self.subTest(kind=kind):
                path = next(folder.glob(f"*/play_20261227_{batch}_{number:04}.png"), None)
                if path is None:
                    self.skipTest("未找到采集原图")
                image = cv2.imdecode(np.fromfile(path, np.uint8), cv2.IMREAD_COLOR)
                track = Track(1, box, .91, kind, 2, 0, 0)
                found = tracked_aims(image, [track], 1)
                self.assertEqual(len(found), 1)
                self.assertFalse(tracked_aims(image, [track, track], 1))
                label = next(iter(found))
                l,t,r,b = box
                blank = image.copy()
                blank[t:b,l:r] = (40,90,150)
                self.assertFalse(tracked_aims(blank, [track], 1))
                x,y = label
                image[y-7:y+7,x-40:x+40] = 0
                self.assertFalse(tracked_aims(image, [track], 1))

    def test_training_regions(self):
        import json
        import random
        from tools.harvest_data import LAB, background_pages, rows
        audit = json.loads((LAB / "误框复核.json").read_text(encoding="utf8"))
        source = {audit["文件"]: [r for _, r in rows() if r["文件"] == audit["文件"]]}
        self.assertEqual(len(source[audit["文件"]][0]["框"]), 22)
        self.assertEqual(set(map(int, audit["红线排除"])), {15, 24, 25, 27, 28, 29, 30, 31, 32})
        with self.assertRaises(ValueError):
            next(background_pages({}, random.Random(225)))
        for region in [*audit["红线排除"].values(), audit["屋檐误报"]]:
            self.assertTrue(any(l <= region[0] < region[2] <= r and t <= region[1] < region[3] <= b
                                for l, t, r, b in audit["背景裁剪"]))

    def test_roof_and_leaves(self):
        from tools.check_harvest import audit_background
        from tools.harvest_data import FILES
        from yolo_vision import Detector
        if "play_20261227_172245_249133_0056.png" not in FILES:
            self.skipTest("未找到采集原图")
        report = audit_background(Detector())
        self.assertEqual(len(report), 6)
        for name, result in report.items():
            with self.subTest(name=name):
                self.assertEqual(result["背景可悬停"], 0)
                self.assertEqual(result["背景建轨"], 0)
                if name.endswith("_0056.png"):
                    self.assertGreaterEqual(result["命中"], 18)
