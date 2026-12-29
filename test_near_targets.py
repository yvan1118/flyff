"""离线复现贴身怪物因挥拳、侧身或缺少脚下阴影而被错误跳过。"""

from math import dist
from pathlib import Path
import unittest

import cv2
import numpy as np

from targets import find_targets, near_targets, tracked_aims, verified_aim
from yolo_tracker import Track


class NearTargetsTests(unittest.TestCase):
    def test_near_cap_size_tracks_the_pose_and_rejects_unrelated_boxes(self):
        for n, box in ((10, (863, 535, 953, 609)), (13, (872, 537, 964, 614)),
                       (17, (866, 538, 963, 616)), (18, (865, 537, 964, 615))):
            with self.subTest(frame=n):
                image = self.frame(f"chain_B{n:03}")
                label = (909, 525)
                track = Track(1, box, .93, 0, 4, 0, 0)
                choices = tracked_aims(image, [track], 1)
                self.assertIn(label, choices)
                self.assertLess(dist(choices[label][0], (918, 576)), 12)
                for other in (Track(1, box, .4, 0, 4, 0, 0),
                              Track(1, (854, 528, 935, 610), .97, 0, 4, 0, 0)):
                    self.assertNotIn(label, tracked_aims(image, [other], 1))
                image[542:609, 864:953] = (144, 55, 68)
                self.assertNotIn(label, tracked_aims(image, [track], 1))

    # 实拍怪名、可见菌盖和成品模型在该帧输出的检测框。
    samples = (
        ("proof_yolo_run8", (802, 357), (795, 399), (773, 370, 819, 427)),
        ("proof_sun_live6", (1073, 399), (1072, 451), (1038, 419, 1110, 479)),
        ("proof_simple_two", (856, 379), (859, 424), (823, 390, 903, 460)),
        ("proof_px_end3", (858, 404), (898, 474), (853, 445, 935, 503)),
        ("proof_outline_live10", (1066, 543), (1073, 595), (1025, 555, 1116, 628)),
    )

    def frame(self, name):
        path = Path(__file__).parent / ".samples" / (name + ".png")
        if not path.exists():
            self.skipTest(f"未找到实拍画面 {name}")
        return cv2.imread(str(path))

    def test_near_cap_precedes_distant_targets_and_can_be_rechecked(self):
        for name, label, aim, box in self.samples:
            image = self.frame(name)
            with self.subTest(name=name):
                self.assertEqual(find_targets(image)[0], label)
                self.assertEqual(near_targets(image)[0], label)
                self.assertLessEqual(dist(verified_aim(image, label), aim), 2)
                track = Track(1, box, .8, 0, 3, 0, 0)
                self.assertEqual(tracked_aims(image, (track,), 1)[label], (aim, track))

    def test_pose_and_scale_changes_preserve_visible_body(self):
        for name, _, aim, _ in self.samples:
            original = self.frame(name)
            for scale in (.75, 1.25, 1.5):
                with self.subTest(name=name, scale=scale):
                    image = cv2.resize(original, None, fx=scale, fy=scale)
                    label = near_targets(image, scale)[0]
                    self.assertLess(dist(verified_aim(image, label, scale), np.multiply(aim, scale)), 4 * scale)

    def test_erased_body_never_uses_detection_box_as_click_point(self):
        for name, label, _, box in self.samples:
            with self.subTest(name=name):
                image = self.frame(name)
                x, y = label
                image[y + 7:y + 120, x - 84:x + 85] = (43, 100, 140)
                track = Track(1, box, .99, 0, 10, 0, 0)
                self.assertNotIn(label, near_targets(image))
                self.assertIsNone(verified_aim(image, label))
                self.assertFalse(tracked_aims(image, (track,), 1))

    def test_foreshortened_cap_needs_matching_body_and_established_track(self):
        for name, label, box, expected in (
                ("locktest_c042", (593, 554), (570, 528, 637, 584), (605, 564)),
                ("locktest_c042", (593, 554), (569, 562, 638, 593), (605, 564)),
                ("locktest_c049", (805, 656), (766, 660, 843, 715), (809, 680))):
            with self.subTest(name=name):
                scene = self.frame(name)
                track = Track(8, box, .58, 0, 4, 0, 0)
                self.assertEqual(tracked_aims(scene, [track], 1)[label][0], expected)
                for score, hits in ((.99, 1), (.32, 5)):
                    weak = Track(8, box, score, 0, hits, 0, 0)
                    self.assertFalse(tracked_aims(scene, [weak], 1))
                x, y = label
                scene[y+7:y+90, x-69:x+69] = (43, 100, 140)
                self.assertFalse(tracked_aims(scene, [track], 1))

    def test_giant_avatar_and_decorative_caps_are_not_recovered(self):
        for name, label in (("proof_field_9", (818, 422)), ("proof_try6", (1098, 323)),
                            ("proof_normal_2", (964, 411))):
            with self.subTest(name=name):
                image = self.frame(name)
                self.assertNotIn(label, near_targets(image))
                self.assertIsNone(verified_aim(image, label))


if __name__ == "__main__":
    unittest.main()
