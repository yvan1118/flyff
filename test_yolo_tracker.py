"""只使用合成检测框验证轨迹，不加载模型或访问实际窗口。"""

from dataclasses import FrozenInstanceError
import unittest

from yolo_tracker import Track, Tracker


def box(x=0, y=0, score=.9, cls=0, size=20):
    return x, y, x + size, y + size, score, cls


class TrackerTests(unittest.TestCase):
    def setUp(self):
        self.tracker = Tracker(high=.40, low=.20)

    def test_raw_box_center_and_velocity(self):
        first, = self.tracker.update([box(10.25, 20.5)], 1)
        self.assertIsInstance(first, Track)
        self.assertEqual(first.center, (20.25, 30.5))
        self.assertEqual((first.hits, first.vx, first.vy), (1, 0, 0))
        with self.assertRaises(FrozenInstanceError):
            first.hits = 2
        next_item, = self.tracker.update([box(16.25, 16.5)], 1.25)
        self.assertEqual(next_item.track_id, first.track_id)
        self.assertEqual((next_item.hits, next_item.vx, next_item.vy), (2, 24, -16))
        actual = box(19.75, 15.25, .71)
        last, = self.tracker.update([actual], 1.5)
        self.assertEqual(last.box, actual[:4])
        self.assertEqual(last.center, (29.75, 25.25))
        self.assertEqual((last.hits, last.confidence), (3, .71))

    def test_thresholds_and_weak_detection_cannot_create_track(self):
        self.assertEqual(self.tracker.update([box(score=.39)], 0), [])
        first, = self.tracker.update([box(score=.40)], .1)
        weak, = self.tracker.update([box(1, score=.20), box(200, score=.39)], .2)
        self.assertEqual((weak.track_id, weak.hits, weak.confidence), (first.track_id, 2, .20))
        self.assertEqual(self.tracker.update([box(2, score=.199)], .3), [])

    def test_high_score_has_priority_even_if_weak_box_is_closer(self):
        first, = self.tracker.update([box()], 0)
        current, = self.tracker.update([box(score=.31), box(4, score=.41)], .1)
        self.assertEqual((current.track_id, current.center), (first.track_id, (14, 10)))

    def test_prediction_keeps_ids_when_targets_cross(self):
        right, left = self.tracker.update([box(0), box(30)], 0)
        self.tracker.update([box(20), box(10)], .1)
        # 交叉后两只怪正好落在对方上帧的位置，按上次中心匹配会串号。
        now_left, now_right = self.tracker.update([box(10), box(20)], .2)
        self.assertEqual([now_left.track_id, now_right.track_id], [left.track_id, right.track_id])
        self.assertEqual((now_left.hits, now_right.hits), (3, 3))
        self.assertLess(now_left.vx, 0)
        self.assertGreater(now_right.vx, 0)

    def test_one_to_one_and_classes(self):
        first, = self.tracker.update([box()], 0)
        other, nearest, extra = self.tracker.update([box(cls=1), box(1), box(4)], .1)
        self.assertEqual(nearest.track_id, first.track_id)
        self.assertEqual((other.cls, other.hits, extra.hits), (1, 1, 1))
        self.assertEqual(len({other.track_id, nearest.track_id, extra.track_id}), 3)

    def test_no_prediction_returned_during_gap_and_expiry_uses_last_observation(self):
        first, = self.tracker.update([box()], 0)
        self.tracker.update([box(2)], .1)
        self.assertEqual(self.tracker.update([], .2), [])
        recovered, = self.tracker.update([box(6)], .3)
        self.assertEqual((recovered.track_id, recovered.hits), (first.track_id, 1))
        self.assertEqual(self.tracker.update([], .55), [])
        self.assertEqual(self.tracker.update([], .80), [])
        expired, = self.tracker.update([box(6)], .95)
        self.assertNotEqual(expired.track_id, first.track_id)
        self.assertEqual(expired.hits, 1)

    def test_rejects_far_and_differently_sized_boxes(self):
        for candidate in (box(20), box(200), box(-25, -25, size=70)):
            with self.subTest(candidate=candidate):
                self.tracker.reset()
                first, = self.tracker.update([box()], 0)
                current, = self.tracker.update([candidate], .1)
                self.assertNotEqual(current.track_id, first.track_id)
                self.assertEqual(current.hits, 1)

    def test_reset_and_clock_restart_cannot_reuse_old_id(self):
        first, = self.tracker.update([box()], 3)
        duplicate, = self.tracker.update([box()], 3)
        self.assertEqual((duplicate.track_id, duplicate.hits), (first.track_id, 1))
        self.tracker.reset()
        after_reset, = self.tracker.update([box()], 4)
        after_rewind, = self.tracker.update([box()], 2)
        self.assertEqual(len({first.track_id, after_reset.track_id, after_rewind.track_id}), 3)
        self.assertEqual((after_reset.hits, after_rewind.hits), (1, 1))

    def test_invalid_rows_are_ignored(self):
        bad = [(), None, box(size=0), box(size=-1), box(float("inf")), box(score=float("nan")),
               box(score=2), box(cls=1.5), box(cls=-1), box(cls=float("nan"))]
        self.assertEqual(self.tracker.update(bad, 0), [])
        with self.assertRaises(ValueError):
            self.tracker.update([], float("nan"))
        with self.assertRaises(ValueError):
            Tracker(high=.3, low=.4)


if __name__ == "__main__":
    unittest.main()
