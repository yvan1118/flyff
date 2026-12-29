"""在游戏像素坐标中关联连续检测结果。预测框只参与匹配，绝不作为本帧观测返回。"""

from dataclasses import dataclass, replace
from math import hypot, isfinite


@dataclass(frozen=True)
class Track:
    track_id: int
    box: tuple[float, float, float, float]
    confidence: float
    cls: int
    hits: int
    vx: float
    vy: float

    @property
    def center(self) -> tuple[float, float]:
        x1, y1, x2, y2 = self.box
        return (x1 + x2) * .5, (y1 + y2) * .5


def _observation(row, low):
    """丢弃异常输出，保留检测器给出的原始浮点框，不取整、不外推。"""
    try:
        x1, y1, x2, y2, score, category = map(float, row)
    except (TypeError, ValueError, OverflowError):
        return None
    box = (x1, y1, x2, y2)
    if (not low <= score <= 1 or not all(map(isfinite, box)) or x2 <= x1 or y2 <= y1
            or not category.is_integer() or category < 0):
        return None
    return Track(0, box, score, int(category), 1, 0.0, 0.0)


def _cost(old: Track, current: Track, elapsed: float, weak: bool):
    """按框宽高归一化中心偏差，同时约束尺寸变化、重叠和最大预测距离。"""
    if old.cls != current.cls:
        return None
    left, top, right, bottom = old.box
    x1, y1, x2, y2 = current.box
    w, h = right - left, bottom - top
    nw, nh = x2 - x1, y2 - y1
    if not (.5 <= nw / w <= 2 and .5 <= nh / h <= 2 and .4 <= nw * nh / (w * h) <= 2.5):
        return None

    # 短时匀速预测。限制位移，防止两帧时间过近造成速度尖峰，误认远处的另一只怪。
    dt = min(elapsed, .25)
    dx, dy = old.vx * dt, old.vy * dt
    factor = max(1.0, hypot(dx / w, dy / h) / 1.5)
    dx, dy = dx / factor, dy / factor
    cx, cy = old.center
    nx, ny = current.center
    distance = hypot((cx + dx - nx) / ((w + nw) * .5), (cy + dy - ny) / ((h + nh) * .5))
    if distance > (.58 if weak else .85):
        return None
    iw = max(0.0, min(right + dx, x2) - max(left + dx, x1))
    ih = max(0.0, min(bottom + dy, y2) - max(top + dy, y1))
    overlap = iw * ih / (w * h + nw * nh - iw * ih)
    if overlap < (.22 if weak else .10):
        return None
    # 相似度接近时优先延续上一帧仍可见的目标。
    return 1 - overlap + .5 * distance + (.15 if old.hits == 0 else 0)


def _continue(old: Track, current: Track, elapsed: float) -> Track:
    if elapsed <= 0:
        return replace(current, track_id=old.track_id, hits=max(1, old.hits), vx=old.vx, vy=old.vy)
    cx, cy = old.center
    nx, ny = current.center
    vx, vy = (nx - cx) / elapsed, (ny - cy) / elapsed
    if old.hits >= 2:
        # 对已稳定的连续观测抑制检测框的小幅抖动，速度单位为像素每秒。
        vx, vy = .7 * vx + .3 * old.vx, .7 * vy + .3 * old.vy
    return replace(current, track_id=old.track_id, hits=old.hits + 1, vx=vx, vy=vy)


class Tracker:
    """高分框优先关联，低分框仅可延续旧轨迹。时间使用单调时钟，单位为秒。"""

    def __init__(self, high=.40, low=.20, max_age=.60):
        if not 0 <= low <= high <= 1 or not isfinite(max_age) or max_age <= 0:
            raise ValueError("置信度阈值须满足 0 ≤ 低分 ≤ 高分 ≤ 1，保留时间须为正数")
        self.high, self.low, self.max_age = high, low, max_age
        self._next_id = 1
        self.reset()

    def reset(self):
        """清空历史，保留递增编号，防止切换场景后误用旧目标的编号。"""
        self._tracks: dict[int, tuple[Track, float]] = {}
        self._last_time = None

    def update(self, detections, now: float) -> list[Track]:
        """输入每项为左、上、右、下、置信度、类别。输出沿用本帧输入顺序。"""
        if not isfinite(now):
            raise ValueError("检测时间必须是有限数值")
        if self._last_time is not None and now < self._last_time:
            self.reset()
        self._last_time = now
        observations = [item for row in detections if (item := _observation(row, self.low)) is not None]
        available = {key: (item, seen) for key, (item, seen) in self._tracks.items()
                     if now - seen <= self.max_age}
        matched = {}
        for weak in (False, True):
            # 每轮只匹配剩余轨迹，同一个框和同一个编号都只能使用一次。
            edges = []
            for index, item in enumerate(observations):
                if (item.confidence < self.high) != weak:
                    continue
                for key, (old, seen) in available.items():
                    cost = _cost(old, item, now - seen, weak)
                    if cost is not None:
                        edges.append((cost, -item.confidence, key, index))
            for _, _, key, index in sorted(edges):
                if key in available and index not in matched:
                    old, seen = available.pop(key)
                    matched[index] = _continue(old, observations[index], now - seen)

        # 漏检时只保留上次实测框与时间，连续命中清零，不向调用方返回任何预测位置。
        self._tracks = {key: (replace(item, hits=0), seen) for key, (item, seen) in available.items()}
        visible = []
        for index, item in enumerate(observations):
            track = matched.get(index)
            if track is None:
                if item.confidence < self.high:
                    continue
                track = replace(item, track_id=self._next_id)
                self._next_id += 1
            self._tracks[track.track_id] = track, now
            visible.append(track)
        return visible
