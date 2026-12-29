"""从小地图标记估计相对方位。标记只用于转动镜头，不提供攻击坐标。"""

from dataclasses import dataclass
from math import atan2, degrees, dist, hypot

from engagement import inward_target
from heading import heading
from minimap import read_dots


def angle_between(source, target):
    """屏幕纵轴向下，顺时针为正，跨过正东时仍取最短转角。"""
    x, y = source
    u, v = target
    return degrees(atan2(x * v - y * u, x * u + y * v))


@dataclass(frozen=True)
class Bearing:
    delta: tuple[int, int]
    forward: tuple[float, float]
    angle: float
    confirmed: bool

    @property
    def distance(self):
        return hypot(*self.delta)

    def label(self):
        x, y = self.delta
        ew = ("东" if x > 0 else "西") + str(abs(x)) if x else ""
        ns = ("南" if y > 0 else "北") + str(abs(y)) if y else ""
        return f"小地图 {ew}{ns} · 约 {self.distance:.0f} 像素"


class MapGuide:
    """先确认相邻两帧的同一处标记，再按实测转速分段转向。"""

    def __init__(self):
        # 实测按右键时箭头逆时针转动，按左键时顺时针转动。
        self.speed = 270.0
        self.reset()

    def reset(self):
        self.latest = None
        self.updated = None
        self.turns = 0
        self.previous_turn = None
        self.wait_since = None

    def observe(self, image, scale, now, patrol=None):
        previous = self.latest
        age = now - self.updated if self.updated is not None else 0
        self.latest = None
        self.updated = now
        if self.turns >= 2:
            return None

        # 即使整块地图只有一条直路，仍然可以用圆框读取方向，但不能据此放开走动。
        fresh = patrol and patrol.measured_at == now and patrol.current is not None
        dots = patrol.current.dots if fresh else read_dots(image, scale)
        position = patrol.position if patrol else None
        limit = patrol.radius if patrol else 24
        candidates = []
        for x, y in dots:
            if patrol and not getattr(patrol, "limited", True):
                if hypot(x, y) >= 3:
                    candidates.append((x, y))
                continue
            if not 3 <= hypot(x, y) <= 2 * limit:
                continue
            cx, cy = position if position is not None else (0, 0)
            destination = (cx + x, cy + y)
            if position is not None and hypot(*position) >= limit * .75:
                if not inward_target(position, destination, limit):
                    continue
            if hypot(*destination) <= limit:
                candidates.append((x, y))
        if not candidates:
            return None
        forward = heading(image, scale)
        if forward is None:
            return None
        target = min(candidates, key=lambda p: hypot(*p))
        same = (previous is not None and 0 < age <= 0.6 and dist(previous.delta, target) <= 2.5
                and abs(angle_between(previous.forward, forward)) <= 12)
        self.latest = Bearing(target, forward, angle_between(forward, target), same)
        return self.latest

    def plan(self, mark):
        """单次转角有限，转动后必须用新画面重新选择目标。"""
        direction = -1 if mark.angle > 0 else 1
        seconds = min(0.33, max(0.07, abs(mark.angle) / self.speed))
        self.previous_turn = (mark.forward, direction, seconds)
        self.turns += 1
        self.latest = None
        return direction, seconds

    def feedback(self, image, scale):
        """箭头的变化可独立证明小幅转向，不能确认时交给原有场景校验。"""
        if self.previous_turn is None:
            return False
        before, direction, seconds = self.previous_turn
        self.previous_turn = None
        after = heading(image, scale)
        if after is None:
            return False
        rotation = -direction * angle_between(before, after)
        speed = rotation / seconds
        if rotation < 9 or not 110 <= speed <= 460:
            return False
        self.speed = min(360, max(180, 0.6 * self.speed + 0.4 * speed))
        return True
