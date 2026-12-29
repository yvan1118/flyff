"""在一次启动时记住小地图地形，只有确认转向无怪后才尝试短距离走动。"""

from math import dist, hypot

import numpy as np

from engagement import ground_in_range
from heading import heading
from minimap import Map, fragment_offset, restricted_offset as offset, take_map
from navigation import Decision
from patrol_ground import ground_point
from scene_motion import snapshot, stationary


def screen_direction(delta, forward):
    """小地图向右、向下为正。把目标方向投影到当前镜头，再补偿俯视缩短。"""
    x, y = delta
    hx, hy = forward
    right = -hy * x + hx * y
    down = -(hx * x + hy * y) * 0.70
    length = hypot(right, down)
    return right / length, down / length


class Patrol:
    """起点固定。每一步使用当前帧定位，绝不累计点击次数推算角色位置。"""

    def __init__(self, radius, *, limited=True):
        self.radius = radius
        self.limited = limited
        self.local_position = (0, 0)
        self._verified_still = False
        self.started = False
        self.anchor = None
        self.initial_map = None
        self.references = []
        self.current = None
        self.position = None
        self.measured_at = None
        self.departure = None
        self.attempts = 0
        self.blocked_at = None
        self.steps = 0
        self.last_direction = -1
        self.next_step = 0
        self.arrive_at = 0
        self.start_view = None
        self.jumped = False

    @property
    def distance(self):
        return hypot(*self.position) if self.position is not None else None

    @property
    def near_edge(self):
        """临近边界时停止巡逻短步，给移动中的角色留出余量。"""
        distance = self.distance
        return self.limited and distance is not None and distance >= min(self.radius * 0.60, self.radius - 4)

    def status(self):
        if not self.limited:
            return "不限起点"
        if self.started and self.anchor is None:
            return "起点不清，暂停攻击"
        if self.position is None:
            return "等待小地图定位"
        if self.blocked_at is not None:
            return "走动受阻，仅转向"
        return f"距起点约 {self.distance:.1f} / {self.radius}"

    def suspend(self):
        # 恢复捕获时可重新定位，不能把暂停后的位置设为新起点。
        self.departure = None
        self.position = None
        self.measured_at = None
        self._verified_still = False

    def prepare(self, image, scale, now):
        """启动前用两帧确认起点。首次读图失败可重试，已有参考地形时不追随角色。"""
        if not self.limited:
            self.observe(image, scale, now, force=True)
            return True
        if self.started:
            return self.anchor is not None
        current = take_map(image, scale)
        if self.initial_map is None:
            if current is not None and offset(current, current) == (0, 0):
                self.initial_map = current
            return False
        if offset(self.initial_map, current) != (0, 0):
            return False
        self.anchor, self.current = self.initial_map, current
        self.initial_map = None
        self.position = (0, 0)
        self.measured_at = now
        self.started = True
        return True

    def _locate(self):
        """优先直接匹配起点。地形被遮挡时，用已对齐起点的独立参考图复核。"""
        direct = offset(self.anchor, self.current)
        if direct is not None:
            # 只有与原始起点直接匹配的实拍地形才能作为参考。间接定位不回写，
            # 以免长期巡怪时累积偏移。最多保存四处，每处只留最近一张小地图。
            if (self.current is not None and 1 <= hypot(*direct) < self.radius
                    and all(p == direct or dist(p, direct) >= 2 for p, _ in self.references)):
                self.references = [(p, sample) for p, sample in self.references if p != direct][-3:]
                self.references.append((direct, self.current))
            return direct
        if self.current is None or not self.references:
            return None
        estimates = []
        for (x, y), sample in reversed(self.references):
            delta = offset(sample, self.current)
            if delta is None:
                delta = fragment_offset(sample, self.current)
            if delta is not None:
                estimates.append((x + delta[0], y + delta[1]))
        if not estimates:
            return None
        # 起点片段只作佐证，不参与计票。有效参考中须有过半指向该位置，平票拒绝。
        partial = fragment_offset(self.anchor, self.current)
        if partial is not None:
            return partial if estimates.count(partial) * 2 > len(estimates) else None
        # 起点片段也无法辨认时，仍须至少两份独立结果，且不允许存在冲突。
        return estimates[0] if len(estimates) >= 2 and len(set(estimates)) == 1 else None

    def _local_shift(self, previous):
        """只复用已由两张相同小地图确认过的零位移，仍使用本帧的怪物点。"""
        current = self.current
        if previous is None or current is None:
            self._verified_still = False
            return (0, 0) if current is not None else None
        # 地形、标记或遮挡有任何变化都重新匹配，不保留额外的截图引用。
        same = (isinstance(previous, Map) and isinstance(current, Map)
                and previous.crop is not None and current.crop is not None
                and np.array_equal(previous.crop, current.crop))
        if same and self._verified_still:
            return (0, 0)
        shift = offset(previous, current)
        self._verified_still = same and shift == (0, 0)
        return shift

    def observe(self, image, scale, now, force=False):
        if self.measured_at == now or (self.limited and self.started and self.anchor is None):
            return
        if not force and self.measured_at is not None and now - self.measured_at < 0.25:
            return
        self.measured_at = now
        previous, self.current = self.current, take_map(image, scale)
        if not self.limited:
            # 只用相邻小地图的相对移动判断受阻和巨怪位置，不保留启动地形。
            # 两帧无法对齐时，暂停依赖位置的动作，不取消正在攻击的普通怪。
            self.started = True
            self.position = None
            shift = self._local_shift(previous)
            if shift is not None:
                x, y = self.local_position
                self.local_position = self.position = (x + shift[0], y + shift[1])
        elif not self.started:
            self.started = True
            if offset(self.current, self.current) == (0, 0):
                self.anchor = self.current
                self.position = (0, 0)
            return
        else:
            self.position = self._locate()
        if self.position is None:
            return
        if self.blocked_at is not None and dist(self.position, self.blocked_at) >= 2:
            self.blocked_at = None
            self.attempts = 0

    def _directions(self, forward):
        """只尝试镜头正前或正后，橙点不能指定鼠标落点。"""
        first = -1
        if self.attempts:
            # 上次没有走动时，优先检查另一个方向。
            first = -self.last_direction
        else:
            x, y = self.position
            candidates = [p for p in self.current.dots if hypot(*p) > 0
                          and (not self.limited or hypot(x + p[0], y + p[1]) <= self.radius)]
            if candidates:
                _, down = screen_direction(min(candidates, key=lambda p: hypot(*p)), forward)
                if down >= .5:
                    first = 1
        yield (0, first)
        yield (0, -first)

    def start_step(self, image, hud, now, permit=None):
        if now < self.next_step or self.departure is not None:
            return None
        self.observe(image, hud.scale, now, force=True)
        if self.position is None or self.current is None or self.near_edge or self.blocked_at is not None:
            return None
        forward = heading(image, hud.scale)
        if forward is None or not .99 <= hypot(*forward) <= 1.01:
            return None
        cx, cy = image.shape[1] // 2, image.shape[0] // 2 + round(68 * hud.scale)
        for direction in self._directions(forward):
            # 地形检查会主动绕开障碍或缩短路线。按键无法沿斜线绕行，故只接受直线全程。
            # 基准 195 像素经纵向透视压缩后约为 136 像素，刚好越过角色遮挡区。
            point = ground_point(image, hud.scale, direction, 195)
            if point is None:
                continue
            down = direction[1]
            reach = down * (point[1] - cy) / hud.scale
            if abs(point[0] - cx) > hud.scale or not 128 <= reach <= 138:
                continue
            if self.limited and not ground_in_range(point, image.shape, hud.scale, forward, self.position, self.radius):
                continue
            if permit is not None and not permit(point):
                continue
            self.steps += 1
            self.last_direction = down
            self.departure = self.position
            self.start_view = snapshot(image)
            self.jumped = False
            self.arrive_at = now + 1.35
            self.next_step = now + 4
            if down < 0:
                return Decision("转向未见怪物，向前短走一步", stride="W")
            return Decision("转向未见怪物，向后短走一步", stride="S")
        return None

    def moving(self, image, hud, now, allow_jump=False):
        """只在没有目标时等待落脚。两次没移动时暂停走动，直到位置改变。"""
        if now < self.arrive_at:
            return Decision("走动中，观察附近怪物")
        self.observe(image, hud.scale, now, force=True)
        if self.position is None:
            self.departure = None
            return Decision("小地图定位不稳，暂停走动")
        stalled = self.position == self.departure
        if (allow_jump and not self.jumped and stalled and not self.near_edge
                and self.start_view is not None
                and (self.attempts or stationary(self.start_view, snapshot(image)))):
            self.jumped = True
            self.arrive_at = now + 1.15
            return Decision("走动受阻，空格跳跃", jump=True)
        self.departure = None
        self.attempts = self.attempts + 1 if stalled else 0
        if self.attempts >= 2:
            self.blocked_at = self.position
            return Decision("未能按预期走动，恢复原地转向")
        return None
