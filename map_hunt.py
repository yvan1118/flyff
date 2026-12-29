"""画面没有可攻击目标时，按小地图上的怪群分段接近。橙点只提供方向。"""

from dataclasses import replace
from math import dist, hypot

from engagement import ground_in_range
from heading import heading
from map_guide import Bearing, angle_between
from navigation import Decision
from patrol_ground import ground_point


def choose_pack(dots, position, previous=None):
    """用相邻标记数量选密集区。数量相近时优先原来的区域和较短路线。"""
    best = None
    score = -float("inf")
    for center in dots:
        group = [p for p in dots if dist(center, p) <= 20]
        if len(group) < 2:
            continue
        dx, dy = (round(sum(axis) / len(group)) for axis in zip(*group))
        distance = hypot(dx, dy)
        if distance < 5:
            continue
        goal = position[0] + dx, position[1] + dy
        keep = previous is not None and dist(goal, previous) <= 11
        value = len(group) - distance / 20 + (1.5 if keep else 0)
        if value > score:
            best, score = ((dx, dy), len(group)), value
    return best


class MapHunt:
    """只在空视野中运行。每转一次重新读箭头，每走一步检查沿目标方向的实际位移。"""

    def __init__(self):
        self.previous = ()
        self.seen = None
        self.destination = None
        self.departure = None
        self.ready_at = 0
        self.turns = 0
        self.detour = 0
        self.failures = 0
        self.avoid = []
        self.report = None

    def _pause(self, now, reason):
        if self.destination is not None:
            self.avoid.append((now + 15, self.destination))
        self.destination = self.departure = None
        self.detour = self.turns = self.failures = 0
        self.ready_at = now + 2
        return Decision("怪群寻路，" + reason + "，暂避该区域")

    def _feedback(self, position, now):
        if self.departure is None:
            return None
        origin, axis = self.departure
        self.departure = None
        if position is None:
            return self._pause(now, "短步后定位中断")
        dx, dy = position[0] - origin[0], position[1] - origin[1]
        progress = dx * axis[0] + dy * axis[1]
        self.report = f"怪群短步反馈，地图位移 ({dx}, {dy})，沿前方 {progress:.1f} 像素"
        if progress < -.5 or hypot(dx, dy) > 7:
            return self._pause(now, "短步方向或距离异常")
        if progress < .5:
            self.failures += 1
            if self.failures >= 2:
                return self._pause(now, "连续两步未前进")
            self.detour = 36
        else:
            self.turns = self.detour = self.failures = 0
        return None

    def plan(self, image, hud, now, area, search, danger):
        if now < self.ready_at:
            return Decision("怪群寻路，等待短步或路线复核")
        feedback = self._feedback(area.position, now)
        if feedback:
            return feedback
        if area.position is None or area.current is None or area.measured_at != now:
            self.previous = ()
            if self.destination is not None:
                return Decision("怪群寻路，等待小地图定位")
            return None
        if area.near_edge or area.blocked_at is not None:
            self.previous = ()
            return None
        self.avoid = [(end, p) for end, p in self.avoid if now < end]
        x, y = area.position
        dots = []
        for dx, dy in area.current.dots:
            world = (x + dx, y + dy)
            if area.limited and hypot(*world) > area.radius:
                continue
            if any(dist(world, p) <= 16 for _, p in self.avoid):
                continue
            if danger.known and not danger.permits(world):
                continue
            dots.append((dx, dy))

        # 先匹配两张新画面中的同一批点，再计算密度。不能凭一帧或过期方向迈步。
        fresh = self.seen is not None and 0 < now - self.seen <= .65
        stable = [p for p in dots if fresh and any(dist(p, old) <= 3 for old in self.previous)]
        self.previous, self.seen = dots, now
        pack = choose_pack(stable, area.position, self.destination)
        if not pack:
            if choose_pack(dots, area.position) and not fresh:
                return Decision("怪群寻路，复核小地图标记")
            if self.avoid:
                return Decision("怪群寻路，等待其他安全方向")
            self.destination = None
            return None
        if now < max(search.next_turn, area.next_step, danger.start_after):
            return Decision("怪群寻路，等待画面稳定")
        forward = heading(image, hud.scale)
        if forward is None or not .99 <= hypot(*forward) <= 1.01:
            return Decision("怪群寻路，无法确认朝向")
        delta, count = pack
        self.destination = (x + delta[0], y + delta[1])
        if not danger.can_start(self.destination, now):
            return self._pause(now, "巨型怪靠近路线")
        angle = angle_between(forward, delta)
        mark = Bearing(delta, forward, angle, True)
        label = f"怪群寻路，{count} 个标记，{mark.label()}"
        # 转向后先看新画面，绕行也只能沿靠近目标的一侧短走，禁止直接点地图或地面。
        turn = (angle + self.detour + 180) % 360 - 180
        if abs(turn) > 18:
            if self.turns >= 4:
                return self._pause(now, "转向后仍未找到通路")
            self.turns += 1
            self.previous = ()
            self.seen = None
            action = search.turn_to(image, hud, now, replace(mark, angle=turn))
            mode = "绕行" if self.detour else "对准"
            return replace(action, message=f"{label}，{mode}转向 {turn:.0f} 度")
        point = ground_point(image, hud.scale, (0, -1), 195, guided=True)
        if point is None:
            if self.detour < 0:
                return self._pause(now, "正前及两侧地面均未通过")
            self.detour = -36 if self.detour else 36
            return Decision("怪群寻路，直行地面未通过，复核侧方路线")
        if area.limited and not ground_in_range(point, image.shape, hud.scale, forward, area.position, area.radius):
            return self._pause(now, "短步可能超过半径")
        if not danger.ground_allowed(point, image, hud.scale):
            return self._pause(now, "落点靠近巨型怪")
        self.departure = area.position, forward
        self.ready_at = now + .72
        self.previous = ()
        self.seen = None
        search.after_stride()
        search.turns = 0
        return Decision(label + "，向前短走", stride="W")
