"""利用场景变化验证镜头和接近目标的动作，不保存不同视角下的怪物坐标。"""

from dataclasses import dataclass
from math import dist

from scene_motion import compare, snapshot, stationary
from targets import ground_distance


@dataclass(frozen=True)
class Decision:
    message: str
    point: tuple[int, int] | None = None
    key: str | None = None
    stop: bool = False
    camera: int = 0
    drag: tuple[int, int, int] | None = None
    jump: bool = False
    clicks: int = 1
    attack: bool = False
    camera_seconds: float = 0.21
    cancel_target: bool = False
    stride: str | None = None

    @property
    def has_input(self):
        return bool(self.point or self.key or self.camera or self.drag or self.jump or self.cancel_target or self.stride)


class Search:
    """先找近处，只有远怪时短暂左右探看，完全无怪时分步环视。"""

    def __init__(self, side=1, guide=None):
        self.side = side
        self.guide = guide
        if guide:
            guide.reset()
        self.empty_since = None
        self.next_turn = 0
        self.turns = 0
        self.empty_views = 0
        self.pending = None
        self.check_at = 0
        self.attempts = 0
        self.probe = []
        self.checked_far = False
        self.last_miss = 0
        self.settled_at = None
        self.guided_scan = False

    def after_stride(self):
        """短步结束旧视角，保留本轮引导方向和次数，避免每走一步又转回去。"""
        self.empty_since = None
        self.empty_views = 0
        self.checked_far = False
        self.probe.clear()
        if self.guide:
            self.guide.latest = self.guide.wait_since = None
        if not self.guided_scan:
            self.side *= -1

    def turn_to(self, image, hud, now, mark):
        """怪群方向由本帧重新计算，复用原有的转速校准和转向后画面核验。"""
        return self._turn(image, hud, now, self.side, empty=True, mark=mark)

    def _turn(self, image, hud, now, direction, drag=False, empty=False, mark=None):
        seconds = .055 if drag else Decision.camera_seconds
        if mark:
            direction, seconds = self.guide.plan(mark)
            if empty:
                self.side = direction
                self.guided_scan = True
        self.pending = (direction, snapshot(image), empty)
        # 从按键松开算起给镜头留出一帧更新，再核对转动是否生效。
        self.check_at = now + seconds + .16
        self.next_turn = now + seconds + (.46 if mark else .35)
        name = "左" if direction < 0 else "右"
        if mark:
            return Decision(f"{mark.label()} · 按{name}键转向", camera=direction, camera_seconds=seconds)
        if drag:
            h, w = image.shape[:2]
            ox, oy = hud.origin
            dx = min(w // 5, round(225 * hud.scale), 420) * direction
            start = (ox + (w - dx) // 2, oy + int(h * 0.41), dx)
            return Decision(f"尝试向{name}拖动镜头", drag=start)
        return Decision(f"向{name}转动镜头找怪", camera=direction)

    def settle(self, image, hud, now):
        if self.pending is None:
            return None
        if now < self.check_at:
            return Decision("等待镜头稳定")
        direction, previous, empty = self.pending
        self.pending = None
        turned = self.guide and self.guide.feedback(image, hud.scale)
        if turned or compare(previous, snapshot(image)) >= 0.60:
            self.attempts = 0
            if empty:
                self.empty_views += 1
            return None
        self.attempts += 1
        if self.attempts == 1:
            return self._turn(image, hud, now, direction, drag=True, empty=empty)
        # 两种方式都不能确认转向时，仍可攻击当前视野中的目标。
        self.attempts = 0
        self.empty_views = 0
        self.probe.clear()
        self.checked_far = True
        self.next_turn = now + 6
        return Decision("未确认转向，稍后再试")

    def search(self, image, hud, points, now, misses, area=None, *, verified=False):
        following = self.settled_at is not None and now - self.settled_at < 4
        visible = None
        if points:
            self.empty_views = 0
            self.empty_since = None
            if misses >= 2 and self.last_miss != misses and now >= self.next_turn:
                self.last_miss = misses
                self.probe.clear()
                return self._turn(image, hud, now, self.side)
            visible = ground_distance(points[0], image.shape, hud.scale) / hud.scale
            # 当前视角已通过模型和实体双重核对时，先尝试可见目标。
            # 地图只能提供方位，不能证明另一侧有更近且可攻击的普通怪。
            if verified or following or visible <= 355 or (self.checked_far and not self.probe):
                self.probe.clear()
                return None
        mark = None
        if self.guide and not self.probe:
            mark = self.guide.observe(image, hud.scale, now, area)
            if mark and visible is not None:
                # 实测约 70 个基准画面像素对应 1 个小地图像素。相差不大时保留可见目标。
                if visible / 70 <= mark.distance + 3 or abs(mark.angle) <= 22:
                    self.checked_far = True
                    return None
                if self.guide.wait_since is None:
                    self.guide.wait_since = now
                if mark.confirmed and now >= self.next_turn:
                    self.checked_far = True
                    return self._turn(image, hud, now, self.side, mark=mark)
                if now - self.guide.wait_since < 0.45:
                    return Decision("确认小地图上更近的标记")
                self.checked_far = True
                return None
        if points:
            if not self.checked_far and self.turns == 0:
                # 第一侧、回正、另一侧、回正。任何一次出现近怪都提前结束。
                self.probe = [self.side, -self.side, -self.side, self.side]
                self.checked_far = True
        if self.probe:
            if now < self.next_turn:
                return Decision("查看附近是否有更近的怪物")
            return self._turn(image, hud, now, self.probe.pop(0))
        if points:
            return None
        if self.empty_since is None:
            self.empty_since = now
        if now - self.empty_since < (.25 if following else .85) or now < self.next_turn:
            return Decision("正在观察附近怪物")
        if self.turns >= 12:
            self.turns = 0
            self.guided_scan = False
            if self.guide:
                self.guide.reset()
            self.side *= -1
            self.next_turn = now + 2.5
            return Decision("本轮未找到目标，稍后反向搜索")
        self.turns += 1
        if mark and mark.confirmed and abs(mark.angle) > 22:
            return self._turn(image, hud, now, self.side, empty=True, mark=mark)
        return self._turn(image, hud, now, self.side, empty=True)


class Approach:
    """仅对助手刚刚选中、未造成伤害的目标尝试脱困。"""

    def __init__(self, target, side):
        self.target = target
        self.side = side
        self.previous = None
        self.position = None
        self.observe_at = 0
        self.still = 0
        self.still_since = None
        self.jumped = False

    def check(self, image, hud, now, elapsed, position=None):
        if now < self.observe_at:
            return None
        current = snapshot(image)
        if self.previous is not None:
            moved = position != self.position
            self.still = self.still + 1 if not moved and stationary(self.previous, current) else 0
        self.previous = current
        if not self.still:
            self.position = position
            self.still_since = now
        self.observe_at = now + 0.48
        # 首击有走近、抬手和伤害结算延迟。只在连续静止足够久且远离目标时尝试一次。
        if self.still < 2 or (not self.jumped and (
                elapsed < 3.25 or self.still < 4 or now - self.still_since < 2.4)):
            return None
        if not self.jumped:
            self.jumped = True
            self.previous = None
            self.still = 0
            self.observe_at = now + 1.35
            return Decision(f"追怪受阻，空格跳跃，锁定 {elapsed:.2f} 秒，连续静止 {now-self.still_since:.2f} 秒", jump=True)
        return Decision("跳跃后仍受阻，取消追击并暂避目标", cancel_target=True)
