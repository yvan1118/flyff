"""在固定起点的小地图坐标系里避开巨型怪，转镜头不清空危险位置。"""

from math import dist, hypot

from engagement import ground_in_range, ground_to_map
from giant_marker import clear_nearby_field, giant_markers
from giant_vision import find_giants
from heading import heading
from navigation import Decision
from patrol import screen_direction
from patrol_ground import ground_point


# 单位为基准小地图像素。进入与离开的距离分开，避免在同一位置反复开怪又逃跑。
ALERT = 7
CLEAR = 9
# 新追击比已经开始的追击多留一点余量，避免定位取整时反复锁定又取消。
START_CLEAR = CLEAR + 1.5


class Avoidance:
    def __init__(self):
        self.tracks = []
        self.position = self.forward = None
        self.fleeing = self.uncertain = False
        self.clear_frames = 0
        self.next_step = 0
        self.departure = None
        self.failures = 0
        self.lost_since = None
        self.blocked_since = None
        self.hold = None
        self.start_after = 0
        self.pending_at = None
        self.field_checks = []

    @property
    def active(self):
        return self.fleeing or self.uncertain

    @property
    def known(self):
        return self.uncertain or bool(self.tracks)

    @property
    def nearest(self):
        if self.position is None or self.uncertain:
            return None
        return min((dist(self.position, p) for p, _ in self.tracks), default=None)

    def outward_window(self, now, *, continuing=False):
        """撤离已离开警戒圈时，允许用一条向外的追击路线继续拉开距离。"""
        distance = self.nearest
        return (self.fleeing and distance is not None and distance > ALERT
                and now >= self.next_step and (continuing or (
                    distance < CLEAR and all(now - seen <= .55 for p, seen in self.tracks
                                             if dist(self.position, p) < CLEAR))))

    def reset_motion(self):
        """切换到安全目标或确认脱险时，丢弃上次撤离动作的反馈。"""
        self.departure = self.hold = self.blocked_since = None
        self.failures = 0

    def observe(self, image, scale, area, now, *, engaged=False):
        feet = find_giants(image, scale)
        pending, self.pending_at = self.pending_at, None
        self.position = area.position
        self.tracks = [(point, seen) for point, seen in self.tracks if now - seen <= 7]
        self.forward = heading(image, scale) if feet or self.tracks or self.fleeing else None
        # 危险记录过期不等于失去了角色定位。仍能看清野外小地图时，先暂停输入，
        # 连续复查同一窗口的多张新画面。单帧消失、暗屏、转向中和残留粉点不能解除。
        if (self.fleeing and not feet and not self.tracks and not engaged
                and self.position is not None and self.forward is not None and now >= self.next_step):
            self.uncertain = True
            self.clear_frames = 0
            clear = clear_nearby_field(image, scale)
            if clear:
                self.lost_since = None
                self.field_checks = [t for t in self.field_checks if 0 < now - t <= .65]
                self.field_checks.append(now)
                if len(self.field_checks) >= 3 and now - self.field_checks[0] >= .20:
                    self.fleeing = self.uncertain = False
                    self.field_checks.clear()
                    self.start_after = now + .35
                    self.reset_motion()
                return
            self.field_checks.clear()
            if clear is False:
                # 地图还在但有可疑标记或普通怪太少，原地等候，不能盲走或开怪。
                self.lost_since = None
            elif self.lost_since is None:
                self.lost_since = now
            return
        self.field_checks.clear()
        if self.position is None or self.forward is None:
            self.uncertain = bool(feet or self.tracks or self.fleeing or self.lost_since is not None)
            if self.uncertain and self.lost_since is None:
                self.lost_since = now
            if self.uncertain:
                self.start_after = now + 1
            self.clear_frames = 0
            return
        self.lost_since = None
        self.uncertain = False
        x, y = self.position
        markers = [(x + dx, y + dy) for dx, dy in giant_markers(image, scale)]
        # 已经锁定普通怪后，单帧特效不能留下七秒的虚假危险区域。若小地图没有
        # 佐证，等紧接的一帧复核。原有危险记录、定位中断与直接锁定巨怪不延迟。
        if (engaged and feet and not markers and not self.tracks and not self.fleeing
                and (pending is None or now - pending > .55)):
            self.pending_at = now
            return
        # 只用与目视位置相符的粉紫点修正投影，普通红色锁定点不参与。
        remaining = list(self.tracks)
        observed = []
        for foot in feet:
            delta = ground_to_map(foot, image.shape, scale, self.forward)
            if delta is None:
                self.uncertain = True
                continue
            world = (x + delta[0], y + delta[1])
            if markers and dist(world, markers[0]) <= 2.4:
                world = markers.pop()
            previous = min(remaining, key=lambda old: dist(world, old[0]), default=None)
            if previous and dist(world, previous[0]) < 3.5:
                remaining.remove(previous)
            observed.append((world, now))
        for old, seen in remaining:
            if markers and dist(old, markers[0]) < 2.5:
                old = markers.pop()
            observed.append((old, seen))
        self.tracks = observed
        nearest = min((dist(self.position, p) for p, _ in observed), default=0)
        if self.uncertain:
            self.start_after = now + 1
        if nearest <= ALERT:
            self.fleeing = True
        if self.fleeing:
            self.clear_frames = self.clear_frames + 1 if nearest >= CLEAR and now >= self.next_step else 0
            if self.clear_frames >= 2:
                self.fleeing = False
                self.start_after = now + 1
                self.reset_motion()

    def permits(self, destination, retreat=False):
        """沿整条线段检查，不允许穿过巨怪去追它身后的普通怪。"""
        return self._route_allowed(destination, retreat, starting=False)

    def can_start(self, destination, now):
        """只在准备新攻击时调用。连续两帧确认脱险后，再等一秒才允许重新选怪。"""
        return (now >= self.start_after and (not self.fleeing or self.outward_window(now))
                and self._route_allowed(destination, False, starting=True))

    def _route_allowed(self, destination, retreat, starting):
        if self.uncertain or (self.fleeing and not retreat and (self.nearest or 0) <= ALERT):
            return False
        if not self.tracks:
            return not retreat
        if self.position is None or destination is None:
            return False
        x, y = self.position
        dx, dy = destination[0] - x, destination[1] - y
        length2 = dx * dx + dy * dy
        clearance = START_CLEAR if starting else CLEAR
        for (gx, gy), _ in self.tracks:
            u, v = gx - x, gy - y
            distance = hypot(u, v)
            dot = u * dx + v * dy
            if starting and distance < clearance:
                # 人已处于预留带时，只能向明确远离巨怪的一侧选怪，不能擦边横跑。
                if distance <= ALERT or dot > -.4 * distance or hypot(u - dx, v - dy) < CLEAR:
                    return False
            elif distance < CLEAR:
                if dot > 0 or (retreat and hypot(u - dx, v - dy) < distance + .4):
                    return False
            else:
                along = max(0, min(1, dot / max(.001, length2)))
                if hypot(u - along * dx, v - along * dy) < clearance:
                    return False
        return True

    def ground_allowed(self, point, image, scale, retreat=False):
        if self.active and not retreat:
            return False
        if not self.known:
            return not self.active
        delta = ground_to_map(point, image.shape, scale, self.forward)
        if self.position is None or delta is None:
            return False
        return self.permits((self.position[0] + delta[0], self.position[1] + delta[1]), retreat)

    def _pause_motion(self, reason):
        """停止重复按键，保留逐帧选怪和生命监测。场景改变后才重新规划移动。"""
        self.reset_motion()
        self.hold = (self.position, self.forward, tuple(p for p, _ in self.tracks), reason)
        return Decision(reason + "，等待安全路线或普通怪")

    def retreat(self, image, hud, area, now):
        """每次仅转向或短按一次前后键，下一帧核对实际朝向和位置。"""
        from map_guide import Bearing, MapGuide, angle_between

        if self.uncertain or not self.tracks or self.position is None or self.forward is None:
            if self.lost_since is not None and now - self.lost_since >= 3:
                return Decision("无法确认周围安全，已停止追击", stop=True)
            return Decision("避险中，正在复核周围是否安全")
        if now < self.next_step:
            return Decision("避让巨型怪，等待画面更新")
        if self.clear_frames:
            return Decision("确认与巨型怪的安全距离")
        if self.hold:
            origin, axis, giants, reason = self.hold
            if (dist(origin, self.position) < 1.5 and abs(angle_between(axis, self.forward)) < 18
                    and len(giants) == len(self.tracks)
                    and all(any(dist(p, old) < 1.5 for old in giants) for p, _ in self.tracks)):
                return Decision(reason + "，等待安全路线或普通怪")
            self.reset_motion()
        if self.departure is not None:
            origin, axis, turn = self.departure
            if turn:
                # 原地转镜头不会改变坐标。箭头没按预期旋转时，不得按计划角度盲走。
                direction, seconds = turn
                if -direction * angle_between(axis, self.forward) < 9:
                    self.failures += 1
                    if self.failures >= 3:
                        return self._pause_motion("撤离转向未生效")
                    self.next_step = now + seconds + .35
                    return Decision("巨型怪避让，重新转向", camera=direction, camera_seconds=seconds)
            else:
                dx, dy = self.position[0] - origin[0], self.position[1] - origin[1]
                progress = dx * axis[0] + dy * axis[1]
                if progress < -.5:
                    return self._pause_motion("撤离方向异常")
                self.failures = self.failures + 1 if progress < .5 else 0
            self.departure = None
        if self.failures >= 3:
            return self._pause_motion("躲避巨型怪受阻")
        if self.blocked_since is not None and now - self.blocked_since >= 4:
            return self._pause_motion("范围内暂无撤离路线")
        nearest, _ = min(self.tracks, key=lambda item: dist(self.position, item[0]))
        dx, dy = self.position[0] - nearest[0], self.position[1] - nearest[1]
        if hypot(dx, dy) < .25:
            if self.blocked_since is None:
                self.blocked_since = now
            return Decision("巨型怪贴身，无法判断撤离方向")

        def safe(point):
            if getattr(area, "limited", True) and not ground_in_range(
                    point, image.shape, hud.scale, self.forward, self.position, area.radius):
                return False
            return self.ground_allowed(point, image, hud.scale, retreat=True)

        # 只用地面坐标检查沿途障碍和范围，不将它作为点击位置。前后键不能斜走，
        # 因此只接受位于屏幕中轴的直线路径，禁止把旁边空地当作正前或正后。
        fx, fy = self.forward
        along = fx * dx + fy * dy
        if abs(along) >= .57 * hypot(dx, dy):
            sign = 1 if along > 0 else -1
            cx = image.shape[1] // 2
            straight = ground_point(image, hud.scale, (0, -sign), 195, retreat=True,
                                    permit=lambda p: p[0] == cx and safe(p))
            if straight is not None:
                self.departure = (self.position, (sign * fx, sign * fy), None)
                self.blocked_since = None
                self.next_step = now + .65
                return Decision("避让巨型怪，短按前进" if sign > 0 else "避让巨型怪，短按后退",
                                stride="W" if sign > 0 else "S")

        if self.blocked_since is None:
            self.blocked_since = now
        self.next_step = now + .45
        away = screen_direction((dx, dy), self.forward)
        point = ground_point(image, hud.scale, away, 195, retreat=True, permit=safe)
        if point is None:
            return Decision("避让巨型怪，范围内暂无安全落脚点")
        # 选择前进或后退中需要旋转角度较小的一种。转完后从新画面重新检查路径。
        delta = ground_to_map(point, image.shape, hud.scale, self.forward)
        angle = angle_between(self.forward, delta)
        if abs(angle) > 90:
            angle += -180 if angle > 0 else 180
        direction, seconds = MapGuide().plan(Bearing(delta, self.forward, angle, True))
        self.departure = (self.position, self.forward, (direction, seconds))
        self.next_step = now + seconds + .35
        return Decision("避让巨型怪，先转镜头确认路线", camera=direction, camera_seconds=seconds)
