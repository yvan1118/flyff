"""根据连续的游戏画面决定何时选怪、补血或等待。"""

from dataclasses import dataclass
from math import dist, hypot, sqrt

from engagement import in_range, inward_target, screen_to_map
from food_key import food_key
from food_slot import combo_slot, empty_slot
from giant_avoidance import Avoidance
from heading import heading
from hud import Hud
from lock_marker import near_center
from map_guide import MapGuide
from map_hunt import MapHunt
from minimap import map_visible
from navigation import Approach, Decision, Search
from patrol import Patrol
from retaliation import Retaliation
from scene_motion import snapshot, stationary
from target_safety import dangerous_target, giant_name, ordinary_target
from targets import (find_targets, ground_distance, near_targets, recheck_preview, same_body_point,
                     target_health, tracked_aims, verified_aim)

_PRESELECT_WAIT = .65
_GIANT_UNLOCATED = "无法确认巨型怪位置，停止战斗"


@dataclass(frozen=True)
class Options:
    attack: bool = True
    heal: bool = True
    threshold: int = 70
    food_key: str = "1"
    warn_seconds: int = 60
    scan: bool = True
    dodge: bool = True
    patrol: bool = True
    radius: int = 8
    guided: bool = True
    limited: bool = True


@dataclass(frozen=True)
class Preview:
    """仅供后台悬停。正式攻击仍须从当前画面重新选怪。"""
    track_id: int
    label: tuple[int, int]
    aim: tuple[int, int]
    seen: float
    cls: int | None = None
    detected: float = 0.


class Battle:
    def __init__(self, options: Options):
        self.options = options
        self.next_food = 0.0
        self.food_attempts = 0
        self.heal_start = None
        self.side = 1
        self.next_dodge = 0
        # 禁用无怪走动或转镜头时，攻击仍然受同一个启动半径约束。
        self.area = Patrol(options.radius, limited=options.limited) if options.attack else None
        self.danger = Avoidance()
        self.patrol = self.area if options.scan and options.patrol else None
        self.guide = MapGuide() if options.attack and options.scan and options.guided else None
        self.owned = False
        self.startup = True
        self.damage_seen = False
        self.release_at = None
        self.release_clear = 0
        self.stop_on_release = None
        self.blocked = []
        self.aimed = None
        self.stalls = 0
        self.rest_until = 0
        self.reset_tracking()

    def reset_tracking(self):
        """窗口改变时丢弃坐标，但保留食物冷却时间。"""
        self.candidate = None
        self.candidate_aim = None
        self.candidate_at = None
        self.preview = None
        self.recovered = None
        self.track = None
        self.current_tracks = ()
        self.feedback = self.lit_label = None
        self.tracked = {}
        self.ignored_ids = {}
        self.retaliation = Retaliation()
        self.riposte = None
        self.failed_directions = []
        self.retry_at = 0.0
        self.target_hp = None
        self.visible_hp = None
        self.inner_fix_at = None
        self.unlocated_since = None
        self.last_progress = 0.0
        self.last_seen = 0.0
        self.missing_frames = 0
        self.finished_own_hit = False
        self.close_lock = False
        self.last_contact = None
        self.neighbors = frozenset()
        self.side_bodies = ()
        self.fallen = []
        self.deferred = []
        self.near_retry = {}
        self.pending_retry = {}
        self.alternate = False
        self.hover_failures = {}
        self.near_wait = None
        self.low_frames = 0
        self.misses = 0
        self.search = Search(self.side, self.guide)
        self.hunt = MapHunt()
        self.approach = None
        self.clicked = None
        self.click_view = None
        self.click_origin = None
        self.closest_radius = None
        self.last_radius = None
        self.radii = []
        if self.area:
            self.area.suspend()

    def _location(self, point, image, hud, forward):
        delta = screen_to_map(point, image.shape, hud.scale, forward)
        if delta is None or self.area.position is None:
            return None
        x, y = self.area.position
        return x + delta[0], y + delta[1]

    def _recently_blocked(self, point, image, hud, forward):
        # 悬停不稳定只暂避这一处怪名，不能把旁边一片活怪都按受阻处理。
        current = self.tracked.get(point)
        for _, label, rejected in self.deferred:
            if current and rejected is not None and current[1].track_id != rejected:
                if current[1].hits >= 3 and dist(point, label) > 12 * hud.scale:
                    continue
            if dist(point, label) <= 34 * hud.scale:
                return True
        if not self.blocked and not self.failed_directions and not self.fallen:
            return False
        location = self._location(point, image, hud, forward)
        for _, spot, label, origin, neighbors, view, sides in self.fallen:
            # 上一只倒地时，旁边已独立跟踪的活怪不能一起被屏蔽。
            if (current and current[1].track_id in neighbors and current[1].hits >= 3
                    and dist(current[0], (label[0], label[1] + 46 * hud.scale)) > 36 * hud.scale):
                continue
            if location is not None and spot is not None and dist(location, spot) <= 1.35:
                # 小地图会把并排的两只蝠压在一起。只在角色、朝向未变时，复核
                # 交战期间已独立出现的侧方实体。允许它向前走近，不能穿过倒地点。
                if (sides and view is not None and forward is not None and dist(view, forward) <= .06
                        and origin == self.area.position and abs(point[0] - label[0]) >= 48 * hud.scale):
                    aim = current[0] if current else verified_aim(image, point, hud.scale)
                    if (aim and abs(aim[0] - label[0]) >= 48 * hud.scale
                            and any(abs(aim[0] - x) <= 16 * hud.scale and abs(aim[1] - y) <= 96 * hud.scale
                                    for x, y in sides)):
                        continue
                return True
            if (dist(origin, self.area.position) < 1.5 and dist(point, label) < 64 * hud.scale):
                return True
        if self.failed_directions and ground_distance(point, image.shape, hud.scale) > 190 * hud.scale:
            # 按实际取消追击的方向过滤。转镜头后原怪的屏幕位置会改变。
            # 近身怪以及朝向内圈的目标仍然可以立刻攻击。
            if location is None:
                return True
            for _, dx, dy in self.failed_directions:
                if location[0] * dx + location[1] * dy > max(
                        self.area.radius * .45, self.area.position[0] * dx + self.area.position[1] * dy):
                    return True
        for _, previous, label, origin in self.blocked:
            if location is not None and previous is not None:
                if dist(location, previous) < 2.3:
                    return True
            elif (dist(origin, self.area.position) < 2
                  and dist(point, label) < 120 * hud.scale):
                return True
        return False

    def _remember_fallen(self, image, hud, now):
        """倒地动画期间怪名可能还在。记住最后的近身锁定位置，避免点击尸体。"""
        if self.area.position is None:
            return
        center = self.last_contact
        neighbors = frozenset()
        sides = ()
        if center is not None and now - center[0] < 1.5:
            _, (x, y) = center
            label = (x, y - round(46 * hud.scale))
            neighbors = self.neighbors
            if (self.side_bodies and now - center[0] <= .55
                    and self.side_origin == self.area.position):
                sides = self.side_bodies
        else:
            # 角标被特效挡住时只暂避结算时贴身的残留名字，不影响其他方向的活怪。
            labels = find_targets(image, hud.scale)
            if not labels or ground_distance(labels[0], image.shape, hud.scale) > 165 * hud.scale:
                return
            label = labels[0]
        view = heading(image, hud.scale)
        if sides and (view is None or self.side_view is None or dist(view, self.side_view) > .06):
            sides = ()
        spot = self._location(label, image, hud, view)
        self.fallen.append((now + 3.4, spot, label, self.area.position, neighbors, view, sides))

    def defer_hover(self, label, now, *, track=None, near=False, moving=False):
        self.candidate = None
        track = track or self.track
        key = track.track_id if track else None
        retry = near and key is not None and key not in self.near_retry
        # 同一轨迹反复未通过时让出一次机会，不能每隔两秒又从头核对同一只。
        if key is not None:
            old = self.hover_failures.get(key)
            failures = old[1] + 1 if old and now - old[0] < 4 else 1
            self.hover_failures[key] = now, failures
            if self.alternate and failures >= 2:
                retry = False
        # 贴身目标首次未亮边时允许换一个姿势后再试一次。再次失败就换怪。
        if retry:
            self.near_retry[key] = now + 2
            # 换怪时旁边还有稳定目标，就先让它完成一次悬停。没有替代目标仍可重试。
            if self.alternate and self.retaliation.suspect != label:
                self.pending_retry[key] = (now + .60, label)
            else:
                self.near_wait = now + .15
        # 只因跑动而尚未点击的目标可在停下时尽早复查。实际点空仍然避开两秒。
        until = now + (.12 if retry else .55 if moving and not near else 2)
        if key is not None:
            if self.alternate and failures >= 2:
                until = max(until, now + 1.4)
            self.ignored_ids[key] = until
        self.deferred.append((until, label, key))

    def confirm_settlement(self, now):
        """连续经验变化仅缩短结算观察，目标血条和近身锁定框仍须消失。"""
        if self.owned and self.visible_hp is None and self.target_hp is not None:
            self.finished_own_hit = True
            self.stalls = 0
            self.search.settled_at = now

    def _recover_preview(self, image, hud, now):
        """亮边可能降低检测分数。仅短时跟随未移动的同名实体，有其他轨迹进入则作废。"""
        p = self.preview
        if (not p or p.cls is None or p.label in self.tracked or p.track_id in self.ignored_ids
                or now - p.detected > 2.5 or now - p.seen > .25):
            return None
        for t in self.current_tracks:
            if t.track_id == p.track_id:
                if t.cls != p.cls or not (t.box[0] <= p.aim[0] <= t.box[2] and t.box[1] <= p.aim[1] <= t.box[3]):
                    return None
            elif dist(t.center, p.aim) < 42 * hud.scale:
                return None
        point = recheck_preview(image, p.label, p.aim, p.cls, hud.scale)
        # 身体用于验证悬停，追击路线由调用方统一在 _safe_points 中检查脚点。
        if point:
            return Preview(p.track_id, p.label, point, now, p.cls, p.detected)
        return None

    def _preview_next(self, image, hud, now):
        """在最后几次出手和结算期间，只核对当前帧中独立于交战目标的活怪。"""
        if self.area.position is None:
            return
        center = None
        if self.last_contact is not None and now - self.last_contact[0] <= .55:
            center = self.last_contact[1]
        if center is None and self.track:
            center = next((t.center for t in self.current_tracks if t.track_id == self.track.track_id), None)
        # 外观补选没有轨迹编号，近身角标也会被技能遮挡。只允许在角色外围预悬停，
        # 排除原点击位置和交战中心，不能把估算的中心当成点击位置。
        uncertain = center is None
        if uncertain:
            if not self.damage_seen or self.aimed is None:
                return
            center = image.shape[1] // 2, image.shape[0] // 2 + round(42 * hud.scale)

        def separate(label, aim):
            if uncertain and (dist(label, self.aimed[1]) < 75 * hud.scale
                              or ground_distance(label, image.shape, hud.scale) < 145 * hud.scale):
                return False
            return dist(aim, center) > 58 * hud.scale

        self.tracked = tracked_aims(image, self.current_tracks, hud.scale)
        if self.last_contact and self.last_contact[0] == now:
            # 只在出手后、锁定框清楚时记录近邻。没有轨迹的实体仍需单独复核。
            sides = []
            for label in near_targets(image, hud.scale):
                if abs(label[0] - center[0]) < 48 * hud.scale:
                    continue
                match = self.tracked.get(label)
                aim = match[0] if match else verified_aim(image, label, hud.scale)
                if aim and abs(aim[0] - center[0]) >= 48 * hud.scale:
                    sides.append(aim)
            self.side_bodies = tuple(sides)
            if sides:
                self.side_view = heading(image, hud.scale)
                self.side_origin = self.area.position
        candidates = []
        recovered = self._recover_preview(image, hud, now)
        if recovered and separate(recovered.label, recovered.aim):
            candidates.append(recovered.label)
        for label, (aim, track) in self.tracked.items():
            if (track.hits < 2 or track.confidence < .40 or track.track_id in self.ignored_ids
                    or self.track and self.track.track_id == track.track_id
                    or not separate(label, aim) or dist(track.center, center) <= 58 * hud.scale
                    or track.box[0] <= center[0] <= track.box[2] and track.box[1] <= center[1] <= track.box[3]):
                continue
            candidates.append(label)
        if not candidates:
            return
        candidates.sort(key=lambda p: ground_distance(p, image.shape, hud.scale))
        available = self._safe_points(candidates, image, hud, now, False)
        if available:
            label = available[0]
            # 交战期间优先保留距离近似且仍在原地的预选目标，明显更近的怪仍可取代它。
            p = self.preview
            if p and now - p.seen <= .24:
                nearest = ground_distance(label, image.shape, hud.scale)
                for candidate in available:
                    match = self.tracked.get(candidate)
                    if (match and match[1].track_id == p.track_id
                            and dist(match[0], p.aim) < 8 * hud.scale
                            and ground_distance(candidate, image.shape, hud.scale) <= nearest + 12 * hud.scale):
                        label = candidate
                        break
            if recovered and recovered.label == label:
                self.preview = recovered
                return
            aim, track = self.tracked[label]
            self.preview = Preview(track.track_id, label, aim, now, track.cls, now)

    def _accept_highlight(self, image, hud, now):
        """五档先消费已经核实的普通怪悬停。高亮时不用重新排队、读名字或等模型再出框。"""
        if not self.feedback or self.area.position is None or self.candidate is None:
            return None
        key, name, point = self.feedback
        if ((self.track.track_id if self.track else None) != key or key in self.ignored_ids
                or self.candidate_at is None or now - self.candidate_at > .4
                or dist(name, self.candidate) > 36 * hud.scale):
            return None
        # 原轨迹移动时只看亮边还包不包住热点，不按框中心漂移量否决。
        # 另一条轨迹进入同一落点时，不跨目标复用上次悬停。
        x, y = point
        for t in self.current_tracks:
            l, top, r, bottom = t.box
            if t.track_id != key:
                if l <= x <= r and top <= y <= bottom:
                    return None
            elif not self.track or t.cls != self.track.cls:
                return None
            else:
                self.tracked[name] = (point, t)
        if not self._safe_points([name], image, hud, now, self.retaliation.active(now)):
            return None
        if name in self.tracked:
            self.track = self.tracked[name][1]
        self.lit_label = name
        self.candidate_aim = point
        self.near_wait = None
        return self._begin_attack(image, hud, name, now)

    def _allowed(self, image, hud, now=0):
        self.verified = {}
        if self.area.position is None:
            return []
        attacked = self.retaliation.active(now)
        self.tracked = tracked_aims(image, self.current_tracks, hud.scale, under_attack=attacked)
        points = [p for p, (_, track) in self.tracked.items() if track.track_id not in self.ignored_ids]
        recovered = self._recover_preview(image, hud, now) if not self.owned else None
        if recovered:
            points.append(recovered.label)
        # 模型识别出一只近怪时，仍要在角色附近补查比它更近的漏检目标。
        if (not points or attacked or
                min(ground_distance(p, image.shape, hud.scale) for p in points) > 175 * hud.scale):
            extra = find_targets(image, hud.scale, under_attack=attacked)
        else:
            extra = near_targets(image, hud.scale)
        points.extend(p for p in extra if p not in self.tracked and not (recovered and p == recovered.label))
        if self.current_tracks or recovered:
            points.sort(key=lambda p: ground_distance(p, image.shape, hud.scale))
        allowed = self._safe_points(points, image, hud, now, attacked)
        allowed = self.retaliation.rank(allowed, image.shape, hud.scale, now)
        if self.pending_retry and not self.retaliation.suspect:
            # 亮边可能使模型丢框，外观补查仍会看到刚被暂缓的同一只怪。
            # 只在有其他可靠目标时让位，保留真正贴身目标和独立的邻近轨迹。
            def waiting(p):
                if ground_distance(p, image.shape, hud.scale) <= Retaliation.CONTACT * hud.scale:
                    return False
                if p in self.tracked:
                    return self.tracked[p][1].track_id in self.pending_retry
                return any(dist(p, old) <= 36 * hud.scale for _, old in self.pending_retry.values())

            ready = [p for p in allowed if not waiting(p)]
            if any(p in self.tracked and self.tracked[p][1].hits >= 2
                   and self.tracked[p][1].confidence >= .40 for p in ready):
                allowed = ready
        # 距离近似时沿用悬停，反击和明显更近的目标始终优先。
        preferred = None
        if self.candidate is not None and self.candidate_at is not None and self.track and now - self.candidate_at <= .25:
            preferred = self.track.track_id
        elif self.preview and now - self.preview.seen <= .45:
            preferred = self.preview.track_id
        if len(allowed) > 1 and preferred is not None and self.retaliation.suspect is None:
            closest = ground_distance(allowed[0], image.shape, hud.scale)
            for index, point in enumerate(allowed):
                if ground_distance(point, image.shape, hud.scale) > closest + 12 * hud.scale:
                    break
                if point in self.tracked and self.tracked[point][1].track_id == preferred:
                    allowed.insert(0, allowed.pop(index))
                    break
        # 不用固定偏移猜测身体位置。最近一只被挡住时，接着核对下一只。
        while allowed:
            first = allowed[0]
            if recovered and first == recovered.label:
                self.recovered = recovered
                self.verified[first] = recovered.aim
                break
            if first in self.tracked:
                self.verified[first] = self.tracked[first][0]
                break
            aim = (verified_aim(image, first, hud.scale, under_attack=True) if attacked
                   else verified_aim(image, first, hud.scale))
            if aim is not None:
                self.verified[first] = aim
                break
            allowed.pop(0)
        self.alternate = any(p in self.tracked and self.tracked[p][1].hits >= 2
                             and self.tracked[p][1].confidence >= .40 for p in allowed[1:])
        return allowed

    def _safe_points(self, points, image, hud, now, attacked):
        """预选和正式选怪使用相同的范围、避险和受阻约束。"""
        forward = heading(image, hud.scale)
        allowed = []
        for point in points:
            if self.options.limited and not in_range(
                    point, image.shape, hud.scale, forward, self.area.position, self.area.radius):
                continue
            location = self._location(point, image, hud, forward)
            # 刚受击且有贴身怪时无需为反击而回头。实际半径、巨怪和受阻检查始终生效。
            contact = (attacked and self.area.distance <= self.area.radius - 1.5
                       and ground_distance(point, image.shape, hud.scale) <= 135 * hud.scale)
            if self.options.limited and not contact:
                if self.area.near_edge:
                    if not inward_target(self.area.position, location, self.area.radius):
                        continue
                elif location is not None and hypot(*location) >= self.area.radius * .75:
                    continue
            if not self.danger.can_start(location, now):
                continue
            if not self._recently_blocked(point, image, hud, forward):
                allowed.append(point)
        return allowed

    def _guard_chase(self, now, damage_now):
        """定点模式按最近半秒的外移速度预留响应时间，正常靠近时不按固定百分比取消。"""
        distance, radius = self.area.distance, self.area.radius
        previous = self.last_radius
        self.last_radius = distance
        self.radii = [(t, r) for t, r in self.radii if now - t <= .65]
        self.radii.append((now, distance))
        if self.closest_radius is None or distance < self.closest_radius:
            self.closest_radius = distance
        if distance < radius:
            if damage_now or (self.damage_seen and now - self.last_progress < 2.5):
                return None
            # 横纵各取整一格时，径向距离变化最多为对角线长度。
            if distance - self.closest_radius <= sqrt(2) or (previous is not None and distance <= previous):
                return None
            if self.close_lock:
                return None
            start, before = self.radii[0]
            speed = max(0., distance - before) / max(.13, now - start)
            # 预留两次取帧和消息延迟，并计入地图取整。偶发跳变最多预留四分之一半径。
            reserve = min(radius * .25, sqrt(2) + speed * .35)
            if distance + reserve < radius:
                return None
        if not self.damage_seen and self.aimed is not None:
            # 连同落点短暂跳过，避免刚撤销就又选中同一只看起来在内侧的怪。
            # 从内圈追出来后，原目标的落点已不可靠，不能连带排除身后靠近起点的怪。
            if hypot(*self.click_origin) >= radius * .60:
                self.blocked.append((now + 5, *self.aimed))
            x, y = self.area.position
            self.failed_directions.append((now + 20, x / distance, y / distance))
        reason = "已到范围上限" if distance >= radius else "继续外追可能超出范围"
        return self._cancel(now, reason + "，停止追击")

    def _cancel(self, now, reason):
        self.release_at = now + 0.85
        self.release_clear = 0
        self.candidate = self.clicked = self.approach = None
        self.retry_at = now + 0.45
        self.target_hp = None
        self.owned = False
        self.search = Search(self.side, self.guide)
        return Decision(reason, cancel_target=True)

    def observing_selection(self, now):
        # 只在观察期最后 0.32 秒预悬停，避免可攻击之前就耗尽悬停复核时间。
        return (self.startup and not self.owned and self.visible_hp
                and now - self.last_progress < _PRESELECT_WAIT - .32)

    def _preselected(self, image, hud, now):
        """启动前已有目标时先看是否正在掉血，静止的普通怪仍须主动单击。"""
        if self.area.position is None:
            self.candidate = None
            return Decision("已有目标，等待小地图定位")
        points = self._allowed(image, hud, now)
        if not points:
            self.candidate = None
            if self.danger.active:
                return self.danger.retreat(image, hud, self.area, now)
            if self.options.scan:
                action = (self.search.settle(image, hud, now)
                          or self.search.search(image, hud, [], now, 0, self.area))
                if action:
                    return action
            return Decision("已有目标，寻找范围内的普通怪")
        if self.search.pending:
            waiting = self.search.settle(image, hud, now)
            if waiting:
                self.candidate = None
                return waiting
        if now - self.last_progress < _PRESELECT_WAIT:
            self.candidate = points[0]
            self.track = self.tracked[points[0]][1] if points[0] in self.tracked else None
            self.candidate_aim = self.verified[points[0]]
            self.candidate_at = now
            return Decision("启动时已有目标，确认是否正在攻击")
        action = self._confirm(image, hud, points[0], now)
        if action.point:
            self.target_hp = None
            if self.retaliation.suspect == points[0]:
                return action
            return Decision("已有目标未掉血，单击最近的普通怪", point=action.point, attack=True)
        return action

    def _halt(self, now, reason, health):
        """只撤销自己发起的追击，等取消消息完成再停止，防止停止时丢掉松键。"""
        if self.owned and health is not None and health > 0:
            self.stop_on_release = reason
            return self._cancel(now, reason + "，取消追击")
        return Decision(reason, stop=True)

    def food_missing(self, image, scale):
        if not self.options.heal:
            return None
        key = food_key(self.options.food_key)
        if not key:
            return "回血快捷键无效，请先修改快捷键"
        if "+" in key:
            found = combo_slot(image, scale, key)
            if not found:
                return f"未识别到 {key}，请展开游戏组合快捷栏"
            if found[1]:
                return f"{key} 快捷格为空，请放入食物或更换快捷键"
        elif empty_slot(image, scale, key):
            return f"{key} 号食物栏为空，请补充食物或更换快捷键"
        return None

    def _moving(self, image, hud, now):
        action = self.area.moving(image, hud, now, self.options.dodge and now >= self.next_dodge
                                  and not self.danger.known)
        if action and action.jump:
            self.next_dodge = now + 3.5
        return action

    def _step(self, image, hud, now):
        permit = None
        if self.danger.known:
            permit = lambda point: self.danger.ground_allowed(point, image, hud.scale)
        return self.area.start_step(image, hud, now, permit=permit)

    def _heal(self, hp: float, now: float) -> Decision | None:
        if not self.options.heal or hp * 100 >= self.options.threshold:
            self.low_frames = 0
            self.food_attempts = 0
            self.heal_start = None
            return None
        self.low_frames += 1
        if self.low_frames < 2:
            return Decision("正在确认生命值")
        if now < self.next_food:
            return Decision("等待食物冷却")
        if self.heal_start is None or hp > self.heal_start + 0.04:
            self.food_attempts = 0
            self.heal_start = hp
        if self.food_attempts >= 2:
            return Decision("连续补血无效，请检查食物和快捷键", stop=True)
        self.food_attempts += 1
        self.next_food = now + 2.8
        key = food_key(self.options.food_key)
        if not key:
            return Decision("回血快捷键无效，请先修改快捷键", stop=True)
        return Decision(f"生命偏低，使用 {key} 补血", key=key)

    def decide(self, frame, hud: Hud, now: float, *, tracks=(), feedback=None, wait_hover=False) -> Decision:
        self.feedback = feedback
        self.lit_label = None
        self.recovered = None
        if self.preview and now - self.preview.seen > .45:
            self.preview = None
        self.current_tracks = tracks
        self.tracked = {}
        self.ignored_ids = {key: end for key, end in self.ignored_ids.items() if end > now}
        self.near_retry = {key: end for key, end in self.near_retry.items() if end > now}
        self.pending_retry = {k: v for k, v in self.pending_retry.items() if v[0] > now}
        self.hover_failures = {k: v for k, v in self.hover_failures.items() if now - v[0] < 4}
        self.visible_hp = None
        self.deferred = [item for item in self.deferred if now < item[0]]
        self.blocked = [item for item in self.blocked if now < item[0]]
        self.fallen = [item for item in self.fallen if now < item[0]]
        self.failed_directions = [item for item in self.failed_directions if now < item[0]]
        if hud.hp <= 0:
            return Decision("生命条已空或被遮挡", stop=True)
        ox, oy = hud.origin
        image = frame[oy:, ox:]
        if self.area:
            self.area.observe(image, hud.scale, now, force=True)
            self.danger.observe(image, hud.scale, self.area, now,
                                engaged=self.owned and self.target_hp is not None)
            if self.area.distance is not None:
                self.unlocated_since = None
                # 只在内圈容忍短暂的地形匹配抖动。靠近边界时不延迟取消。
                self.inner_fix_at = now if self.area.distance < self.area.radius - 8 else None
            elif self.unlocated_since is None:
                self.unlocated_since = now
        health = target_health(image, hud.scale)
        self.visible_hp = health
        self.retaliation.observe(hud.hp, now)
        if health:
            self.missing_frames = 0
            self.finished_own_hit = False
            center = near_center(image, hud.scale) if self.owned else None
            self.close_lock = center is not None
            if self.close_lock:
                self.last_contact = now, center
                self.side_bodies = ()
                self.neighbors = frozenset(
                    t.track_id for t in tracks
                    if t.hits >= 3 and t.confidence >= .4
                    and (not self.track or t.track_id != self.track.track_id)
                    and dist(t.center, center) > 58 * hud.scale
                    and not (t.box[0] <= center[0] <= t.box[2] and t.box[1] <= center[1] <= t.box[3])
                )
        elif self.target_hp is not None:
            self.missing_frames += 1
            if self.owned and (self.damage_seen or health == 0):
                self.finished_own_hit = True
        if self.release_at is not None:
            if self.stop_on_release == _GIANT_UNLOCATED and self.danger.tracks:
                self.stop_on_release = None
            # 血条偶尔会漏识别一帧，不能据此立即恢复攻击。
            self.release_clear = 0 if health else self.release_clear + 1
            urgent = (self.danger.active and self.release_clear >= 2
                      and not self.stop_on_release and now >= self.release_at - .55)
            if now < self.release_at and not urgent:
                if self.stop_on_release:
                    return Decision("等待停止追击")
                if self.danger.active:
                    return Decision("避让巨型怪，确认已停止追击")
                return self._heal(hud.hp, now) or Decision("等待取消追击")
            if health is not None and health > 0:
                return Decision("取消追击未生效，请检查游戏按键", stop=True)
            self.release_at = None
            if self.stop_on_release:
                return Decision(self.stop_on_release, stop=True)
        dangerous = self.options.attack and (dangerous_target(image, hud.scale) if health else giant_name(image, hud.scale))
        # 退出警戒圈后可通过追击普通怪继续远离巨怪。仍须逐帧检查整条路线，
        # 正在执行的撤离动作、定位不明、危险目标和贴身巨怪都优先处理。
        outward = self.danger.outward_window(now, continuing=self.owned)
        if self.danger.active and (not outward or dangerous or hud.hp < .25
                                   or (health and not self.owned
                                       and not (self.startup and ordinary_target(image, hud.scale)))):
            self.retaliation.clear()
            self.area.departure = None
            self.hunt = MapHunt()
            self.candidate = self.clicked = self.approach = None
            self.target_hp = None
            self.search = Search(self.side, self.guide)
            if self.owned:
                if not self.danger.tracks:
                    self.stop_on_release = _GIANT_UNLOCATED
                reason = "巨型怪附近定位中断" if self.danger.uncertain else "巨型怪进入警戒范围"
                return self._cancel(now, reason + "，取消追击")
            if not self.food_missing(image, hud.scale):
                food = self._heal(hud.hp, now)
                if food and food.key:
                    return food
            return self.danger.retreat(image, hud, self.area, now)
        if dangerous:
            if self.owned and not health:
                self.stop_on_release = _GIANT_UNLOCATED
                return self._cancel(now, "识别到巨型怪名称，取消追击")
            return self._halt(now, "发现巨型或高血量目标，停止战斗", health)
        if self.owned and self.danger.known and not self.danger.permits(self.aimed[0] if self.aimed else None):
            if self.aimed is not None:
                self.blocked.append((now + 6, *self.aimed))
            return self._cancel(now, "巨型怪挡住追击路线，取消追击")
        missing = self.food_missing(image, hud.scale)
        # 最后一份食物用完时不再开怪。只保留刚吃过食物且已贴身交战的自动攻击，
        # 遇险仍执行上面的巨怪保护和下方的定位、追击上限检查。
        finishing = (missing and self.owned and health and self.next_food > 0
                     and now < self.next_food + 3 and hud.hp >= .25
                     and (self.close_lock or self.damage_seen))
        if missing and not finishing:
            return self._halt(now, missing, health)
        if health == 0 or self.owned:
            self.startup = False
        if health == 0:
            if self.owned:
                self.stalls = 0
            self.owned = False
        damage_now = health is not None and self.target_hp is not None and health < self.target_hp - .01
        # 贴身怪可能一击消失。目标栏已空时按取消键会打开游戏菜单。
        # 保留原来的结算观察期，血条一旦重现就恢复位置检查。
        settling = (health is None and self.target_hp is not None
                    and (self.close_lock or self.finished_own_hit))
        if self.options.limited and self.owned and not settling and self.area.distance is None:
            # 起点附近的地形可能被标记短暂遮挡。只在已确认目标、角色和预计
            # 落点离上限都有足够余量时等待一次出手，不发起新的移动或攻击。
            age = now - self.inner_fix_at if self.inner_fix_at is not None else float("inf")
            recent_hit = damage_now or (self.damage_seen and now - self.last_progress < 1.1)
            inner = min(self.area.radius / 2, self.area.radius - 10)
            awaiting_hit = (health and self.target_hp is not None and not self.damage_seen
                            and age < 1.15 and self.last_radius is not None and self.last_radius <= inner
                            and self.aimed and self.aimed[0] is not None and hypot(*self.aimed[0]) <= inner
                            and not self.danger.known and (self.area.current is not None or map_visible(image, hud.scale)))
            if not (recent_hit and age < 2.5) and not awaiting_hit:
                if self.area.current is not None and age < .35:
                    self.candidate = None
                    return Decision("正在复核内圈位置")
                return self._cancel(now, "定位中断，取消追击")
        if self.options.limited and self.owned and not settling and self.area.distance is not None:
            stop_chase = self._guard_chase(now, damage_now)
            if stop_chase:
                return stop_chase
        if health is not None and health > 0:
            if self.area:
                self.area.departure = None
            if self.target_hp is None:
                self.damage_seen = False
                self.side *= -1
                self.search = Search(self.side, self.guide)
                if self.options.dodge and self.owned and self.clicked is not None:
                    self.approach = Approach(self.clicked, self.side)
                self.clicked = None
                self.last_progress = now
            elif damage_now:
                self.damage_seen = True
                self.startup = False
                self.approach = None
                self.last_progress = now
                self.stalls = 0
            self.target_hp = health
            self.last_seen = now
            self.misses = 0
            if not self.startup:
                self.candidate = None
            if self.damage_seen or self.close_lock:
                # 当前正在近身交战时，不因自己掉血重复点怪或中途切怪。
                self.retaliation.clear()
            # 一旦贴身，本次锁定不再脱困。锁定框被攻击特效遮住时也不能重新开跳。
            # 远景小锁定框难识别时，再用本次已走近预计落点的位移佐证。
            if self.approach and (self.close_lock or (
                    self.aimed and self.aimed[0] is not None and self.area.position is not None
                    and self.click_origin is not None and dist(self.click_origin, self.area.position) >= 1.4
                    and dist(self.aimed[0], self.area.position) <= 2.5)):
                self.approach = None

        if finishing:
            return Decision("食物已用完，等待当前战斗结束后停止")
        food = self._heal(hud.hp, now)
        if food:
            self.candidate = None
            if food.stop:
                return self._halt(now, food.message, health)
            return food
        if not self.options.attack:
            return Decision("监测生命和增益")
        if hud.hp < 0.25:
            return Decision("生命低于 25%，停止寻找新目标")
        if self.danger.pending_at is not None:
            self.candidate = None
            return Decision("正在复核新出现的巨型怪")
        if health == 0:
            self.candidate = None
            self.missing_frames = 0
            return Decision("等待已清空的目标栏消失")
        # 顶部血条被遮挡或纵向偏移时，近身锁定框仍是独立的占用信号。
        # 此时既不猜血量，也不补点击、转镜头或跳跃。保留上方补血和危险拦截。
        if health is None and near_center(image, hud.scale) is not None:
            self.candidate = None
            self.missing_frames = 0
            self.last_seen = now
            return Decision("锁定框仍在，等待目标血条恢复")
        if health is not None and health > 0:
            elapsed = now - self.last_progress
            if self.startup and not self.owned:
                if ordinary_target(image, hud.scale):
                    return self._preselected(image, hud, now)
                self.candidate = None
            if (self.owned and not self.damage_seen and not self.close_lock and self.aimed
                    and self.retaliation.active(now) and self.area.position is not None
                    and self.aimed[0] is not None and dist(self.aimed[0], self.area.position) > 3.5):
                # 追远怪途中被打，先连续两帧确认身边有普通怪，再放弃远处目标。
                points = self._allowed(image, hud, now)
                suspect = self.retaliation.suspect
                if points and points[0] == suspect:
                    if (self.riposte is not None and now - self.riposte[0] < .5
                            and dist(self.riposte[1], suspect) <= 16 * hud.scale):
                        self.riposte = None
                        return self._cancel(now, "受到近身攻击，取消远处追击")
                    self.riposte = now, suspect
                    return Decision("正在确认身边的攻击者")
            self.riposte = None
            if elapsed > 10:
                if self.owned:
                    # 只放弃助手发起的追击。跳跃仍不奏效时，短期避开这片落点。
                    if self.aimed is not None:
                        self.blocked.append((now + 20, *self.aimed))
                    self.stalls += 1
                    if self.stalls >= 3:
                        self.rest_until = now + 15
                    return self._cancel(now, "追击受阻，取消目标后换怪")
                return Decision("未确认已有目标为普通怪，已暂停接管", stop=True)
            if self.approach and self.area.position is not None:
                if now < self.next_dodge and not self.approach.jumped:
                    return Decision("等待跳跃冷却")
                action = self.approach.check(image, hud, now, elapsed, self.area.position)
                if action:
                    if action.jump:
                        if self.danger.known:
                            return self._cancel(now, "巨型怪附近禁止向前跳跃，取消追击")
                        self.next_dodge = now + 3.5
                    if action.cancel_target:
                        if self.aimed is not None:
                            self.blocked.append((now + 12, *self.aimed))
                        self.stalls += 1
                        if self.stalls >= 3:
                            self.rest_until = now + 15
                        return self._cancel(now, action.message)
                    return action
            state = "目标已掉血" if self.damage_seen else ("已单击，等待伤害" if self.owned else "已有目标，等待确认")
            if self.owned and self.damage_seen and health <= .75:
                self._preview_next(image, hud, now)
                if self.preview and self.preview.seen == now:
                    state = "已预选下一只"
            else:
                self.preview = None
            return Decision(f"{state}  ·  目标生命 {health:.0%}")
        if self.target_hp is not None:
            # 助手已打出伤害且连续三帧没有血条时，立即开始找下一只。
            # 没打出伤害或只丢了一帧时保留观察期，防止一闪就切怪。
            confirmed = self.search.settled_at is not None and self.search.settled_at >= self.last_seen
            # 低等级怪可能不加经验。自己确实打到半血以下，且连续三帧血条和
            # 近身锁定框均消失时，不再为没有经验奖励的怪物额外等待。
            low = self.damage_seen and self.target_hp <= .50
            ended = (self.finished_own_hit and self.missing_frames >= 3
                     and now - self.last_seen >= (.15 if confirmed or low else .35))
            if not ended and now - self.last_seen < 2.2:
                if self.owned and self.damage_seen:
                    self._preview_next(image, hud, now)
                return Decision("等待目标结算")
            if ended:
                if self.preview is not None or (low and self.track is not None):
                    self.search.settled_at = now
                if self.track is not None:
                    self.ignored_ids[self.track.track_id] = now + 3.4
                self._remember_fallen(image, hud, now)
                self.retry_at = now
            self.target_hp = None
            self.owned = False
            self.candidate = None
            self.approach = None
        if now < self.retry_at:
            return Decision("正在确认锁定")
        self.owned = False
        if now < self.rest_until:
            return Decision("连续受阻，暂缓追击")
        if self.unlocated_since is not None and now - self.unlocated_since >= 2:
            self.candidate = self.clicked = None
            self.search = Search(self.side, self.guide)
            return Decision("正在复核小地图，暂停寻找新目标")
        if self.clicked is not None:
            # 只暂避已发出单击却没有锁定的轨迹。它移动后也不能马上消耗下一次尝试。
            if self.track is not None:
                self.defer_hover(self.clicked, now, track=self.track)
            # 有时点中的是障碍物后面的地面，没有出现目标血条，也需要判断是否卡住。
            blocked = (self.options.dodge and now >= self.next_dodge
                       and self.area.position is not None and self.area.position == self.click_origin
                       and self.click_view is not None and stationary(self.click_view, snapshot(image)))
            self.clicked = None
            if blocked and not self.danger.known:
                self.next_dodge = now + 3.5
                self.retry_at = now + 1.1
                return Decision("未接近目标，空格跳跃", jump=True)
        if self.misses >= 4:
            return Decision("连续 4 次单击未见目标血条，已停止点击", stop=True)

        if self.options.scan:
            settling = self.search.settle(image, hud, now)
            if settling:
                self.candidate = None
                return settling
        lit = self._accept_highlight(image, hud, now)
        if lit is not None:
            return lit
        if wait_hover and self.candidate is not None and not self.danger.active:
            # 悬停消息发出时，采集线程可能还在交付游戏处理消息前的画面。
            # 在短暂的反馈期内保留原落点和未亮边底图，不移到另一只怪身上。
            return Decision("等待游戏显示白边")
        points = self._allowed(image, hud, now)
        self.preview = self.recovered
        if self.danger.active:
            # 缓冲区只选路线已复核的普通怪，无候选时不能转入普通巡游。
            self.area.departure = None
            if points:
                return self._confirm(image, hud, points[0], now)
            self.candidate = None
            return self.danger.retreat(image, hud, self.area, now)
        if (self.candidate is not None and self.candidate_at is not None and self.track
                and now - self.candidate_at < .14
                and ground_distance(self.candidate, image.shape, hud.scale) <= 220 * hud.scale
                and (not points or ground_distance(points[0], image.shape, hud.scale) > 300 * hud.scale)):
            # 近身怪挥拳或经过角色背后时，允许短暂丢失，但绝不在丢失帧发起攻击。
            self.near_wait = self.candidate_at + .14
        if self.near_wait is not None:
            if now < self.near_wait and (not points or ground_distance(
                    points[0], image.shape, hud.scale) > 220 * hud.scale):
                self.candidate = None
                return Decision("等待近身目标重新露出")
            self.near_wait = None
        if (self.retaliation.checking(now)
                and (not points or ground_distance(points[0], image.shape, hud.scale) > Retaliation.CONTACT * hud.scale)):
            self.candidate = None
            return Decision("刚受到伤害，正在确认身边的攻击者")
        if self.options.scan:
            if points or self.retaliation.active(now):
                self.hunt = MapHunt()
            if self.patrol and self.patrol.departure is not None:
                if points:
                    self.patrol.departure = None
                    self.search.checked_far = True
                    # 换了位置，之前在别处的锁定失败不应让镜头转离刚发现的怪。
                    self.search.last_miss = self.misses
                else:
                    wait = self._moving(image, hud, now)
                    if wait:
                        return wait
            if (self.patrol and self.guide and not points and not self.retaliation.active(now)
                    and not self.search.probe):
                action = self.hunt.plan(image, hud, now, self.patrol, self.search, self.danger)
                if action:
                    self.candidate = None
                    return action
                # 没有可靠的怪群或通路时，只环视一轮。仍然逐帧观察地图和画面，
                # 任何安全怪群出现都可立即恢复，不再每轮反向空转。
                if self.search.turns >= 6:
                    self.candidate = None
                    return Decision("环视未见安全通路，等待怪群或可见目标")
            if (self.patrol and not points and not self.retaliation.active(now) and self.search.empty_views >= 3
                    and now >= self.search.next_turn and not self.search.probe):
                self.search.empty_views = 0
                step = self._step(image, hud, now)
                if step:
                    self.candidate = None
                    self.search.after_stride()
                    self.search.turns = 0
                    return step
            # 有攻击者贴身时，跳过为寻找更近目标而做的左右探看。
            if points and self.retaliation.suspect == points[0]:
                self.search.probe.clear()
                return self._confirm(image, hud, points[0], now)
            # 已在画面内复核的普通怪不再触发没有方向依据的四次探看。
            visible = bool(points and (points[0] in self.tracked or self.recovered))
            action = self.search.search(image, hud, points, now, self.misses, self.area, verified=visible)
            if action:
                self.candidate = None
                return action
        if not points:
            self.candidate = None
            return Decision("等待范围内出现怪物" if self.area.position is not None else "定位不稳，暂停攻击")
        return self._confirm(image, hud, points[0], now)

    def _confirm(self, image, hud, closest, now):
        # 名字相近时也要复核身体落点。快速跑动的怪物可能已离开上一帧的位置。
        previous = self.candidate
        old_track = self.track
        self.track = self.tracked[closest][1] if closest in self.tracked else None
        last_aim = self.candidate_aim
        last_at = self.candidate_at
        self.candidate_at = now
        self.candidate = closest
        self.candidate_aim = self.verified[closest]
        far = ground_distance(closest, image.shape, hud.scale) > 350 * hud.scale
        tolerance = 5 if far or self.misses else 8
        different = (old_track and self.track and old_track.track_id != self.track.track_id)
        # 同一只怪挥拳时，菌盖的几何中心会变动。如果原落点仍在同一块实体内，
        # 保留已悬停的点，避免移开后又重新等待亮边。这里不预测将来的位置。
        same_body = (previous is not None and last_aim is not None and last_at is not None
                and old_track and self.track and not different and self.track.hits >= 2
                and now - last_at <= .30 and dist(previous, closest) <= 22 * hud.scale
                and (dist(previous, closest) > 10 * hud.scale
                     or dist(last_aim, self.candidate_aim) > 3 * hud.scale)
                and same_body_point(image, last_aim, self.candidate_aim, self.track, hud.scale))
        if same_body:
            self.candidate_aim = last_aim
        if (previous is None or different or last_aim is None or last_at is None or now - last_at > .55
                or (not same_body and dist(previous, closest) > 10 * hud.scale)
                or dist(last_aim, self.candidate_aim) > tolerance * hud.scale):
            return Decision("正在确认最近的怪物")
        return self._begin_attack(image, hud, closest, now)

    def _begin_attack(self, image, hud, closest, now):
        """普通确认和白边确认共用最终安全检查及追击记录。"""
        ox, oy = hud.origin
        x, y = self.candidate_aim
        self.candidate = None
        # 名称估计脚点用于追击，身体只用于点击。身体中心当作地面会颠倒方向。
        location = self._location(closest, image, hud, heading(image, hud.scale))
        if not self.danger.can_start(location, now):
            return Decision("避开巨型怪附近的目标")
        self.danger.reset_motion()
        self.hunt = MapHunt()
        self.misses += 1
        self.clicked = closest
        self.preview = None
        self.startup = False
        self.damage_seen = False
        self.close_lock = False
        self.last_contact = None
        self.neighbors = frozenset()
        self.side_bodies = ()
        self.owned = True
        self.click_origin = self.area.position
        self.closest_radius = self.last_radius = self.area.distance
        self.radii = [(now, self.area.distance)]
        self.aimed = (location, closest, self.area.position)
        self.click_view = (snapshot(image) if self.options.dodge
                           and ground_distance(closest, image.shape, hud.scale) > 140 * hud.scale else None)
        self.retry_at = now + 1.25
        message = "优先反击贴身怪物" if self.retaliation.suspect == closest else "单击最近的怪物"
        return Decision(message, point=(int(ox + x), int(oy + y)), attack=True)
