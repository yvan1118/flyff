"""从自身掉血时刻和贴身怪的短时移动判断反击对象。没有仇恨接口时仅作估计。"""

from math import dist

from targets import ground_distance


class Retaliation:
    DURATION = 1.65
    CONTACT = 162

    def __init__(self):
        self.hp = self.updated = self.seen_at = None
        self.previous = ()
        self.clear()

    def clear(self):
        self.until = -1
        self.suspect = None

    def observe(self, hp, now):
        # 断帧、切换窗口、首次读到残血时不能推测是谁造成了伤害。
        if self.updated is None or now - self.updated > .8:
            self.clear()
            self.previous = ()
        elif self.hp - hp >= .015:
            self.until = now + self.DURATION
        elif now > self.until:
            self.clear()
        self.hp, self.updated = hp, now

    def active(self, now):
        return now <= self.until

    def checking(self, now):
        """刚掉血时给被遮挡的贴身怪约三帧时间，随后恢复就近选怪。"""
        return self.active(now) and now < self.until - self.DURATION + .4

    def rank(self, points, shape, scale, now):
        """只对已通过半径和巨怪检查的普通目标排序。没有受伤证据时沿用距离顺序。"""
        previous = self.previous
        fresh = self.seen_at is not None and now - self.seen_at <= .48
        self.previous, self.seen_at = tuple(points), now
        if not self.active(now) or not points:
            self.suspect = None
            return points

        def distance(point):
            return ground_distance(point, shape, scale) / scale

        close = [p for p in points if distance(p) <= self.CONTACT]
        if not close:
            self.suspect = None
            return points
        # 挨打后优先保持上帧确认的同一只怪，避免两个怪挨在一起时来回换目标。
        match = None
        if self.suspect is not None and fresh:
            same = min(close, key=lambda p: dist(p, self.suspect))
            if dist(same, self.suspect) <= 24 * scale:
                match = same
        if match is None and fresh and previous:
            # 受伤前刚冲到身边的怪优先于更近、但一直没靠近的怪。
            # 只有一对一能对上的短轨迹才参与，重叠或同屏整体移动时退回距离顺序。
            approaching = []
            for point in close:
                old = min(previous, key=lambda p: dist(p, point))
                if (dist(old, point) <= 62 * scale and distance(old) - distance(point) >= 12
                        and min(points, key=lambda p: dist(p, old)) == point):
                    approaching.append(point)
            if len(approaching) == 1:
                match = approaching[0]
        self.suspect = match or min(close, key=distance)
        return [self.suspect] + [p for p in points if p != self.suspect]
