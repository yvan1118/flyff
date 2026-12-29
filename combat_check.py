"""用游戏面板的连续变化验收战斗效果，不保存截图或角色资料。"""

import cv2
import numpy as np


def experience(frame, hud):
    """截取左上角经验百分比的白字。红通道可以排除青色进度条。"""
    x, y = hud.origin
    s = hud.scale
    digits = frame[y + round(86*s):y + round(94*s), x + round(147*s):x + round(202*s), 2]
    if not digits.size:
        return None
    return cv2.resize(digits, (55, 8)).astype(np.int16)


def changed(first, second):
    return (first is not None and second is not None
            and np.count_nonzero(np.abs(first - second) >= 80) >= 10)


class CombatCheck:
    """分别记录直接观察到的掉血和经验结算。近身瞬杀必须额外核对锁定框。"""

    def __init__(self, log):
        self.log = log
        self.confirmed = 0
        self.hits = 0
        self.finished = 0
        self.max_distance = 0
        self.reset()

    def reset(self):
        self.before = self.after = self.lowest = self.layout = None
        self.damaged = False
        self.zero_pending = False
        self.close_lock = False
        self.gone = 0
        self.ended = False

    def sent(self, action, frame, hud):
        if action.cancel_target:
            self.reset()
        elif action.point and action.attack:
            self.reset()
            self.before = experience(frame, hud)
            self.layout = (hud.origin, hud.scale)

    def _mark_hit(self):
        if not self.damaged:
            self.hits += 1
            self.damaged = True

    def observe(self, frame, hud, hp, distance, close_lock=False):
        if distance is not None:
            self.max_distance = max(self.max_distance, distance)
        if self.before is None:
            return
        if self.layout != (hud.origin, hud.scale):
            self.reset()
            return
        if hp is not None and hp > 0:
            self.after = None
            self.gone = 0
            self.zero_pending = False
            # 经验若在锁定时就已变动，不能据此推断目标消失后有结算。
            self.close_lock = close_lock and not changed(self.before, experience(frame, hud))
            if self.lowest is None:
                self.lowest = hp
                self.log(f"确认目标血量 {hp:.0%}")
            elif hp < self.lowest - 0.01:
                self._mark_hit()
                self.lowest = hp
                self.log(f"目标血量降至 {hp:.0%}")
            return
        if self.lowest is None:
            return
        if hp == 0:
            # 零血时目标栏仍在。等它连续消失，避免一次闪烁就把满血目标算作击杀。
            self.zero_pending = True
            self.gone = 0
            self.after = None
            return
        if not self.damaged and not self.zero_pending and not self.close_lock:
            return
        # 低级怪可能没有经验奖励，单独核对掉血和目标栏连续消失，不把它算入经验结算。
        self.gone += 1
        if self.zero_pending and self.gone == 3:
            self.zero_pending = False
            self._mark_hit()
            self.lowest = 0
            self.log("目标血量降至 0%，已连续三帧未见目标栏")
        if not self.ended and self.gone == 3 and self.lowest <= .80:
            self.ended = True
            self.finished += 1
            self.log(f"第 {self.finished} 次单击后目标掉血并连续三帧消失")
        current = experience(frame, hud)
        if not changed(self.before, current):
            self.after = None
            return
        # 瞬杀确认前只暂存最近一帧经验字样，不把经验变化本身当作伤害。
        if ((not self.damaged and self.gone < 3)
                or self.after is None or changed(self.after, current)):
            self.after = current
            return
        self.confirmed += 1
        if not self.damaged:
            self.log("近身锁定后目标栏连续三帧消失，经验已变化，未捕获中间血量")
        elif not self.ended:
            self.finished += 1
        self.log(f"第 {self.confirmed} 轮目标结束，连续两帧确认经验值变化")
        self.reset()
