"""新物种的候选复核。只在模型已经检测到的实体上方找名字，不凭文字生成点击。"""

import cv2
import numpy as np

from monster_strokes import DATA
from view_edges import clear_scene


def _templates():
    templates = {i: [] for i in (1, 3, 4, 5, 6)}
    for name, (kind, rows) in DATA.items():
        width = 13 * len(name)
        glyph = np.array([[int(v) for v in f"{r:0{width}b}"] for r in rows], np.uint8)
        templates[kind].append(glyph * 255)
    return templates


_FORMS = _templates()


def confirm_candidate(image, track, scale):
    """同类完整名称和实体唯一对应才允许悬停，最终点击仍要等游戏白边。"""
    if track.cls not in _FORMS or track.confidence < .4 or not .6 <= scale <= 3:
        return None
    x1, y1, x2, y2 = track.box
    width, height = (x2-x1)/scale, (y2-y1)/scale
    if not (12 <= width <= 110 and 14 <= height <= 102 and .22 < width/height < 2.8):
        return None
    if not clear_scene(image.shape, scale, track.box):
        return None
    x, y = round((x1+x2)/2), round((y1+y2)/2)
    # 只有名字而怪物已移走时，不能把原框中的空白地面继续当成实体。
    radius = max(3, round(min(width, height)*.34*scale))
    core = image[y-radius:y+radius+1, x-radius:x+radius+1]
    if not core.size or max(cv2.meanStdDev(core)[1].flat) < 8:
        return None
    if track.cls == 1:
        # 夜间灰色翅膀会变蓝。只有框中心和周围都能看到深蓝甲壳才接受。
        hsv = cv2.cvtColor(core, cv2.COLOR_BGR2HSV)
        shell = cv2.inRange(hsv, (105, 52, 66), (126, 227, 201))
        if not shell[radius, radius] or cv2.countNonZero(shell) < .45 * shell.size:
            return None
    margin = min(22, max(8, round(width*.43)))
    left = max(0, x-round((50+margin)*scale))
    right = min(image.shape[1], x+round((51+margin)*scale))
    top = max(0, round(y1-min(56, height*.85+18)*scale))
    bottom = min(y, round(y1+11*scale))
    if bottom-top < 14*scale:
        return None
    area = image[top:bottom, left:right]
    if scale != 1:
        area = cv2.resize(area, None, fx=1/scale, fy=1/scale)
    blue, green, red = cv2.split(area)
    gold = (green > 167) & (red > 184) & (blue >= 95) & (blue < 231)
    hostile = (red >= 145) & (green < 68) & (blue < 78)
    ink = ((gold | hostile).astype(np.uint8) * 255)
    matches = set()
    for template in _FORMS[track.cls]:
        h, w = template.shape
        if ink.shape[1] < w or ink.shape[0] < h:
            continue
        scores = cv2.matchTemplate(ink, template, cv2.TM_CCOEFF_NORMED)
        for i, j in zip(*np.where(scores >= .63)):
            i, j = int(i), int(j)
            cx = left + round((j + w//2) * scale)
            cy = top + round((i + h//2) * scale)
            if abs(cx-x) > margin*scale or y-cy < 12*scale:
                continue
            # 拒绝带额外前后缀的目标，包括巨型怪；不把长名的末尾当作普通怪。
            if j < 10 or j+w+10 > ink.shape[1]:
                continue
            line = ink[i:i+h]
            if max(cv2.countNonZero(line[:, j-10:j]), cv2.countNonZero(line[:, j+w:j+w+10])) > 13:
                continue
            # 同一后缀可能同时匹配带前缀和不带前缀的模板。逐字确认，不能只认末尾。
            part = line[:, j:j+w]
            if any(cv2.matchTemplate(part[:, u:u+13], template[:, u:u+13],
                                     cv2.TM_CCOEFF_NORMED)[0, 0] < .44 for u in range(0, w, 13)):
                continue
            if not clear_scene(image.shape, scale, (left+j*scale, top+i*scale,
                                                    left+(j+w)*scale, top+(i+h)*scale)):
                continue
            matches.add((cx, cy))
    if len(matches) != 1:
        return None
    return matches.pop(), (x, y)
