"""根据游戏画面中的怪物名称和目标血条判断战斗状态。"""

import cv2
import numpy as np

from view_edges import clear_scene
from monster_confirm import confirm_candidate


# 小独眼蝠名称按四行、十七列统计的文字亮度分布。归一化匹配减少地面亮度的影响。
_SMALL_BAT = np.array([
    [6, 11, 11, 9, 12, 16, 15, 13, 8, 15, 18, 15, 11, 14, 15, 17, 15],
    [12, 13, 13, 13, 11, 19, 17, 17, 11, 19, 20, 17, 11, 18, 18, 16, 14],
    [15, 11, 11, 16, 11, 18, 17, 20, 10, 20, 19, 18, 12, 16, 20, 19, 16],
    [7, 15, 11, 9, 9, 17, 15, 17, 11, 12, 18, 15, 11, 13, 19, 22, 18],
], dtype=np.uint8)

# 红蘑菇名字末三字的亮度分布。它的前缀和独眼蝠相似，粗略匹配时容易混淆。
_MUSHROOM = np.array([
    [21, 17, 21, 17, 16, 6, 19, 20, 18, 19, 20, 9, 9, 16, 22, 15, 22, 15],
    [18, 22, 25, 20, 15, 9, 18, 18, 23, 24, 12, 15, 10, 18, 19, 15, 21, 17],
    [19, 21, 19, 20, 15, 6, 18, 17, 21, 21, 19, 8, 6, 18, 18, 9, 17, 8],
    [19, 15, 19, 12, 17, 10, 19, 14, 18, 19, 9, 19, 8, 17, 20, 18, 16, 20],
    [7, 16, 15, 21, 13, 8, 7, 9, 16, 18, 19, 8, 9, 19, 13, 20, 16, 19],
], dtype=np.uint8)


# 象牙甲虫四字的绿色通道亮度分布。名称前带“小”或“大”时仍核对整个后缀。
_BEETLE = np.array([
    [8, 16, 19, 16, 9, 10, 9, 14, 16, 15, 15, 15, 6, 14, 16, 16, 16, 14, 9, 8, 7, 13, 12, 6],
    [16, 21, 19, 20, 19, 12, 10, 15, 12, 7, 19, 7, 7, 20, 7, 21, 7, 20, 8, 14, 19, 19, 18, 19],
    [8, 21, 24, 16, 19, 11, 9, 19, 16, 16, 22, 15, 9, 21, 16, 23, 16, 21, 9, 14, 14, 14, 12, 14],
    [14, 21, 20, 22, 20, 11, 13, 8, 10, 19, 19, 8, 8, 21, 16, 23, 15, 21, 8, 11, 16, 20, 19, 21],
    [15, 20, 18, 20, 16, 15, 10, 18, 16, 7, 19, 9, 12, 10, 8, 20, 8, 10, 8, 14, 15, 19, 20, 22],
], dtype=np.uint8)


def _beetle_name(image, point, scale):
    x, y = point
    dx, dy = round(42 * scale), round(8 * scale)
    name = image[max(0, y - dy):y + dy, max(0, x - dx):x + dx, 1]
    if not name.size:
        return False
    blurred = cv2.blur(cv2.resize(name, (84, 16), interpolation=cv2.INTER_AREA), (2, 2))
    for row in (0, 1):
        for column in (0, 1):
            profile = blurred[row::2, column::2]
            match = cv2.matchTemplate(profile, _BEETLE, cv2.TM_CCOEFF_NORMED)
            _, score, _, (offset, _) = cv2.minMaxLoc(match)
            if score < 0.76:
                continue
            # 允许单字前缀。缩放导致“巨型”二字与名字断开时仍然排除。
            start = x + round((2 * offset + column - 42) * scale)
            prefix = image[max(0, y - dy):y + dy, max(0, start - round(26 * scale)):max(0, start - round(14 * scale))]
            if not prefix.size:
                return False
            yellow = cv2.inRange(cv2.cvtColor(prefix, cv2.COLOR_BGR2HSV), (25, 22, 172), (35, 165, 255))
            return cv2.countNonZero(yellow) < 17 * scale**2
    return False


def _body_pixels(hsv, kind):
    """识别和复核用完全相同的原始颜色，避免把轮廓填补出来的空隙当成实体。"""
    if kind == "甲虫":
        return cv2.inRange(hsv, (100, 39, 110), (118, 165, 255))
    if kind == "蘑菇":
        # 傍晚菌盖偏暗红，色相会跨过红色的零度分界。
        return (cv2.inRange(hsv, (0, 95, 95), (9, 255, 255))
                | cv2.inRange(hsv, (158, 65, 65), (179, 255, 255)))
    return cv2.inRange(hsv, (110, 35, 36), (151, 255, 193))


def _beetle_center(image, point, scale, *, track=None):
    """翅膀收起或被阴影遮住时，要求连续甲虫轨迹和框内连通的甲壳。"""
    x, y = point
    radius = round(42 * scale)
    left, top = max(0, x - radius), y + round(8 * scale)
    area = image[top:y + round(69 * scale), left:x + radius + 1]
    if not area.size:
        return None
    hsv = cv2.cvtColor(area, cv2.COLOR_BGR2HSV)
    blue = _body_pixels(hsv, "甲虫")
    white = cv2.inRange(hsv, (95, 0, 135), (125, 42, 255))
    leaves = cv2.inRange(hsv, (76, 31, 50), (99, 255, 255))
    if cv2.countNonZero(leaves) > 230 * scale**2:
        return None
    side = 2 * max(1, round(2 * scale)) + 1
    body = cv2.morphologyEx(blue | white, cv2.MORPH_CLOSE, np.ones((side, side), np.uint8))
    count, labels, stats, centers = cv2.connectedComponentsWithStats(body)
    if count < 2:
        return None
    i = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
    _, _, width, height, size = stats[i]
    cx, cy = centers[i]
    if not (190 * scale**2 <= size <= 2400 * scale**2 and 0.28 <= size / (width * height) <= 0.9
            and 0.65 <= width / height <= 2.8 and abs(left + cx - x) <= 23 * scale
            and 14 * scale <= top + cy - y <= 54 * scale):
        return None
    visible = labels == i
    # 轮廓闭合后可能出现空隙，只取真实可见的甲壳像素。
    ys, xs = np.nonzero(visible & (blue != 0))
    if xs.size < 125 * scale**2:
        return None
    if np.count_nonzero(white[visible]) < 24 * scale**2:
        if track is None or track.cls != 1 or track.hits < 2 or track.confidence < .40:
            return None
        x1, y1, x2, y2 = track.box
        inside = ((xs + left >= x1) & (xs + left <= x2)
                  & (ys + top >= y1) & (ys + top <= y2))
        if inside.mean() < .80:
            return None
    nearest = np.argmin((xs - cx) ** 2 + (ys - cy) ** 2)
    return left + int(xs[nearest]), top + int(ys[nearest])


def _mushroom_name(image: np.ndarray, point: tuple[int, int], scale: float) -> bool:
    x, y = point
    dx, dy = round(29 * scale), round(8 * scale)
    name = image[max(0, y - dy):y + dy, max(0, x - dx):x + dx, 1]
    if not name.size:
        return False
    # 统一缩放后检查四种采样起点，避免文字居中时的一像素取整差异。
    blurred = cv2.blur(cv2.resize(name, (58, 16), interpolation=cv2.INTER_AREA), (2, 2))
    for row in (0, 1):
        for column in (0, 1):
            profile = blurred[row::2, column::2]
            if cv2.matchTemplate(profile, _MUSHROOM, cv2.TM_CCOEFF_NORMED).max() >= 0.75:
                return True
    return False


def _branches_cover(image, point, scale):
    """蓝绿树枝挡住点击点时跳过，保留旁边有枝叶但紫色身体清晰的蝠类。"""
    x, y = point
    dx, dy = round(12 * scale), round(10 * scale)
    patch = image[max(0, y - dy):y + dy + 1, max(0, x - dx):x + dx + 1]
    hsv = cv2.cvtColor(patch, cv2.COLOR_BGR2HSV)
    leaves = cv2.inRange(hsv, (78, 36, 70), (109, 255, 255))
    return (cv2.countNonZero(leaves) > 0.25 * leaves.size
            and cv2.countNonZero(cv2.inRange(hsv, (116, 35, 36), (151, 255, 193))) < 0.06 * leaves.size)


def _near_shadow(image, point, scale):
    """近处的菇有时只露出半个菌盖，额外核实名字正下方的落地阴影。"""
    if ground_distance(point, image.shape, scale) > 290 * scale:
        return False
    x, y = point
    half = round(32 * scale)
    foot = image[y + round(58 * scale):y + round(130 * scale), x-half:x+half+1]
    if not foot.size:
        return False
    shade = cv2.inRange(foot, (0, 0, 0), (45, 45, 45))
    for left, _, w, h, size in cv2.connectedComponentsWithStats(shade)[2][1:]:
        if (9 * scale <= w <= 48 * scale and 4 * scale <= h <= 22 * scale
                and size >= 37 * scale**2 and 1.1 <= w/h <= 5
                and abs(left + w/2 - half) <= 22 * scale):
            return True
    return False


_NEAR_RADIUS = 220


def _large_cap(image, point, scale, *, track=None):
    """近处的菌盖在挥拳或转身时会超出小框。核对整个红色连通域，不依赖脚下阴影。"""
    x, y = point
    if ground_distance(point, image.shape, scale) > _NEAR_RADIUS * scale:
        return None
    dx = round(84 * scale)
    left, top = max(0, x - dx), y + round(8 * scale)
    patch = image[top:y + round(114 * scale), left:x + dx + 1]
    if not patch.size:
        return None
    red = _body_pixels(cv2.cvtColor(patch, cv2.COLOR_BGR2HSV), "蘑菇")
    count, labels, stats, centers = cv2.connectedComponentsWithStats(red)
    if count < 2:
        return None
    i = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
    bx, by, w, h, size = stats[i]
    cx, cy = centers[i]
    # 近身挥拳时，完整菌盖的面积随姿势变化。仅允许连续高分框与色块边界吻合的普通怪。
    if track is not None:
        if track.cls != 0 or track.hits < 2 or track.confidence < .75:
            return None
        bounds = (left+bx, top+by, left+bx+w, top+by+h)
        if (by == 0 or max(abs(a-b) for a, b in zip(bounds, track.box)) > 12 * scale
                or not .38 <= size / (w*h) <= .65):
            return None
    # 只有完整且紧靠名字的普通菌盖才可恢复。宽扁的装饰蘑菇、横倒的残影和成片背景均排除。
    max_width, max_area = (102, 4350) if track is not None else (96, 3300)
    if not (bx > 0 and bx + w < patch.shape[1] and by + h < patch.shape[0]
            and 35 * scale <= w <= max_width * scale and 45 * scale <= h <= 82 * scale
            and .60 <= w / h <= 1.65 and .32 <= size / (w * h) <= .78
            and 850 * scale**2 <= size <= max_area * scale**2
            and abs(left + cx - x) <= 43 * scale and 32 * scale <= top + cy - y <= 72 * scale):
        return None
    # 实心处优先。小人物的身体、武器或翅膀挡住中心时，不向人物方向补点。
    ys, xs = np.nonzero(labels == i)
    nearest = np.argmin((xs - cx) ** 2 + (ys - cy) ** 2)
    aim = left + int(xs[nearest]), top + int(ys[nearest])
    if (abs(aim[0] - image.shape[1] // 2) < 32 * scale
            and -30 * scale <= aim[1] - image.shape[0] // 2 <= 84 * scale):
        return None
    return None if _branches_cover(image, aim, scale) else aim


def _tracked_cap(image, point, scale, track):
    """俯视时怪名可能压住菌盖。仅沿已匹配的普通怪轨迹复查完整菌盖。"""
    if track.cls != 0 or track.hits < 2 or track.confidence < .50:
        return None
    x, y = point
    left, top = max(0, x - round(69 * scale)), max(0, y - round(34 * scale))
    area = image[top:y + round(88 * scale), left:x + round(69 * scale)]
    if not area.size:
        return None
    mask = _body_pixels(cv2.cvtColor(area, cv2.COLOR_BGR2HSV), "蘑菇")
    count, labels, stats, centers = cv2.connectedComponentsWithStats(mask)
    x1, y1, x2, y2 = track.box
    found = []
    for i in range(1, count):
        bx, by, w, h, size = stats[i]
        cx, cy = centers[i]
        if not (0 < bx and bx+w < mask.shape[1] and 0 < by and by+h < mask.shape[0]
                and 35*scale <= w <= 91*scale and 28*scale <= h <= 72*scale
                and .7 <= w/h <= 2.1 and .32 <= size/(w*h) <= .82
                and 830*scale**2 <= size <= 3000*scale**2
                and abs(left+cx-x) <= 23*scale and 2*scale <= top+cy-y <= 54*scale):
            continue
        # 只取框内、文字下方、有足够实体厚度的点。不使用检测框中心代替身体。
        depth = cv2.distanceTransform((labels == i).astype(np.uint8), cv2.DIST_L2, 3)
        row, col = np.nonzero(depth >= 4*scale)
        good = ((col+left >= x1+2*scale) & (col+left <= x2-2*scale)
                & (row+top >= max(y+9*scale, y1+2*scale)) & (row+top <= y2-2*scale))
        if np.count_nonzero(good) < 45*scale**2:
            continue
        row, col = row[good], col[good]
        j = np.argmin((row-cy)**2 + (col-cx)**2 - .6*depth[row, col]**2)
        aim = left + int(col[j]), top + int(row[j])
        if not _branches_cover(image, aim, scale):
            found.append(aim)
    return found[0] if len(found) == 1 else None


def _mushroom_center(
    image: np.ndarray, point: tuple[int, int], scale: float, *, contact=False
) -> tuple[int, int] | None:
    """在已核对名称的下方寻找菌盖，排除大片红色背景、矩形按钮和零散红点。"""
    x, y = point
    left = max(0, x - round(30 * scale))
    top = y + round(9 * scale)
    area = image[top:y + round(67 * scale), left:x + round(30 * scale) + 1]
    if not area.size:
        return None
    hsv = cv2.cvtColor(area, cv2.COLOR_BGR2HSV)
    red = _body_pixels(hsv, "蘑菇")
    normal = _cap_component(image, point, scale, left, top, hsv, red, contact)
    if normal is not None:
        return normal
    # 深夜同一块红盖会跨越色相零点。只在高饱和暗红部分确实存在时补查，
    # 不改变白天的选点，也不扩大普通怪的尺寸上限。
    shadow = cv2.inRange(hsv, (0, 115, 65), (9, 255, 94))
    if cv2.countNonZero(shadow) < 22 * scale**2:
        return None
    return _cap_component(image, point, scale, left, top, hsv, red | shadow, contact, dark=True)


def _cap_component(image, point, scale, left, top, hsv, red, contact, dark=False):
    x, y = point
    count, labels, stats, centers = cv2.connectedComponentsWithStats(red)
    if count < 2:
        return None
    i = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
    bx, by, width, height, size = stats[i]
    cx, cy = centers[i]
    usual = 90 * scale**2 <= size <= 1600 * scale**2 and (.75 if dark else .78) <= width / height <= 3.5
    close = (not usual and 480 * scale**2 <= size <= 2250 * scale**2
             and .62 <= width / height <= 2.2 and (contact or _near_shadow(image, point, scale)))
    if not ((usual or close) and 0.26 <= size / (width * height) <= 0.88
            and abs(left + cx - x) <= 22 * scale
            and 12 * scale <= top + cy - y <= 58 * scale):
        return None if dark else _large_cap(image, point, scale)
    # 装饰蘑菇从红顶过渡到更亮的黄白裙边，真怪的下缘通常是暗边或脚下阴影。
    middle, edge = left + bx + width // 2, top + by + height
    span = round(0.4 * width)
    rim = image[edge:edge + max(round(6 * scale), width // 3), middle - span:middle + span]
    if rim.size:
        rim = cv2.cvtColor(rim, cv2.COLOR_BGR2HSV)
        cream = cv2.inRange(rim, (10, 55, 130), (26, 192, 255))
        if (not close and cv2.countNonZero(cream) > 0.45 * cream.size
                and np.median(rim[:, :, 2]) > np.median(hsv[:, :, 2][labels == i]) + 4):
            return None
    # 菌盖弯曲时几何中心可能落在空隙上，取最靠近中心的实体像素。
    ys, xs = np.nonzero(labels == i)
    nearest = np.argmin((xs - cx) ** 2 + (ys - cy) ** 2)
    point = left + int(xs[nearest]), top + int(ys[nearest])
    return None if _branches_cover(image, point, scale) else point


def _is_small_bat(label: np.ndarray) -> bool:
    profile = cv2.resize(label[:, :, 1], (17, 4), interpolation=cv2.INTER_AREA)
    score = cv2.matchTemplate(profile, _SMALL_BAT, cv2.TM_CCOEFF_NORMED)
    return score[0, 0] >= 0.65


def _bat_suffix(label: np.ndarray, scale: float) -> bool:
    """只比对最后三个字，兼容其他前缀的独眼蝠。"""
    suffix = label[:, -round(37 * scale):, 1]
    profile = cv2.resize(suffix, (13, 4), interpolation=cv2.INTER_AREA)
    return cv2.matchTemplate(profile, _SMALL_BAT[:, 4:], cv2.TM_CCOEFF_NORMED)[0, 0] >= 0.54


def _oversized_body(image, point, scale, *, cap_label=None, contact=False, beetle=None, fitted_cap=None):
    """巨怪的蓝色菌盖有时盖住其他怪名，按实际点击位置再排除大面积蓝紫或红色。"""
    x, y = point
    d = round(56 * scale)
    area = image[max(0, y - d):y + d + 1, max(0, x - d):x + d + 1]
    hsv = cv2.cvtColor(area, cv2.COLOR_BGR2HSV)
    blue = cv2.inRange(hsv, (108, 110, 45), (137, 255, 255))
    count = cv2.countNonZero(blue)
    if count > 650 * scale**2:
        # 甲虫在夜间也呈深蓝。仅当蓝色几乎完全收在已核实名字的普通甲虫框内才继续。
        if (beetle is None or beetle.cls != 1 or beetle.hits < 2 or beetle.confidence < .60
                or count > 1800 * scale**2):
            return True
        x1, y1, x2, y2 = beetle.box
        ys, xs = np.nonzero(blue)
        xs += max(0, x - d)
        ys += max(0, y - d)
        if np.mean((xs >= x1) & (xs <= x2) & (ys >= y1) & (ys <= y2)) < .95:
            return True
    colored = cv2.inRange(hsv, (109, 65, 45), (179, 255, 255))
    colored |= cv2.inRange(hsv, (0, 100, 70), (9, 255, 255))
    size = cv2.countNonZero(colored)
    if size <= 3500 * scale**2:
        return False
    if fitted_cap is not None and size <= 4400 * scale**2:
        x1, y1, x2, y2 = fitted_cap.box
        ys, xs = np.nonzero(colored)
        xs += max(0, x - d)
        ys += max(0, y - d)
        return np.mean((xs >= x1) & (xs <= x2) & (ys >= y1) & (ys <= y2)) < .95
    # 受击时贴身怪的脚可能被人物挡住，仍要求普通怪名和红盖，保留蓝色与面积上限。
    return cap_label is None or size > 4000 * scale**2 or not (contact or _near_shadow(image, cap_label, scale))


def ground_distance(point, shape, scale):
    """估算两个落地点的距离，俯视时适当提高纵向权重。"""
    x, y = point
    return float(np.hypot(x - shape[1] // 2, 1.6 * (y + 55 * scale - shape[0] // 2 - 68 * scale)))


def _target_matches(image, scale, focus=None, *, under_attack=False, track=None, near_only=False,
                    recheck=False, bright_letters=False):
    """找怪与点击前复核共用名字和实体条件；复核时仅扫描名字周围的小块画面。"""
    height, width = image.shape[:2]
    side = round(80 * scale)
    top = round(90 * scale)
    bottom = height - round(125 * scale)
    if scale < 0.5 or bottom <= top or width <= side * 2:
        return []

    left, right, start, end = side, width - side, top, bottom
    # 外观补查仍限制在原扫描区。连续两帧确认的模型框才可在其上方读取靠边的完整怪名。
    # 远处小怪分数较低时多等一帧，仍要求建轨分数、完整名字和实体落点。
    extended = recheck or (track is not None and track.confidence >= .40
                           and track.hits >= (2 if track.confidence >= .50 else 3))
    if track is not None:
        if extended:
            if not clear_scene(image.shape, scale, track.box):
                return []
            left, right, start, end = 0, width, 0, height
        # 检测框覆盖身体。只检查框上方的怪名，避免把附近另一只怪的名字配给它。
        cx, cy = track.center
        rx = round(90 * scale)
        left, right = max(left, round(cx) - rx), min(right, round(cx) + rx)
        start, end = max(start, round(cy - 88 * scale)), min(end, round(cy + 15 * scale))
        if left >= right or start >= end:
            return []
    elif focus is not None:
        px, py = focus
        if recheck:
            left, right, start, end = 0, width, 0, height
        if not (left <= px < right and start <= py < end):
            return []
        rx, ry = round(82 * scale), round(34 * scale)
        left, right = max(left, px - rx), min(right, px + rx)
        start, end = max(start, py - ry), min(end, py + ry)
    elif near_only:
        # 仅处理角色周围的小块画面。保留整行怪名和描边所需的边距。
        cx, cy = width // 2, height // 2 + round(13 * scale)
        rx = round((_NEAR_RADIUS + 48) * scale)
        ry = round((_NEAR_RADIUS / 1.6 + 22) * scale)
        left, right = max(left, cx - rx), min(right, cx + rx)
        start, end = max(start, cy - ry), min(end, cy + ry)
    field = image[start:end, left:right]
    hsv = cv2.cvtColor(field, cv2.COLOR_BGR2HSV)
    # 日照草地和黄色名字会粘成一大片。仅在已有甲虫轨迹的局部复核中分离亮字，
    # 完整名称、排除巨型前缀、实体和遮挡检查继续使用原图。
    mask = (cv2.inRange(hsv, (25, 22, 205), (35, 145, 255)) if bright_letters
            else cv2.inRange(hsv, (25, 22, 172), (35, 165, 255)))
    # 排除状态栏、导航和任务列表、聊天窗口以及技能栏。
    mask[:max(0, top + round(105 * scale) - start), :max(0, side + round(275 * scale) - left)] = 0
    mask[:max(0, top + round(230 * scale) - start), max(0, width - side - round(210 * scale) - left):] = 0
    mask[max(0, bottom - round(150 * scale) - start):, :max(0, side + round(340 * scale) - left)] = 0
    mask[max(0, bottom - round(60 * scale) - start):, max(0, width - side - round(485 * scale) - left):] = 0

    dx, dy = max(2, round(2 * scale)), max(1, round(scale))
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (dx * 2 + 1, dy * 2 + 1))
    merged = cv2.dilate(mask, kernel)
    contours, _ = cv2.findContours(merged, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    candidates = []
    center_x = width // 2
    notice_radius = round(310 * scale)
    for contour in contours:
        x, y, w, h = cv2.boundingRect(contour)
        # 贴到裁剪线的残字可能正好少掉“巨型”前缀，不能当成完整普通怪名。
        if (track is not None or recheck) and (x == 0 or y == 0 or x+w == mask.shape[1] or y+h == mask.shape[0]):
            continue
        x, y, w, h = x + dx, y + dy, w - dx * 2, h - dy * 2
        # 头顶金色标记偶尔粘住怪名，只恢复能核实文字和实体的已知名字。
        trimmed = h > 14 * scale
        if trimmed:
            if h > 24 * scale or not 30 * scale <= w <= 56 * scale:
                continue
            dense = np.flatnonzero(np.count_nonzero(mask[y:y + h, x:x + w], axis=1) >= 0.12 * w)
            if not dense.size:
                continue
            y += int(dense[0])
            h = int(dense[-1] - dense[0] + 1)
        # 五字名仅放行通过完整甲虫后缀和实体核对的目标。
        if not (9 * scale <= h <= 14 * scale and 32 * scale <= w <= 65 * scale):
            continue
        letters = mask[y:y + h, x:x + w]
        letter_pixels = cv2.countNonZero(letters)
        if not 0.25 <= letter_pixels / (w * h) <= 0.76:
            continue
        name_x = left + x + w // 2
        name_y = start + y + h // 2
        if extended:
            bounds = (left+x, start+y, left+x+w, start+y+h)
            if not clear_scene(image.shape, scale, bounds):
                continue
            if (bounds[0] < side or bounds[2] > width-side or bounds[1] < top or bounds[3] > bottom):
                if trimmed or min(name_x, width - name_x) < 42 * scale or name_y < 9 * scale:
                    continue
        if track is not None:
            near_cap = (track.cls == 0
                        and ground_distance((name_x, name_y), image.shape, scale) <= _NEAR_RADIUS * scale)
            # 训练框覆盖完整身体，俯视时名字可压住框中心。用框底限制名字，
            # 随后仍须在名字下方且框内找到同类的唯一实体落点。
            if (abs(name_x - cx) > (43 if near_cap else 34) * scale
                    or name_y >= track.box[3] or cy - name_y > (74 if near_cap else 68) * scale):
                continue
        if focus is not None and (abs(name_x - px) > 2 * scale or abs(name_y - py) > 2 * scale):
            continue
        # 屏幕下方的世界公告常被分成多个短块，按整行亮字数量过滤。
        if height - name_y < 340 * scale and abs(name_x - center_x) < notice_radius:
            row_left = max(0, center_x - notice_radius)
            row = image[start + y:start + y + h, row_left:center_x + notice_radius, 1]
            if np.count_nonzero(row >= 190) > 600 * scale**2:
                continue
        label = field[y:y + h, x:x + w]
        # 名称有明显的黑色描边，排除屋顶、木板、云朵等相近颜色的纹理。
        green = label[:, :, 1]
        if cv2.mean(green, letters)[0] - cv2.mean(green, cv2.bitwise_not(letters))[0] < 55:
            continue
        small = abs(w / scale - 51) <= 4 and _is_small_bat(label)
        point = (name_x, name_y)
        kind = "蝠"
        contact = False
        fitted_cap = None
        # 未知黄字不再作为备选，避免误点玩家、城镇人物或遮挡后的巨怪。
        if not trimmed and _beetle_name(image, point, scale):
            kind = "甲虫"
            body = _beetle_center(image, point, scale, track=track)
        elif w > 55 * scale:
            continue
        elif _mushroom_name(image, point, scale):
            kind = "蘑菇"
            contact = under_attack and ground_distance(point, image.shape, scale) <= 105 * scale
            if trimmed and not contact:
                continue
            body = _mushroom_center(image, point, scale, contact=contact)
            if body is None and track is not None:
                body = _tracked_cap(image, point, scale, track)
                if body is None:
                    body = _large_cap(image, point, scale, track=track)
                    fitted_cap = track
        elif small or _bat_suffix(label, scale):
            body = _bat_center(image, point, scale, strict=trimmed)
        elif 46 * scale <= w <= 53 * scale and h >= 13 * scale:
            # 飞翼粘在文字上沿时，去掉稀疏的几行再核对蝠类名称和身体。
            body = (_bat_center(image, point, scale, strict=True)
                    if _bat_suffix(label[-round(11 * scale):], scale) else None)
        else:
            continue
        if body is None or _oversized_body(image, body, scale, cap_label=point if kind == "蘑菇" else None,
                                           contact=contact, beetle=track if kind == "甲虫" else None,
                                           fitted_cap=fitted_cap):
            continue
        candidates.append((point, body, kind))
    return candidates


def find_targets(image: np.ndarray, scale: float = 1.0, *, under_attack=False) -> list[tuple[int, int]]:
    """返回怪物名字中心坐标，优先靠近角色的目标。"""
    candidates = [point for point, _, _ in _target_matches(image, scale, under_attack=under_attack)]
    candidates.sort(key=lambda point: ground_distance(point, image.shape, scale))
    return candidates


def near_targets(image, scale=1.0, *, under_attack=False):
    """已有可用轨迹时再查身边，避免漏检的贴身怪被较远轨迹抢先。"""
    matches = _target_matches(image, scale, under_attack=under_attack, near_only=True)
    return sorted((point for point, _, _ in matches
                   if ground_distance(point, image.shape, scale) <= _NEAR_RADIUS * scale),
                  key=lambda point: ground_distance(point, image.shape, scale))


def _bat_center(
    image: np.ndarray, point: tuple[int, int], scale: float, *, strict: bool = False
) -> tuple[int, int] | None:
    x, y = point
    left = max(0, x - round(23 * scale))
    top = y + round(8 * scale)
    area = image[top:y + round(49 * scale), left:x + round(23 * scale) + 1]
    if not area.size:
        return None
    hsv = cv2.cvtColor(area, cv2.COLOR_BGR2HSV)
    if strict and cv2.countNonZero(cv2.inRange(hsv, (120, 75, 55), (150, 255, 165))) < 80 * scale**2:
        return None
    purple = _body_pixels(hsv, "蝠")
    count, _, stats, centers = cv2.connectedComponentsWithStats(purple)
    best_area = 0
    result = None
    for i in range(1, count):
        size = stats[i, cv2.CC_STAT_AREA]
        if size <= best_area or not 7 * scale**2 <= size <= 800 * scale**2:
            continue
        cx, cy = centers[i]
        if abs(left + cx - x) <= 18 * scale and 12 * scale <= top + cy - y <= 40 * scale:
            result = (round(left + cx), round(top + cy))
            best_area = size
    if result and _branches_cover(image, result, scale):
        return None
    return result


def verified_aim(
    image: np.ndarray, label: tuple[int, int], scale: float = 1.0, *, under_attack=False
) -> tuple[int, int] | None:
    """重新确认当前帧的名字和身体，再给出实体上的像素。不能确认时不得向地面补点。"""
    if label is None or not np.isfinite(scale):
        return None
    matches = _target_matches(image, scale, label, under_attack=under_attack)
    if len(matches) != 1:
        return None
    return _verified_pixel(image, matches[0], scale)


def recheck_preview(image, label, aim, cls, scale):
    """白边使模型短暂漏检时，只按新画面的同名实体复核，不使用旧框或预测坐标。"""
    matches = _target_matches(image, scale, label, recheck=True)
    if len(matches) != 1 or cls not in (0, 1, 2):
        return None
    name, _, kind = matches[0]
    if name != label or kind != ("蘑菇", "甲虫", "蝠")[cls]:
        return None
    current = _verified_pixel(image, matches[0], scale, night=True)
    if not current or np.hypot(current[0]-aim[0], current[1]-aim[1]) > 4 * scale:
        return None
    x, y = current
    d = 21 * scale
    return current if clear_scene(image.shape, scale, (x-d, y-d, x+d, y+d)) else None


def _verified_pixel(image, match, scale, *, night=False):
    name, (x, y), kind = match
    radius = round(18 * scale)
    patch = image[y - radius:y + radius + 1, x - radius:x + radius + 1]
    if patch.shape[:2] != (2 * radius + 1, 2 * radius + 1):
        return None
    hsv = cv2.cvtColor(patch, cv2.COLOR_BGR2HSV)
    pixels = _body_pixels(hsv, kind)
    if night and kind == "蘑菇":
        # 与首次寻找菌盖时使用的暗红区间一致，仍要验证足够大的连通域。
        pixels |= cv2.inRange(hsv, (0, 115, 65), (9, 255, 94))
    far = ground_distance(name, image.shape, scale) >= 350 * scale
    if far:
        # 远处的枝叶、翅尖、特效碎片不能作为追击依据。
        leaves = cv2.inRange(hsv, (76, 36, 65), (109 if kind != "甲虫" else 99, 255, 255))
        if cv2.countNonZero(leaves) > 0.18 * leaves.size:
            return None
    # 检查中心是否属于足够大的连通实体。几何中心落在缝隙时仅允许小幅移入实体。
    count, labels, stats, _ = cv2.connectedComponentsWithStats(pixels)
    if count < 2:
        return None
    minimum = (55 if far else 9) if kind == "蝠" else (130 if far else 75)
    allowed = stats[:, cv2.CC_STAT_AREA] >= minimum * scale**2
    allowed[0] = False
    valid = allowed[labels]
    side = 2 * max(1, round(3 * scale)) + 1
    density = cv2.blur(pixels, (side, side))
    valid &= density >= (120 if far else 50)
    if valid[radius, radius]:
        if (kind == "蘑菇" and density[radius, radius] < 217
                and np.count_nonzero(patch[radius-side:radius+side+1,
                                           radius-side:radius+side+1].min(axis=2) > 160) >= 10 * scale**2):
            # 人物名字或蘑菇挥拳会切开菌盖。原点仍在红色边缘时，在同一个
            # 连通域内找最近的实心位置，不越过空隙去另一块红色物体上悬停。
            core = (labels == labels[radius, radius]).astype(np.uint8)
            depth = cv2.distanceTransform(core, cv2.DIST_L2, 5)
            dense = cv2.blur(core.astype(np.float32), (side, side)) >= .85
            ys, xs = np.nonzero(dense & (depth >= 3 * scale))
            if len(xs):
                distances = (ys - radius) ** 2 + (xs - radius) ** 2
                nearest = np.argmin(distances)
                if distances[nearest] <= (6 * scale) ** 2:
                    return x + int(xs[nearest]) - radius, y + int(ys[nearest]) - radius
        return x, y
    ys, xs = np.nonzero(valid)
    if not xs.size:
        return None
    distances = (ys - radius) ** 2 + (xs - radius) ** 2
    nearest = np.argmin(distances)
    if distances[nearest] > (4 * scale) ** 2:
        return None
    return x + int(xs[nearest]) - radius, y + int(ys[nearest]) - radius


def same_body_point(image, point, aim, track, scale):
    """确认原悬停点与当前瞄准点仍在同一个实心色块中，不能跨过地面或肢体间隙。"""
    if track.cls not in (0, 1, 2) or track.confidence < .4:
        return False
    x, y = point
    dx, dy = aim[0] - x, aim[1] - y
    x1, y1, x2, y2 = track.box
    margin = max(2, round(3 * scale))
    limit = min((17 if track.cls == 0 else 8) * scale, (x2 - x1) * .32)
    if (dx*dx + dy*dy > limit*limit or not x1 + margin <= x <= x2 - margin
            or not y1 + margin <= y <= y2 - margin):
        return False
    radius = round(21 * scale)
    patch = image[y-radius:y+radius+1, x-radius:x+radius+1]
    if patch.shape[:2] != (2 * radius + 1, 2 * radius + 1):
        return False
    body = _body_pixels(cv2.cvtColor(patch, cv2.COLOR_BGR2HSV), ("蘑菇", "甲虫", "蝠")[track.cls])
    if track.cls == 0 and track.hits >= 2 and track.confidence >= .50:
        body |= cv2.inRange(cv2.cvtColor(patch, cv2.COLOR_BGR2HSV), (0, 115, 65), (9, 255, 94))
    if not body[radius, radius]:
        return False
    core = body[radius-margin:radius+margin+1, radius-margin:radius+margin+1]
    if cv2.countNonZero(core) < .75 * core.size:
        return False
    _, regions = cv2.connectedComponents(body)
    return bool(regions[radius, radius] == regions[radius+dy, radius+dx])


def tracked_aims(image, tracks, scale, *, under_attack=False):
    """检测框定位，实测身体像素定点。重叠且无法唯一匹配的目标不能发起攻击。"""
    found = {}
    ambiguous = set()
    for track in tracks:
        x1, y1, x2, y2 = track.box
        if track.cls >= 3:
            candidate = confirm_candidate(image, track, scale)
            if candidate:
                label, aim = candidate
                if label in found:
                    ambiguous.add(label)
                else:
                    found[label] = (aim, track)
            continue
        if (not 0 <= track.cls < 3 or track.confidence < .30
                or x2-x1 > 116 * scale or y2-y1 > 104 * scale):
            continue
        kind = ("蘑菇", "甲虫", "蝠")[track.cls]
        options = []
        matches = _target_matches(image, scale, track=track, under_attack=under_attack)
        if not matches and track.cls == 1 and track.hits >= 2 and track.confidence >= .40:
            matches = _target_matches(image, scale, track=track, under_attack=under_attack,
                                      bright_letters=True)
        for match in matches:
            label, (x, y), name = match
            if name != kind or not (x1 <= x <= x2 and y1 <= y <= y2):
                continue
            aim = _verified_pixel(image, match, scale)
            if aim is None and track.cls == 0 and track.hits >= 2 and track.confidence >= .50:
                aim = _verified_pixel(image, match, scale, night=True)
            if aim and x1 <= aim[0] <= x2 and y1 <= aim[1] <= y2:
                options.append((label, aim))
        if not options and track.cls == 1 and track.hits >= 2:
            dark = confirm_candidate(image, track, scale)
            if dark and not _oversized_body(image, dark[1], scale, beetle=track):
                options.append(dark)
        if len(options) == 1:
            label, aim = options[0]
            if label in found:
                old_aim, old = found[label]
                # 同一只怪有时同时生成全身框和局部框。只有类别、名字、落点都完全相同才能合并。
                if old.cls == track.cls and old_aim == aim:
                    if track.confidence > old.confidence:
                        found[label] = (aim, track)
                    continue
                ambiguous.add(label)
            found[label] = (aim, track)
    for label in ambiguous:
        found.pop(label, None)
    return found


def target_health(image: np.ndarray, scale: float = 1.0) -> float | None:
    """根据顶部目标栏读取剩余生命比例，目标栏消失时返回 None。"""
    height, width = image.shape[:2]
    if scale < 0.5 or height < 64 * scale or width < 224 * scale:
        return None
    # 顶部目标框横向居中，两条色带右偏 23 像素。利用蓝条和深色边线排除背景。
    left = width // 2 - round(64 * scale)
    right = width // 2 + round(110 * scale)
    bars = image[:round(64 * scale), left:right]
    if bars.shape[:2] != (64, 174):
        bars = cv2.resize(bars, (174, 64))
    blue, green, red = cv2.split(bars.astype(np.int16))
    mana = (blue[53:59] > 130) & (blue[53:59] - red[53:59] > 60)
    if mana.mean() < 0.35 or np.mean(green[49:52].min(axis=0) < 85) < 0.65:
        return None
    # 血条上的数值会遮挡部分红色像素，按红色端点测量，不累计整条的红色面积。
    hp_red = red[39:45]
    filled = (hp_red > 110) & (hp_red - green[39:45] > 78) & (hp_red - blue[39:45] > 55)
    visible = np.flatnonzero(filled.sum(axis=0) >= 2)
    if not visible.size:
        return 0.0
    return min(1.0, float(visible[-1] + 1) / 173)
