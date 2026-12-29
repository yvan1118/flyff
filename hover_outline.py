"""从游戏视口判断鼠标附近是否出现环绕实体的细白描边。"""

import cv2
import numpy as np

from view_edges import clear_scene


def _solid_cap(blue, green, red):
    """只接受从悬停热点连续延伸的实心红盖，排除长腿之间的地面和散点。"""
    cap = (red - green >= 40) & (red - blue >= 60)
    if not cap[10, 10] or cap[7:14, 7:14].mean() < .70:
        return False
    _, labels, stats, _ = cv2.connectedComponentsWithStats(cap.astype(np.uint8))
    return stats[labels[10, 10], cv2.CC_STAT_AREA] >= .55 * cap.size


def hover_patch(image, point, scale):
    """仅在内存保留发出悬停前的小块画面，用来扣除原有的衣服、文字和枝叶。"""
    x, y = point
    height, width = image.shape[:2]
    # 身体中心的小块必须来自实拍，只有外围用于搜索描边的部分可以缺失。
    if not .5 <= scale <= 3 or min(x, y, width-1-x, height-1-y) < round(21 * scale):
        return None
    radius = round(86 * scale)
    patch = image[max(0, y - radius):y + radius, max(0, x - radius):x + radius]
    if patch.shape[:2] != (2 * radius, 2 * radius):
        # 固定热点在中心，缺失的视口外区域用黑色占位，绝不镜像或拉伸已有轮廓。
        patch = cv2.copyMakeBorder(patch, max(0, radius-y), max(0, y+radius-height),
                                   max(0, radius-x), max(0, x+radius-width), cv2.BORDER_CONSTANT)
    mode = cv2.INTER_NEAREST if scale > 1 else cv2.INTER_LINEAR
    return cv2.resize(patch, (172, 172), interpolation=mode)


def _new_ring(before, patch, lines, on_cap):
    """只认悬停后新出现、环绕实际落点的高亮细线，不用原有亮点填补缺口。"""
    if before is None or before.shape != patch.shape:
        return False
    # 身体纹理可以移动，热点前后仍须在同色实体上，不能跨到树叶、空地或白色翅膀。
    def material(view):
        hsv = cv2.cvtColor(view[83:90, 83:90], cv2.COLOR_BGR2HSV)
        h, s, v = cv2.split(hsv)
        for kind, valid in enumerate((
            (((h <= 9) & (s >= 95)) | ((h >= 158) & (s >= 65))) & (v >= 65),
            (h >= 100) & (h <= 118) & (s >= 39) & (s <= 165) & (v >= 110),
            (h >= 110) & (h <= 151) & (s >= 35) & (v >= 36) & (v <= 193),
        ), 1):
            if valid[3, 3] and valid.mean() >= .48:
                return kind
        return 0

    body = material(patch)
    if not body or material(before) != body:
        return False
    # 排除悬停之前已存在的高亮线，避免把原有特效及亮字当成反馈。
    old = before[:, :, 1]
    prior = cv2.dilate((old >= 155).astype(np.uint8), np.ones((3, 3), np.uint8))
    fresh = lines & (prior == 0) & (cv2.subtract(patch[:, :, 1], old) > 32)
    ys, xs = np.nonzero(fresh)
    dx, dy = xs - 86, ys - 86
    radius = dx*dx + dy*dy
    ring = (radius >= 8**2) & (radius < 67**2)
    if not 110 <= ring.sum() <= 650 or ring.sum() < len(xs) * .72:
        return False
    angles = (np.arctan2(dy[ring], dx[ring]) + np.pi) * (8 / np.pi)
    bins = np.bincount(angles.astype(int).clip(0, 15), minlength=16)
    return bool((bins.min() >= 2 and np.count_nonzero(bins >= 4) >= 14)
                or (on_cap and np.count_nonzero(bins >= 5) >= 15))


def _small_body_ring(patch, lines):
    """小蝠的翅尾、暗红菌盖的手臂会拉长外框，只核对紧贴同一躯干的白边。"""
    area = patch[26:147, 26:147]
    hsv = cv2.cvtColor(area, cv2.COLOR_BGR2HSV)
    h, s, v = hsv[60, 60]
    if 110 <= h <= 151 and s >= 65 and 34 <= v <= 166:
        body = cv2.inRange(hsv, (110, 65, 34), (151, 255, 166))
        low, high, depth, radius, minimum = 130, 650, 4, 16, 38
        bat = True
    elif ((h <= 9 and s >= 95) or (h >= 158 and s >= 65)) and v >= 65:
        body = (cv2.inRange(hsv, (0, 95, 65), (9, 255, 255))
                | cv2.inRange(hsv, (158, 65, 65), (179, 255, 255)))
        low, high, depth, radius, minimum = 210, 1100, 2.75, 45, 55
        bat = False
    else:
        return False
    _, labels, stats, _ = cv2.connectedComponentsWithStats(body)
    center = labels[60, 60]
    if not center or not low <= stats[center, cv2.CC_STAT_AREA] <= high:
        return False
    core = (labels == center).astype(np.uint8)
    if not bat and core[57:64, 57:64].mean() < .85:
        return False
    if cv2.distanceTransform(core, cv2.DIST_L2, 5)[60, 60] < depth:
        return False
    # 只计围住同一躯干的细线，排除名字、邻怪及亮翅。热点离开身体立即失效。
    edge = cv2.dilate(core, np.ones((5, 5), np.uint8)) != 0
    white = (area.max(axis=2) - area.min(axis=2)) < 65
    ys, xs = np.nonzero(lines[26:147, 26:147] & white & edge)
    dx, dy = xs - 60, ys - 60
    distance = dx*dx + dy*dy
    ring = (distance >= 4**2) & (distance <= radius**2)
    if ring.sum() < minimum:
        return False
    angles = (np.arctan2(dy[ring], dx[ring]) + np.pi) * (8 / np.pi)
    bins = np.bincount(angles.astype(int).clip(0, 15), minlength=16)
    if bat:
        return np.count_nonzero(bins) >= 14
    return np.count_nonzero(bins) >= 15 and np.count_nonzero(bins >= 2) >= 10


def _body_ring(before, patch, lines):
    """只统计悬停后沿同一块浅蓝甲壳或暗红菌盖新增的白线。"""
    if before is None or before.shape != patch.shape:
        return False
    old = cv2.cvtColor(before[83:90, 83:90], cv2.COLOR_BGR2HSV)
    low, high = (100, 39, 110), (118, 165, 255)
    prior = cv2.inRange(old, low, high)
    cap = not prior[3, 3]
    if cap:
        low, high = (0, 115, 65), (9, 255, 160)
        prior = cv2.inRange(old, low, high)
    if not prior[3, 3] or cv2.countNonZero(prior) < 26:
        return False
    mask = cv2.inRange(cv2.cvtColor(patch, cv2.COLOR_BGR2HSV), low, high)
    _, labels, stats, _ = cv2.connectedComponentsWithStats(mask)
    key = labels[86, 86]
    if not key or not 190 <= stats[key, cv2.CC_STAT_AREA] <= 1900:
        return False
    core = (labels == key).astype(np.uint8)
    if core[83:90, 83:90].mean() < .55:
        return False
    if cap and (core[83:90, 83:90].mean() < .82 or cv2.distanceTransform(core, cv2.DIST_L2, 5)[86, 86] < 3):
        return False
    white = patch.max(axis=2) - patch.min(axis=2) < 65
    new = lines & white & (cv2.subtract(patch[:, :, 1], before[:, :, 1]) > 26)
    near = cv2.dilate(core, np.ones((17, 17), np.uint8)) != 0
    y, x = np.nonzero(new & near)
    x, y = x - 86, y - 86
    radius = x*x + y*y
    ring = (radius >= 5**2) & (radius <= 52**2)
    if not 110 <= ring.sum() <= 480 or ring.sum() < (.63 if cap else .68) * new.sum():
        return False
    bins = ((np.arctan2(y[ring], x[ring]) + np.pi) * (8 / np.pi)).astype(int).clip(0, 15)
    counts = np.bincount(bins, minlength=16)
    return bool(np.count_nonzero(counts >= 2) >= (14 if cap else 12)
                and counts.reshape(4, 4).sum(axis=1).min() >= 10)


def _beetle_ring(before, patch, lines, sensitivity=4, *, pale=False):
    """沿同一块甲壳验证新增白边。俯视时翅膀、腿与怪名会把轮廓截成几段。"""
    if before is None or before.shape != patch.shape:
        return False
    region = np.s_[46:127, 46:127]
    old, current = before[region], patch[region]
    shells = []
    for pic in (old, current):
        if pale:
            # 日照下甲壳偏灰，翅缝把蓝色拆成小片。仍只取比红、绿都偏蓝的真实像素。
            b, g, r = cv2.split(pic.astype(np.int16))
            mask = ((b-r >= 9) & (b-g >= 3) & (g-r >= -15) & (b >= 80)).astype(np.uint8)
        else:
            mask = cv2.inRange(cv2.cvtColor(pic, cv2.COLOR_BGR2HSV), (100, 35, 80), (124, 195, 255))
        needed = (22 if sensitivity == 5 else 28) if pale else 32
        if not mask[40, 40] or cv2.countNonZero(mask[37:44, 37:44]) < needed:
            return False
        _, labels, stats, _ = cv2.connectedComponentsWithStats(mask)
        key = labels[40, 40]
        if not 150 <= stats[key, cv2.CC_STAT_AREA] <= 1550:
            return False
        core = (labels == key).astype(np.uint8)
        if cv2.countNonZero(core[39:42, 39:42]) < (5 if pale else 9):
            return False
        if pale and np.count_nonzero((core != 0) & (b-r >= 30)) < 95:
            return False
        shells.append(core)
    prior, body = shells
    if cv2.countNonZero(body & prior) < .55 * min(cv2.countNonZero(body), cv2.countNonZero(prior)):
        return False
    # 甲虫身上的蓝色高光会随动作移动，白线须同时提高三个通道的亮度。
    blue, green, red = cv2.split(cv2.subtract(current, old))
    bright = (lines[region] & (current.max(2) - current.min(2) < 65)
              & (red > 45) & (green > 40) & (blue > 22))
    near = cv2.dilate(body, np.ones((15, 15), np.uint8)) != 0
    ys, xs = np.nonzero(bright & near)
    x, y = xs - 40, ys - 40
    radius = x*x + y*y
    ring = (radius > 4**2) & (radius <= 38**2)
    count = np.count_nonzero(ring)
    # 仅读取白线所需的数量和分布。实体、白线贴边和悬停前后的同一性始终校验。
    minimum, sectors, per_quadrant = (
        (88, 13, 9), (76, 11, 7), (64, 10, 5), (50, 8, 4), (39, 7, 2)
    )[sensitivity - 1]
    if not minimum <= count <= 255:
        return False
    # 受环境明暗影响，夜间的白边比白天暗。检查它是否紧贴甲壳边界，
    # 并要求落点处在白线包围区域内部，不能只靠头顶文字或一侧的邻怪通过。
    rim = cv2.dilate(body, np.ones((9, 9), np.uint8)) & (1 - cv2.erode(body, np.ones((3, 3), np.uint8)))
    adjacent = np.count_nonzero(rim[ys[ring], xs[ring]])
    if adjacent < (.70 if pale else .55) * count:
        return False
    angles = (np.arctan2(y[ring], x[ring]) + np.pi) * (8 / np.pi)
    bins = np.bincount(angles.astype(int).clip(0, 15), minlength=16)
    if np.count_nonzero(bins >= 2) < sectors:
        return False
    quarters = bins.reshape(4, 4).sum(axis=1)
    # 俯视时怪名会盖住一侧翅尖。只在高档且白线紧贴甲壳时允许缺少这一段。
    if (quarters.min() < per_quadrant
            and not (pale and adjacent >= .82 * count and quarters[2:].min() >= 6
                     and quarters[:2].max() >= 6)):
        return False
    hull = cv2.convexHull(np.column_stack((x[ring], y[ring])).astype(np.int32))
    return cv2.pointPolygonTest(hull, (0., 0.), True) >= 3.5


def _swing_ring(before, patch, lines):
    """俯视时手臂会把亮边推到菌盖之外。只接受原落点前后仍在同一片红盖内的整圈新白线。"""
    if before is None or before.shape != patch.shape:
        return False
    region = np.s_[45:128, 45:128]
    prior, current = before[region], patch[region]
    masks = []
    for pic in (prior, current):
        hsv = cv2.cvtColor(pic, cv2.COLOR_BGR2HSV)
        mask = cv2.inRange(hsv, (0, 86, 55), (14, 255, 255))
        mask |= cv2.inRange(hsv, (156, 86, 55), (179, 255, 255))
        if not mask[41, 41] or cv2.countNonZero(mask[39:44, 39:44]) < 16:
            return False
        _, labels, stats, _ = cv2.connectedComponentsWithStats(mask)
        key = labels[41, 41]
        if not 170 <= stats[key, cv2.CC_STAT_AREA] <= 950:
            return False
        masks.append((labels == key).astype(np.uint8))
    original, body = masks
    if cv2.countNonZero(body & original) < .48 * min(cv2.countNonZero(body), cv2.countNonZero(original)):
        return False
    # 仍用白线的亮度和细度作约束。两个通道都需变亮，旧的怪名、地面和手臂本身不算。
    fresh = (lines[region] & (current.max(2) - current.min(2) < 66)
             & (cv2.subtract(current[:, :, 1], prior[:, :, 1]) > 48)
             & (cv2.subtract(current[:, :, 0], prior[:, :, 0]) > 47))
    if np.count_nonzero(fresh) < 90:
        return False
    near = cv2.dilate(body, np.ones((33, 33), np.uint8)) != 0
    y, x = np.nonzero(fresh & near)
    x, y = x - 41, y - 41
    d = x*x + y*y
    valid = (d >= 4**2) & (d <= 33**2)
    if not 90 <= valid.sum() <= 250 or valid.sum() < .72 * fresh.sum():
        return False
    angles = (np.arctan2(y[valid], x[valid]) + np.pi) * (8 / np.pi)
    bins = np.bincount(angles.astype(int).clip(0, 15), minlength=16)
    return bool(np.count_nonzero(bins) >= 14 and np.count_nonzero(bins >= 2) >= 13
                and bins.reshape(4, 4).sum(axis=1).min() >= 12)


def _compact_ring(before, patch, lines):
    """小目标在远镜头下只有十几像素。只接受悬停前后同一躯干周围新出现的亮边。"""
    if before is None or before.shape != patch.shape:
        return False
    region = np.s_[60:113, 60:113]
    prior, current = before[region], patch[region]
    hsv = cv2.cvtColor(current, cv2.COLOR_BGR2HSV)
    old = cv2.cvtColor(prior, cv2.COLOR_BGR2HSV)
    h = hsv[26, 26, 0]
    if 108 <= h <= 153:
        def body(pic):
            return cv2.inRange(pic, (108, 53, 30), (153, 255, 191))
    elif h <= 10 or h >= 156:
        def body(pic):
            return (cv2.inRange(pic, (0, 85, 55), (10, 255, 255))
                    | cv2.inRange(pic, (156, 65, 55), (179, 255, 255)))
    else:
        return False
    mask = body(hsv)
    previous = body(old)
    if (not mask[26, 26] or not previous[26, 26]
            or min(cv2.countNonZero(m[24:29, 24:29]) for m in (mask, previous)) < 18):
        return False
    _, labels, stats, _ = cv2.connectedComponentsWithStats(mask)
    key = labels[26, 26]
    if not 88 <= stats[key, cv2.CC_STAT_AREA] <= 900:
        return False
    core = (labels == key).astype(np.uint8)
    if cv2.distanceTransform(core, cv2.DIST_L2, 5)[26, 26] < 2.:
        return False
    white = current.max(2) - current.min(2) < 66
    fresh = lines[region] & white & (cv2.subtract(current[:, :, 1], prior[:, :, 1]) > 50)
    near = cv2.dilate(core, np.ones((9, 9), np.uint8)) > 0
    y, x = np.nonzero(fresh & near)
    x, y = x - 26, y - 26
    ring = (x*x + y*y >= 3**2) & (x*x + y*y <= 21**2)
    count = int(ring.sum())
    if not 34 <= count <= 195:
        return False
    bins = np.bincount(((np.arctan2(y[ring], x[ring]) + np.pi) * (8 / np.pi)).astype(int).clip(0, 15), minlength=16)
    quadrants = bins.reshape(4, 4).sum(axis=1)
    if count < 40:
        # 红盖两侧的手臂遮住部分亮边时，要求悬停前后落点都在菌盖深处。
        # 附近其他物体的白边不能凑数。四个象限和至少十三个方向都须有新亮边。
        return bool((h <= 10 or h >= 156) and np.count_nonzero(bins) >= 13
                    and quadrants.min() >= 6 and count >= .72 * fresh.sum()
                    and cv2.distanceTransform(core, cv2.DIST_L2, 5)[26, 26] >= 3.5
                    and cv2.countNonZero(previous[24:29, 24:29]) >= 23
                    and cv2.countNonZero(mask[24:29, 24:29]) >= 23)
    return bool(np.count_nonzero(bins) >= 12 and quadrants.min() >= 4)


def _thin_outline(before, patch, scale):
    """五档识别游戏自身的一像素白线。移动、转身会改变热点颜色，不能据此否决白边。"""
    if before is None or before.shape != patch.shape:
        return False
    # 一侧的怪名、武器和帽顶不能单独触发。允许帽檐和脚下有分离的白线。
    area = np.s_[22:151, 22:151]
    old, pic = before[area], patch[area]
    low = pic.min(axis=2).astype(np.int16)
    neutral = (low >= 136) & (pic.max(axis=2) - low < 30)
    if np.count_nonzero(neutral) < 28:
        return False
    contrast = np.zeros_like(low)
    step = max(1, round(1 / scale))
    for dx, dy in ((0, step), (step, 0), (step, step), (step, -step)):
        sides = np.maximum(np.roll(low, (dy, dx), (0, 1)), np.roll(low, (-dy, -dx), (0, 1)))
        np.maximum(contrast, low - sides, out=contrast)
    mask = neutral & (contrast >= 55)
    mask[:step] = mask[-step:] = False
    mask[:, :step] = mask[:, -step:] = False
    iy, ix = np.nonzero(mask)
    if len(ix) < 28:
        return False
    # 连在一起的白线才计入同一条轮廓，不能用两个邻怪夹住中间的地面。
    _, regions = cv2.connectedComponents(cv2.dilate(mask.astype(np.uint8), np.ones((15, 15), np.uint8)))
    groups = regions[iy, ix]
    for key in np.flatnonzero(np.bincount(groups) >= 28):
        x, y = ix[groups == key], iy[groups == key]
        if len(x) > 620 or np.count_nonzero(contrast[y, x] >= 86) < 32:
            continue
        if np.count_nonzero(low[y, x] - old[y, x].min(axis=1) >= 32) < 18:
            continue
        dx, dy = x-64, y-64
        bins = np.bincount(((np.arctan2(dy, dx) + np.pi) * (6/np.pi)).astype(int) % 12)
        if np.count_nonzero(bins >= 2) < 6:
            continue
        hull = cv2.convexHull(np.column_stack((dx, dy)).astype(np.int32))
        # 帽檐、树枝遮住一侧时，只要求原落点仍在白边内，不再向内额外缩进。
        if cv2.pointPolygonTest(hull, (0., 0.), False) > 0:
            return True
    return False


def _quick_ring(before, patch, lines):
    """五档只认悬停后围住热点的新白线，不要求甲壳颜色或轮廓完整闭合。"""
    if before is None or before.shape != patch.shape:
        return False
    # 已经核实过身体。热点周围突然变成另一种颜色时，原怪可能移走了。
    core = np.s_[82:91, 82:91]
    if max(abs(a-b) for a, b in zip(cv2.mean(before[core]), cv2.mean(patch[core]))) > 56:
        return False
    area = np.s_[33:140, 33:140]
    old, current = before[area], patch[area]
    db, dg, dr = cv2.split(cv2.subtract(current, old))
    # 扣除常驻文字、亮翅和地纹。只计同时变亮的细线，排除怪名和光标中心。
    fresh = (lines[area] & (db >= 18) & (dg >= 28) & (dr >= 28)
             & (current.max(2) - current.min(2) <= 73))
    y, x = np.nonzero(fresh)
    x, y = x - 53, y - 53
    d2 = x*x + y*y
    keep = (d2 > 9**2) & (d2 < 52**2)
    x, y = x[keep], y[keep]
    if not 21 <= len(x) <= 470:
        return False
    # 允许翅膀或怪名截断一侧，但不把旁边怪物的亮边当作当前位置的反馈。
    mask = np.zeros(fresh.shape, np.uint8)
    mask[y+53, x+53] = 1
    _, ids = cv2.connectedComponents(cv2.dilate(mask, np.ones((7, 7), np.uint8)))
    groups = ids[y+53, x+53]
    for group in np.flatnonzero(np.bincount(groups) >= 21):
        xs, ys = x[groups == group], y[groups == group]
        bins = np.bincount(((np.arctan2(ys, xs) + np.pi) * (6 / np.pi)).astype(int) % 12)
        if np.count_nonzero(bins >= 2) < 5:
            continue
        hull = cv2.convexHull(np.column_stack((xs, ys)).astype(np.int32))
        if cv2.pointPolygonTest(hull, (0., 0.), True) >= 3:
            return True
    return False


def outlined(image: np.ndarray, point: tuple[int, int], scale: float = 1.0, *, before=None,
             sensitivity=4) -> bool:
    """只复核悬停反馈，怪物种类、距离和是否允许攻击由选怪逻辑负责。"""
    if point is None or image is None or image.ndim != 3 or image.shape[2] != 3 or not 0.5 <= scale <= 3:
        return False
    x, y = point
    height, width = image.shape[:2]
    if not clear_scene(image.shape, scale, (x, y, x+1, y+1)):
        return False
    patch = hover_patch(image, point, scale)
    if patch is None:
        return False
    if sensitivity == 5 and _thin_outline(before, patch, scale):
        return True
    blue, green, red = cv2.split(patch.astype(np.int16))
    # 细描边与背景混色后略偏暖。黄字偏黄，鼠标自身的白边偏蓝。
    white = ((blue >= 91) & (green >= 106) & (red >= 130)
             & (red >= blue) & (red - blue < 69) & (green - blue < 43) & (green - blue > -9))
    # 只保留至少一条轴上比左右两侧都亮的细线，排除大块白翅、衣服和背景。
    ridge = np.zeros_like(white)
    for dx, dy in ((0, 2), (2, 0), (2, 2), (2, -2)):
        sides = np.maximum(np.roll(green, (dy, dx), (0, 1)), np.roll(green, (-dy, -dx), (0, 1)))
        ridge |= green - sides > 28
    # 像素两侧都必须是真实画面，防止补黑产生高亮假边。
    radius = round(86 * scale)
    if min(x, y, width-x, height-y) < radius:
        margins = [int(np.ceil(max(0, radius-d) * 86 / radius)) + 3
                   for d in (x, y, width-x, height-y)]
        left, top, right, bottom = margins
        ridge[:, :left] = ridge[:, -right:] = False
        ridge[:top] = ridge[-bottom:] = False
    if type(sensitivity) is not int or not 1 <= sensitivity <= 5:
        sensitivity = 4
    # 所有怪物共用的白边底色和明暗对比阈值。高档仍须有清晰的真实边缘。
    offset = (25, 15, 7, 0, -10)[sensitivity - 1]
    bright = (blue >= 143 + offset) & (green >= 155 + offset) & (red >= 168 + offset)
    if (sensitivity == 5 and _quick_ring(before, patch, bright & ridge)):
        return True
    if (_small_body_ring(patch, bright & ridge) or _compact_ring(before, patch, bright & ridge)
            or _beetle_ring(before, patch, bright & ridge, sensitivity)
            or (sensitivity >= 4 and _beetle_ring(before, patch, bright & ridge, sensitivity, pale=True))
            or _swing_ring(before, patch, bright & ridge)):
        return True
    # 偶数宽的整张补丁缩放后可能偏移一个像素。单独对齐真实热点及周边颜色。
    half = round(10 * scale)
    local = image[y - half:y + half + 1, x - half:x + half + 1]
    if half != 10:
        local = cv2.resize(local, (21, 21))
    b, g, r = cv2.split(local.astype(np.int16))
    on_cap = _solid_cap(b, g, r)
    dark = (b < 35) & (g < 35) & (r < 35)
    cold = (b > 130) & (g > 125) & (r > 105) & (b > r + 5)
    cursor = dark[7:14, 7:14].sum() >= 25 and cold.sum() >= 40
    if _surrounds((white & ridge).astype(np.uint8), bright, scale, on_cap=on_cap, cursor=cursor):
        return True
    # 阳光下轮廓呈金白色，另行检查，避免把黄字和白色物体拼成一个轮廓。
    warm = ((blue >= 122) & (green >= 175) & (red >= 200) & (red - blue < 118)
            & (green - blue < 76) & (green - blue > 24) & (red - green >= 10))
    if _surrounds((warm & ridge).astype(np.uint8), bright, scale, sunny=True, on_cap=on_cap):
        return True
    return (_new_ring(before, patch, (white | warm) & bright & ridge, on_cap)
            or _body_ring(before, patch, bright & ridge))


def _surrounds(lines, bright, scale, sunny=False, on_cap=False, cursor=False):
    lines[:2] = lines[-2:] = 0
    lines[:, :2] = lines[:, -2:] = 0
    joined = cv2.dilate(lines, np.ones((9, 9), np.uint8))
    count, labels, stats, _ = cv2.connectedComponentsWithStats(joined)
    for i in range(1, count):
        left, top, w, h, _ = stats[i]
        if not (31 <= w <= 152 and 30 <= h <= 152 and 0.55 <= w / h <= 1.85):
            continue
        ys, xs = np.nonzero((labels == i) & (lines != 0))
        if len(xs) < max(65, .9 * (w + h)):
            continue
        # 真实白边存在一圈高亮线芯。小于原始分辨率时，细线会被相邻背景稀释。
        if np.count_nonzero(bright[ys, xs]) < (.68 if scale >= 1 else .18) * (w + h):
            continue
        # 仅当画面上实际存在黑色光标和蓝白边时，允许光标图案偏离真实热点。
        # 后台没有可见光标，落点在相邻地面上时必须拒绝。
        hull = cv2.convexHull(np.column_stack((xs, ys)).astype(np.int32))
        clearance = cv2.pointPolygonTest(hull, (86, 86), True)
        if clearance < (-10 if cursor else 2):
            continue
        if not cursor and not on_cap:
            # 手臂弯曲时，凸包会包住手臂和身体之间的地面。沿实际外边界扣除
            # 连通断线用的四像素膨胀，避免把这种空隙当成实体内部。
            border, _ = cv2.findContours((labels == i).astype(np.uint8), cv2.RETR_EXTERNAL,
                                         cv2.CHAIN_APPROX_SIMPLE)
            if not any(cv2.pointPolygonTest(c, (86, 86), True) > 4 for c in border):
                # 缩放导致一像素断线时，位于环内深处的落点可再核对一次闭合轮廓。
                # 紧靠肢体边缘的点不能借闭运算跨过空隙。
                if np.min((xs - 86)**2 + (ys - 86)**2) <= 8**2:
                    continue
                closed = cv2.morphologyEx((labels == i).astype(np.uint8), cv2.MORPH_CLOSE,
                                          cv2.getStructuringElement(cv2.MORPH_CROSS, (3, 3)))
                restored, _ = cv2.findContours(closed, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
                if not any(cv2.pointPolygonTest(c, (86, 86), True) > 8 for c in restored):
                    continue
        dx, dy = xs - (left + w // 2), ys - (top + h // 2)
        inner = (2 * dx / w) ** 2 + (2 * dy / h) ** 2 < .22
        # 远处蘑菇的手臂常横穿菌盖，名字也会粘在上沿。此时外框中心偏离身体，
        # 单独验证真正的悬停落点周围是否有整圈金白线芯，不能只看外框内边占比。
        small = (sunny and 40 <= w <= 78 and 35 <= h <= 78 and clearance >= 11
                 and inner.mean() < .34 and len(xs) >= 1.2 * (w + h))
        # 近身怪比远处的框大。内边被手臂分割时，必须有更高比例的亮线芯，
        # 且亮线围绕真实落点至少覆盖 16 个方向中的 14 个。
        cap = (on_cap and w >= 40 and h >= 35 and clearance >= 9
               and inner.mean() < .41 and len(xs) >= 1.15 * (w + h))
        if small or cap:
            core = bright[ys, xs]
            strength = core.mean()
            if strength >= .85:
                angles = (np.arctan2(ys[core] - 86, xs[core] - 86) + np.pi) * (8 / np.pi)
                bins = np.bincount(angles.astype(int).clip(0, 15), minlength=16)
                dense = np.count_nonzero(bins >= 3)
                if small and bins.min() >= 2 and dense >= 13:
                    return True
                if cap and strength >= .93:
                    if sunny and np.count_nonzero(bins >= 2) >= 14 and dense >= 12:
                        return True
                    # 同一只怪在不同光照下可能只出现白边。为排除名字和翅膀，
                    # 白边须从所有方向包住落点，且热点在轮廓深处。
                    if not sunny and clearance >= 13 and bins.min() >= 2 and dense >= 15:
                        return True
        # 近处蘑菇的长腿也带有描边，允许较多内边，但必须从所有方向围住落点。
        close = sunny and clearance >= 15 and len(xs) >= 1.4 * (w + h)
        if inner.mean() >= (.27 if close else .16):
            continue
        # 真描边沿实体的四周分布。文字、鼠标尖、树枝和受击数字大多只占几个方向。
        angles = (np.arctan2(dy, dx) + np.pi) * (8 / np.pi)
        bins = np.bincount(angles.astype(int).clip(0, 15), minlength=16)
        if np.count_nonzero(bins >= 2) >= (16 if close else 14):
            return True
    return False
