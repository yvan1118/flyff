"""用北朝上的小地图估计角色相对锚点的位移。右、下为正，单位为原始界面像素。"""

from dataclasses import dataclass
import math

import cv2
import numpy as np


@dataclass(frozen=True, eq=False)
class Map:
    gradient: np.ndarray
    power: np.ndarray
    mask: np.ndarray
    dots: tuple[tuple[int, int], ...] = ()
    crop: np.ndarray | None = None


def _circle():
    # 圆框外沿为亮金色，内沿和外沿两侧为深色。响应为两种区域的平均亮度差。
    y, x = np.ogrid[-88:89, -88:88]
    r = np.hypot(x + 0.5, y)
    gold = np.abs(r - 85.6) < 0.8
    dark = (np.abs(r - 75.5) < 0.9) | (np.abs(r - 83.8) < 0.7) | (np.abs(r - 87.8) < 0.7)
    return (gold / gold.sum() - dark / dark.sum()).astype(np.float32)


_RING = _circle()
_Y, _X = np.ogrid[-72:73, -72:72]
_RADIUS = np.hypot(_X + 0.5, _Y)
_VALID = (_RADIUS >= 18) & (_RADIUS <= 69)


def _dots(crop, scale, *, rounded=False):
    """按距离提取橙点。只给寻怪补认圆角标记，巨怪避险仍使用原有严格条件。"""
    colors = crop.astype(np.float32)
    if scale != 1:
        # 抵消缩放带来的轮廓模糊。颜色和四边对比要求不变。
        colors += 1.2 * (colors - cv2.GaussianBlur(colors, (3, 3), 0.75))
    blue, green, red = cv2.split(colors)
    # 标记约为 5×5，至少 13 个边缘像素为橙色，中心须比四边都亮。
    orange = ((red > 205) & (red - green > 27) & (red - blue > 128)
              & (green >= 145) & (green <= 205))
    outline = np.ones((5, 5), np.float32)
    outline[1:4, 1:4] = 0
    count = cv2.filter2D(orange.astype(np.float32), -1, outline)
    horizontal = cv2.blur(green, (3, 1))
    vertical = cv2.blur(green, (1, 3))
    edges = np.maximum.reduce([np.roll(horizontal, 2, 0), np.roll(horizontal, -2, 0),
                               np.roll(vertical, 2, 1), np.roll(vertical, -2, 1)])
    contrast = green - edges
    # 配准转向前后的箭头，旋转轴在圆心下方约 5 像素。
    distance = np.hypot(_X, _Y - 5)
    # 近点与箭头可能相交。整块 5×5 都须为暖色，灰白箭头、深色遮挡一律排除。
    warm = (red > 198) & (green >= 138) & (red - blue >= 94) & (red - green >= 14)
    clear = cv2.erode(warm.astype(np.uint8), np.ones((5, 5), np.uint8)) != 0
    nearby = ((distance >= 6) & clear & (count >= 14) & (contrast >= 28)
              & (red > 244) & (green >= 210))
    border = count >= 13
    if rounded:
        # 实拍的圆角点恰好缺四个角。四边中间各三点必须全在，且亮芯明显，
        # 不把仅有两边的线条、箭头旁的残缺标记或整块橙色当作导航依据。
        outline[::4, ::4] = 0
        sides = cv2.filter2D(orange.astype(np.float32), -1, outline)
        border |= (distance >= 10) & (sides >= 12) & (contrast > 35)
    centers = (((distance >= 10) | nearby) & (_RADIUS < 66) & border & (contrast > 21)
               & (red > 233) & (green > 194) & (blue < 150))
    score = np.where(centers, contrast + count, 0)
    peaks = (score == cv2.dilate(score, np.ones((5, 5), np.uint8))) & centers
    ys, xs = np.nonzero(peaks)
    result = []
    for i in np.argsort(distance[ys, xs]):
        x, y = int(xs[i]), int(ys[i])
        if peaks[y, x]:
            result.append((x - 72, y - 77))
            peaks[y - 2:y + 3, x - 2:x + 3] = False
    return tuple(result)


def _map_crop(image: np.ndarray, scale: float) -> np.ndarray | None:
    """从游戏画面右上方寻找小地图。按圆框定位，兼容右侧的窗口补边。"""
    if image is None or image.ndim != 3 or image.shape[2] != 3 or not 0.6 <= scale <= 3:
        return None
    size = round(210 * scale)
    if min(image.shape[:2]) < size:
        return None
    area = cv2.resize(image[:size, -size:], (210, 210))
    scores = cv2.matchTemplate(area[21:206, 8:, 2].astype(np.float32), _RING, cv2.TM_CCORR)
    _, peak, _, (x, y) = cv2.minMaxLoc(scores)
    if peak < 50 or not 0 < x < scores.shape[1] - 1 or not 0 < y < scores.shape[0] - 1:
        return None

    # 缩放后的边框峰值可能落在两个像素之间，沿各轴做抛物线插值。
    def refine(a, b):
        return float(0.5 * (b - a) / max(2 * peak - a - b, 1))

    cx = x + 8 + 87.5 + refine(scores[y, x - 1], scores[y, x + 1])
    cy = y + 21 + 88 + refine(scores[y - 1, x], scores[y + 1, x])
    # 从原图一次性取样。先缩放再插值会抹掉宽度仅为一像素的橙色边缘。
    ratio = size / 210
    transform = np.array([[ratio, 0, (cx - 71) * ratio - 0.5],
                          [0, ratio, (cy - 71.5) * ratio - 0.5]], np.float32)
    return cv2.warpAffine(image[:size, -size:], transform, (144, 145),
                          flags=cv2.WARP_INVERSE_MAP | cv2.INTER_CUBIC)


def map_visible(image: np.ndarray, scale: float) -> bool:
    """区分小地图完全消失和圆框仍在但地形暂时太少。"""
    return _map_crop(image, scale) is not None


def read_dots(image: np.ndarray, scale: float) -> tuple[tuple[int, int], ...]:
    """仅凭圆框读取候选方向，地形单一时也可使用，不能据此判断位移。"""
    crop = _map_crop(image, scale)
    return () if crop is None else _dots(crop, scale, rounded=True)


def take_map(image: np.ndarray, scale: float) -> Map | None:
    """提取地形特征及候选方向，位移是否可信由 offset 独立判断。"""
    crop = _map_crop(image, scale)
    if crop is None:
        return None
    blue, green, red = cv2.split(crop.astype(np.float32))
    # 去掉黄橙色怪物点、蓝紫图标、中心箭头和时钟、边框等固定界面。
    orange = (red > 215) & (red - green > 35) & (red - blue > 150) & (green > 155)
    icons = (blue - red > 90) | ((blue > 140) & (green < 135))
    moving = cv2.dilate((orange | icons).astype(np.uint8), np.ones((7, 7), np.uint8))
    mask = (_VALID & (moving == 0)).astype(np.float32)
    # 道路、草地与河岸在蓝绿通道对比明显，先平滑以降低压缩和缩放噪声。
    terrain = cv2.GaussianBlur((blue + green) * 0.5, (9, 9), 1.3)
    dx = cv2.Sobel(terrain, cv2.CV_32F, 1, 0, scale=0.125)
    dy = cv2.Sobel(terrain, cv2.CV_32F, 0, 1, scale=0.125)
    magnitude = cv2.magnitude(dx, dy)
    weight = mask * (magnitude >= 5) * (18 / np.maximum(magnitude, 18))
    gradient = cv2.merge((dx * weight, dy * weight))
    power = (dx * dx + dy * dy) * weight * weight
    if np.count_nonzero(power) < 350:
        return None
    return Map(gradient, power, mask, _dots(crop, scale, rounded=True), crop)


def _scores(anchor, current, pad, minimum=35000):
    def correlate(a, b):
        padded = cv2.copyMakeBorder(a, pad, pad, pad, pad, cv2.BORDER_CONSTANT)
        return cv2.matchTemplate(padded, b, cv2.TM_CCORR)

    # 对每个候选偏移只用两侧的有效重叠区归一化，避免把未移动的圆框当成地形。
    dot = correlate(anchor.gradient, current.gradient)
    a = correlate(anchor.power, current.mask)
    b = correlate(anchor.mask, current.power)
    score = dot / np.sqrt(np.maximum(a, 1) * np.maximum(b, 1))
    score[(a < minimum) | (b < minimum)] = 0
    return score


def offset(anchor: Map | None, current: Map | None, max_radius=40) -> tuple[int, int] | None:
    """匹配静态地形。搜索半径为 0～64，超距或存在多个近似匹配时拒绝定位。"""
    if anchor is None or current is None or not 0 <= max_radius <= 64:
        return None
    return _match(anchor, current, max_radius, 35000, .68, .13)


def fragment_offset(anchor, current):
    """只供多张参考图交叉核对。草地边缘被标记遮住时，提高相似度与唯一性要求。"""
    if not isinstance(anchor, Map) or not isinstance(current, Map):
        return None
    return _match(anchor, current, 40, 20000, .91, .18)


def _match(anchor, current, max_radius, minimum, similarity, gap):
    pad = math.ceil(max_radius) + 4
    score = _scores(anchor, current, pad, minimum)
    _, best, _, (x, y) = cv2.minMaxLoc(score)
    dx, dy = x - pad, y - pad
    if best < similarity or math.hypot(dx, dy) > max_radius:
        return None
    # 同一峰周围的相邻像素不参与次优峰比较。
    score[y - 3:y + 4, x - 3:x + 4] = 0
    if score.max() > best - gap:
        return None
    # 当前图像在锚点上匹配到的位置已经是地图平移量的反向。
    return dx, dy


@dataclass(frozen=True, eq=False)
class _Road:
    terrain: Map
    light: np.ndarray
    edge: np.ndarray


def _road(sample):
    """仅保留黄土地与褐色道路交界。笔直平行的路沿无法确定纵向位置。"""
    blue, green, red = cv2.split(sample.crop.astype(np.float32))
    palette = ((np.abs(green - blue - 80) < 13) & (np.abs(red - 0.7 * green - 93) < 13)
               & (green >= 136) & (green <= 231))
    orange = ((red > 205) & (red - green > 27) & (red - blue > 130)
              & (green > 145) & (green < 205))
    valid = (sample.mask != 0) & (cv2.erode(palette.astype(np.uint8), np.ones((3, 3), np.uint8)) != 0)
    valid &= cv2.dilate(orange.astype(np.uint8), np.ones((9, 9), np.uint8)) == 0
    edge = valid & (sample.power > 40)
    # 靠近大块空地时，圆框内可能只剩一小段弯曲路沿。保留短路沿，
    # 仍要求梯度方向有变化，并在匹配时复查像素误差和其他可能的位置。
    if np.count_nonzero(edge) < 180:
        return None
    # 梯度方向需要有足够的变化，避免只靠压缩噪声沿直路定位。
    terrain = Map(sample.gradient * valid[..., None], sample.power * valid, valid.astype(np.float32))
    vectors = cv2.GaussianBlur(terrain.gradient, (17, 17), 2.8)[edge]
    minor, major = np.linalg.eigvalsh(vectors.T @ vectors)
    if minor < 0.002 * major or major <= 0:
        return None
    return _Road(terrain, (blue + green) * 0.5, edge)


def _road_error(anchor, current, dx, dy):
    """逐像素比较重叠区内的路沿轮廓，不比较图标或遮罩本身。"""
    h, w = anchor.light.shape
    a = np.s_[max(dy, 0):h + min(dy, 0), max(dx, 0):w + min(dx, 0)]
    b = np.s_[max(-dy, 0):h - max(dy, 0), max(-dx, 0):w - max(dx, 0)]
    keep = ((anchor.terrain.mask[a] != 0) & (current.terrain.mask[b] != 0)
            & (anchor.edge[a] | current.edge[b]))
    if np.count_nonzero(keep) < 135:
        return math.inf
    delta = np.minimum(np.abs(anchor.light[a][keep] - current.light[b][keep]), 20)
    return float(np.sqrt(np.mean(delta * delta)))


def restricted_offset(anchor: Map | None, current: Map | None, max_radius=40) -> tuple[int, int] | None:
    """限制追击范围时使用。常规定位失败后，仅接受能唯一对齐的静态路沿。"""
    result = offset(anchor, current, max_radius)
    if result is not None or anchor is None or current is None:
        return result
    if anchor.crop is None or current.crop is None or not 0 <= max_radius <= 64:
        return None
    a, b = _road(anchor), _road(current)
    if a is None or b is None:
        return None
    # 即使允许活动的半径很小，也要检查边界以外是否存在同样可信的解。
    pad = max(40, math.ceil(max_radius)) + 4
    score = _scores(a.terrain, b.terrain, pad, minimum=12000)
    _, peak, _, (x, y) = cv2.minMaxLoc(score)
    dx, dy = x - pad, y - pad
    short = min(np.count_nonzero(a.edge), np.count_nonzero(b.edge)) < 450
    if peak < (0.98 if short else 0.97) or math.hypot(dx, dy) > max_radius:
        return None
    error = _road_error(a, b, dx, dy)
    if error > 3.6:
        return None
    # 因地形像素取整，短路沿附近的小偏移可能有相近的误差。
    # 近邻也必须分出优劣，对远端的重复道路仍保持原来的误差间隔。
    score[y, x] = 0
    for row, col in zip(*np.nonzero(score >= 0.88)):
        gap = 0.54 if (row-y)**2 + (col-x)**2 <= 5 else 1.2
        if _road_error(a, b, int(col) - pad, int(row) - pad) < error + gap:
            return None
    return dx, dy
