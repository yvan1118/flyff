"""按期望方向寻找短距离巡逻落脚点。只在已识别的泥土或草地上尝试。"""

from math import atan2, cos, hypot, isfinite, radians, sin

import cv2
import numpy as np

from targets import find_targets


_CENTER = 220
_MAX_STEP = 195


def _ground_mask(patch: np.ndarray, *, guided=False) -> np.ndarray:
    # 草地和土路以黄绿、黄褐色为主。排除水、阴影深处、灰色岩面、树冠和亮色文字。
    hsv = cv2.cvtColor(patch, cv2.COLOR_BGR2HSV)
    earthy = cv2.inRange(hsv, (13, 91, 56), (68, 250, 218))
    # 高饱和度的橙褐色常见于树干和屋顶。
    earthy[cv2.inRange(hsv, (13, 194, 0), (24, 255, 255)) != 0] = 0
    gray = cv2.cvtColor(patch, cv2.COLOR_BGR2GRAY).astype(np.float32)
    size = (15, 15)
    mean = cv2.blur(gray, size)
    variance = cv2.blur(gray * gray, size) - mean * mean
    detail = cv2.absdiff(gray, cv2.GaussianBlur(gray, (3, 3), 0.8))
    # 同色树干、墙体常有明显的明暗边界，叶片和岩石的细节比平地复杂。
    texture = cv2.blur(detail, size)
    saturation = cv2.blur(hsv[:, :, 1], size)
    ground = ((cv2.blur(earthy, size) >= 235) & (variance < 19**2)
              & (texture < 6) & (saturation > 101))
    if guided:
        # 拉远镜头后草叶纹理更密。仅在整片黄绿草地内补认细碎斑点，
        # 岩岸、水面、暗影和树冠仍须排除，不用膨胀填平横穿路线的障碍。
        grass = cv2.inRange(hsv, (26, 145, 28), (48, 249, 210))
        # 夜间亮度会减半，容许草叶中间的暗点，但不能放行整片深色或纯色。
        ground |= ((cv2.blur(grass, size) >= 235) & (mean >= 43)
                   & (variance > 3**2) & (variance < 25**2)
                   & (texture < 9) & (saturation > 165))
    # 傍晚整片土路会变暗、偏红。仅在这类颜色占据多数时补认暗处的细纹理，
    # 避免把白天地面的局部阴影、纯色面板和粗糙墙体也当成路。
    dusk = cv2.inRange(hsv, (7, 56, 56), (18, 141, 126))
    if cv2.countNonZero(dusk) > dusk.size * 0.57:
        ground |= ((cv2.blur(dusk, size) >= 225) & (variance > 2**2) & (variance < 12**2)
                   & (texture < 3.5) & (saturation > 72))
    return ground


def _route_clear(clear: np.ndarray, px: int, py: int, retreat=False) -> bool:
    """检查落脚点的余量及沿途障碍，距离均相对于角色脚下。"""
    c = _CENTER
    if (abs(px) < 44 and -128 < py < 24) or clear[c + py, c + px] < 13:
        return False
    # 角色和翅膀会遮住脚下地面，在遮挡处检查两侧，避免跨过横贯画面的障碍。
    length = hypot(px, py)
    # 贴身时角色和巨怪的特效会盖住脚下，只在已验证远离巨怪的方向放宽起步遮挡。
    route = np.arange(69 if retreat else 30, length, 4) / length
    xs, ys = np.rint(px * route).astype(int), np.rint(py * route).astype(int)
    body = (abs(xs) < 31) & (ys > -115) & (ys < 18)
    wings = (ys >= -90) & (ys < -43)
    body |= (abs(xs) < 68) & wings
    if np.any(clear[c + ys[~body], c + xs[~body]] < 4):
        return False
    side = np.where(wings[body], 78, 44)
    rows = c + ys[body]
    return not np.any((clear[rows, c - side] < 4) & (clear[rows, c + side] < 4))


def ground_point(image: np.ndarray, scale: float, direction: tuple[float, float],
                 step: float, *, retreat=False, permit=None, guided=False) -> tuple[int, int] | None:
    """返回游戏画面中的落脚点。方向以右、下为正，步长按界面缩放前的像素计。"""
    height, width = image.shape[:2]
    dx, dy = direction
    if (not all(map(isfinite, (scale, dx, dy, step))) or not 0.6 <= scale <= 2.5
            or step < 90 or not hypot(dx, dy) or width < 800 * scale or height < 485 * scale):
        return None
    cx, cy = width // 2, height // 2 + round(68 * scale)
    # 统一到基准像素。画面外填黑，确保边界外的区域不会被识别成地面。
    c = _CENTER
    transform = np.float32([[scale, 0, cx - scale * c], [0, scale, cy - scale * c]])
    patch = cv2.warpAffine(image, transform, (2 * c + 1, 2 * c + 1),
                           flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP)
    ground = _ground_mask(patch, guided=guided).astype(np.uint8)
    # 大片枝叶、建筑遮挡人物时，缺乏判断附近地形的依据。
    if ground[c - 76:c + 76, c - 100:c + 100].mean() < (0.30 if retreat else 0.47):
        return None
    # 脚下附近有怪物时，名称和身体都要避开。
    for x, y in find_targets(image, scale):
        pos = (c + round((x - cx) / scale), c + round((y - cy) / scale))
        cv2.circle(ground, (pos[0], pos[1] + 26), 50, 0, -1)

    clear = cv2.distanceTransform(ground, cv2.DIST_L2, 3)
    angle = atan2(dy, dx)
    radius = min(step, _MAX_STEP)
    offsets = (0, 10, -10, 20, -20, 27, -27, 34, -34)
    if guided:
        # 短按前进不能斜走，也不能用缩短的落点替代整段通行检查。
        offsets = (0,)
    if retreat:
        offsets += (43, -43, 52, -52, 61, -61, 72, -72, 80, -80)
    for offset in offsets:
        ux, uy = cos(angle + radians(offset)), sin(angle + radians(offset))
        # 纵向受俯视透视压缩，沿当前射线缩短距离，避免额外偏转。
        reach = radius / hypot(ux, uy / 0.70)
        for ratio in ((1.0,) if guided else (1.0, 0.89, 0.79)):
            rx, ry = int(ux * reach * ratio * scale), int(uy * reach * ratio * scale)
            if dx * rx + dy * ry < cos(radians(81 if retreat else 35)) * hypot(dx, dy) * hypot(rx, ry):
                continue
            x, y = cx + rx, cy + ry
            # 排除快捷栏、聊天区、右侧任务列表及地图。
            if not (96 * scale < x < width - 96 * scale and 155 * scale < y < height - 148 * scale):
                continue
            if (x < 420 * scale and y > height - 265 * scale
                    or x > width - 295 * scale and y < 330 * scale
                    or x > width - 550 * scale and y > height - 200 * scale):
                continue
            if (_route_clear(clear, round(rx / scale), round(ry / scale), retreat)
                    and (permit is None or permit((x, y)))):
                return x, y
    return None
