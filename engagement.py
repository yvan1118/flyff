"""把候选目标投影到启动时固定的小地图坐标系，检查追击及绕行的落点。"""

from math import hypot, isfinite


def _local(point, shape, scale, label_height):
    """返回相对角色的向右和向前位移，单位为小地图像素。"""
    height, width = shape[:2]
    x, y = point
    if (not 0 <= x < width or not 0 <= y < height or not 0.5 <= scale <= 3
            or not all(map(isfinite, (height, width, x, y, scale)))):
        return None
    # 先把名称换成落脚点，再相对画面中心下方的角色脚底计算。
    right = (x - width // 2) / scale
    ahead = (height // 2 - y) / scale + 68 - label_height
    # 实拍横向点击 155 像素，小地图移动约 2.2 像素。视野上方的同样间距
    # 对应更远的地面距离，越接近远端横向间距也越小。
    depth = ahead * scale / height
    pixels = 70 * max(0.55, 1 - 0.5 * depth)
    return right / pixels, 1.6 * ahead / pixels


def _rotate(local, forward):
    """把镜头坐标旋转到北朝上的小地图，地图横轴向右、纵轴向下。"""
    if local is None or forward is None:
        return None
    fx, fy = forward
    length = hypot(fx, fy)
    if not isfinite(length) or length == 0:
        return None
    fx, fy = fx / length, fy / length
    right, ahead = local
    return fx * ahead - fy * right, fy * ahead + fx * right


def screen_to_map(point, shape, scale, forward) -> tuple[float, float] | None:
    """从怪物名称中心估计它相对角色的小地图位移，朝向未知时返回 None。"""
    return _rotate(_local(point, shape, scale, 55), forward)


def ground_to_map(point, shape, scale, forward):
    """地面落点和怪物脚底已经位于地面，不需要补偿名称高度。"""
    return _rotate(_local(point, shape, scale, 0), forward)


def inward_target(position, destination, radius):
    """在外圈只跟随向内的目标，靠近上限时排除沿边缘横跑的怪。"""
    if destination is None or position is None:
        return False
    start = hypot(*position)
    end = hypot(*destination)
    if start < radius * .75:
        return end <= start
    travel = hypot(destination[0] - position[0], destination[1] - position[1])
    # 屏幕投影在侧面误差较大，至少一半的预计路程应当缩短起点距离。
    return end <= start - .5 * travel


def _inside(local, forward, position, radius, reserve):
    if local is None or position is None or not isfinite(radius) or radius <= 0:
        return False
    x, y = position
    current = hypot(x, y)
    if not isfinite(current) or current > radius:
        return False
    travel = hypot(*local)
    # 预留定位取整、名称高度和相机透视误差，远点的估计范围更宽。
    margin = reserve + 0.20 * travel
    if forward is None:
        # 朝向未知时按直接向圈外移动计算，不能假定目标恰好在回程方向。
        return current + travel + margin <= radius
    delta = _rotate(local, forward)
    if delta is None:
        return False
    return hypot(x + delta[0], y + delta[1]) + margin <= radius


def in_range(point, shape, scale, forward, position, radius) -> bool:
    """按怪物名称判断是否允许发起追击。position 是角色相对启动点的位移。"""
    return _inside(_local(point, shape, scale, 55), forward, position, radius, 1.35)


def ground_in_range(ground_point, shape, scale, forward, position, radius) -> bool:
    """绕行坐标已经在地面上，无需再补偿怪物名称高度。"""
    return _inside(_local(ground_point, shape, scale, 0), forward, position, radius, 1.0)
