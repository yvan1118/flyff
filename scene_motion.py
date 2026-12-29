"""比较两帧游戏画面的背景变化，供转向和卡住判断使用。"""

from typing import NamedTuple

import cv2
import numpy as np


# 把不同大小的视口都划成 20 列、10 行。只采样上方远景和人物两侧的地形，
# 避开顶部状态栏、右上小地图、中央人物、下方公告及快捷栏。
_FIELD = np.zeros((10, 20), dtype=bool)
_FIELD[1:3, 6:14] = True
_FIELD[3:7, 2:8] = True
_FIELD[3:7, 12:18] = True
_FIELD[3, 15:] = False
_FIELD[6:, 6:14] = False
_FIELD[7, 2:6] = True
_FIELD[7, 14:18] = True


class Snapshot(NamedTuple):
    """每块保留亮度、去掉局部光照的纹理及纹理强度，不持有原图。"""

    gray: np.ndarray
    detail: np.ndarray
    strength: np.ndarray
    flat_color: tuple[int, int, int] | None = None


def _tiles(channel: np.ndarray) -> np.ndarray:
    blocks = channel.reshape(10, 16, 20, 16).transpose(0, 2, 1, 3)
    return blocks[_FIELD].reshape(-1, 256)


def snapshot(image: np.ndarray) -> Snapshot:
    """输入以游戏左上角为原点的 BGR 图像。面积缩小可以抑制压缩噪点。"""
    small = cv2.resize(image, (320, 160), interpolation=cv2.INTER_AREA)
    gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY).astype(np.int16)
    detail = _tiles(gray - cv2.GaussianBlur(gray, (5, 5), 1.2))
    # 无纹理的整幅纯色画面额外保留颜色，避免不同底色转成相同灰度后被视为原地不动。
    color = None
    if not np.any(detail) and np.all(small == small[0, 0]):
        color = tuple(map(int, small[0, 0]))
    return Snapshot(_tiles(gray), detail, detail.std(axis=1, keepdims=True, dtype=np.float32), color)


def _correlations(source: Snapshot, target: Snapshot) -> np.ndarray:
    """在每块周围各试一个像素的平移，用归一化相关度比较纹理，减弱光照变化。"""
    core = source.detail.astype(np.float32).reshape(-1, 16, 16)[:, 1:-1, 1:-1]
    area = target.detail.astype(np.float32).reshape(-1, 16, 16)
    shifts = np.lib.stride_tricks.sliding_window_view(area, (14, 14), axis=(1, 2))
    dot = np.einsum("nij,nyxij->nyx", core, shifts)
    source_energy = np.einsum("nij,nij->n", core, core)
    target_energy = np.einsum("nyxij,nyxij->nyx", shifts, shifts)
    # 纹理极弱的块不能仅靠几处相同的量化噪声认定静止。
    norm = np.sqrt(source_energy[:, None, None] * target_energy)
    return dot / np.maximum(norm, 64)


def stationary(before: Snapshot, after: Snapshot) -> bool:
    """要求多数地形块在原位匹配，并排除小于缩略图一像素的整体平移。"""
    if before.flat_color is not None or after.flat_color is not None:
        return before.flat_color == after.flat_color
    if np.array_equal(before.gray, after.gray) and np.array_equal(before.detail, after.detail):
        return True
    # 双向验证，防止遮挡物在一帧中出现或消失时影响判断。
    scores = (_correlations(before, after) + _correlations(after, before)[:, ::-1, ::-1]) * 0.5
    center = scores[:, 1, 1]
    same = (center >= 0.35) & (center == scores.max(axis=(1, 2)))
    if np.count_nonzero(same) <= len(same) // 2:
        return False

    def displacement(left, right):
        # 在中心和左右两个采样点之间拟合抛物线，估计相关峰的亚像素偏移。
        curvature = 2 * center[same] - left - right
        return (right - left) / np.maximum(2 * curvature, 1e-4)

    dx = displacement(scores[same, 1, 0], scores[same, 1, 2])
    dy = displacement(scores[same, 0, 1], scores[same, 2, 1])
    return bool(np.median(np.hypot(dx, dy)) < 0.09)


def compare(before: Snapshot, after: Snapshot) -> float:
    """返回背景中明显变化的分块比例，范围为 0 到 1。不能据此确定移动方向。"""
    # 树叶等细碎纹理的轻微摆动会造成较大像素差，用分块对比度提高局部阈值。
    # 平缓斜坡的纹理较弱，保留较低的阈值，同时过滤量化噪点。
    threshold = np.maximum(3, 0.45 * (before.strength + after.strength))
    changed = np.abs(before.detail - after.detail) >= threshold
    changed |= np.abs(before.gray - after.gray) >= 26
    # 每块有超过四分之一的像素改变才计入，避免名字飘动或单只怪物经过的干扰。
    return float(np.mean(np.count_nonzero(changed, axis=1) > 64))
