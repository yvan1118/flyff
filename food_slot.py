"""按游戏视口定位快捷栏，只有确认空格底色时才报告空栏。"""

import cv2
import numpy as np


def _grid():
    # 十格的左右边线间距为 33 像素，每隔 36 像素重复。
    grid = np.zeros((51, 358), np.float32)
    grid[:2] = grid[-2:] = 1
    grid[8:42, ::36] = grid[8:42, 33::36] = 1
    grid[8, :] = grid[41, :] = 1
    for x in range(13, 358, 36):
        grid[8, x:x + 8] = 0
    return grid


_GRID = _grid()


# 右下角两行的每格都标有组合键。每行七个整数分别是键名前缀的七行笔画，
# 每行只取前 23 个像素，避开不同数字。不能用高度推测前缀，以免点错折叠的快捷栏。
_PREFIXES = {
    "Ctrl": (0x3C4020, 0x464020, 0x40E721, 0x004421, 0x404427, 0x464421, 0x3C6421),
    "Alt": (0x061200, 0x071200, 0x051708, 0x0D1208, 0x0F923E, 0x089208, 0x189308),
}


def _combo_grid(rows):
    grid = np.zeros((9, 358), np.float32)
    text = (np.array(rows)[:, None] >> np.arange(22, -1, -1)) & 1
    for x in range(0, 358, 36):
        grid[1:8, x+1:x+24] = text
        grid[1:, x] = grid[1:, x+33] = 1
    return grid


_COMBO_GRIDS = {name: _combo_grid(rows) for name, rows in _PREFIXES.items()}


def _combo_slot(image, scale, key):
    if (not isinstance(key, str) or image is None or image.ndim != 3
            or image.shape[2] != 3 or not .6 <= scale <= 3):
        return None
    prefix, _, digit = key.partition("+")
    if prefix not in _COMBO_GRIDS or len(digit) != 1 or digit not in "1234567890":
        return None
    width, height = round(580 * scale), round(170 * scale)
    if image.shape[1] < width or image.shape[0] < height:
        return None
    # 在标准尺寸中搜索整行的文字和分隔线。窗口补边可能使整行略向左上平移。
    area = cv2.resize(image[-height:, -width:], (580, 170))
    y0 = 27 if prefix == "Ctrl" else 67
    grid = _COMBO_GRIDS[prefix]
    strip = area[y0-27:y0+15, 39:432, 1].astype(np.float32)
    scores = cv2.matchTemplate(strip, grid, cv2.TM_CCOEFF_NORMED)
    _, peak, _, (x, y) = cv2.minMaxLoc(scores)
    if peak < .34:
        return None
    x += 39 + 36 * "1234567890".index(digit)
    y += y0 - 27
    tile = area[y:y+34, x:x+34].astype(np.float32)
    # 单独复核指定格的前缀、左右金边和底边。整行匹配不能替代局部遮挡检查。
    blue, green, red = cv2.split(tile)
    label = cv2.matchTemplate(green[:9, :25], grid[1:8, 1:24], cv2.TM_CCOEFF_NORMED)
    if (label.max() < .42 or green[9:32, [0, 33]].mean(axis=0).min() < 60
            or (red-blue)[9:32, [0, 33]].mean(axis=0).min() < 19
            or green[33, 1:33].mean() < 64):
        return None
    point = (image.shape[1] - width + round((x+17) * width/580),
             image.shape[0] - height + round((y+17) * height/170))
    return point, tile[10:30, 4:30]


def combo_slot(image: np.ndarray, scale: float, key: str) -> tuple[tuple[int, int], bool] | None:
    """一次识别返回组合栏格心和空格状态。无法确认时不返回坐标。"""
    result = _combo_slot(image, scale, key)
    if result is None:
        return None
    point, tile = result
    # 组合栏比数字栏更透明，城镇中可能透出浅色地面。仅在低纹理时判为空。
    variation = tile.std(axis=(0, 1))
    if variation.max() < 2 or tile.mean() <= 12:
        return None
    empty = (tile.mean() < 86 and variation.max() < 21
             and variation[1] > 2 and tile.max() < 120)
    return point, bool(empty)


def slot_point(image: np.ndarray, scale: float, key: str) -> tuple[int, int] | None:
    """根据游戏视口实图定位组合栏格心。任何位置或键名不明的情况都拒绝投递。"""
    result = combo_slot(image, scale, key)
    return result[0] if result is not None else None


def empty_slot(image: np.ndarray, scale: float, key: str) -> bool:
    """输入为游戏视口。无法确认、图标暗淡或被遮挡时返回 False。"""
    if isinstance(key, str) and "+" in key:
        result = combo_slot(image, scale, key)
        return result is not None and result[1]
    if (not isinstance(key, str) or len(key) != 1 or key not in "1234567890"
            or image is None or image.ndim != 3 or image.shape[2] != 3
            or not 0.6 <= scale <= 3):
        return False
    width, height = round(680 * scale), round(100 * scale)
    if image.shape[1] < width or image.shape[0] < height:
        return False
    # 搜索右下角，避开上层的组合键栏，并允许最大化窗口的补边。
    area = cv2.resize(image[-height:, -width:], (680, 100))
    scores = cv2.matchTemplate(area[:, :430, 1].astype(np.float32), _GRID, cv2.TM_CCOEFF_NORMED)
    _, peak, _, (x, y) = cv2.minMaxLoc(scores)
    if peak < 0.50 or not 8 <= y <= 39 or not 18 <= x <= 52:
        return False
    bar = area[y:y + 51, x:x + 358].astype(np.float32)
    # 额外核验上下金边和所有分隔线，防止把黑色面板当成空格。
    blue, green, red = cv2.split(bar)
    if np.mean((red - blue)[_GRID != 0]) < 25:
        return False
    if np.min(green[11:39, ::36].mean(axis=0)) < 75:
        return False
    start = 36 * "1234567890".index(key)
    slot = bar[12:38, start + 4:start + 30]
    # 空栏半透明，城镇红地毯会拉大红蓝通道间的差异。逐通道测量格内纹理，
    # 避免把均匀的底色当成图标。
    variation = slot.std(axis=(0, 1))
    return bool(12 < slot.mean() < 58 and variation.max() < 15
                and variation[1] > 2 and slot.max() < 96)
