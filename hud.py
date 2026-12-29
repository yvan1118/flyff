"""从游戏客户区读取角色状态和增益计时，坐标以输入图像左上为原点。"""

from dataclasses import dataclass

import cv2
import numpy as np


@dataclass(frozen=True)
class Hud:
    origin: tuple[int, int]
    scale: float
    hp: float
    buffs: tuple[int, ...]
    names: tuple[str, ...] = ()


def _find_panel(frame):
    """用状态框的两条金边估算游戏视口位置和界面缩放。"""
    blue, green, red = cv2.split(frame[:560, :610].astype(np.int16))
    gold = (red > 142) & (green > 100) & (red - blue > 60) & (green - blue > 30)
    lines = cv2.morphologyEx(gold.astype(np.uint8), cv2.MORPH_CLOSE, np.ones((1, 3), np.uint8))
    lines = cv2.morphologyEx(lines, cv2.MORPH_OPEN, np.ones((1, 111), np.uint8))
    bands = [row[:4] for row in cv2.connectedComponentsWithStats(lines)[2][1:] if row[3] <= 9]
    for i, (left, top, width, height) in enumerate(bands):
        for x, y, w, h in bands[i + 1:]:
            scale = round((y + h / 2 - top - height / 2) / 104 * 40) / 40
            if not (0.7 <= scale <= 2.5 and 185 * scale < width < 230 * scale):
                continue
            if abs(w - width) > 16 * scale or abs(x - left) > 12 * scale:
                continue
            # 进一步定位两侧竖边，避免圆角和背景导致计时数字偏移一列。
            center = (left + width / 2 + x + w / 2) / 2
            columns = np.flatnonzero(gold[top:y].sum(axis=0) > 54 * scale) + 0.5
            first = columns[np.abs(columns - center + 110 * scale) < 4 * scale]
            last = columns[np.abs(columns - center - 110 * scale) < 4 * scale]
            if not first.size or not last.size:
                continue
            # 黄昏的天空、草地可能在金边外侧留下额外的亮列。只使用一对连续竖边，
            # 让上下边的间距决定哪一对最接近面板比例，避免换背景时经验统计被重置。
            if np.any(np.diff(first) > 1) or np.any(np.diff(last) > 1):
                left_runs = np.split(first, np.flatnonzero(np.diff(first) > 1) + 1)
                right_runs = np.split(last, np.flatnonzero(np.diff(last) > 1) + 1)
                first, last = min(((a, b) for a in left_runs for b in right_runs),
                                  key=lambda pair: abs(pair[1].mean() - pair[0].mean() - 220 * scale))
            scale = round(float(last.mean() - first.mean()) / 220, 2)
            ox = round((first.mean() + last.mean()) / 2 - 115 * scale)
            oy = round((top + height / 2 + y + h / 2) / 2 - 57 * scale)
            return max(0, ox), max(0, oy), scale
    return None


def _health(panel):
    # 受伤后血条末端会出现黄色残影。只计算红色，避开数字白边和黑色描边。
    blue, green, red = cv2.split(panel[37:46, 123:214].astype(np.int16))
    filled = ((red > 85) & (red - green > 62) & (red - blue > 40)).sum(axis=0) >= 3
    if not filled[:5].any():
        return 0.0
    edge = np.flatnonzero(filled)[-1] + 1
    if 15 <= edge <= 74:
        # 数字下方可能只露出少量暗红像素。
        tint = ((red - green > 15) & (blue + 10 >= green) & (red - blue > 6)).sum(axis=0)
        visible = np.flatnonzero(tint[:75] >= 3)
        if visible.size:
            edge = max(edge, visible[-1] + 1)
    return float(edge / filled.size)


# 计时数字的 6×7 明暗特征，依次为 0 至 9，每个采样点量化到 0 至 9。
_DIGITS = (
    "169995 597398 794179 795169 794178 597398 169994",
    "117981 069981 113981 113881 123981 223881 213881",
    "289984 684497 111497 213883 238831 499311 799997",
    "179995 595388 211497 217983 111188 795388 389995",
    "149952 179961 597961 876961 845961 999994 115961",
    "489996 496111 598971 698697 111188 795388 189984",
    "279995 596188 795981 799698 794179 696388 279995",
    "799986 111695 213871 316951 238812 169533 597154",
    "179995 695388 596497 279995 794188 795189 389995",
    "389984 795388 794189 599999 138579 795497 279983",
)


def _normalize(samples):
    centered = samples - samples.mean(axis=-1, keepdims=True)
    return centered / np.maximum(np.linalg.norm(centered, axis=-1, keepdims=True), 1)


# 与系统缩放后略有模糊的字形对齐。
_SAMPLES = np.array([list(row.replace(" ", "")) for row in _DIGITS], np.float32)
_GLYPHS = _normalize(np.array([
    cv2.GaussianBlur(digit.reshape(7, 6), (3, 3), 0.46, borderType=cv2.BORDER_CONSTANT).ravel()
    for digit in _SAMPLES
]))


def _timer(row):
    # 字体为变宽字形，逐位在预期位置附近搜索，首位可能贴边少一列。
    strip = np.pad(row, ((0, 0), (2, 2))).astype(np.float32)
    glyphs = np.lib.stride_tricks.sliding_window_view(strip, 6, axis=1)
    samples = glyphs.transpose(1, 0, 2).reshape(-1, 42)
    similarities = _normalize(samples) @ _GLYPHS.T
    scores = np.array([similarities[x:x + 7].max(axis=0) for x in (0, 7, 19, 26)])
    m1, m2, s1, s2 = scores.argmax(axis=1)
    if scores.max(axis=1).min() < 0.55 or s1 > 5:
        return -1
    return int(600 * m1 + 60 * m2 + 10 * s1 + s2)


_NAMES = ("高效术", "强身术", "天马行空", "命中术")
# 图标九宫格的归一化 BGR 色差，按行排列。滤除半透明图标下的场景底色。
_ICONS = _normalize(np.array([
    [-29, -7, -11, -9, -1, -17, -26, -5, -31, 5, 22, 25, 17, -8, 13, -17, -12, -26, 18, 28, 38, 8, -13, 5, 33, -5, 5],
    [-20, -3, -34, -3, 2, -15, 8, 6, -11, -29, -25, -10, 19, 23, 22, 39, 24, 22, -17, -16, 15, -19, -18, 3, 23, 7, 8],
    [-11, -10, -16, 14, 9, 6, 21, 4, -11, -25, -5, 8, 45, 24, 10, 33, 10, -5, -26, -21, -19, -36, -14, 10, -18, 3, 16],
    [-13, -4, -13, -45, 3, 16, -12, 1, -8, -13, -5, -12, 18, 5, 19, -17, -7, -21, 21, 24, 16, 52, -26, 0, 7, 9, 4],
], dtype=np.float32))


def _buff_name(icon, index):
    colors = cv2.resize(icon, (3, 3), interpolation=cv2.INTER_AREA).reshape(9, 3)
    contrast = colors - colors.mean(axis=0, dtype=np.float32)
    if contrast.std() > 5:
        scores = _ICONS @ _normalize(contrast.ravel())
        second, best = scores.argsort()[-2:]
        if scores[best] > 0.84 and scores[best] - scores[second] > 0.15:
            return _NAMES[best]
    # 即将过期时图标会闪烁，宁可只显示编号也不按行号猜测技能。
    return f"增益 {index}"


def _buffs(panel):
    if len(panel) < 175:
        return (), ()
    start = 165
    blue, green, red = cv2.split(panel[start:, :36].astype(np.int16))
    bright = (green > 135) & (green - blue > 14) & (green - red > 14)
    # 先筛选七行高的绿色文字，选出每组绿色像素最多的位置。
    totals = np.convolve(bright.sum(axis=1), np.ones(7), mode="valid")
    rows = np.flatnonzero(totals >= 65)
    times, names = [], []
    for group in np.split(rows, np.flatnonzero(np.diff(rows) > 1) + 1):
        if not len(group) or len(group) > 12:
            continue
        y = group[totals[group].argmax()]
        if y == 0 or y + 7 >= len(green):
            continue
        # 上下描边较暗、行内明暗交替，可排除草地和树木。
        digits = green[y:y + 7]
        if green[[y - 1, y + 7], :34].mean() > 98 or np.abs(np.diff(digits, axis=1)).mean() < 26:
            continue
        times.append(_timer(digits))
        icon = panel[start + y - 21:start + y - 3, 2:32]
        names.append(_buff_name(icon, len(times)))
    return tuple(times), tuple(names)


def read_hud(frame: np.ndarray) -> Hud | None:
    """读取 BGR 画面。生命值是比例，增益按从上到下排列，-1 表示读数不可靠。"""
    if frame is None or frame.ndim != 3 or frame.shape[2] != 3 or min(frame.shape[:2]) < 90:
        return None
    position = _find_panel(frame)
    if position is None:
        return None
    x, y, scale = position
    width = round(227 * scale)
    region = frame[y:y + round(620 * scale), x:x + width]
    if region.shape[1] < width or region.shape[0] < 114 * scale:
        return None
    panel = cv2.resize(region, None, fx=1 / scale, fy=1 / scale)
    # 校验三条数值条左侧的暗底金字区域，避免在非游戏窗口误操作。
    labels = panel[34:96, 81:119]
    gold = cv2.inRange(labels, (0, 95, 135), (165, 245, 255))
    if cv2.countNonZero(gold) < 140 or labels.mean() > 156:
        return None
    times, names = _buffs(panel)
    return Hud((x, y), scale, _health(panel), times, names)
