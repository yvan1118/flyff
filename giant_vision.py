"""仅凭游戏画面识别巨型怪物，坐标以裁好浏览器边框的视口为准。"""

import cv2
import numpy as np


# 名字前两个字“巨型”的二值笔画，每行二十四位。与后面的具体怪名无关。
_STROKES = bytes.fromhex(
    "000fcc ff87bc c007bc ff1ffc 8107bc 810d8c 8118d8 ff0ffc c000c0 ff80c0 001ffe"
)
_PREFIX = np.unpackbits(np.frombuffer(_STROKES, dtype=np.uint8)).reshape(11, 24)
_PREFIX = cv2.GaussianBlur(_PREFIX.astype(np.float32), (3, 3), 0.65)


def _mask_hud(mask, scale):
    """去除玩家状态、目标框、右侧任务、聊天框和快捷栏。"""
    mask[:round(85 * scale)] = 0
    mask[:round(145 * scale), :round(355 * scale)] = 0
    # 任务栏比小地图宽。在两者左边界之间，巨怪有时会露出完整名称和菌盖。
    split = round(224 * scale)
    mask[:split, -round(210 * scale):] = 0
    mask[split:round(350 * scale), -round(265 * scale):] = 0
    mask[-round(105 * scale):] = 0
    mask[-round(265 * scale):, :round(410 * scale)] = 0
    mask[-round(160 * scale):, -round(510 * scale):] = 0


def _giant_prefix(patch):
    """按同一采样位置核对两个字，防止把普通怪名左侧的草地当成“巨”。"""
    for i, j in ((0, 0), (0, 1), (1, 0), (1, 1)):
        view = patch[i::2, j::2]
        scores = cv2.matchTemplate(view, _PREFIX, cv2.TM_CCOEFF_NORMED)
        _, peak, _, (x, y) = cv2.minMaxLoc(scores)
        if peak < .64:
            continue
        # 名称轮廓从第 16 列开始。若首字大半落在轮廓外，可能是断开的“巨”，
        # 也可能只是把“象”或“迪”匹配成了第二个字。此时要求首字本身有证据。
        if x < 10:
            first = view[y:y + 11, x:x + 11]
            if cv2.matchTemplate(first, _PREFIX[:, :11], cv2.TM_CCOEFF_NORMED)[0, 0] < .64:
                continue
        return True
    return False


def _names(image, hsv, scale):
    yellow = cv2.inRange(hsv, (25, 22, 172), (35, 165, 255))
    _mask_hud(yellow, scale)
    dx, dy = max(2, round(2 * scale)), max(1, round(scale))
    kernel = np.ones((2 * dy + 1, 2 * dx + 1), np.uint8)
    contours, _ = cv2.findContours(cv2.dilate(yellow, kernel), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    for contour in contours:
        x, y, w, h = cv2.boundingRect(contour)
        x, y, w, h = x + dx, y + dy, w - 2 * dx, h - 2 * dy
        if not (8 * scale <= h <= 16 * scale and 20 * scale <= w <= 149 * scale):
            continue
        # 伤害数字可能盖住后半段名字。向左多看一个字，兼容“巨”字单独断开。
        patch = image[y - round(3 * scale):y + round(14 * scale),
                      max(0, x - round(16 * scale)):x + round(27 * scale), 1]
        if not patch.size:
            continue
        patch = cv2.resize(patch, (86, 34), interpolation=cv2.INTER_LINEAR).astype(np.float32)
        patch = cv2.GaussianBlur(patch, (5, 5), 0.9)
        # 四种采样起点可减轻缩放后的半像素偏移。
        if _giant_prefix(patch):
            yield x + (w // 2 if w >= 38 * scale else round(30 * scale)), y + h // 2


def _caps(hsv, scale):
    """按蓝色菌盖的连通面积和色调识别实体。名字完全被挡时要求更强的证据。"""
    blue = cv2.inRange(hsv, (108, 110, 45), (137, 255, 255))
    _mask_hud(blue, scale)
    width = max(1, round(2 * scale)) * 2 + 1
    merged = cv2.morphologyEx(blue, cv2.MORPH_CLOSE, np.ones((width, width), np.uint8))
    contours, _ = cv2.findContours(merged, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    for contour in contours:
        x, y, w, h = cv2.boundingRect(contour)
        if not (36 * scale <= w <= 260 * scale and 28 * scale <= h <= 220 * scale
                and 0.65 <= w / h <= 2.4):
            continue
        pixels = hsv[y:y + h, x:x + w]
        count = cv2.countNonZero(blue[y:y + h, x:x + w])
        if count < 460 * scale**2 or count < 0.23 * w * h:
            continue
        # 深蓝亮度、植被斑纹和暖色肢体能区分城镇的发光蓝布与蓝色屋顶。
        dark = cv2.countNonZero(cv2.inRange(pixels, (111, 114, 45), (125, 255, 181)))
        warm = cv2.countNonZero(cv2.inRange(pixels, (9, 90, 18), (45, 255, 255)))
        if dark < count * 0.26 or warm < w * h * 0.04:
            continue
        # 夜景树冠也会出现成片蓝色，但大多偏青。没有“巨型”文字佐证时，
        # 要求大块实体中至少过半为实拍蓝盖的深蓝色，避免对着树反复撤离。
        core = cv2.countNonZero(cv2.inRange(pixels, (114, 110, 45), (132, 255, 255)))
        strong = (count >= 2050 * scale**2 and w >= 67 * scale and h >= 51 * scale
                  and core >= count * .5)
        yield x, y, w, h, strong


def _foot(hsv, box, name, scale):
    x, y, w, h, _ = box
    # 菌盖边缘和腿会随动作摇摆，名称的水平中心通常更接近落地点。
    cx = x + w // 2 if name is None else round((x + w / 2 + name[0]) / 2)
    cy = y + h + round(w * 0.19)
    # 脚底附近有近黑色阴影时用阴影中心校正，避免把举起的手臂当作脚。
    left = max(0, cx - round(w * 0.33))
    top = y + h - round(h * 0.12)
    base = hsv[top:y + h + round(w * 0.58), left:cx + round(w * 0.33), 2]
    if base.size:
        shade = cv2.inRange(base, 0, 26)
        contours, _ = cv2.findContours(shade, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        for contour in sorted(contours, key=cv2.contourArea, reverse=True):
            sx, sy, sw, sh = cv2.boundingRect(contour)
            if (sw >= 9 * scale and sh >= 4 * scale and sy > 0
                    and cv2.contourArea(contour) > max(35 * scale**2, 0.38 * sw * sh)):
                return left + sx + sw // 2, top + sy + sh // 2
    return cx, cy


def find_giants(image: np.ndarray, scale: float = 1.0) -> list[tuple[int, int]]:
    """返回巨型怪物估算脚点，先匹配名字与身体，再保留单独可确认的名字或身体。"""
    height, width = image.shape[:2]
    if scale < 0.5 or height < 220 * scale or width < 260 * scale:
        return []
    hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
    names = list(_names(image, hsv, scale))
    points = []
    for box in sorted(_caps(hsv, scale), key=lambda b: b[2] * b[3], reverse=True):
        x, y, w, h, strong = box
        nearby = [p for p in names if abs(p[0] - x - w / 2) <= w / 2 + 24 * scale
                  and y - 65 * scale <= p[1] <= y + h]
        name = min(nearby, key=lambda p: abs(p[0] - x - w / 2) + abs(p[1] - y), default=None)
        if name:
            names.remove(name)
        elif not strong:
            continue
        points.append(_foot(hsv, box, name, scale))
    # 只有巨型前缀可见或属于其他种类时，按画面纵深给出近似脚点。
    for x, y in names:
        # 小地图旁的窄带只接受上面已由身体佐证的名称，避免把提示文字当成巨怪。
        if x >= width - 265 * scale and y < 224 * scale:
            continue
        distance = min(145, max(75, 50 + 0.16 * y / scale))
        points.append((x, y + round(distance * scale)))
    return [(max(0, min(width - 1, int(x))), max(0, min(height - 1, int(y)))) for x, y in points]
