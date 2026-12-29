"""锁定后再核对目标栏，防止普通怪和巨型怪交错时误追。"""

import cv2
import numpy as np


# 游戏目标栏中“巨型”两字的笔画分布。按界面比例还原后查找，允许小幅偏移。
_LINES = [0, 0, 0, 4, 268320684, 134220588, 134220588, 268189612, 134484780, 134484748,
          134489016, 268173696, 134225912, 134218112, 134218112, 268320764, 0]
_GIANT = np.array([[int(bit) for bit in f"{row:031b}"] for row in _LINES], np.float32)


def _glyph(*rows):
    """每个数字保存实拍目标栏一行的十五个笔画像素。"""
    return ((np.array(rows)[:, None] >> np.arange(14, -1, -1)) & 1).astype(np.float32)


# 从已确认的小独眼蝠、大独眼蝠、小蘑菇和普通蘑菇目标栏提取，字距固定为十五像素。
_SMALL = _glyph(0, 192, 192, 192, 192, 3276, 3276, 3270, 2246, 6339, 12483, 192, 192, 960, 0)
_BIG = _glyph(0, 192, 192, 192, 192, 8190, 192, 224, 480, 432, 816, 1560, 3086, 6151, 0)
_BAT = (
    _glyph(0, 48, 7728, 3120, 7678, 7606, 1974, 1974, 4094, 7728, 13876, 1590, 1278, 8067, 0),
    _glyph(0, 0, 7934, 4742, 4862, 7814, 4742, 4862, 7824, 4759, 4764, 7820, 4340, 451, 0),
    _glyph(0, 1024, 1279, 1024, 8062, 7622, 8190, 7936, 8190, 7314, 2046, 1938, 16274, 254, 0),
)
_REPEATED = _glyph(0, 192, 7366, 6140, 5336, 6130, 6118, 5932, 5624, 7168, 4583, 4596, 1004, 24, 0)
_MUSHROOM = (
    _REPEATED, _REPEATED,
    _glyph(0, 560, 8190, 560, 528, 1040, 8191, 2328, 2840, 7038, 7750, 1606, 4094, 14530, 0),
)
# 五级角色实战中“小象牙甲虫”的完整目标栏。只匹配字形，不能仅凭血量判为普通怪。
_BEETLE = (
    _glyph(0, 768, 2016, 3168, 8188, 14532, 4092, 768, 7372, 5104, 7928, 940, 7783, 4544, 0),
    _glyph(0, 0, 8190, 16, 1040, 3088, 3088, 4094, 112, 464, 912, 3600, 7184, 240, 0),
    _glyph(0, 0, 8188, 4492, 4492, 8188, 4492, 4492, 4492, 16376, 4480, 384, 384, 384, 0),
    _glyph(0, 384, 384, 8184, 8184, 4488, 4488, 4488, 8184, 384, 432, 408, 32764, 4, 0),
)
_ORDINARY = tuple(name for kind in (_BAT, _MUSHROOM, _BEETLE)
                  for name in (kind, (_SMALL, *kind), (_BIG, *kind)))

# 取自本地采集批次 171108、172245、172619 的实拍目标栏，按固定字距提取。
# 仅允许下列完整名称，不能凭“邪精灵”前缀把邪精灵王加入普通目标。
_LETTERS = {
    "小": _SMALL, "大": _BIG,
    "邪": _glyph(0, 0, 8191, 306, 2358, 6452, 6460, 8180, 818, 1842, 3378, 6462, 12592, 1840, 0),
    "精": _glyph(0, 3088, 16382, 7696, 7934, 3088, 16383, 3326, 3782, 7934, 7878, 15614, 3270, 3278, 0),
    "灵": _glyph(0, 0, 4092, 12, 4092, 12, 4092, 192, 3268, 3276, 6600, 480, 1816, 15375, 0),
    "杂": _glyph(0, 384, 384, 8176, 784, 1555, 3102, 12480, 8190, 192, 1752, 3276, 6342, 960, 0),
    "役": _glyph(0, 1024, 3832, 6280, 12424, 1928, 3846, 8188, 15750, 3212, 3288, 3184, 3320, 3983, 0),
    "随": _glyph(0, 24, 7696, 6015, 5552, 7294, 7394, 6078, 5794, 5822, 7842, 4270, 5056, 4671, 0),
    "从": _glyph(0, 0, 1552, 1552, 1552, 1584, 1584, 1840, 1464, 3512, 3308, 2124, 6342, 12675, 0),
    "首": _glyph(0, 1560, 536, 16383, 192, 4092, 3084, 3084, 4092, 3084, 4092, 3084, 4092, 3084, 0),
    "领": _glyph(0, 1536, 1663, 3864, 2558, 7394, 8826, 122, 8186, 890, 634, 3612, 1590, 995, 0),
    "迪": _glyph(0, 48, 6192, 3120, 1534, 310, 15670, 3582, 3382, 3382, 3582, 3072, 7680, 12799, 0),
    "米": _glyph(0, 192, 6342, 3276, 1224, 1752, 192, 8190, 480, 1008, 1752, 3276, 14535, 192, 0),
    "恶": _glyph(0, 0, 8190, 288, 3372, 1320, 312, 8190, 0, 460, 3652, 7782, 5658, 5112, 0),
    "棍": _glyph(0, 3072, 3582, 3462, 16382, 3462, 4094, 3864, 7576, 7423, 15512, 3224, 3259, 3550, 0),
    "坏": _glyph(0, 3072, 3583, 3096, 3120, 15984, 3196, 3510, 3891, 3632, 7728, 12336, 48, 48, 0),
    "蛋": _glyph(0, 0, 8190, 1734, 1276, 4032, 6655, 12480, 4092, 2244, 4092, 216, 252, 8167, 0),
    "蓝": _glyph(0, 528, 8191, 528, 800, 2942, 2912, 3032, 2956, 0, 4092, 2340, 2340, 16383, 0),
    "纹": _glyph(0, 1056, 3120, 3096, 6655, 5060, 15940, 3148, 2152, 15928, 48, 1848, 15564, 899, 0),
    "海": _glyph(0, 128, 7552, 510, 768, 1022, 6566, 3478, 1023, 3430, 3380, 2558, 6148, 4156, 0),
    "马": _glyph(0, 0, 4088, 8, 1048, 1048, 1048, 2046, 6, 6, 8182, 6, 4, 60, 0),
    "山": _glyph(0, 384, 384, 384, 12684, 12684, 12684, 12684, 12684, 12684, 12684, 12684, 16380, 12, 0),
    "岭": _glyph(0, 6176, 6240, 6384, 15512, 15820, 16230, 15360, 15868, 15384, 15376, 15584, 1120, 48, 0),
    "剑": _glyph(0, 1540, 3588, 2868, 6580, 32756, 16436, 1204, 13748, 5556, 5940, 964, 16260, 8252, 0),
    "龙": _glyph(0, 512, 624, 536, 512, 32764, 1736, 1756, 1232, 3312, 3296, 6598, 14278, 25724, 0),
}
_NEW_NAMES = tuple(tuple(_LETTERS[ch] for ch in name) for name in (
    "邪精灵杂役", "邪精灵随从", "邪精灵首领",
    "迪米", "恶棍迪米", "坏蛋迪米",
    "山岭剑龙", "小山岭剑龙", "大山岭剑龙",
    "蓝纹海马", "小蓝纹海马", "大蓝纹海马",
))
_ALL_NAMES = _ORDINARY + _NEW_NAMES


def _panel(image, scale):
    if image is None or image.ndim != 3 or image.shape[2] != 3 or not 0.5 <= scale <= 3:
        return None
    h, w = image.shape[:2]
    if h < round(64 * scale) or w < 224 * scale:
        return None
    left, right = w // 2 - round(70 * scale), w // 2 + round(110 * scale)
    return cv2.resize(image[:round(64 * scale), left:right], (180, 64))


def _red_title(panel):
    """主动怪使用红字，黄字亮度取红绿较小值时会漏掉这类名称。"""
    head = panel[5:28, :40]
    return np.count_nonzero((head[:, :, 2] > 115) & (head[:, :, 1] < 32)
                            & (head[:, :, 0] < 32)) >= 24


def _giant_strokes(panel):
    strokes = np.minimum(panel[4:27, :43, 1], panel[4:27, :43, 2]).astype(np.float32)
    peak = cv2.matchTemplate(strokes, _GIANT, cv2.TM_CCOEFF_NORMED).max()
    if peak >= 0.53:
        return True
    if not _red_title(panel):
        return False
    red = panel[4:27, :43, 2].astype(np.float32)
    return bool(cv2.matchTemplate(red, _GIANT, cv2.TM_CCOEFF_NORMED).max() >= 0.53)


def giant_name(image, scale) -> bool:
    """只检查目标名称中的“巨型”笔画，血条缺失时不使用明亮数字推断。"""
    panel = _panel(image, scale)
    return panel is not None and _giant_strokes(panel)


def ordinary_identity(image, scale):
    """返回完整普通怪名称的模板编号和红字标记，供同一目标栏跨帧比较。"""
    panel = _panel(image, scale)
    if panel is None or _giant_strokes(panel):
        return None
    red = _red_title(panel)
    title = panel[5:28]
    text = (title[:, :, 2] if red else np.minimum(title[:, :, 1], title[:, :, 2])).astype(np.float32)
    for index, name in enumerate(_NEW_NAMES if red else _ALL_NAMES):
        # 所有字共用同一个偏移，逐字设下限。去掉每个字的一像素边沿以减轻背景干扰。
        scores = np.stack([
            cv2.matchTemplate(text[1:-1, 15 * i + 1:15 * i + 28],
                              char[1:-1, 1:-1], cv2.TM_CCOEFF_NORMED)
            for i, char in enumerate(name)
        ])
        average = scores.mean(axis=0)
        _, peak, _, (x, y) = cv2.minMaxLoc(average)
        if peak < 0.60 or scores[:, y, x].min() < 0.50:
            continue
        # 名称右侧若还有带深色描边的亮字，不允许用已知短名称匹配较长的未知目标。
        end = x + 15 * len(name)
        tail = text[y:y + 15, end:end + 15]
        if np.count_nonzero(tail > 135) > 12 and np.count_nonzero(tail < 60) > 75:
            continue
        return red, index
    return None


def ordinary_target(image, scale) -> bool:
    """仅接受实拍确认过的完整普通怪名称。血量、距离和目标归属由调用方复核。"""
    return ordinary_identity(image, scale) is not None


def dangerous_target(image, scale):
    """只有已识别到目标血条时调用。巨型名称或异常长的生命数值均视为高风险。"""
    panel = _panel(image, scale)
    if panel is None:
        return False
    if _giant_strokes(panel):
        return True
    # 当前普通怪物的数值宽度不超过 58 像素，实测巨型为 83～84 像素。
    digits = panel[35:47, 10:174].min(axis=2)
    columns = np.flatnonzero((digits >= 170).any(axis=0))
    return bool(columns.size >= 28 and columns[-1] - columns[0] >= 74)
