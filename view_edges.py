"""游戏视口内的固定界面区域。坐标已扣除浏览器工具栏。"""


def clear_scene(shape, scale, box):
    """怪名、身体和悬停热点都不能跨进界面控件，边界用游戏实际缩放换算。"""
    height, width = shape[:2]
    left, top, right, bottom = box
    if not (2 * scale <= left < right <= width - 2 * scale
            and 2 * scale <= top < bottom <= height - 75 * scale):
        return False
    # 左上角色栏和左侧增益列，中间目标血条，右上导航和任务栏。
    if ((left < 355 * scale and top < 195 * scale)
            or (left < 40 * scale and top < 620 * scale)
            or (left < width / 2 + 165 * scale and right > width / 2 - 165 * scale
                and top < 100 * scale)
            or (right > width - 290 * scale and top < 320 * scale)):
        return False
    # 聊天框和右下两排额外快捷栏即使半透明也不能穿透操作。
    return not ((left < 420 * scale and bottom > height - 275 * scale)
                or (right > width - 565 * scale and bottom > height - 185 * scale))
