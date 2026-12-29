"""离线整理飞飞游戏视口，为三类普通怪物制作第一版弱标注。"""

import argparse
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import re
import sys

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from giant_vision import find_giants
from hud import read_hud
from targets import _beetle_name, _body_pixels, _target_matches, verified_aim


HELD_OUT = ("proof_handoff", "proof_turn_", "proof_reconnect", "proof_outline_live")
VALIDATION = {"verify", "patrol", "liveclick", "try", "chase", "livesinglestart"}
CLASSES = ("蘑菇", "甲虫", "蝠")
NAMES = ("红蘑菇", "甲虫", "独眼蝠")
# 仅明确核实过的城镇及巨型怪背景允许没有普通怪物标注。
NEGATIVES = {"proof_town", "proof_town2", "proof_safe_end", "proof_field_start", "proof_field_6"}
# 从逐框质检图中剔除树冠遮挡、装饰菌盖和人物叠在怪名下方的落点。
# 记录原截图内的中心坐标，避免删掉同场景中其他可见的怪物。
REJECTED = {
    "bearing_l16": [(801, 198)], "bearing_second": [(782, 360)],
    "launch_1": [(743, 513)], "proof_chase_after": [(1254, 315)],
    "proof_chase_hover1": [(1207, 321)], "proof_chase_hover_base": [(1291, 318)],
    "proof_chase_live1": [(932, 443), (945, 228)], "proof_field_1": [(972, 112)],
    "proof_final_2": [(1236, 617)], "proof_final_3": [(580, 292)],
    "proof_gate_live9": [(771, 221)], "proof_ground_defense": [(464, 654), (1017, 502)],
    "proof_ground_finish2": [(1426, 243)], "proof_ground_finish3": [(1801, 670)],
    "proof_ground_finish_start": [(1261, 264)], "proof_normal_1": [(956, 452)],
    "proof_px_latest4": [(913, 460)], "proof_round2_8": [(928, 433)],
    "proof_stable_result": [(752, 205)], "proof_sun_pre": [(363, 213)],
    "bearing_lock": [(827, 186)], "proof_before_single": [(670, 304)],
    "proof_speed2hit24": [(930, 439)], "round1": [(957, 422)],
}


def sequence(stem):
    """同组的开战、点击、伤害与收尾截图都留在同一侧。"""
    match = re.match("[a-z]+", stem.removeprefix("proof_").lower())
    return match.group() if match else "initial"


def beetle_pixels(hsv):
    # 夜间的甲壳偏深蓝，灰白翅膀也变暗。
    shell = cv2.inRange(hsv, (100, 39, 84), (126, 190, 255))
    wing = cv2.inRange(hsv, (95, 0, 125), (125, 42, 255))
    return shell, wing


def extra_beetles(image):
    """补标暗光下的甲虫，要求完整四字后缀、连通甲壳及合适的实体尺寸。"""
    hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
    yellow = cv2.inRange(hsv, (25, 22, 172), (35, 165, 255))
    mask = cv2.dilate(yellow, np.ones((3, 5), np.uint8))
    for contour in cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)[0]:
        l, t, w, h = cv2.boundingRect(contour)
        if not (49 <= w <= 69 and 11 <= h <= 16):
            continue
        x, y = l + w // 2, t + h // 2
        if not (80 < x < 1840 and 90 < y < 730):
            continue
        if ((x < 355 and y < 195) or (x > 1630 and y < 320) or
                (x < 420 and y > 580) or (x > 1355 and y > 670)):
            continue
        if not _beetle_name(image, (x, y), 1):
            continue
        shell, wing = beetle_pixels(hsv[y+8:y+74, x-42:x+43])
        body = cv2.morphologyEx(shell | wing, cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8))
        n, labels, stats, centers = cv2.connectedComponentsWithStats(body)
        if n < 2:
            continue
        i = 1 + np.argmax(stats[1:, 4])
        _, _, bw, bh, area = stats[i]
        cx, cy = centers[i]
        if (180 <= area <= 2650 and .55 <= bw / bh <= 2.85 and
                .28 <= area / (bw * bh) <= .94 and abs(cx-42) <= 23 and 10 <= cy <= 54
                and np.count_nonzero(shell[labels == i]) >= 125):
            yield (x, y), (x-42+round(cx), y+8+round(cy)), "甲虫"


def body_box(image, name, aim, kind):
    """由身体色块推算实体框，不把名字、血条和地面阴影纳入框内。"""
    x, y = aim
    left, top = x - 49, max(name[1] + 8, y - 44)
    hsv = cv2.cvtColor(image[top:y+46, left:x+50], cv2.COLOR_BGR2HSV)
    if kind == "甲虫":
        shell, wing = beetle_pixels(hsv)
        mask = shell | wing
    else:
        mask = _body_pixels(hsv, kind)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8))
    _, labels, stats, centers = cv2.connectedComponentsWithStats(mask)
    i = labels[y-top, x-left]
    if not i:
        return
    l, t, w, h, size = map(int, stats[i])
    cx, cy = centers[i]
    if abs(cx+left-x) > 14 or abs(cy+top-y) > 14 or w > 92 or h > 78:
        return
    if kind == "蝠":
        if size < 55 or size > 1650 or w < 8 or h < 7:
            return
        # 翅膀收拢时仍需覆盖主体，尾翼伸展时避免中心偏出身体。
        rw, rh = max(10, w // 2 + 2), max(8, h // 2 + 2)
        rw = min(rw, round(rh * 1.45))
        rh = min(rh, round(rw * 1.25))
    elif kind == "蘑菇":
        if size < 95 or size > 3100:
            return
        rw, rh = w // 2 + 3, max(h // 2 + 4, round(w * .44))
    else:
        if size < 140 or size > 2900:
            return
        rw, rh = w // 2 + 3, h // 2 + 4
    # 实体像素质心与外接框中心折中，并限制偏离已核实落点的幅度。
    xc = x + max(-6, min(6, round((left + (l + w/2 + cx)/2 - x) * .8)))
    yc = y + max(-6, min(6, round((top + (t + h/2 + cy)/2 - y) * .8)))
    return CLASSES.index(kind), xc-rw, max(name[1]+8, yc-rh), xc+rw, yc+rh


def annotate(path):
    image = cv2.imread(str(path))
    if image is None or image.shape != (855, 1920, 3) or read_hud(image) is None:
        return None
    giants = find_giants(image)
    matches = _target_matches(image, 1, under_attack=True)
    candidates = [(label, verified_aim(image, label, 1, under_attack=True), kind)
                  for label, _, kind in matches]
    candidates.extend(extra_beetles(image))
    boxes = []
    for label, aim, kind in candidates:
        if aim is None:
            continue
        x, y = aim
        if any(abs(x-gx) < 80 and gy-165 < y < gy+10 for gx, gy in giants):
            continue
        if any(abs(x-(l+r)/2) < 23 and abs(y-(t+b)/2) < 21 for _, l, t, r, b in boxes):
            continue
        box = body_box(image, label, aim, kind)
        if box:
            _, l, t, r, b = box
            if any(abs((l+r)/2-px) < 8 and abs((t+b)/2-py) < 8
                   for px, py in REJECTED.get(path.stem, ())):
                continue
            boxes.append(box)
    thumb = cv2.resize(image[90:730, 80:-80], (110, 40), interpolation=cv2.INTER_AREA)
    tiles = []
    for c, l, t, r, b in boxes:
        x0, y0 = (l+r)//2 - 54, (t+b)//2 - 57
        tile = image[y0:y0+103, x0:x0+108].copy()
        cv2.rectangle(tile, (l-x0, t-y0), (r-x0, b-y0), (0, 255, 0))
        tiles.append(tile)
    jpg = cv2.resize(image, (960, 428), interpolation=cv2.INTER_AREA)
    return thumb, boxes, tiles, cv2.imencode(".jpg", jpg, [cv2.IMWRITE_JPEG_QUALITY, 96])[1]


def render_sheets(tiles, folder):
    """逐框保留质检索引，预览上的线框不进入训练图片。"""
    index = {}
    for c, samples in tiles.items():
        index[c] = []
        for i, (stem, box, tile) in enumerate(samples):
            index[c].append((stem, box))
            cv2.putText(tile, str(i), (2, 100), cv2.FONT_HERSHEY_SIMPLEX, .42, (255, 255, 255))
        for start in range(0, len(samples), 100):
            grid = np.zeros((10, 10, 103, 108, 3), np.uint8)
            for i, (_, _, tile) in enumerate(samples[start:start+100]):
                grid[i//10, i%10] = tile
            sheet = grid.transpose(0, 2, 1, 3, 4).reshape(1030, 1080, 3)
            cv2.imwrite(str(folder / f"{c}_{start}.jpg"), sheet)
    (folder / "index.json").write_text(json.dumps(index, ensure_ascii=False), encoding="utf-8")


def prepare(out, preview_only):
    if (out / "images").exists() or (out / "data.yaml").exists():
        raise FileExistsError("不允许覆盖已有数据集，请更换输出目录。")
    preview = out / "preview"
    preview.mkdir(parents=True, exist_ok=True)
    files = sorted(f for f in (ROOT / ".samples").glob("*.png")
                   if not f.stem.lower().startswith((*HELD_OUT, "hud-")))
    seen, rows, skipped = {}, [], {}
    counts = {s: Counter() for s in ("train", "val")}
    tiles = defaultdict(list)
    if not preview_only:
        for split in counts:
            for sub in ("images", "labels"):
                (out / sub / split).mkdir(parents=True)
    with ThreadPoolExecutor(max_workers=4) as pool:
        for path, result in zip(files, pool.map(annotate, files)):
            stem = path.stem
            if result is None:
                skipped[stem] = "非完整游戏视口"
                continue
            thumb, boxes, crops, jpg = result
            if not boxes and stem not in NEGATIVES:
                skipped[stem] = "无可靠标注"
                continue
            # 按视口中央场景去重，排除计时器、聊天和状态栏变化带来的相似帧。
            duplicate = next((k for k, old in seen.items()
                              if cv2.norm(thumb, old, cv2.NORM_L1) < 1.7 * thumb.size), None)
            if duplicate:
                skipped[stem] = "近似帧 " + duplicate
                continue
            seen[stem] = thumb
            group = sequence(stem)
            split = "val" if group in VALIDATION else "train"
            counts[split]["图片"] += 1
            if not boxes:
                counts[split]["纯背景"] += 1
            lines = []
            for box, tile in zip(boxes, crops):
                c, l, t, r, b = box
                counts[split][NAMES[c]] += 1
                tiles[c].append((stem, box, tile))
                assert 0 <= l < r <= 1920 and 0 <= t < b <= 855
                lines.append(f"{c} {(r+l)/3840:.7f} {(t+b)/1710:.7f} {(r-l)/1920:.7f} {(b-t)/855:.7f}\n")
            rows.append({"文件": stem, "序列": group, "分组": split, "原图框": boxes})
            if not preview_only:
                jpg.tofile(out / "images" / split / f"{stem}.jpg")
                (out / "labels" / split / f"{stem}.txt").write_text("".join(lines), encoding="utf-8")
    render_sheets(tiles, preview)
    print(counts, flush=True)
    if not preview_only:
        report = {"统计": counts, "排除前缀": HELD_OUT, "明细": rows, "跳过": skipped}
        (out / "manifest.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
        yaml = f'path: "{out.as_posix()}"\ntrain: images/train\nval: images/val\nnames:\n'
        yaml += "".join(f"  {i}: {name}\n" for i, name in enumerate(NAMES))
        (out / "data.yaml").write_text(yaml, encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--preview-only", action="store_true", help="仅生成抽检图和索引")
    parser.add_argument("--output", type=Path, default=ROOT / "build" / "yolo_data", help="新数据集目录")
    args = parser.parse_args()
    cv2.setNumThreads(1)
    prepare(args.output.resolve(), args.preview_only)
