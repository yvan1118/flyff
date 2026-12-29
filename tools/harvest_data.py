"""整理分段人工标注。训练集、选权重用的验证集和最终留出画面三者不复用原图。"""

from collections import Counter, defaultdict
from functools import lru_cache
import hashlib
import json
from pathlib import Path
import random
import shutil
import sys

import cv2
import numpy as np


ROOT = Path(sys.executable if getattr(sys, "frozen", False) else __file__).resolve().parents[1]
LAB = ROOT / "训练标注" / "新采集"
BASE = ROOT / "build/relearn/chain"
OUT = ROOT / "build/harvest/clean"
NAMES = ("红蘑菇", "象牙甲虫", "独眼蝠", "邪精灵", "迪米", "山岭剑龙", "蓝纹海马")
FILES = {p.name: p for p in (ROOT / "采集素材").glob("*/play_*.png")}
GROUPS = ("第一批前段", "第一批后段", "第二批", "第三批")


def rows(test=False):
    for group in GROUPS:
        name = group + ("留出" if test else "")
        if name == "第三批留出":
            name = "留出"
        for row in json.loads((LAB / (name + ".json")).read_text(encoding="utf8")):
            yield group, row


@lru_cache(maxsize=5)
def load(name):
    return cv2.imdecode(np.fromfile(FILES[name], np.uint8), cv2.IMREAD_COLOR)


def split():
    # 在整理增强样本前划分，避免同一张截图的局部被反复用于评测。
    all_rows = defaultdict(list)
    source = {}
    for group, row in rows():
        name = row["文件"]
        source[name] = group
        all_rows[name].append(row)
    held = {row["文件"] for _, row in rows(True)}
    assert not held.intersection(source)
    hashes = set()
    for name in sorted(held | set(source)):
        sha = hashlib.sha256(FILES[name].read_bytes()).hexdigest()
        assert sha not in hashes
        hashes.add(sha)
    val = set()
    for group in GROUPS:
        names = sorted(n for n, g in source.items() if g == group)
        val.update(names[6::12])
    return all_rows, val, held


def add(group, index, image, boxes):
    h, w = image.shape[:2]
    tile = f"collected_{index:05}"
    lines = []
    for c, l, t, r, b in boxes:
        assert 0 <= c < len(NAMES) and 0 <= l < r <= w and 0 <= t < b <= h, (tile, c, l, t, r, b)
        lines.append(f"{c} {(l+r)/(2*w):.7f} {(t+b)/(2*h):.7f} {(r-l)/w:.7f} {(b-t)/h:.7f}")
    cv2.imencode(".png", image, [cv2.IMWRITE_PNG_COMPRESSION, 1])[1].tofile(OUT / "images" / group / (tile+".png"))
    (OUT / "labels" / group / (tile+".txt")).write_text("\n".join(lines), encoding="utf8")


def background_pages(training, rng):
    """仅用已复核过的训练帧产生负样本，避免树叶、引导箭头和屋檐被学习成怪物。"""
    audit = json.loads((LAB / "误框复核.json").read_text(encoding="utf8"))
    name = audit["文件"]
    if name not in training:
        raise ValueError("负样本必须取自训练集")
    image = load(name)
    regions = audit["背景裁剪"]
    for l, t, r, b in [*regions, *audit["红线排除"].values(), audit["屋檐误报"]]:
        for row in training[name]:
            for _, x, y, u, v in row["框"]:
                if l < u and x < r and t < v and y < b:
                    raise ValueError(f"{name} 的背景与正式标注重叠")
    for scale in (.70, .84, 1., 1.16):
        for flip in (False, True):
            for l, t, r, b in regions:
                patch = cv2.resize(image[t:b, l:r], None, fx=scale, fy=scale)
                h, w = patch.shape[:2]
                x, y = rng.randint(0, 960-w), rng.randint(0, 448-h)
                page = np.full((448, 960, 3), 114, np.uint8)
                page[y:y+h, x:x+w] = patch[:, ::-1] if flip else patch
                yield page


def main():
    all_rows, val, held = split()
    rng = random.Random(142)
    OUT.mkdir(parents=True, exist_ok=False)
    for kind in ("images", "labels"):
        for group in ("train", "val"):
            shutil.copytree(BASE / kind / group, OUT / kind / group)
    summary = {"留出": sorted(held)}
    for group in ("train", "val"):
        files = sorted(n for n in all_rows if (n in val) == (group == "val"))
        labels = set()
        index = 0
        blocks = []
        for name in files:
            a = load(name)
            h, w = a.shape[:2]
            for row in all_rows[name]:
                x, y, cw, ch = row.get("裁剪", (0, 0, w, h))
                assert 0 <= x < x+cw <= w and 0 <= y < y+ch <= h, row
                boxes = row["框"]
                for c, l, t, r, b in boxes:
                    assert x <= l < r <= x+cw and y <= t < b <= y+ch, row
                    labels.add((name, c, l, t, r, b))
                # 只在已标注区域监督；整帧保留边缘、背景、误识别负例。
                if cw == w and ch == h:
                    add(group, index, a, boxes)
                    index += 1
                # 用原始和远景比例拼接实体周围的小块，保留文字、遮挡和其他邻近目标。
                for c, l, t, r, b in boxes or [(-1, x, y, x+cw, y+ch)]:
                    mx, my = (l+r)//2, (t+b)//2
                    u, v = max(x, mx-98), max(y, my-72)
                    right, bottom = min(x+cw, mx+98), min(y+ch, my+72)
                    local = [[k, max(i,u)-u, max(j,v)-v, min(m,right)-u, min(n,bottom)-v]
                             for k,i,j,m,n in boxes if u <= (i+m)/2 < right and v <= (j+n)/2 < bottom]
                    if cw < w or group == "train":
                        blocks.append((a[v:bottom, u:right].copy(), local))
        for factor in ((.50, .68, .9, 1.1, 1.35, .55) if group == "train" else (.50,)):
            rng.shuffle(blocks)
            width, height = round(196*factor), round(144*factor)
            cols, lines = 960//width, 448//height
            for start in range(0, len(blocks), cols*lines):
                page = np.full((448,960,3),114,np.uint8)
                marks = []
                for i, (block, boxes) in enumerate(blocks[start:start+cols*lines]):
                    h, w = block.shape[:2]
                    nw, nh = round(w*factor), round(h*factor)
                    x = (i%cols)*width + rng.randint(0,width-nw)
                    y = (i//cols)*height + rng.randint(0,height-nh)
                    page[y:y+nh,x:x+nw] = cv2.resize(block, (nw,nh))
                    marks.extend([c, x+l*nw/w, y+t*nh/h, x+r*nw/w, y+b*nh/h] for c,l,t,r,b in boxes)
                add(group, index, page, marks)
                index += 1
        negatives = 0
        if group == "train":
            training = {n: all_rows[n] for n in files}
            for page in background_pages(training, random.Random(225)):
                add(group, index, page, [])
                index += 1
                negatives += 1
        counts = Counter(NAMES[r[1]] for r in labels)
        summary[group] = {"文件": files, "新增训练或验证图": index, "不同标注框": counts, "额外背景图": negatives}
        print(group, len(files), index, counts, flush=True)
    text = f'path: "{OUT.as_posix()}"\ntrain: images/train\nval: images/val\nnames:\n'
    (OUT/"data.yaml").write_text(text+"".join(f"  {i}: {n}\n" for i,n in enumerate(NAMES)),encoding="utf8")
    (LAB/"批次划分.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf8")


if __name__ == "__main__":
    main()
