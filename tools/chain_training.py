"""从安全训练集和人工标注的甲虫裁剪生成连战训练集，原验证集保持不动。"""

from collections import Counter
import json
from pathlib import Path
import random
import re
import shutil

import cv2
import numpy as np


ROOT = Path(__file__).resolve().parents[1]
BASE = ROOT / "build/relearn/safe"
OUT = BASE.parent / "chain"
LABELS = ROOT / "训练标注/连战/labels_insects.json"


def samples():
    rows = json.loads(LABELS.read_text(encoding="utf8"))
    for row in rows:
        name = row["文件"]
        if not re.fullmatch(r"yolo_clean_(?:pre1|live0\d\d)\.png", name):
            raise ValueError(f"不在甲虫训练序列内的截图 {name}")
        image = cv2.imdecode(np.fromfile(ROOT / ".samples" / name, np.uint8), cv2.IMREAD_COLOR)
        x, y, w, h = row["裁剪"]
        assert image.shape[:2] == (855, 1920) and 0 <= x < x+w <= 1920 and 0 <= y < y+h <= 855
        boxes = [(c, (l+r-2*x)/(2*w), (t+b-2*y)/(2*h), (r-l)/w, (b-t)/h)
                 for c, l, t, r, b in row["框"] if c in (0, 1) and x <= l < r <= x+w and y <= t < b <= y+h]
        assert boxes and len(boxes) == len(row["框"]), name
        yield x, y, image[y:y+h, x:x+w].copy(), boxes


def compose(order, scale, rng):
    pages = []
    for j, (x, y, patch, boxes) in enumerate(order):
        h, w = patch.shape[:2]
        if scale == .5:
            # 复现全景推理时的坐标和上下补边。不同截图只拼在互不遮挡的位置。
            u, v, a, b = round(x/2), 10 + round(y*428/855), round(w/2), round(h*428/855)
            index = next((i for i, (_, occupied, _) in enumerate(pages)
                          if not occupied[v:v+b, u:u+a].any()), len(pages))
        else:
            factor = min(scale, 480/w, 224/h)
            a, b = round(w*factor), round(h*factor)
            u = j%2 * 480 + rng.randint(0, 480-a)
            v = j//2%2 * 224 + rng.randint(0, 224-b)
            index = j//4
        if index == len(pages):
            pages.append((np.full((448, 960, 3), 114, np.uint8), np.zeros((448, 960), bool), []))
        image, occupied, detections = pages[index]
        assert not occupied[v:v+b, u:u+a].any()
        image[v:v+b, u:u+a] = cv2.resize(patch, (a, b))
        occupied[v:v+b, u:u+a] = True
        for cls, cx, cy, bw, bh in boxes:
            detections.append((cls, (u+cx*a)/960, (v+cy*b)/448, bw*a/960, bh*b/448))
    return pages


def main():
    order = list(samples())
    rng = random.Random(142)
    OUT.mkdir()
    for kind in ("images", "labels"):
        for split in ("train", "val"):
            shutil.copytree(BASE/kind/split, OUT/kind/split)
    counts = Counter()
    n = 0
    for scale, mirror in ((.5, False), (.5, True), (.65, False), (.8, True)):
        rng.shuffle(order)
        for image, _, boxes in compose(order, scale, rng):
            if mirror:
                image = cv2.flip(image, 1)
            name = f"insects_{n:03}"
            lines = []
            for c, x, y, w, h in boxes:
                counts[c] += 1
                lines.append(f"{c} {1-x if mirror else x:.8f} {y:.8f} {w:.8f} {h:.8f}\n")
            cv2.imencode(".png", image)[1].tofile(OUT/"images/train"/(name+".png"))
            (OUT/"labels/train"/(name+".txt")).write_text("".join(lines), encoding="utf8")
            n += 1
    config = (BASE/"data.yaml").read_text(encoding="utf8").splitlines()
    config[0] = f'path: "{OUT.as_posix()}"'
    (OUT/"data.yaml").write_text("\n".join(config)+"\n", encoding="utf8")
    print("新增训练图", n, "新增标注", dict(counts), "训练集", OUT)


if __name__ == "__main__":
    main()
