"""仅在训练集补近距离蘑菇，加入不同视距的窗口裁切；验证分组保持不变。"""

from pathlib import Path
import json
import random
import shutil

import cv2

ROOT = Path(__file__).resolve().parents[1]
BASE = ROOT / "build/yolo_data"
OUTPUT = ROOT / "build/yolo_extra"


def save(stem, image, boxes, region):
    x, y, w, h = region
    labels = []
    for category, left, top, right, bottom in boxes:
        if not (x <= left < right <= x + w and y <= top < bottom <= y + h):
            continue
        cx, cy = ((left + right) / 2 - x) / w, ((top + bottom) / 2 - y) / h
        labels.append(f"{category} {cx:.7f} {cy:.7f} {(right-left)/w:.7f} {(bottom-top)/h:.7f}\n")
    sample = cv2.resize(image[y:y+h, x:x+w], (960, 428), interpolation=cv2.INTER_LINEAR)
    cv2.imwrite(str(OUTPUT / "images/train" / (stem + ".jpg")), sample, [cv2.IMWRITE_JPEG_QUALITY, 98])
    (OUTPUT / "labels/train" / (stem + ".txt")).write_text("".join(labels), encoding="utf8")
    return len(labels)


def main():
    rows = json.loads((BASE / "manifest.json").read_text(encoding="utf8"))["明细"]
    extra = json.loads(Path(__file__).with_name("large_mushrooms.json").read_text(encoding="utf-8-sig"))
    rows = [row for row in rows if row["分组"] == "train"]
    assert not set(extra) - {row["文件"] for row in rows}
    rng = random.Random(142)
    rng.shuffle(rows)
    for sub in ("images", "labels"):
        (OUTPUT / sub / "train").mkdir(exist_ok=False, parents=True)
        shutil.copytree(BASE / sub / "val", OUTPUT / sub / "val")
    count = added = 0
    for row in rows:
        stem = row["文件"]
        image = cv2.imread(str(ROOT / ".samples" / (stem + ".png")))
        boxes = row["原图框"]
        for item in extra.get(stem, []):
            _, l, t, r, b = item
            assert 0 <= l < r <= 1920 and 0 <= t < b <= 855
            boxes = [q for q in boxes if not (l <= (q[1]+q[3])/2 <= r and t <= (q[2]+q[4])/2 <= b)]
            boxes.append(item)
            added += 1
        count += save(stem, image, boxes, (0, 0, 1920, 855))
        # 对样本偏少的甲虫和近怪增加局部视图。不同光照下的空背景也一并保留。
        priority = [q for q in boxes if q[0] == 1 or q[3]-q[1] >= 60]
        if boxes and (priority or rng.random() < .32):
            _, l, t, r, b = rng.choice(priority or boxes)
            w = rng.randint(1220, 1660)
            h = round(w * 855 / 1920)
            x = max(0, min(1920-w, (l+r)//2-rng.randint(w//5, 4*w//5)))
            y = max(0, min(855-h, (t+b)//2-rng.randint(h//5, 4*h//5)))
            count += save(stem + "_crop", image, boxes, (x, y, w, h))
    yaml = (BASE / "data.yaml").read_text(encoding="utf8").replace(BASE.as_posix(), OUTPUT.as_posix())
    (OUTPUT / "data.yaml").write_text(yaml, encoding="utf8")
    print("训练图", len(list((OUTPUT / "images/train").glob("*.jpg"))), "训练框", count, "人工补标", added)


if __name__ == "__main__":
    main()
