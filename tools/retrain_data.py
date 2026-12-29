"""合并实拍和人工补标。旧验证集不变，评测用的整段战斗单独留出。"""

from collections import Counter
import hashlib
import json
from pathlib import Path
import re
import shutil

import cv2
import numpy as np


ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "训练标注" / "实战重训"
OLD = ROOT / "训练标注" / "近身补标"
BASE = ROOT / "build" / "yolo_extra"
OUT = ROOT / "build" / "relearn" / "trainset"
RAW = ROOT / ".samples"


def read(path):
    return json.loads(path.read_text(encoding="utf8"))


def digest(name):
    return hashlib.sha256((RAW / name).read_bytes()).hexdigest()


def annotations():
    for row in read(OLD / "标注清单.json")["明细"]:
        l, t, r, b = row["裁剪区域"]
        assert digest(row["原图"]) == row["原图摘要"]
        yield "near", {"文件": row["原图"], "裁剪": [l, t, r-l, b-t], "框": row["原图框"]}
    for group in ("close", "field", "day"):
        for row in read(SRC / f"labels_{group}.json"):
            yield group, row


def main():
    samples = list(annotations())
    held = set(read(ROOT / "tools" / "yolo_holdout.json"))
    held.update(r["原图"] for r in read(OLD / "贴身复测.json")["复测"])
    held.update(r["文件"] for r in read(SRC / "labels_test.json"))
    rows = read(ROOT / "build/yolo_data/manifest.json")["明细"]
    original = {r["文件"] + ".png" for r in rows if r["分组"] == "train"}
    held.update(r["文件"] + ".png" for r in rows if r["分组"] == "val")
    source = {r["文件"] for _, r in samples}
    assert not source.intersection(original)
    assert all(not re.match(r"locktest_[fgh]\d", k, re.I) for k in source | original)
    assert not set(map(digest, held)).intersection(map(digest, source | original))
    for kind in ("images", "labels"):
        for group in ("train", "val"):
            shutil.copytree(BASE / kind / group, OUT / kind / group)
    counts = Counter()
    unique = set()
    for i, (group, row) in enumerate(samples):
        raw = cv2.imdecode(np.fromfile(RAW / row["文件"], dtype=np.uint8), cv2.IMREAD_COLOR)
        x, y, w, h = row["裁剪"]
        assert 0 <= x < x+w <= raw.shape[1] and 0 <= y < y+h <= raw.shape[0], row
        crop = raw[y:y+h, x:x+w]
        fingerprint = hashlib.sha256(crop.tobytes()).hexdigest()
        assert fingerprint not in unique
        unique.add(fingerprint)
        lines = []
        for cls, l, t, r, b in row["框"]:
            assert cls in (0, 1, 2) and x <= l < r <= x+w and y <= t < b <= y+h, row
            counts[cls] += 1
            lines.append(f"{cls} {(l+r-2*x)/(2*w):.8f} {(t+b-2*y)/(2*h):.8f} {(r-l)/w:.8f} {(b-t)/h:.8f}")
        name = f"real_{group}_{i:03}"
        cv2.imencode(".png", crop)[1].tofile(OUT / "images/train" / (name + ".png"))
        (OUT / "labels/train" / (name + ".txt")).write_text("\n".join(lines)+"\n", encoding="utf8")
    config = (BASE / "data.yaml").read_text(encoding="utf8").replace(BASE.as_posix(), OUT.as_posix())
    (OUT / "data.yaml").write_text(config, encoding="utf8")
    print("新增原图", len(source), "裁剪", len(samples), "新框", dict(counts),
          "训练图", len(list((OUT / "images/train").iterdir())), "验证图", len(list((OUT / "images/val").iterdir())))


if __name__ == "__main__":
    main()
