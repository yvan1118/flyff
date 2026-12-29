"""把训练区内已目视确认的巨型咚咚菇作为负样本，覆盖远近两种观察距离。"""

import shutil

import cv2
import numpy as np

from retrain_data import OUT, ROOT, RAW, read

# 原始视口中只含巨型怪或角色的区域，左、上、右、下。避开相邻普通怪。
NEGATIVES = {
    "field_1": (1420, 237, 1670, 457),
    "field_10": (714, 401, 964, 621),
    "field_5": (1399, 438, 1649, 658),
    "field_6": (1063, 207, 1313, 427),
    "field_8": (273, 392, 523, 612),
    "field_9": (724, 383, 974, 603),
    "field_start": (896, 270, 1146, 490),
    "ground_before": (1009, 290, 1259, 426),
    "ground_ready": (838, 119, 949, 211),
    "ground_watch2": (663, 147, 828, 261),
}


def main():
    src = OUT.parent / "scale"
    dest = OUT.parent / "safe"
    train = {r["文件"] for r in read(ROOT/"build/yolo_data/manifest.json")["明细"] if r["分组"] == "train"}
    for folder in ("images", "labels"):
        for group in ("train", "val"):
            shutil.copytree(src/folder/group, dest/folder/group)
    for n, (l, t, r, b) in NEGATIVES.items():
        assert "proof_" + n in train
        im = cv2.imdecode(np.fromfile(RAW / ("proof_" + n + ".png"), np.uint8), cv2.IMREAD_COLOR)
        for side in (0, 1):
            img = np.full((448, 960, 3), 114, np.uint8)
            for i, factor in enumerate((.35, .5, .75, 1.)):
                patch = cv2.resize(im[t:b, l:r], None, fx=factor, fy=factor)
                h, w = patch.shape[:2]
                x, y = 240+i%2*480-w//2, 112+i//2*224-h//2
                img[y:y+h, x:x+w] = patch
            stem = f"danger_{n}_{side}"
            cv2.imencode(".png", cv2.flip(img, 1) if side else img)[1].tofile(dest/"images/train"/(stem+".png"))
            (dest/"labels/train"/(stem+".txt")).write_text("", encoding="utf8")
    config = (src/"data.yaml").read_text(encoding="utf8").replace(src.as_posix(), dest.as_posix())
    (dest/"data.yaml").write_text(config, encoding="utf8")


if __name__ == "__main__":
    main()
