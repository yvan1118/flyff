"""把实拍裁剪按游戏内尺寸拼成训练图，避免所有近怪在训练时被放大两倍。"""

from collections import Counter
import random
import shutil

import cv2
import numpy as np

from retrain_data import BASE, OUT, RAW, annotations


def main():
    dest = OUT.parent / "scale"
    for folder in ("images", "labels"):
        for group in ("train", "val"):
            shutil.copytree(BASE / folder / group, dest / folder / group)
    rng = random.Random(142)
    samples = list(annotations())
    center = [(k, z) for k, z in samples if any(
        abs(l + r - 1920) < 240 and abs(t + b - 900) < 240 for cls, l, t, r, b in z["框"])]
    # 每四块为一组，同一组保持相同目标尺度。仅使用已检查过的训练裁剪。
    n = 0
    counts = Counter()
    for span in (1920, 1280, 1920):
        order = samples + center
        rng.shuffle(order)
        for start in range(0, len(order), 4):
            shape = (448, 960)
            im = np.full((*shape, 3), 114, dtype=np.uint8)
            lines = []
            for j, (_, z) in enumerate(order[start:start+4]):
                pic = cv2.imdecode(np.fromfile(RAW / z["文件"], np.uint8), cv2.IMREAD_COLOR)
                x, y, w, h = z["裁剪"]
                # 对齐大视野与放大视野。保留所有标注与完整上下文，避免截断。
                factor = min(480/w, 224/h, 960/span)
                a, b = round(w*factor), round(h*factor)
                ox = j%2*480 + rng.randint(0, 480-a)
                oy = j//2*224 + rng.randint(0, 224-b)
                im[oy:oy+b, ox:ox+a] = cv2.resize(pic[y:y+h, x:x+w], (a, b))
                for cls, l, t, r, d in z["框"]:
                    cx, cy = (ox + ((l+r)/2-x)*a/w)/960, (oy + ((t+d)/2-y)*b/h)/448
                    lines.append(f"{cls} {cx:.8f} {cy:.8f} {(r-l)*a/w/960:.8f} {(d-t)*b/h/448:.8f}")
                    counts[cls] += 1
            name = f"scale_{n:03}"
            cv2.imencode(".png", im)[1].tofile(dest / "images/train" / (name + ".png"))
            (dest / "labels/train" / (name + ".txt")).write_text("\n".join(lines)+"\n", encoding="utf8")
            n += 1
    config = (BASE / "data.yaml").read_text(encoding="utf8").replace(BASE.as_posix(), dest.as_posix())
    (dest / "data.yaml").write_text(config, encoding="utf8")
    print("补充图", n, "含近身怪的裁剪", len(center), "增强后标注", dict(counts))


if __name__ == "__main__":
    main()
