"""用同一套原图、建轨阈值与危险点标注比较候选模型。"""

import argparse
from collections import Counter
import hashlib
import json
import math
from pathlib import Path
import sys
from time import perf_counter

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if __name__ == "__main__":
    sys.path.insert(0, str(ROOT))

from hud import read_hud
from targets import tracked_aims
from tools.evaluate_yolo import load_samples, match
from yolo_tracker import Tracker
from yolo_vision import Detector

MARKS = ROOT / "训练标注"


def read(path):
    return json.loads(path.read_text(encoding="utf8"))


def hit_boxes(labels, rows):
    """同类框心落在人工标注的躯干内，一对一匹配，先取置信度较高的框。"""
    hits = {}
    for i, (l, t, r, b, score, cls) in enumerate(rows):
        if score < .4:
            continue
        x, y = (l+r)/2, (t+b)/2
        options = [(math.hypot(x-(a+c)/2, y-(d+e)/2), j)
                   for j, (kind, a, d, c, e) in enumerate(labels)
                   if kind == cls and a <= x < c and d <= y < e and j not in hits]
        if options:
            hits[min(options)[1]] = i
    return hits


def original_views(model, frame, threshold):
    """重现旧版全景加两块重叠视野，仅用于对照。"""
    found = model.detect(frame, threshold)
    h, w = frame.shape[:2]
    if w < 960 or h < 448:
        return found
    width, height = round(w / 1.5), round(h / 1.5)
    top = round(h * .08)
    for left in (0, w - width):
        patch = frame[top:top+height, left:left+width]
        for x1, y1, x2, y2, confidence, cls in model.detect(patch, threshold):
            if min(x1, y1, width - x2, height - y2) >= 3:
                found.append((x1+left, y1+top, x2+left, y2+top, confidence, cls))
    boxes = [(l, t, r-l, b-t) for l, t, r, b, _, _ in found]
    scores = [q[4] for q in found]
    return [found[i] for i in cv2.dnn.NMSBoxes(boxes, scores, 0., .36)] if found else []


def compare(path, full_only=True, repeats=2, *, chain=False):
    labels, frames = load_samples()
    test = {r["文件"]: r["框"] for r in read(MARKS / "实战重训/labels_test.json")}
    pairs = {r["原图"]: [r[s]["原图框"] for s in ("贴身", "远处")]
             for r in read(MARKS / "近身补标/贴身复测.json")["复测"]}
    extra = {r["文件"]: r for r in read(MARKS / "连战/chain_holdout.json")} if chain else {}
    for name in [*test, *pairs, *extra]:
        frames[name] = cv2.imdecode(np.fromfile(ROOT / ".samples" / name, np.uint8), cv2.IMREAD_COLOR)
    model = Detector(path)
    detect = model.detect if full_only else lambda frame, threshold: original_views(model, frame, threshold)
    timings, predictions = [], {}
    for frame in list(frames.values())[:3]:
        detect(frame, .2)
    for _ in range(repeats):
        for name, frame in frames.items():
            start = perf_counter()
            rows = detect(frame, .2)
            timings.append((perf_counter() - start) * 1000)
            predictions.setdefault(name, sorted(rows, key=lambda x: -x[4]))
    counts, matched, usable = Counter(), Counter(), Counter()
    details = {}
    for name, rows in predictions.items():
        frame = frames[name]
        hud = read_hud(frame)
        tracker = Tracker(high=.4, low=.2)
        tracker.update(rows, 1.)
        tracks = tracker.update(rows, 1.1)
        valid = tracked_aims(frame, tracks, hud.scale if hud else 1.)
        confirmed = {(tuple(t.box), t.cls) for _, t in valid.values()}
        if name in labels:
            targets = labels[name]["positives"]
            groups = ["旧抽样"] * len(targets)
            hits = {r["标注序号"]: r["检测框序号"] for r in match(targets, rows, .4)}
            danger = labels[name]["negatives"]
            counts["危险点"] += len(danger)
            matched["危险点"] += len(match(danger, rows, .4, danger=True))
        elif name in test:
            targets = test[name]
            groups = ["新近身" if math.hypot((a+c)/2-960, (b+d)/2-465) <= 220 else "新外围"
                      for kind, a, b, c, d in targets]
            hits = hit_boxes(targets, rows)
        elif name in extra:
            item = extra[name]
            targets = item["框"]
            hidden = set(item.get("遮挡框索引", [])) | set(item.get("截断框索引", []))
            groups = [("遮挡或截断" if i in hidden else "可见") + ("甲虫" if box[0] == 1 else "蘑菇")
                      for i, box in enumerate(targets)]
            hits = hit_boxes(targets, rows)
        else:
            groups = ["同屏贴身", "同屏远处"]
            hits = hit_boxes(pairs[name], rows)
        details[name] = []
        for j, group in enumerate(groups):
            counts[group] += 1
            row = rows[hits[j]] if j in hits else None
            ok = row is not None and (tuple(row[:4]), row[5]) in confirmed
            matched[group] += int(row is not None)
            usable[group] += int(ok)
            details[name].append([group, round(row[4], 4) if row else None, ok])
    summary = {g: [n, matched[g], usable[g]] for g, n in counts.items()}
    percentiles = np.percentile(timings, [50, 95]).round(2).tolist()
    print(path.name, "单视野" if full_only else "三视野", summary, percentiles, flush=True)
    return {"模型": path.name, "摘要": hashlib.sha256(path.read_bytes()).hexdigest(),
            "视野数": 1 if full_only else 3, "推理后端": model.provider,
            "计时帧数": len(timings), "毫秒中位数和95分位": percentiles,
            "标注数、检测数、通过实体复核数": summary, "各帧组别、建轨分数、实体复核": details}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("models", nargs="+", type=Path)
    parser.add_argument("--both", action="store_true", help="同时比较旧版三视野和单视野")
    parser.add_argument("--chain", action="store_true", help="同时统计连战留出集，分开计数遮挡与截断目标")
    parser.add_argument("--rounds", type=int, default=2)
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    results = [compare(path, mode, args.rounds, chain=args.chain) for path in args.models
               for mode in ((False, True) if args.both else (True,))]
    if args.out:
        args.out.write_text(json.dumps(results, ensure_ascii=False, indent=2), encoding="utf8")
