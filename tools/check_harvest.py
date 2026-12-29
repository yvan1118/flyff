"""在原始整幅留出截图评测单帧检测与名字复核，局部标注只统计标出目标的召回。"""

from collections import Counter, defaultdict
import json
from pathlib import Path
import sys
from time import perf_counter

import numpy as np

if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from tools.harvest_data import LAB, NAMES, ROOT, load, rows
from targets import tracked_aims
from yolo_tracker import Tracker
from yolo_vision import Detector


def audit_background(detector):
    """在原图上检查误框复现。背景坐标只用于标注校验及离线验收。"""
    audit = json.loads((LAB / "误框复核.json").read_text(encoding="utf8"))
    marked = defaultdict(set)
    for _, row in rows():
        marked[row["文件"]].update(map(tuple, row["框"]))
    results = {}
    for name, zones in audit["多视角背景"].items():
        if name == audit["文件"]:
            zones = [*zones, *audit["红线排除"].values(), audit["屋檐误报"]]
        for _, l, t, r, b in marked[name]:
            if any(l < u and a < r and t < v and c < b for a, c, u, v in zones):
                raise ValueError(f"{name} 的背景含有正标注")

        def inside(x, y):
            return any(l <= x < r and t <= y < b for l, t, r, b in zones)

        frame = load(name)
        found = detector.detect(frame)
        tracker = Tracker(high=.4, low=.2)
        tracker.update(found, 1.)
        tracks = tracker.update(found, 1.1)
        choices = tracked_aims(frame, tracks, 1.)
        rejected = [d for d in found if inside((d[0]+d[2])/2, (d[1]+d[3])/2)]
        hits = sum(any(cls == k and l <= (x+u)/2 < r and t <= (y+v)/2 < b and score >= .4
                       for x, y, u, v, score, cls in found) for k, l, t, r, b in marked[name])
        results[name] = {
            "背景检测": rejected,
            "背景建轨": sum(inside(*t.center) for t in tracks),
            "背景可悬停": sum(inside(*q) for q, _ in choices.values()),
            "标注": len(marked[name]), "命中": hits,
        }
    return results


def evaluate(detector):
    truth, threats = defaultdict(set), defaultdict(set)
    for _, row in rows(True):
        truth[row["文件"]].update(map(tuple, row["框"]))
        threats[row["文件"]].update(map(tuple, row.get("危险", [])))
    used = json.loads((LAB/"批次划分.json").read_text(encoding="utf8"))
    assert not (set(used["train"]["文件"] + used["val"]["文件"]) & set(truth))
    total, hit, ready = Counter(), Counter(), Counter()
    times, details = [], {}
    for name, labels in truth.items():
        a = load(name)
        start = perf_counter()
        found = detector.detect(a)
        times.append(1000*(perf_counter()-start))
        # 与旧版回放一致，重复喂入当前检测结果，测稳定条件下的复核，不代表真实跨帧跟踪。
        tracker = Tracker(high=.4, low=.2)
        tracker.update(found, 1.)
        tracks = tracker.update(found, 1.1)
        confirmed = tracked_aims(a, tracks, 1.)
        valid = {t.track_id for _, t in confirmed.values()}
        matches, usable = set(), set()
        for t in tracks:
            x, y = t.center
            options = [(k,l,u,r,b) for k,l,u,r,b in labels if k == t.cls and l<=x<r and u<=y<b
                       and (k,l,u,r,b) not in matches]
            if options:
                tag = min(options, key=lambda q:(q[1]+q[3]-2*x)**2+(q[2]+q[4]-2*y)**2)
                matches.add(tag)
                hit[NAMES[t.cls]] += 1
                if t.track_id in valid:
                    usable.add(tag)
                    ready[NAMES[t.cls]] += 1
        for box in labels:
            k,l,u,r,b = box
            total[NAMES[k]] += 1
            x,y = (l+r)/2,(u+b)/2
            if (x-960)**2+(y-460)**2 <= 220**2:
                total["贴身"] += 1
                hit["贴身"] += int(box in matches)
                ready["贴身"] += int(box in usable)
            if min(x,y,1920-x,911-y)<100:
                total["边缘"] += 1
                hit["边缘"] += int(box in matches)
                ready["边缘"] += int(box in usable)
        for l,u,r,b in threats[name]:
            total["危险区"] += 1
            hit["危险区"] += any(l<=t.center[0]<r and u<=t.center[1]<b for t in tracks)
            ready["危险区"] += any(l<=x<r and u<=y<b for (x,y),t in confirmed.values())
        details[name] = {"漏检": sorted(labels-matches), "候选": found,
                         "复核": [[list(p),list(q),t.cls] for p,(q,t) in confirmed.items()]}
    summary = {k:[total[k],hit[k],ready[k]] for k in total}
    timings = np.percentile(times[1:], [50,95]).round(2).tolist()
    if not getattr(sys, "frozen", False):
        print(len(truth), summary, timings, flush=True)
    load.cache_clear()
    return {"标注数、单帧命中数、可悬停数":summary, "中位及95分位毫秒":timings, "明细":details}


if __name__ == "__main__":
    for model in sys.argv[1:]:
        print(model, flush=True)
        result = evaluate(Detector(Path(model)))
        (ROOT/"build/harvest"/(Path(model).stem+"_test.json")).write_text(
            json.dumps(result,ensure_ascii=False,indent=2),encoding="utf8")
