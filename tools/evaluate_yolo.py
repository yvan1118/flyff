"""离线评测固定 ONNX 在人工抽样点上的命中情况及完整检测耗时。"""

import argparse
from collections import Counter
import json
import math
from pathlib import Path
import sys
from time import perf_counter_ns

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if __name__ == "__main__":
    sys.path.insert(0, str(ROOT))
CLASSES = ("红蘑菇", "象牙甲虫", "独眼蝠")
DANGERS = ("巨型怪", "NPC", "角色")
THRESHOLDS = (0.20, 0.30, 0.40, 0.50)
WARMUP, ROUNDS = 3, 4


def load_samples(samples=None):
    samples = samples or ROOT / ".samples"
    labels = json.loads(Path(__file__).with_name("yolo_holdout.json").read_text(encoding="utf-8"))
    frames = {}
    for name in labels:
        raw = np.fromfile(samples / name, dtype=np.uint8)
        frame = cv2.imdecode(raw, cv2.IMREAD_COLOR)
        if frame is None or frame.shape != (855, 1920, 3):
            raise ValueError(f"{name} 无法读取或尺寸与原始标注不一致")
        frames[name] = frame
    return labels, frames


def benchmark(detector, frames):
    """先预热，再计时整个检测调用。首轮结果用来评测，每张图只计一次。"""
    for frame in list(frames.values())[:WARMUP]:
        detector.detect(frame, threshold=THRESHOLDS[0])
    predictions = {}
    elapsed = []
    for turn in range(ROUNDS):
        for name, frame in frames.items():
            start = perf_counter_ns()
            boxes = detector.detect(frame, threshold=THRESHOLDS[0])
            elapsed.append((perf_counter_ns() - start) / 1e6)
            if turn == 0:
                predictions[name] = sorted(
                    [[float(x1), float(y1), float(x2), float(y2), float(score), int(cls)]
                     for x1, y1, x2, y2, score, cls in boxes],
                    key=lambda box: box[4], reverse=True,
                )
    p50, p95 = np.percentile(elapsed, [50, 95])
    return predictions, {
        "预热次数": WARMUP, "轮数": ROUNDS, "计时次数": len(elapsed), "置信度": THRESHOLDS[0],
        "p50毫秒": round(float(p50), 3), "p95毫秒": round(float(p95), 3),
        "每轮逐图毫秒": [[round(t, 3) for t in elapsed[i:i + len(frames)]]
                         for i in range(0, len(elapsed), len(frames))],
    }


def match(points, boxes, threshold, *, danger=False):
    """每张图内优先匹配高置信度框。危险点不限制检测类别，同一点只计一次。"""
    used = set()
    hits = []
    for i, (left, top, right, bottom, score, cls) in enumerate(boxes):
        if score < threshold:
            continue
        cx, cy = (left + right) / 2, (top + bottom) / 2
        candidates = []
        for j, (x, y, radius, label) in enumerate(points):
            if j in used or (not danger and label != cls):
                continue
            distance = math.hypot(cx - x, cy - y)
            if distance <= radius:
                candidates.append((distance, j))
        if candidates:
            distance, j = min(candidates)
            used.add(j)
            hits.append({"标注序号": j, "检测框序号": i, "中心距离": round(distance, 2)})
    return hits


def evaluate(labels, predictions, threshold):
    totals, hits = Counter(), Counter()
    details = {}
    for name, annotation in labels.items():
        boxes = predictions[name]
        detail = {"检测框数": sum(box[4] >= threshold for box in boxes)}
        for key, title in (("positives", "目标命中"), ("negatives", "危险点命中")):
            points = annotation[key]
            found = match(points, boxes, threshold, danger=key == "negatives")
            totals.update(point[3] for point in points)
            hits.update(points[item["标注序号"]][3] for item in found)
            detail[title] = found
        details[name] = detail

    def group(keys, names):
        return {name: {"命中": hits[key], "总数": totals[key]} for key, name in zip(keys, names)}

    return {"目标": group(range(len(CLASSES)), CLASSES), "危险点": group(DANGERS, DANGERS),
            "逐图": details}


def print_table(results, group):
    print(group + "（命中数/标注数）")
    print("阈值", *next(iter(results.values()))[group], "合计", sep="\t")
    for threshold, result in results.items():
        rows = result[group].values()
        entries = [f"{row['命中']}/{row['总数']}" for row in rows]
        total = f"{sum(row['命中'] for row in rows)}/{sum(row['总数'] for row in rows)}"
        print(threshold, *entries, total, sep="\t")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, required=True, help="待评测的固定 ONNX 文件")
    parser.add_argument("--output", type=Path, default=ROOT / "build/yolo/评测.json",
                        help="详细评测结果的 JSON 路径")
    args = parser.parse_args()
    if args.model.suffix.lower() != ".onnx" or not args.model.is_file():
        parser.error("请用 --model 指定存在的 ONNX 文件")
    if args.output.suffix.lower() != ".json":
        parser.error("--output 应为 JSON 文件路径")
    from yolo_vision import Detector

    labels, frames = load_samples()
    detector = Detector(args.model, log=print)
    predictions, timings = benchmark(detector, frames)
    results = {f"{t:.2f}": evaluate(labels, predictions, t) for t in THRESHOLDS}
    note = "仅统计人工抽样点，未标注区域不计误报。危险点命中越少越好。"
    report = {
        "模型": str(args.model.resolve()), "推理后端": detector.provider, "说明": note,
        "计算方法": "按首轮检测框中心与标注半径匹配，目标须同类。各档复用 0.20 阈值检测结果。",
        "格式": "序号从 0 开始。标注为中心横坐标、纵坐标、半径、类别。检测框为左、上、右、下、置信度、类别。",
        "类别": dict(enumerate(CLASSES)), "图片顺序": list(frames), "耗时": timings,
        "标注": labels, "检测框": predictions, "分档结果": results,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"{detector.provider}，{len(frames)} 张图，{timings['计时次数']} 次完整检测，"
          f"p50 {timings['p50毫秒']} 毫秒，p95 {timings['p95毫秒']} 毫秒")
    print_table(results, "目标")
    print_table(results, "危险点")
    print(note)
    print(f"详细结果已写入 {args.output}")


if __name__ == "__main__":
    main()
