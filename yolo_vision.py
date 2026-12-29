"""飞飞普通怪检测。使用本地固定形状模型，在游戏视口内还原实测框。"""

from pathlib import Path
import sys
import time
import threading

import cv2
import numpy as np

from yolo_tracker import Tracker


WIDTH, HEIGHT = 960, 448
KINDS = ("蘑菇", "甲虫", "蝠", "邪精灵", "迪米", "山岭剑龙", "蓝纹海马")
MODEL_PATH = Path(getattr(sys, "_MEIPASS", Path(__file__).parent)) / "models" / "monsters.onnx"


def prepare(frame, size=(WIDTH, HEIGHT)):
    """等比例缩放并补灰边，记录实际取整后的宽高和偏移。"""
    h, w = frame.shape[:2]
    width, height = size
    scale = min(width / w, height / h)
    nw, nh = max(1, round(w * scale)), max(1, round(h * scale))
    left, top = (width - nw) // 2, (height - nh) // 2
    resized = frame if (nw, nh) == (w, h) else cv2.resize(frame, (nw, nh), interpolation=cv2.INTER_LINEAR)
    pixels = cv2.copyMakeBorder(resized, top, height - nh - top, left, width - nw - left,
                                cv2.BORDER_CONSTANT, value=(114, 114, 114))
    tensor = cv2.dnn.blobFromImage(pixels, 1 / 255., swapRB=True)
    return tensor, (left, top, nw, nh, w, h)


def decode(output, geometry, threshold):
    """兼容三类基线和七类新权重，其余模型输出一律拒绝。"""
    if output.ndim != 3 or output.shape[0] != 1 or output.shape[1] not in (7, 4 + len(KINDS)):
        raise ValueError("检测模型输出的怪物类别数量不匹配")
    preds = output[0].T
    score = np.max(preds[:, 4:], axis=1)
    keep = (score >= threshold) & (score <= 1) & np.isfinite(preds).all(axis=1)
    if not keep.any():
        return []
    rows, scores = preds[keep], score[keep]
    left, top, nw, nh, w, h = geometry
    boxes = rows[:, :4].copy()
    boxes[:, :2] -= boxes[:, 2:] / 2
    boxes[:, :2] -= (left, top)
    boxes *= (w / nw, h / nh, w / nw, h / nh)
    classes = np.argmax(rows[:, 4:], axis=1)
    found = []
    for i in cv2.dnn.NMSBoxes(boxes.tolist(), scores.tolist(), 0., .45, top_k=100):
        x, y, bw, bh = map(float, boxes[i])
        if bw < 3 or bh < 3 or x < 0 or y < 0 or x + bw > w or y + bh > h:
            continue
        found.append((x, y, x + bw, y + bh, float(scores[i]), int(classes[i])))
    return found


class _Network:
    def __init__(self, path=MODEL_PATH, log=print):
        import onnxruntime as ort
        opts = ort.SessionOptions()
        opts.intra_op_num_threads = 2
        opts.inter_op_num_threads = 1
        opts.enable_mem_pattern = False
        opts.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
        opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        opts.log_severity_level = 3
        providers = ["CPUExecutionProvider"]
        if "DmlExecutionProvider" in ort.get_available_providers():
            providers.insert(0, "DmlExecutionProvider")
        self.session = ort.InferenceSession(str(path), sess_options=opts, providers=providers)
        self.provider = self.session.get_providers()[0]
        inp = self.session.get_inputs()[0]
        if inp.shape[:2] != [1, 3] or inp.shape[2:] not in ([448, 960], [736, 1568], [896, 1856], [928, 1920]):
            raise ValueError("模型输入尺寸不符")
        self.size = tuple(inp.shape[2:][::-1])
        self.classes = self.session.get_outputs()[0].shape[1] - 4
        if self.classes not in (3, 7):
            raise ValueError("模型类别不匹配")
        self.name = inp.name
        self._lock = threading.Lock()
        log(f"YOLO11 模型载入，{self.provider}，{self.classes} 类，{self.size[0]}×{self.size[1]}")

    def detect(self, frame, threshold=.20):
        """按训练时的视口比例做一次全景推理，候选都来自同一帧。"""
        tensor, geometry = prepare(frame, self.size)
        with self._lock:
            output = self.session.run(None, {self.name: tensor})[0]
        return decode(output, geometry, threshold)


def merge_views(base, detailed):
    """同一帧中近距离旧类使用原模型的稳定框，小目标和新怪由高分辨率补齐。"""
    merged = list(base)
    for item in detailed:
        l, t, r, b, score, kind = item
        x, y = (l+r)/2, (t+b)/2
        for index, (a, u, c, v, prior, k) in enumerate(merged):
            if (a <= x <= c and u <= y <= v) or (l <= (a+c)/2 <= r and t <= (u+v)/2 <= b):
                if prior < .4 <= score or (kind != k and score > prior+.20):
                    merged[index] = item
                break
        else:
            merged.append(item)
    return sorted(merged, key=lambda row: -row[4])


class Detector:
    def __init__(self, path=MODEL_PATH, log=print, *, companion=None):
        self.primary = _Network(path, log)
        self.provider = self.primary.provider
        if companion is None and Path(path).resolve() == MODEL_PATH.resolve() and self.primary.classes == 7:
            companion = MODEL_PATH.with_name("close.onnx")
        self.close_range = _Network(companion, log) if companion else None
        if self.close_range and self.close_range.classes != 3:
            raise ValueError("近距离补充权重必须对应原三类")

    def detect(self, frame, threshold=.20):
        found = self.primary.detect(frame, threshold)
        if not self.close_range:
            return found
        # 新物种聚集区不重复运行三类网络；目标消失或混有原三类时自动复核。
        if any(t[5] >= 3 and t[4] >= .4 for t in found) and not any(t[5] < 3 for t in found):
            return found
        return merge_views(self.close_range.detect(frame, threshold), found)


class Vision:
    """每个游戏会话独立维护轨迹，脱离窗口时禁止沿用旧目标。"""

    def __init__(self, detector, log):
        self.detector, self.log = detector, log
        self.report_at = None
        self.count = self.total = 0
        self.tracker = Tracker(high=.40, low=.20)
        self.reset()

    def reset(self):
        self.tracker.reset()
        self.layout = None
        self.last_at = None

    def observe(self, frame, hud, timestamp):
        key = (frame.shape, hud.origin, hud.scale)
        if self.layout != key or self.last_at is None or timestamp - self.last_at > .55:
            self.reset()
        self.layout, self.last_at = key, timestamp
        x, y = hud.origin
        began = time.perf_counter()
        rows = self.detector.detect(frame[y:, x:])
        tracks = self.tracker.update(rows, timestamp)
        cost = (time.perf_counter() - began) * 1000
        if self.report_at is None:
            self.log(f"YOLO 首帧 {len(tracks)} 个候选，检测和跟踪 {cost:.1f} 毫秒")
            self.report_at = timestamp
        else:
            self.total += cost
            self.count += 1
            dt = timestamp - self.report_at
            if dt >= 5:
                self.log(f"YOLO 采集检测 {self.count/dt:.1f} 帧/秒，检测和跟踪平均 {self.total/self.count:.1f} 毫秒，本帧 {len(tracks)} 个候选")
                self.report_at = timestamp
                self.count = self.total = 0
        return tracks, cost
