"""显示模型在一张离线样本上返回的原始框，以及通过身体复核的落点。"""

from pathlib import Path
import os
import sys

import cv2
from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from yolo_vision import Detector
from yolo_tracker import Tracker
from targets import tracked_aims
from hud import read_hud


def preview(path, output):
    frame = cv2.imread(str(path))
    hud = read_hud(frame)
    if hud is None:
        raise ValueError("无法定位游戏视口")
    x, y = hud.origin
    frame = frame[y:, x:]
    tracks = Tracker().update(Detector().detect(frame), 1)
    checks = {t.track_id: aim for aim, t in tracked_aims(frame, tracks, hud.scale).values()}
    canvas = Image.new("RGB", (frame.shape[1], frame.shape[0]+70), "#13273a")
    canvas.paste(Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)), (0, 70))
    draw = ImageDraw.Draw(canvas)
    family = str(Path(os.environ["WINDIR"]) / "Fonts/msyh.ttc")
    font = ImageFont.truetype(family, 18)
    names = ("红蘑菇", "象牙甲虫", "独眼蝠")
    header = f"飞飞助手   /   YOLO11   ·   单帧实拍检测        候选 {len(tracks)}    ｜    实体复核 {len(checks)}"
    draw.text((26, 18), header, fill="white", font=ImageFont.truetype(family, 23))
    draw.text((frame.shape[1]-635, 21), "青框为已核对的身体，黄框仅为模型候选。图中未执行点击。", font=font, fill="#c4d7e6")
    for t in tracks:
        a,b,c,d = map(round, t.box)
        b += 70
        d += 70
        color = "#4df8d4" if t.track_id in checks else "#ffcd62"
        draw.rectangle((a,b,c,d),outline="#061d27",width=5)
        draw.rectangle((a+1,b+1,c-1,d-1),outline=color,width=3)
        tag = f"{names[t.cls]} {t.confidence:.0%}"
        w = round(font.getlength(tag)) + 18
        tx = max(0, min(a, frame.shape[1]-w))
        draw.rectangle((tx,b-30,tx+w,b), fill=color)
        draw.text((tx+8,b-29),tag,fill="#0a1726",font=font)
    canvas.save(output)


if __name__ == "__main__":
    preview(ROOT / ".samples/proof_reconnect_live4.png", ROOT / ".samples/YOLO实拍检测.png")
