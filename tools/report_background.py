"""为第 56 帧生成离线对照。初筛建议、正式标签和模型实测分别展示。"""

import json
from pathlib import Path
import sys

if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from tools.harvest_data import LAB, ROOT, FILES, NAMES, load, rows
from tools.check_harvest import audit_background
from yolo_vision import Detector


def rect(box, label, color):
    l, t, r, b = box
    return (f'<g stroke="{color}"><title>{label}</title>'
            f'<rect x="{l:.1f}" y="{t:.1f}" width="{r-l:.1f}" height="{b-t:.1f}"/></g>')


def main():
    audit = json.loads((LAB / "误框复核.json").read_text(encoding="utf8"))
    name = audit["文件"]
    boxes = [box for _, row in rows() if row["文件"] == name for box in row["框"]]
    detector = Detector()
    result = audit_background(detector)
    (LAB / "建筑背景回放.json").write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf8")
    score = result[name]
    found = [d for d in detector.detect(load(name)) if d[4] >= .4]
    official = ''.join(rect(box, NAMES[k], "#56ffb3") for k, *box in boxes)
    predicted = ''.join(rect((l,t,r,b), f"{NAMES[k]} {s:.0%}", "#72ddff") for l,t,r,b,s,k in found)
    red = ''.join(rect(box, f"原初筛 {k} 号，已排除", "#ff5265") +
                  f'<text x="{box[0]-3}" y="{box[1]-6}">{k}</text>'
                  for k, box in audit["红线排除"].items())
    prior = rect(audit["屋檐误报"], "旧版屋檐误报区域", "#ffc666")
    src = FILES[name].relative_to(ROOT).as_posix()
    w, h = load(name).shape[1::-1]
    count = sum(r["背景建轨"] for r in result.values())
    html = f"""<!doctype html><html lang="zh-CN"><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>第 56 帧 · 蓝纹海马标注复核</title>
<style>
*{{box-sizing:border-box}}body{{background:#0d1720;color:#ebf5ff;margin:0;font:16px/1.6 "Microsoft YaHei UI",sans-serif}}
main{{max-width:1980px;margin:auto;padding:20px 3vw}}p{{color:#b3c9d9;margin:6px 0 18px}}
h1{{font-size:24px;margin:0}}input{{accent-color:#58d9d0;vertical-align:middle}}label{{cursor:pointer;margin-right:18px}}
figure{{margin:12px 0;position:relative}}img,svg{{display:block;width:100%;height:auto}}svg{{position:absolute;inset:0;fill:none;stroke-width:2.5}}
text{{font:700 19px sans-serif;fill:#ffe3e3;paint-order:stroke;stroke:#600;stroke-width:4}}
#gold:not(:checked)~figure .gold,#model:not(:checked)~figure .model,#red:not(:checked)~figure .red,#prev:not(:checked)~figure .prev{{display:none}}
a{{color:#87cfff}}small{{color:#9dbccc}}
</style><main><h1>蓝纹海马　·　第 56 帧</h1>
<p>保留 {len(boxes)} 个海马标注。新版命中 {score["命中"]} 个，背景误建轨 {score["背景建轨"]} 个。以下图层可独立开关。</p>
<input type="checkbox" id="gold" checked><label style="color:#56ffb3" for="gold">正式训练框</label>
<input type="checkbox" id="model"><label style="color:#72ddff" for="model">新版预测框（≥ 0.40）</label>
<input type="checkbox" id="red"><label style="color:#ff8591" for="red">排除的 9 个初筛框</label>
<input type="checkbox" id="prev"><label style="color:#ffc666" for="prev">旧版屋檐误报区域</label>
<figure><img src="../../{src}" width="{w}" height="{h}" alt="角色大刀与蓝纹海马、树木、屋顶和新手指导员">
<svg viewBox="0 0 {w} {h}"><g class="gold">{official}</g><g class="model" stroke-dasharray="5 2">{predicted}</g>
<g class="red">{red}</g><g class="prev">{prior}</g></svg></figure>
<p>树叶、房屋、引导箭头、角色和新手指导员均未标为普通怪。屋顶上方被遮住的红名目标也不计入正样本。</p>
<small>这张原图参与过训练。第 52 至 57 帧指定背景区域共有 {count} 个误建轨。另有 51 张未用于训练的画面供对照。</small>
　<a href="实拍对照.html">查看留出画面</a>　<a href="../../{src}">打开原图</a></main></html>"""
    (LAB / "第56帧核对.html").write_text(html, encoding="utf8")
    print(score)


if __name__ == "__main__":
    main()
