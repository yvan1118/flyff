"""把安全版及其连战微调版的同名浮点权重等比平均，导出单个离线检测模型。"""

import hashlib
import os
from pathlib import Path
import shutil
import tempfile


ROOT = Path(__file__).resolve().parents[1]
RUNS = ROOT / "build/yolo/runs"
DEST = ROOT / "build/relearn/chain_avg.onnx"
TEMP = Path("E:/CodexData/临时文件/飞飞助手/权重平均")


def main():
    TEMP.mkdir(parents=True, exist_ok=True)
    for key in ("TMP", "TEMP", "TMPDIR"):
        os.environ[key] = str(TEMP)
    for key in ("YOLO_CONFIG_DIR", "TORCH_HOME", "MPLCONFIGDIR", "CUDA_CACHE_PATH"):
        (TEMP / key).mkdir(exist_ok=True)
        os.environ[key] = str(TEMP / key)
    os.environ.update(YOLO_OFFLINE="true", YOLO_AUTOINSTALL="false")
    os.chdir(TEMP)

    import torch
    import yaml
    from ultralytics import YOLO

    safe_path = RUNS / "safe_n/weights/best.pt"
    chain_path = RUNS / "chain_n/weights/best.pt"
    args = yaml.safe_load((RUNS / "chain_n/args.yaml").read_text(encoding="utf8"))
    if not (ROOT / args["model"]).samefile(safe_path):
        raise ValueError("连战权重没有以安全版最佳权重为起点")
    safe, chain = YOLO(str(safe_path)), YOLO(str(chain_path))
    left, right = safe.model.state_dict(), chain.model.state_dict()
    if safe.names != chain.names or left.keys() != right.keys():
        raise ValueError("模型类别或参数名不一致")
    floating = 0
    with torch.no_grad():
        for key, tensor in right.items():
            other = left[key]
            if other.shape != tensor.shape or other.dtype != tensor.dtype:
                raise ValueError(f"参数形状或类型不一致 {key}")
            # 浮点参数及归一化统计量用等权均值，整数计数器等保留连战版的值。
            if tensor.is_floating_point():
                tensor.copy_((tensor.float() + other.float()) * .5)
                if not torch.isfinite(tensor).all():
                    raise ValueError(f"权重出现无效数值 {key}")
                floating += 1
    print("平均浮点张量", floating, "保留非浮点张量", len(right) - floating)
    with tempfile.TemporaryDirectory(dir=TEMP) as folder:
        # 导出器根据 pt_path 决定写入位置，避免覆盖两次训练原有的导出文件。
        chain.model.pt_path = str(Path(folder) / "chain_avg.pt")
        path = chain.export(format="onnx", imgsz=(448, 960), opset=17,
                            simplify=False, dynamic=False, nms=False, device="cpu")
        with Path(path).open("rb") as src, DEST.open("xb") as dst:
            shutil.copyfileobj(src, dst)
    print("导出完成", DEST, hashlib.sha256(DEST.read_bytes()).hexdigest())


if __name__ == "__main__":
    main()
