"""在项目的独立环境训练普通怪检测器，导出固定形状的 ONNX。"""

import argparse
import hashlib
import os
from pathlib import Path
import shutil

ROOT = Path(__file__).resolve().parents[1]
WORK = ROOT / "build" / "yolo"
BASE_SHA256 = "0ebbc80d4a7680d14987a577cd21342b65ecfd94632bd9a8da63ae6417644ee1"
SMALL_SHA256 = "85a76fe86dd8afe384648546b56a7a78580c7cb7b404fc595f97969322d502d5"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--epochs", type=int, default=28)
    parser.add_argument("--batch", type=int, default=8)
    parser.add_argument("--run", default="field")
    parser.add_argument("--export", type=Path, help="只导出指定的本地训练结果")
    parser.add_argument("--extra", action="store_true", help="从第一版最佳权重补训近距离样本")
    parser.add_argument("--size", choices=("n", "s"), default="n", help="选择基础模型尺寸")
    parser.add_argument("--dataset", type=Path, help="指定整理后的训练集配置")
    parser.add_argument("--initial", type=Path, help="指定本地训练得到的初始权重")
    parser.add_argument("--dest", type=Path, help="候选模型导出位置，不直接覆盖交付模型")
    parser.add_argument("--lr", type=float, help="初始学习率")
    parser.add_argument("--expand", action="store_true", help="保留原三类检测头，增加四种新怪")
    parser.add_argument("--delivery", action="store_true", help="使用交付的七类模型分辨率导出")
    args = parser.parse_args()
    for key in ("export", "dataset", "initial", "dest"):
        if getattr(args, key):
            setattr(args, key, getattr(args, key).resolve())
    WORK.mkdir(exist_ok=True, parents=True)
    os.chdir(WORK)
    for key, name in (("YOLO_CONFIG_DIR", "settings"), ("TORCH_HOME", "torch"),
                      ("MPLCONFIGDIR", "matplotlib"), ("CUDA_CACHE_PATH", "cuda")):
        os.environ[key] = str(WORK / name)
        (WORK / name).mkdir(exist_ok=True)
    os.environ["YOLO_OFFLINE"] = "true"
    os.environ["YOLO_AUTOINSTALL"] = "false"
    import torch
    from ultralytics import YOLO, settings

    settings.update({"sync": False, "runs_dir": str(WORK / "runs"),
                     "weights_dir": str(WORK), "datasets_dir": str(ROOT / "build")})
    weights = args.export
    if weights is None:
        base = WORK / f"yolo11{args.size}.pt"
        expected = BASE_SHA256 if args.size == "n" else SMALL_SHA256
        if hashlib.sha256(base.read_bytes()).hexdigest() != expected:
            raise RuntimeError("预训练权重校验失败")
        if not torch.cuda.is_available():
            raise RuntimeError("当前训练环境未检测到 CUDA")
        print("训练设备", torch.cuda.get_device_name(0), flush=True)
        data = "yolo_extra" if args.extra else "yolo_data"
        initial = args.initial or (WORK / "runs/field/weights/best.pt" if args.extra else base)
        model = YOLO(str(initial))
        trainer = None
        if args.expand:
            from ultralytics.models.yolo.detect import DetectionTrainer

            class ExpandTrainer(DetectionTrainer):
                def get_model(self, cfg=None, weights=None, verbose=True):
                    net = super().get_model(cfg, weights, verbose)
                    old, new = weights.model[-1], net.model[-1]
                    if (old.nc, new.nc) != (3, 7):
                        raise ValueError("扩展训练需要三类初始模型和七类数据集")
                    # 输出通道数量不一致时，默认加载会丢弃原来的分类层。
                    with torch.no_grad():
                        for src, dst in zip(old.cv3, new.cv3, strict=True):
                            for key in ("weight", "bias"):
                                getattr(dst[-1], key)[:3].copy_(getattr(src[-1], key))
                    return net

            trainer = ExpandTrainer
        model.train(trainer=trainer, data=str(args.dataset or ROOT / "build" / data / "data.yaml"), device=0,
                    project=str(WORK / "runs"), name=args.run, epochs=args.epochs,
                    batch=args.batch, workers=0, imgsz=960, rect=True, cache="ram",
                    seed=142, optimizer="AdamW", lr0=args.lr or (.00045 if args.extra else .0012), lrf=.06, patience=9,
                    warmup_epochs=1.5, cos_lr=True, amp=True, deterministic=False,
                    mosaic=0, close_mosaic=0, mixup=0, degrees=0, translate=.045,
                    scale=.18, fliplr=.35, hsv_h=.008, hsv_s=.32, hsv_v=.34,
                    plots=False, verbose=False, save=True)
        weights = model.trainer.best
        del model
        torch.cuda.empty_cache()
    size = (896, 1856) if args.delivery else (448, 960)
    path = YOLO(str(weights)).export(format="onnx", imgsz=size, opset=17,
                                     simplify=False, dynamic=False, nms=False, device="cpu")
    dest = args.dest or WORK / ("extra.onnx" if args.extra else "monsters.onnx")
    dest.parent.mkdir(exist_ok=True, parents=True)
    shutil.copyfile(path, dest)
    print("导出完成", dest, hashlib.sha256(dest.read_bytes()).hexdigest(), flush=True)


if __name__ == "__main__":
    main()

