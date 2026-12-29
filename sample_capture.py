"""只读采集飞飞游戏视口，用于后续人工标注和 YOLO 训练。"""

from datetime import datetime
import json
import os
from pathlib import Path
import queue
import shutil
import sys
import threading
import time
import tkinter as tk
from tkinter import ttk

import cv2

from hud import read_hud
from minimap import map_visible
import win_game as game
from wgc_capture import Stream


ROOT = Path(sys.executable).resolve().parent.parent if getattr(sys, "frozen", False) else Path(__file__).resolve().parent
OUTPUT = ROOT / "采集素材"
LIMIT = 600
SECONDS = 900
RESERVE = 2 * 1024**3


def check_drive(folder):
    drive = folder.resolve().drive.upper()
    if not drive or drive == os.environ.get("SystemDrive", "C:").upper():
        raise OSError("请将采集器放回非系统盘的项目目录")


def viewport(frame):
    """保留游戏原始分辨率和四边，只去掉角色面板左上方的浏览器界面。"""
    hud = read_hud(frame)
    if hud is None:
        return None
    x, y = hud.origin
    image = frame[y:, x:]
    if image.shape[0] < 360 or image.shape[1] < 600:
        return None
    # 用右边界的小地图复核，避免把浏览器侧栏一并存入素材。
    if not map_visible(image, hud.scale):
        return None
    return image, hud.scale


def fingerprint(image):
    """只在去重时降低分辨率，忽略时钟、状态栏和快捷栏的常规变化。"""
    thumb = cv2.resize(image, (384, 176), interpolation=cv2.INTER_AREA)
    thumb[:30, :52] = 0
    thumb[:48, -46:] = 0
    thumb[-12:] = 0
    return thumb


def similar(old, new):
    if old is None:
        return False
    # 用局部变化保留小目标、靠边怪物和亮边变化，避免静止场景连存相同的图。
    change = cv2.absdiff(old, new).max(axis=2)
    local = cv2.boxFilter(change, cv2.CV_32F, (12, 12))
    return change.mean() < 1.4 and local.max() < 7.


class Batch:
    def __init__(self, folder):
        check_drive(folder)
        self.code = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
        self.folder = folder / self.code
        self.folder.mkdir(parents=True)
        self.count = self.skipped = self.size = 0
        self.previous = self.layout = None

    def save(self, image, scale, elapsed):
        thumb = fingerprint(image)
        layout = image.shape, scale
        if self.layout == layout and similar(self.previous, thumb):
            self.skipped += 1
            return False
        if shutil.disk_usage(self.folder).free < RESERVE:
            raise OSError("磁盘剩余不足 2 GB，已停止采集")
        ok, data = cv2.imencode(".png", image, [cv2.IMWRITE_PNG_COMPRESSION, 2])
        if not ok:
            raise OSError("图片编码失败")
        name = f"play_{self.code}_{self.count+1:04}.png"
        path = self.folder / name
        temp = path.with_suffix(".tmp")
        with temp.open("xb") as f:
            f.write(data.tobytes())
        temp.rename(path)
        self.count += 1
        self.size += data.nbytes
        self.previous, self.layout = thumb, layout
        row = {"文件": name, "批次": self.code, "经过秒数": round(elapsed, 2),
               "宽": image.shape[1], "高": image.shape[0], "界面缩放": scale}
        with (self.folder / "采集清单.jsonl").open("a", encoding="utf8") as f:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
        return True


def collect(binding, folder, stop, report, *, limit=LIMIT, duration=SECONDS):
    """只读取指定句柄，遇到窗口身份变化立即结束，绝不切换到桌面或其他窗口。"""
    batch = Batch(folder)
    start = time.monotonic()
    stream = None
    last_frame = start
    message = "采集已结束"
    try:
        while not stop.is_set():
            now = time.monotonic()
            if now - start >= duration or batch.count >= limit:
                message = "本批次已完成"
                break
            if game.identify(binding.hwnd) != binding:
                message = "游戏标签或窗口已变化，已停止"
                break
            window = game.client_window(binding)
            if stream and (not window or stream.closed or now - last_frame > 4):
                stream.close()
                stream = None
            state = "请恢复游戏窗口，保持游戏标签可见"
            if window:
                if stream is None:
                    stream = Stream(window)
                    last_frame = now
                sample = stream.read_timed() if stream.wait_for_frame(.35) else None
                state = "等待新画面，请勿最小化游戏"
                if sample is not None:
                    last_frame = time.monotonic()
                    if game.client_window(binding) != window or stop.is_set():
                        continue
                    view = viewport(sample[1])
                    state = "请显示左上角色面板和右上小地图，关闭浏览器侧栏"
                    if view is not None and not stop.is_set() and game.identify(binding.hwnd) == binding:
                        saved = batch.save(*view, now - start)
                        state = "采集中，可切回游戏" if saved else "画面相似，已跳过这张"
            report(batch, state)
            if batch.count < limit:
                stop.wait(max(0., 1. - (time.monotonic() - now)))
    finally:
        if stream:
            stream.close()
    return batch, message


class Collector:
    def __init__(self, root, check=None):
        self.root, self.check = root, check
        self.events = queue.SimpleQueue()
        self.worker = None
        self.closing = False
        self.success = False
        self.folder = OUTPUT
        root.title("飞飞 · 训练画面采集")
        root.configure(bg="#edf3f6")
        root.resizable(False, False)
        root.protocol("WM_DELETE_WINDOW", self.close)
        root.option_add("*Font", "{Microsoft YaHei UI} 10")
        header = tk.Frame(root, bg="#162b41", padx=19, pady=14)
        header.pack(fill="x")
        tk.Label(header, text="飞飞   /   训练画面采集", font=("Microsoft YaHei UI", 15, "bold"),
                 bg="#162b41", fg="white").pack(anchor="w")
        tk.Label(header, text="只读采集   ·   不操作角色   ·   仅保存到本机", fg="#bce4df",
                 bg="#162b41").pack(anchor="w", pady=(4, 0))
        box = tk.Frame(root, bg="white", padx=15, pady=14)
        box.pack(fill="x", padx=14, pady=(14, 0))
        tk.Label(box, text="选择 Chrome 游戏窗口", bg="white", fg="#162b41").pack(anchor="w")
        row = tk.Frame(box, bg="white")
        row.pack(fill="x", pady=(6, 0))
        self.selector = ttk.Combobox(row, state="readonly", width=34)
        self.selector.pack(side="left", expand=True, fill="x")
        self.refresh_button = ttk.Button(row, text="刷新", width=7, command=self.refresh)
        self.refresh_button.pack(side="right", padx=(8, 0))
        self.total = tk.Label(box, text="已保存 0 张", bg="white", fg="#086d65",
                              font=("Microsoft YaHei UI", 13, "bold"))
        self.total.pack(anchor="w", pady=(14, 2))
        self.bar = ttk.Progressbar(box, maximum=LIMIT)
        self.bar.pack(fill="x", pady=(2, 8))
        self.status = tk.Label(box, bg="white", fg="#294861", wraplength=385, justify="left")
        self.status.pack(anchor="w")
        tk.Label(root, text="每秒检查一帧，自动跳过相似画面。\n每批最多 600 张或 15 分钟。请勿最小化游戏。\n游戏内聊天也会入图，采集前请隐藏私聊。",
                 bg="#edf3f6", fg="#486277", justify="left").pack(anchor="w", padx=18, pady=10)
        self.button = tk.Button(root, text="开始采集", command=self.toggle, bg="#086d65", fg="white",
                                font=("Microsoft YaHei UI", 11, "bold"), relief="flat", pady=8)
        self.button.pack(fill="x", padx=14)
        ttk.Button(root, text="打开素材目录", command=self.open_folder).pack(pady=10)
        self.refresh()
        root.after(100, self.poll)

    def refresh(self):
        self.games = game.list_games()
        self.selector.set("")
        self.selector.configure(values=[item.label for item in self.games])
        if len(self.games) == 1:
            self.selector.current(0)
        self.status.configure(text="进入游戏后点击刷新" if not self.games else "选好角色后点击开始采集")

    def open_folder(self):
        try:
            check_drive(self.folder)
            self.folder.mkdir(parents=True, exist_ok=True)
            os.startfile(self.folder)
        except OSError as error:
            self.status.configure(text=f"无法打开目录，{error}")

    def toggle(self):
        if self.worker:
            self.stop.set()
            self.button.configure(state="disabled", text="正在结束采集")
            return
        index = self.selector.current()
        if index < 0:
            self.status.configure(text="请先选择游戏窗口")
            return
        self.stop = threading.Event()
        self.button.configure(text="停止采集", bg="#a23f39")
        self.selector.configure(state="disabled")
        self.refresh_button.configure(state="disabled")
        self.total.configure(text="已保存 0 张")
        self.bar.configure(value=0)
        self.status.configure(text="正在读取绑定窗口")
        self.worker = threading.Thread(target=self.run, args=(self.games[index],))
        self.worker.start()

    def run(self, binding):
        def report(batch, state, done=False):
            self.events.put((batch.folder, batch.count, batch.size, state, done))

        try:
            folder = ROOT / "build" / "采集验收" if self.check else OUTPUT
            options = dict(limit=3, duration=12) if self.check else {}
            batch, state = collect(binding, folder, self.stop, report, **options)
            report(batch, state, True)
        except Exception as error:
            self.events.put((None, 0, 0, f"采集已停止，{error}", True))

    def poll(self):
        while not self.events.empty():
            folder, count, size, state, done = self.events.get()
            if folder:
                self.folder = folder
                self.total.configure(text=f"已保存 {count} 张    ·    {size/1024**2:.1f} MB")
                self.bar.configure(value=count)
            self.status.configure(text=state)
            if done:
                self.worker.join()
                self.worker = None
                if self.closing or self.check:
                    self.success = count > 0
                    self.root.destroy()
                    return
                self.selector.configure(state="readonly")
                self.refresh_button.configure(state="normal")
                self.button.configure(state="normal", text="开始新一批", bg="#086d65")
        self.root.after(100, self.poll)

    def close(self):
        if self.worker:
            self.closing = True
            self.toggle()
        else:
            self.root.destroy()


def main():
    game.enable_dpi()
    check = None
    if len(sys.argv) > 1:
        if len(sys.argv) != 2 or not sys.argv[1].startswith("--只读验收="):
            return 2
        check = int(sys.argv[1].split("=", 1)[1], 16)
        if not check:
            return 2
    root = tk.Tk()
    if check:
        root.withdraw()
    app = Collector(root, check)
    if check:
        selected = next((i for i, game_window in enumerate(app.games) if game_window.hwnd == check), None)
        if selected is None:
            root.destroy()
            return 2
        app.selector.current(selected)
        root.after(0, app.toggle)
    root.mainloop()
    return int(bool(check) and not app.success)


if __name__ == "__main__":
    sys.exit(main())
