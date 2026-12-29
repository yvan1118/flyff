"""《飞飞：无限宇宙》YOLO 单窗口战斗助手。"""

from copy import deepcopy
import json
import sys
import time
import tkinter as tk
import winsound
from dataclasses import dataclass, replace
from math import dist
from pathlib import Path
from tkinter import messagebox, ttk

import cv2

import background_input
import win_game as game
from battle import Battle, Decision, Options
from combat_check import CombatCheck
from food_key import food_key
from game_session import FROZEN_REASON, Motion, Session, stale_attack
from hover_outline import hover_patch, outlined
from target_safety import dangerous_target, ordinary_identity
from lock_marker import near_center
from targets import ground_distance, recheck_preview, same_body_point, target_health, verified_aim
from yolo_vision import Detector, Vision


INK = "#162B43"
MUTED = "#50657A"
ACCENT = "#076B66"
GOLD = "#FFCC75"
WHITE = "#FFFFFF"
BG = "#EFF3F7"
FONT = "Microsoft YaHei UI"
F7, F8, F9 = 0x76, 0x77, 0x78
TITLE = "飞飞助手 · YOLO"
FROZEN = getattr(sys, "frozen", False)
APP_FOLDER = Path(sys.executable).parent if FROZEN else Path(__file__).parent / "build"
PREFERENCES = APP_FOLDER / "助手设置.json"
RADII = (8, 12, 16, 24)
DEFAULT_SENSITIVITY = 4


def diagnostic(message):
    """本地记录模型耗时、战斗操作及异常，不保存截图、角色名和窗口标题。"""
    if not FROZEN and "--启动自检" not in sys.argv:
        return
    path = APP_FOLDER / "助手诊断.log"
    try:
        mode = "w" if path.exists() and path.stat().st_size > 128 * 1024 else "a"
        with path.open(mode, encoding="utf-8") as log:
            print(time.strftime("%Y-%m-%d %H:%M:%S"), message, file=log)
    except OSError:
        pass


def _read_settings():
    try:
        data = json.loads(PREFERENCES.read_text(encoding="utf-8-sig"))
        return data if isinstance(data, dict) else {}
    except (OSError, ValueError):
        return {}


def preferences(data=None):
    """读取半径、浮窗和补给偏好，是否限制起点单独读取。"""
    if data is None:
        data = _read_settings()
    radius, overlay = data.get("打怪半径"), data.get("显示浮窗")
    heal, key = data.get("自动补血", True), data.get("食物快捷键", "1")
    threshold = data.get("生命阈值", 70)
    if type(radius) is not int or radius not in RADII:
        radius = Options.radius
    if not isinstance(overlay, bool):
        overlay = True
    if not isinstance(heal, bool):
        heal = True
    if type(threshold) is not int or threshold not in range(30, 96, 5):
        threshold = 70
    # 首次启动只填写快捷键就退出时，配置里还没有半径和浮窗字段。
    return radius, overlay, heal, food_key(key) or "", threshold


def label(parent, text, size=10, color=INK, bold=False, **kwargs):
    return tk.Label(
        parent, text=text, fg=color, bg=parent["bg"], anchor="w",
        font=(FONT, size, "bold" if bold else "normal"), **kwargs,
    )


def timers(hud):
    items = []
    for i, seconds in enumerate(hud.buffs):
        name = hud.names[i] if i < len(hud.names) else f"增益 {i + 1}"
        remaining = f"{seconds // 60:02d}:{seconds % 60:02d}" if seconds >= 0 else "--:--"
        items.append(f"{name} {remaining}")
    return items


@dataclass(frozen=True)
class Hover:
    first: float
    sent: float
    point: tuple[int, int]
    label: tuple[int, int]
    scale: float
    track_id: int | None = None
    before: object = None
    early: bool = False


def current_hover(latest, window, hud, probe, *, selected=None, sensitivity=4):
    """复核更新帧。只允许启动前已存在且保持不变的普通目标栏。"""
    if latest is None:
        return True
    if latest.window != window or latest.image is None or latest.hud is None or latest.reason or latest.lost:
        return False
    if latest.window.timestamp <= window.timestamp:
        return True
    if latest.hud.origin != hud.origin or latest.hud.scale != hud.scale or latest.hud.hp < .25:
        return False
    x, y = hud.origin
    image = latest.image[y:, x:]
    health = target_health(image, hud.scale)
    if selected is None:
        if health is not None:
            return False
    else:
        if (not health or health != target_health(selected, hud.scale)
                or dangerous_target(image, hud.scale) or selected.shape != image.shape):
            return False
        identity = ordinary_identity(image, hud.scale)
        if identity is None or identity != ordinary_identity(selected, hud.scale):
            return False
        # 新出现的近身攻击框或锁定位置突变时继续观察，不补点。
        old, new = near_center(selected, hud.scale), near_center(image, hud.scale)
        if (old is None) != (new is None) or (old and dist(old, new) > 14 * hud.scale):
            return False
    return outlined(image, probe.point, hud.scale, before=probe.before, sensitivity=sensitivity)


class Assistant:
    # 无界面的回放也沿用同一默认档位。
    sensitivity = DEFAULT_SENSITIVITY

    def __init__(self, root, *, detector: Detector, check=False):
        if detector is None:
            raise ValueError("启动助手需要 YOLO 检测器")
        self.root = root
        self.detector = detector
        self.check = check
        self.trial = None
        self.single_trial = False
        self.chain_trial = False
        self.recorded_edge = False
        self.checked = False
        root.title(TITLE)
        root.configure(bg=BG)
        root.resizable(False, False)
        self.running = False
        self.owns_input = False if check else game.acquire_instance()
        self.controller = None
        self.session = None
        self.games = []
        self.pinned = None
        self.motion = Motion()
        self.window = None
        self.ready_at = 0
        self.background = tk.BooleanVar(value=True)
        settings = _read_settings() if FROZEN else {}
        level = settings.get("白边灵敏度")
        self.sensitivity = level if type(level) is int and 1 <= level <= 5 else DEFAULT_SENSITIVITY
        self.sensitivity_var = tk.IntVar(root, value=self.sensitivity)
        self._custom_sensitivity = "白边灵敏度" in settings
        radius, overlay, heal, key, threshold = preferences(settings)
        self.radius = radius
        self.limited = settings.get("限制起点") is True
        self.heal = tk.BooleanVar(value=heal)
        self.overlay_enabled = tk.BooleanVar(value=overlay)
        self.threshold = tk.StringVar(value=str(threshold))
        self.saved_key = key
        self.key = tk.StringVar(value=key)
        self.warning = tk.StringVar(value="60")
        self.last_f7 = self.last_f8 = False
        self.warned_until = []
        self.lock_count = 0
        self.heal_count = 0
        self.controls = []
        self.build_ui()
        self.make_overlay()
        self.refresh_games()
        if not self.games and not check:
            self.root.after(1500, self.wait_for_game)
        if not self.owns_input and not check:
            self.status.config(text="已有助手占用游戏操作，请先关闭另一个实例")
        root.protocol("WM_DELETE_WINDOW", self.close)
        root.after(80, self.tick)

    def build_ui(self):
        top = tk.Frame(self.root, bg=INK, padx=22, pady=16)
        top.pack(fill="x")
        head = tk.Frame(top, bg=INK)
        head.pack(fill="x")
        label(head, TITLE, 16, WHITE, True).pack(side="left")
        self.state = label(head, "已停止", 10, "#A1F5DE", True)
        self.state.pack(side="right")
        self.status = label(top, "选择游戏窗口，按 F8 开始", 10, "#D7E7F6", width=40)
        self.status.pack(fill="x", pady=(6, 0))

        binding = tk.Frame(self.root, bg=WHITE, padx=14, pady=10)
        binding.pack(fill="x", padx=16, pady=(12, 0))
        header = tk.Frame(binding, bg=WHITE)
        header.pack(fill="x")
        label(header, "绑定窗口", 10, INK, True).pack(side="left")
        mode = tk.Checkbutton(
            header, text="后台运行", variable=self.background, command=self.mode_hint,
            bg=WHITE, activebackground=WHITE, fg=ACCENT, font=(FONT, 10, "bold"),
        )
        mode.pack(side="right")
        row = tk.Frame(binding, bg=WHITE)
        row.pack(fill="x", pady=(6, 3))
        self.selector = ttk.Combobox(row, state="readonly", font=(FONT, 10), width=24)
        self.selector.pack(side="left", fill="x", expand=True)
        self.selector.bind("<<ComboboxSelected>>", self.selected)
        refresh = ttk.Button(row, text="刷新", width=6, command=self.refresh_games)
        refresh.pack(side="right", padx=(8, 0))
        self.controls.extend([mode, self.selector, refresh])
        label(binding, "也可切到游戏窗口，按 Ctrl + Alt + F7 绑定。", 9, MUTED).pack(anchor="w")

        panel = tk.Frame(self.root, bg=WHITE, padx=16, pady=13)
        panel.pack(fill="x", padx=16, pady=10)
        self.health = label(panel, "生命  —", 12, INK, True)
        self.health.pack(anchor="w")
        self.bar = tk.Canvas(panel, height=7, bg="#E7EDF2", highlightthickness=0, width=345)
        self.bar.pack(fill="x", pady=(7, 10))
        self.buff = label(panel, "增益时间等待识别", 9, MUTED, justify="left")
        self.buff.pack(fill="x")
        self.counts = label(panel, "掉血 0 轮    经验结算 0 次    补血 0 次", 9, MUTED, justify="left")
        self.counts.pack(fill="x", pady=(9, 0))

        options = tk.Frame(self.root, bg=WHITE, padx=14, pady=11)
        options.pack(fill="x", padx=16)
        settings = tk.Frame(options, bg=WHITE)
        settings.pack(fill="x")
        settings.grid_columnconfigure(1, weight=1)

        def option(row, text, variable):
            box = tk.Checkbutton(
                settings, text=text, variable=variable, bg=WHITE, activebackground=WHITE,
                fg=INK, selectcolor=WHITE, font=(FONT, 10, "bold"), padx=4,
            )
            box.grid(row=row, column=0, sticky="w", pady=3)
            self.controls.append(box)

        def choice(row, text, variable, values, unit):
            line = tk.Frame(settings, bg=WHITE)
            line.grid(row=row, column=1, sticky="e", pady=4)
            label(line, text, 9, MUTED).pack(side="left", padx=6)
            field = ttk.Combobox(
                line, values=values, textvariable=variable, width=4, state="readonly",
                font=(FONT, 10), justify="center",
            )
            field.pack(side="left")
            label(line, unit, 9, MUTED, width=3).pack(side="left", padx=(5, 0))
            self.controls.append(field)

        option(0, "自动补血", self.heal)
        choice(0, "生命低于", self.threshold, list(range(30, 96, 5)), "%")
        bar = tk.Frame(settings, bg=WHITE)
        bar.grid(row=1, column=0, columnspan=2, sticky="ew", padx=5, pady=5)
        label(bar, "回血快捷键", 10, INK, True).pack(side="left")
        self.key_entry = ttk.Entry(bar, textvariable=self.key, width=9, font=(FONT, 10), justify="center")
        self.key_entry.pack(side="left", padx=10)
        self.key_example = label(bar, "如 1、Ctrl+1、Alt+1", 9, MUTED)
        self.key_example.pack(side="left")
        self.controls.append(self.key_entry)
        self.key_entry.bind("<FocusOut>", self.format_food_key)
        self.key_entry.bind("<Return>", self.format_food_key)
        for digit in "1234567890":
            for modifier, name in (("Control", "Ctrl"), ("Alt", "Alt")):
                self.key_entry.bind(f"<{modifier}-KeyPress-{digit}>",
                                    lambda event, k=f"{name}+{digit}": self.capture_food_key(k))
        option(2, "显示浮窗", self.overlay_enabled)
        choice(2, "增益提醒提前", self.warning, ("关", "10", "30", "60", "120"), "秒")

        # 滑块在运行中也可调节，不随绑定和补给控件一起锁定。
        line = tk.Frame(options, bg=WHITE)
        line.pack(fill="x", padx=5, pady=(6, 1))
        label(line, "白边灵敏度", 10, INK, True).pack(side="left")
        self.sensitivity_label = label(line, f"{self.sensitivity} 档", 10, ACCENT, True)
        self.sensitivity_label.pack(side="left", padx=(8, 15))
        label(line, "严格", 9, MUTED).pack(side="left")
        label(line, "宽松", 9, MUTED).pack(side="right")
        self.sensitivity_slider = tk.Scale(
            line, from_=1, to=5, resolution=1, variable=self.sensitivity_var, orient="horizontal",
            showvalue=False, length=130, width=12, sliderlength=21, cursor="hand2",
            bg=WHITE, troughcolor="#D9E7EB", activebackground="#0C8078",
            highlightthickness=1, highlightbackground=WHITE, highlightcolor=ACCENT,
            bd=1, relief="flat", sliderrelief="raised",
        )
        self.sensitivity_slider.pack(side="left", fill="x", expand=True, padx=6)
        self.sensitivity_var.trace_add("write", self._change_sensitivity)

        self.hint = label(self.root, "", 9, MUTED)
        self.hint.pack(anchor="w", padx=18, pady=(10, 7))
        self.mode_hint()
        self.button = tk.Button(
            self.root, text="启动助手    F8", font=(FONT, 11, "bold"),
            bg=ACCENT, fg=WHITE, activebackground="#0A5752", activeforeground=WHITE,
            relief="flat", borderwidth=0, pady=9, cursor="hand2", command=self.toggle,
        )
        self.button.pack(fill="x", padx=16, pady=(0, 8))
        label(self.root, "F8  启动 / 停止      ·      F9  紧急停止", 9, MUTED).pack(pady=(0, 12))

    def _change_sensitivity(self, *_):
        level = self.sensitivity_var.get()
        if level == self.sensitivity or not 1 <= level <= 5:
            return
        self.sensitivity = level
        self.sensitivity_label.config(text=f"{level} 档")
        self.probe = None
        self._custom_sensitivity = True
        diagnostic(f"白边灵敏度调整为 {level} 档，已清空悬停，下一帧生效")
        if FROZEN and not self.check and self.trial is None and self.owns_input:
            settings = _read_settings()
            settings["白边灵敏度"] = level
            try:
                PREFERENCES.write_text(json.dumps(settings, ensure_ascii=False), encoding="utf-8")
            except OSError:
                diagnostic("当前目录无法保存白边灵敏度，本次运行继续有效")

    def capture_food_key(self, key):
        if not self.running:
            self.key.set(key)
            self.format_food_key()
            self.key_entry.selection_range(0, "end")
        return "break"

    def format_food_key(self, event=None):
        key = food_key(self.key.get())
        if key:
            self.key.set(key)
        valid = bool(key) or not self.heal.get()
        self.key_example.config(text="如 1、Ctrl+1、Alt+1" if valid else "请填写一个有效栏位",
                                fg=MUTED if valid else "#B74140")
        return key

    def mode_hint(self):
        self.hint.config(text="可切换窗口。Chrome 完全被遮挡或最小化时可能停止绘制。"
                         if self.background.get() else "前台模式下，切换到其他窗口自动暂停。")

    def selection(self):
        index = self.selector.current()
        return self.games[index] if 0 <= index < len(self.games) else None

    def selected(self, event=None):
        binding = self.selection()
        if binding:
            self.pinned = binding
            self.status.config(text=f"已选中窗口 {binding.hwnd:06X}，按 F8 启动")

    def wait_for_game(self):
        """启动时游戏标签页被盖在同窗口其他标签下面，恢复显示后重新列出，不自动开打。"""
        if self.running or self.games or self.pinned is not None:
            return
        self.refresh_games()
        if not self.games:
            self.root.after(1500, self.wait_for_game)

    def refresh_games(self, preferred=None):
        if self.running:
            return
        old = preferred or self.selection() or self.pinned
        self.games = game.list_games()
        self.selector.set("")
        self.selector.config(values=[item.label for item in self.games])
        if old in self.games:
            self.selector.current(self.games.index(old))
        elif len(self.games) == 1 and old is None:
            self.selector.current(0)
        else:
            self.selector.set("请选择游戏窗口" if self.games else "未找到飞飞窗口")
            self.status.config(text="等待窗口显示游戏页，建议将游戏独立开窗" if not self.games
                               else "请选择游戏窗口，或在游戏中按 Ctrl + Alt + F7")
            return
        self.selected()

    def close(self):
        # 未启动就关闭时也记住合法输入，保留其他设置，验收模式不写用户配置。
        if FROZEN and not self.check and not self.trial:
            key = food_key(self.key.get())
            if key and key != self.saved_key:
                settings = _read_settings()
                settings["食物快捷键"] = key
                try:
                    PREFERENCES.write_text(json.dumps(settings, ensure_ascii=False), encoding="utf-8")
                except OSError:
                    diagnostic("未能保存回血快捷键")
        self.running = False
        if self.session:
            self.session.close()
            self.session.thread.join(timeout=0.45)
        self.root.destroy()

    def make_overlay(self):
        self.overlay = tk.Toplevel(self.root, bg=INK)
        self.overlay.withdraw()
        self.overlay.overrideredirect(True)
        self.overlay_text = label(self.overlay, "", 9, WHITE, True, padx=10, pady=4, justify="left")
        self.overlay_text.pack()
        game.prepare_overlay(self.overlay)
        self.overlay_position = None

    def toggle(self):
        if self.running:
            self.stop("已手动停止")
            return
        key = self.format_food_key()
        if not key and self.heal.get():
            self.status.config(text="回血快捷键无效，请填写 1 或 Ctrl+1 等单个栏位")
            self.key_entry.focus_set()
            self.key_entry.selection_range(0, "end")
            return
        if not key:
            self.key.set(self.saved_key)
        binding = self.selection()
        if binding is None or game.identify(binding.hwnd) != binding:
            self.refresh_games()
            binding = self.selection()
            if binding is None:
                return
        if not self.owns_input and not self.check:
            self.owns_input = game.acquire_instance()
            if not self.owns_input:
                self.status.config(text="已有助手占用游戏操作，请关闭后再按 F8")
                return
        self.controller = Battle(Options(
            attack=True, guided=True, scan=True, dodge=True, patrol=True,
            radius=self.radius, limited=self.limited, heal=self.heal.get(),
            threshold=int(self.threshold.get()), food_key=self.key.get(),
            warn_seconds=0 if self.warning.get() == "关" else int(self.warning.get()),
        ))
        self.probe = None
        self.settled_at = self.first_hover = None
        self.first_attack_start = time.monotonic()
        self.next_report = 0
        self.next_hunt_report = 0
        self.next_stale_log = 0.
        self.first_empty = self.last_click = self.last_lock = None
        self.waiting_damage = False
        vision = Vision(self.detector, diagnostic)
        self.session = Session(binding, self.background.get(), log=diagnostic, vision=vision)
        self.motion = Motion()
        self.last_pause = None
        self.reported_existing = False
        self.last_giant_state = None
        self.lock_count = self.heal_count = 0
        self.combat = self.trial or CombatCheck(diagnostic)
        self.counts.config(text="掉血 0 轮    经验结算 0 次    补血 0 次")
        self.warned_until.clear()
        self.state.config(text="等待游戏")
        self.status.config(text="正在读取绑定的游戏窗口")
        self.button.config(text="停止助手    F9", bg="#B74140")
        for control in self.controls:
            control.configure(state="disabled")
        self.running = True
        self.session.start()
        if FROZEN and not self.check and not self.trial:
            settings = _read_settings()
            settings.update({"打怪半径": self.radius, "限制起点": self.limited,
                        "显示浮窗": self.overlay_enabled.get(),
                        "自动补血": self.heal.get(), "食物快捷键": self.key.get(), "生命阈值": int(self.threshold.get())})
            if self._custom_sensitivity:
                settings["白边灵敏度"] = self.sensitivity
            try:
                PREFERENCES.write_text(json.dumps(settings, ensure_ascii=False), encoding="utf-8")
                self.saved_key = self.key.get()
            except OSError:
                diagnostic("当前目录无法保存设置")
        diagnostic(f"开始{'只读自检' if self.check else '运行'}，后台 {int(self.background.get())}，"
                   f"限制起点 {int(self.limited)}，半径 {self.radius}，白边灵敏度 {self.sensitivity} 档")

    def hide_overlay(self):
        if self.overlay_position is not None:
            game.hide_overlay(self.overlay)
            self.overlay_position = None

    def suspend(self, message):
        self.probe = None
        if message == FROZEN_REASON:
            self.motion = Motion()
            self.settled_at = self.first_hover = None
        if self.running and message != self.last_pause:
            diagnostic("暂停，" + message)
            self.last_pause = message
        if self.window is not None:
            self.controller.reset_tracking()
            self.window = None
            self.health.config(text="生命  —")
            self.bar.delete("all")
            self.buff.config(text="增益时间等待识别")
        self.hide_overlay()
        self.state.config(text="等待新画面" if message == FROZEN_REASON else "已暂停")
        self.status.config(text=message)

    def stop(self, message):
        diagnostic("停止，" + message)
        self.running = False
        if self.session:
            self.session.close()
            self.session = None
        self.suspend(message)
        self.state.config(text="已停止")
        self.button.config(text="启动助手    F8", bg=ACCENT)
        for control in self.controls:
            control.configure(state="readonly" if isinstance(control, ttk.Combobox) else "normal")
        if self.trial:
            mode = (f"小地图估算最远距起点 {self.trial.max_distance:.1f}" if self.limited else "不限起点")
            diagnostic(f"实战结束，目标掉血后结束 {self.trial.finished} 轮，经验结算 {self.trial.confirmed} 轮，{mode}")
            self.root.after_idle(self.close)

    def check_buffs(self, hud):
        """按预计到期时间去重，多个增益同时到期只响一次。"""
        warning = self.controller.options.warn_seconds
        now = time.monotonic()
        self.warned_until = [end for end in self.warned_until if end >= now - 3]
        low = False
        notify = False
        for seconds in hud.buffs:
            if not warning or not 0 <= seconds <= warning:
                continue
            low = True
            end = now + seconds
            if all(abs(end - old) > 3 for old in self.warned_until):
                self.warned_until.append(end)
                notify = True
        if notify:
            winsound.MessageBeep()
        return low

    def display(self, hud, message, state=None):
        self.state.config(text=state or ("后台运行" if self.session.background else "前台运行"))
        self.status.config(text=message)
        self.health.config(text=f"生命  {hud.hp:.0%}")
        self.bar.delete("all")
        color = "#D44748" if hud.hp < self.controller.options.threshold / 100 else ACCENT
        self.bar.create_rectangle(0, 0, self.bar.winfo_width() * hud.hp, 7, width=0, fill=color)
        counts = f"掉血 {self.combat.hits} 轮   经验结算 {self.combat.confirmed} 次   补血 {self.heal_count} 次"
        self.counts.config(text=counts)
        times = timers(hud)
        summary = "    ".join(times) if times else "当前无计时增益"
        self.buff.config(text=summary, wraplength=max(self.bar.winfo_width(), 325))
        low = self.check_buffs(hud)
        if not self.overlay_enabled.get() or not game.is_front(self.window.hwnd):
            self.hide_overlay()
            return
        win = self.window
        info = f"生命 {hud.hp:.0%}    {message}    F9 停止"
        if times:
            info += "\n" + "   ".join(times[:4])
        self.overlay_text.config(text=info, fg=GOLD if low else WHITE)
        # 浏览器工具栏足够高时放在工具栏，否则放在角色面板右侧、目标栏下方。
        x = win.x + int(235 * hud.scale)
        y = win.y + (2 if hud.origin[1] >= 65 * hud.scale else hud.origin[1] + int(74 * hud.scale))
        pos = (x, y, info)
        if pos != self.overlay_position:
            game.show_overlay(self.overlay, x, y)
            self.overlay_position = pos

    def _log_delay(self, reason, window):
        now = time.monotonic()
        if now >= getattr(self, "next_stale_log", 0.):
            self.next_stale_log = now + 1.
            diagnostic(f"{reason}，未点击，当前帧龄 {round((now-window.timestamp)*1000)} 毫秒")

    def execute(self, decision: Decision, window, previous=None):
        # 悬停验收与正常使用复用同一条决策链。这里只验证最后的点击条件，禁止按键、移动和单击。
        if getattr(self, "hover_trial", False):
            if decision.attack and decision.point and self.session.background:
                route = background_input.check_route(window, decision.point)
                self.checked = not route and not stale_attack(window)
                self.stop(f"悬停验收{'通过' if self.checked else '失败'}，落点 {decision.point}，"
                          f"识别至确认 {time.monotonic()-self.first_attack_start:.2f} 秒，未点击")
            elif decision.has_input or decision.stop:
                self.stop(f"悬停验收终止，{decision.message}，未点击")
            return
        if self.check:
            if decision.has_input or decision.stop:
                point = decision.point
                if decision.key and "+" in decision.key:
                    point = self.session.food_position(window, decision.key)
                    if point is None:
                        diagnostic("自检未能确认回血快捷栏，未发送输入")
                        self.close()
                        return
                route = background_input.check_route(window, point)
                diagnostic(f"自检动作 {decision.message}，{route or '投递位置有效'}，未发送输入")
                self.checked = not route and decision.has_input
                self.close()
            return
        if decision.stop:
            self.stop(decision.message)
            winsound.MessageBeep()
        elif decision.has_input:
            began = time.monotonic()
            if (decision.attack and stale_attack(window)) or not self.session.send(window, decision):
                if decision.attack and previous is not None and stale_attack(window):
                    # 点击前画面过期时还原整次决策，不能留下虚假的追击和未命中次数。
                    self.controller = previous
                    previous.candidate = None
                    self._log_delay("攻击画面已过期", window)
                    self.status.config(text="目标画面已过期，重新核对位置")
                    return
                if decision.attack:
                    self.controller.owned = False
                    self.controller.aimed = None
                if decision.key and "+" in decision.key:
                    self.stop(f"{decision.key} 补血未送达，请检查组合快捷栏")
                    return
                if self.session.background and not game.modifiers_down():
                    reason = background_input.check_route(window, decision.point)
                    diagnostic(f"操作未完成，{decision.message}，{reason or '发送时窗口状态或权限变化'}")
                    if reason:
                        self.suspend("游戏区域发生变化，正在重新核对窗口")
                    else:
                        self.stop("操作未送达，请检查游戏窗口状态和运行权限")
                else:
                    self.suspend("输入已中断，正在重新确认窗口")
                return
            if decision.key:
                self.heal_count += 1
            if decision.has_input:
                area = self.controller.area
                note = f"，回血快捷键 {decision.key}" if decision.key else ""
                if decision.attack and area.limited and self.controller.aimed and self.controller.aimed[0] is not None:
                    x, y = self.controller.aimed[0]
                    note = f"，目标预计距起点 {(x*x+y*y)**.5:.1f}"
                if decision.attack:
                    track = self.controller.track
                    if track:
                        note += f"，YOLO 轨迹 {track.track_id}，置信度 {track.confidence:.0%}，连续 {track.hits} 帧"
                    else:
                        note += "，普通怪外观复核补选"
                    if self.session.background:
                        note += f"，已确认悬停描边，游戏前台 {int(game.is_front(window.hwnd))}，视口 {window.view_origin}"
                    self.last_click = time.monotonic()
                    self.last_lock = None
                    self.waiting_damage = True
                    # 锁定等待从松开开始算，不能把识别和按住的时间算作游戏响应。
                    self.controller.retry_at = max(self.controller.retry_at, time.monotonic() + 1.25)
                    note += f"，鼠标左键一次，窗口落点 {decision.point}"
                    note += (f"，投递前帧龄 {round((began - window.timestamp) * 1000)} 毫秒"
                             f"，投递至松开 {round((time.monotonic() - began) * 1000)} 毫秒")
                    if self.first_attack_start is not None:
                        note += f"，启动到首次单击 {time.monotonic() - self.first_attack_start:.2f} 秒"
                        self.first_attack_start = None
                    if self.settled_at is not None:
                        note += f"，上轮结束确认到本次单击 {self.last_click - self.settled_at:.2f} 秒"
                        if self.first_empty is not None:
                            note += f"，首次空血条到本次单击 {self.last_click - self.first_empty:.2f} 秒"
                        if self.first_hover is not None:
                            note += f"，首次悬停前 {self.first_hover - self.settled_at:.2f} 秒"
                        self.settled_at = self.first_hover = None
                elif decision.cancel_target:
                    note += "，按 Esc"
                elif decision.camera:
                    note += "，方向键转向"
                elif decision.drag:
                    note += "，鼠标右键转向"
                if decision.stride:
                    note += f"，后台短按 {decision.stride}"
                diagnostic(f"已提交动作 {decision.message}，{area.status() if area else '监测中'}{note}")
            return True

    def _send_hover(self, window, hud, label, point, cls):
        """旧帧只可用来找复核区域，超时后必须从新画面复核同名实体才可发纯悬停。"""
        if time.monotonic() - window.timestamp >= .14:
            fresh = self.session.latest_capture
            if (fresh is not None and fresh.window == window and fresh.hud and fresh.image is not None
                    and not fresh.lost and not fresh.reason and fresh.window.timestamp > window.timestamp
                    and fresh.hud.origin == hud.origin and fresh.hud.scale == hud.scale
                    and fresh.hud.hp >= .25 and not stale_attack(fresh.window)):
                x, y = hud.origin
                view = fresh.image[y:, x:]
                check = (recheck_preview(view, label, point, cls, hud.scale) if cls is not None
                         else verified_aim(view, label, hud.scale))
                if check == point:
                    window = replace(fresh.window, view_origin=hud.origin)
        # 单击路径从不继承这里的新时间戳。它必须再经过一次完整识别。
        return self.session.hover(window, (point[0] + hud.origin[0], point[1] + hud.origin[1]))

    def _preview_hover(self, controller, image, hud, window, now):
        """提前向绑定窗口发悬停。没有高亮也不消耗正式选怪的重试机会。"""
        preview = controller.preview
        probe = self.probe
        same = (probe and probe.early and probe.track_id == preview.track_id
                and probe.scale == hud.scale and dist(probe.label, preview.label) <= 10 * hud.scale)
        aim = preview.aim
        # 挥拳会使几何中心来回摆动。原点仍落在同一实体上时，不移走悬停或丢失亮边前的参照。
        if same and now - probe.sent <= .55 and probe.point != aim:
            match = controller.tracked.get(preview.label)
            if match and same_body_point(image, probe.point, aim, match[1], hud.scale):
                aim = probe.point
            elif (not match and preview.label == probe.label and dist(probe.point, aim) <= 3 * hud.scale
                  and outlined(image, probe.point, hud.scale, before=probe.before, sensitivity=self.sensitivity)):
                aim = probe.point
        if same and now - probe.sent <= .40 and dist(probe.point, aim) <= 3 * hud.scale:
            return
        if same and now - probe.sent < .08:
            return
        self.probe = None
        before = hover_patch(image, aim, hud.scale)
        if (same and aim == probe.point and now - probe.sent <= .55
                and outlined(image, probe.point, hud.scale, before=probe.before, sensitivity=self.sensitivity)):
            # 原位续悬停时保留亮边出现前的对照图，最终点击仍要复查新的采集帧。
            before = probe.before
        if before is None or not self._send_hover(window, hud, preview.label, aim, preview.cls):
            return
        sent = time.monotonic()
        self.probe = Hover(sent, sent, aim, preview.label, hud.scale, preview.track_id, before, True)
        if not same:
            health = controller.visible_hp
            phase = f"当前目标生命 {health:.0%}" if health else "结算中"
            diagnostic(f"{phase}，提前悬停轨迹 {preview.track_id}，落点 {aim}，未点击")

    def _fast_feedback(self, frame, hud, window, now):
        """只认正式悬停之后、同一窗口内的实拍亮边。候选已经通过普通怪和落点检查。"""
        probe = self.probe
        if (self.sensitivity != 5 or self.check or not self.session.background
                or not probe or probe.early or probe.scale != hud.scale
                or not 0 <= now - probe.sent <= .40):
            return None
        battle = self.controller
        if not battle.candidate or battle.owned or battle.visible_hp is not None:
            return None
        # 推理帧可能早于悬停消息。用实际看到白边的那一帧判断先后，不等下一轮推理。
        latest = self.session.latest_capture
        if latest is not None and latest.window and latest.window.timestamp > window.timestamp:
            active = (latest.window.timestamp > probe.sent
                      and current_hover(latest, window, hud, probe, sensitivity=5))
        else:
            if window.timestamp <= probe.sent:
                return None
            x, y = hud.origin
            active = outlined(frame[y:, x:], probe.point, hud.scale, before=probe.before, sensitivity=5)
        if active:
            return probe.track_id, probe.label, probe.point
        return None

    def check_hover(self, previous, controller, decision, frame, hud, window, now, *, wait_hover=False):
        """后台先发纯悬停。新画面必须同时通过目标复核和游戏自身的高亮反馈。"""
        if self.check or not self.session.background:
            return decision
        ox, oy = hud.origin
        image = frame[oy:, ox:]
        if (wait_hover and not decision.has_input and not decision.stop and controller.candidate
                and controller.candidate_at != now and not controller.danger.active):
            return decision
        preview = getattr(controller, "preview", None)
        if (preview and preview.seen == now and controller.owned
                and not decision.has_input and not decision.stop):
            # 五档战斗中只用模型预选。不给仍不能攻击的目标发送会点亮白边的悬停。
            if self.sensitivity == 5:
                self.probe = None
            else:
                self._preview_hover(controller, image, hud, window, now)
            return decision
        if decision.attack:
            aim = (decision.point[0] - ox, decision.point[1] - oy)
            label_point = controller.clicked
        elif (not decision.has_input and not decision.stop and controller.candidate is not None
              and controller.candidate_at == now):
            if controller.observing_selection(now):
                self.probe = None
                return decision
            aim = controller.candidate_aim
            label_point = controller.candidate
        else:
            # 模型框在亮边出现时可能短暂缺失。只保留悬停前的小图作对照，
            # 只有同一轨迹在新画面重新被选中且确认高亮时才能复用。
            if not (self.probe and self.probe.early and preview and preview.track_id == self.probe.track_id
                    and controller.owned and controller.damage_seen and not decision.has_input
                    and not decision.stop and not controller.danger.active and now - preview.seen <= .20
                    and now - self.probe.sent <= .42
                    and (controller.visible_hp or controller.missing_frames > 0)):
                self.probe = None
            return decision
        if decision.attack:
            # 此时只有副本进入追击。真正按下前，尚未确认的动作不能计为攻击。
            self.controller = previous
        first = now
        probe = self.probe
        track = controller.track
        identity = track.track_id if track is not None else None
        near = ground_distance(label_point, image.shape, hud.scale) <= 220 * hud.scale
        # 靠在一起的怪不能共享悬停结果。轨迹缺失时仍须经过两次实体定位。
        same = (probe and probe.scale == hud.scale and probe.track_id == identity
                and dist(probe.label, label_point) <= 36 * hud.scale)
        quick = (self.sensitivity == 5 and same and decision.attack and probe.point == aim
                 and getattr(controller, "lit_label", None) == label_point)
        if probe and probe.early and not quick:
            # 只在结算后复用同一只怪的悬停。没有模型框时必须逐帧重新读到原位同名实体。
            recovered = getattr(controller, "recovered", None)
            matched = (same and identity is not None) or (
                recovered and identity is None and recovered.seen == now and recovered.track_id == probe.track_id
                and recovered.label == label_point == probe.label and probe.scale == hud.scale)
            if (matched and not decision.attack and 0 <= now - probe.sent <= .42
                    and window.timestamp > probe.sent
                    and (dist(probe.point, aim) <= 3 * hud.scale
                         or (track and same_body_point(image, probe.point, aim, track, hud.scale)))
                    and outlined(image, probe.point, hud.scale, before=probe.before, sensitivity=self.sensitivity)):
                controller.candidate_aim = probe.point
                self.probe = replace(probe, first=now, early=False, track_id=identity)
                if self.settled_at is not None and self.first_hover is None:
                    self.first_hover = max(self.settled_at, probe.sent)
                diagnostic(f"复用提前悬停，轨迹 {probe.track_id}，等待新帧复核")
                return Decision("已确认预选目标，复核中")
            probe = self.probe = None
            same = False
        if (probe and not same and probe.scale == hud.scale and probe.track_id is not None
                and identity is None and dist(probe.label, label_point) <= 2 * hud.scale
                and dist(probe.point, aim) <= 5 * hud.scale):
            # 高亮会改变模型框。只有原怪名和身体仍同时匹配时才沿用这次悬停。
            same = True
        if same:
            # 有其他已验证的活怪时，不把半秒预算全部花在一个无法点亮的目标上。
            alternate = controller.alternate and controller.retaliation.suspect != label_point
            budget = .27 if alternate else .48
            first = probe.first
            point = probe.point
            drift = dist(point, aim)
            stable = drift <= 3 * hud.scale
            if not stable and drift <= 17 * hud.scale:
                # 同一轨迹也可能已离开原点。不能把新坐标的身体检查套到旧坐标上。
                stable = track is not None and same_body_point(image, point, aim, track, hud.scale)
            if stable and now - probe.sent <= .55:
                latest = self.session.latest_capture
                # 采集常比模型快一帧。五档允许最新画面率先出现白边，无须等模型再跑一轮。
                fresh_edge = (self.sensitivity == 5 and decision.attack and not quick
                              and latest is not None and latest.window is not None
                              and latest.window.timestamp > max(window.timestamp, probe.sent)
                              and current_hover(latest, window, hud, probe, sensitivity=5))
                if (decision.attack and (quick or fresh_edge or (window.timestamp > probe.sent
                        and outlined(image, point, hud.scale, before=probe.before,
                                     sensitivity=self.sensitivity)))):
                    # 只有战斗决策已准许接管启动前的普通目标时，才接受同一条原有血条。
                    takeover = (previous.startup and not previous.owned and not previous.damage_seen
                                and controller.visible_hp and previous.target_hp == controller.visible_hp)
                    if not current_hover(self.session.latest_capture, window, hud, probe,
                                         selected=image if takeover else None, sensitivity=self.sensitivity):
                        self.probe = None
                        if alternate and track is not None:
                            previous.alternate = True
                            previous.defer_hover(label_point, now, track=track, near=near, moving=True)
                        else:
                            previous.candidate = None
                        self._log_delay("更新帧的目标栏或悬停位置已变化", window)
                        return Decision("新画面中目标或落点已变化，重新核对")
                    if stale_attack(window):
                        # 新一帧仍要同时核对两次描边，但不必丢掉已经亮边的悬停前参照。
                        self._log_delay("旧帧已过期，等待同一怪物的新画面", window)
                        return Decision("已亮边，正在核对新画面")
                    self.probe = None
                    self.controller = controller
                    if (quick or fresh_edge) and "--回放验收" not in sys.argv:
                        diagnostic(f"五档白边直接确认，轨迹 {identity}，落点 {point}，悬停至确认 {time.monotonic()-probe.sent:.2f} 秒")
                    return replace(decision, point=(point[0] + ox, point[1] + oy))
                if now - probe.sent < (.19 if alternate else .32) and now - first < budget:
                    return Decision("悬停确认怪物，未点击")
            # 同一只移动的怪不能每次换落点就重新计时。只暂避这只，不屏蔽附近的其他怪。
            if (stable and decision.attack) or now - first >= budget:
                self.probe = None
                self.controller.defer_hover(label_point, now, track=track, near=near, moving=not stable)
                cause = "未确认怪物描边" if stable else "怪物位置持续变化"
                diagnostic(f"落点 {point} {cause}，轨迹 {identity or '外观补查'}，未点击，已核对 {now-first:.2f} 秒")
                return Decision("未确认怪物轮廓，重新选怪")
        self.probe = None
        if self._send_hover(window, hud, label_point, aim, track.cls if track else None):
            sent = time.monotonic()
            self.probe = Hover(first, sent, aim, label_point, hud.scale, identity, hover_patch(image, aim, hud.scale))
            if self.settled_at is not None and self.first_hover is None:
                self.first_hover = sent
        else:
            if stale_attack(window):
                self._log_delay("悬停画面已过期", window)
            return Decision("等待有效的新画面重新悬停")
        return Decision("正在核对怪物轮廓")

    def step(self, result):
        if result.lost:
            binding = self.session.binding
            self.stop(result.reason)
            if game.identify(binding.hwnd) != binding:
                self.selector.set("请重新绑定窗口")
            return
        if result.reason:
            self.suspend(result.reason)
            return
        window, frame = result.window, result.image
        if window.hwnd != self.session.binding.hwnd:
            self.stop("窗口不匹配，操作已停止")
            return
        hud = result.hud
        if hud is None:
            self.suspend("等待识别左上角的角色生命条")
            return
        window = replace(window, view_origin=hud.origin)
        now = time.monotonic()
        if self.session.background and not self.motion.changed(frame, hud.origin, now, hud.scale):
            if now - self.motion.last_change >= 1.8:
                self.session.request_refresh()
                self.suspend(FROZEN_REASON)
            return
        if self.window != window or self.window.view_origin != hud.origin:
            self.probe = None
            self.controller.reset_tracking()
            # 后台已通过连续场景更新和窗口核验，候选仍须多帧确认和游戏描边。
            self.ready_at = now + (.20 if self.session.background else .8)
        self.window = window
        if self.check and not getattr(self, "route_checked", False):
            self.route_checked = True
            route = background_input.check_route(window)
            diagnostic(f"读到生命条，客户区 {window.width}×{window.height}，游戏左上角 {hud.origin}，{route or '投递窗口有效'}")
        area = self.controller.area
        if area and not area.started:
            ox, oy = hud.origin
            missing = self.controller.food_missing(frame[oy:, ox:], hud.scale)
            if missing:
                if self.check:
                    diagnostic("只读自检确认启动保护生效，" + missing)
                    self.checked = background_input.ready(window)
                    self.close()
                else:
                    self.stop(missing)
                return
            if not area.prepare(frame[oy:, ox:], hud.scale, now):
                message = ("请保持起点不动，正在复核小地图" if area.initial_map is not None
                           else "正在定位起点，请保持右上角小地图展开")
                self.display(hud, message, "起点校准")
                return
            diagnostic("两帧小地图已确认起点" if area.limited else "优先反击，就近选怪，不按起点距离取消锁定")
        if now < self.ready_at:
            self.display(hud, "正在确认游戏画面", "准备中")
            return
        modifiers = game.modifiers_down()
        if modifiers and not self.session.mouse_only():
            self.probe = None
            self.controller.candidate = None
            self.display(hud, "游戏正在使用组合键，松开后自动继续", "等待按键")
            return
        if self.session.background and not background_input.ready(window):
            self.suspend("正在确认游戏区域，请保持游戏标签页打开")
            return
        if time.monotonic() - window.timestamp > 0.55:
            self.probe = None
            self.controller.candidate = None
            self.display(hud, "画面有延迟，正在等待新画面", "等待游戏")
            return
        if self.last_pause:
            diagnostic("原窗口画面和操作区域已重新确认，自动继续")
            self.last_pause = None
        tracks = result.tracks
        locked = self.controller.owned and self.controller.target_hp is not None
        # 其他程序正用组合键时可继续定向点击。暂缓的键盘动作不得提前扣除补血次数或清空追击状态。
        previous = self.controller
        pending_lock = previous.clicked is not None
        controller = previous
        feedback = self._fast_feedback(frame, hud, window, now)
        wait_hover = bool(self.sensitivity == 5 and not feedback and self.probe and not self.probe.early
                          and previous.candidate and not previous.owned and not previous.visible_hp
                          and 0 <= now - self.probe.sent < .115)
        if modifiers or previous.candidate is not None or feedback is not None:
            # 保留原始起点和各参考帧，只复制会随候选决策而修改的状态。
            frames = [area.anchor, area.current, *(m for _, m in area.references)] if area else []
            controller = deepcopy(previous, {id(m): m for m in frames if m is not None})
        decision = controller.decide(frame, hud, now, tracks=tracks, feedback=feedback, wait_hover=wait_hover)
        if feedback and not decision.attack:
            diagnostic(f"五档已见白边，落点 {feedback[2]}，未直接单击，战斗状态 {decision.message}")
        if modifiers and decision.has_input and decision.point is None:
            self.display(hud, "组合键使用中，暂缓游戏按键", "等待按键")
            return
        self.controller = controller
        area = controller.area
        danger = controller.danger
        if controller.hunt.report:
            diagnostic(controller.hunt.report)
            controller.hunt.report = None
        if (not decision.has_input and decision.message.startswith(("怪群寻路", "环视未见"))
                and now >= self.next_hunt_report):
            diagnostic(f"{decision.message}，小地图标记 {len(area.current.dots) if area.current else 0} 个")
            self.next_hunt_report = now + 2
        if danger.known:
            if danger.uncertain:
                state = "定位待确认"
            elif controller.candidate or decision.attack:
                state = "普通怪路线通过"
            elif danger.hold:
                state = "暂停撤离按键，继续观察"
            elif danger.active:
                state = "保持安全追击" if controller.owned else "避让中"
            else:
                state = "检查追击路线"
            if state != getattr(self, "last_giant_state", None):
                distance = "未知" if danger.nearest is None else f"{danger.nearest:.2f}"
                diagnostic(f"避险检查，{state}，与巨型怪估计距离 {distance}，{decision.message}")
            self.last_giant_state = state
        else:
            self.last_giant_state = None
        if not locked and controller.owned and controller.target_hp is not None:
            self.lock_count += 1
            self.last_lock = time.monotonic()
            delay = f"，单击至锁定 {self.last_lock - self.last_click:.2f} 秒" if self.last_click else ""
            diagnostic(f"已确认锁定，目标血量 {controller.target_hp:.0%}{delay}")
        if (pending_lock and not controller.owned and not decision.cancel_target
                and controller.visible_hp is None and controller.clicked is None):
            diagnostic("上次单击未确认目标血条，重新选怪")
        if controller.startup and not locked and controller.target_hp is not None and not self.reported_existing:
            self.reported_existing = True
            diagnostic("启动时已有目标血条，等待确认是否需要单击攻击")
        if game.hotkey(F9):
            self.stop("已紧急停止")
            return
        if (self.trial and area.distance is not None and area.near_edge
                and (not self.recorded_edge
                     or int(area.distance) > int(self.trial.max_distance))):
            self.recorded_edge = True
            target = f"目标血量 {controller.visible_hp:.0%}" if controller.visible_hp else "无目标血条"
            diagnostic(f"实战观察，距起点 {area.distance:.1f} / {area.radius}，{target}，{decision.message}")
        confirmed, finished = self.combat.confirmed, self.combat.finished
        if self.settled_at is None:
            if controller.visible_hp is not None or decision.cancel_target:
                self.first_empty = None
            elif self.first_empty is None and self.combat.lowest is not None:
                self.first_empty = window.timestamp
        self.combat.observe(frame, hud, controller.visible_hp, area.distance if area else None,
                            controller.close_lock)
        if self.waiting_damage and self.combat.damaged and self.last_lock:
            diagnostic(f"锁定到首次掉血 {time.monotonic()-self.last_lock:.2f} 秒")
            self.waiting_damage = False
        if self.combat.confirmed > confirmed:
            controller.confirm_settlement(now)
        if self.combat.finished > finished and self.settled_at is None:
            self.settled_at = now
            self.first_hover = None
            self.next_report = now + 1
        if self.trial:
            goal = 4 if self.chain_trial else 2
            hits = self.single_trial and self.trial.finished >= goal
            if ((hits or self.trial.confirmed >= goal) and (not area.limited or area.distance is not None)
                    and not controller.danger.active and not decision.cancel_target and not decision.stop):
                self.checked = not area.limited or self.trial.max_distance <= area.radius
                result = "单击验收通过，连续两次目标掉血后消失" if hits else "实战验收通过，两次战斗均有经验变化"
                if self.chain_trial:
                    result = "连战验收通过，四次目标掉血后消失"
                if area.limited:
                    result += "，未测到越界"
                self.stop(result if self.checked else "实战验收未通过，角色超出设置半径")
                return
        decision = self.check_hover(previous, controller, decision, frame, hud, window, now, wait_hover=wait_hover)
        if self.settled_at is not None and now >= self.next_report and not decision.attack:
            diagnostic(f"换怪等待 {now-self.settled_at:.2f} 秒，{decision.message}")
            self.next_report = now + 2
        if self.execute(decision, window, previous):
            self.combat.sent(decision, frame, hud)
        elif decision.has_input:
            # 保留过期或投递失败的原因，避免界面显示未实际发出的攻击。
            return
        if self.running and self.window is not None:
            self.display(hud, decision.message)

    def tick(self):
        try:
            choose = game.hotkey(F7) and game.hotkey(0x11) and game.hotkey(0x12)
            bind = choose and not self.last_f7
            self.last_f7 = choose
            start = game.hotkey(F8)
            toggle = start and not self.last_f8
            self.last_f8 = start
            if game.hotkey(F9):
                if self.running:
                    self.stop("已紧急停止")
                return
            if bind and not self.running and not self.check:
                target = game.foreground_game()
                if target is not None:
                    self.refresh_games(preferred=target)
            if toggle and not self.check:
                if self.running or self.root.focus_displayof() is not None:
                    self.toggle()
                else:
                    front = game.foreground_game()
                    if front and (self.pinned is None or self.pinned == front):
                        self.refresh_games(preferred=front)
                        if self.selection() == front:
                            self.toggle()
                    elif front:
                        self.status.config(text="已绑定其他窗口，按 Ctrl + Alt + F7 可重新绑定")
            if self.running:
                if self.overlay_position is not None and not game.is_front(self.session.binding.hwnd):
                    self.hide_overlay()
                result = self.session.poll()
                if result is not None:
                    self.step(result)
        except Exception as error:
            self.stop(f"处理画面失败：{type(error).__name__}")
        finally:
            # 快捷键的检查频率高于截图频率，避免漏掉短按。
            if self.running or not (self.check or self.trial):
                # 识别完成后尽快取帧，避免处理时间再叠加一次固定的 20 毫秒等待。
                # 处理期间已有下一帧时让事件循环直接取最新结果，避免额外等一次系统定时器。
                queued = self.running and self.session and not self.session.results.empty() and not self.session._action
                self.root.after(0 if queued else 4 if self.running else 20, self.tick)

    def run_trial(self, expected, single=False):
        """仅限指定的唯一游戏窗口。复用正常的后台运行流程，最多 60 秒，普通验收两次，连战验收四次。"""
        binding = self.selection()
        if (not binding or len(self.games) != 1 or not self.owns_input or not self.background.get()
                or self.check or f"{binding.hwnd:06X}" != expected.upper()
                or game.identify(binding.hwnd) != binding or game.hotkey(F9)):
            diagnostic("未开始实战，指定窗口、实例或停止键状态不符")
            self.close()
            return
        self.trial = CombatCheck(diagnostic)
        self.single_trial = single or self.chain_trial
        if self.chain_trial:
            diagnostic("开始限时连战验收，四轮或一分钟后退出")
        elif getattr(self, "hover_trial", False):
            diagnostic("开始限时后台悬停验收，只发悬停")
        else:
            diagnostic("开始限时单击验收" if single else "开始限时实战验收")
        self.toggle()
        if not self.running:
            diagnostic("实战未能进入运行状态")
            self.close()
            return
        if getattr(self, "hover_trial", False):
            self.root.after(15000, lambda: self.running and self.stop("悬停验收超时，未点击"))
        else:
            self.root.after(60000, lambda: self.running and self.stop("实战达到一分钟上限"))

    def run_check(self):
        """只读复用启动流程，唯一窗口才检查，永不显示浮窗或发送操作。"""
        self.overlay_enabled.set(False)
        self.warning.set("关")
        if self.selection() is None:
            diagnostic(f"自检需要唯一游戏窗口，识别到 {len(self.games)} 个")
            self.close()
            return
        self.toggle()

        def timeout():
            diagnostic(f"自检超时，{self.status['text']}，{self.counts['text']}")
            self.close()

        self.root.after(8500, timeout)


if __name__ == "__main__":
    cv2.setNumThreads(2)
    if "--回放验收" in sys.argv:
        from replay_check import replay
        try:
            replay(APP_FOLDER.parent / ".samples", diagnostic)
        except (ValueError, OSError, cv2.error) as error:
            diagnostic("回放失败，" + (str(error) if isinstance(error, ValueError) else "请检查实拍样本"))
            raise SystemExit(1)
        raise SystemExit
    game.enable_dpi()
    reconnect = next((arg.partition("=")[2] for arg in sys.argv[1:] if arg.startswith("--断帧验收=")), None)
    check = ("--启动自检" in sys.argv or reconnect is not None
             or any(arg.startswith("--实时验收=") for arg in sys.argv[1:]))
    hover_only = any(arg.startswith("--悬停验收=") for arg in sys.argv[1:])
    single = any(arg.startswith("--单击验收=") for arg in sys.argv[1:])
    trial = next((arg.partition("=")[2] for arg in sys.argv[1:] if arg.startswith(("--实战验收=", "--单击验收=", "--悬停验收=", "--连战验收="))), None)
    if not check and not game.acquire_instance(r"Local\FFlyWindowSelector_43E95F6D"):
        if trial is not None:
            diagnostic("已存在助手，未启动实战验收")
            raise SystemExit(1)
        if game.restore_assistant(TITLE):
            raise SystemExit
        messagebox.showinfo("飞飞助手", "请先关闭已运行的飞飞助手。")
        raise SystemExit
    try:
        detector = Detector(log=diagnostic)
    except Exception as error:
        diagnostic(f"无法载入本地 YOLO 模型，{type(error).__name__}，{str(error)[:180]}")
        if not check and trial is None:
            messagebox.showerror("飞飞助手", "YOLO 模型未能载入，助手未启动。")
        raise SystemExit(1)
    speed = next((arg.partition("=")[2] for arg in sys.argv[1:] if arg.startswith("--实时验收=")), None)
    if speed is not None:
        from capture_check import measure_stream
        raise SystemExit(0 if measure_stream(detector, speed, diagnostic) else 1)
    app = tk.Tk()
    # 升级时可以最小化启动，保留当前用户的工作窗口。
    if check or trial is not None:
        app.withdraw()
    elif "--最小化" in sys.argv:
        app.iconify()
    assistant = Assistant(app, check=check, detector=detector)
    if reconnect is not None:
        from capture_check import check_reconnect
        raise SystemExit(0 if check_reconnect(assistant, reconnect, diagnostic) else 1)
    elif check:
        app.after(10, assistant.run_check)
    elif trial is not None:
        assistant.chain_trial = any(arg.startswith("--连战验收=") for arg in sys.argv[1:])
        assistant.hover_trial = hover_only
        app.after(10, assistant.run_trial, trial, single)
    app.mainloop()
    if (check or trial is not None) and not assistant.checked:
        raise SystemExit(1)
