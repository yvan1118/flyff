"""一轮运行只绑定一个游戏窗口。截图与界面分开，后台输入始终定向投递。"""

from dataclasses import dataclass, replace
import queue
import threading
import time

import numpy as np

import background_input
from background_capture import grab_client
from food_key import food_key
from food_slot import combo_slot
from heading import heading
import win_game as game
from hud import Hud, read_hud
from yolo_tracker import Track


FROZEN_REASON = "游戏画面未更新，已暂停输入，等待原窗口恢复绘制"
_FREEZE_SECONDS = 1.8
_RESUME_INTERVAL = .55


def stale_attack(window: game.Window) -> bool:
    """攻击目标会移动，收帧后满 180 毫秒就需要重新识别。"""
    return time.monotonic() >= window.timestamp + 0.180


@dataclass(frozen=True)
class Result:
    window: game.Window | None = None
    image: np.ndarray | None = None
    reason: str = ""
    lost: bool = False
    hud: Hud | None = None
    tracks: tuple[Track, ...] = ()
    inference_ms: float = 0


class Motion:
    """忽略相同画面，尤其不能重复使用后台窗口最后留下的一帧。"""

    def __init__(self):
        self.previous = None
        self.target = None
        self.last_change = 0

    def changed(self, frame, origin, now, scale=1.0):
        x, y = origin
        # 避开标题栏、系统时钟以及助手浮窗，观察游戏场景本身。
        h, w = frame.shape[:2]
        top = y + (h - y) // 4
        sample = frame[top:h - 45:4, x + 40:w - 40:4].copy()
        # 在较矮的视口内，右上小地图时钟会落入采样区。时钟跳秒不能证明场景已恢复。
        rows = max(0, (y + round(224 * scale) - top + 3) // 4)
        if rows:
            sample[:rows, -round(210 * scale / 4):] = 0
        # 原地选中目标时，场景可能完全没变，必须单独比较顶部的目标名称和血条。
        middle = (x + w) // 2
        target = frame[y:y + 92:2, max(x, middle - 200):middle + 200:2]
        if np.array_equal(self.previous, sample) and np.array_equal(self.target, target):
            return False
        self.previous = sample
        self.target = target.copy()
        self.last_change = now
        return True


class WindowCapture:
    """优先使用系统的窗口捕获，系统不支持时只尝试同一窗口的客户区。"""

    def __init__(self, log=None, fallback=None):
        self.stream = None
        self.last_frame = 0
        self.retry_at = 0
        self.failures = 0
        self.log = log or (lambda message: None)
        self.fallback = fallback or grab_client
        self.worker = None

    def reconnect(self, reason):
        self.close()
        self.failures += 1
        delay = (0.35, 1, 2, 4)[min(self.failures - 1, 3)]
        self.retry_at = time.monotonic() + delay
        if self.failures <= 4 or self.failures % 15 == 0:
            self.log(f"采集异常，{reason}，{delay} 秒后重连原窗口，第 {self.failures} 次")

    def confirm_scene(self):
        """恢复主采集后，只有游戏场景的实际变化才能结束退避。"""
        if self.stream is not None and self.failures:
            self.log(f"重连 {self.failures} 次后已确认原窗口游戏场景更新")
            self.failures = 0

    def _backup(self, window):
        # PrintWindow 可能一直等浏览器响应。每轮只允许一个备用请求在途，超时结果直接丢弃。
        if self.worker and self.worker.is_alive():
            return None
        result = []

        def fetch():
            try:
                result.append(self.fallback(window))
            except (OSError, RuntimeError, ValueError):
                pass

        self.worker = threading.Thread(target=fetch, name="备用截图", daemon=True)
        self.worker.start()
        self.worker.join(timeout=0.08)
        return result[0] if result and not self.worker.is_alive() else None

    def read(self, window) -> tuple[float, np.ndarray] | np.ndarray | None:
        if self.stream is None and time.monotonic() >= self.retry_at:
            try:
                from wgc_capture import Stream
                self.stream = Stream(window)
                self.last_frame = time.monotonic()
            except (ImportError, OSError, RuntimeError, ValueError) as error:
                self.reconnect(f"启动捕获失败（{type(error).__name__}）")
        if self.stream is not None:
            try:
                sample = self.stream.read_timed()
            except (OSError, RuntimeError, ValueError) as error:
                self.reconnect(f"读取捕获失败（{type(error).__name__}）")
            else:
                if self.stream.closed is True:
                    self.reconnect("系统已关闭捕获")
                elif sample is not None:
                    self.last_frame = time.monotonic()
                    return sample
                elif time.monotonic() - self.last_frame >= 1.5:
                    self.reconnect("连续 1.5 秒无有效帧")
                else:
                    return None
        return self._backup(window)

    def close(self):
        stream, self.stream = self.stream, None
        if stream is not None:
            try:
                stream.close()
            except (OSError, RuntimeError, ValueError) as error:
                self.log(f"释放旧采集流失败（{type(error).__name__}）")


class Session:
    """截图线程只产生最新画面。只有界面线程可发起输入，停止后丢弃在途结果。"""

    def __init__(self, binding: game.Binding, background: bool, log=None, vision=None):
        self.binding = binding
        self.background = background
        self.source = WindowCapture(log=log)
        self.vision = vision
        self.reset_vision = threading.Event()
        self.refresh = threading.Event()
        self._scene = Motion()
        self._frozen = False
        self._resume_frame = None
        self._last_received = None
        self.cancelled = threading.Event()
        self.results = queue.Queue(maxsize=1)
        # 采集线程已经收到、模型尚在处理的帧只用于否决过时落点，不从中推测新坐标。
        self.latest_capture = None
        self.thread = threading.Thread(target=self._run, name="游戏画面", daemon=True)
        self.updated = time.monotonic()
        self._action: threading.Thread | None = None
        self._action_error: Result | None = None
        self._action_end = -1.0
        self._action_failures = 0
        self._emergency = False
        self._turn_watch = None

    def start(self):
        self.thread.start()

    def request_refresh(self):
        """有回调但像素重复时复核游戏场景，不销毁仍在工作的捕获流。"""
        if self.background:
            self.refresh.set()

    def close(self):
        self.cancelled.set()
        # 动作线程每一步都检查停止标记，留出松开按键的时间，不等待截图线程。
        action = self._action
        if action is not None and action.is_alive() and action is not threading.current_thread():
            action.join(timeout=0.06)

    def _capture(self, source):
        binding = self.binding
        if game.identify(binding.hwnd) != binding:
            return Result(reason="窗口已关闭或游戏页已改变，请重新绑定", lost=True)
        if game._minimized(binding.hwnd):
            return Result(reason="游戏已最小化，恢复窗口后继续")
        if not self.background:
            captured = game.capture(binding)
            if captured is None:
                return Result(reason="请将绑定的游戏窗口切到前台并保持无遮挡")
            return Result(*captured)
        window = game.client_window(binding)
        if window is None:
            return Result(reason="请恢复游戏窗口，保持窗口尺寸足够大")
        sample = source.read(window)
        if sample is None:
            return None
        # 采集流可能在本次轮询之前就收到了画面。同步截图则沿用请求前的窗口时间。
        if isinstance(sample, tuple):
            received, image = sample
            window = replace(window, timestamp=received)
        else:
            image = sample
        if (image.shape != (window.height, window.width, 3)
                or game.client_window(binding) != window):
            return Result(reason="窗口已变化，正在重新确认画面")
        return Result(window, image)

    def _changed_scene(self, result, hud):
        """去掉重复画面。中断后需两次连续变化，单张新截图不能证明恢复。"""
        stamp = result.window.timestamp
        if self._last_received is not None and stamp <= self._last_received:
            return False
        self._last_received = stamp
        seen = self._scene.previous is not None
        gap = seen and stamp - self._scene.last_change >= _FREEZE_SECONDS
        changed = self._scene.changed(result.image, hud.origin, stamp, hud.scale)
        if gap or self.refresh.is_set():
            self.refresh.clear()
            if not self._frozen:
                self._frozen = True
                self._resume_frame = None
                self.vision.reset()
                self.latest_capture = Result(reason=FROZEN_REASON)
        if not changed:
            return False
        if self._frozen:
            # 备用截图与主采集的颜色、裁边可能不同，切换来源本身不能算作连续更新。
            layout = (self.source.stream, result.image.shape, hud.origin, hud.scale)
            previous = self._resume_frame
            if previous is None or previous[0] != layout or stamp - previous[1] > _RESUME_INTERVAL:
                self._resume_frame = (layout, stamp)
                return False
            self._frozen = False
            self._resume_frame = None
        if seen:
            self.source.confirm_scene()
        return True

    def _observe(self, result):
        # 在采集线程中让画面和对应的检测框一起入队。界面繁忙时直接覆盖旧结果。
        if self.vision is None or result.image is None or not result.window:
            return result
        if self.reset_vision.is_set():
            self.reset_vision.clear()
            self.vision.reset()
        hud = read_hud(result.image)
        if hud is None:
            self.latest_capture = result
            self.vision.reset()
            return result
        if self.background and not self._changed_scene(result, hud):
            # 不覆盖尚未消费的有效帧，不赋予旧画面新时间戳，也不增加轨迹命中数。
            return Result(reason=FROZEN_REASON) if self._frozen else None
        self.latest_capture = replace(result, hud=hud)
        tracks, elapsed = self.vision.observe(result.image, hud, result.window.timestamp)
        return replace(result, hud=hud, tracks=tuple(tracks), inference_ms=elapsed)

    def _publish(self, result):
        try:
            self.results.get_nowait()
        except queue.Empty:
            pass
        self.results.put_nowait(result)

    def _run(self):
        source = self.source
        try:
            while not self.cancelled.is_set():
                start = time.monotonic()
                result = self._capture(source)
                if self.cancelled.is_set():
                    break
                if result is not None:
                    if result.image is None:
                        self.latest_capture = result
                    result = self._observe(result)
                    if self.cancelled.is_set():
                        break
                    if result is not None:
                        self._publish(result)
                        if result.lost:
                            break
                if source.stream is not None and (result is None or not result.reason or self._frozen):
                    # 收帧即处理。旧系统没有采集限帧能力，在这里防止空转。
                    interval = .033 if self.vision is not None else .055
                    if self.cancelled.wait(max(0, start + interval - time.monotonic())):
                        break
                    source.stream.wait_for_frame(.075)
                else:
                    interval = 0.32 if result and result.reason else 0.13
                    self.cancelled.wait(max(0.01, start + interval - time.monotonic()))
        except Exception as error:
            self._publish(Result(reason=f"无法读取游戏窗口（{type(error).__name__}）", lost=True))
        finally:
            source.close()

    def poll(self):
        if self.cancelled.is_set():
            return None
        if self._action is not None:
            if self._action.is_alive():
                return None
            self._action = None
            self.updated = self._action_end
            # 输入失败不能被截图线程随后提交的画面覆盖。
            if self._action_error:
                error, self._action_error = self._action_error, None
                if error.lost:
                    self.close()
                return error
        now = time.monotonic()
        try:
            result = self.results.get_nowait()
        except queue.Empty:
            if now - self.updated < _FREEZE_SECONDS:
                return None
            self.updated = now
            if self.background and (self._frozen or (self._last_received is not None
                                                    and now - self._last_received < 1.5)):
                return Result(reason=FROZEN_REASON)
            return Result(reason="未收到新画面，正在自动重连原窗口" if self.background
                          else "未收到新画面，请检查前台游戏窗口")
        # 此前采集的帧可能在鼠标或按键松开之后才入队，不能用来判断动作结果。
        if result.window and result.window.timestamp <= self._action_end:
            return None
        self.updated = now
        if result.window and now - result.window.timestamp > 0.75:
            return Result(reason="画面延迟过高，等待新画面")
        if self._turn_watch and self._check_turn(result):
            return Result(reason="镜头仍在转动，已补发松键，等待稳定")
        return result

    def _check_turn(self, result):
        """后台松键已入队后，在原视口核对小地图。镜头持续旋转时只补松键。"""
        raw, receiver, direction, released, initial = self._turn_watch
        window, hud = result.window, result.hud
        if (window != raw or result.image is None or hud is None
                or hud.origin != raw.view_origin or window.timestamp - released > 1.25):
            self._turn_watch = None
            return False
        elapsed = window.timestamp - released
        if elapsed < .10:
            return False
        x, y = hud.origin
        vector = heading(result.image[y:, x:], hud.scale)
        if vector is None:
            return False
        if initial is None:
            self._turn_watch = raw, receiver, direction, released, vector
            return False
        # 排除正常收尾、箭头轻微抖动和单帧滞后。持续多转约四十度才补松开。
        if elapsed < .30 or initial[0]*vector[0] + initial[1]*vector[1] > .76:
            return False
        self._turn_watch = None
        if (self.cancelled.is_set() or game.identify(self.binding.hwnd) != self.binding
                or game.is_front(raw.hwnd) or game.hotkey(0x27 if direction == 1 else 0x25)
                or not background_input.release_camera(raw, direction, receiver)):
            return False
        self.source.log("方向键松开后镜头持续转动，已向原接收窗口补发一次松键")
        self.reset_vision.set()
        self._action_end = time.monotonic() + .12
        return True

    def _navigate(self, window, decision, raw):
        """转向、短步和跳跃只使用绑定窗口的消息，按住期间不占用界面线程。"""
        self._turn_watch = None
        delivery = background_input.Delivery(lambda: self._input_issue(window, raw, False))
        try:
            if decision.cancel_target:
                sent = background_input.clear_target(raw, delivery)
            elif decision.stride:
                sent = background_input.stride(raw, decision.stride, delivery)
            elif decision.camera:
                sent = background_input.camera(raw, decision.camera, delivery, decision.camera_seconds)
            elif decision.drag:
                x, y, dx = decision.drag
                # 前台截图可能已裁掉最大化的边框，消息坐标以完整客户区为准。
                sent = background_input.turn(raw, x + window.x - raw.x, y + window.y - raw.y,
                                             dx, delivery)
            elif decision.jump:
                sent = background_input.jump(raw, delivery)
            else:
                sent = False
            if sent:
                self._action_failures = 0
                if decision.camera or decision.drag:
                    self.reset_vision.set()
            elif not self.cancelled.is_set():
                self._navigation_failure(decision, delivery)
            elif delivery.fatal:
                self.source.log(f"停止时操作未完成，{decision.message}，{delivery.reason}")
        except Exception as error:
            # 无法证明本次动作是否完整执行，不能用新输入试探。
            reason = f"游戏操作失败（{type(error).__name__}）"
            self._action_error = Result(reason=reason, lost=True)
            self.source.log(f"{decision.message}，{delivery.reason or '投递状态不明'}，{reason}")
        finally:
            self._action_end = time.monotonic()
            if (decision.camera and self.background and delivery.released
                    and delivery.key_recipient and raw.view_origin is not None):
                self._turn_watch = raw, delivery.key_recipient, decision.camera, self._action_end, None

    def _navigation_failure(self, decision, delivery):
        """只允许后续新帧重新决策。保留首次失败现场，不用事后复查替代失败原因。"""
        self._action_failures += 1
        detail = delivery.reason or "无法确认按键状态"
        if delivery.released:
            detail += "，松开消息已入队"
        if game.identify(self.binding.hwnd) != self.binding:
            result = Result(reason="窗口已关闭或游戏页已改变，请重新绑定", lost=True)
        elif delivery.fatal or not delivery.reason or self._emergency:
            result = Result(reason=f"操作中断，{detail}", lost=True)
        elif self._action_failures >= 3:
            result = Result(reason="连续 3 次操作中断，请检查游戏窗口", lost=True)
        else:
            result = Result(reason="动作已中断，等待原窗口新画面")
        self._action_error = result
        self.source.log(f"操作中断，{decision.message}，{detail}，连续 {self._action_failures} 次，"
                        + ("停止" if result.lost else "等待新画面"))

    def mouse_only(self):
        """其他窗口使用组合键时，只允许定向鼠标消息，避免触发浏览器快捷键。"""
        return self.background and not game.is_front(self.binding.hwnd)

    def _can_begin(self, window, targeting):
        return (not self.cancelled.is_set() and not self._frozen and self._action is None
                and self.binding.hwnd == window.hwnd and window.timestamp > self._action_end
                and (not targeting or not stale_attack(window)))

    def _input_issue(self, window, raw, targeting):
        """在条件变化的那一次检查中确定原因，避免组合键已松开时误判。"""
        if self.cancelled.is_set():
            return "助手已停止"
        if self._frozen:
            return FROZEN_REASON
        if game.hotkey(0x78):
            # 动作线程可能先于界面线程看到短按的 F9，不能在松开后自动恢复。
            if self._action is not None:
                self._emergency = True
            return "已按紧急停止键"
        if game.modifiers_down() and not (targeting and self.mouse_only()):
            return "组合键按下"
        if game.client_window(self.binding) != raw:
            return "原窗口状态或位置变化"
        if not self.background and game._active_window(self.binding) != window:
            return "前台窗口变化"
        expired = stale_attack(window) if targeting else time.monotonic() - window.timestamp >= 0.75
        if expired:
            return "画面过期"
        return ""

    def _input_valid(self, window, raw, targeting):
        return not self._input_issue(window, raw, targeting)

    def _after_pointer(self, sent: bool) -> bool:
        """悬停或单击成功后，只允许在更新的画面上继续决策和投递。"""
        if sent:
            self._action_end = time.monotonic()
        return sent

    def hover(self, window, point: tuple[int, int]) -> bool:
        """只在后台模式下探测目标，绝不移动系统光标或按下鼠标。"""
        if not self.background or window is None or point is None or not self._can_begin(window, True):
            return False

        def valid():
            return self._input_valid(window, window, True)

        return valid() and self._after_pointer(background_input.hover(window, *point, valid))

    def food_position(self, window, key):
        """只用绑定窗口最新游戏画面定位组合栏，坐标相对当前截图左上角。"""
        sample = self.latest_capture
        if (not sample or sample.window != window or sample.image is None or sample.hud is None
                or sample.lost or sample.reason or sample.hud.hp <= 0
                or sample.window.timestamp < window.timestamp or stale_attack(window)
                or sample.hud.origin != window.view_origin
                or sample.image.shape[:2] != (window.height, window.width)):
            return None
        ox, oy = sample.hud.origin
        found = combo_slot(sample.image[oy:, ox:], sample.hud.scale, key)
        if not found or found[1]:
            return None
        x, y = found[0]
        return (x + ox, y + oy) if 0 <= x < window.width-ox and 0 <= y < window.height-oy else None

    def _click_food(self, window, raw, key, valid):
        # 直接点击同名快捷格。避免 Ctrl+数字被 Chrome 当成切换标签页，不碰全局修饰键。
        reference = self.latest_capture
        point = self.food_position(window, key)
        if point is None:
            return False
        x, y = point

        def still_here():
            if not valid() or stale_attack(window):
                return False
            return self.latest_capture is reference or self.food_position(window, key) == point

        return self._after_pointer(background_input.click(
            raw, x + window.x - raw.x, y + window.y - raw.y, 1, still_here))

    def send(self, window, decision):
        """后台不使用系统鼠标和键盘，投递失败也不切换为前台输入。"""
        # 所有模式只允许单击攻击。短步只能走绑定窗口的定向按键通道，
        # 不接受混入别的动作的指令，防止误用鼠标的组合键例外或前台按键。
        if (decision.clicks != 1 or decision.attack != (decision.point is not None)
                or decision.stride not in (None, "W", "S")
                or (decision.key is not None and food_key(decision.key) != decision.key)):
            return False
        actions = (decision.point is not None, decision.key is not None, bool(decision.camera),
                   decision.drag is not None, decision.jump, decision.cancel_target, decision.stride is not None)
        if sum(actions) != 1:
            return False
        if not self._can_begin(window, decision.attack):
            return False
        if decision.drag:
            # 即使屏幕外边框属于原始客户区，也不能把拖动位置延伸到截图之外。
            x, y, dx = decision.drag
            if not (0 <= x < window.width and 0 <= x + dx < window.width and 0 <= y < window.height):
                return False
        if not self.background:
            if decision.key and len(decision.key) == 1:
                return game.press(self.binding, window, ord(decision.key))
            if decision.point:
                return self._after_pointer(game.click(self.binding, window, *decision.point, count=decision.clicks))

        raw = window if self.background else game.client_window(self.binding)
        if raw and not self.background and window.view_origin is not None:
            ox, oy = window.view_origin
            raw = replace(raw, view_origin=(ox + window.x - raw.x, oy + window.y - raw.y))

        def valid():
            return self._input_valid(window, raw, decision.attack)

        if raw is None or not valid():
            return False
        if decision.key:
            if "+" in decision.key:
                return self._click_food(window, raw, decision.key, valid)
            return background_input.press(raw, ord(decision.key), valid)
        if decision.point:
            return self._after_pointer(background_input.click(raw, *decision.point, decision.clicks, valid))
        self._action = threading.Thread(target=self._navigate, args=(window, decision, raw),
                                        name="游戏定向操作", daemon=False)
        self._action.start()
        return True
