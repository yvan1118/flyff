"""只读复现采集断帧。仅屏蔽本次自检的第一条采集流，不改变游戏窗口。"""

import time

import win_game as game


def check_reconnect(app, expected, log):
    binding = app.selection()
    if (not app.check or not app.background.get() or not binding
            or f"{binding.hwnd:06X}" != expected.upper() or game.identify(binding.hwnd) != binding):
        log("断帧验收取消，未确认指定游戏窗口")
        app.close()
        return False

    app.run_check()
    source = app.session.source
    old = started = resumed = None
    paused = False

    def observe():
        nonlocal old, started, resumed, paused
        if not app.running:
            app.close()
            return
        if old is None and app.window is not None and source.stream is not None:
            old = source.stream
            # 只让第一条流不再交付新帧，关闭、定时重连和后续读取都走正式逻辑。
            source.fallback = lambda window: None
            old.read_timed = lambda: None
            started = time.monotonic()
            log("断帧验收，已读到角色生命条，模拟主采集和备用截图均无画面")
        elif started is not None and app.window is None and app.last_pause:
            paused = True
        elif (paused and resumed is None and old.closed and source.stream is not None
              and source.stream is not old and app.window is not None
              and app.window.hwnd == binding.hwnd and app.window.timestamp > started):
            resumed = time.monotonic() - started
        app.root.after(25, observe)

    observe()
    app.root.mainloop()
    if (app.checked and resumed is not None and not app.last_pause
            and game.identify(binding.hwnd) == binding):
        log(f"断帧验收通过，{resumed:.2f} 秒后恢复原窗口有效画面，已重新确认操作区域，未发送输入")
        return True
    log("断帧验收未通过，未完整观察到暂停、恢复和操作区域复核")
    return False

def measure_stream(detector, expected, log):
    """在绑定窗口只读核验实际采集、识别和连续跟踪，不启动战斗。"""
    import numpy as np
    from game_session import Session, Motion
    from targets import tracked_aims
    from yolo_vision import Vision

    selected = [b for b in game.list_games() if f"{b.hwnd:06X}" == expected.upper()]
    if len(selected) != 1 or detector is None:
        log("无法确认唯一的指定窗口和模型，未开始测速")
        return False
    binding = selected[0]
    vision = Vision(detector, log)
    session = Session(binding, True, log=log, vision=vision)
    motion = Motion()
    costs, ages = [], []
    start = end = None
    followed = confirmed = seen = changes = 0
    deadline = time.monotonic() + 12
    session.start()
    try:
        while time.monotonic() < deadline:
            sample = session.poll()
            if sample is None:
                time.sleep(.003)
                continue
            if sample.lost or game.identify(binding.hwnd) != binding:
                log("窗口已变化，结束只读测速")
                return False
            if sample.hud is None or not sample.window:
                continue
            hud, frame = sample.hud, sample.image
            stamp = sample.window.timestamp
            if start is None:
                start = stamp
            end = stamp
            ages.append((time.monotonic()-stamp)*1000)
            costs.append(sample.inference_ms)
            changes += int(motion.changed(frame, hud.origin, stamp))
            seen += bool(sample.tracks)
            followed += any(t.hits >= 2 for t in sample.tracks)
            ox, oy = hud.origin
            if tracked_aims(frame[oy:, ox:], sample.tracks, hud.scale):
                confirmed += 1
            if end - start >= 6:
                break
    finally:
        session.close()
        session.thread.join(timeout=.45)
    if start is None or end-start < 5 or changes < 2:
        log(f"只读测速未通过，有效画面 {len(costs)} 帧，更新 {changes} 帧")
        return False
    log(f"只读测速 {len(costs)} 帧，{(len(costs)-1)/(end-start):.1f} 帧/秒，场景变化 {changes} 帧，"
        f"检测中位 {np.median(costs):.1f} 毫秒，收帧至结果中位 {np.median(ages):.1f} 毫秒，"
        f"有候选 {seen} 帧，连续跟踪 {followed} 帧，实体复核 {confirmed} 帧，未发送输入")
    return True
