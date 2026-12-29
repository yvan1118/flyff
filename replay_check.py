"""回放已录制的战斗片段。仅用本进程的隔离窗口核对单击消息，不操作游戏。"""

import sys
import cv2
import numpy as np

from battle import Battle, Options
from combat_check import CombatCheck
from hud import Hud, read_hud
from hover_outline import hover_patch, outlined
from engagement import ground_in_range, ground_to_map
from targets import find_targets, verified_aim


def replay_mixed(samples, detector, log):
    """与真实模型一起回放同屏选怪，所有输入仅检查决策，绝不发送到游戏。"""
    from math import dist
    from yolo_vision import Vision

    path = samples / "giant_mix_right.png"
    frame = cv2.imdecode(np.fromfile(path, dtype=np.uint8), cv2.IMREAD_COLOR)
    # 用户截图左上角被助手窗口覆盖，只有生命值和视口参数由回放提供。
    hud = Hud((0, 0), 1, 1, ())
    for fleeing in (False, True):
        battle = Battle(Options(limited=False))
        battle.danger.fleeing = fleeing
        vision = Vision(detector, log)
        for index, now in enumerate((1., 1.13, 1.26)):
            tracks, _ = vision.observe(frame, hud, now)
            action = battle.decide(frame, hud, now, tracks=tracks)
            if action.stop or not battle.danger.tracks or dist(battle.danger.tracks[0][0], (-4, -7)) > .5:
                raise ValueError("同屏巨型怪定位或恢复异常")
            if index == 0:
                label = battle.candidate
                if (action.has_input or label not in battle.tracked or dist(label, (1202, 425)) > 6
                        or battle.tracked[label][1].confidence < .4):
                    raise ValueError("同屏未优先复核右侧最近的普通蘑菇")
            elif index == 1:
                if (not action.attack or action.clicks != 1 or not action.point or action.stride
                        or action.camera or dist(action.point, (1204, 445)) > 8):
                    raise ValueError("同屏落点没有对准右侧普通怪身体")
                point = action.point
            elif action.has_input or not battle.owned:
                raise ValueError("同屏安全追击被打断或重复操作")
        mode = "撤离中" if fleeing else "刚启动"
        log(f"巨怪同屏回放，{mode}第二帧选择右近普通蘑菇 {point}，第三帧保持追击，模拟满血，未发输入")
    # 夜间实拍保留两帧各自的真实画面、生命条、名称和小地图。巨型怪在右上。
    battle = Battle(Options(limited=False))
    vision = Vision(detector, log)
    for index, now in enumerate((1., 1.15)):
        path = samples / f"giant_mix_night_{index}.png"
        frame = cv2.imdecode(np.fromfile(path, dtype=np.uint8), cv2.IMREAD_COLOR)
        hud = read_hud(frame)
        if not hud or hud.hp < .96:
            raise ValueError("夜间同屏生命栏识别失败")
        tracks, _ = vision.observe(frame, hud, now)
        action = battle.decide(frame, hud, now, tracks=tracks)
        if not battle.danger.tracks or action.stop or action.camera or action.stride:
            raise ValueError("夜间同屏未识别巨怪或转向移动")
        if index == 0 and (action.has_input or battle.candidate not in battle.tracked):
            raise ValueError("夜间同屏没有先复核普通怪")
    if not action.attack or action.clicks != 1 or not action.point or dist(action.point, (1144, 487)) > 8:
        raise ValueError("夜间同屏没有选中最近的普通怪")
    log(f"巨怪同屏夜间连续实拍，读取完整生命条，第二帧选择普通蘑菇 {action.point}，未发输入")


def replay_beetle(samples, log):
    """复核原窗口中甲虫的悬停、遮挡及危险记录失效后的恢复。"""
    from giant_vision import find_giants
    from giant_marker import clear_nearby_field
    from giant_avoidance import Avoidance
    from types import SimpleNamespace

    def frame(name):
        return cv2.imdecode(np.fromfile(samples / name, dtype=np.uint8), cv2.IMREAD_COLOR)

    old, lit, covered = (frame(f"hover_beetle_{name}") for name in ("72.png", "80.jpg", "96.png"))
    point = (1086, 479)
    patch = hover_patch(old, point, 1)
    if not outlined(lit, point, before=patch) or outlined(covered, point, before=patch):
        raise ValueError("甲虫悬停亮边或遮挡判断有误")
    if any(outlined(lit, p, before=hover_patch(old, p, 1)) for p in ((1056, 479), (1108, 479))):
        raise ValueError("甲虫周围空地误判为亮边")
    for scale in (.75, .95, 1., 1.05, 1.1, 1.25, 1.5):
        if find_giants(cv2.resize(covered, None, fx=scale, fy=scale), scale):
            raise ValueError("普通甲虫名称误判为巨型")
    if clear_nearby_field(frame("giant_mix_right.png"), 1):
        raise ValueError("小地图近处仍有巨怪标记，错误解除避险")
    danger = Avoidance()
    danger.fleeing = True
    danger.tracks = [((2, 1), 0)]
    area = SimpleNamespace(position=(0, 0))
    for i, name in enumerate(("24.png", "48.png", "72.png")):
        danger.observe(frame("hover_beetle_" + name), 1, area, 8 + .12 * i)
        if danger.active != (i < 2):
            raise ValueError("旧危险记录过期后未按多帧安全复核恢复")
    log("现场甲虫回放通过，新增亮边可识别，重叠和空地均拒绝，普通甲虫未误报巨型，三帧复核后解除旧警报")
    for i, j, p in ((116, 118, (1324, 649)), (144, 150, (1175, 544))):
        plain, active = (frame(f"beetle_night_{n:04}.jpg") for n in (i, j))
        base = hover_patch(plain, p, 1)
        if not outlined(active, p, before=base, sensitivity=4):
            raise ValueError("夜间甲壳白边未通过默认档")
        for off in ((p[0] - 35, p[1]), (p[0] + 35, p[1])):
            if outlined(active, off, before=hover_patch(plain, off, 1), sensitivity=5):
                raise ValueError("高灵敏度误选甲壳外的地面")
    log("白边灵敏度实拍回放通过，4 档识别两组夜间甲虫，5 档均拒绝两侧地面")
    for i, j, p in ((204, 207, (1040, 361)), (207, 210, (888, 371))):
        plain, active = (frame(f"beetle_day_{n:04}.jpg") for n in (i, j))
        if not outlined(active, p, before=hover_patch(plain, p, 1), sensitivity=4):
            raise ValueError("日照下甲虫白边未通过默认档")
        if outlined(active, p, before=hover_patch(active, p, 1), sensitivity=5):
            raise ValueError("相同画面不应作为新增甲壳高亮")
    log("日照灰蓝甲壳实拍通过，4 档识别左右两只甲虫，5 档拒绝重复帧")
    old, active = (frame(f"beetle_night_{i:04}.jpg") for i in (150, 154))
    spot = (1175, 640)
    if not outlined(active, spot, before=hover_patch(old, spot, 1), sensitivity=5):
        raise ValueError("五档未认出甲虫翅尖断开的白边")
    for off in ((1135, 640), (1215, 640), (1175, 605), (1175, 680)):
        if outlined(active, off, before=hover_patch(old, off, 1), sensitivity=5):
            raise ValueError("五档错误沿用了旁边的白边")
    log("五档断开白边通过，拒绝四周空地")


def replay_spirit_edge(samples, detector, log):
    """实拍有白边的邪精灵，重组悬停前的参照图和丢框时序。只验收决策，不发输入。"""
    from copy import deepcopy
    from dataclasses import replace
    from types import SimpleNamespace
    from time import monotonic
    from assistant_app import Assistant, Hover
    from game_session import Result
    from win_game import Window
    from yolo_vision import Vision

    def load(index):
        return cv2.imdecode(np.fromfile(samples / f"spirit29_{index:04}.png", dtype=np.uint8),
                            cv2.IMREAD_COLOR)

    for index, point in ((121, (908, 547)), (162, (1048, 458)), (174, (1212, 401))):
        scene, before = load(index), load(index-1)
        hud = read_hud(scene)
        tracks, _ = Vision(detector, log).observe(scene, hud, 1.)
        previous = Battle(Options(limited=False, heal=False))
        first = previous.decide(scene, hud, 1., tracks=tracks)
        if first.has_input or previous.candidate_aim != point or not previous.track:
            raise ValueError(f"邪精灵第 {index} 帧未选中最近的普通怪")
        for off in ((point[0]+46, point[1]), (point[0]-46, point[1]),
                    (point[0], point[1]+42), (point[0], point[1]-43)):
            if outlined(scene, off, before=hover_patch(before, off, 1), sensitivity=5):
                raise ValueError("邪精灵白边误点相邻地面")
        for mode in ("偏移", "丢框", "采集先亮边"):
            app = Assistant.__new__(Assistant)
            app.check, app.sensitivity, app.controller = False, 5, previous
            app.session = SimpleNamespace(background=True, latest_capture=None)
            now = monotonic()
            app.probe = Hover(now-.04, now-.04, point, previous.candidate, 1., previous.track.track_id,
                              hover_patch(before, point, 1))
            win = Window(1, 1, "", 0, 0, scene.shape[1], scene.shape[0], timestamp=now-.01)
            frame = scene
            if mode == "采集先亮边":
                frame = before
                old = replace(win, timestamp=now-.06)
                app.session.latest_capture = Result(replace(win, timestamp=now-.05), scene, hud=hud)
                if app._fast_feedback(frame, hud, old, now):
                    raise ValueError("不能把悬停前的白边当作反馈")
                app.session.latest_capture = Result(win, scene, hud=hud)
                win = old
            feedback = app._fast_feedback(frame, hud, win, now)
            if not feedback:
                raise ValueError(f"第 {index} 帧邪精灵白边未触发")
            current = deepcopy(previous)
            # 模拟白边后丢框或中心漂移。游戏实际白线和热点均来自原始截图。
            moved = tuple(replace(t, box=(t.box[0]+18, t.box[1], t.box[2]+18, t.box[3]))
                          if t.track_id == previous.track.track_id else t for t in tracks)
            action = current.decide(frame, hud, 1.09, tracks=moved if mode == "偏移" else (), feedback=feedback)
            if not action.attack:
                raise ValueError("邪精灵高亮后又回到选怪")
            click = app.check_hover(previous, current, action, frame, hud, win, now)
            if not click.attack or click.point != point or click.clicks != 1:
                raise ValueError("邪精灵白边单击决策失败")
    log("五档邪精灵实拍重组回放通过，三只各模拟中心移动、丢框及采集先亮边，9 次单击决策，拒绝 3 次旧白边和 12 个相邻位置，未发送输入")


def replay(samples, log):
    from dataclasses import replace
    from heading import heading
    from map_guide import angle_between

    def sample(name):
        path = samples / (name + ".png")
        frame = cv2.imdecode(np.fromfile(path, dtype=np.uint8), cv2.IMREAD_COLOR)
        hud = read_hud(frame)
        if hud is None:
            raise ValueError("缺少可用的实战画面")
        return frame, hud

    def require(condition, message):
        if not condition:
            raise ValueError(message)

    def select():
        battle = Battle(Options(radius=24))
        first, second = sample("launch_3"), sample("launch_4")
        require(not battle.decide(*first, 0).has_input, "未等到第二帧就尝试点击")
        action = battle.decide(*second, .15)
        require(action.point and action.attack and action.clicks == 1, "普通目标没有生成单击攻击")
        return battle

    select()
    log("回放确认普通怪物连续两帧通过选怪")
    # 复用实拍地形、角色朝向和地图标记，单独重组空视野下的两类方向。
    for name, aligned in (("patrol_before", False), ("patrol_turned", True)):
        scene, hud = sample(name)
        scout = Battle(Options(limited=False, heal=False))
        for t in (0., .15):
            area = scout.area
            area.observe(scene, hud.scale, t, force=True)
            forward = heading(scene, hud.scale)
            require(area.position is not None and forward, "巡逻回放缺少地图位置或朝向")
            if aligned:
                dots = tuple(p for p in area.current.dots if abs(angle_between(forward, p)) <= 17)
                area.current = replace(area.current, dots=dots)
            action = scout.hunt.plan(scene, hud, t, area, scout.search, scout.danger)
            require(action and not action.point and not action.jump, "地图寻怪误点或误跳")
            if not t:
                require(not action.has_input, "单帧橙点触发了走动")
        require(action.stride == "W" if aligned else bool(action.camera), "怪群朝向与走动不符")
    log("怪群回放通过，侧方先转向，前方连续确认后短按前进，未点地或跳跃")
    contact = Battle(Options(limited=False, heal=False))
    start = sample("proof_px_latest_start")
    contact.decide(*start, 0)
    require(contact.decide(*start, .2).attack, "近身保护回放未选中怪物")
    locked = sample("proof_px_latest1")
    for i in range(9):
        action = contact.decide(*locked, .35 + i * .55)
        require(contact.close_lock and not action.has_input, "近身等待首次伤害时误跳或取消")
    log("近身保护回放通过，实拍满血锁定画面持续 4.4 秒，未跳跃、补点或取消")
    if getattr(sys, "frozen", False):
        from yolo_vision import Detector, Vision
        from targets import tracked_aims
        from tools.evaluate_yolo import load_samples, benchmark, evaluate
        labels, frames = load_samples(samples)
        detector = Detector(log=log)
        replay_mixed(samples, detector, log)
        replay_beetle(samples, log)
        if (samples / "spirit29_0121.png").is_file():
            replay_spirit_edge(samples, detector, log)
        grass = Vision(detector, log)
        for i in (3, 6, 9):
            path = samples / f"beetle_grass_{i:04}.jpg"
            scene = cv2.imdecode(np.fromfile(path, dtype=np.uint8), cv2.IMREAD_COLOR)
            tracks, _ = grass.observe(scene, read_hud(scene), i * .05)
            if i > 3:
                candidates = tracked_aims(scene, tracks, 1)
                require((1143, 419) in candidates and
                        np.linalg.norm(np.subtract(candidates[(1143, 419)][0], (1140, 438))) < 4,
                        "亮草地上的普通甲虫没有稳定通过名称和实体检查")
        log("亮草地实拍通过，连续两帧确认近处甲虫名称和身体位置")
        predictions, times = benchmark(detector, frames)
        stats = evaluate(labels, predictions, .4)
        hits = sum(value["命中"] for value in stats["目标"].values())
        danger = sum(value["命中"] for value in stats["危险点"].values())
        log(f"成品 YOLO 抽样命中 {hits}/53，危险点命中 {danger}/25，检测中位 {times['p50毫秒']} 毫秒")
        require(hits >= 30 and danger == 0, "成品模型的抽样表现不符合要求")
        if (samples.parent / "训练标注/新采集/批次划分.json").is_file():
            from tools.check_harvest import evaluate as evaluate_new
            result = evaluate_new(detector)
            summary = result["标注数、单帧命中数、可悬停数"]
            log(f"新怪实拍回放 {len(result['明细'])} 帧，标注数、检测数、可悬停数 {summary}")
            require(all(summary[name][2] > 0 for name in ("邪精灵", "迪米", "山岭剑龙", "蓝纹海马")),
                    "新怪实拍缺少可复核的候选")
            require(summary["危险区"][2] == 0, "新怪实拍中危险位置被当成普通目标")
            from tools.check_harvest import audit_background
            audit = audit_background(detector)
            shot = audit["play_20261227_172245_249133_0056.png"]
            false_tracks = sum(item["背景建轨"] for item in audit.values())
            false_aims = sum(item["背景可悬停"] for item in audit.values())
            log(f"第 56 帧海马命中 {shot['命中']}/{shot['标注']}，背景建轨 {shot['背景建轨']}，"
                f"共 {len(audit)} 帧建筑和树叶背景建轨 {false_tracks}，可悬停 {false_aims}")
            require(false_tracks == 0 and shot["命中"] >= 18 and false_aims == 0,
                    "海马漏检过多或背景误报未通过验收")
        vision = Vision(detector, log)
        stable = 0
        for name, pic in frames.items():
            hud = read_hud(pic)
            vision.reset()
            vision.observe(pic, hud, 1)
            observations, _ = vision.observe(pic, hud, 1.1)
            usable = tracked_aims(pic, observations, hud.scale)
            for point, track in usable.values():
                require(track.hits >= 2, "同画面未保持轨迹")
                for x, y, radius, _ in labels[name]["negatives"]:
                    require((x-point[0])**2 + (y-point[1])**2 > radius**2, "危险位置被选为攻击落点")
                stable += 1
        require(stable > 0, "无可用的实体复核结果")
        log(f"成品连续帧复核 {stable} 个模型候选，抽样危险落点均已排除")
        for name, required in (
                ("chain_pre", {(633, 460), (1480, 101), (1305, 52), (837, 251), (981, 518)}),
                ("chain_field004", {(872, 470), (505, 245)}),
                ("chain_field033", {(1095, 346), (444, 369)}),
                ("chain_B017", {(909, 525)})):
            if not (samples / (name + ".png")).is_file():
                continue
            scene, hud = sample(name)
            vision.reset()
            vision.observe(scene, hud, 1)
            tracks, _ = vision.observe(scene, hud, 1.08)
            choices = tracked_aims(scene, tracks, hud.scale)
            require(required.issubset(choices), f"{name} 甲虫或蘑菇未通过实体确认")
            log(f"连战实拍 {name}，复核通过 {len(required)} 只甲虫和蘑菇")
        for name, labels_at_edge in (("locktest_b075", {(73, 287)}), ("locktest_c003", {(85, 269)}),
                                     ("proof_ground_live1", {(1854, 495)}),
                                     ("locktest_a002", {(1208, 51), (1316, 24)})):
            if not (samples / (name + ".png")).is_file():
                continue
            scene, hud = sample(name)
            vision.reset()
            for stamp in (1., 1.05, 1.10):
                tracks, _ = vision.observe(scene, hud, stamp)
            choices = tracked_aims(scene, tracks, hud.scale)
            require(labels_at_edge.issubset(choices), f"{name} 视口边缘目标未通过实体复核")
            for label in labels_at_edge:
                require(not outlined(scene, choices[label][0], hud.scale), "边缘静态画面误认成高亮")
            log(f"视口边缘实拍 {name}，复核通过 {len(labels_at_edge)} 处，未亮边不点击")
        if (samples / "chain_A014.png").is_file():
            plain, hud = sample("chain_A014")
            for name, point in (("chain_A016", (575, 384)), ("chain_A018", (1185, 122))):
                lit, _ = sample(name)
                before = hover_patch(plain, point, hud.scale)
                require(outlined(lit, point, hud.scale, before=before), "甲虫已出现亮边却未通过")
                require(not outlined(plain, point, hud.scale, before=before), "未悬停的甲虫误判为亮边")
            log("连战实拍确认两只浅蓝甲虫悬停前后的高亮差异")
        if (samples / "chain_G039.png").is_file():
            from targets import recheck_preview
            before, hud = sample("chain_G026")
            scene, _ = sample("chain_G039")
            point, name = (1431, 87), (1436, 51)
            require(recheck_preview(scene, name, point, 0, hud.scale) == point, "上缘高亮后未读到普通蘑菇")
            patch = hover_patch(before, point, hud.scale)
            require(outlined(scene, point, hud.scale, before=patch), "漏掉上缘暗红蘑菇的新白边")
            scene[59:127, 1385:1480] = 0
            require(recheck_preview(scene, name, point, 0, hud.scale) is None, "身体消失后仍沿用上缘悬停")
            log("上缘蘑菇预选后白边复核通过，身体消失时拒绝沿用")
        if (samples / "lock1425_start.png").is_file():
            raw, hud = sample("lock1425_start")
            require(raw.shape[:2] == (911, 1920), "原窗口锁定样本尺寸不符")
            # 截图左上角被助手覆盖，报告图仅复查怪物区域，绝不据此推断角色血量。
            for name, label, point in (("lock1425_start", (1300, 371), (1298, 392)),
                                       ("lock1425_report", (1324, 313), (1318, 358))):
                path = samples / (name + ".png")
                if not path.is_file():
                    continue
                scene = cv2.imdecode(np.fromfile(path, dtype=np.uint8), cv2.IMREAD_COLOR)
                vision.reset()
                tracks, _ = vision.observe(scene, hud, 1)
                choices = tracked_aims(scene, tracks, hud.scale)
                require(label in choices and choices[label][0] == point, "右侧咚咚菇复核失败")
                require(not outlined(scene, point, hud.scale), "未悬停的蘑菇不能直接点击")
                log(f"原视口实拍 {name}，确认咚咚菇身体 {point}，未高亮时不点击")
        for name, label in (("locktest_c042", (593, 554)), ("locktest_c049", (805, 656))):
            if not (samples / (name + ".png")).is_file():
                continue
            scene, hud = sample(name)
            vision.reset()
            vision.observe(scene, hud, 1)
            tracks, _ = vision.observe(scene, hud, 1.08)
            choices = tracked_aims(scene, tracks, hud.scale)
            require(label in choices, "被名字挡住的红菇未能复核")
            point, track = choices[label]
            x, y = label
            scene[y+7:y+90, x-69:x+69] = (43, 100, 140)
            require(not tracked_aims(scene, [track], hud.scale), "只有怪名和旧框时仍可点击")
            log(f"俯视实拍 {name} 落点 {point}，移除身体后已拒绝原框")
        if (samples / "locktest_final042.png").is_file():
            for n, x, y, valid in ((26, 999, 353, True), (29, 1025, 319, True),
                                   (42, 802, 318, True), (77, 1231, 217, True),
                                   (23, 965, 409, False), (35, 1037, 297, False)):
                scene, hud = sample(f"locktest_final{n:03}")
                require(outlined(scene, (x, y), hud.scale) == valid, f"独眼蝠实拍第 {n} 帧判断错误")
                require(not outlined(scene, (x+16, y), hud.scale), "独眼蝠旁的偏移点误判")
            log("独眼蝠实拍 4 处躯干亮边已确认，人物遮挡、无高亮和偏移点已拒绝")
        if (samples / "locktest_liveD020.png").is_file():
            for n, x, y, valid in ((20, 1011, 123, True), (21, 1011, 123, True),
                                   (28, 1560, 240, True), (29, 1560, 240, True),
                                   (35, 731, 145, False), (63, 176, 323, False)):
                scene, hud = sample(f"locktest_liveD{n:03}")
                require(outlined(scene, (x, y), hud.scale) == valid, f"暗红菌盖实拍第 {n} 帧判断错误")
            log("暗红菌盖实拍 4 帧高亮已确认，无高亮与偏离菌盖的旧落点已拒绝")
        if (samples / "locktest_E013.png").is_file():
            for n in (13, 14, 18, 19, 23, 24):
                scene, hud = sample(f"locktest_E{n:03}")
                point = verified_aim(scene, (965, 361), hud.scale)
                require(point and outlined(scene, point, hud.scale), "角色名挡住菌盖时没能核对身体")
            log("名字与红盖重叠时，6 帧均在同一躯干内找到悬停亮边")
        if (samples / "proof_yolo_run8.png").is_file():
            vision.reset()
            duel = Battle(Options(limited=False, heal=False))
            first, hud = sample("proof_yolo_run7")
            tracks, _ = vision.observe(first, hud, 1)
            initial = duel.decide(first, hud, 1, tracks=tracks)
            point = duel.candidate_aim
            require(not initial.has_input and duel.candidate == (802, 357) and point is not None
                    and not outlined(first, point), "未优先悬停近身目标或把未亮边的怪判成高亮")
            second, hud = sample("proof_yolo_run8")
            tracks, _ = vision.observe(second, hud, 1.1)
            hit = duel.decide(second, hud, 1.1, tracks=tracks)
            require(hit.attack and hit.clicks == 1 and duel.clicked == (802, 357)
                    and outlined(second, point) and not outlined(second, (point[0] + 48, point[1])),
                    "近怪挥拳时丢失锁定或误认相邻地面")
            log("实拍复核通过，先选近怪，挥拳后仍是同一只，悬停点亮边且相邻地面未通过")
            if sys.platform == "win32":
                from assistant_app import Hover, current_hover
                from game_session import Result
                from win_game import Window
                from dataclasses import replace
                # 重组原有目标栏、悬停和更晚到达的采集帧，检查最后一次投递前否决。
                original, _ = sample("proof_prelock3")
                selected = second.copy()
                selected[:68, 815:1105] = original[:68, 815:1105]
                probe = Hover(1., 1., point, (802, 357), hud.scale, before=hover_patch(first, point, hud.scale))
                win = Window(1, 1, "", 0, 0, selected.shape[1], selected.shape[0], timestamp=1.1)
                latest = Result(replace(win, timestamp=1.15), selected.copy(), hud=hud)
                require(current_hover(latest, win, hud, probe, selected=selected), "已有普通目标被新画面错误否决")
                require(not current_hover(latest, win, hud, probe), "新出现的目标未阻止单击")
                latest.image[:68, 815:1105] = sample("proof_release5")[0][:68, 815:1105]
                require(not current_hover(latest, win, hud, probe, selected=selected), "目标变化后仍允许旧落点")
                log("预选目标重组实拍通过，原血条不再阻止单击，新锁定和目标变化仍会阻止单击")
        if (samples / "near_dec27_0_1.png").is_file():
            pair = ((728, 412), (1590, 191))
            for group, point in enumerate(pair):
                for number in (1, 3, 5):
                    frame, hud = sample(f"near_dec27_{group}_{number}")
                    require(outlined(frame, point, hud.scale)
                            and not outlined(frame, pair[1-group], hud.scale), "亮边误判或漏判")
            log("原窗口六张悬停画面通过，仅实际高亮的那只可继续复核")
        if (samples / "hover_near_v3_0_base.png").is_file():
            for series, point in (("v3_0", (815, 263)), ("v5_5", (131, 463))):
                old, hud = sample(f"hover_near_{series}_base")
                before = hover_patch(old, point, hud.scale)
                for index in (1, 3, 5):
                    frame, hud = sample(f"hover_near_{series}_{index}")
                    require(outlined(frame, point, hud.scale, before=before)
                            and not outlined(old, point, hud.scale, before=hover_patch(frame, point, hud.scale)),
                            "悬停前后对比未能区分亮边")
            night, hud = sample("near_dec27_fight12")
            require(verified_aim(night, (253, 226), hud.scale) is not None, "夜间小蘑菇丢失")
            log("夜间蘑菇和甲虫悬停对照通过，反向回放未误判高亮")
        del frames, vision, detector
    hovering, hud = sample("proof_chase_ready")
    ordinary, _ = sample("proof_chase_start")
    require(outlined(hovering, (1066, 448), hud.scale), "未识别悬停后的怪物白色描边")
    require(not outlined(ordinary, (543, 459), 1), "未悬停的普通怪被误认为高亮")
    require(not outlined(hovering, (740, 417), 1), "空地被误认为怪物描边")
    log("实拍描边对照通过，未高亮怪物与空地均不允许后台点击")
    if (samples / "proof_handoff_live35.png").exists():
        for number, point, expected in ((15, (1252, 127), True), (20, (999, 174), False),
                                        (30, (1168, 194), True), (35, (948, 246), True)):
            pic, hud = sample(f"proof_handoff_live{number}")
            require(hud.scale == 1 and hud.origin == (0, 0), "黄昏草地导致面板位置误判")
            require(outlined(pic, point, hud.scale) == expected, "黄昏悬停描边判断错误")
            require(not outlined(pic, (point[0] + 48, point[1]), hud.scale), "怪物旁边的地面被误判")
        log("黄昏实拍复核通过，三处金白描边均已确认，无描边和旁边空地均已排除")
    # 将同一种实拍怪物放在两个位置，右侧正在逼近，左侧始终更近。
    # 两条重组序列只改变生命面板，独立验证反击优先与无伤就近选择。
    base, _ = sample("proof_px_end_start")
    wounded, _ = sample("proof_px_end2")
    for hurt in (False, True):
        duel = Battle(Options(radius=24, heal=False, scan=False))
        for i, approaching in enumerate((1123, 1087, 1086)):
            frame = base.copy()
            for x in (885, approaching):
                frame[426:510, x-39:x+39] = base[227:311, 1179:1257]
            if i and hurt:
                frame[:110, :227] = wounded[:110, :227]
            decision = duel.decide(frame, read_hud(frame), .15*i)
            if decision.attack:
                break
            require(not decision.has_input, "反击复核时中途移动或取消")
        require(decision.attack and decision.point == ((1084, 469) if hurt else (883, 469)),
                "受击反击或无伤就近选择未命中预期实体")
    log("重组实拍对照确认受伤时优先反击刚靠近的怪，未受伤时选最近的怪")
    # 取消向外追击后，近身反击不能被“只向内选怪”误拦。按两次取样的顺序
    # 重组不同攻击姿势，压缩时间并隔离食物检查，另用实际空栏画面验证停机。
    edge = Battle(Options(radius=24, heal=False))
    for i in range(1, 4):
        frame, hud = sample(f"proof_ground_finish{i}")
        edge.area.observe(frame, hud.scale, i * .15, force=True)
    edge.retaliation.observe(hud.hp, .45)
    hit, after = sample("proof_ground_finish4"), sample("proof_ground_defense")
    require(not edge.decide(*hit, .60).has_input, "仅看一帧就触发了反击或移动")
    counter = edge.decide(*after, .75)
    require(edge.area.position == (9, 16) and counter.attack and counter.clicks == 1
            and counter.point == (1014, 503) and "反击" in counter.message,
            "贴身攻击者被外圈过滤或被人物遮挡的脚部影响")
    empty = Battle(Options(radius=24))
    stop = empty.decide(*sample("proof_ground_finish5"), 0)
    require(stop.stop and not stop.has_input and "食物栏为空" in stop.message, "空栏启动时仍准备开怪")
    log("外圈受击实拍重组回放确认在 18.4 / 24 处单击贴身攻击者，另验空栏时禁止开怪")
    frame, hud = sample("proof_ground_final_start")
    nearby = Battle(Options(radius=24, heal=False))
    nearby.decide(frame, hud, 0)
    choice = nearby.decide(frame, hud, .15)
    require(choice.attack and choice.point == (1188, 464), "错误跳过左右两只近怪，选择了远处目标")
    log("近怪实拍重放确认优先选择右侧最近的普通菇，未点击前方远怪")
    # 从最后一帧掉血开始，重复采样两张实拍的死亡动画，检查下一击落在哪只怪身上。
    for name, live in (("proof_ground_verify5", (834, 435)), ("proof_ground_live3", (817, 291))):
        frame, hud = sample(name)
        end = Battle(Options(radius=24, heal=False, scan=False))
        end.area.observe(frame, hud.scale, 0)
        end.owned, end.damage_seen, end.startup = True, True, False
        end.target_hp = .16
        for now in (.13, .26, .4, .53):
            action = end.decide(frame, hud, now)
            if now < .53:
                require(not action.has_input, "结算期间重复点怪")
        require(action.attack and action.point == live, "结算后未跳过残留在原地的倒地怪")
    log("两组实拍倒地动画重放确认跳过残留怪名，下一击落在旁边的活怪身上")
    existing = Battle(Options(radius=24, heal=False))
    for i, now in ((1, 0), (2, .32), (3, .78)):
        frame, hud = sample(f"proof_prelock{i}")
        action = existing.decide(frame, hud, now)
        if i < 3:
            require(not action.has_input and not action.stop, "未观察已有目标血量就开始操作")
    choices = find_targets(frame, hud.scale)
    require(choices and action.attack and action.clicks == 1 and action.point == verified_aim(frame, choices[0], hud.scale),
            "已有满血小独眼蝠时没有主动单击攻击最近的普通怪")
    log("回放确认启动时已有满血小独眼蝠，复核后主动单击攻击最近普通怪")
    # 保留实拍的怪物位置，将另一帧的甲虫目标栏放回画面，复现开机前已选中甲虫的情况。
    beetle = Battle(Options(radius=24, heal=False))
    panel, _ = sample("proof_release5")
    for index, now in ((2, 0), (3, .8), (3, .95)):
        scene, scene_hud = sample(f"proof_evening{index}")
        scene[:68, 815:1105] = panel[:68, 815:1105]
        attempt = beetle.decide(scene, scene_hud, now)
        if index == 2:
            require(not attempt.has_input and not attempt.stop, "未核对预选甲虫便开始操作")
        elif now == .8:
            require(not attempt.has_input, "隔帧时间太长仍沿用陈旧的甲虫落点")
    require(attempt.attack and attempt.clicks == 1 and np.linalg.norm(np.subtract(attempt.point, (698, 369))) < 12,
            "未能接管已有甲虫目标并单击最近甲虫")
    log("回放确认已有甲虫目标栏时仍会单击附近的普通甲虫")
    if sys.platform == "win32":
        from input_check import check_food_click, check_single_click, check_turn_interruption
        bar, _ = sample("proof_field_7")
        for key, point in (("Ctrl+1", (1426, 730)), ("Alt+0", (1750, 770))):
            require(check_food_click(bar, key, point), f"{key} 回血格的单击位置或消息不符")
        log("隔离窗口确认模拟低血量时 Ctrl+1、Alt+0 各只单击对应回血格一次，无组合键消息")
        require(check_single_click(action, frame.shape), "后台单击消息或坐标不符")
        log("本进程测试窗口确认只收到一次左键按下和一次松开")
        require(check_turn_interruption(), "右转中断未松键或下一次独立转向失败")
        log("隔离窗口确认右转中断后按键已释放，未重发，后续独立转向正常")

    battle = Battle(Options(radius=24, heal=False))
    result = CombatCheck(log)
    for i in (1, 2):
        frame, hud = sample(f"proof_speed2before{i}")
        action = battle.decide(frame, hud, i * .14)
    require(action.attack and action.clicks == 1 and action.point == (916, 529), "独眼蝠实测单击点不符")
    result.sent(action, frame, hud)
    for i, name in enumerate(("hit0", "hit9", "hit12", "hit18", "hit25", "end"), 1):
        frame, hud = sample("proof_speed2" + name)
        action = battle.decide(frame, hud, .28 + i * .33)
        require(not action.has_input, "已出手后重复操作")
        result.observe(frame, hud, battle.visible_hp, battle.area.distance)
    require(result.hits == 1 and result.confirmed == 0, "未区分目标掉血与经验结算")
    log("独眼蝠实拍回放确认单击后目标掉血，未把未变的经验计为结算")

    battle = Battle(Options(radius=24))
    result = CombatCheck(log)
    frame, hud = sample("proof_field_1")
    battle.decide(frame, hud, 0)
    action = battle.decide(frame, hud, .16)
    require(action.point and action.attack and action.clicks == 1, "普通怪物无法锁定")
    result.sent(action, frame, hud)
    for i in (2, 3, 4, 5):
        frame, hud = sample(f"proof_field_{i}")
        battle.decide(frame, hud, i * .45)
        result.observe(frame, hud, battle.visible_hp, battle.area.distance)
    require(result.confirmed == 1, "未能确认战斗结算")
    log("回放确认普通怪物掉血并结算经验")

    # 以同一张起始图复核点击，末帧重复一次来模拟连续三次采样时目标栏都已消失。
    quick = Battle(Options(radius=24, heal=False, scan=False))
    result = CombatCheck(log)
    frame, hud = sample("proof_px_latest_start")
    quick.decide(frame, hud, 0)
    action = quick.decide(frame, hud, .2)
    require(action.attack, "近身回放未能单击选怪")
    result.sent(action, frame, hud)
    for i, index in enumerate((1, 2, 3, 3), 2):
        frame, hud = sample(f"proof_px_latest{index}")
        action = quick.decide(frame, hud, i * .2)
        require(not action.has_input, "近身目标消失后误发取消或点地")
        result.observe(frame, hud, quick.visible_hp, quick.area.distance, quick.close_lock)
    require(result.confirmed == 1 and result.hits == 0, "未能独立确认近身目标消失后的经验变化")
    log("近身实拍重组回放确认一次经验变化，未误记为直接观察到掉血")

    # 按日志重组实拍地形和目标栏，复现满血锁定后从内圈走到约 16 / 24 的情况。
    # 保留每帧自己的小地图，避免直接给决策器指定测试距离。
    edge = Battle(Options(radius=24, heal=False))
    frame, hud = sample("proof_finalstart")
    edge.decide(frame, hud, 0)
    require(edge.decide(frame, hud, .15).attack, "边界回放没有选中普通怪物")
    full, _ = sample("proof_finalhit4")
    hit, _ = sample("proof_finalhit5")
    for now, index, panel in ((.45, 1, full), (1, 2, full), (1.4, 3, full), (1.7, 3, full), (2, 3, hit)):
        frame, hud = sample(f"proof_finalhit{index}")
        frame[:68, 815:1105] = panel[:68, 815:1105]
        state = edge.decide(frame, hud, now)
        require(not state.has_input and not state.stop and edge.owned, "锁定后意外打断攻击或点击地面")
        if index == 3:
            require(edge.area.distance is not None and 15.5 < edge.area.distance < 16.5,
                    "边界回放未复现 16 / 24 的位置")
    require(edge.damage_seen, "边界回放没有确认目标掉血")
    log("重组实拍回放到达 16 / 24，满血锁定到目标掉血期间无取消和地面点击")

    # 草地边缘的这组原始实拍曾连续丢失定位。检查复核后的位移及向内选怪。
    grass = Battle(Options(radius=24, heal=False))
    for index, name in enumerate(("start", "one", "two", "3", "4")):
        frame, hud = sample("proof_compact_side_" + name)
        grass.area.observe(frame, hud.scale, index)
        if index >= 3:
            require(grass.area.position == (-12, 15), "草地边缘定位中断或不一致")
            require(grass.area.start_step(frame, hud, index) is None, "草地边缘错误点击地面")
            points = grass._allowed(frame, hud)
            if index == 3:
                require(points == [(583, 708)], "未能只保留起点方向的目标")
            else:
                require(not points, "没有朝内的目标时仍试图向外追击")
    log("草地实拍连续两次复核到 19.2 / 24，未点地，仅保留朝内的目标")
    # 用相同的移动路径复核两种满血锁定状态，画面主体分别是远怪和近身怪。
    for close in (False, True):
        guard = Battle(Options(radius=24, heal=False, scan=False))
        frame, hud = sample("proof_compact_side_start")
        guard.decide(frame, hud, 0)
        require(guard.decide(frame, hud, .2).attack, "未能启动外圈对照回放")
        for i, tile in enumerate(("one", "two", "3"), 2):
            frame, hud = sample("proof_stable_two" if close and tile == "3" else "proof_stable_one")
            terrain, _ = sample("proof_compact_side_" + tile)
            frame[:210, -210:] = terrain[:210, -210:]
            action = guard.decide(frame, hud, i * .2)
            require(guard.visible_hp == 1 and action.point is None, "回放期间失去满血目标或点地")
        require(guard.area.position == (-12, 15), "对照回放未到达外圈")
        if not close:
            require(action.cancel_target, "未拦住向外追赶的远怪")
            continue
        require(guard.owned and not action.has_input, "近身满血目标被误取消")
        frame, hud = sample("proof_stable_hit")
        frame[:210, -210:] = terrain[:210, -210:]
        action = guard.decide(frame, hud, 1.0)
        require(not action.has_input and guard.damage_seen, "近身后未能继续到实际掉血")
    log("重组实拍对照回放，同为 19.2 / 24，近身满血保留至掉血，远怪向外追击被拦截")

    # 使用上面同一条会触发定点保护的高速外移路线，默认模式必须保持第一次锁定。
    free = Battle(Options(radius=24, limited=False, heal=False, scan=False))
    start = sample("proof_compact_side_start")
    free.decide(*start, 0)
    require(free.decide(*start, .2).attack, "不限起点未能选中普通怪")
    for i, tile in enumerate(("one", "two", "3", "4"), 2):
        frame, hud = sample("proof_stable_hit" if i == 5 else "proof_stable_one")
        terrain, _ = sample("proof_compact_side_" + tile)
        frame[:210, -210:] = terrain[:210, -210:]
        action = free.decide(frame, hud, i * .2)
        require(free.owned and not action.has_input and not action.stop, "不限起点仍会打断攻击或再次点击")
    require(free.damage_seen and free.area.anchor is None, "不限起点没有保持到目标掉血")
    log("不限起点重放外追路线，首次单击至掉血无取消、移动或补点")
    # 原图上移除顶部血条的对齐条件，保留真实四角框，模拟独立的血量识别中断。
    for name in ("proof_ground_live2", "proof_normal_1"):
        frame, hud = sample(name)
        frame[5:94, 820:1100] = frame[:89, 820:1100].copy()
        hold = Battle(Options(limited=False, heal=False))
        for now in (0, .2, 1.6, 2, 4):
            action = hold.decide(frame, hud, now)
            require(hold.visible_hp is None and "锁定框" in action.message and not action.has_input,
                    "血条暂时不可读时向已锁定目标发出了新动作")
    log("两组实拍模拟血条偏移 5 像素，锁定框仍在时连续 4 秒未补点")

    # 原样接续八帧小地图，第七帧的路沿残片需要此前积累的参考地形共同确认。
    area = Battle(Options(radius=24, heal=False)).area
    frame, hud = sample("proof_px_latest_start")
    area.observe(frame, hud.scale, 0)
    anchor = area.anchor
    require(anchor is not None and area.position == (0, 0), "未能确认实拍起点")
    for i in range(1, 8):
        frame, hud = sample(f"proof_px_latest{i}")
        area.observe(frame, hud.scale, i)
        require(area.anchor is anchor, "复核定位时意外重设起点")
        if i >= 6:
            require(area.position == (-10, 14), f"第 {i} 帧实拍位置异常，得到 {area.position}")
    log("实拍回放确认起点保持不变，第 6、7 帧均定位到 (-10, 14)")

    giant, _ = sample("proof_field_7")
    require(not any(abs(x-692) < 65 and abs(y-304) < 50 for x, y in find_targets(giant)),
            "误选了巨型怪")
    for i in (9, 10):
        battle = select()
        decision = battle.decide(*sample(f"proof_field_{i}"), .3)
        require(decision.cancel_target and not decision.key and "巨型" in decision.message,
                "巨型怪物未触发取消追击")
        require(battle.decide(*sample("launch_4"), 1.4).stop, "取消巨型怪后仍在攻击")
    log("回放确认巨型怪物已排除，无法定位时取消追击并停止")
    turns = strides = 0
    for name in ("field_5", "field_6", "field_7", "field_8", "field_9", "field_10", "ground_before"):
        frame, hud = sample("proof_" + name)
        battle = Battle(Options(radius=24, heal=False))
        step = battle.decide(frame, hud, 0)
        forward = battle.danger.forward
        require(step.point is None and not step.attack and not step.stop and battle.danger.tracks,
                f"巨型怪避让出现点地、攻击或未识别目标，画面 {name}")
        if name == "ground_before":
            require(step.stride == "S", "正后方可通行时没有短按后退")
        if step.camera:
            require(not step.stride and step.camera in (-1, 1) and .07 <= step.camera_seconds <= .33,
                    "巨型怪避让转向时同时移动或转向参数不符")
            turns += 1
            continue
        require(step.stride in ("W", "S"), "没有生成安全的撤离动作")
        strides += 1
        # 沿键盘前后方向验证地面及半径，检查点不会发送到游戏。
        offset = 136 if step.stride == "S" else -136
        probe = (frame.shape[1] // 2, frame.shape[0] // 2 + round((68 + offset) * hud.scale))
        delta = ground_to_map(probe, frame.shape, hud.scale, forward)
        require(delta and ground_in_range(probe, frame.shape, hud.scale, forward, (0, 0), 24)
                and all(dx * delta[0] + dy * delta[1] < 0 for (dx, dy), _ in battle.danger.tracks),
                "撤离方向靠近巨型怪或超出半径")
    log(f"回放确认 7 个巨型怪实拍场景均未点地，{turns} 次先转镜头，{strides} 次短按前后键避让")
    battle = Battle(Options(radius=24))
    empty = battle.decide(*sample("proof_town"), 0)
    require(empty.stop and not empty.has_input and "食物栏" in empty.message, "空食物栏未阻止启动")
    log("回放确认空食物栏会阻止开怪，全部检查均未发送游戏操作")
