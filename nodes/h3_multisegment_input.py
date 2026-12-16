# -*- coding: utf-8 -*-
"""H3 多段输入（单文件节点，放进 nodes/ 即可）

多段提示词 + 公共/本段参考素材（图/视频/音频），按「输出第几段」输出带官方标签的提示词和素材，
接官方 MiniMaxH3ReferenceToVideo 同编号的输入。只做输入，不做采样/解码/拼接。
前端编辑器在 web/h3_multiseg.js（和本文件一起放进你的框架目录）。

编号：公共素材占前面的编号，本段额外素材接在后面（图最多 9、视频 3、音频 3）。
提示词引用：[[c:img:1]] 公共第 1 张图；[[s:img:1]] 本段第 1 张图；vid/aud 同理；
也可直接写官方标签 <Picture N> / <Video N> / <Audio N>（会校验编号存在）。
"""
from __future__ import annotations

import hashlib
import json
import logging
import math
import os
import re
import shutil
import subprocess

# ============================================================ 纯逻辑（时间线解析/编号/校验）

# kind -> (JSON 键, 官方标签名, 上限, 中文名)
KINDS = {
    "img": ("images", "Picture", 9, "参考图"),
    "vid": ("videos", "Video", 3, "参考视频"),
    "aud": ("audios", "Audio", 3, "参考音频"),
}
# 与上一段的衔接方式（第 2 段起有意义）。与「H3 潜空间前缀复制」节点的下拉选项一致。
JOINS = ("复制", "引导", "硬切")
DEFAULT_JOIN = "复制"
MODE_REF = "参考生视频"
MODE_FL = "首尾帧视频"
MODE_VE = "视频编辑"
MODES = (MODE_REF, MODE_FL, MODE_VE)
GUIDE_MAX = 6  # 每段最多几张引导图片
_TOKEN_RE = re.compile(r"\[\[\s*([cs])\s*:\s*(img|vid|aud)\s*:\s*(\d+)\s*\]\]", re.IGNORECASE)
_LITERAL_RE = re.compile(r"<(Picture|Video|Audio)\s+(\d+)\s*>", re.IGNORECASE)
_TAG_TO_KIND = {"picture": "img", "video": "vid", "audio": "aud"}


class TimelineError(ValueError):
    """时间线数据有问题（会原样显示给用户）。"""


def _clean_items(raw, where: str) -> list[dict]:
    """只保留填了文件名的素材项，保持顺序。"""
    out: list[dict] = []
    if raw is None:
        return out
    if not isinstance(raw, list):
        raise TimelineError(f"{where}：素材列表格式不对（应为列表）")
    for item in raw:
        if isinstance(item, str):
            item = {"file": item}
        if not isinstance(item, dict):
            continue
        f = str(item.get("file") or item.get("fileName") or "").replace("\\", "/").strip()
        if f:
            out.append({"file": f})
    return out


def _clean_one(raw):
    """单张素材（首帧/尾帧）：{"file": ...} 或字符串；没填返回 None。"""
    items = _clean_items([raw] if raw else [], "单张素材")
    return items[0] if items else None


MAX_GUIDE_POINTS = 30  # 视频编辑最多 30 个引导点（它们都装在同一个「引导」输出口里）


def parse_timeline(text: str) -> dict:
    """解析并规整 timeline_data。"""
    if isinstance(text, dict):
        data = text
    else:
        s = (text or "").strip()
        if not s:
            raise TimelineError("时间线是空的：请先在节点里添加至少一段。")
        try:
            data = json.loads(s)
        except json.JSONDecodeError as exc:
            raise TimelineError(f"时间线数据不是有效的 JSON：{exc}")
    if not isinstance(data, dict):
        raise TimelineError("时间线数据格式不对（应为对象）。")

    common_raw = data.get("common") or {}
    if not isinstance(common_raw, dict):
        raise TimelineError("公共区域格式不对。")
    common = {"prompt": str(common_raw.get("prompt") or "")}
    for _k, (key, _tag, _mx, _cn) in KINDS.items():
        common[key] = _clean_items(common_raw.get(key), f"公共区域的{_cn}")

    segs_raw = data.get("segments")
    if not isinstance(segs_raw, list) or not segs_raw:
        raise TimelineError("没有任何分段：请至少添加一段。")
    segments = []
    for i, sr in enumerate(segs_raw):
        if not isinstance(sr, dict):
            raise TimelineError(f"第 {i + 1} 段格式不对。")
        raw_fr = sr.get("frames")
        try:
            fr_val = int(round(float(raw_fr))) if raw_fr is not None and str(raw_fr).strip() != "" else 124
        except (TypeError, ValueError):
            fr_val = 124
        seg = {
            "prompt": str(sr.get("prompt") or ""),
            "frames": max(5, min(360, fr_val)),
            "first": _clean_one(sr.get("first")),
            "last": _clean_one(sr.get("last")),
            "guides": _clean_items(sr.get("guides"), f"第 {i + 1} 段的引导图片"),
        }
        for _k, (key, _tag, _mx, _cn) in KINDS.items():
            seg[key] = _clean_items(sr.get(key), f"第 {i + 1} 段的{_cn}")
        segments.append(seg)
    if len(segments) > SEG_PROMPT_MAX:
        raise TimelineError(f"最多 {SEG_PROMPT_MAX} 段（现在 {len(segments)} 段）。")
    out = {"common": common, "segments": segments}
    video = data.get("video") if isinstance(data.get("video"), dict) else {}
    out["video"] = {"file": str(video.get("file") or "").replace("\\", "/").strip(),
                    "start": max(0.0, float(video.get("start") or 0.0)), "end": max(0.0, float(video.get("end") or 0.0))}
    try:
        out["cuts"] = [float(x) for x in (data.get("cuts") or [])]
    except (TypeError, ValueError):
        raise TimelineError("分割点必须是数字（秒）。")
    out["ve"] = data.get("ve") if isinstance(data.get("ve"), dict) else {}
    # 视频编辑的引导点：[{file, f}]，f = 在整条视频里的帧号（24 fps，从 0 数）；一个点一张图占一帧。
    # 兼容上一版的 gtracks（每条轨道一个点）。
    raw = data.get("gpoints") if isinstance(data.get("gpoints"), list) else (data.get("gtracks") if isinstance(data.get("gtracks"), list) else [])
    gps = []
    for g in raw[:MAX_GUIDE_POINTS]:
        g = g if isinstance(g, dict) else {}
        try:
            f = max(0, int(g.get("f")))
        except (TypeError, ValueError):
            f = 0
        gps.append({"file": str(g.get("file") or "").replace("\\", "/").strip(), "f": f})
    out["gpoints"] = gps
    out["tl_v2"] = bool(data.get("tl_v2"))
    # 若前端时间轴已标记 tl_v2 且带有轨道数据，确保 segments 各段素材与轨道一致
    if out["tl_v2"]:
        n_segs = len(segments)
        for tr_key, seg_key in (("vtracks", "images"), ("vidtracks", "videos"), ("audtracks", "audios")):
            trs = data.get(tr_key)
            if isinstance(trs, list):
                common[seg_key] = []
                for idx_s in range(n_segs):
                    items_s = []
                    for tr in trs:
                        if not isinstance(tr, list):
                            continue
                        for clip in tr:
                            if not isinstance(clip, dict):
                                continue
                            cf = str(clip.get("file") or "").replace("\\", "/").strip()
                            try:
                                ca, cb = int(clip.get("a", -1)), int(clip.get("b", -1))
                            except (TypeError, ValueError):
                                continue
                            if cf and ca <= idx_s <= cb:
                                items_s.append({"file": cf})
                    segments[idx_s][seg_key] = items_s
    return out


def _resolve_prompt(text: str, common_counts: dict, seg_counts: dict, seg_no: int, free_av: bool = False) -> str:
    """把 [[c:img:1]] 之类换成官方标签，并校验所有引用都存在。"""
    totals = {k: common_counts[k] + seg_counts[k] for k in KINDS}

    def repl(m: re.Match) -> str:
        scope, kind, n = m.group(1).lower(), m.group(2).lower(), int(m.group(3))
        _key, tag, _mx, cn = KINDS[kind]
        if n < 1:
            raise TimelineError(f"第 {seg_no} 段：引用编号必须从 1 开始：{m.group(0)}")
        if scope == "c":
            if common_counts[kind] == 0 and n <= seg_counts[kind]:
                return f"<{tag} {n}>"
            if n > common_counts[kind]:
                raise TimelineError(
                    f"第 {seg_no} 段：提示词引用了公共区域第 {n} 个{cn}，但公共区域只有 {common_counts[kind]} 个。"
                )
            return f"<{tag} {n}>"
        if n > seg_counts[kind]:
            raise TimelineError(
                f"第 {seg_no} 段：提示词引用了本段第 {n} 个{cn}，但本段只添加了 {seg_counts[kind]} 个。"
            )
        return f"<{tag} {common_counts[kind] + n}>"

    out = _TOKEN_RE.sub(repl, text)

    for m in _LITERAL_RE.finditer(out):
        kind = _TAG_TO_KIND[m.group(1).lower()]
        n = int(m.group(2))
        if free_av and kind in ("vid", "aud"):  # 视频编辑：<Video N>/<Audio N> 由后面的节点负责，这里原样放行
            continue
        if n < 1 or n > totals[kind]:
            _key, tag, _mx, cn = KINDS[kind]
            raise TimelineError(
                f"第 {seg_no} 段：提示词里的 <{tag} {n}> 找不到对应{cn}（本段共有 {totals[kind]} 个）。"
            )
    return out


def resolve_segment(timeline: dict, index: int, mode: str = MODE_REF, common_prompt=None) -> dict:
    """取出第 index 段（0 起）最终要用的提示词与素材文件列表。

    mode：参考生视频（图/视频/音频参考）或 首尾帧视频（只用首帧/尾帧，不用参考素材）。
    common_prompt：不为 None 时，用它替代时间线里的公共提示词（来自节点上的连线）。
    """
    if mode not in MODES:
        raise TimelineError(f"生成模式「{mode}」无效，应为：{'、'.join(MODES)}。")
    segs = timeline["segments"]
    count = len(segs)
    if index < 0 or index >= count:
        raise TimelineError(f"段序号 {index} 超出范围：一共 {count} 段（序号从 0 开始）。")
    common = timeline["common"]
    seg = segs[index]
    seg_no = index + 1

    files: dict[str, list[str]] = {}
    common_counts: dict[str, int] = {}
    seg_counts: dict[str, int] = {}
    for kind, (key, _tag, mx, cn) in KINDS.items():
        if mode == MODE_FL:  # 首尾帧模式不使用参考素材
            common_counts[kind] = seg_counts[kind] = 0
            files[kind] = []
            continue
        common_counts[kind] = len(common[key])
        seg_counts[kind] = len(seg[key])
        files[kind] = [x["file"] for x in common[key]] + [x["file"] for x in seg[key]]
        if len(files[kind]) > mx:
            raise TimelineError(
                f"第 {seg_no} 段：{cn}共 {len(files[kind])} 个（公共 {common_counts[kind]} + 本段 {seg_counts[kind]}），"
                f"超过官方上限 {mx} 个。"
            )

    free_av = mode == MODE_VE
    # 规则：本段有提示词就只用本段（不拼接全局）；本段为空才用全局提示词；两个都空就不带提示词正常生成。
    seg_prompt = _resolve_prompt(seg["prompt"].strip(), common_counts, seg_counts, seg_no, free_av)
    if seg_prompt.strip():
        prompt = seg_prompt
    else:
        raw_common = common["prompt"] if common_prompt is None else str(common_prompt)
        prompt = _resolve_prompt(raw_common.strip(), common_counts, seg_counts, seg_no, free_av)

    guides = [x["file"] for x in seg["guides"]]
    if len(guides) > GUIDE_MAX:
        raise TimelineError(f"第 {seg_no} 段：引导图片 {len(guides)} 张，超过上限 {GUIDE_MAX} 张。")
    default_join = "硬切" if mode == MODE_FL else DEFAULT_JOIN
    return {
        "mode": mode,
        "first": seg["first"]["file"] if (mode == MODE_FL and seg["first"]) else None,
        "last": seg["last"]["file"] if (mode == MODE_FL and seg["last"]) else None,
        "guides": guides,
        "prompt": prompt,
        "files": files,
        "common_counts": common_counts,
        "seg_counts": seg_counts,
        # 第 1 段没有上一段，输出「硬切」（前缀复制节点会原样放行）。
        "join": "硬切" if (index == 0 or mode == MODE_VE) else default_join,
        "index": index,
        "count": count,
        "is_first": index == 0,
        "is_last": index == count - 1,
    }


def make_report(res: dict) -> str:
    lines = [
        f"第 {res['index'] + 1}/{res['count']} 段"
        + ("（第一段）" if res["is_first"] else "")
        + ("（最后一段）" if res["is_last"] else ""),
    ]
    for kind, (_key, tag, mx, cn) in KINDS.items():
        fl = res["files"][kind]
        if fl:
            parts = [f"<{tag} {i + 1}>={f}" for i, f in enumerate(fl)]
            lines.append(f"{cn}（{len(fl)}/{mx}）：" + "；".join(parts))
    lines.append("最终提示词：")
    lines.append(res["prompt"])
    return "\n".join(lines)


# ============================================================ 视频编辑：源视频读取 / 遮罩（numpy + OpenCV，惰性导入）
VE_FPS = 24
VE_VIDEO_EXTS = (".mp4", ".mov", ".mkv", ".webm", ".avi", ".m4v")


def ve_fit_size(src_w, src_h, width, height, long_edge):
    """渲染尺寸（对齐 32）：宽高都给了就用；否则按最长边和源视频比例。"""
    def snap(v):
        return max(32, int(round(v / 32.0)) * 32)
    if width > 0 and height > 0:
        return snap(width), snap(height)
    if src_w <= 0 or src_h <= 0:
        raise TimelineError("读不到源视频的宽高。")
    scale = float(long_edge) / max(src_w, src_h)
    return snap(src_w * scale), snap(src_h * scale)


def ve_probe(path):
    """{fps, width, height, duration}。优先 PyAV，没有就用 OpenCV。"""
    try:
        import av
    except ImportError:
        av = None
    if av is not None:
        with av.open(path) as c:
            s = c.streams.video[0]
            fps = float(s.average_rate) if s.average_rate else float(s.guessed_rate or 0)
            if s.duration is not None and s.time_base:
                dur = float(s.duration * s.time_base)
            elif c.duration:
                dur = c.duration / av.time_base
            else:
                dur = 0.0
            return {"fps": fps, "width": s.codec_context.width, "height": s.codec_context.height, "duration": dur}
    import cv2
    cap = cv2.VideoCapture(path)
    if not cap.isOpened():
        raise TimelineError(f"打不开视频：{path}")
    fps = float(cap.get(cv2.CAP_PROP_FPS) or 0)
    n = float(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    w, h = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH) or 0), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or 0)
    cap.release()
    return {"fps": fps, "width": w, "height": h, "duration": (n / fps) if fps > 0 else 0.0}


def _ve_cover(sw, sh, w, h):
    scale = max(w / float(sw), h / float(sh))
    return max(w, int(round(sw * scale))), max(h, int(round(sh * scale)))


def _ve_center_crop(a, w, h):
    y0, x0 = (a.shape[0] - h) // 2, (a.shape[1] - w) // 2
    return a[y0:y0 + h, x0:x0 + w]


def _ve_decode_pyav(path, t0, count, fps, w, h):
    import av
    import numpy as np
    targets = [t0 + i / float(fps) for i in range(count)]
    out, idx, prev = [], 0, None
    with av.open(path) as c:
        s = c.streams.video[0]
        s.thread_type = "AUTO"
        tb = float(s.time_base)
        origin = float(s.start_time * s.time_base) if s.start_time is not None else 0.0
        dw, dh = _ve_cover(s.codec_context.width, s.codec_context.height, w, h)
        c.seek(int(max(0.0, t0 - 0.5 + origin) / tb), stream=s, backward=True)

        def arr(fr):
            return _ve_center_crop(fr.to_ndarray(width=dw, height=dh, format="rgb24"), w, h)

        for fr in c.decode(s):
            ft = (float(fr.pts * s.time_base) if fr.pts is not None else 0.0) - origin
            while idx < count and ft >= targets[idx] - 1e-6:
                pick = fr
                if prev is not None and abs(prev[0] - targets[idx]) < abs(ft - targets[idx]):
                    pick = prev[1]
                out.append(arr(pick))
                idx += 1
            prev = (ft, fr)
            if idx >= count:
                break
        if idx < count:  # 视频比要求的短：重复最后一帧
            if prev is None:
                raise TimelineError(f"读不到任何画面：{path}（起点 {t0:.3f} 秒）")
            last = arr(prev[1])
            out.extend([last] * (count - idx))
    return np.stack(out, 0)


def _ve_decode_cv2(path, t0, count, fps, w, h):
    import cv2
    import numpy as np
    cap = cv2.VideoCapture(path)
    if not cap.isOpened():
        raise TimelineError(f"打不开视频：{path}")
    nfps = float(cap.get(cv2.CAP_PROP_FPS) or fps)
    sw, sh = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    dw, dh = _ve_cover(sw, sh, w, h)
    wanted = [min(int(round((t0 + i / float(fps)) * nfps)), max(total - 1, 0)) for i in range(count)]
    cap.set(cv2.CAP_PROP_POS_FRAMES, wanted[0])
    cur, cache, last = wanted[0], {}, None
    need, top = set(wanted), max(wanted)
    while cur <= top:
        ok, bgr = cap.read()
        if not ok:
            break
        if cur in need:
            rgb = cv2.cvtColor(cv2.resize(bgr, (dw, dh), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2RGB)
            cache[cur] = last = _ve_center_crop(rgb, w, h)
        cur += 1
    cap.release()
    if last is None:
        raise TimelineError(f"读不到任何画面：{path}（起点 {t0:.3f} 秒）")
    out = []
    for f in wanted:
        last = cache.get(f, last)
        out.append(last)
    return np.stack(out, 0)


def ve_decode_window(path, t0, count, fps, w, h):
    """从 t0 秒起取 count 帧（按 fps 重采样），缩放并居中裁成 w×h，返回 uint8 [count,h,w,3]。"""
    if count < 1:
        raise TimelineError("要读取的帧数必须大于 0。")
    try:
        import av  # noqa: F401
    except ImportError:
        return _ve_decode_cv2(path, t0, count, fps, w, h)
    return _ve_decode_pyav(path, t0, count, fps, w, h)


def ve_shape_mask(gray, shape="边界框", grow=16, threshold=0.5):
    """gray: float [n,h,w] 0..1 → float32 [n,h,w]，1 = 要重绘。边界框：每帧取外接矩形再外扩；轮廓：只取遮罩本身再外扩。没有遮罩的帧全 0。"""
    import numpy as np
    hole = gray > threshold
    n, h, w = hole.shape
    grow = max(0, int(grow))
    if shape == "边界框":
        out = np.zeros((n, h, w), np.float32)
        rows, cols = hole.any(axis=2), hole.any(axis=1)
        for i in range(n):
            if not rows[i].any():
                continue
            top, bottom = int(rows[i].argmax()), h - int(rows[i][::-1].argmax())
            left, right = int(cols[i].argmax()), w - int(cols[i][::-1].argmax())
            out[i, max(0, top - grow):min(h, bottom + grow), max(0, left - grow):min(w, right + grow)] = 1.0
        return out
    if grow <= 0:
        return hole.astype(np.float32)
    import cv2
    k = np.ones((2 * grow + 1, 2 * grow + 1), np.uint8)
    return np.stack([cv2.dilate(f.astype(np.uint8), k) > 0 for f in hole], 0).astype(np.float32)


def fit_edge_size(src_w, src_h, edge):
    """参考视频/源视频输出尺寸：edge<=0 原样；否则长边=edge（可放大可缩小），等比，宽高取偶数。前后端同一规则。"""
    src_w, src_h = int(src_w), int(src_h)
    if int(edge or 0) <= 0:
        scale = 1.0
    else:
        scale = float(int(edge)) / float(max(src_w, src_h))
    ev = lambda v: max(2, int(math.floor(v / 2.0 + 0.5)) * 2)  # 四舍五入（0.5 进位），和前端 Math.round 一致
    return ev(src_w * scale), ev(src_h * scale)


def ve_size_mp(src_w, src_h, mp):
    """按百万像素算生成尺寸：保持源视频比例，总像素约 mp×1,000,000，宽高各对齐到 32 的倍数。"""
    if src_w <= 0 or src_h <= 0:
        raise TimelineError("读不到源视频的宽高。")
    scale = (float(mp) * 1e6 / (src_w * src_h)) ** 0.5

    def snap(v):
        return max(32, int(round(v / 32.0)) * 32)
    return snap(src_w * scale), snap(src_h * scale)


def ve_audio_window(path, t0, seconds, sr=44100):
    """取源视频 [t0, t0+seconds) 的音频：float32 立体声 [2, T]；不够长或没有音轨就补静音。
    返回 (numpy 数组, 采样率, 说明)。"""
    import subprocess
    import numpy as np
    from shutil import which
    try:
        from imageio_ffmpeg import get_ffmpeg_exe
        ff = get_ffmpeg_exe()
    except Exception:
        ff = which("ffmpeg")
    need = max(1, int(round(seconds * sr)))
    if not ff:
        return np.zeros((2, need), np.float32), sr, "找不到 ffmpeg，音频用静音"
    cmd = [ff, "-v", "error", "-nostdin", "-ss", f"{max(0.0, t0):.4f}", "-t", f"{seconds:.4f}", "-i", path,
           "-vn", "-ac", "2", "-ar", str(sr), "-f", "f32le", "-"]
    try:
        raw = subprocess.run(cmd, capture_output=True, check=True).stdout
    except Exception:
        raw = b""
    n = len(raw) // 8
    if n <= 0:
        return np.zeros((2, need), np.float32), sr, "源视频没有音轨，音频用静音"
    a = np.frombuffer(raw[: n * 8], dtype=np.float32).reshape(-1, 2).T.copy()
    note = "ok"
    if a.shape[1] < need:
        note = f"音频比画面短 {(need - a.shape[1]) / sr:.2f} 秒，已补静音"
        a = np.concatenate([a, np.zeros((2, need - a.shape[1]), np.float32)], axis=1)
    return a[:, :need], sr, note


# ============================================================ ComfyUI 节点
import asyncio
import copy
import json
import threading
import time
import urllib.error
import urllib.request


log = logging.getLogger("H3MultiSegment")

try:
    from _h3_task_common import (
        _hl, _js, _lg, _os, _re, _th, _tm,
        H3T_LOG_KEEP, H3T_STALE_DAYS, H3T_MS_TYPE,
        H3T_VE_MODE, H3T_VE_FPS, H3T_VE_HEADS, H3T_VE_MIN, H3T_VE_MAX,
        h3t_root, h3t_dir, h3t_clean_id, h3t_log_path, h3t_log,
        h3t_anchors, h3t_shape, h3t_brief, h3t_logged, h3t_prune_logs,
        h3t_rel, h3t_abs, h3t_rm, h3t_rmdir_if_empty,
        h3t_reg_path, h3t_reg_load, h3t_reg_update, h3t_reg_delete,
        h3t_latest_complete_task, h3t_seam_path, h3t_cleanup_task, h3t_purge_stale,
        h3t_seg_fp, h3t_upstream, h3t_ms_pick, h3t_linked_fp, h3t_context,
        h3t_prefix_nodes, h3t_prefix_join, h3t_overlap, h3t_next_number,
        h3t_ve_settings, h3t_ve_apply, h3t_ve_joins, h3t_ve_plan,
    )
except ImportError:
    from ._h3_task_common import (
        _hl, _js, _lg, _os, _re, _th, _tm,
        H3T_LOG_KEEP, H3T_STALE_DAYS, H3T_MS_TYPE,
        H3T_VE_MODE, H3T_VE_FPS, H3T_VE_HEADS, H3T_VE_MIN, H3T_VE_MAX,
        h3t_root, h3t_dir, h3t_clean_id, h3t_log_path, h3t_log,
        h3t_anchors, h3t_shape, h3t_brief, h3t_logged, h3t_prune_logs,
        h3t_rel, h3t_abs, h3t_rm, h3t_rmdir_if_empty,
        h3t_reg_path, h3t_reg_load, h3t_reg_update, h3t_reg_delete,
        h3t_latest_complete_task, h3t_seam_path, h3t_cleanup_task, h3t_purge_stale,
        h3t_seg_fp, h3t_upstream, h3t_ms_pick, h3t_linked_fp, h3t_context,
        h3t_prefix_nodes, h3t_prefix_join, h3t_overlap, h3t_next_number,
        h3t_ve_settings, h3t_ve_apply, h3t_ve_joins, h3t_ve_plan,
    )


SYNTH_DEFAULT_FRAMES = 124  # 默认单段 124 帧（17*7+5，约 5.17 秒）
SYNTH_MAX_SAMPLED = 345     # 360 帧上限内最大的 17k+5（17*20+5 = 345 帧，14.375 秒）


def snap_sampled_frames(raw_frames, head_frames=0):
    """吸附采样帧数到 H3 合法的 17k+5 网格：硬切段最小 5 帧，续接段最小 head+17 帧，最大 345 帧。"""
    h = max(0, int(head_frames or 0))
    lo = 5 if h <= 0 else (h + 17)
    hi = SYNTH_MAX_SAMPLED
    try:
        val = int(round(float(raw_frames)))
    except (TypeError, ValueError):
        val = SYNTH_DEFAULT_FRAMES
    val = max(lo, min(hi, val))
    k = max(0, int((val - 5) / 17.0 + 0.5))
    snapped = 17 * k + 5
    return max(lo, min(hi, snapped))


def synth_effective_join_head(tl, prompt=None, ms_id=None):
    """参考生视频 / 首尾帧视频的有效衔接方式与重叠帧数：读取下游「H3 潜空间前缀复制」，无该节点或选了图片引导时按硬切处理。"""
    ve = tl.get("ve") if isinstance(tl, dict) and isinstance(tl.get("ve"), dict) else {}
    pj = h3t_prefix_join(prompt, ms_id) if isinstance(prompt, dict) else ve.get("join")
    join = pj if pj in ("复制", "引导") else "硬切"
    raw_head = h3t_overlap(prompt, ve.get("head", 22), ms_id) if isinstance(prompt, dict) else ve.get("head", 22)
    try:
        h_val = int(raw_head)
    except (TypeError, ValueError):
        h_val = 22
    head = min(H3T_VE_HEADS, key=lambda x: (abs(x - h_val), -x))
    return join, head


def synth_plan(tl, prompt=None, ms_id=None):
    """无源视频模式（参考生视频 / 首尾帧视频）的时间轴分段规划。返回 (plan, warns, total_story_frames)。"""
    segs = (tl.get("segments") or []) if isinstance(tl, dict) else []
    join, head = synth_effective_join_head(tl, prompt, ms_id)
    plan, warns, pos = [], [], 0
    for i, seg in enumerate(segs):
        hard = (i == 0) or (join == "硬切")
        j_cur = "硬切" if hard else join
        h = 0 if hard else head
        raw_f = seg.get("frames") if isinstance(seg, dict) else SYNTH_DEFAULT_FRAMES
        sampled = snap_sampled_frames(raw_f if raw_f else SYNTH_DEFAULT_FRAMES, h)
        delivered = sampled - h
        if sampled < H3T_VE_MIN:
            warns.append(
                f"第 {i + 1} 段采样 {sampled} 帧（约 {sampled / H3T_VE_FPS:.1f} 秒），低于模型训练范围 {H3T_VE_MIN} 帧（4 秒），效果可能变差。"
            )
        plan.append({
            "index": i,
            "head": h,
            "delivered": delivered,
            "sampled": sampled,
            "story_start": pos,
            "story_end": pos + delivered,
            "join": j_cur,
            "tail_cut": 0,
        })
        pos += delivered
    return plan, warns, pos


def apply_linked_prompts(tl, kw):
    """「第 N 段提示词」口接了线的，用连进来的文字替换第 N 段的提示词；没接线的段用界面里写的。"""
    if not isinstance(kw, dict) or not isinstance(tl, dict):
        return tl
    for i, seg in enumerate(tl.get("segments", [])):
        key = seg_input_name(i + 1)
        if kw.get(key) is not None:
            seg["prompt"] = str(kw[key])
    return tl


CATEGORY = "自定义/H3视频"
W_DATA = "时间线数据"
W_MODE = "生成模式"
W_COMMON = "公共提示词"  # 旧名：已不再作为输入口（保留常量只为兼容）
W_GIN = "全局提示词"  # 视频编辑：接进来的文字替换界面里的全局提示词
SEG_PROMPT_MAX = 20  # 「第 N 段提示词」输入口的上限（每段一个口）
def seg_input_name(i):
    return f"第{i}段提示词"
W_SEG = "输出第几段"
W_EDGE = "参考视频最大边长"
W_TASK = "任务编号"
W_TOEND = "到最后一段"
W_JOIN = "段间衔接"
W_HEAD = "重叠帧数"
W_FPS = "参考视频帧率"

_AUDIO_SR = 48000
_REF_VIDEO_FPS = 24.0
_REF_VIDEO_MAX_SECONDS = 15.0  # 官方：每个参考视频 2~15 秒
_REF_VIDEO_MIN_FRAMES = 5      # 官方：至少 5 帧

# 输出口的固定顺序（前端只能从末尾删口，所以按「序号」交错排：每一组 参考图N 参考视频N 视频音轨N 参考音频N 引导图片N）。
# 首尾帧模式下，第 3、4 个口（参考图1、参考视频1 的位置，同为 IMAGE）由前端改名为「首帧」「尾帧」。
# 前端 JS 里有同一份表，两边必须一致。
OUTPUT_LAYOUT: list[tuple[str, str, str, int]] = [  # (名字, 类型, 种类, 序号)
    ("提示词", "STRING", "prompt", 0),
]
for _r in (1, 2, 3):
    OUTPUT_LAYOUT += [
        (f"参考图{_r}", "IMAGE", "img", _r),
        (f"参考视频{_r}", "IMAGE", "vid", _r),
        (f"参考视频音轨{_r}", "AUDIO", "vaud", _r),  # 对应官方 ref_video_audio_N：参考视频自带的声音
        (f"参考音频{_r}", "AUDIO", "aud", _r),
        (f"引导图片{_r}", "IMAGE", "guide", _r),
    ]
for _r in (4, 5, 6):
    OUTPUT_LAYOUT += [(f"参考图{_r}", "IMAGE", "img", _r), (f"引导图片{_r}", "IMAGE", "guide", _r)]
for _r in (7, 8, 9):
    OUTPUT_LAYOUT.append((f"参考图{_r}", "IMAGE", "img", _r))
# 三个模式共用这些输出口，位置的含义各不相同（见下面的 LAYOUT_*），所以所有口的类型都声明为任意类型 "*"。
# 其它模式下前端会把它们改名，连线时 ComfyUI 不再按类型拦截，接错口请自己留意名字。
OUTPUT_LAYOUT = [(o[0], "*", o[2], o[3]) for o in OUTPUT_LAYOUT]

# 清爽动态版输出口排布：(名字, 种类, 序号)，前后端严格同名同序，「引导」永远在最后一个口。
def ref_max_counts(tl):
    common = (tl.get("common") or {}) if isinstance(tl, dict) else {}
    segs = (tl.get("segments") or []) if isinstance(tl, dict) else []
    c_img = len(common.get("images") or [])
    c_vid = len(common.get("videos") or [])
    c_aud = len(common.get("audios") or [])
    n_img = min(9, max([c_img + len(s.get("images") or []) for s in segs] or [0]))
    n_vid = min(3, max([c_vid + len(s.get("videos") or []) for s in segs] or [0]))
    n_aud = min(3, max([c_aud + len(s.get("audios") or []) for s in segs] or [0]))
    return n_img, n_vid, n_aud


def ref_layout(n_img=0, n_vid=0, n_aud=0):
    """参考生视频输出口：提示词 / 长度 / 参考图1…N / (参考视频r + 参考视频音轨r)… / 参考音频1…K / 引导。"""
    out = [("提示词", "prompt", 0), ("长度", "len", 0)]
    for r in range(1, min(9, int(n_img)) + 1):
        out.append((f"参考图{r}", "img", r))
    for r in range(1, min(3, int(n_vid)) + 1):
        out.append((f"参考视频{r}", "vid", r))
        out.append((f"参考视频音轨{r}", "vaud", r))
    for r in range(1, min(3, int(n_aud)) + 1):
        out.append((f"参考音频{r}", "aud", r))
    return out + [("引导", "guide", 0)]


def fl_layout():
    """首尾帧视频输出口：首帧 / 尾帧 / 提示词 / 长度 / 引导。"""
    return [
        ("首帧", "first", 0),
        ("尾帧", "last", 0),
        ("提示词", "prompt", 0),
        ("长度", "len", 0),
        ("引导", "guide", 0),
    ]


LAYOUT_REF = ref_layout(0, 0, 0)
LAYOUT_FL = fl_layout()


def ve_layout(n_ref):
    """视频编辑的输出口：缩放视频 / 原视频 / 音频 / 提示词 / 长度 / 参考图1…N / 引导。
    参考图只显示用到的张数（N = 各段里最多的张数），「引导」永远是最后一个口；N 变化时界面会把「引导」口上的线一起搬过去。"""
    out = [("缩放视频", "video", 0), ("原视频", "orig", 0), ("音频", "audio", 0), ("提示词", "prompt", 0), ("长度", "len", 0)]
    out += [(f"参考图{r}", "img", r) for r in range(1, int(n_ref) + 1)]
    return out + [("引导", "guide", 0)]


LAYOUT_VE = ve_layout(0)


def _pack(layout, singles, pools):
    out = []
    for _name, kind, n in layout:
        if kind in singles:
            out.append(singles[kind])
        else:
            pool = pools.get(kind, [])
            out.append(pool[n - 1] if 0 < n <= len(pool) else None)
    return tuple(out + [None] * (len(OUTPUT_LAYOUT) - len(out)))


# --------------------------------------------------------------------------- 文件读取
_MEDIA_ANNO_RE = re.compile(r"^(.*?)\s+\[(input|output)\]$", re.IGNORECASE)


def _split_media_ref(rel: str) -> tuple[str, str]:
    """拆分素材引用后缀（如 'foo.png [output]' -> ('foo.png', 'output')；无后缀默认 'input'）。"""
    s = str(rel or "").replace("\\", "/").strip()
    src_type = "input"
    m = _MEDIA_ANNO_RE.match(s)
    if m:
        s = m.group(1).strip()
        src_type = m.group(2).lower()
    return s.lstrip("/"), src_type


def _input_path(rel: str) -> str:
    import folder_paths

    clean_rel, src_type = _split_media_ref(rel)
    if not clean_rel:
        raise TimelineError(f"素材路径无效：{rel}")
    base_dir = folder_paths.get_output_directory() if src_type == "output" else folder_paths.get_input_directory()
    base = os.path.realpath(base_dir)
    full = os.path.realpath(os.path.join(base, clean_rel.replace("/", os.sep)))
    if full != base and not full.startswith(base + os.sep):
        raise TimelineError(f"素材路径不在 {src_type} 目录内，已拒绝：{rel}")
    if not os.path.isfile(full):
        raise TimelineError(f"找不到素材文件：{rel}（应在 ComfyUI 的 {src_type} 目录里）")
    return full


def _ffmpeg_bin():
    try:
        from imageio_ffmpeg import get_ffmpeg_exe

        return get_ffmpeg_exe()
    except Exception:
        return shutil.which("ffmpeg")


def _load_image(path: str):
    import numpy as np
    import torch
    from PIL import Image, ImageOps

    img = ImageOps.exif_transpose(Image.open(path)).convert("RGB")
    arr = np.asarray(img, dtype=np.float32) / 255.0
    return torch.from_numpy(arr).unsqueeze(0)  # [1, H, W, 3]


def _load_audio(path: str, *, max_seconds: float | None = None):
    """用 ffmpeg 解成立体声 float32 PCM，返回 ComfyUI AUDIO 字典；没有音轨返回 None。"""
    import numpy as np
    import torch

    ffmpeg = _ffmpeg_bin()
    if not ffmpeg:
        raise TimelineError("找不到 ffmpeg，无法读取音频。")
    args = [ffmpeg, "-v", "error", "-nostdin", "-i", path, "-vn", "-ac", "2", "-ar", str(_AUDIO_SR)]
    if max_seconds:
        args += ["-t", str(max_seconds)]
    args += ["-f", "f32le", "-"]
    try:
        res = subprocess.run(args, capture_output=True, check=True)
    except subprocess.CalledProcessError:
        return None
    n = len(res.stdout) // 4
    n -= n % 2
    if n < 2:
        return None
    pcm = np.frombuffer(res.stdout[: n * 4], dtype=np.float32).reshape(-1, 2).T.copy()  # [2, T]
    return {"waveform": torch.from_numpy(pcm).unsqueeze(0), "sample_rate": _AUDIO_SR}


def _load_video(path: str, long_edge: int, fps: float = 0.0):
    """读参考视频：按 fps 重采样（0 = 24），最长 15 秒（最多 360 帧），长边=long_edge（0=原样）。返回 [N,H,W,3] float32。"""
    try:
        import cv2
    except ImportError:
        raise TimelineError("缺少 opencv（cv2），无法读取参考视频。")
    import numpy as np
    import torch

    cap = cv2.VideoCapture(path)
    if not cap.isOpened():
        raise TimelineError(f"无法打开参考视频：{os.path.basename(path)}")
    try:
        native_fps = float(cap.get(cv2.CAP_PROP_FPS) or 0.0) or _REF_VIDEO_FPS
        native_n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
        w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH) or 0)
        h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or 0)
        if native_n <= 0 or w <= 0 or h <= 0:
            raise TimelineError(f"参考视频信息读取失败：{os.path.basename(path)}")
        rate = float(fps) if fps and float(fps) > 0 else _REF_VIDEO_FPS
        duration = min(native_n / native_fps, _REF_VIDEO_MAX_SECONDS)
        want = max(1, min(int(duration * rate + 1e-6), int(_REF_VIDEO_MAX_SECONDS * _REF_VIDEO_FPS)))
        out_w, out_h = fit_edge_size(w, h, long_edge)
        frames = []
        last_native = -1
        last_rgb = None
        for i in range(want):
            native = min(native_n - 1, int(round(i * native_fps / rate)))
            if native != last_native:
                if native != last_native + 1:
                    cap.set(cv2.CAP_PROP_POS_FRAMES, native)
                ok, bgr = cap.read()
                if not ok:
                    break
                if (out_w, out_h) != (w, h):
                    bgr = cv2.resize(bgr, (out_w, out_h), interpolation=cv2.INTER_AREA)
                last_rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
                last_native = native
            frames.append(last_rgb)
    finally:
        cap.release()
    if len(frames) < _REF_VIDEO_MIN_FRAMES:
        raise TimelineError(
            f"参考视频太短：{os.path.basename(path)} 只读到 {len(frames)} 帧（官方要求至少 {_REF_VIDEO_MIN_FRAMES} 帧、2~15 秒）。"
        )
    arr = np.stack(frames, axis=0).astype(np.float32) / 255.0
    return torch.from_numpy(arr)


def pack_ref(prompt, length, images, videos, video_audios, audios, guide, n_img, n_vid, n_aud):
    """按参考生视频动态布局打包输出。"""
    singles = {"prompt": prompt, "len": int(length), "guide": guide}
    pools = {"img": list(images), "vid": list(videos), "vaud": list(video_audios), "aud": list(audios)}
    return _pack(ref_layout(n_img, n_vid, n_aud), singles, pools)


def pack_fl(prompt, length, first, last, guide):
    """按首尾帧视频清爽布局打包输出。"""
    singles = {"first": first, "last": last, "prompt": prompt, "len": int(length), "guide": guide}
    return _pack(fl_layout(), singles, {})


def pack_outputs(prompt, images, videos, video_audios, audios, guides=(), first=None, last=None, frame_mode=False, length=124):
    """兼容旧调用签名。"""
    g_dict = guides if isinstance(guides, dict) and "items" in guides else {"items": list(guides or [])}
    if frame_mode:
        return pack_fl(prompt, length, first, last, g_dict)
    return pack_ref(prompt, length, images, videos, video_audios, audios, g_dict, len(images), len(videos), len(audios))


VE_NAMES = [n for n, _k, _i in ve_layout(0)]


def pack_ve(prompt, video, orig, audio, length, images, guide, n_ref):
    """guide = {"items": [{"image", "frame", "file"}, …]}：落在这一段里的所有引导点（段内帧号从 0 数）。"""
    singles = {"prompt": prompt, "video": video, "orig": orig, "audio": audio, "len": length, "guide": guide}
    return _pack(ve_layout(n_ref), singles, {"img": list(images)})


def _vlog(task, msg, level=logging.INFO):
    """视频编辑的日志：同时写到 ComfyUI 控制台和任务日志（界面「查看日志」里能看到）。"""
    log.log(level, "[H3 视频编辑] %s", msg)
    if task:
        h3t_log(task, msg, level)


# --------------------------------------------------------------------------- 节点
class H3MultiSegmentInput:
    """H3 多段输入：多段提示词 + 公共/本段参考素材（图/视频/音频）或 首帧/尾帧，按段输出。"""

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                W_DATA: ("STRING", {"multiline": True, "default": "", "tooltip": "由节点上的编辑器自动写入，不用手动改。"}),
                W_MODE: ([MODE_REF, MODE_FL, MODE_VE], {
                    "default": MODE_REF,
                    "tooltip": "参考生视频：输出参考图/视频/音频，接 MiniMaxH3ReferenceToVideo。\n首尾帧视频：只输出首帧和尾帧，接 MiniMaxH3ImageToVideo。\n视频编辑：上传源视频，在时间轴上分段、给每段配参考图（换人）。",
                }),
                W_SEG: ("INT", {
                    "default": 0, "min": 0, "max": 9999,
                    "tooltip": "0 = 点一次运行，自动从第 1 段依次跑到最后一段；填 N = 只跑第 N 段。",
                }),
                W_EDGE: ("INT", {
                    "default": 0, "min": 0, "max": 4096, "step": 16,
                    "tooltip": "0 = 原样输出。填数值 = 视频长边正好是这个像素（等比，宽高取偶数，可放大可缩小）。越大越占内存。参考生视频：只影响参考视频；视频编辑：影响源视频片段；首尾帧模式不起作用。",
                }),
            },
            "optional": {
                W_GIN: ("STRING", {
                    "forceInput": True,
                    "tooltip": "全局提示词：参考生视频 / 首尾帧 / 视频编辑都生效。可接其他提示词节点；连接后，全局框里写的内容不再使用，改用连进来的文字。",
                }),
                **{seg_input_name(i): ("STRING", {
                    "forceInput": True,
                    "tooltip": f"第 {i} 段的提示词。接了线就用连进来的文字（空的话这一段用全局提示词）；没接线就用界面里第 {i} 段写的内容。",
                }) for i in range(1, SEG_PROMPT_MAX + 1)},
                W_TASK: ("STRING", {
                    "default": "",
                    "tooltip": "由界面在「输出第几段=0」跑全部段时自动填写（时间戳），不用管。保存/读取/合并节点靠它找到同一个任务的文件；手动单段运行时保持为空。",
                }),
                W_TOEND: ("BOOLEAN", {
                    "default": False,
                    "tooltip": "打开：从「输出第几段」填的那一段开始，一直跑到最后一段（前面的段必须已在同一个任务里跑完）。\n关闭：只跑「输出第几段」那一段。\n「输出第几段」为 0 时，总是从第 1 段跑到最后，这个开关不起作用。",
                }),
                W_JOIN: (["硬切", "复制", "引导", "图片引导"], {
                    "default": "复制",
                    "tooltip": "已不使用（保留只为兼容旧工作流）。衔接方式请在「H3 潜空间前缀复制」节点上选。",
                }),
                W_HEAD: ("INT", {
                    "default": 22, "min": 5, "max": 56, "step": 1,
                    "tooltip": "已不使用（保留只为兼容旧工作流）。重叠帧数请在「H3 潜空间前缀复制」节点里设。",
                }),
                W_FPS: ("FLOAT", {
                    "default": 0, "min": 0, "max": 240, "step": 1, "round": 0.001,
                    "tooltip": "参考生视频模式读参考视频时的采样帧率。0 = 24（H3 的标准帧率，动作快慢和原视频一致）。\n填别的数：每秒从原视频里取这么多帧，H3 仍按 24 帧播放，所以动作快慢会变（比如 12 = 快 2 倍，48 = 慢一半）；总帧数最多 360。\n视频编辑模式不用这个设置（源视频固定按 24 帧读取，保证和时间线对得上）。",
                }),
            },
            "hidden": {"prompt": "PROMPT", "extra_pnginfo": "EXTRA_PNGINFO", "unique_id": "UNIQUE_ID"},
        }

    RETURN_TYPES = tuple(t for _n, t, _k, _i in OUTPUT_LAYOUT)
    RETURN_NAMES = tuple(n for n, _t, _k, _i in OUTPUT_LAYOUT)
    FUNCTION = "run"
    CATEGORY = CATEGORY
    DESCRIPTION = (
        "全模式时间轴多段输入：参考生视频、首尾帧视频、视频编辑均支持时间轴分段与帧级引导点。\n"
        "· 参考生视频：输出「提示词」「长度」及按需显示的参考图/参考视频/视频音轨/参考音频，末尾「引导」口接「H3 批量添加引导」；\n"
        "· 首尾帧视频：输出「首帧」「尾帧」「提示词」「长度」「引导」；\n"
        "· 视频编辑：输出「缩放视频」「原视频」「音频」「提示词」「长度」、参考图1..N 及末尾「引导」。"
    )

    @classmethod
    def IS_CHANGED(cls, **kw):
        data, seg, edge = kw.get(W_DATA, ""), kw.get(W_SEG, 1), kw.get(W_EDGE, 0)
        mode = kw.get(W_MODE, MODE_REF)
        h = hashlib.sha1()
        h.update(str(data).encode("utf-8", "ignore"))
        h.update(json.dumps([kw.get(seg_input_name(i)) for i in range(1, SEG_PROMPT_MAX + 1)], ensure_ascii=False).encode("utf-8", "ignore"))
        h.update(f"|{seg}|{edge}|{mode}|{kw.get(W_GIN)}|{kw.get(W_TASK, '')}|{kw.get(W_TOEND, False)}|{kw.get(W_JOIN, '')}|{kw.get(W_HEAD, '')}|{kw.get(W_FPS, 0)}".encode("utf-8", "ignore"))
        try:
            if mode == MODE_VE:
                tl0 = parse_timeline(data)
                names = [(tl0.get("video") or {}).get("file")] + [x["file"] for sg in tl0["segments"] for x in sg["images"]] + [g["file"] for g in tl0.get("gpoints", []) if g["file"]]
                for rel in names:
                    if rel:
                        try:
                            h.update(f"|{rel}:{os.path.getmtime(_input_path(rel))}".encode())
                        except Exception:
                            h.update(f"|{rel}:missing".encode())
                return h.hexdigest()
            tl0 = apply_linked_prompts(parse_timeline(data), kw)
            res = resolve_segment(tl0, int(seg) - 1, mode, kw.get(W_GIN))
            names = [f for fl in res["files"].values() for f in fl] + list(res["guides"])
            names += [g["file"] for g in tl0.get("gpoints", []) if g.get("file")]
            names += [f for f in (res["first"], res["last"]) if f]
            for rel in names:
                try:
                    h.update(f"|{rel}:{os.path.getmtime(_input_path(rel))}".encode())
                except Exception:
                    h.update(f"|{rel}:missing".encode())
        except Exception:
            pass
        return h.hexdigest()

    def _auto_run_all(self, kw):
        """「输出第几段=0」却没有被界面接管（前端脚本没生效）：由后端自己把各段依次排进队列，然后安静地结束当前这次运行。"""
        prompt, uid = kw.get("prompt"), str(kw.get("unique_id", ""))
        if not isinstance(prompt, dict):
            raise ValueError("[H3 多段输入] 「输出第几段」为 0，但拿不到完整的提交内容，请填具体的段号。")
        nodes, total, start = [], 0, 1
        for nid, node in prompt.items():
            inp0 = (node.get("inputs") or {}) if isinstance(node, dict) else {}
            if isinstance(node, dict) and node.get("class_type") == H3T_MS_TYPE and (
                    int(inp0.get(W_SEG, 1) or 0) == 0
                    or (bool(inp0.get(W_TOEND)) and int(inp0.get(W_SEG, 1) or 0) >= 1 and not h3t_clean_id(inp0.get(W_TASK)))):
                if int(inp0.get(W_SEG, 1) or 0) > 1:
                    start = int(inp0.get(W_SEG))
                try:
                    cnt = len(parse_timeline(node["inputs"].get(W_DATA, ""))["segments"])
                except Exception as exc:
                    raise ValueError(f"节点 #{nid} 的时间线读不出来：{exc}") from None
                nodes.append({"id": nid, "count": cnt})
                total = max(total, cnt)
        if not nodes:
            raise ValueError("找不到需要跑全部段的节点。")
        if start > 1:
            # 从第 N 段继续：沿用最近一个已经跑完前 N-1 段的任务（登记表里有这些段保存的潜空间）
            task = self._find_task_to_continue(start)
            if not task:
                raise ValueError("[H3 多段输入] 要从第 %d 段继续，但找不到已经跑完前 %d 段的任务（登记表里没有）。"
                                 "请把「输出第几段」设为 0，从头跑。" % (start, start - 1))
            log.info("[H3 多段输入] 从第 %d 段继续，沿用任务 %s，由后端依次提交第 %d~%d 段。", start, task, start, total)
        else:
            task = time.strftime("%Y%m%d_%H%M%S")
            log.info("[H3 多段输入] 由后端依次提交 %d 段，任务编号 %s。", total, task)
        h3t_log(task, f"由后端依次提交第 {start}~{total} 段。")
        from server import PromptServer
        inst = PromptServer.instance
        bases = [f"http://127.0.0.1:{getattr(inst, 'port', 8188)}"]
        wf_obj = (kw.get("extra_pnginfo") or {}).get("workflow")
        data = {"output": prompt, "nodes": nodes, "task": task, "start": start, "total": total, "client_id": getattr(inst, "client_id", None),
                "workflow": wf_obj, "workflow_id": wf_obj.get("id") if isinstance(wf_obj, dict) else None}
        res = _submit_all(bases, data)
        if not res.get("ok"):
            raise ValueError("后端自动提交各段失败：" + str(res.get("error")))
        try:
            import comfy.model_management as mm
        except Exception:
            raise ValueError(f"已自动提交 {total} 段到队列（任务 {task}）；这一次「0」的运行本身无需执行，可以忽略这条提示。") from None
        raise mm.InterruptProcessingException()  # 安静结束这一次运行，真正的各段已经在队列里

    @staticmethod
    def _find_task_to_continue(start):
        """最近一个登记表里已有第 1..start-1 段的任务；没有返回空串。"""
        try:
            d = h3t_dir("h3_tasks")
            files = sorted((f for f in _os.listdir(d) if f.endswith(".json")),
                           key=lambda f: _os.path.getmtime(_os.path.join(d, f)), reverse=True)
            for f in files:
                task = f[:-5]
                segs = (h3t_reg_load(task) or {}).get("segments") or {}
                if all(isinstance(segs.get(str(i)), dict) and (segs[str(i)].get("latent") or segs[str(i)].get("video"))
                       for i in range(1, start)):
                    return task
        except Exception:
            pass
        return ""

    @h3t_logged("H3 多段输入", task_of=lambda kw: h3t_clean_id(kw.get(W_TASK)) or (h3t_context(kw.get("prompt"), kw.get("unique_id")) or {}).get("task") or "")
    def run(self, **kw):
        task = h3t_clean_id(kw.get(W_TASK))
        seg0 = int(kw.get(W_SEG) or 0)
        if seg0 == 0 or (bool(kw.get(W_TOEND)) and seg0 >= 1 and not task):
            self._auto_run_all(kw)
        try:
            return self._run(task, **kw)
        except Exception as exc:
            if task:
                h3t_log(task, f"多段输入失败：{exc}", logging.ERROR)
            raise

    def _run(self, task, **kw):
        data, seg, edge = kw[W_DATA], int(kw[W_SEG]), int(kw[W_EDGE])
        try:
            fps_in = float(kw.get(W_FPS, 0) or 0)
        except (TypeError, ValueError):
            fps_in = 0.0
        if fps_in < 0:
            fps_in = 0.0
        mode = kw.get(W_MODE, MODE_REF)
        common = kw.get(W_GIN)
        if mode == MODE_VE:
            return self._run_ve(task, data, seg, common, edge, kw)
        if seg < 1:
            raise ValueError(
                "[H3 多段输入] 「输出第几段」为 0（跑全部段）时，需要由界面按 1、2、3… 依次提交每一段；"
                "当前没有这样提交（可能是用 API 直接提交，或前端脚本没加载）。请改填具体的段号，或用界面上的运行按钮。"
            )
        try:
            tl = apply_linked_prompts(parse_timeline(data), kw)
            n_seg_tot = len(tl["segments"])
            if seg > n_seg_tot:
                raise TimelineError(f"「输出第几段」是 {seg}，但时间轴只有 {n_seg_tot} 段。")
            res = resolve_segment(tl, seg - 1, mode, common)
        except TimelineError as exc:
            raise ValueError(f"[H3 多段输入] {exc}") from None

        if task:
            n_seg = len(tl["segments"]) if isinstance(tl, dict) and "segments" in tl else 0
            h3t_reg_update(task, lambda d: d.setdefault("total", n_seg))
            if seg == 1:
                h3t_purge_stale(keep_task=task)
            h3t_log(task, f"第 {seg}/{n_seg} 段开始（衔接：{(h3t_context(kw.get('prompt'), kw.get('unique_id')) or {}).get('join') or res['join']}）")

        plan, plan_warns, total_frames = synth_plan(tl, kw.get("prompt"), kw.get("unique_id"))
        entry = plan[seg - 1]
        seg_len = int(entry["sampled"])
        if seg == 1:
            for msg in plan_warns:
                log.warning("[H3 多段输入] %s", msg)
                if task:
                    h3t_log(task, msg, logging.WARNING)

        files = res["files"]
        try:
            if tl.get("gpoints"):
                guide_out = self._ve_guides(task, tl, plan, seg, total_frames, tag="[H3 多段输入]")
            elif res["guides"]:
                # 兼容旧存档里每段单独存的引导图片列表
                g_items = []
                h_seg = int(entry["head"])
                safe0 = (h_seg + min(12, max(0, int(entry["delivered"]) - 5))) if h_seg > 0 else 0
                span = max(1, seg_len - safe0)
                cnt_g = len(res["guides"])
                for gi, gf in enumerate(res["guides"]):
                    f_loc = safe0 if cnt_g == 1 else min(seg_len - 1, safe0 + int(round(gi * (span - 1) / float(cnt_g - 1))))
                    g_items.append({"image": _load_image(_input_path(gf)), "frame": f_loc, "file": gf})
                guide_out = {"items": g_items}
            else:
                guide_out = {"items": []}

            if mode == MODE_FL:
                first = _load_image(_input_path(res["first"])) if res["first"] else None
                last = _load_image(_input_path(res["last"])) if res["last"] else None
                log.info("[H3 多段输入] %s｜长度=%d帧，引导=%d个", make_report(res).splitlines()[0], seg_len, len(guide_out["items"]))
                return pack_fl(res["prompt"], seg_len, first, last, guide_out)

            images = [_load_image(_input_path(f)) for f in files["img"]]
            videos, video_audios = [], []
            for f in files["vid"]:
                p = _input_path(f)
                videos.append(_load_video(p, edge, fps_in))
                _sh = tuple(getattr(videos[-1], "shape", ()))
                h3t_log(task, f"参考视频 {f}：最大边长={edge or '0（原样）'}，采样帧率={fps_in or '0（按 24）'} → 输出{_sh[2] if len(_sh) > 2 else '?'}×{_sh[1] if len(_sh) > 1 else '?'}，{_sh[0] if _sh else '?'} 帧")
                video_audios.append(_load_audio(p, max_seconds=_REF_VIDEO_MAX_SECONDS))
            audios = [self._require_audio(f) for f in files["aud"]]
            n_img, n_vid, n_aud = ref_max_counts(tl)
        except TimelineError as exc:
            raise ValueError(f"[H3 多段输入] 第 {seg} 段：{exc}") from None

        log.info("[H3 多段输入] %s｜长度=%d帧，图=%d，视频=%d，音频=%d，引导=%d个",
                 make_report(res).splitlines()[0], seg_len, len(images), len(videos), len(audios), len(guide_out["items"]))
        return pack_ref(res["prompt"], seg_len, images, videos, video_audios, audios, guide_out, n_img, n_vid, n_aud)


    # ------------------------------------------------------------------ 视频编辑模式
    def _run_ve(self, task, data, seg, common, mp, kw=None):
        import time as _t

        t_start = _t.time()
        if seg < 1:
            raise ValueError("「输出第几段」为 0（跑全部段）时，需要由界面按 1、2、3… 依次提交每一段；"
                             "当前没有这样提交（可能是用 API 直接提交，或前端脚本没加载）。请用界面上的运行按钮，或填具体的段号。")
        try:
            tl = h3t_ve_apply(parse_timeline(data), kw, (kw or {}).get("prompt"), (kw or {}).get("unique_id"))
            apply_linked_prompts(tl, kw)
            n_seg = len(tl["segments"])
            if seg > n_seg:
                raise TimelineError(f"「输出第几段」是 {seg}，但时间轴只有 {n_seg} 段。")
            res = resolve_segment(tl, seg - 1, MODE_VE, common)
            _vlog(task, f"━━ 第 {seg}/{n_seg} 段开始 ━━ 任务编号={task or '（无，手动单段运行）'}，参考视频最大边长={mp or '0（原样）'}")
            if task:
                h3t_reg_update(task, lambda d: d.setdefault("total", n_seg))
                if seg == 1:
                    h3t_purge_stale(keep_task=task)
            _vlog(task, f"提示词：{res['prompt'] or '（空）'}")
            images = []
            for f in res["files"]["img"]:
                img = _load_image(_input_path(f))
                images.append(img)
                _vlog(task, f"参考图 {len(images)}：{f}，尺寸 {tuple(getattr(img, 'shape', ()))}")
            if not images:
                _vlog(task, "这一段没有参考图（图片轨没有盖住这一段）", logging.WARNING)
            ve = self._ve_outputs(task, tl, seg, mp)
        except TimelineError as exc:
            raise ValueError(f"第 {seg} 段：{exc}") from None
        _vlog(task, f"第 {seg}/{n_seg} 段输出完成：源视频 {ve['len']} 帧 {ve['w']}×{ve['h']}，"
                    f"参考图 {len(images)} 张，用时 {_t.time() - t_start:.1f} 秒")
        n_ref = min(9, max([len(sg["images"]) for sg in tl["segments"]] or [0]))
        prompt_out = res["prompt"]
        return pack_ve(prompt_out, ve["video"], ve["orig"], ve["audio"], ve["len"], images, ve["guide"], n_ref)

    @staticmethod
    def _ve_plan(tl, mp):
        """读源视频信息 → (规划, 警告, 渲染宽, 渲染高, 起点秒, 总帧数, 源视频路径, 视频信息)。"""
        name = (tl.get("video") or {}).get("file")
        if not name:
            raise TimelineError("还没有上传源视频：请在节点的视频轨上传。")
        path = _input_path(name)
        info = ve_probe(path)
        start = float(tl["video"]["start"])
        dur = float(info["duration"])
        end = float(tl["video"]["end"]) or dur
        if dur > 0:
            end = min(end, dur)
        if end <= start:
            raise TimelineError(f"结束时间（{end:.2f} 秒）必须大于起始时间（{start:.2f} 秒）。")
        total = int((end - start) * H3T_VE_FPS + 0.5)
        try:
            plan, warns = h3t_ve_plan(tl, total)
        except ValueError as exc:
            raise TimelineError(str(exc)) from None
        w, h = fit_edge_size(info["width"], info["height"], mp)
        return plan, warns, w, h, start, total, path, info

    def _ve_outputs(self, task, tl, seg, mp):
        import time as _t
        import torch

        plan, warns, w, h, start, total, path, info = self._ve_plan(tl, mp)
        entry = plan[seg - 1]
        if seg == 1:
            _vlog(task, f"源视频 {tl['video']['file']}：{info['width']}×{info['height']}，{info['fps']:.2f} fps，{info['duration']:.2f} 秒；"
                        f"按 {H3T_VE_FPS} fps 共 {total} 帧；最大边长={mp or '0（原样）'} → 输出尺寸 {w}×{h}")
            _vlog(task, "分段规划（全部硬切）：" + "；".join(
                f"第{e['index'] + 1}段 {e['sampled']}帧" for e in plan) + f"；最后一段多出的 {plan[-1]['tail_cut']} 帧由「H3 视频合并」裁掉")
            for msg in warns:
                _vlog(task, msg, logging.WARNING)
        head = int(entry["head"])  # 引导/复制：第 2 段起，往前多取 head 帧（和上一段结尾重合）
        t0 = start + (entry["story_start"] - head) / float(H3T_VE_FPS)
        n = entry["sampled"]
        if head:
            _vlog(task, f"段间衔接={entry['join']}：本段往前多取 {head} 帧（源视频第 {entry['story_start'] - head} 帧起），合并时裁掉")
        _vlog(task, f"读取源视频：从 {t0:.3f} 秒起 {n} 帧，缩放并居中裁切到 {w}×{h}")
        t1 = _t.time()
        frames = ve_decode_window(path, t0, n, H3T_VE_FPS, w, h)
        if int(frames.shape[0]) != n:
            _vlog(task, f"警告：期望读到 {n} 帧，实际读到 {int(frames.shape[0])} 帧", logging.WARNING)
        image = torch.from_numpy(frames).float().div_(255.0)
        del frames
        _vlog(task, f"缩放视频读取完成：{tuple(image.shape)}，用时 {_t.time() - t1:.1f} 秒")
        ow, oh = fit_edge_size(info["width"], info["height"], 0)  # 原视频 = 不缩放（只把宽高取偶数）
        if (ow, oh) == (w, h):
            orig = image  # 没有缩放：两个口是同一份数据，不多占内存
            _vlog(task, f"原视频：和缩放视频尺寸相同（{ow}×{oh}），共用同一份数据")
        else:
            t2 = _t.time()
            frames = ve_decode_window(path, t0, n, H3T_VE_FPS, ow, oh)
            orig = torch.from_numpy(frames).float().div_(255.0)
            del frames
            _vlog(task, f"原视频读取完成：{tuple(orig.shape)}，用时 {_t.time() - t2:.1f} 秒")
        wav, sr, note = ve_audio_window(path, t0, n / float(H3T_VE_FPS))
        audio = {"waveform": torch.from_numpy(wav).unsqueeze(0), "sample_rate": sr}
        _vlog(task, f"音频窗口：{n / float(H3T_VE_FPS):.2f} 秒，{sr} Hz，{'' if note == 'ok' else note}")
        if task:
            h3t_reg_update(task, lambda d: d.update({"ve": {
                "plan": plan, "total": total, "video": tl["video"]["file"], "start": start,
                "width": w, "height": h, "fps": H3T_VE_FPS,
                "audio": h3t_ve_settings(tl)["audio"]}}))
        guides = self._ve_guides(task, tl, plan, seg, total)
        return {"video": image, "orig": orig, "audio": audio, "len": n, "w": w, "h": h, "guide": guides,
                "join": "硬切" if seg == 1 or entry["join"] not in ("复制", "引导") else entry["join"],
                "head": head, "join_kind": entry["join"]}

    @staticmethod
    def _ve_prev_tail(task, plan, seg):
        """段间衔接=图片引导：读上一段已保存的片段，取最后 head 帧，作为这一段开头的引导（整批一个引导项，帧号 0）。"""
        import torch

        e = plan[seg - 1]
        head = int(e["head"])
        if seg == 1 or e["join"] != "图片引导" or head <= 0:
            return None
        if not task:
            _vlog(task, "段间衔接=图片引导：没有任务编号（手动单段运行），读不到上一段的结果，这一段不加衔接引导。", logging.WARNING)
            return None
        reg = h3t_reg_load(task) or {}
        prev = (reg.get("segments") or {}).get(str(seg - 1)) or {}
        tail_rel = prev.get("tail")
        tail_path = h3t_abs(tail_rel) if tail_rel else None
        if tail_path and os.path.isfile(tail_path):
            try:
                import numpy as np

                with np.load(tail_path, allow_pickle=False) as z:
                    arr = z["frames"]
                if arr is not None and int(arr.shape[0]) >= head:
                    img = torch.from_numpy(np.ascontiguousarray(arr[-head:])).float().div_(255.0)
                    _vlog(task, f"段间衔接=图片引导：从第 {seg - 1} 段暂存尾帧读取最后 {head} 帧（{int(arr.shape[2])}×{int(arr.shape[1])}）")
                    return {"image": img, "frame": 0, "file": f"（第 {seg - 1} 段最后 {head} 帧）"}
            except Exception as exc:
                _vlog(task, f"段间衔接=图片引导：读取第 {seg - 1} 段暂存尾帧失败（{exc}），改读片段视频。", logging.WARNING)
        rel = prev.get("video")
        if not rel or not os.path.isfile(h3t_abs(rel)):
            raise TimelineError(f"段间衔接=图片引导：找不到第 {seg - 1} 段已保存的片段（要先跑完并保存第 {seg - 1} 段，且「H3 视频合并」要接在后面）。")
        path = h3t_abs(rel)
        info = ve_probe(path)
        pw, ph = fit_edge_size(info["width"], info["height"], 0)
        t0 = (int(plan[seg - 2]["delivered"]) - head) / float(H3T_VE_FPS)
        frames = ve_decode_window(path, t0, head, H3T_VE_FPS, pw, ph)
        if int(frames.shape[0]) != head:
            raise TimelineError(f"段间衔接=图片引导：从第 {seg - 1} 段片段里读到 {int(frames.shape[0])} 帧，需要 {head} 帧。")
        img = torch.from_numpy(frames).float().div_(255.0)
        _vlog(task, f"段间衔接=图片引导：取第 {seg - 1} 段最后 {head} 帧（{pw}×{ph}）作为本段第 0 帧起的引导")
        return {"image": img, "frame": 0, "file": f"（第 {seg - 1} 段最后 {head} 帧）"}

    @staticmethod
    def _ve_guides(task, tl, plan, seg, total, tag="[H3 视频编辑]"):
        """引导点（整条时间轴第 f 帧）落在哪一段：只把落在当前这一段的点装进「引导」输出（图 + 段内帧号，从 0 数）。"""
        def _glog(msg, lv=logging.INFO):
            log.log(lv, "%s %s", tag, msg)
            if task:
                h3t_log(task, msg, lv)
        items, used = [], set()
        tail = H3MultiSegmentInput._ve_prev_tail(task, plan, seg)
        if tail is not None:
            items.append(tail)
            used.add(0)
        for k, g in enumerate(tl.get("gpoints", []), 1):
            f, file = int(g["f"]), g["file"]
            if not file:
                continue
            if f >= total:
                _glog(f"引导点 {k}：帧号 {f} 超出视频总帧数 {total}，已忽略。", logging.WARNING)
                continue
            hit = next((e for e in plan if e["story_start"] <= f < e["story_end"]), None)
            if hit is None or hit["index"] != seg - 1:
                continue
            local = f - hit["story_start"] + int(hit["head"])  # 本段采样是从「起点 - 重叠帧数」开始的
            h_seg = int(hit["head"])
            if h_seg > 0:
                min_gap = min(12, max(0, int(hit["delivered"]) - 5))
                safe_local = h_seg + min_gap
                if local < safe_local:
                    old_f, old_local = f, local
                    local = safe_local
                    f = hit["story_start"] + min_gap
                    _glog(f"🛡 防呆调整：引导点 {k} 原在第 {old_f} 帧（本段第 {old_local} 帧，紧贴上一段衔接区易闪烁），已自动后移到第 {f} 帧（本段第 {local} 帧）", logging.WARNING)
            while local in used and local + 1 < int(hit["sampled"]):
                local += 1
            if local in used:
                _glog(f"引导点 {k}：本段第 {local} 帧已经有引导图了，这一个已忽略。", logging.WARNING)
                continue
            used.add(local)
            img = _load_image(_input_path(file))
            _glog(f"引导点 {k}：{file}，尺寸 {tuple(getattr(img, 'shape', ()))}，整条视频第 {f} 帧 = 本段第 {local} 帧（从 0 数）")
            items.append({"image": img, "frame": local, "file": file})
        items.sort(key=lambda x: x["frame"])
        if not items:
            _glog("这一段没有引导点。")
        return {"items": items}

    @staticmethod
    def _require_audio(rel: str):
        audio = _load_audio(_input_path(rel))
        if audio is None:
            raise TimelineError(f"无法解码参考音频：{rel}")
        return audio


_POLL_SEC = 2.0   # 监视线程查询间隔（测试里会调小）
_GONE_WAIT = 1.0


def _http_json(url, body=None, timeout=15):
    data = None if body is None else json.dumps(body).encode("utf-8")
    req = urllib.request.Request(url, data=data, headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        raw = resp.read().decode("utf-8", "ignore")
    return json.loads(raw) if raw.strip() else {}


def _queue_ids(base):
    q = _http_json(base + "/queue")
    return {str(it[1]) for key in ("queue_running", "queue_pending") for it in (q.get(key) or []) if isinstance(it, (list, tuple)) and len(it) > 1}


def _drop_queued(base, ids, task):
    ids = [i for i in ids if i]
    if not ids:
        return
    try:
        _http_json(base + "/queue", {"delete": ids})
        h3t_log(task, f"已把还没跑的 {len(ids)} 段从队列里删除。")
    except Exception as exc:
        h3t_log(task, f"删除队列里剩下的段失败：{exc}（请手动在队列里删除）", logging.WARNING)


def _error_text(entry):
    for kind, info in ((entry.get("status") or {}).get("messages") or []):
        if kind == "execution_error" and isinstance(info, dict):
            return f"节点 {info.get('node_type', '?')}（#{info.get('node_id', '?')}）：{info.get('exception_message', '').strip()}"
        if kind == "execution_interrupted":
            return "被手动停止"
    return "未知原因"


def _watch_task(base, task, jobs):
    """jobs = [(段号, prompt_id)]。盯着队列：某一段出错/被停止/被取消，就把后面没跑的段删掉并写日志。"""
    try:
        todo = list(jobs)
        while todo:
            seg, pid = todo[0]
            entry = None
            try:
                entry = _http_json(f"{base}/history/{pid}").get(pid)
            except Exception:
                pass
            if entry:
                status = (entry.get("status") or {}).get("status_str")
                if status == "success":
                    h3t_log(task, f"第 {seg} 段运行完成。")
                    todo.pop(0)
                    continue
                h3t_log(task, f"第 {seg} 段失败：{_error_text(entry)}。日志：{h3t_log_path(task)}", logging.ERROR)
                _drop_queued(base, [p for _s, p in todo[1:]], task)
                h3t_log(task, f"任务已停止，已完成 {seg - 1}/{jobs[-1][0]} 段；下次把「输出第几段」设为 {seg}、打开「到最后一段」，可从第 {seg} 段继续。", logging.WARNING)
                return
            gone = 0
            for _ in range(4):  # 刚跑完到写入历史记录之间有一瞬间两边都查不到，多确认几次
                try:
                    if pid in _queue_ids(base):
                        gone = 0
                        break
                except Exception:
                    gone = 0
                    break
                gone += 1
                time.sleep(_GONE_WAIT)
                try:
                    if _http_json(f"{base}/history/{pid}").get(pid):
                        gone = 0
                        break
                except Exception:
                    pass
            if gone >= 4:
                h3t_log(task, f"第 {seg} 段已不在队列里，也没有运行记录（被取消了？）。", logging.WARNING)
                _drop_queued(base, [p for _s, p in todo[1:]], task)
                return
            time.sleep(_POLL_SEC)
        h3t_log(task, "全部段都已运行完成。")
    except Exception as exc:  # 监视线程自己不能崩得无声无息
        h3t_log(task, f"监视线程异常：{exc}", logging.ERROR)


def _submit_all(bases, data):
    """把各段依次放进 ComfyUI 队列（走它自己的 /prompt 接口）。返回要给前端的 dict。"""
    output = data.get("output")
    nodes = data.get("nodes") or []
    task = h3t_clean_id(data.get("task"))
    start, total = int(data.get("start", 1)), int(data.get("total", 0))
    if not isinstance(output, dict) or not task or total < 1 or not nodes or not (1 <= start <= total):
        return {"ok": False, "error": "提交参数不完整（缺少任务编号、段数或节点）。"}
    for n in nodes:
        node = output.get(str(n.get("id")))
        if not isinstance(node, dict) or node.get("class_type") != H3T_MS_TYPE:
            return {"ok": False, "error": f"提交内容里找不到「H3 多段输入」节点 #{n.get('id')}。"}
    client_id = data.get("client_id")
    extra_raw = data.get("extra_data")
    extra = copy.deepcopy(extra_raw) if isinstance(extra_raw, dict) else {}
    if data.get("workflow") is not None:
        pnginfo = extra.get("extra_pnginfo")
        if not isinstance(pnginfo, dict):
            pnginfo = {}
            extra["extra_pnginfo"] = pnginfo
        pnginfo["workflow"] = data["workflow"]
    wf_id = data.get("workflow_id")
    if isinstance(wf_id, str) and wf_id.strip():
        extra["workflow_id"] = wf_id.strip()
    jobs, base_ok = [], None
    h3t_log(task, f"开始提交第 {start}~{total} 段（共 {total} 段）。")
    for seg in range(start, total + 1):
        prompt = copy.deepcopy(output)
        for n in nodes:
            inp = prompt[str(n["id"])].setdefault("inputs", {})
            inp[W_SEG] = min(seg, int(n.get("count", total)))
            inp[W_TASK] = task
        body = {"prompt": prompt, "extra_data": extra}
        if client_id:
            body["client_id"] = client_id
        resp, last_err = None, None
        for base in ([base_ok] if base_ok else list(bases)):
            try:
                resp = _http_json(base + "/prompt", body, timeout=60)
                base_ok = base
                break
            except urllib.error.HTTPError as exc:
                detail = exc.read().decode("utf-8", "ignore")
                try:
                    info = json.loads(detail)
                    msg = (info.get("error") or {}).get("message") or detail[:300]
                    node_errors = info.get("node_errors") or {}
                    if node_errors:
                        msg += "；" + "；".join(f"节点 #{k}：" + "、".join(e.get("message", "") for e in v.get("errors", [])) for k, v in list(node_errors.items())[:3])
                except Exception:
                    msg = detail[:300]
                last_err = f"ComfyUI 拒绝了第 {seg} 段：{msg}"
                base_ok = base
                break
            except Exception as exc:
                last_err = f"连不上 ComfyUI 的 /prompt 接口（{base}）：{exc}"
        if resp is None or not resp.get("prompt_id"):
            h3t_log(task, f"提交第 {seg} 段失败：{last_err}", logging.ERROR)
            _drop_queued(base_ok or bases[0], [p for _s, p in jobs], task)
            return {"ok": False, "error": last_err or "提交失败", "failed_seg": seg, "need_fallback": base_ok is None}
        jobs.append((seg, str(resp["prompt_id"])))
        h3t_log(task, f"第 {seg}/{total} 段已排入队列。")
    threading.Thread(target=_watch_task, args=(base_ok, task, jobs), daemon=True, name=f"h3-watch-{task}").start()
    h3t_prune_logs(protect=task)
    return {"ok": True, "task": task, "ids": [p for _s, p in jobs], "segs": [s for s, _p in jobs], "log": h3t_log_path(task)}


_MEDIA_EXTS = {
    "img": {".png", ".jpg", ".jpeg", ".webp", ".bmp", ".gif", ".avif", ".tiff", ".tif"},
    "vid": {".mp4", ".mov", ".mkv", ".webm", ".avi", ".m4v"},
    "aud": {".mp3", ".wav", ".flac", ".ogg", ".m4a", ".aac", ".opus", ".wma"},
}
_SKIP_MEDIA_DIRS = {"__pycache__", "h3_latent_chain", "h3_tasks", "h3_logs", "h3_prompt_memory"}
_MEDIA_CACHE_LOCK = threading.Lock()
_IMG_DIM_CACHE: dict[tuple[str, int, int], tuple[int, int]] = {}
_INPUT_HASH_CACHE: dict[tuple[str, int, int], str] = {}


def _cache_put(cache: dict, key, value, limit: int = 4000):
    with _MEDIA_CACHE_LOCK:
        if len(cache) >= limit:
            for k in list(cache)[: limit // 2]:
                cache.pop(k, None)
        cache[key] = value


def _cached_image_dims(full: str, mtime_ns: int, size: int) -> tuple[int, int]:
    with _MEDIA_CACHE_LOCK:
        return _IMG_DIM_CACHE.get((full, mtime_ns, size), (0, 0))


def _probe_image_dims(full: str, mtime_ns: int, size: int) -> tuple[int, int]:
    key = (full, mtime_ns, size)
    with _MEDIA_CACHE_LOCK:
        cached = _IMG_DIM_CACHE.get(key)
    if cached is not None:
        return cached
    dims = (0, 0)
    try:
        from PIL import Image

        with Image.open(full) as im:
            w, h = int(im.size[0]), int(im.size[1])
            try:
                if im.getexif().get(274) in (5, 6, 7, 8):
                    w, h = h, w
            except Exception:
                pass
            dims = (w, h)
    except Exception:
        dims = (0, 0)
    _cache_put(_IMG_DIM_CACHE, key, dims)
    return dims


def _scan_media_dir(root_dir: str, source: str, exts: set[str], is_img: bool) -> list[dict]:
    if not root_dir or not os.path.isdir(root_dir):
        return []
    root = os.path.realpath(root_dir)
    out: list[dict] = []
    stack = [root]
    while stack:
        cur = stack.pop()
        try:
            with os.scandir(cur) as it:
                entries = list(it)
        except OSError:
            continue
        for ent in entries:
            nm = ent.name
            if nm.startswith("."):
                continue
            try:
                if ent.is_dir(follow_symlinks=False):
                    if nm not in _SKIP_MEDIA_DIRS:
                        stack.append(ent.path)
                    continue
                if not ent.is_file(follow_symlinks=False):
                    continue
            except OSError:
                continue
            low = nm.lower()
            if low.endswith((".tmp", ".part.mp4", ".mux.mp4")):
                continue
            if os.path.splitext(low)[1] not in exts:
                continue
            try:
                st = ent.stat(follow_symlinks=False)
            except OSError:
                continue
            rel = os.path.relpath(ent.path, root).replace(os.sep, "/")
            sub = os.path.dirname(rel).replace("\\", "/")
            if is_img:
                w, h = (
                    _cached_image_dims(ent.path, int(st.st_mtime_ns), int(st.st_size))
                    if source == "output"
                    else _probe_image_dims(ent.path, int(st.st_mtime_ns), int(st.st_size))
                )
            else:
                w, h = (0, 0)
            out.append({
                "value": f"{rel} [output]" if source == "output" else rel,
                "rel": rel,
                "name": nm,
                "subfolder": "" if sub == "." else sub,
                "source": source,
                "size": int(st.st_size),
                "mtime": float(st.st_mtime),
                "w": w,
                "h": h,
            })
    return out


def _list_media(kind: str) -> dict:
    import folder_paths

    k = kind if kind in _MEDIA_EXTS else "img"
    exts = _MEDIA_EXTS[k]
    is_img = k == "img"
    items = _scan_media_dir(folder_paths.get_input_directory(), "input", exts, is_img)
    items.extend(_scan_media_dir(folder_paths.get_output_directory(), "output", exts, is_img))
    items.sort(key=lambda x: (-x["mtime"], x["name"].lower()))
    return {"ok": True, "kind": k, "items": items[:5000]}


def _file_sha256(full: str, mtime_ns: int, size: int) -> str:
    key = (full, mtime_ns, size)
    with _MEDIA_CACHE_LOCK:
        cached = _INPUT_HASH_CACHE.get(key)
    if cached is not None:
        return cached
    h = hashlib.sha256()
    with open(full, "rb") as f:
        while True:
            chunk = f.read(1024 * 1024)
            if not chunk:
                break
            h.update(chunk)
    digest = h.hexdigest()
    _cache_put(_INPUT_HASH_CACHE, key, digest)
    return digest


def _safe_upload_name(raw_name: str) -> str:
    nm = os.path.basename(str(raw_name or "").replace("\\", "/").strip())
    nm = re.sub(r'[<>:"/\\|?*\x00-\x1f]', "_", nm).strip(". ")
    return nm or "upload.bin"


def _save_dedup_upload(raw_name: str, data: bytes) -> dict:
    import folder_paths
    import uuid

    base = os.path.realpath(folder_paths.get_input_directory())
    os.makedirs(base, exist_ok=True)
    clean_name = _safe_upload_name(raw_name)
    size = len(data)
    digest = hashlib.sha256(data).hexdigest()

    matches: list[str] = []
    stack = [base]
    while stack:
        cur = stack.pop()
        try:
            with os.scandir(cur) as it:
                entries = list(it)
        except OSError:
            continue
        for ent in entries:
            nm = ent.name
            if nm.startswith("."):
                continue
            try:
                if ent.is_dir(follow_symlinks=False):
                    if nm not in _SKIP_MEDIA_DIRS:
                        stack.append(ent.path)
                    continue
                if not ent.is_file(follow_symlinks=False):
                    continue
                st = ent.stat(follow_symlinks=False)
                if int(st.st_size) != size:
                    continue
                if _file_sha256(ent.path, int(st.st_mtime_ns), size) == digest:
                    matches.append(os.path.relpath(ent.path, base).replace(os.sep, "/"))
            except OSError:
                continue

    if matches:
        matches.sort(key=lambda r: (0 if os.path.basename(r) == clean_name else 1, len(r), r))
        rel = matches[0]
        sub = os.path.dirname(rel).replace("\\", "/")
        return {
            "ok": True,
            "value": rel,
            "name": os.path.basename(rel),
            "subfolder": "" if sub == "." else sub,
            "reused": True,
        }

    stem, ext = os.path.splitext(clean_name)
    target_name = clean_name
    idx = 1
    while os.path.exists(os.path.join(base, target_name)):
        target_name = f"{stem}_{idx}{ext}"
        idx += 1
    dest = os.path.join(base, target_name)
    tmp = os.path.join(base, f".h3tmp_{uuid.uuid4().hex}")
    try:
        with open(tmp, "wb") as f:
            f.write(data)
        os.replace(tmp, dest)
    finally:
        if os.path.exists(tmp):
            try:
                os.remove(tmp)
            except OSError:
                pass
    try:
        st = os.stat(dest)
        _cache_put(_INPUT_HASH_CACHE, (dest, int(st.st_mtime_ns), int(st.st_size)), digest)
    except OSError:
        pass
    return {"ok": True, "value": target_name, "name": target_name, "subfolder": "", "reused": False}



# --------------------------------------------------------------------------- AI 一键拆段（复用 _shared.py 服务商与 Key）
_H3_STRUCT_6_KEYS = (
    "subject_definitions",
    "summary",
    "retention_analysis",
    "detailed_description",
    "overall_soundscape",
    "non_diegetic_music",
)
_H3_STRUCT_3_KEYS = (
    "integrated_multimodal_description",
    "overall_soundscape",
    "non_diegetic_music",
)
_SHOT_TS_RE = re.compile(r"(\[Shot\s+\d+\]\s+At\s+)(\d{2}):(\d{2})\.(\d{3})", re.IGNORECASE)


def _load_shared_module():
    import importlib.util
    import sys

    for mod_name in ("_shared", "comfy_custom_nodes._shared"):
        mod = sys.modules.get(mod_name)
        if mod is not None and hasattr(mod, "call_ai"):
            return mod
    try:
        import _shared as mod

        if hasattr(mod, "call_ai"):
            return mod
    except Exception:
        pass
    try:
        from . import _shared as mod

        if hasattr(mod, "call_ai"):
            return mod
    except Exception:
        pass
    here = os.path.dirname(os.path.abspath(__file__))
    shared_path = os.path.join(here, "_shared.py")
    if os.path.isfile(shared_path):
        spec = importlib.util.spec_from_file_location("_h3_shared_fallback", shared_path)
        if spec and spec.loader:
            mod = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(mod)
            return mod
    raise RuntimeError("找不到 _shared.py（无法读取 ai_prompt_keys.json 里的 AI 服务商配置）。")


def _list_ai_providers() -> dict:
    shared = _load_shared_module()
    all_p = shared.get_all_providers()
    items = []
    for name, cfg in all_p.items():
        if cfg.get("style") == "mt":
            continue
        has_key = bool(shared.load_key(name))
        items.append({
            "name": name,
            "default_model": str(cfg.get("model") or ""),
            "vision": bool(cfg.get("vision", False)),
            "domestic": bool(cfg.get("domestic", False)),
            "has_key": has_key,
        })
    return {"ok": True, "providers": items}


def _fetch_ai_models(provider: str, proxy: str = "") -> dict:
    shared = _load_shared_module()
    all_p = shared.get_all_providers()
    if provider not in all_p:
        return {"ok": False, "error": f"未知服务商：{provider}"}
    cfg = all_p[provider]
    if cfg.get("style") == "mt":
        return {"ok": False, "error": f"{provider} 是机器翻译，不支持拆段。"}
    key = shared.load_key(provider)
    if not key:
        return {"ok": False, "error": f"没有找到 {provider} 的 API Key，请先在 ai_prompt_keys.json 填写。"}
    try:
        models = shared.fetch_models(provider, key, proxy or "")
        if not models:
            return {"ok": False, "error": "接口没有返回可用模型。"}
        return {"ok": True, "models": models, "default": str(cfg.get("model") or "")}
    except Exception as exc:
        adv = shared.advice(str(exc))
        return {"ok": False, "error": str(exc) + (f"\n建议：{adv}" if adv else "")}


def _parse_h3_structured(text: str) -> dict | None:
    """解析 H3 官方 6 段式（全参考/动作迁移）或 3 段式提示词；非结构化文本返回 None。"""
    s = (text or "").strip()
    if not s:
        return None
    low = s.lower()
    if "subject_definitions:" in low and "detailed_description:" in low:
        keys = _H3_STRUCT_6_KEYS
        kind = "6part"
    elif "integrated_multimodal_description:" in low:
        keys = _H3_STRUCT_3_KEYS
        kind = "3part"
    else:
        return None

    pat = re.compile(
        r"(?mi)^(" + "|".join(re.escape(k) for k in keys) + r")\s*:(.*)$"
    )
    matches = list(pat.finditer(s))
    if not matches:
        return None

    prefix = s[: matches[0].start()].strip()
    sections: dict[str, str] = {}
    for idx, m in enumerate(matches):
        k = m.group(1).lower()
        tail_same_line = m.group(2).strip()
        body_start = m.end()
        body_end = matches[idx + 1].start() if idx + 1 < len(matches) else len(s)
        body_rest = s[body_start:body_end].strip()
        if tail_same_line and body_rest:
            val = tail_same_line + "\n" + body_rest
        else:
            val = tail_same_line or body_rest
        sections[k] = val.strip()

    if kind == "6part" and not sections.get("detailed_description"):
        return None
    if kind == "3part" and not sections.get("integrated_multimodal_description"):
        return None
    return {"kind": kind, "prefix": prefix, "sections": sections}


def _detect_split_mode(text: str, n_segs: int, requested: str = "auto") -> str:
    req = str(requested or "auto").strip().lower()
    if req in ("brief_expand", "story_split", "h3_struct"):
        return req
    if _parse_h3_structured(text) is not None:
        return "h3_struct"
    s = (text or "").strip()
    clauses = [c for c in re.split(r"[，,。！？!?\n；;]+", s) if c.strip()]
    has_ts = bool(re.search(r"(\[Shot\s*\d+\]|\d+\s*[-~～到至]\s*\d+\s*秒|\d{1,2}:\d{2})", s, re.IGNORECASE))
    if not has_ts and len(s) <= 45 and len(clauses) <= 3:
        return "brief_expand"
    return "story_split"


def _clamp_shot_timestamps(desc: str, max_sec: float) -> str:
    """校正段内 [Shot N] At MM:SS.mmm 时间戳：保证严格递增且不超过本段时长上限。"""
    if not desc:
        return desc
    cap = max(0.5, float(max_sec) - 0.15)
    prev_t = 0.0

    def repl(m: re.Match) -> str:
        nonlocal prev_t
        mm, ss, ms = int(m.group(2)), int(m.group(3)), int(m.group(4))
        t = mm * 60.0 + ss + ms / 1000.0
        if t > cap:
            t = cap
        if t <= prev_t and prev_t < cap:
            t = min(cap, prev_t + 0.25)
        prev_t = t
        nm = int(t // 60)
        ns = int(t % 60)
        nms = int(round((t - int(t)) * 1000)) % 1000
        return f"{m.group(1)}{nm:02d}:{ns:02d}.{nms:03d}"

    out = _SHOT_TS_RE.sub(repl, desc)
    # 强制 [Shot 1] 不带 At MM:SS.mmm
    out = re.sub(r"\[Shot\s+1\]\s+At\s+\d{2}:\d{2}\.\d{3}\s*,?\s*", "[Shot 1] ", out, count=1, flags=re.IGNORECASE)
    return out.strip()


def _normalize_split_segments(raw_segs: list) -> list[dict]:
    if not isinstance(raw_segs, list) or not raw_segs:
        raise ValueError("缺少分段规划信息（segments 不能为空）。")
    if len(raw_segs) > SEG_PROMPT_MAX:
        raise ValueError(f"最多支持拆分为 {SEG_PROMPT_MAX} 段（当前 {len(raw_segs)} 段）。")
    out = []
    pos = 0
    for i, item in enumerate(raw_segs):
        d = item if isinstance(item, dict) else {}
        head = max(0, int(d.get("head") or 0))
        sampled = max(5, int(d.get("sampled") or SYNTH_DEFAULT_FRAMES))
        delivered = max(1, int(d.get("delivered") or max(1, sampled - head)))
        story_start = int(d["story_start"]) if "story_start" in d and d["story_start"] is not None else pos
        story_end = int(d["story_end"]) if "story_end" in d and d["story_end"] is not None else (story_start + delivered)
        join = str(d.get("join") or ("硬切" if i == 0 or head == 0 else "复制"))
        seg_no = int(d.get("index") or (i + 1))
        out.append({
            "index": seg_no,
            "local_index": i + 1,
            "sampled": sampled,
            "head": head,
            "delivered": delivered,
            "story_start": story_start,
            "story_end": story_end,
            "join": join,
            "win_start_sec": max(0.0, (story_start - head) / float(H3T_VE_FPS)),
            "win_end_sec": story_end / float(H3T_VE_FPS),
            "dur_sec": sampled / float(H3T_VE_FPS),
            "overlap_sec": head / float(H3T_VE_FPS),
        })
        pos = story_end
    return out


def _format_segment_table(segs: list[dict]) -> str:
    lines = []
    for s in segs:
        ov = (
            f"前 {s['overlap_sec']:.2f} 秒（{s['head']} 帧）锁死衔接第 {s['index'] - 1} 段结尾，新生成 {s['delivered'] / float(H3T_VE_FPS):.2f} 秒"
            if s["head"] > 0 and s["index"] > 1
            else f"本段为{'开场首段' if s['index'] == 1 else '硬切新镜头'}，无重叠区"
        )
        lines.append(
            f"- 第 {s['index']} 段：覆盖成片 {s['win_start_sec']:.2f}s ~ {s['win_end_sec']:.2f}s"
            f"（本段采样总长 {s['dur_sec']:.2f} 秒 / {s['sampled']} 帧，衔接={s['join']}，{ov}）"
        )
    return "\n".join(lines)


def _extract_split_json(raw: str) -> dict:
    s = (raw or "").strip()
    s = re.sub(r"^```(?:json)?\s*", "", s, flags=re.IGNORECASE)
    s = re.sub(r"\s*```$", "", s).strip()
    a, b = s.find("{"), s.rfind("}")
    if a < 0 or b <= a:
        raise ValueError("AI 返回里没有找到有效的 JSON 对象。")
    body = s[a : b + 1]
    try:
        obj = json.loads(body, strict=False)
    except Exception as exc:
        raise ValueError(f"AI 返回的 JSON 解析失败：{exc}") from exc
    if not isinstance(obj, dict):
        raise ValueError("AI 返回的最外层不是 JSON 对象。")
    return obj


def _build_split_prompts(
    text: str,
    segs: list[dict],
    split_mode: str,
    gen_mode: str,
    parsed_h3: dict | None,
    has_vision: bool,
    write_mode: str = "replace_all",
    prev_seg_prompt: str = "",
    next_seg_prompt: str = "",
    existing_global: str = "",
    media_info: dict | None = None,
) -> tuple[str, str]:
    n = len(segs)
    first_no, last_no = segs[0]["index"], segs[-1]["index"]
    total_sec = segs[-1]["win_end_sec"] - segs[0]["win_start_sec"]
    seg_table = _format_segment_table(segs)
    mi = media_info if isinstance(media_info, dict) else {}
    img_items = mi.get("images") or []
    vid_items = mi.get("videos") or []
    aud_items = mi.get("audios") or []
    vis_labels = mi.get("vision_labels") or []

    media_lines = []
    if img_items:
        media_lines.append(
            "可用图片素材："
            + "；".join(
                f"{it['tag']}（{it['name']}）" if it.get("tag") else f"{it.get('label', '参考图')}（{it['name']}）"
                for it in img_items
            )
        )
    if vid_items:
        media_lines.append(
            "可用视频素材："
            + "；".join(f"{it['tag']}（{it['name']}）" for it in vid_items if it.get("tag"))
        )
    if aud_items:
        media_lines.append(
            "可用音频素材："
            + "；".join(f"{it['tag']}（{it['name']}）" for it in aud_items if it.get("tag"))
        )

    vision_parts = []
    if media_lines:
        vision_parts.append(
            "【时间轴已挂载的素材与标签清单】\n"
            + "\n".join(media_lines)
            + "\n标签保留铁律：凡用户在想法里写到的 <Picture N> / <Video N> / <Audio N> 标签，必须在 global_prompt 和相关分段的提示词中原样保留对应标签（例如用户写「<Picture 2> 的女孩在 <Picture 1> 里跳舞」，每段都要让下游明确知道谁是 <Picture 2>、场景是 <Picture 1>）；严禁编造上述清单以外的编号。"
        )
    if has_vision:
        if vis_labels:
            vision_parts.append(
                f"你同时看到了用户勾选发来的 {len(vis_labels)} 张参考图（{'、'.join(vis_labels)}）："
                "请逐张看清每张图里的人物外貌、服装、发型、场景与道具（分清哪张是场景图、哪张是人物图/多视图），"
                "严格按每张图的真实内容与用户指派的角色来编排动作，确保动作与服装/环境物理自洽。"
            )
        else:
            vision_parts.append(
                "你同时看到了用户时间轴里的参考图：请先看清图中人物穿着、发型与场景，确保编排的动作和节奏与服装/环境物理自洽。"
            )
    vision_note = "\n\n".join(vision_parts)
    ctx_parts = []
    if write_mode in ("append", "range"):
        ctx_parts.append(
            f"【分幕追加/局部重写】本次只生成第 {first_no}~{last_no} 段（共 {n} 段），前面已有分段保持不变。"
        )
        if prev_seg_prompt:
            ctx_parts.append(
                f"【紧邻前一段（第 {first_no - 1} 段）内容，必须首尾自然承接】\n{prev_seg_prompt.strip()}\n"
                f"要求：你生成的第 1 项（即全片第 {first_no} 段）开头必须先用简短半句自然承接第 {first_no - 1} 段结尾的姿态/场景（特别是重叠区），"
                "如果是转场出门或切换新场景，写出合理的过渡动作（如转身走向门口、推门走出等），绝不生硬跳变。"
            )
        if next_seg_prompt:
            ctx_parts.append(
                f"【紧邻后一段（第 {last_no + 1} 段）内容，结尾请自然过渡过去】\n{next_seg_prompt.strip()}"
            )
        if existing_global:
            ctx_parts.append(
                f"【当前已有的全局提示词】\n{existing_global.strip()}\n"
                "关于输出的 global_prompt：如果本次新剧情换了地点或光线（例如从室内客厅走到室外街头），"
                "请输出一版【跨场景兼容的新 global_prompt】（只保留全片不变的人物外貌、服装与统一画风，删掉旧的单一房间/室内灯光词，避免前后场景打架）；"
                "如果场景未变，沿用原全局设定即可。"
            )
    act_ctx = "\n\n".join(ctx_parts)

    if split_mode == "h3_struct" and parsed_h3 is not None:
        kind = parsed_h3["kind"]
        sec = parsed_h3["sections"]
        sys_msg = (
            "你是资深 MiniMax H3 视频提示词拆段工程师。用户提供了一份完整长视频的 H3 官方结构化提示词，"
            f"现在需要将其保真拆分为 {n} 个连续分段（每段独立生成后再拼接）。\n"
            "注意：不变的头部设定（subject_definitions / retention_analysis / non_diegetic_music）已由程序逐字锁定，"
            "你只需要按每段的真实时间窗拆写动态变化的段落。\n"
            "【硬性规则】\n"
            "1. 严格按下面给出的每段覆盖时间窗分配动作与情节，不遗漏原提示词里的关键动作、表情和台词。\n"
            "2. 重叠衔接：凡标注了「前 X.XX 秒锁死衔接上段结尾」的分段，该段正文 [Shot 1] 开头必须先用 1 句自然承接上一段结尾那 X.XX 秒的动作与机位状态，再进入新动作，且前 (重叠秒数 + 0.5) 秒内不要切镜。\n"
            "3. 时间戳归零重算：每一段正文都必须以 `[Shot 1]` 开头（[Shot 1] 不带时间戳）；如果本段内部有切镜，后续 `[Shot 2] At MM:SS.mmm, ...` 的时间必须换算为相对于本段 00:00.000 的时间，且严格小于本段采样总长。\n"
            "4. 保留原提示词中的所有标签（<Subject N>、<Picture N>、<Video N>、<Audio N>、(S1)、<d>...</d>），严禁发明未定义的编号。\n"
            "5. 只输出一个纯 JSON 对象（不要 markdown 代码块、不要额外解释）：\n"
            + (
                '{"segments": [{"summary": "本段英文 summary（保留开头的方括号任务类型前缀）", '
                '"description": "本段英文 detailed_description（含风格前导句 + [Shot 1] ...）", '
                '"soundscape": "本段英文 overall_soundscape"}, ...], "note": "一句中文说明拆段依据"}'
                if kind == "6part"
                else '{"segments": [{"description": "本段英文 integrated_multimodal_description（以 [Shot 1] 开头）", '
                '"soundscape": "本段英文 overall_soundscape"}, ...], "note": "一句中文说明拆段依据"}'
            )
            + f"\nsegments 数组长度必须正好为 {n}。"
        )
        usr_parts = [
            f"生成模式：{gen_mode}；总时长约 {total_sec:.2f} 秒，共 {n} 段：\n{seg_table}",
        ]
        if act_ctx:
            usr_parts.append(act_ctx)
        if vision_note:
            usr_parts.append(vision_note)
        if kind == "6part":
            usr_parts.append("【已锁定的 subject_definitions（只读参考，勿改编号）】\n" + sec.get("subject_definitions", ""))
            if sec.get("summary"):
                usr_parts.append("【原始 summary】\n" + sec["summary"])
            usr_parts.append("【原始 detailed_description】\n" + sec.get("detailed_description", ""))
        else:
            usr_parts.append("【原始 integrated_multimodal_description】\n" + sec.get("integrated_multimodal_description", ""))
        if sec.get("overall_soundscape"):
            usr_parts.append("【原始 overall_soundscape】\n" + sec["overall_soundscape"])
        return sys_msg, "\n\n".join(usr_parts)

    if split_mode == "brief_expand":
        sys_msg = (
            "你是资深短视频导演兼动作编导。用户只给了一两句很简短的想法，需要你帮他规划成 "
            f"{n} 个前后连贯的分段中文大白话分镜。\n"
            "【重要背景】你拆出来的每一段中文大白话，都会直接交给工作流下游的「视频提示词（AI当导演）」节点去扩写成高密度专业英文提示词，\n"
            "所以你绝对不要写英文、不要写 subject_definitions / [Shot 1] / 英文运镜术语，只输出自然通顺、视觉微观感极强的纯中文大白话！\n"
            "【核心规则】\n"
            "1. 先定死全片高保真不变设定放进 global_prompt（≤ 180 字）：\n"
            "   · 必须定死具体门类与风格基调（如只说「跳舞」必须定为慢节奏拉丁伦巴/古典水袖/芭蕾独舞等，绝不写「现代舞/一段舞蹈」统称）；\n"
            "   · 有参考图时严格按图写出主角骨相、肤色质感、发型发饰与服装面料刺绣配饰（不照搬静止站姿），无参考图时成套具体补全（不可用空洞美词跳过）；\n"
            "   · 定死全片统一的前/中/远景真实场所与植物陈设（如具体花木品种、地面墙面材质）、主光方向冷暖色温，以及是否含配套器乐/环境声基调。\n"
            "2. 按「起 → 承 → 转 → 合」编排动作递进，每段聚焦 1~2 个写透的连续拍点（适配 3.5~5 秒时长）：明确写清本段的【脚下步法重心 + 腰肩手腕指尖轨迹 + 头部倾角与视线追手/转眸 + 发丝衣摆与花叶微尘随动】，并点出本段景别与机位方位衔接。\n"
            "3. 把抽象形容词落成可拍摄的物理、生理与光影细节，不要空喊「非常性感」「优雅地」。\n"
            "4. 首尾咬合防跳变：凡标注「前 X.XX 秒锁死衔接上段结尾」的分段，上一段结尾必须给出清晰的落点姿态，下一段开头第一句用简短一句（如「紧接上段结尾轻撩长发与轻摆肩胯的姿态，……」"
            "）自然承接那个状态再继续推进新动作；若标注「硬切」，则可切换新动作节拍。\n"
            "5. 原样保留用户写到的任何素材引用（如 <Picture 1>、[[c:img:1]]、图1 等），不要删改。\n"
            f"6. 只输出一个纯 JSON 对象（不要 markdown 代码块、不要多余解释），segments 数组长度必须正好为 {n}：\n"
            '{"global_prompt": "全片不变的具体门类/主角造型面料/环境风物/光影声律设定（纯中文，≤180字）", '
            '"segments": ["第1段中文大白话（含动作重心手眼脚+次级动态+机位景别）", "第2段中文大白话", ...], '
            '"note": "一句话说明你定下的具体类型与各段节奏编排"}'
        )
        usr_parts = [
            f"当前生成模式：{gen_mode}；本次规划第 {first_no}~{last_no} 段（共 {n} 段，本幕总长约 {total_sec:.2f} 秒）：\n{seg_table}",
            f"用户本幕的简短想法：\n{text.strip()}",
        ]
        if act_ctx:
            usr_parts.append(act_ctx)
        if vision_note:
            usr_parts.append(vision_note)
        return sys_msg, "\n\n".join(usr_parts)

    # story_split：较长剧情/多句大白话按重叠时间窗忠实切分
    sys_msg = (
        f"你是视频分镜拆段助手。用户提供了一段完整视频的描述，需要按时间顺序忠实拆分为 {n} 个连续分段。\n"
        "【重要背景】拆分结果会填入多段工作流，并可能交由下游的「视频提示词（AI当导演）」节点继续扩写；\n"
        "因此请保持与用户原文一致的语言风格（中文大白话就输出纯中文大白话），不要擅自转成英文，也不要添加 subject_definitions / [Shot 1] 等模板外壳。\n"
        "【核心规则】\n"
        "1. 提炼不变设定进 global_prompt（≤ 120 字）：只放全片共通的人物外貌/服装/场景/画风基调，不要把后面某一段才发生的动作写进 global_prompt。\n"
        "2. 按各段实际有效新生成时长比例，把原剧情中的所有动作、情绪变化、对话和场景推进均匀且忠实地分配到第 1~N 段，不漏掉用户写到的细节，也不要凭空瞎编无关情节。\n"
        "3. 首尾咬合：凡标注「前 X.XX 秒锁死衔接上段结尾」的分段，该段开头先用简短半句交代承接上一段结尾的状态（如「紧接上段结尾……，」），再写本段的新动作。\n"
        "4. 原样保留用户文本里的所有素材标签（<Picture N>、<Video N>、<Audio N>、[[c:img:N]]、图1 等）。\n"
        f"5. 只输出一个纯 JSON 对象（不要 markdown 代码块、不要额外解释），segments 数组长度必须正好为 {n}：\n"
        '{"global_prompt": "全片不变设定（≤120字）", '
        '"segments": ["第1段内容", "第2段内容", ...], '
        '"note": "一句话说明拆分思路"}'
    )
    usr_parts = [
        f"当前生成模式：{gen_mode}；本次规划第 {first_no}~{last_no} 段（共 {n} 段，本幕总长约 {total_sec:.2f} 秒）：\n{seg_table}",
        f"用户本幕完整提示词：\n{text.strip()}",
    ]
    if act_ctx:
        usr_parts.append(act_ctx)
    if vision_note:
        usr_parts.append(vision_note)
    return sys_msg, "\n\n".join(usr_parts)


def _reassemble_h3_segment(parsed_h3: dict, seg_obj: dict, seg_info: dict) -> str:
    """用 Python 锁死的头部/尾段 + AI 拆出的本段动态正文，拼出 100% 合法的 H3 提示词。"""
    kind = parsed_h3["kind"]
    sec = parsed_h3["sections"]
    prefix = parsed_h3.get("prefix", "")
    desc = _clamp_shot_timestamps(str(seg_obj.get("description") or "").strip(), seg_info["dur_sec"])
    snd = str(seg_obj.get("soundscape") or sec.get("overall_soundscape") or "N/A").strip()
    mus = str(sec.get("non_diegetic_music") or "N/A").strip()

    if kind == "6part":
        summ = str(seg_obj.get("summary") or sec.get("summary") or "").strip()
        head = (prefix + "\n") if prefix else ""
        parts = [
            head + "subject_definitions:\n" + sec.get("subject_definitions", "").strip(),
            "summary:\n" + summ,
            "retention_analysis:\n" + sec.get("retention_analysis", "").strip(),
            "detailed_description:\n" + desc,
            "overall_soundscape:\n" + snd,
            "non_diegetic_music:\n" + mus,
        ]
        return "\n\n".join(parts)

    # 3part：只有第 1 段保留首帧对齐指令（第 2 段起开头由潜空间前缀复制锁死，不是 0.00s 参考图）
    parts = []
    if prefix and seg_info["index"] == 1:
        parts.append(prefix)
    parts.append("integrated_multimodal_description: " + desc)
    parts.append("overall_soundscape: " + snd)
    parts.append("non_diegetic_music: " + mus)
    return "\n\n".join(parts)


def _split_prompt_with_ai(data: dict) -> dict:
    """核心 AI 一键拆段接口逻辑（同步执行，供 /h3/split_prompt 放到线程池调用）。"""
    if not isinstance(data, dict):
        return {"ok": False, "error": "请求参数必须是 JSON 对象。"}
    text = str(data.get("text") or "").strip()
    if not text:
        return {"ok": False, "error": "请先输入要拆分的提示词或想法。"}

    try:
        segs = _normalize_split_segments(data.get("segments") or [])
    except ValueError as exc:
        return {"ok": False, "error": str(exc)}

    n = len(segs)
    gen_mode = str(data.get("gen_mode") or MODE_REF)
    mode_req = str(data.get("mode") or "auto")
    split_mode = _detect_split_mode(text, n, mode_req)
    parsed_h3 = _parse_h3_structured(text) if split_mode == "h3_struct" else None
    if split_mode == "h3_struct" and parsed_h3 is None:
        # 用户强选 H3 结构拆段但输入不是结构化文本，自动按 story_split 处理并提示
        split_mode = "story_split"

    shared = _load_shared_module()
    all_p = shared.get_all_providers()
    provider = str(data.get("provider") or "").strip()
    if not provider or provider not in all_p or all_p[provider].get("style") == "mt":
        # 自动挑第一个配了 Key 的非 MT 服务商
        for pname, pcfg in all_p.items():
            if pcfg.get("style") != "mt" and shared.load_key(pname):
                provider = pname
                break
    if not provider or provider not in all_p:
        return {"ok": False, "error": "没有可用的 AI 服务商，请先在 ai_prompt_keys.json 填写至少一个大模型的 API Key。"}

    cfg = all_p[provider]
    key = shared.load_key(provider)
    if not key:
        return {"ok": False, "error": f"没有找到 {provider} 的 API Key，请在 ai_prompt_keys.json 填写。"}

    model = str(data.get("model") or "").strip()
    proxy = str(data.get("proxy") or "").strip()
    use_vision = bool(data.get("use_vision", True))
    raw_ref_images = data.get("ref_images")
    norm_images: list[dict] = []
    if isinstance(raw_ref_images, list):
        for idx_i, item in enumerate(raw_ref_images[:9], 1):
            if isinstance(item, str):
                f_rel = item.strip()
                if f_rel:
                    norm_images.append({
                        "index": idx_i,
                        "file": f_rel,
                        "tag": f"<Picture {idx_i}>",
                        "label": f"参考图{idx_i}",
                        "name": os.path.basename(_split_media_ref(f_rel)[0]),
                        "vision": True,
                    })
            elif isinstance(item, dict):
                f_rel = str(item.get("file") or "").strip()
                if not f_rel:
                    continue
                n_idx = int(item.get("index") or idx_i)
                tag = str(item.get("tag") if item.get("tag") is not None else f"<Picture {n_idx}>").strip()
                lbl = str(item.get("label") or (f"参考图{n_idx}" if tag else "参考图")).strip()
                norm_images.append({
                    "index": n_idx,
                    "file": f_rel,
                    "tag": tag,
                    "label": lbl,
                    "name": os.path.basename(_split_media_ref(f_rel)[0]),
                    "vision": bool(item.get("vision", True)),
                })
    else:
        ref_image = str(data.get("ref_image") or "").strip()
        if ref_image:
            norm_images.append({
                "index": 1,
                "file": ref_image,
                "tag": "<Picture 1>" if gen_mode != MODE_FL else "",
                "label": "参考图1" if gen_mode != MODE_FL else "首帧图",
                "name": os.path.basename(_split_media_ref(ref_image)[0]),
                "vision": True,
            })

    norm_videos: list[dict] = []
    for idx_v, item in enumerate((data.get("ref_videos") or [])[:4], 1):
        if isinstance(item, dict):
            n_idx = int(item.get("index") or idx_v)
            f_rel = str(item.get("file") or "").strip()
            norm_videos.append({
                "index": n_idx,
                "tag": str(item.get("tag") or f"<Video {n_idx}>").strip(),
                "name": str(item.get("name") or (os.path.basename(_split_media_ref(f_rel)[0]) if f_rel else f"视频{n_idx}")),
            })

    norm_audios: list[dict] = []
    for idx_a, item in enumerate((data.get("ref_audios") or [])[:4], 1):
        if isinstance(item, dict):
            n_idx = int(item.get("index") or idx_a)
            f_rel = str(item.get("file") or "").strip()
            norm_audios.append({
                "index": n_idx,
                "tag": str(item.get("tag") or f"<Audio {n_idx}>").strip(),
                "name": str(item.get("name") or (os.path.basename(_split_media_ref(f_rel)[0]) if f_rel else f"音频{n_idx}")),
            })

    image_b64_list: list[tuple] = []
    vision_labels: list[str] = []
    if use_vision and norm_images and cfg.get("vision", False):
        for it in norm_images:
            if not it.get("vision", True):
                continue
            try:
                img_t = _load_image(_input_path(it["file"]))
                b64, _o, _n = shared.img_to_b64(img_t)
                if it.get("tag", "").startswith("<Picture "):
                    image_b64_list.append((int(it["index"]), b64))
                    vision_labels.append(f"{it['tag']}({it['name']})")
                else:
                    lbl_txt = f"{it['label']}（{it['name']}，仅辅助看图，不要写成 <Picture N>）"
                    image_b64_list.append((lbl_txt, b64))
                    vision_labels.append(f"{it['label']}({it['name']})")
            except Exception as exc:
                log.warning("[H3 AI拆段] 读取参考图 %s 失败，跳过该图：%s", it["file"], exc)
    image_b64 = image_b64_list or None
    used_vision = bool(image_b64_list)
    media_info = {
        "images": norm_images,
        "videos": norm_videos,
        "audios": norm_audios,
        "vision_labels": vision_labels,
    }

    write_mode = str(data.get("write_mode") or "replace_all").strip()
    if write_mode not in ("replace_all", "append", "range"):
        write_mode = "replace_all"
    prev_seg_prompt = str(data.get("prev_seg_prompt") or "").strip()
    next_seg_prompt = str(data.get("next_seg_prompt") or "").strip()
    existing_global = str(data.get("existing_global") or "").strip()
    sys_msg, user_msg = _build_split_prompts(
        text, segs, split_mode, gen_mode, parsed_h3, used_vision,
        write_mode=write_mode,
        prev_seg_prompt=prev_seg_prompt,
        next_seg_prompt=next_seg_prompt,
        existing_global=existing_global,
        media_info=media_info,
    )
    temperature = 0.55 if split_mode == "brief_expand" else 0.30

    last_err = ""
    used_model = model or shared._fallback_cache.get(provider) or str(cfg.get("model") or "")
    for attempt in range(2):
        cur_user = user_msg if attempt == 0 else (
            user_msg
            + f"\n\n⚠ 上一次返回格式校验失败（{last_err}）。请严格输出合法 JSON 对象，且 segments 数组必须正好包含 {n} 项！"
        )
        try:
            use_m = model or shared._fallback_cache.get(provider, "")
            try:
                raw, used_model, _usage = shared.call_ai(
                    provider, use_m, key, sys_msg, cur_user,
                    temperature, proxy=proxy, image_b64=image_b64, thinking=False, timeout_s=90 + 30 * len(image_b64_list),
                )
            except RuntimeError as exc:
                msg = str(exc)
                model_problem = msg.startswith("HTTP 404") or (msg.startswith("HTTP 400") and "model" in msg.lower())
                if model or not model_problem:
                    raise
                models = shared.fetch_models(provider, key, proxy)
                new_m = shared.pick_fallback(provider, models)
                if not new_m:
                    raise
                shared._fallback_cache[provider] = new_m
                raw, used_model, _usage = shared.call_ai(
                    provider, new_m, key, sys_msg, cur_user,
                    temperature, proxy=proxy, image_b64=image_b64, thinking=False, timeout_s=90 + 30 * len(image_b64_list),
                )

            obj = _extract_split_json(raw)
            raw_list = obj.get("segments")
            if not isinstance(raw_list, list) or len(raw_list) != n:
                got_len = len(raw_list) if isinstance(raw_list, list) else type(raw_list).__name__
                last_err = f"返回段数不对（需要 {n} 段，实际收到 {got_len}）"
                continue

            note = str(obj.get("note") or "").strip()
            if split_mode == "h3_struct" and parsed_h3 is not None:
                out_segs = []
                for idx_s, item in enumerate(raw_list):
                    seg_d = item if isinstance(item, dict) else {"description": str(item or "")}
                    if not str(seg_d.get("description") or "").strip():
                        raise ValueError(f"第 {idx_s + 1} 段的 description 为空")
                    out_segs.append(_reassemble_h3_segment(parsed_h3, seg_d, segs[idx_s]))
                return {
                    "ok": True,
                    "mode": split_mode,
                    "used_provider": provider,
                    "used_model": used_model,
                    "used_vision": used_vision,
                    "used_vision_count": len(vision_labels),
                    "vision_labels": vision_labels,
                    "global_prompt": "",
                    "segments": out_segs,
                    "note": note or f"已锁定不变量并按 {n} 段重叠时间窗重算时间戳完成拆分。",
                }

            out_segs = [str(x or "").strip() for x in raw_list]
            if any(not s_txt for s_txt in out_segs):
                last_err = "存在空白分段提示词"
                continue
            gp = str(obj.get("global_prompt") or "").strip()
            return {
                "ok": True,
                "mode": split_mode,
                "used_provider": provider,
                "used_model": used_model,
                "used_vision": used_vision,
                "used_vision_count": len(vision_labels),
                "vision_labels": vision_labels,
                "global_prompt": gp,
                "segments": out_segs,
                "note": note,
            }
        except Exception as exc:
            last_err = str(exc)
            if any(f"HTTP {c}" in last_err for c in (401, 402, 403)):
                break

    adv = shared.advice(last_err)
    return {
        "ok": False,
        "error": f"{provider} 拆段失败：{last_err}" + (f"\n建议：{adv}" if adv else ""),
    }

def _register_routes():
    try:
        from aiohttp import web
        from server import PromptServer
    except Exception:
        return False
    inst = getattr(PromptServer, "instance", None)
    if inst is None or getattr(inst, "_h3_routes", False):
        return False
    routes = inst.routes

    @routes.post("/h3/run_all")
    async def h3_run_all(request):
        try:
            data = await request.json()
            bases = []
            port = getattr(inst, "port", None)
            if port:
                bases.append(f"http://127.0.0.1:{port}")
            bases.append(f"{request.scheme}://{request.host}")
            res = await asyncio.get_running_loop().run_in_executor(None, _submit_all, bases, data)
        except Exception as exc:
            log.exception("[H3 多段输入] /h3/run_all 失败")
            res = {"ok": False, "error": f"后端接口异常：{exc}", "need_fallback": True}
        return web.json_response(res)

    @routes.post("/h3/log")
    async def h3_log(request):
        try:
            data = await request.json()
            level = {"error": logging.ERROR, "warn": logging.WARNING}.get(data.get("level"), logging.INFO)
            h3t_log(h3t_clean_id(data.get("task")), "[界面] " + str(data.get("msg", ""))[:2000], level)
        except Exception:
            pass
        return web.json_response({"ok": True})

    @routes.get("/h3/media")
    async def h3_media(request):
        try:
            kind = str(request.rel_url.query.get("kind", "img")).lower()
            res = await asyncio.get_running_loop().run_in_executor(None, _list_media, kind)
        except Exception as exc:
            log.exception("[H3 多段输入] /h3/media 失败")
            res = {"ok": False, "error": f"读取素材列表失败：{exc}", "items": []}
        return web.json_response(res)

    @routes.post("/h3/upload")
    async def h3_upload(request):
        try:
            post = await request.post()
            field = post.get("file") or post.get("image")
            if field is None or not hasattr(field, "file"):
                return web.json_response({"ok": False, "error": "缺少上传文件字段"}, status=400)
            data = field.file.read()
            if not data:
                return web.json_response({"ok": False, "error": "上传文件为空"}, status=400)
            res = await asyncio.get_running_loop().run_in_executor(
                None, _save_dedup_upload, getattr(field, "filename", "upload.bin"), data
            )
            return web.json_response(res)
        except Exception as exc:
            log.exception("[H3 多段输入] /h3/upload 失败")
            return web.json_response({"ok": False, "error": f"上传失败：{exc}"}, status=500)

    @routes.get("/h3/ai_providers")
    async def h3_ai_providers(request):
        try:
            res = await asyncio.get_running_loop().run_in_executor(None, _list_ai_providers)
        except Exception as exc:
            log.exception("[H3 多段输入] /h3/ai_providers 失败")
            res = {"ok": False, "error": f"读取 AI 服务商失败：{exc}", "providers": []}
        return web.json_response(res)

    @routes.post("/h3/ai_models")
    async def h3_ai_models(request):
        try:
            body = await request.json()
            res = await asyncio.get_running_loop().run_in_executor(
                None, _fetch_ai_models, str(body.get("provider") or ""), str(body.get("proxy") or "")
            )
        except Exception as exc:
            log.exception("[H3 多段输入] /h3/ai_models 失败")
            res = {"ok": False, "error": f"获取模型列表失败：{exc}"}
        return web.json_response(res)

    @routes.post("/h3/split_prompt")
    async def h3_split_prompt(request):
        try:
            body = await request.json()
            res = await asyncio.get_running_loop().run_in_executor(None, _split_prompt_with_ai, body)
        except Exception as exc:
            log.exception("[H3 多段输入] /h3/split_prompt 失败")
            res = {"ok": False, "error": f"AI 拆段异常：{exc}"}
        return web.json_response(res)

    inst._h3_routes = True
    return True


try:
    _register_routes()
except Exception:  # 接口注册失败不能影响节点本身
    log.exception("[H3 多段输入] 后端接口注册失败，界面会改用一次性提交各段。")


# --------------------------------------------------------------------------- 配套节点：批量添加引导
def _official_add_guide():
    import nodes as _comfy_nodes

    cls = getattr(_comfy_nodes, "NODE_CLASS_MAPPINGS", {}).get("MiniMaxH3AddGuide")
    if cls is None:
        raise ValueError("找不到官方节点 MiniMaxH3AddGuide（「为 MiniMax H3 添加引导」）：请确认 ComfyUI 版本带有 MiniMax H3 的官方节点。")
    return cls


def _guide_kwargs(cls, positive, latent, vae, image, frame):
    """按官方节点实际的输入名摆参数（输入名可能随版本变化，所以先读它的 INPUT_TYPES）。"""
    t = cls.INPUT_TYPES()
    keys = list((t.get("required") or {})) + list((t.get("optional") or {}))

    def find(*cands):
        for c in cands:
            for k in keys:
                if k == c:
                    return k
        for c in cands:
            for k in keys:
                if c in str(k).lower():
                    return k
        return None

    mp = {"positive": find("positive", "正向"), "latent": find("latent", "潜空间"), "vae": find("vae"),
          "image": find("image", "图像"), "frame": find("frame_idx", "frame")}
    miss = [k for k, v in mp.items() if v is None]
    if miss:
        raise ValueError(f"官方「添加引导」节点的输入名和我预期的不一致，缺少 {miss}；它现在的输入是 {keys}。请把这行发给我。")
    return {mp["positive"]: positive, mp["latent"]: latent, mp["vae"]: vae, mp["image"]: image, mp["frame"]: int(frame)}


async def _call_node(cls, kwargs):
    """像 ComfyUI 一样调用节点：实例化，调 FUNCTION，兼容旧式（tuple）和新式（NodeOutput）返回值，也兼容异步。"""
    import inspect

    inst = cls()
    out = getattr(inst, cls.FUNCTION)(**kwargs)
    if inspect.isawaitable(out):
        out = await out
    if isinstance(out, dict) and "result" in out:
        out = out["result"]
    elif hasattr(out, "result") and not isinstance(out, (tuple, list)):
        out = out.result
    if isinstance(out, (tuple, list)):
        return out[0]
    return out


def _fit_cover(img, w, h):
    """把图像缩放到 w×h：保持比例铺满，多出来的部分居中裁掉。img 形状 [B,H,W,C]。"""
    import torch.nn.functional as F

    b, ih, iw, c = img.shape
    if (iw, ih) == (w, h):
        return img
    k = max(w / iw, h / ih)
    nw, nh = max(w, int(round(iw * k))), max(h, int(round(ih * k)))
    x = F.interpolate(img.permute(0, 3, 1, 2), size=(nh, nw), mode="bilinear", align_corners=False, antialias=True)
    y0, x0 = (nh - h) // 2, (nw - w) // 2
    return x[:, :, y0:y0 + h, x0:x0 + w].permute(0, 2, 3, 1).contiguous()


class H3BatchAddGuide:
    """H3 批量添加引导：把「H3 多段输入」的「引导」口里这一段所有的引导图，依次加进条件。整张工作流放一个，所有段共用；这一段没有引导点就原样放行。"""

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "positive": ("CONDITIONING", {"tooltip": "官方「参考生视频」节点输出的条件。"}),
                "latent": ("LATENT", {"tooltip": "和采样用的同一个 latent（定义视频的帧数和尺寸）。"}),
                "vae": ("VAE", {}),
            },
            "optional": {
                "引导": ("H3_GUIDES", {"tooltip": "接「H3 多段输入」最后一个输出口「引导」。没接或这一段没有引导点就原样放行。"}),
                "宽度": ("INT", {"default": 0, "min": 0, "max": 8192, "step": 2, "tooltip": "0 = 自动按 latent 的尺寸（高宽×16）。填了宽高，就按填的尺寸。引导图和参考视频都保持比例铺满后居中裁切到这个尺寸。"}),
                "高度": ("INT", {"default": 0, "min": 0, "max": 8192, "step": 2, "tooltip": "同上。"}),
                "参考视频": ("IMAGE", {"tooltip": "接「H3 多段输入」输出的「原视频 / 缩放视频」。会作为整段视频引导加进条件：第 1 段、硬切的段从第 0 帧起；复制/引导/图片引导的段自动按 17 帧时间网格对齐起点（结尾 0 帧丢失）。不接就不加。"}),
            },
            "hidden": {"prompt": "PROMPT", "unique_id": "UNIQUE_ID"},
        }

    RETURN_TYPES = ("CONDITIONING",)
    RETURN_NAMES = ("positive",)
    FUNCTION = "run"
    CATEGORY = CATEGORY
    DESCRIPTION = "把这一段所有的引导点依次加进官方「为 MiniMax H3 添加引导」。没有引导点时什么也不做，所以每一段都可以共用同一个节点。"

    @staticmethod
    def _latent_frames(latent):
        """采样用 latent 对应的视频帧数（17k+5）；读不出来返回 None。"""
        try:
            s = latent["samples"]
            v = s.tensors[0] if hasattr(s, "tensors") else s
            t = int(v.shape[2])
            return (t - 2) // 5 * 17 + 5
        except Exception:
            return None

    @staticmethod
    def _latent_size(latent):
        """采样用 latent 对应的画面宽高（潜空间高宽×16）；读不出来返回 None。"""
        try:
            s = latent["samples"]
            v = s.tensors[0] if hasattr(s, "tensors") else s
            return int(v.shape[-1]) * 16, int(v.shape[-2]) * 16
        except Exception:
            return None

    @staticmethod
    def _effective_head_join(ctx, prompt):
        """识别本段实际的有效重叠帧数 head 与衔接方式 join（兼容自动任务与手动单段读前缀运行）。"""
        if ctx:
            if ctx.get("hard_start"):
                return 0, "硬切"
            return int(h3t_overlap(prompt, 22, ctx.get("ms_id"))), str(ctx.get("join") or "复制")
        if isinstance(prompt, dict):
            for _k, v in h3t_prefix_nodes(prompt):
                inp = (v.get("inputs") or {}) if isinstance(v, dict) else {}
                rm = str(inp.get("读取方式") or "")
                try:
                    n_read = int(inp.get("读取编号") or 0)
                except (TypeError, ValueError):
                    n_read = 0
                j = str(inp.get("衔接方式") or "")
                if rm.startswith("手动") and n_read >= 1 and j in ("复制", "引导"):
                    try:
                        ov = int(inp.get("重叠帧数") or 22)
                    except (TypeError, ValueError):
                        ov = 22
                    return ov, j
        return 0, "硬切"

    async def _add_clip(self, cls, positive, latent, vae, video, w, h, ctx, prompt, tk):
        """参考视频作为整段视频引导：有重合帧 head 时，复制/引导向下对齐到 17 帧整块边界 anchor=(head//17)*17；
        图片引导向上对齐到 ((head+16)//17)*17（完全避开 0..head-1 的上段成品帧引导），
        保证 3D-VAE 分块与 RoPE (1,4,4,4,4) 时间戳和目标视频 100% 同相重合，且结尾 0 帧丢失。"""
        n_all = int(video.shape[0])
        head, join = self._effective_head_join(ctx, prompt)
        if head <= 0:
            anchor = 0
        elif join == "图片引导":
            anchor = ((head + 16) // 17) * 17
        else:
            anchor = (head // 17) * 17
        total = self._latent_frames(latent)
        h3t_log(tk, f"  参考视频：共 {n_all} 帧 {tuple(video.shape[1:3])}；本段{'有' if head else '没有'}重合帧 head={head}（{join}"
                    f"{f'，17帧相位对齐起点 anchor={anchor}' if head else '，第 1 段、硬切或手动首段运行，不去帧'}）；本段采样共 {total} 帧")
        frames = video[anchor:]
        if total is not None:
            frames = frames[:max(0, total - anchor)]
        n = int(frames.shape[0])
        if n >= 5:
            n = 17 * ((n - 5) // 17) + 5  # 官方节点要求 17k+5 帧
            frames = frames[:n]
        if n < 5:
            h3t_log(tk, f"  参考视频从第 {anchor} 帧起只剩 {n} 帧（不足 5 帧），不加整段视频引导。", logging.WARNING)
            return positive
        if w > 0 and h > 0:
            frames = _fit_cover(frames, int(w), int(h))
        h3t_log(tk, f"  整段视频引导：取参考视频第 {anchor} 到 {anchor + n - 1} 帧（共 {n} 帧），放在本段第 {anchor} 帧；"
                    f"去掉的开头 {anchor} 帧和结尾 {n_all - anchor - n} 帧不引导")
        kw = _guide_kwargs(cls, positive, latent, vae, frames, anchor)
        try:
            positive = await _call_node(cls, kw)
        except Exception as exc:
            raise ValueError(f"[H3 批量添加引导] 添加整段视频引导（第 {anchor} 帧起，{n} 帧）失败：{exc}") from exc
        h3t_log(tk, f"    添加成功，现在条件锚点位置：{h3t_anchors(positive)}")
        return positive

    @h3t_logged("H3 批量添加引导")
    async def run(self, positive, latent, vae, 引导=None, 宽度=0, 高度=0, 参考视频=None, prompt=None, unique_id=None, **_ignored):
        items = (引导 or {}).get("items") if isinstance(引导, dict) else None
        if 引导 is not None and not isinstance(引导, dict):
            raise ValueError("[H3 批量添加引导]「引导」口接错了：请接「H3 多段输入」最后一个输出口「引导」。")
        if not items and 参考视频 is None:
            return (positive,)
        items = items or []
        cls = _official_add_guide()
        _ctx = h3t_context(prompt, unique_id)
        _tk = (_ctx or {}).get("task", "")
        sz = self._latent_size(latent)
        if sz and sz[0] > 0 and sz[1] > 0:
            if (宽度 > 0 or 高度 > 0) and (int(宽度), int(高度)) != sz:
                h3t_log(_tk, f"  外部传入宽高 {int(宽度)}×{int(高度)} 与潜空间实际尺寸 {sz[0]}×{sz[1]} 不一致，已自动对齐 latent 实际尺寸")
            elif not (宽度 > 0 and 高度 > 0):
                h3t_log(_tk, f"  宽高填 0：自动按 latent 尺寸 {sz[0]}×{sz[1]} 裁切引导图和参考视频")
            宽度, 高度 = sz
        elif not (宽度 > 0 and 高度 > 0):
            宽度 = 高度 = 0
        if 参考视频 is not None:
            positive = await self._add_clip(cls, positive, latent, vae, 参考视频, 宽度, 高度, _ctx, prompt, _tk)
        total = self._latent_frames(latent)
        head, join = self._effective_head_join(_ctx, prompt)
        h3t_log(_tk, f"  引导共 {len(items)} 个；最大尺寸设置 宽={宽度} 高={高度}（0 表示不缩放）；进来的条件锚点位置：{h3t_anchors(positive)}；潜空间：{h3t_brief(latent)}")
        seen_frames = set()
        for it in items:
            img = it["image"]
            k_frames = int(img.shape[0])
            frame = max(0, int(it["frame"]))
            if k_frames == 1:
                if head > 0 and join in ("复制", "引导", "图片引导"):
                    min_safe = head + 12
                    if (total is None or total > min_safe) and frame < min_safe:
                        h3t_log(_tk, f"  🛡 防呆调整：单帧引导图 {it.get('file', '')} 原在本段第 {frame} 帧（紧贴前 {head} 帧衔接区），已自动后移到第 {min_safe} 帧", logging.WARNING)
                        frame = min_safe
                if total is not None and frame >= total:
                    old_f = frame
                    frame = max(0, total - 1)
                    h3t_log(_tk, f"  ⚠ 引导帧越界修正：第 {old_f} 帧超出本段总帧数 {total}，已钳制到末帧 {frame}", logging.WARNING)
                while frame in seen_frames and (total is None or frame + 1 < total):
                    frame += 1
                seen_frames.add(frame)
            elif k_frames >= 5:
                if total is not None:
                    if frame >= total:
                        h3t_log(_tk, f"  ⚠ 跳过越界多帧引导（frame={frame} >= 总帧数 {total}，{it.get('file', '')}）", logging.WARNING)
                        continue
                    if frame + k_frames > total:
                        rem = total - frame
                        if rem < 5:
                            h3t_log(_tk, f"  ⚠ 跳过尾部不足 5 帧的多帧引导（frame={frame}，剩余 {rem} 帧）", logging.WARNING)
                            continue
                        rem = 17 * ((rem - 5) // 17) + 5
                        h3t_log(_tk, f"  ⚠ 多帧引导从第 {frame} 帧起超出本段长度 {total}，已裁为 {rem} 帧", logging.WARNING)
                        img = img[:rem]
                if frame % 17 != 0:
                    h3t_log(_tk, f"  ⚠ 多帧视频引导起点 frame={frame} 不是 17 的倍数，RoPE 时间相位可能偏移", logging.WARNING)
            h3t_log(_tk, f"  处理引导：第 {frame} 帧（{img.shape[0]} 帧），文件={it.get('file', '')}，原图 {h3t_brief(img)}")
            if 宽度 > 0 and 高度 > 0:
                img = _fit_cover(img, int(宽度), int(高度))
                h3t_log(_tk, f"    已按填满方式裁成 {int(宽度)}×{int(高度)}：{h3t_brief(img)}")
            kw = _guide_kwargs(cls, positive, latent, vae, img, frame)
            try:
                positive = await _call_node(cls, kw)
            except Exception as exc:
                raise ValueError(f"[H3 批量添加引导] 添加第 {frame} 帧的引导（{it.get('file', '')}）失败：{exc}") from exc
            log.info("[H3 批量添加引导] 已在本段第 %s 帧添加引导图 %s", frame, it.get("file", ""))
            h3t_log(_tk, f"    添加成功，现在条件锚点位置：{h3t_anchors(positive)}")
        return (positive,)


NODE_CLASS_MAPPINGS = {"H3MultiSegmentInput": H3MultiSegmentInput, "H3BatchAddGuide": H3BatchAddGuide}
NODE_DISPLAY_NAME_MAPPINGS = {"H3MultiSegmentInput": "H3 多段输入", "H3BatchAddGuide": "H3 批量添加引导"}
