# -*- coding: utf-8 -*-
"""H3 视频对比 —— 支持万能输入口、无 B 帧丝滑逐帧预览、遮罩流式灰度叠加与 FFmpeg 高清基准导出。"""

import glob
import json
import logging
import math
import os
import re
import shutil
import subprocess
import tempfile
import time
import uuid
import wave

import folder_paths
from PIL import Image, ImageDraw, ImageFont

_LOG = logging.getLogger("video_compare")
CATEGORY = "自定义/H3视频"
_PREVIEW_SUBDIR = "video_compare_preview"
_PREVIEW_KEEP_RUNS = 20
_AUDIO_SR = 48000
_VIDEO_EXTS = (".mp4", ".mov", ".mkv", ".webm", ".avi", ".m4v", ".ts", ".gif")
_IMAGE_EXTS = (".png", ".jpg", ".jpeg", ".webp", ".bmp")


class _AnyType(str):
    """万能端口类型：兼容 IMAGE、VIDEO、STRING 路径及 VHS_FILENAMES 元组。"""

    def __ne__(self, other: object) -> bool:
        return False


ANY_TYPE = _AnyType("*")


def _ffmpeg_bin():
    try:
        from imageio_ffmpeg import get_ffmpeg_exe

        return get_ffmpeg_exe()
    except Exception:
        return shutil.which("ffmpeg")


def _ffprobe_bin():
    return shutil.which("ffprobe")


_CACHED_FONT_PATH = False


def _find_cjk_font():
    """查找系统可用中文字体（兼顾 Win11 与 Linux 容器），用于导出成品视频角标绘制。"""
    global _CACHED_FONT_PATH
    if _CACHED_FONT_PATH is not False:
        return _CACHED_FONT_PATH

    candidates = [
        "C:/Windows/Fonts/msyhbd.ttc",
        "C:/Windows/Fonts/msyh.ttc",
        "C:/Windows/Fonts/simhei.ttf",
        "C:/Windows/Fonts/simsun.ttc",
        "/usr/share/fonts/opentype/noto/NotoSansCJK-Bold.ttc",
        "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc",
        "/usr/share/fonts/truetype/noto/NotoSansCJK-Regular.ttc",
        "/usr/share/fonts/truetype/wqy/wqy-microhei.ttc",
        "/usr/share/fonts/truetype/wqy/wqy-zenhei.ttc",
        "/usr/share/fonts/truetype/droid/DroidSansFallbackFull.ttf",
    ]
    for p in candidates:
        if os.path.isfile(p):
            _CACHED_FONT_PATH = p
            return p

    for root_dir in ("/usr/share/fonts", "/usr/local/share/fonts"):
        if not os.path.isdir(root_dir):
            continue
        for dirpath, _, filenames in os.walk(root_dir):
            for fn in filenames:
                low = fn.lower()
                if low.endswith((".ttc", ".ttf", ".otf")) and any(
                    k in low for k in ("cjk", "noto", "wqy", "hei", "yahei", "droid", "zenhei")
                ):
                    full = os.path.join(dirpath, fn)
                    _CACHED_FONT_PATH = full
                    return full

    _CACHED_FONT_PATH = None
    return None


def _load_font(size):
    fp = _find_cjk_font()
    if fp:
        try:
            return ImageFont.truetype(fp, size=size)
        except Exception:
            pass
    return ImageFont.load_default()


def _preview_dir():
    d = os.path.join(folder_paths.get_temp_directory(), _PREVIEW_SUBDIR)
    os.makedirs(d, exist_ok=True)
    return d


def _cleanup_old_previews(keep_runs=_PREVIEW_KEEP_RUNS):
    """按运行批次清理 temp/video_compare_preview/ 旧缓存，只保留最近 keep_runs 组。"""
    try:
        d = _preview_dir()
        groups = {}
        for fn in os.listdir(d):
            if not fn.startswith("vc_"):
                continue
            full = os.path.join(d, fn)
            if not os.path.isfile(full):
                continue
            parts = fn.split("_")
            run_key = "_".join(parts[:3]) if len(parts) >= 4 else fn
            mtime = os.path.getmtime(full)
            entry = groups.setdefault(run_key, {"mtime": 0.0, "files": []})
            entry["mtime"] = max(entry["mtime"], mtime)
            entry["files"].append(full)

        if len(groups) <= keep_runs:
            return
        ordered = sorted(groups.values(), key=lambda x: x["mtime"], reverse=True)
        for old in ordered[keep_runs:]:
            for f in old["files"]:
                try:
                    os.remove(f)
                except OSError:
                    pass
    except Exception as exc:
        _LOG.debug("清理旧预览缓存失败（不影响运行）：%s", exc)


def _split_output_prefix(name):
    """解析导出保存路径前缀：video/对比_H3 -> (output/video, '对比_H3')。"""
    root = os.path.realpath(folder_paths.get_output_directory())
    rel = (name or "video/对比_H3").strip().strip('"').strip("'").replace("\\", "/").strip("/")
    if not rel:
        rel = "video/对比_H3"
    sub, base = os.path.split(rel)
    base = "".join(ch for ch in base if ch not in '<>:"|?*').strip(". ") or "对比_H3"
    full = os.path.realpath(os.path.join(root, sub)) if sub else root
    if full != root and not full.startswith(root + os.sep):
        raise ValueError("导出保存名称必须在 ComfyUI 的 output 目录内。")
    os.makedirs(full, exist_ok=True)
    return full, base


def _next_output_number(folder, base, ext):
    pat = re.compile(rf"^{re.escape(base)}_(\d+)\.{re.escape(ext)}$", re.IGNORECASE)
    mx = 0
    try:
        for fn in os.listdir(folder):
            m = pat.match(fn)
            if m:
                mx = max(mx, int(m.group(1)))
    except OSError:
        pass
    return mx + 1


def _resolve_existing_path(raw_str):
    """支持绝对路径及 ComfyUI output/input/temp 相对路径（含 [output]/[input]/[temp] 后缀）。"""
    if not isinstance(raw_str, (str, os.PathLike)):
        return None
    s = str(raw_str).strip().strip('"').strip("'")
    if not s:
        return None
    if os.path.isfile(s):
        return os.path.realpath(s)

    tag_dir = None
    m = re.match(r"^(.*?)\s*\[(output|input|temp)\]$", s, re.IGNORECASE)
    if m:
        s = m.group(1).strip()
        tag = m.group(2).lower()
        if tag == "output":
            tag_dir = folder_paths.get_output_directory()
        elif tag == "input":
            tag_dir = folder_paths.get_input_directory()
        else:
            tag_dir = folder_paths.get_temp_directory()

    rel = s.replace("\\", "/").lstrip("/")
    roots = [tag_dir] if tag_dir else [
        folder_paths.get_output_directory(),
        folder_paths.get_input_directory(),
        folder_paths.get_temp_directory(),
    ]
    for r in roots:
        if not r:
            continue
        cand = os.path.realpath(os.path.join(r, rel.replace("/", os.sep)))
        if os.path.isfile(cand):
            return cand
    return None


def _probe_media_file(path):
    """探测视频文件宽高、帧率、时长、总帧数与音轨（优先 ffprobe，无 ffprobe 时自动回退 ffmpeg -i 解析）。"""
    w, h, fps, dur, frames, has_audio = 0, 0, 0.0, 0.0, 0, False

    ffprobe = _ffprobe_bin()
    if ffprobe:
        try:
            res = subprocess.run(
                [ffprobe, "-v", "error", "-print_format", "json", "-show_format", "-show_streams", path],
                capture_output=True,
                timeout=15,
            )
            if res.returncode == 0:
                info = json.loads(res.stdout.decode("utf-8", "ignore") or "{}")
                fmt_dur = float((info.get("format") or {}).get("duration") or 0.0)
                for st in info.get("streams") or []:
                    stype = st.get("codec_type")
                    if stype == "video" and w == 0:
                        w = int(st.get("width") or 0)
                        h = int(st.get("height") or 0)
                        for rate_key in ("avg_frame_rate", "r_frame_rate"):
                            rv = str(st.get(rate_key) or "")
                            if "/" in rv:
                                num, den = rv.split("/", 1)
                                if float(den or 0) > 0 and float(num or 0) > 0:
                                    fps = float(num) / float(den)
                                    break
                            elif rv and float(rv) > 0:
                                fps = float(rv)
                                break
                        dur = float(st.get("duration") or fmt_dur or 0.0)
                        frames = int(st.get("nb_frames") or 0)
                    elif stype == "audio":
                        has_audio = True
                if dur <= 0 and fmt_dur > 0:
                    dur = fmt_dur
        except Exception:
            pass

    if w <= 0 or h <= 0 or fps <= 0 or dur <= 0:
        ffmpeg = _ffmpeg_bin()
        if ffmpeg:
            try:
                res = subprocess.run([ffmpeg, "-hide_banner", "-nostdin", "-i", path], capture_output=True, timeout=15)
                txt = res.stderr.decode("utf-8", "ignore")
                if dur <= 0:
                    dm = re.search(r"Duration:\s*(\d+):(\d+):(\d+(?:\.\d+)?)", txt)
                    if dm:
                        dur = int(dm.group(1)) * 3600 + int(dm.group(2)) * 60 + float(dm.group(3))
                for line in txt.splitlines():
                    if "Video:" in line and w <= 0:
                        sm = re.search(r"(\d{2,5})x(\d{2,5})(?:[\s,\[]|$)", line)
                        if sm:
                            w, h = int(sm.group(1)), int(sm.group(2))
                        fm = re.search(r"(\d+(?:\.\d+)?)\s*fps", line) or re.search(r"(\d+(?:\.\d+)?)\s*tbr", line)
                        if fm and fps <= 0:
                            fps = float(fm.group(1))
                    elif "Audio:" in line:
                        has_audio = True
            except Exception:
                pass

    if fps <= 0:
        fps = 24.0
    if frames <= 0 and dur > 0:
        frames = max(1, int(round(dur * fps)))
    if dur <= 0 and frames > 0:
        dur = frames / fps
    return {
        "width": w or 512,
        "height": h or 512,
        "fps": round(fps, 4),
        "duration": max(0.04, dur),
        "frames": max(1, frames),
        "has_audio": has_audio,
    }


def _unpack_video_input(val, fallback_fps, work_dir, slot_tag):
    """把任意输入统一解析为标准化字典：
    {'kind': 'tensor'|'file', 'tensor': ..., 'path': ..., 'audio': ...,
     'width': int, 'height': int, 'fps': float, 'frames': int, 'duration': float, 'has_audio': bool}
    """
    if val is None:
        return None

    import torch

    # 1. Torch Tensor (IMAGE [N,H,W,C] / 单图 [H,W,C] / MASK [N,H,W])
    if isinstance(val, torch.Tensor):
        t = val
        if t.ndim == 2:
            t = t.unsqueeze(0).unsqueeze(-1).expand(-1, -1, -1, 3)
        elif t.ndim == 3:
            if t.shape[-1] in (1, 3, 4) and t.shape[0] > 8 and t.shape[1] > 8:
                t = t.unsqueeze(0)
            else:
                t = t.unsqueeze(-1).expand(-1, -1, -1, 3)
        if t.ndim != 4:
            raise ValueError(f"无法识别的图像张量维度：{tuple(val.shape)}")
        if t.shape[-1] == 1:
            t = t.expand(-1, -1, -1, 3)
        n, h, w = int(t.shape[0]), int(t.shape[1]), int(t.shape[2])
        if n < 1:
            raise ValueError("输入的图像帧序列为空（0 帧）。")
        fps = float(fallback_fps or 24.0)
        return {
            "kind": "tensor",
            "tensor": t,
            "path": None,
            "audio": None,
            "width": w,
            "height": h,
            "fps": fps,
            "frames": n,
            "duration": n / fps,
            "has_audio": False,
        }

    # 2. VHS_FILENAMES 元组 (bool, [paths]) 或路径列表
    if isinstance(val, (tuple, list)):
        candidates = val[1] if (len(val) == 2 and isinstance(val[0], bool) and isinstance(val[1], (list, tuple))) else val
        if isinstance(candidates, (list, tuple)):
            resolved = []
            for item in candidates:
                if isinstance(item, (str, os.PathLike)):
                    p = _resolve_existing_path(item)
                    if p:
                        resolved.append(p)
            vid_hits = [p for p in resolved if p.lower().endswith(_VIDEO_EXTS)]
            picked = vid_hits[-1] if vid_hits else (resolved[-1] if resolved else None)
            if picked:
                meta = _probe_media_file(picked)
                return {"kind": "file", "tensor": None, "path": picked, "audio": None, **meta}
        raise ValueError("VHS_FILENAMES / 文件列表中未找到有效的本地视频文件。")

    # 3. 文件路径字符串
    if isinstance(val, (str, os.PathLike)):
        picked = _resolve_existing_path(val)
        if not picked:
            raise FileNotFoundError(f"找不到视频文件：{val}")
        meta = _probe_media_file(picked)
        return {"kind": "file", "tensor": None, "path": picked, "audio": None, **meta}

    # 4. ComfyUI 原生 VIDEO 对象 (VideoFromFile / VideoFromComponents 等)
    if hasattr(val, "get_stream_source"):
        try:
            src = val.get_stream_source()
            if isinstance(src, (str, os.PathLike)):
                picked = _resolve_existing_path(src)
                if picked:
                    meta = _probe_media_file(picked)
                    return {"kind": "file", "tensor": None, "path": picked, "audio": None, **meta}
            elif hasattr(src, "read"):
                pos = src.tell() if hasattr(src, "tell") else 0
                if hasattr(src, "seek"):
                    src.seek(0)
                data = src.read()
                if hasattr(src, "seek"):
                    src.seek(pos)
                tmp_vid = os.path.join(work_dir, f"src_{slot_tag}.mp4")
                with open(tmp_vid, "wb") as f:
                    f.write(data)
                meta = _probe_media_file(tmp_vid)
                return {"kind": "file", "tensor": None, "path": tmp_vid, "audio": None, **meta}
        except Exception as exc:
            _LOG.debug("VIDEO.get_stream_source 读取回退：%s", exc)

    if hasattr(val, "get_components"):
        comps = val.get_components()
        imgs = getattr(comps, "images", None)
        aud = getattr(comps, "audio", None)
        fr = getattr(comps, "frame_rate", None)
        fps = float(fr) if fr else float(fallback_fps or 24.0)
        parsed = _unpack_video_input(imgs, fps, work_dir, slot_tag)
        if parsed and aud is not None:
            parsed["audio"] = aud
            parsed["has_audio"] = _audio_has_samples(aud)
        return parsed

    if hasattr(val, "save_to"):
        tmp_vid = os.path.join(work_dir, f"src_{slot_tag}.mp4")
        val.save_to(tmp_vid)
        meta = _probe_media_file(tmp_vid)
        return {"kind": "file", "tensor": None, "path": tmp_vid, "audio": None, **meta}

    # 5. 字典型文件引用 {"filename": ..., "subfolder": ..., "type": ...}
    if isinstance(val, dict) and "filename" in val:
        tp = str(val.get("type") or "output").lower()
        sub = str(val.get("subfolder") or "").strip("/\\")
        rel = f"{sub}/{val['filename']}" if sub else str(val["filename"])
        picked = _resolve_existing_path(f"{rel} [{tp}]")
        if picked:
            meta = _probe_media_file(picked)
            return {"kind": "file", "tensor": None, "path": picked, "audio": None, **meta}

    raise TypeError(f"不支持的视频输入类型：{type(val).__name__}")


def _audio_has_samples(audio):
    if not isinstance(audio, dict) or "waveform" not in audio:
        return False
    wf = audio["waveform"]
    return hasattr(wf, "shape") and int(wf.shape[-1]) > 0


def _write_wav(audio, path):
    """将 ComfyUI AUDIO 字典写成 16-bit PCM WAV，返回是否成功写入有效样本。"""
    import numpy as np

    if not _audio_has_samples(audio):
        return False
    wf = audio["waveform"]
    arr = wf.detach().float().cpu().numpy() if hasattr(wf, "detach") else np.asarray(wf, dtype=np.float32)
    if arr.ndim == 3:
        arr = arr[0]
    elif arr.ndim == 1:
        arr = arr[None, :]
    if arr.shape[-1] <= 0:
        return False
    sr = int(audio.get("sample_rate") or _AUDIO_SR)
    pcm = (np.clip(arr.T, -1.0, 1.0) * 32767.0).astype("<i2")
    if pcm.ndim == 1:
        pcm = pcm[:, None]
    with wave.open(path, "wb") as w:
        w.setnchannels(int(pcm.shape[1]))
        w.setsampwidth(2)
        w.setframerate(sr)
        w.writeframes(pcm.tobytes())
    return True


def _frame_to_rgb24(frame_hwc):
    import numpy as np

    t = frame_hwc[..., :3].detach().float().clamp(0.0, 1.0).cpu().numpy()
    return np.ascontiguousarray((t * 255.0 + 0.5).astype(np.uint8)).tobytes()


def _frame_to_gray8(frame_hw):
    import numpy as np

    t = frame_hw.detach().float().clamp(0.0, 1.0).cpu().numpy()
    return np.ascontiguousarray((t * 255.0 + 0.5).astype(np.uint8)).tobytes()


def _encode_preview_mp4(src, out_path, target_dur, align_mode, audio_override, work_dir, tag):
    """生成前端专用丝滑预览 MP4：强制 -pix_fmt yuv420p -bf 0 -g 4（短片 -g 1）-movflags +faststart。"""
    ffmpeg = _ffmpeg_bin()
    if not ffmpeg:
        raise RuntimeError("未找到 ffmpeg，无法编码预览视频。")

    fps = float(src["fps"] or 24.0)
    target_frames = max(1, int(round(target_dur * fps)))
    gop = "1" if target_frames <= 120 else "4"
    part_path = out_path + ".part.mp4"

    wav_path = None
    eff_audio = audio_override if _audio_has_samples(audio_override) else src.get("audio")
    if _audio_has_samples(eff_audio):
        cand_wav = os.path.join(work_dir, f"aud_{tag}.wav")
        if _write_wav(eff_audio, cand_wav):
            wav_path = cand_wav

    x264_args = [
        "-c:v", "libx264",
        "-preset", "ultrafast",
        "-crf", "16",
        "-pix_fmt", "yuv420p",
        "-bf", "0",
        "-g", gop,
        "-movflags", "+faststart",
    ]

    if src["kind"] == "tensor":
        tensor = src["tensor"]
        n_src, h, w = int(tensor.shape[0]), int(tensor.shape[1]), int(tensor.shape[2])
        if align_mode == "按最短截断":
            n_out = min(n_src, target_frames)
        else:
            n_out = target_frames

        out_dur = n_out / fps
        cmd = [
            ffmpeg, "-y", "-v", "error", "-nostdin",
            "-f", "rawvideo", "-pix_fmt", "rgb24",
            "-s", f"{w}x{h}", "-r", f"{fps:.4f}", "-i", "-",
        ]
        if wav_path:
            cmd += ["-i", wav_path, "-map", "0:v:0", "-map", "1:a:0"]
            cmd += ["-vf", "pad=ceil(iw/2)*2:ceil(ih/2)*2"]
            cmd += x264_args + ["-c:a", "aac", "-b:a", "192k", "-ar", str(_AUDIO_SR), "-ac", "2", "-af", "apad", "-t", f"{out_dur:.6f}", part_path]
        else:
            cmd += ["-vf", "pad=ceil(iw/2)*2:ceil(ih/2)*2"] + x264_args + ["-an", part_path]

        err_file = os.path.join(work_dir, f"err_{tag}.txt")
        with open(err_file, "wb") as ef:
            proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stderr=ef)
            try:
                for k in range(n_out):
                    if k < n_src:
                        idx = k
                    elif align_mode == "循环补齐":
                        idx = k % n_src
                    else:
                        idx = n_src - 1
                    proc.stdin.write(_frame_to_rgb24(tensor[idx]))
                proc.stdin.close()
            except BrokenPipeError:
                pass
            code = proc.wait(timeout=600)
        if code != 0:
            with open(err_file, "rb") as ef:
                raise RuntimeError("预览视频编码失败：" + ef.read().decode("utf-8", "ignore")[-400:])
        os.replace(part_path, out_path)
        return {"has_audio": bool(wav_path), "frames": n_out, "duration": out_dur}

    # 文件源 -> 标准化无 B 帧预览 MP4
    in_path = src["path"]
    src_dur = float(src["duration"] or target_dur)
    vf_chain = ["pad=ceil(iw/2)*2:ceil(ih/2)*2"]
    pre_args = []
    if align_mode == "循环补齐" and src_dur < target_dur - 0.02:
        pre_args = ["-stream_loop", "-1"]
    elif align_mode == "短视频尾帧定格" and src_dur < target_dur - 0.02:
        pad_sec = max(0.05, target_dur - src_dur + 0.1)
        vf_chain.append(f"tpad=stop_mode=clone:stop_duration={pad_sec:.4f}")

    cmd = [ffmpeg, "-y", "-v", "error", "-nostdin"] + pre_args + ["-i", in_path]
    has_out_audio = False
    if wav_path:
        cmd += ["-i", wav_path, "-map", "0:v:0", "-map", "1:a:0"]
        has_out_audio = True
    elif src.get("has_audio"):
        cmd += ["-map", "0:v:0", "-map", "0:a:0?"]
        has_out_audio = True
    else:
        cmd += ["-map", "0:v:0"]

    cmd += ["-vf", ",".join(vf_chain), "-t", f"{target_dur:.6f}"] + x264_args
    if has_out_audio:
        cmd += ["-c:a", "aac", "-b:a", "192k", "-ar", str(_AUDIO_SR), "-ac", "2", "-af", "apad"]
    else:
        cmd += ["-an"]
    cmd.append(part_path)

    res = subprocess.run(cmd, capture_output=True, timeout=600)
    if res.returncode != 0:
        raise RuntimeError("预览视频转码失败：" + res.stderr.decode("utf-8", "ignore")[-400:])
    os.replace(part_path, out_path)
    return {"has_audio": has_out_audio, "frames": target_frames, "duration": target_dur}


def _encode_mask_preview_mp4(mask_tensor, out_path, fps, target_frames, align_mode, work_dir):
    """把 MASK 帧序列流式编码成同帧率、同 GOP 的轻量灰度预览 MP4，绝不传散图。"""
    import torch

    ffmpeg = _ffmpeg_bin()
    if not ffmpeg:
        raise RuntimeError("未找到 ffmpeg，无法编码遮罩预览。")

    m = mask_tensor
    if not isinstance(m, torch.Tensor):
        raise TypeError("遮罩输入必须是 MASK 或 IMAGE 张量。")
    if m.ndim == 4:
        m = m[..., 0]
    elif m.ndim == 2:
        m = m.unsqueeze(0)
    if m.ndim != 3 or int(m.shape[0]) < 1:
        raise ValueError(f"遮罩维度无效：{tuple(mask_tensor.shape)}")

    n_src, h, w = int(m.shape[0]), int(m.shape[1]), int(m.shape[2])
    if n_src == 1:
        n_out = target_frames
    elif align_mode == "按最短截断":
        n_out = min(n_src, target_frames)
    else:
        n_out = target_frames

    gop = "1" if n_out <= 120 else "4"
    part_path = out_path + ".part.mp4"
    cmd = [
        ffmpeg, "-y", "-v", "error", "-nostdin",
        "-f", "rawvideo", "-pix_fmt", "gray",
        "-s", f"{w}x{h}", "-r", f"{fps:.4f}", "-i", "-",
        "-vf", "pad=ceil(iw/2)*2:ceil(ih/2)*2",
        "-c:v", "libx264", "-preset", "ultrafast", "-crf", "18",
        "-pix_fmt", "yuv420p", "-bf", "0", "-g", gop,
        "-an", "-movflags", "+faststart",
        part_path,
    ]
    err_file = os.path.join(work_dir, "err_mask.txt")
    with open(err_file, "wb") as ef:
        proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stderr=ef)
        try:
            for k in range(n_out):
                if n_src == 1:
                    idx = 0
                elif k < n_src:
                    idx = k
                elif align_mode == "循环补齐":
                    idx = k % n_src
                else:
                    idx = n_src - 1
                proc.stdin.write(_frame_to_gray8(m[idx]))
            proc.stdin.close()
        except BrokenPipeError:
            pass
        code = proc.wait(timeout=600)
    if code != 0:
        with open(err_file, "rb") as ef:
            raise RuntimeError("遮罩预览编码失败：" + ef.read().decode("utf-8", "ignore")[-400:])
    os.replace(part_path, out_path)
    return {"width": w, "height": h, "frames": n_out}


def _save_ref_image_png(ref_tensor, out_path):
    """将参考图（取首张）保存为预览 PNG。"""
    import numpy as np

    t = ref_tensor
    if t.ndim == 4:
        t = t[0]
    arr = (t[..., :3].detach().float().clamp(0.0, 1.0).cpu().numpy() * 255.0 + 0.5).astype(np.uint8)
    img = Image.fromarray(arr, mode="RGB")
    img.save(out_path, format="PNG")
    return {"width": int(arr.shape[1]), "height": int(arr.shape[0])}


def _draw_pill_badge(draw, x, y, text, font, align_right=False):
    bbox = draw.textbbox((0, 0), text, font=font)
    tw = bbox[2] - bbox[0]
    th = bbox[3] - bbox[1]
    pad_x, pad_y = 14, 8
    bw = tw + pad_x * 2
    bh = th + pad_y * 2
    rx = (x - bw) if align_right else x
    draw.rounded_rectangle([rx, y, rx + bw, y + bh], radius=8, fill=(18, 20, 26, 185), outline=(255, 255, 255, 55), width=1)
    draw.text((rx + pad_x - bbox[0], y + pad_y - bbox[1]), text, font=font, fill=(242, 245, 250, 255))


def _make_vertical_dashed_png(height, out_path):
    """生成带阴影和中心手柄的竖向虚线 PNG（宽 6px），供 FFmpeg 导出卷帘成品叠加。"""
    w = 6
    img = Image.new("RGBA", (w, height), (0, 0, 0, 0))
    draw = ImageDraw.Draw(img)
    dash, gap = 12, 8
    y = 0
    while y < height:
        y2 = min(height, y + dash)
        draw.rectangle([1, y, 4, y2], fill=(0, 0, 0, 170))
        draw.rectangle([2, y, 3, y2], fill=(255, 216, 90, 245))
        y += dash + gap
    cy = height // 2
    draw.rectangle([0, max(0, cy - 18), 5, min(height - 1, cy + 18)], fill=(255, 216, 90, 255))
    img.save(out_path, format="PNG")


def _export_comparison_video(
    preview_a,
    preview_b,
    meta_a,
    meta_b,
    has_aud_a,
    has_aud_b,
    export_style,
    save_prefix,
    label_a,
    label_b,
    split_pos,
    duration,
    work_dir,
):
    """使用 FFmpeg filter_complex 直出对比成品 MP4，基准分辨率自动取较高的那一路（lanczos 对齐）。"""
    ffmpeg = _ffmpeg_bin()
    if not ffmpeg:
        raise RuntimeError("未找到 ffmpeg，无法导出对比视频。")

    area_a = int(meta_a["width"]) * int(meta_a["height"])
    area_b = int(meta_b["width"]) * int(meta_b["height"])
    ref_meta = meta_b if area_b >= area_a else meta_a
    base_w = ((int(ref_meta["width"]) + 1) // 2) * 2
    base_h = ((int(ref_meta["height"]) + 1) // 2) * 2

    # 防止左右/上下并排时超出 H.264 4096 编码上限
    if export_style == "左右并排" and base_w * 2 > 4096:
        scale_k = 2048.0 / base_w
        base_w = 2048
        base_h = max(2, (int(round(base_h * scale_k)) // 2) * 2)
    elif export_style == "上下并排" and base_h * 2 > 4096:
        scale_k = 2048.0 / base_h
        base_h = 2048
        base_w = max(2, (int(round(base_w * scale_k)) // 2) * 2)

    folder, base_name = _split_output_prefix(save_prefix)
    num = _next_output_number(folder, base_name, "mp4")
    out_path = os.path.join(folder, f"{base_name}_{num:05d}.mp4")
    part_path = out_path + ".part.mp4"

    fit_a = (
        f"[0:v]scale={base_w}:{base_h}:flags=lanczos:force_original_aspect_ratio=decrease,"
        f"pad={base_w}:{base_h}:(ow-iw)/2:(oh-ih)/2:color=black,setsar=1"
    )
    fit_b = (
        f"[1:v]scale={base_w}:{base_h}:flags=lanczos:force_original_aspect_ratio=decrease,"
        f"pad={base_w}:{base_h}:(ow-iw)/2:(oh-ih)/2:color=black,setsar=1"
    )

    font_sz = max(16, min(36, int(round(min(base_w, base_h) * 0.026))))
    font = _load_font(font_sz)
    tag_a = f"{label_a}  {meta_a['width']}×{meta_a['height']}"
    tag_b = f"{label_b}  {meta_b['width']}×{meta_b['height']}"
    dur_str = f"{max(0.05, float(duration)):.6f}"
    exp_fps = float(ref_meta.get("fps") or meta_b.get("fps") or meta_a.get("fps") or 24.0)
    fps_str = f"{max(1.0, exp_fps):.4f}"

    extra_inputs = []
    if export_style == "自动扫线卷帘":
        mask_png = os.path.join(work_dir, "exp_mask.png")
        line_png = os.path.join(work_dir, "exp_line.png")
        badge_png = os.path.join(work_dir, "exp_badge.png")

        m_img = Image.new("L", (base_w * 2, base_h), 0)
        m_img.paste(255, (base_w, 0, base_w * 2, base_h))
        m_img.save(mask_png, format="PNG")
        _make_vertical_dashed_png(base_h, line_png)

        b_img = Image.new("RGBA", (base_w, base_h), (0, 0, 0, 0))
        b_draw = ImageDraw.Draw(b_img)
        _draw_pill_badge(b_draw, 18, 18, tag_a, font, align_right=False)
        _draw_pill_badge(b_draw, base_w - 18, 18, tag_b, font, align_right=True)
        b_img.save(badge_png, format="PNG")

        extra_inputs = [
            "-framerate", fps_str, "-loop", "1", "-t", dur_str, "-i", mask_png,
            "-framerate", fps_str, "-loop", "1", "-t", dur_str, "-i", line_png,
            "-framerate", fps_str, "-loop", "1", "-t", dur_str, "-i", badge_png,
        ]
        cx = 0.5 * base_w
        amp = 0.42 * base_w
        fc = (
            f"{fit_a},format=rgba[old];"
            f"{fit_b},format=rgba[new];"
            f"[2:v]format=gray,crop=w={base_w}:h={base_h}:x='{cx:.2f}+{amp:.2f}*cos(1.5707963*t)':y=0[msk];"
            f"[new][msk]alphamerge[newm];"
            f"[old][newm]overlay=0:0:shortest=1[comp];"
            f"[comp][3:v]overlay=x='{cx - 3.0:.2f}-{amp:.2f}*cos(1.5707963*t)':y=0:shortest=1[lined];"
            f"[lined][4:v]overlay=0:0:shortest=1,format=yuv420p[vout]"
        )
    elif export_style == "固定卷帘":
        line_png = os.path.join(work_dir, "exp_line.png")
        badge_png = os.path.join(work_dir, "exp_badge.png")
        _make_vertical_dashed_png(base_h, line_png)

        b_img = Image.new("RGBA", (base_w, base_h), (0, 0, 0, 0))
        b_draw = ImageDraw.Draw(b_img)
        _draw_pill_badge(b_draw, 18, 18, tag_a, font, align_right=False)
        _draw_pill_badge(b_draw, base_w - 18, 18, tag_b, font, align_right=True)
        b_img.save(badge_png, format="PNG")

        sx = max(8, min(base_w - 8, int(round(float(split_pos) * base_w))))
        extra_inputs = [
            "-framerate", fps_str, "-loop", "1", "-t", dur_str, "-i", line_png,
            "-framerate", fps_str, "-loop", "1", "-t", dur_str, "-i", badge_png,
        ]
        fc = (
            f"{fit_a}[old];"
            f"{fit_b}[new];"
            f"[old]crop=w={sx}:h={base_h}:x=0:y=0[left];"
            f"[new]crop=w={base_w - sx}:h={base_h}:x={sx}:y=0[right];"
            f"[left][right]hstack=inputs=2[comp];"
            f"[comp][2:v]overlay={sx - 3}:0:shortest=1[lined];"
            f"[lined][3:v]overlay=0:0:shortest=1,format=yuv420p[vout]"
        )
    elif export_style == "左右并排":
        badge_png = os.path.join(work_dir, "exp_badge.png")
        b_img = Image.new("RGBA", (base_w * 2, base_h), (0, 0, 0, 0))
        b_draw = ImageDraw.Draw(b_img)
        b_draw.rectangle([base_w - 1, 0, base_w, base_h], fill=(255, 216, 90, 210))
        _draw_pill_badge(b_draw, 18, 18, tag_a, font, align_right=False)
        _draw_pill_badge(b_draw, base_w + 18, 18, tag_b, font, align_right=False)
        b_img.save(badge_png, format="PNG")

        extra_inputs = ["-framerate", fps_str, "-loop", "1", "-t", dur_str, "-i", badge_png]
        fc = (
            f"{fit_a}[old];"
            f"{fit_b}[new];"
            f"[old][new]hstack=inputs=2[comp];"
            f"[comp][2:v]overlay=0:0:shortest=1,format=yuv420p[vout]"
        )
    else:  # 上下并排
        badge_png = os.path.join(work_dir, "exp_badge.png")
        b_img = Image.new("RGBA", (base_w, base_h * 2), (0, 0, 0, 0))
        b_draw = ImageDraw.Draw(b_img)
        b_draw.rectangle([0, base_h - 1, base_w, base_h], fill=(255, 216, 90, 210))
        _draw_pill_badge(b_draw, 18, 18, tag_a, font, align_right=False)
        _draw_pill_badge(b_draw, 18, base_h + 18, tag_b, font, align_right=False)
        b_img.save(badge_png, format="PNG")

        extra_inputs = ["-framerate", fps_str, "-loop", "1", "-t", dur_str, "-i", badge_png]
        fc = (
            f"{fit_a}[old];"
            f"{fit_b}[new];"
            f"[old][new]vstack=inputs=2[comp];"
            f"[comp][2:v]overlay=0:0:shortest=1,format=yuv420p[vout]"
        )

    cmd = [ffmpeg, "-y", "-v", "error", "-nostdin", "-i", preview_a, "-i", preview_b] + extra_inputs
    cmd += ["-filter_complex", fc, "-map", "[vout]"]
    if has_aud_b:
        cmd += ["-map", "1:a:0?", "-c:a", "aac", "-b:a", "192k"]
    elif has_aud_a:
        cmd += ["-map", "0:a:0?", "-c:a", "aac", "-b:a", "192k"]
    else:
        cmd += ["-an"]

    cmd += [
        "-c:v", "libx264", "-preset", "fast", "-crf", "17",
        "-pix_fmt", "yuv420p", "-movflags", "+faststart",
        "-t", dur_str,
        part_path,
    ]
    res = subprocess.run(cmd, capture_output=True, timeout=600)
    if res.returncode != 0:
        raise RuntimeError("导出对比成品视频失败：" + res.stderr.decode("utf-8", "ignore")[-400:])
    os.replace(part_path, out_path)
    return out_path


class H3VideoCompare:
    """专业级同步视频对比节点：支持卷帘虚线、1x~6x 缩放、按住 Z 局部 3x 放大镜、热力图增益、遮罩叠加与全屏审片。"""

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "旧视频": (
                    ANY_TYPE,
                    {"tooltip": "原视频（支持 IMAGE 帧批次、ComfyUI VIDEO 对象、文件路径字符串或 VHS_FILENAMES 元组）。"},
                ),
            },
            "optional": {
                "新视频": (
                    ANY_TYPE,
                    {"tooltip": "修复后 / 处理后的新视频（支持与旧视频不同分辨率、不同格式混连；不接时作为单路审片播放器）。"},
                ),
                "第三路视频": (
                    ANY_TYPE,
                    {"tooltip": "可选第三阶段视频（如：原片 vs 超分 vs 精修），连上后界面自动开启 A/B/C 切换与三屏同播。"},
                ),
                "参考图": (
                    "IMAGE",
                    {"tooltip": "可选参考图（在对比画面角落开启可拖动缩放的画中画，核对人物一致性）。"},
                ),
                "遮罩": (
                    "MASK",
                    {"tooltip": "可选遮罩帧序列（后端流式编码为轻量灰度 MP4，前端一键叠加半透明彩色遮罩与边缘）。"},
                ),
                "音频": (
                    "AUDIO",
                    {"tooltip": "可选外部音轨（当新视频为纯 IMAGE 帧序列时自动合入预览与导出成品，用于核对声画口型同步）。"},
                ),
                "兜底帧率": (
                    "FLOAT",
                    {
                        "default": 24.0,
                        "min": 1.0,
                        "max": 120.0,
                        "step": 1.0,
                        "tooltip": "仅当输入为纯 IMAGE 张量且无帧率信息时使用；输入为视频文件或 VIDEO 对象时自动读取原帧率。",
                    },
                ),
                "时长对齐方式": (
                    ["按最短截断", "短视频尾帧定格", "循环补齐"],
                    {"default": "按最短截断", "tooltip": "当两路视频帧数或时长不一致时的对齐策略。"},
                ),
                "导出对比视频": (
                    "BOOLEAN",
                    {"default": False, "tooltip": "平时关闭仅做秒级预览；开启后用 FFmpeg 滤镜以高分辨率一路为基准直出对比成品 MP4。"},
                ),
                "导出样式": (
                    ["自动扫线卷帘", "固定卷帘", "左右并排", "上下并排"],
                    {"default": "自动扫线卷帘", "tooltip": "开启「导出对比视频」时的合成排版方式。"},
                ),
                "导出保存名称": (
                    "STRING",
                    {"default": "video/对比_H3", "tooltip": "导出成品在 output 目录下的路径前缀，自动递增编号不覆盖。"},
                ),
                "角标配置": (
                    "STRING",
                    {"default": "{}", "multiline": False},
                ),
            },
        }

    RETURN_TYPES = (ANY_TYPE, "STRING")
    RETURN_NAMES = ("新视频透传", "对比成品路径")
    FUNCTION = "compare"
    CATEGORY = CATEGORY
    OUTPUT_NODE = True

    @classmethod
    def IS_CHANGED(cls, **kwargs):
        """仅当本地输入文件的修改时间/大小变化时强制重跑，避免修改下游节点时反复重编码预览。"""
        stamps = []
        for key in ("旧视频", "新视频", "第三路视频"):
            val = kwargs.get(key)
            if val is None:
                continue
            cand = None
            if isinstance(val, (str, os.PathLike)):
                cand = _resolve_existing_path(val)
            elif isinstance(val, (tuple, list)):
                items = val[1] if (len(val) == 2 and isinstance(val[0], bool) and isinstance(val[1], (list, tuple))) else val
                if isinstance(items, (list, tuple)):
                    resolved = [_resolve_existing_path(x) for x in items if isinstance(x, (str, os.PathLike))]
                    resolved = [p for p in resolved if p]
                    vids = [p for p in resolved if p.lower().endswith(_VIDEO_EXTS)]
                    cand = vids[-1] if vids else (resolved[-1] if resolved else None)
            elif isinstance(val, dict) and "filename" in val:
                tp = str(val.get("type") or "output").lower()
                sub = str(val.get("subfolder") or "").strip("/\\")
                rel = f"{sub}/{val['filename']}" if sub else str(val["filename"])
                cand = _resolve_existing_path(f"{rel} [{tp}]")
            if cand:
                try:
                    st = os.stat(cand)
                    stamps.append(f"{key}:{cand}:{st.st_mtime_ns}:{st.st_size}")
                except OSError:
                    stamps.append(f"{key}:{cand}:missing")
        return "|".join(stamps)

    def compare(
        self,
        旧视频,
        新视频=None,
        第三路视频=None,
        参考图=None,
        遮罩=None,
        音频=None,
        兜底帧率=24.0,
        时长对齐方式="按最短截断",
        导出对比视频=False,
        导出样式="自动扫线卷帘",
        导出保存名称="video/对比_H3",
        角标配置="{}",
    ):
        _cleanup_old_previews(_PREVIEW_KEEP_RUNS)
        prev_dir = _preview_dir()
        ts_ms = int(time.time() * 1000)
        run_id = f"vc_{ts_ms}_{uuid.uuid4().hex[:6]}"
        work_dir = tempfile.mkdtemp(prefix="vc_work_")

        try:
            cfg = {}
            try:
                if isinstance(角标配置, str) and 角标配置.strip():
                    cfg = json.loads(角标配置)
            except Exception:
                cfg = {}

            label_a = str(cfg.get("a") or "原视频").strip() or "原视频"
            label_b = str(cfg.get("b") or "处理后").strip() or "处理后"
            label_c = str(cfg.get("c") or "第三路").strip() or "第三路"
            split_pos = float(cfg.get("split") if isinstance(cfg.get("split"), (int, float)) else 0.5)
            split_pos = max(0.05, min(0.95, split_pos))

            src_a = _unpack_video_input(旧视频, 兜底帧率, work_dir, "a")
            src_b = _unpack_video_input(新视频, src_a["fps"] if src_a else 兜底帧率, work_dir, "b") if 新视频 is not None else None
            src_c = _unpack_video_input(第三路视频, (src_b or src_a)["fps"], work_dir, "c") if 第三路视频 is not None else None

            active_srcs = [s for s in (src_a, src_b, src_c) if s is not None]
            durations = [float(s["duration"]) for s in active_srcs]
            target_dur = min(durations) if 时长对齐方式 == "按最短截断" else max(durations)
            target_dur = max(0.04, target_dur)

            # 编码各路无 B 帧预览 MP4
            fn_a = f"{run_id}_a.mp4"
            path_a = os.path.join(prev_dir, fn_a)
            aud_for_a = 音频 if (src_b is None and _audio_has_samples(音频)) else None
            enc_a = _encode_preview_mp4(src_a, path_a, target_dur, 时长对齐方式, aud_for_a, work_dir, "a")

            tracks_payload = [
                {
                    "id": "a",
                    "default_label": label_a,
                    "filename": fn_a,
                    "subfolder": _PREVIEW_SUBDIR,
                    "type": "temp",
                    "width": src_a["width"],
                    "height": src_a["height"],
                    "fps": src_a["fps"],
                    "frames": enc_a["frames"],
                    "duration": round(enc_a["duration"], 4),
                    "has_audio": enc_a["has_audio"],
                }
            ]

            path_b = None
            enc_b = None
            if src_b is not None:
                fn_b = f"{run_id}_b.mp4"
                path_b = os.path.join(prev_dir, fn_b)
                enc_b = _encode_preview_mp4(src_b, path_b, target_dur, 时长对齐方式, 音频, work_dir, "b")
                tracks_payload.append(
                    {
                        "id": "b",
                        "default_label": label_b,
                        "filename": fn_b,
                        "subfolder": _PREVIEW_SUBDIR,
                        "type": "temp",
                        "width": src_b["width"],
                        "height": src_b["height"],
                        "fps": src_b["fps"],
                        "frames": enc_b["frames"],
                        "duration": round(enc_b["duration"], 4),
                        "has_audio": enc_b["has_audio"],
                    }
                )

            if src_c is not None:
                fn_c = f"{run_id}_c.mp4"
                path_c = os.path.join(prev_dir, fn_c)
                enc_c = _encode_preview_mp4(src_c, path_c, target_dur, 时长对齐方式, None, work_dir, "c")
                tracks_payload.append(
                    {
                        "id": "c",
                        "default_label": label_c,
                        "filename": fn_c,
                        "subfolder": _PREVIEW_SUBDIR,
                        "type": "temp",
                        "width": src_c["width"],
                        "height": src_c["height"],
                        "fps": src_c["fps"],
                        "frames": enc_c["frames"],
                        "duration": round(enc_c["duration"], 4),
                        "has_audio": enc_c["has_audio"],
                    }
                )

            # 可选：流式编码灰度遮罩预览 MP4
            mask_payload = None
            if 遮罩 is not None:
                base_ref = src_b or src_a
                base_frames = (enc_b or enc_a)["frames"]
                fn_mask = f"{run_id}_mask.mp4"
                path_mask = os.path.join(prev_dir, fn_mask)
                m_info = _encode_mask_preview_mp4(遮罩, path_mask, base_ref["fps"], base_frames, 时长对齐方式, work_dir)
                mask_payload = {
                    "filename": fn_mask,
                    "subfolder": _PREVIEW_SUBDIR,
                    "type": "temp",
                    **m_info,
                }

            # 可选：保存参考图 PNG
            ref_payload = None
            if 参考图 is not None:
                fn_ref = f"{run_id}_ref.png"
                path_ref = os.path.join(prev_dir, fn_ref)
                r_info = _save_ref_image_png(参考图, path_ref)
                ref_payload = {
                    "filename": fn_ref,
                    "subfolder": _PREVIEW_SUBDIR,
                    "type": "temp",
                    **r_info,
                }

            # 可选：FFmpeg 滤镜直出对比成品视频（高分辨率路为基准）
            exported_path = ""
            if 导出对比视频 and src_b is not None and path_b is not None:
                exported_path = _export_comparison_video(
                    preview_a=path_a,
                    preview_b=path_b,
                    meta_a=src_a,
                    meta_b=src_b,
                    has_aud_a=enc_a["has_audio"],
                    has_aud_b=enc_b["has_audio"],
                    export_style=导出样式,
                    save_prefix=导出保存名称,
                    label_a=label_a,
                    label_b=label_b,
                    split_pos=split_pos,
                    duration=min(enc_a["duration"], enc_b["duration"]),
                    work_dir=work_dir,
                )

            master_fps = (src_b or src_a)["fps"]
            ui_payload = {
                "run_id": run_id,
                "ts": ts_ms,
                "fps": master_fps,
                "tracks": tracks_payload,
                "mask": mask_payload,
                "ref": ref_payload,
                "exported_path": exported_path,
            }
            passthrough = 新视频 if 新视频 is not None else 旧视频
            return {"ui": {"vc_data": [ui_payload]}, "result": (passthrough, exported_path)}
        finally:
            shutil.rmtree(work_dir, ignore_errors=True)


NODE_CLASS_MAPPINGS = {
    "H3VideoCompare": H3VideoCompare,
}

NODE_DISPLAY_NAME_MAPPINGS = {
    "H3VideoCompare": "H3 视频对比",
}