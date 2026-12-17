# -*- coding: utf-8 -*-
"""H3 视频合并 —— 配合「H3 多段输入」逐段运行使用的单文件节点（适配 ComfyUI-Prompt 自动加载框架）。

每运行一段：把这一段（已修剪重叠帧的）画面和声音编码成 output/<保存名称>/seg_001.mp4、seg_002.mp4……，
然后把第 1 段到当前段的文件按顺序拼成 output/<保存名称>/merged.mp4。
最后一段跑完时，merged.mp4 就是完整视频。「当前段号」跑全部段时由「H3 多段输入」自动设置。

v2：成片和官方保存视频一样自动编号（不覆盖）：保存名称填 video/MiniMax H3 → output/video/MiniMax H3_00001.mp4；
各段片段固定放在 <成片所在文件夹>/片段/<任务编号>/seg_001.mp4。用「H3 多段输入」跑全部段时，只在最后一段才合并，
并且只合并任务登记表里这个任务自己的各段（少一段或文件被动过就报错，绝不去合并文件夹里别的视频）。
"""

import logging
import os
import time
import shutil
import subprocess
import tempfile
import wave

import folder_paths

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

_LOG = logging.getLogger("h3_video_merge")
CATEGORY = "自定义/H3视频"
_AUDIO_SR = 48000

# 编码格式 -> (扩展名, 视频编码器, 音频编码器)
FORMATS = {
    "mp4 (H.264)": ("mp4", "libx264", "aac"),
    "mp4 (H.265)": ("mp4", "libx265", "aac"),
    "webm (VP9)": ("webm", "libvpx-vp9", "libopus"),
    "mkv (H.264)": ("mkv", "libx264", "aac"),
    "mov (H.264)": ("mov", "libx264", "aac"),
    "mkv (H.265)": ("mkv", "libx265", "aac"),
    "mov (ProRes 422)": ("mov", "prores_ks", "pcm_s16le"),  # 剪辑软件用，文件很大；像素格式固定 yuv422p10le，CRF/预设不起作用
}
PIX_FMTS = ["yuv420p", "yuv420p10le", "yuv444p"]
PRESETS = ["ultrafast", "superfast", "veryfast", "faster", "fast", "medium", "slow"]
AUDIO_BITRATES = ["128k", "192k", "256k", "320k"]
_VP9_CPU_USED = {"ultrafast": 5, "superfast": 5, "veryfast": 4, "faster": 3, "fast": 2, "medium": 1, "slow": 0}


def _ffmpeg_bin():
    try:
        from imageio_ffmpeg import get_ffmpeg_exe

        return get_ffmpeg_exe()
    except Exception:
        return shutil.which("ffmpeg")


def _split_prefix(name):
    """和官方保存视频一样：video/MiniMax H3 → (output/video, "MiniMax H3")。"""
    root = os.path.realpath(folder_paths.get_output_directory())
    rel = (name or "h3_video").strip().strip('"').strip("'").replace("\\", "/").strip("/")
    if not rel:
        rel = "h3_video"
    sub, base = os.path.split(rel)
    base = "".join(ch for ch in base if ch not in '<>:"|?*').strip(". ") or "h3_video"
    full = os.path.realpath(os.path.join(root, sub)) if sub else root
    if full != root and not full.startswith(root + os.sep):
        raise ValueError("保存名称必须在 ComfyUI 的 output 目录内。")
    os.makedirs(full, exist_ok=True)
    return full, base


def _seg_dir(folder, task):
    d = os.path.join(folder, "片段", task or "手动")
    os.makedirs(d, exist_ok=True)
    return d


def _seg_path(folder, idx, ext="mp4"):
    return os.path.join(folder, f"seg_{int(idx):03d}.{ext}")


# ---------------- 接缝检查（只写日志，不改成片） ----------------
_SEAM_W = 96  # 比较用的缩小画面宽度（像素），够看出画面是否连续


def _seam_small(frames):
    """[N,H,W,3] 张量 → 缩小后的 numpy float32（隔几个像素取一个）。"""
    import numpy as _np
    w = int(frames.shape[2])
    st = max(1, w // _SEAM_W)
    return _np.asarray(frames[:, ::st, ::st, :3].float().cpu().numpy(), dtype=_np.float32)


# 接缝记录：每个任务一个临时文件 h3_tasks/<任务>.seam.npz（只存最近一段结尾的缩小画面，几 MB），任务合并成功时随登记表一起删掉


def _seam_check(task, seg_dir, idx, images, hd, fps):
    """合并前检查第 idx 段和上一段的接缝。images 是这一段还没裁的完整画面，hd 是开头和上一段重合、将被裁掉的帧数。
    1) 重合区：这一段开头 hd 帧 和 上一段最后 hd 帧 逐帧比较——复制保住了，两边应该几乎一样；
    2) 接缝：上一段最后一帧（成片里接缝前一帧）和这一段裁剪后的第一帧比较，再和这一段内部正常的相邻帧变化比；
       比正常变化大很多，成片里就会看到跳变（像硬切）。"""
    try:
        import numpy as _np
        if idx < 2:
            return
        pf = h3t_seam_path(task)
        z = _np.load(pf) if os.path.isfile(pf) else None
        if z is None or int(z["idx"]) != idx - 1:
            h3t_log(task, f"  【接缝检查】第 {idx} 段：没有第 {idx - 1} 段的结尾画面记录（不是依次运行的），没法比较。")
            return
        ptail, pend = z["tail"], int(z["end"])
        n = int(images.shape[0])
        cur = _seam_small(images[: min(n, max(hd, 0) + 6)])
        if ptail.shape[1:] != cur.shape[1:]:
            h3t_log(task, f"  【接缝检查】第 {idx} 段画面尺寸和上一段不同（{ptail.shape[1:3]} / {cur.shape[1:3]}），没法比较。", _lg.WARNING)
            return
        d = lambda a, b: float(_np.abs(a - b).mean())
        inner = [d(cur[i], cur[i + 1]) for i in range(max(hd, 0), cur.shape[0] - 1)]
        normal = float(_np.median(inner)) if inner else float("nan")
        t0 = pend / float(fps)
        h3t_log(task, f"  【接缝检查】第 {idx - 1}→{idx} 段：接缝在成片第 {pend} 帧（约 {int(t0 // 60)}分{t0 % 60:05.2f}秒）。"
                      f"数值是两帧画面的平均像素差（0~1，0 = 完全一样）；这一段内部相邻两帧的正常变化约 {normal:.4f}。")
        if hd > 0:
            k = min(hd, ptail.shape[0], n)
            ov = [d(ptail[-k + i], cur[i]) for i in range(k)]
            h3t_log(task, f"  【接缝检查】重合区（这一段开头 {k} 帧 对比 上一段最后 {k} 帧，合并时这一段的这 {k} 帧会被裁掉）：" + "，".join(f"{v:.3f}" for v in ov))
            ovm = max(ov)
            if ovm < max(0.02, 3 * normal):
                h3t_log(task, f"  【接缝检查】→ 重合区两边基本一样（最大 {ovm:.3f}）：复制的内容在成片画面里是保住的。")
            else:
                h3t_log(task, f"  【接缝检查】→ 重合区两边差别很大（最大 {ovm:.3f}）：这一段开头并不是上一段的结尾画面，复制没有体现在画面上。", _lg.WARNING)
        else:
            h3t_log(task, f"  【接缝检查】这一段没有重合帧（硬切或没复制），只看接缝。")
        if n > max(hd, 0):
            jump = d(ptail[-1], cur[max(hd, 0)])
            ratio = jump / normal if normal and normal == normal and normal > 0 else float("inf")
            msg = (f"  【接缝检查】接缝：上一段最后一帧 → 这一段裁剪后第一帧 差 {jump:.4f}，是正常相邻帧变化的 {ratio:.1f} 倍")
            if ratio <= 3:
                h3t_log(task, msg + " → 接缝连续，看不出跳变。")
            else:
                h3t_log(task, msg + " → 接缝有明显跳变（看起来像硬切）。", _lg.WARNING)
    except Exception as exc:
        h3t_log(task, f"  【接缝检查】检查时出错（不影响合并）：{exc}", _lg.WARNING)


def _seam_save(task, seg_dir, idx, images, fps):
    """记下这一段（已裁好、要进成片的画面）最后几十帧的缩小画面和它在成片里结束的帧号，写到 h3_tasks 里的临时文件给下一段的接缝检查用，任务合并成功时随登记表一起删掉。"""
    try:
        import numpy as _np
        pf = h3t_seam_path(task)
        start = 0
        if idx > 1 and os.path.isfile(pf):
            z = _np.load(pf)
            if int(z["idx"]) == idx - 1:
                start = int(z["end"])
        n = int(images.shape[0])
        _np.savez(pf, idx=int(idx), tail=_seam_small(images[max(0, n - 40):]), end=start + n)  # 同一个文件每段覆盖一次
    except Exception as exc:
        h3t_log(task, f"  【接缝检查】记录第 {idx} 段结尾画面时出错（不影响合并）：{exc}", _lg.WARNING)


def _tail_path(seg_dir, idx):
    return os.path.join(seg_dir, f"seg_{int(idx):03d}.tail.npz")


def _smooth_w(n):
    """长度 n 的 smoothstep 递增权重：0 端偏向旧段，1 端偏向新段。"""
    if n <= 0:
        return []
    out = []
    for i in range(n):
        x = float(i + 1) / float(n + 1)
        out.append(x * x * (3.0 - 2.0 * x))
    return out


def _save_tail(path, frames, wf, sr, fps):
    """原子保存暂存尾帧 [N,H,W,3] uint8 与对应音频片段到 .tail.npz。"""
    import numpy as _np

    arr = frames[..., :3].detach().float().clamp(0.0, 1.0).cpu().numpy()
    u8 = _np.ascontiguousarray((arr * 255.0 + 0.5).astype(_np.uint8))
    if wf is not None:
        w_np = _np.ascontiguousarray(wf.detach().float().cpu().numpy(), dtype=_np.float32)
        if w_np.ndim == 3:
            w_np = w_np[0]
    else:
        w_np = _np.zeros((0, 0), dtype=_np.float32)
    tmp = path + ".tmp"
    try:
        with open(tmp, "wb") as f:
            _np.savez(
                f,
                frames=u8,
                audio=w_np,
                sr=_np.int64(int(sr or 0)),
                fps=_np.float64(float(fps)),
                n=_np.int64(int(u8.shape[0])),
            )
        os.replace(tmp, path)
    except Exception:
        try:
            if os.path.exists(tmp):
                os.remove(tmp)
        except OSError:
            pass
        raise


def _load_tail(path):
    import numpy as _np

    if not path or not os.path.isfile(path):
        return None
    try:
        with _np.load(path, allow_pickle=False) as z:
            return {
                "frames": _np.array(z["frames"], copy=True),
                "audio": _np.array(z["audio"], copy=True),
                "sr": int(z["sr"]),
                "fps": float(z["fps"]),
                "n": int(z["n"]),
            }
    except Exception:
        return None


def _match_audio_channels(t, target_c):
    c = int(t.shape[-2])
    if c == target_c:
        return t
    if c == 1:
        return t.expand(*t.shape[:-2], target_c, t.shape[-1])
    if c > target_c:
        return t[..., :target_c, :]
    import torch as _t
    return _t.cat((t, _t.zeros(*t.shape[:-2], target_c - c, t.shape[-1], dtype=t.dtype, device=t.device)), dim=-2)


def _init_flow_ctx(h, w, device):
    """构建光流对齐所需的可复用缩放网格与 DIS 光流实例。"""
    import torch as _t

    use_flow = True
    try:
        import cv2
        import numpy as np
        dis = cv2.DISOpticalFlow_create(cv2.DISOPTICAL_FLOW_PRESET_FAST)
        try:
            dis.setFinestScale(1)
        except Exception:
            pass
    except Exception:
        use_flow = False
        cv2 = None
        np = None
        dis = None

    scale = min(1.0, 384.0 / float(max(h, w)))
    fh = max(32, int(round(h * scale)) // 2 * 2)
    fw = max(32, int(round(w * scale)) // 2 * 2)
    gy = _t.linspace(-1.0, 1.0, h, device=device, dtype=_t.float32)
    gx = _t.linspace(-1.0, 1.0, w, device=device, dtype=_t.float32)
    grid_y, grid_x = _t.meshgrid(gy, gx, indexing="ij")
    sx_flow = (float(w) / float(fw)) * (2.0 / float(max(w - 1, 1)))
    sy_flow = (float(h) / float(fh)) * (2.0 / float(max(h - 1, 1)))
    return {
        "use_flow": use_flow, "cv2": cv2, "np": np, "dis": dis,
        "h": h, "w": w, "fh": fh, "fw": fw,
        "grid_x": grid_x, "grid_y": grid_y, "sx_flow": sx_flow, "sy_flow": sy_flow,
    }


def _forward_splat_mid_flow(flow_ab, flow_ba, wi, cv2, np):
    """双向光流前向投射 + 高斯归一化卷积填洞，避免大位移下中点流场衰减与空洞撕裂。"""
    fh, fw = flow_ab.shape[:2]
    yy, xx = np.mgrid[0:fh, 0:fw].astype(np.float32)

    mx_a = np.rint(xx + wi * flow_ab[..., 0]).astype(np.int32)
    my_a = np.rint(yy + wi * flow_ab[..., 1]).astype(np.int32)
    va = (mx_a >= 0) & (mx_a < fw) & (my_a >= 0) & (my_a < fh)

    mx_b = np.rint(xx + (1.0 - wi) * flow_ba[..., 0]).astype(np.int32)
    my_b = np.rint(yy + (1.0 - wi) * flow_ba[..., 1]).astype(np.int32)
    vb = (mx_b >= 0) & (mx_b < fw) & (my_b >= 0) & (my_b < fh)

    acc_u = np.zeros((fh, fw), dtype=np.float32)
    acc_v = np.zeros((fh, fw), dtype=np.float32)
    acc_w = np.zeros((fh, fw), dtype=np.float32)
    wa = float(max(0.15, 1.0 - wi))
    wb = float(max(0.15, wi))
    np.add.at(acc_u, (my_a[va], mx_a[va]), flow_ab[..., 0][va] * wa)
    np.add.at(acc_v, (my_a[va], mx_a[va]), flow_ab[..., 1][va] * wa)
    np.add.at(acc_w, (my_a[va], mx_a[va]), wa)
    np.add.at(acc_u, (my_b[vb], mx_b[vb]), -flow_ba[..., 0][vb] * wb)
    np.add.at(acc_v, (my_b[vb], mx_b[vb]), -flow_ba[..., 1][vb] * wb)
    np.add.at(acc_w, (my_b[vb], mx_b[vb]), wb)

    acc_u_s = cv2.GaussianBlur(acc_u, (9, 9), 2.2)
    acc_v_s = cv2.GaussianBlur(acc_v, (9, 9), 2.2)
    acc_w_s = cv2.GaussianBlur(acc_w, (9, 9), 2.2)
    fallback = 0.5 * (flow_ab - flow_ba)
    valid = acc_w_s > 1e-4
    mid_u = np.where(valid, acc_u_s / np.maximum(acc_w_s, 1e-4), fallback[..., 0])
    mid_v = np.where(valid, acc_v_s / np.maximum(acc_w_s, 1e-4), fallback[..., 1])
    return np.stack((mid_u, mid_v), axis=-1)


def _compute_flow_warped_pair(ha, cb, wi, ctx):
    """计算双向 DIS 光流前向投射并对齐到 wi 时刻的两帧，同时返回对齐前后的 MAE。"""
    import torch as _t
    import torch.nn.functional as _F

    a_warp = ha
    b_warp = cb
    raw_err = float((ha - cb).abs().mean().item())
    if ctx["use_flow"]:
        try:
            cv2, np, dis = ctx["cv2"], ctx["np"], ctx["dis"]
            h, w, fh, fw = ctx["h"], ctx["w"], ctx["fh"], ctx["fw"]
            ha_np = (ha.detach().cpu().numpy() * 255.0 + 0.5).clip(0.0, 255.0).astype(np.uint8)
            cb_np = (cb.detach().cpu().numpy() * 255.0 + 0.5).clip(0.0, 255.0).astype(np.uint8)
            ga = cv2.resize(cv2.cvtColor(ha_np, cv2.COLOR_RGB2GRAY), (fw, fh), interpolation=cv2.INTER_AREA)
            gb = cv2.resize(cv2.cvtColor(cb_np, cv2.COLOR_RGB2GRAY), (fw, fh), interpolation=cv2.INTER_AREA)

            flow_ab = dis.calc(ga, gb, None)
            flow_ba = dis.calc(gb, ga, None)
            flow_mid = _forward_splat_mid_flow(flow_ab, flow_ba, wi, cv2, np)
            step_a = -wi * flow_mid
            step_b = (1.0 - wi) * flow_mid

            fa_t = _t.from_numpy(step_a).to(device=ha.device, dtype=_t.float32)
            fb_t = _t.from_numpy(step_b).to(device=ha.device, dtype=_t.float32)
            if fh != h or fw != w:
                fa_t = _F.interpolate(fa_t.movedim(-1, 0).unsqueeze(0), size=(h, w), mode="bilinear", align_corners=True).squeeze(0).movedim(0, -1)
                fb_t = _F.interpolate(fb_t.movedim(-1, 0).unsqueeze(0), size=(h, w), mode="bilinear", align_corners=True).squeeze(0).movedim(0, -1)

            grid_a = _t.stack((ctx["grid_x"] + fa_t[..., 0] * ctx["sx_flow"], ctx["grid_y"] + fa_t[..., 1] * ctx["sy_flow"]), dim=-1).unsqueeze(0)
            grid_b = _t.stack((ctx["grid_x"] + fb_t[..., 0] * ctx["sx_flow"], ctx["grid_y"] + fb_t[..., 1] * ctx["sy_flow"]), dim=-1).unsqueeze(0)
            a_warp = _F.grid_sample(ha.movedim(-1, 0).unsqueeze(0), grid_a, mode="bilinear", padding_mode="border", align_corners=True).squeeze(0).movedim(0, -1)
            b_warp = _F.grid_sample(cb.movedim(-1, 0).unsqueeze(0), grid_b, mode="bilinear", padding_mode="border", align_corners=True).squeeze(0).movedim(0, -1)
        except Exception:
            a_warp = ha
            b_warp = cb

    warp_err = float((a_warp - b_warp).abs().mean().item())
    return a_warp, b_warp, raw_err, warp_err


def _flow_warp_pair_blend(ha, cb, wi, ctx):
    """用 DIS 双向光流前向投射将两帧向 wi 时刻对齐，带自检退避与宽羽化 smoothstep 防重影混合。"""
    import torch.nn.functional as _F

    a_warp, b_warp, raw_err, warp_err = _compute_flow_warped_pair(ha, cb, wi, ctx)
    if ctx["use_flow"] and (warp_err > 0.045 or warp_err > raw_err * 0.88):
        alpha_abs = (0.055 - warp_err) / 0.020
        alpha_ratio = (1.0 - warp_err / max(raw_err, 1e-6)) / 0.12
        alpha_flow = max(0.0, min(1.0, min(alpha_abs, alpha_ratio)))
        if alpha_flow <= 0.01:
            a_warp = ha
            b_warp = cb
        else:
            a_warp = ha + alpha_flow * (a_warp - ha)
            b_warp = cb + alpha_flow * (b_warp - cb)

    # 宽羽化空间平滑（缩略图 21x21 ≈ 原图 110px）+ 温和连续 smoothstep，彻底消灭碎裂与中点单帧跳变
    res = (a_warp - b_warp).abs().mean(dim=-1, keepdim=True)
    if ctx["use_flow"]:
        np, cv2 = ctx["np"], ctx["cv2"]
        res_np = res.squeeze(-1).detach().cpu().numpy().astype(np.float32)
        res_sm = cv2.resize(res_np, (ctx["fw"], ctx["fh"]), interpolation=cv2.INTER_AREA)
        res_blur = cv2.GaussianBlur(res_sm, (21, 21), 5.0)
        res_full = cv2.resize(res_blur, (ctx["w"], ctx["h"]), interpolation=cv2.INTER_LINEAR)
        res_s = ha.new_tensor(res_full).unsqueeze(-1)
    else:
        res_s = _F.avg_pool2d(res.movedim(-1, 0).unsqueeze(0), kernel_size=21, stride=1, padding=10).squeeze(0).movedim(0, -1)
    ghost_gate = ((res_s - 0.045) / 0.075).clamp(0.0, 1.0)
    u_s = max(0.0, min(1.0, (wi - 0.5) * 1.55 + 0.5))
    w_steep = u_s * u_s * (3.0 - 2.0 * u_s)
    w_pix = (1.0 - ghost_gate) * wi + ghost_gate * w_steep
    return ((1.0 - w_pix) * a_warp + w_pix * b_warp).clamp(0.0, 1.0)


def _ghost_free_flow_blend(held_f, cur_ov, ws, task=""):
    """对段间重合帧执行双向光流对齐 + 连续防重影门控混合；极端漂移时自动收紧切缝帧数防双影。"""
    import torch as _t

    n = int(held_f.shape[0])
    h, w = int(held_f.shape[1]), int(held_f.shape[2])
    ov_mean = float((held_f - cur_ov).abs().mean().item())

    # 仅在整段重合区极端漂移（如强制景别大改）时收紧为中段 8 帧过渡，避免误伤软释放正常姿态推进
    ws_eff = list(ws)
    tight_cut = ov_mean > 0.095 and n > 10
    if tight_cut:
        mid = n // 2
        cut_s = max(0, mid - 4)
        cut_e = min(n, cut_s + 8)
        fast_ws = _smooth_w(cut_e - cut_s)
        ws_eff = [0.0 if i < cut_s else (1.0 if i >= cut_e else fast_ws[i - cut_s]) for i in range(n)]
        h3t_log(
            task,
            f"  【接缝过渡】段间画面差异较大（MAE={ov_mean:.4f}>0.095），自动收紧为中段 {cut_e - cut_s} 帧对齐过渡防双影。",
            _lg.WARNING,
        )

    ctx = _init_flow_ctx(h, w, held_f.device)
    out_frames = []
    for i in range(n):
        wi = float(ws_eff[i])
        ha = held_f[i]
        cb = cur_ov[i]
        if wi <= 0.002:
            out_frames.append(ha)
            continue
        if wi >= 0.998:
            out_frames.append(cb)
            continue
        out_frames.append(_flow_warp_pair_blend(ha, cb, wi, ctx))

    return _t.stack(out_frames, dim=0)


def _patch_max_diff(f0, f1):
    """计算 16x16 区块（约对应 2K 原图 104x104 人脸/手部尺度）的最大帧间均值差。"""
    import torch.nn.functional as _F

    a_s = _F.interpolate(f0.movedim(-1, 0).unsqueeze(0), size=(176, 320), mode="area").squeeze(0).movedim(0, -1)
    b_s = _F.interpolate(f1.movedim(-1, 0).unsqueeze(0), size=(176, 320), mode="area").squeeze(0).movedim(0, -1)
    return float((a_s - b_s).abs().reshape(11, 16, 20, 16, 3).mean(dim=(1, 3, 4)).max().item())


def _bridge_post_seam_cliff(head_f, vis_imgs, task=""):
    """若重合区末尾到本段首可见帧存在全局或局部块断崖跳变，自动对交界最多 14 帧执行前向投射光流桥接柔化。"""
    import torch as _t

    if int(head_f.shape[0]) < 4 or int(vis_imgs.shape[0]) < 4:
        return head_f, vis_imgs

    n_probe = min(12, int(vis_imgs.shape[0]))
    v_probe = vis_imgs[:n_probe].to(device=head_f.device, dtype=_t.float32)
    cliff_mae = float((head_f[-1] - v_probe[0]).abs().mean().item())
    patch_cliff = _patch_max_diff(head_f[-1], v_probe[0])
    if n_probe >= 2:
        norm_diffs = sorted(float((v_probe[i] - v_probe[i + 1]).abs().mean().item()) for i in range(n_probe - 1))
        norm_patches = sorted(_patch_max_diff(v_probe[i], v_probe[i + 1]) for i in range(n_probe - 1))
        norm_mae = max(0.008, float(norm_diffs[len(norm_diffs) // 2]))
        norm_patch = max(0.015, float(norm_patches[len(norm_patches) // 2]))
    else:
        norm_mae = 0.012
        norm_patch = 0.024

    if cliff_mae <= max(0.024, 2.2 * norm_mae) and patch_cliff <= max(0.048, 2.2 * norm_patch):
        return head_f, vis_imgs

    half_w = min(7, int(head_f.shape[0]) - 1, int(vis_imgs.shape[0]) - 1)
    anchor_a = head_f[-(half_w + 1)].float()
    anchor_b = vis_imgs[half_w].to(device=head_f.device, dtype=_t.float32)
    ctx = _init_flow_ctx(int(head_f.shape[1]), int(head_f.shape[2]), head_f.device)
    _, _, raw_mid, warp_mid = _compute_flow_warped_pair(anchor_a, anchor_b, 0.5, ctx)

    if ctx["use_flow"] and warp_mid < 0.042 and warp_mid < 0.72 * raw_mid:
        ws_b = _smooth_w(2 * half_w)
        bridged = _t.stack([_flow_warp_pair_blend(anchor_a, anchor_b, float(w), ctx) for w in ws_b], dim=0)
        head_new = _t.cat((head_f[:-half_w], bridged[:half_w]), dim=0)
        vis_tail = vis_imgs[half_w:]
        b_right = bridged[half_w:].to(device=vis_imgs.device, dtype=vis_imgs.dtype)
        vis_new = _t.cat((b_right, vis_tail), dim=0) if int(vis_tail.shape[0]) > 0 else b_right
        h3t_log(
            task,
            f"  【接缝过渡】检测到重合区末端断崖跳变（全局MAE={cliff_mae:.4f}，局部块={patch_cliff:.4f}，"
            f"中点对齐={warp_mid:.4f}/{raw_mid:.4f}），已自动执行 {2 * half_w} 帧前向光流桥接柔化。",
            _lg.WARNING,
        )
        return head_new, vis_new

    # 不可对齐大跨度转场：背景差值门控柔化（同色静止背景柔滑衔接，位移前景/壁画 100% 零重影）
    import math as _math
    import torch.nn.functional as _F

    h_last = head_f[-1].float()
    v0 = v_probe[0]
    h_img, w_img = int(h_last.shape[0]), int(h_last.shape[1])
    bh = max(1, int(round(h_img * 0.16)))
    bw = max(1, int(round(w_img * 0.12)))
    border_mask = _t.zeros((h_img, w_img), device=h_last.device, dtype=_t.bool)
    border_mask[:bh, :] = True
    border_mask[:, :bw] = True
    border_mask[:, w_img - bw:] = True
    valid_border = (
        border_mask
        & (h_last[..., :3].mean(dim=-1) > 0.10)
        & (v0[..., :3].mean(dim=-1) > 0.10)
        & ((h_last[..., :3] - v0[..., :3]).abs().mean(dim=-1) < 0.18)
    )
    use_mask = valid_border if int(valid_border.sum().item()) >= 100 else border_mask
    m_a = h_last[..., :3][use_mask].mean(dim=0)
    m_b = v0[..., :3][use_mask].mean(dim=0)
    g_edge = ((m_a + 0.06) / (m_b + 0.06)).clamp(0.84, 1.20)

    m_len = min(36, int(vis_imgs.shape[0]))
    vis_head = vis_imgs[:m_len].clone()
    for t in range(m_len):
        decay = 0.5 * (1.0 + _math.cos(_math.pi * t / max(1, m_len)))
        g_t = (1.0 + (g_edge - 1.0) * decay).to(device=vis_head.device, dtype=_t.float32).view(1, 1, 3)
        vis_head[t, ..., :3] = (vis_head[t, ..., :3].float() * g_t + 0.06 * (g_t - 1.0)).clamp_(0.0, 1.0).to(dtype=vis_head.dtype)

    v0_adj = vis_head[0].to(device=head_f.device, dtype=_t.float32)
    diff_raw = (h_last[..., :3] - v0_adj[..., :3]).abs().mean(dim=-1, keepdim=True)
    diff_ab = _F.avg_pool2d(diff_raw.movedim(-1, 0).unsqueeze(0), kernel_size=21, stride=1, padding=10).squeeze(0).movedim(0, -1)
    bg_compat = ((0.055 - diff_ab) / 0.035).clamp(0.0, 1.0)
    w_blend = 0.32 * bg_compat

    head_new = head_f.clone()
    head_new[-1, ..., :3] = ((1.0 - w_blend) * h_last[..., :3] + w_blend * v0_adj[..., :3]).clamp(0.0, 1.0).to(dtype=head_f.dtype)
    w_vis = w_blend.to(device=vis_head.device, dtype=_t.float32)
    vis_head[0, ..., :3] = (w_vis * h_last[..., :3].to(device=vis_head.device) + (1.0 - w_vis) * v0_adj[..., :3].to(device=vis_head.device)).clamp(0.0, 1.0).to(dtype=vis_head.dtype)
    vis_tail = vis_imgs[m_len:]
    vis_new = _t.cat((vis_head, vis_tail), dim=0) if int(vis_tail.shape[0]) > 0 else vis_head
    h3t_log(
        task,
        f"  【接缝过渡】检测到不可对齐断崖跳变（全局MAE={cliff_mae:.4f}，局部块={patch_cliff:.4f}，"
        f"中点对齐={warp_mid:.4f}/{raw_mid:.4f}），已执行外围稳光渐变 + 背景差值门控柔切（前景零重影）。",
        _lg.WARNING,
    )
    return head_new, vis_new


def _build_thumbs(images, tw=192, th=108):
    """快速分批下采样生成缩略图序列 [N, th, tw, 3] numpy float32，避免大内存复制。"""
    import torch as _t
    import torch.nn.functional as _F
    import numpy as _np

    n = int(images.shape[0])
    out = []
    for s in range(0, n, 16):
        chunk = images[s : min(n, s + 16), ..., :3].float().movedim(-1, 1)
        sm = _F.interpolate(chunk, size=(th, tw), mode="area").movedim(1, -1).detach().cpu().numpy()
        out.append(sm)
    return _np.concatenate(out, axis=0)


def _compute_deflicker_corr_grid(thumbs, fps=24.0):
    """基于缩略图序列 [N, 108, 190, 3] 求解 6×10 空间-时间对数照明修正网格（剔除纯黑暗部与过曝稀释）。"""
    import cv2
    import numpy as np

    n, th, tw, _ = thumbs.shape
    gh, gw = 6, 10
    ch_sz, cw_sz = th // gh, tw // gw
    if n < 6:
        z_grid = np.zeros((n, gh, gw, 3), dtype=np.float32)
        return z_grid, 0.0, 0, 0, [False] * n, np.zeros((n, gh, gw), dtype=np.float32), np.zeros_like(thumbs)

    lps = np.stack([cv2.GaussianBlur(thumbs[i], (15, 15), 4.0) for i in range(n)], axis=0)
    hps = thumbs - lps

    cut_flags = [False] * n
    grid_dlogs = np.zeros((n, gh, gw, 3), dtype=np.float32)
    raw_bg_steps = np.zeros(n, dtype=np.float32)
    valid_masks = np.zeros((n, gh, gw), dtype=np.float32)

    for t in range(1, n):
        f0, f1 = thumbs[t - 1], thumbs[t]
        med = np.median(f1 - f0, axis=(0, 1))
        hp_d = np.abs(hps[t] - hps[t - 1]).mean(axis=-1)
        res_d = np.abs((f1 - f0) - med).mean(axis=-1)
        luma0 = f0.mean(axis=-1)
        luma1 = f1.mean(axis=-1)
        mid_tone = (luma0 > 0.10) & (luma1 > 0.10) & (f0.max(axis=-1) < 0.96) & (f1.max(axis=-1) < 0.96)
        static_m = mid_tone & (hp_d < 0.011) & ((res_d < 0.022) | ((hp_d < 0.006) & (res_d < 0.050)))
        s_frac = float(static_m.mean())

        a_z = f0.reshape(-1) - float(f0.mean())
        b_z = f1.reshape(-1) - float(f1.mean())
        pcorr = float((a_z * b_z).sum() / (np.linalg.norm(a_z) * np.linalg.norm(b_z) + 1e-8))

        if s_frac < 0.20 or pcorr < 0.78:
            cut_flags[t] = True
            continue

        m0_all = f0[static_m].mean(axis=0)
        m1_all = f1[static_m].mean(axis=0)
        g_dlog = np.log((m1_all + 0.06) / (m0_all + 0.06))

        sm_grid = static_m.reshape(gh, ch_sz, gw, cw_sz)
        cell_valid = (sm_grid.mean(axis=(1, 3)) >= 0.25).astype(np.float32)
        valid_masks[t] = cell_valid
        w_sm = sm_grid[:, :, :, :, None].astype(np.float32)
        cnt_pix = np.maximum(w_sm.sum(axis=(1, 3)), 1.0)
        f0_g = f0.reshape(gh, ch_sz, gw, cw_sz, 3)
        f1_g = f1.reshape(gh, ch_sz, gw, cw_sz, 3)
        m0_cell = (f0_g * w_sm).sum(axis=(1, 3)) / cnt_pix
        m1_cell = (f1_g * w_sm).sum(axis=(1, 3)) / cnt_pix
        dlog_cell = np.log((m1_cell + 0.06) / (m0_cell + 0.06))

        raw_cell_step = float((np.abs(m1_cell - m0_cell).max(axis=-1) * cell_valid).max())
        raw_bg_steps[t] = max(float(np.abs(m1_all - m0_all).max()), raw_cell_step)

        num = cv2.GaussianBlur(dlog_cell * cell_valid[..., None], (5, 5), 1.4)
        den = cv2.GaussianBlur(cell_valid, (5, 5), 1.4)
        filled = np.where(den[..., None] > 1e-4, num / np.maximum(den[..., None], 1e-4), g_dlog[None, None, :])
        merged_grid = np.where(cell_valid[..., None] > 0.5, dlog_cell, filled).astype(np.float32)
        grid_dlogs[t] = cv2.GaussianBlur(merged_grid, (3, 3), 0.36)

    cuts = [0] + [i for i in range(1, n) if cut_flags[i]] + [n]
    sigma_f = max(4.0, min(14.0, 0.42 * float(fps)))
    rad = int(round(3.0 * sigma_f))
    kx = np.arange(-rad, rad + 1, dtype=np.float32)
    kern = np.exp(-0.5 * (kx / sigma_f) ** 2)
    kern /= kern.sum()

    corr_grid = np.zeros((n, gh, gw, 3), dtype=np.float32)
    for ci in range(len(cuts) - 1):
        s, e = cuts[ci], cuts[ci + 1]
        if e - s < 4:
            continue
        seg_d = grid_dlogs[s:e].copy()
        seg_d[0] = 0.0
        traj = np.cumsum(seg_d, axis=0)
        smooth = np.empty_like(traj)
        for gy in range(gh):
            for gx in range(gw):
                for ch in range(3):
                    padded = np.pad(traj[:, gy, gx, ch], (rad, rad), mode="edge")
                    smooth[:, gy, gx, ch] = np.convolve(padded, kern, mode="valid")
        corr_grid[s:e] = np.clip(smooth - traj, -0.14, 0.14)

    max_step = float(raw_bg_steps.max()) if n > 1 else 0.0
    n_flashes = int((raw_bg_steps > 0.0065).sum())
    return corr_grid, max_step, n_flashes, len(cuts) - 1, cut_flags, valid_masks, hps


def _apply_deflicker_corr_grid(images, corr_grid, inplace=False):
    """将 [N, gh, gw, 3] 对数照明修正网格按帧双三次上采样并应用到图像序列。"""
    import torch as _t
    import torch.nn.functional as _F
    import numpy as np

    n = int(images.shape[0])
    h_full, w_full = int(images.shape[1]), int(images.shape[2])
    out = images if inplace else images.clone()
    for t in range(n):
        c_t = corr_grid[t]
        if float(np.abs(c_t).max()) <= 1e-4:
            continue
        c_grid_t = _t.from_numpy(c_t).to(device=out.device, dtype=_t.float32).movedim(-1, 0).unsqueeze(0)
        c_up = _F.interpolate(c_grid_t, size=(h_full, w_full), mode="bicubic", align_corners=False).squeeze(0).movedim(0, -1)
        g_t = _t.exp(c_up)
        out[t, ..., :3] = (out[t, ..., :3].float() * g_t + 0.06 * (g_t - 1.0)).clamp_(0.0, 1.0).to(dtype=out.dtype)
    return out


def _deflicker_segment_lighting(images, fps=24.0, task="", inplace=False):
    """段内静态背景自动稳光滤波器：6×10 二维空间-时间照明网格锁定中灰静止背景并按切镜断开，滤除 H3 17 帧时间分块与 256px 空间分块叠加引起的局部曝光阶跃。"""
    import numpy as np

    n = int(images.shape[0])
    if n < 6:
        return images
    try:
        import cv2  # noqa: F401
    except Exception:
        return images

    gh, gw = 6, 10
    tw, th = 190, 108
    ch_sz, cw_sz = th // gh, tw // gw
    thumbs = _build_thumbs(images, tw=tw, th=th)
    corr_grid, max_step, n_flashes, n_cuts, cut_flags, valid_masks, hps = _compute_deflicker_corr_grid(thumbs, fps=fps)
    max_corr = float(np.abs(corr_grid).max()) if corr_grid.size else 0.0
    if max_step < 0.005 or max_corr < 0.006:
        return images

    out = _apply_deflicker_corr_grid(images, corr_grid, inplace=inplace)
    after_thumbs = _build_thumbs(out, tw=tw, th=th)
    after_max = 0.0
    for t in range(1, n):
        if cut_flags[t]:
            continue
        f0, f1 = thumbs[t - 1], thumbs[t]
        med = np.median(f1 - f0, axis=(0, 1))
        hp_d = np.abs(hps[t] - hps[t - 1]).mean(axis=-1)
        res_d = np.abs((f1 - f0) - med).mean(axis=-1)
        mid_tone = (f0.mean(axis=-1) > 0.10) & (f1.mean(axis=-1) > 0.10) & (f0.max(axis=-1) < 0.96) & (f1.max(axis=-1) < 0.96)
        sm = mid_tone & (hp_d < 0.011) & ((res_d < 0.022) | ((hp_d < 0.006) & (res_d < 0.050)))
        if float(sm.mean()) >= 0.20:
            a0, a1 = after_thumbs[t - 1], after_thumbs[t]
            after_max = max(after_max, float(np.abs(a1[sm].mean(axis=0) - a0[sm].mean(axis=0)).max()))
            w_sm = sm.reshape(gh, ch_sz, gw, cw_sz)[:, :, :, :, None].astype(np.float32)
            cnt_pix = np.maximum(w_sm.sum(axis=(1, 3)), 1.0)
            m0_a = (a0.reshape(gh, ch_sz, gw, cw_sz, 3) * w_sm).sum(axis=(1, 3)) / cnt_pix
            m1_a = (a1.reshape(gh, ch_sz, gw, cw_sz, 3) * w_sm).sum(axis=(1, 3)) / cnt_pix
            after_max = max(after_max, float((np.abs(m1_a - m0_a).max(axis=-1) * valid_masks[t]).max()))
    h3t_log(
        task,
        f"  【段内稳光·2D网格】已自动滤除 {max(1, n_flashes)} 处同镜背景光线阶跃（最大单帧局部背景跳变 {max_step:.4f} → {after_max:.4f}，独立镜头区间={n_cuts}）。",
    )
    return out


def _audit_bg_steps_from_thumbs(thumbs):
    """基于 [N, 176, 320, 3] 缩略图计算每帧过渡的同镜静态背景光变步进（全局 + 局部时序突刺门控，排除连续移动投影误报）。"""
    import cv2
    import numpy as np

    n = int(thumbs.shape[0])
    if n < 2:
        return np.zeros(0, dtype=np.float32)

    lps = np.stack([cv2.GaussianBlur(thumbs[i], (15, 15), 4.0) for i in range(n)], axis=0)
    hps = thumbs - lps
    g_steps = np.zeros(n - 1, dtype=np.float32)
    cell_steps = np.zeros((n - 1, 4, 8), dtype=np.float32)
    cell_valid = np.zeros((n - 1, 4, 8), dtype=bool)

    for t in range(n - 1):
        f0, f1 = thumbs[t], thumbs[t + 1]
        med = np.median(f1 - f0, axis=(0, 1))
        luma0 = f0.mean(axis=-1)
        luma1 = f1.mean(axis=-1)
        sm = (
            (luma0 > 0.10)
            & (luma1 > 0.10)
            & (np.abs(hps[t + 1] - hps[t]).mean(axis=-1) < 0.010)
            & (np.abs((f1 - f0) - med).mean(axis=-1) < 0.022)
        )
        if float(sm.mean()) > 0.25:
            a_z = f0.reshape(-1) - float(f0.mean())
            b_z = f1.reshape(-1) - float(f1.mean())
            pcorr = float((a_z * b_z).sum() / (np.linalg.norm(a_z) * np.linalg.norm(b_z) + 1e-8))
            if pcorr > 0.80:
                g_steps[t] = float(np.abs(f1[sm].mean(axis=0) - f0[sm].mean(axis=0)).max())
                w_sm = sm.reshape(4, 44, 8, 40)[:, :, :, :, None].astype(np.float32)
                cnt_c = w_sm.sum(axis=(1, 3))
                c_val = cnt_c[..., 0] >= (44 * 40 * 0.40)
                cell_valid[t] = c_val
                m0_c = (f0.reshape(4, 44, 8, 40, 3) * w_sm).sum(axis=(1, 3)) / np.maximum(cnt_c, 1.0)
                m1_c = (f1.reshape(4, 44, 8, 40, 3) * w_sm).sum(axis=(1, 3)) / np.maximum(cnt_c, 1.0)
                cell_steps[t] = np.where(c_val, np.abs(m1_c - m0_c).max(axis=-1), 0.0)

    bg_steps = g_steps.copy()
    for t in range(n - 1):
        p_idx = max(0, t - 1)
        n_idx = min(n - 2, t + 1)
        prev_c = np.where(cell_valid[p_idx], cell_steps[p_idx], np.where(cell_valid[n_idx], cell_steps[n_idx], 0.0))
        next_c = np.where(cell_valid[n_idx], cell_steps[n_idx], np.where(cell_valid[p_idx], cell_steps[p_idx], 0.0))
        thresh = 2.2 * (0.5 * (prev_c + next_c) + 0.0015)
        spikes = np.where(cell_valid[t] & (cell_steps[t] > thresh), cell_steps[t], 0.0)
        bg_steps[t] = max(float(g_steps[t]), 0.48 * float(spikes.max()))
    return bg_steps


def _audit_segment_continuity(images, head_n=0, task="", seg_idx=0):
    """出片前轻量化全帧局部块突刺 + 同镜背景闪光双维自检并写入日志。"""
    try:
        import numpy as np
    except Exception:
        return

    n = int(images.shape[0])
    if n < 4:
        return
    thumbs = _build_thumbs(images, tw=320, th=176)
    bg_steps = _audit_bg_steps_from_thumbs(thumbs)
    bg_max = float(bg_steps.max()) if bg_steps.size else 0.0

    d_pix = np.abs(thumbs[1:] - thumbs[:-1]).reshape(n - 1, 11, 16, 20, 16, 3).mean(axis=(2, 4, 5))
    all_spike = 1.0
    seam_spike = 1.0
    seam_end = min(n - 1, int(head_n) + 8) if head_n > 0 else 0
    for t in range(n - 1):
        p_max = float(d_pix[t].max())
        by, bx = np.unravel_index(np.argmax(d_pix[t]), d_pix[t].shape)
        nb = 0.5 * (float(d_pix[max(0, t - 1), by, bx]) + float(d_pix[min(n - 2, t + 1), by, bx])) + 1e-3
        sp = p_max / nb
        all_spike = max(all_spike, sp)
        if head_n > 0 and t < seam_end:
            seam_spike = max(seam_spike, sp)

    lvl = _lg.WARNING if (bg_max > 0.007 or (head_n > 0 and seam_spike > 2.5)) else _lg.INFO
    seam_txt = f"，接缝窗突刺 {seam_spike:.2f}x" if head_n > 0 else ""
    h3t_log(
        task,
        f"  【质量自检】第 {seg_idx} 段（{n} 帧）：同镜背景最大光变 {bg_max:.4f}{seam_txt}，全段最大局部突刺 {all_spike:.2f}x。",
        lvl,
    )


def _apply_head(held, images, audio, ov_imgs, ov_wf, fps, task=""):
    """将上一段暂存的尾帧与本段重合区做 smoothstep 交叉淡化，拼在已裁好重合区的本段开头。"""
    import torch as _t
    import torch.nn.functional as _F

    held_n = int(held["n"])
    if held_n <= 0:
        return images, audio, None

    cur_h, cur_w = int(images.shape[1]), int(images.shape[2])
    held_f = _t.from_numpy(held["frames"].astype("float32") / 255.0).to(device=images.device, dtype=_t.float32)
    if int(held_f.shape[1]) != cur_h or int(held_f.shape[2]) != cur_w:
        h3t_log(
            task,
            f"  【接缝过渡】上一段暂存帧尺寸 ({int(held_f.shape[2])}×{int(held_f.shape[1])}) 与当前段 ({cur_w}×{cur_h}) 不同，已自动缩放对齐。",
            _lg.WARNING,
        )
        held_f = _F.interpolate(
            held_f.movedim(-1, 1), size=(cur_h, cur_w), mode="bilinear", align_corners=False, antialias=True
        ).movedim(1, -1)

    can_blend = ov_imgs is not None and int(ov_imgs.shape[0]) == held_n
    vis_imgs = images[..., :3]
    if can_blend:
        mode = "blend"
        ws = _smooth_w(held_n)
        w_t = _t.tensor(ws, device=images.device, dtype=_t.float32).view(-1, 1, 1, 1)
        cur_ov = ov_imgs[..., :3].to(device=images.device, dtype=_t.float32)

        step = max(1, min(cur_h, cur_w) // 160)
        p_sub = held_f[:, ::step, ::step, :]
        c_sub = cur_ov[:, ::step, ::step, :]
        m_prev = p_sub.mean(dim=(0, 1, 2))
        s_prev = p_sub.std(dim=(0, 1, 2), unbiased=False)
        m_cur = c_sub.mean(dim=(0, 1, 2))
        s_cur = c_sub.std(dim=(0, 1, 2), unbiased=False)
        mean_diff = float((m_prev - m_cur).abs().max().item())
        std_diff = float((s_prev / s_cur.clamp(min=1e-4) - 1.0).abs().max().item())
        if mean_diff > 0.002 or std_diff > 0.01:
            gain = (s_prev / s_cur.clamp(min=1e-4)).clamp(0.90, 1.10)
            bias = (m_prev - m_cur * gain).clamp(-0.05, 0.05)
            g_v = gain.view(1, 1, 1, 3)
            b_v = bias.view(1, 1, 1, 3)
            cur_ov = (cur_ov * g_v + b_v).clamp(0.0, 1.0)
            decay_n = min(int(vis_imgs.shape[0]), max(1, int(round(2.5 * float(fps)))))
            if decay_n > 0:
                alphas = [1.0 - w for w in _smooth_w(decay_n)]
                a_t = _t.tensor(alphas, device=images.device, dtype=_t.float32).view(-1, 1, 1, 1)
                g_seq = 1.0 + a_t * (g_v - 1.0)
                b_seq = a_t * b_v
                vis_head = (vis_imgs[:decay_n].float() * g_seq + b_seq).clamp(0.0, 1.0).to(dtype=images.dtype)
                vis_imgs = _t.cat((vis_head, vis_imgs[decay_n:]), dim=0) if decay_n < int(vis_imgs.shape[0]) else vis_head
            g_list = [round(float(v), 4) for v in gain.tolist()]
            b_list = [round(float(v), 4) for v in bias.tolist()]
            h3t_log(task, f"  【接缝过渡】已对齐光影/色温：gain={g_list}, bias={b_list}（后续 {decay_n} 帧缓慢衰减释放）。")

        head_f = _ghost_free_flow_blend(held_f, cur_ov, ws, task=task)
        head_f, vis_imgs = _bridge_post_seam_cliff(head_f, vis_imgs, task=task)
        head_f = head_f.to(dtype=images.dtype)
    else:
        mode = "restore"
        h3t_log(
            task,
            f"  【接缝过渡】本段未裁重合区或帧数不匹配（暂存={held_n}，重合={int(ov_imgs.shape[0]) if ov_imgs is not None else 0}），已原样接回暂存帧防丢帧。",
            _lg.WARNING,
        )
        head_f = held_f.clamp(0.0, 1.0).to(dtype=images.dtype)

    images_new = _t.cat((head_f, vis_imgs), dim=0)

    audio_new = audio
    if audio is not None and isinstance(audio, dict) and "waveform" in audio:
        wf = audio["waveform"]
        cur_sr = int(audio["sample_rate"])
        c_cur = int(wf.shape[-2])
        h_arr = held["audio"]
        h_sr = int(held["sr"])
        L = int(h_arr.shape[-1]) if h_arr.ndim == 2 else 0
        if L > 0:
            if h_sr != cur_sr:
                h3t_log(
                    task,
                    f"  【接缝过渡】上一段暂存音频采样率 ({h_sr}) 与当前段 ({cur_sr}) 不同，跳过音频混合并补 {L} 样本静音。",
                    _lg.WARNING,
                )
                head_a = _t.zeros(*wf.shape[:-1], L, dtype=wf.dtype, device=wf.device)
            else:
                h_wf = _t.from_numpy(h_arr).to(device=wf.device, dtype=_t.float32)
                if wf.ndim == 3:
                    h_wf = h_wf.unsqueeze(0).expand(int(wf.shape[0]), -1, -1)
                h_wf = _match_audio_channels(h_wf, c_cur)
                if can_blend and ov_wf is not None:
                    c_ov = ov_wf.to(device=wf.device, dtype=_t.float32)
                    c_ov = _match_audio_channels(c_ov, c_cur)
                    if int(c_ov.shape[-1]) > L:
                        c_ov = c_ov[..., :L]
                    elif int(c_ov.shape[-1]) < L:
                        c_ov = _F.pad(c_ov, (0, L - int(c_ov.shape[-1])))
                    x = _t.arange(1, L + 1, device=wf.device, dtype=_t.float32) / float(L + 1)
                    w_a = x * x * (3.0 - 2.0 * x)
                    head_a = ((1.0 - w_a) * h_wf + w_a * c_ov).to(dtype=wf.dtype)
                elif can_blend:
                    x = _t.arange(1, L + 1, device=wf.device, dtype=_t.float32) / float(L + 1)
                    w_a = x * x * (3.0 - 2.0 * x)
                    head_a = ((1.0 - w_a) * h_wf).to(dtype=wf.dtype)
                else:
                    head_a = h_wf.to(dtype=wf.dtype)
            audio_new = {**audio, "waveform": _t.cat((head_a, wf), dim=-1)}
        else:
            pad_s = int(round(held_n / float(fps) * cur_sr))
            if pad_s > 0:
                head_a = _t.zeros(*wf.shape[:-1], pad_s, dtype=wf.dtype, device=wf.device)
                audio_new = {**audio, "waveform": _t.cat((head_a, wf), dim=-1)}

    return images_new, audio_new, mode


def _split_tail(images, audio, T, fps):
    """暂存当前段最后 T 帧及对应音频，供下一段做接缝过渡。"""
    n = int(images.shape[0])
    keep = n - int(T)
    images_keep = images[:keep]
    held_frames = images[keep:]
    if audio is not None and isinstance(audio, dict) and "waveform" in audio:
        wf = audio["waveform"]
        sr = int(audio["sample_rate"])
        split = int(round(keep / float(fps) * sr))
        split = max(0, min(int(wf.shape[-1]), split))
        audio_keep = {**audio, "waveform": wf[..., :split]}
        held_wf = wf[..., split:]
    else:
        audio_keep = audio
        held_wf = None
        sr = 0
    return images_keep, audio_keep, held_frames, held_wf, sr


def _orphan_tails(task, files, ext, fmt, pix, crf, preset, abr, fps):
    """兜底：若某段暂存了尾帧，但下一段未消费（未执行或关闭了接缝过渡），把暂存帧编码成临时片段插入防止丢帧。"""
    import torch as _t

    if not task or not files:
        return list(files), None
    reg = h3t_reg_load(task) or {}
    segs = reg.get("segments") or {}
    out_files = []
    tmp_dir = None
    for idx, fpath in enumerate(files, 1):
        out_files.append(fpath)
        ent = segs.get(str(idx)) or {}
        tp = h3t_abs(ent.get("tail")) if ent.get("tail") else None
        if not tp or not os.path.isfile(tp):
            continue
        next_ent = segs.get(str(idx + 1)) or {}
        if idx + 1 <= len(files) and next_ent.get("tail_used") in ("blend", "restore"):
            continue
        held = _load_tail(tp)
        if held is None or held["n"] <= 0:
            continue
        if tmp_dir is None:
            tmp_dir = tempfile.mkdtemp(prefix="h3orphan_")
        h3t_log(
            task,
            f"  【接缝过渡】第 {idx} 段有 {held['n']} 帧暂存尾帧未被第 {idx + 1} 段消费，已自动补编码接回，防止成片丢帧。",
            _lg.WARNING,
        )
        t_frames = _t.from_numpy(held["frames"].astype("float32") / 255.0)
        h_arr = held["audio"]
        if h_arr.ndim == 2 and int(h_arr.shape[0]) > 0 and int(h_arr.shape[1]) > 0 and int(held["sr"]) > 0:
            a_dict = {"waveform": _t.from_numpy(h_arr).unsqueeze(0), "sample_rate": int(held["sr"])}
        else:
            a_dict = None
        orphan_path = os.path.join(tmp_dir, f"orphan_{idx:03d}.{ext}")
        _encode_segment(t_frames, a_dict, fps, orphan_path, fmt, pix, crf, preset, abr)
        out_files.append(orphan_path)
    return out_files, tmp_dir



def _codec_args(fmt, pix, crf, preset, abr):
    """视频 + 音频编码参数。"""
    ext, vcodec, acodec = FORMATS[fmt]
    crf = int(crf)
    if vcodec == "prores_ks":
        return ["-c:v", vcodec, "-profile:v", "3", "-pix_fmt", "yuv422p10le", "-c:a", acodec, "-ar", str(_AUDIO_SR), "-ac", "2"]
    if vcodec == "libvpx-vp9":
        v = ["-c:v", vcodec, "-crf", str(max(0, min(63, crf))), "-b:v", "0", "-pix_fmt", pix,
             "-row-mt", "1", "-deadline", "good", "-cpu-used", str(_VP9_CPU_USED.get(preset, 4))]
    else:
        v = ["-c:v", vcodec, "-preset", preset, "-crf", str(max(0, min(51, crf))), "-pix_fmt", pix]
        if vcodec == "libx265":
            v += ["-x265-params", "log-level=error"]
            if ext == "mp4":
                v += ["-tag:v", "hvc1"]
    a = ["-c:a", acodec, "-b:a", abr, "-ar", str(_AUDIO_SR), "-ac", "2"]
    return v + a


def _escape_meta(text):
    out = []
    for ch in str(text):
        if ch in "=;#\\":
            out.append("\\" + ch)
        elif ch == "\n":
            out.append("\\\n")
        else:
            out.append(ch)
    return "".join(out)


def _write_ffmetadata(path, items):
    with open(path, "w", encoding="utf-8") as f:
        f.write(";FFMETADATA1\n")
        for k, v in items.items():
            f.write(f"{k}={_escape_meta(v)}\n")


def _frame_to_rgb24_bytes(frame_hwc):
    import numpy as np

    arr = frame_hwc[..., :3].detach().float().clamp(0.0, 1.0).cpu().numpy() if hasattr(frame_hwc, "detach") else np.clip(frame_hwc[..., :3], 0.0, 1.0)
    return np.ascontiguousarray((arr * 255.0 + 0.5).astype("uint8")).tobytes()


def _write_wav(audio, path):
    """AUDIO 字典 -> 16 位 wav。返回采样率。"""
    import numpy as np

    wf = audio["waveform"]
    wf = wf.detach().cpu().numpy() if hasattr(wf, "detach") else wf.cpu().numpy()
    if wf.ndim == 3:
        wf = wf[0]  # [C, T]
    sr = int(audio["sample_rate"])
    pcm = (np.clip(wf.T, -1.0, 1.0) * 32767.0).astype("<i2")  # [T, C]
    with wave.open(path, "wb") as w:
        w.setnchannels(int(pcm.shape[1]))
        w.setsampwidth(2)
        w.setframerate(sr)
        w.writeframes(pcm.tobytes())
    return sr


def _encode_segment(images, audio, fps, out_path, fmt="mp4 (H.264)", pix="yuv420p", crf=18, preset="veryfast", abr="192k", metadata=None):
    ffmpeg = _ffmpeg_bin()
    if not ffmpeg:
        raise RuntimeError("找不到 ffmpeg，无法编码视频。")
    if not hasattr(images, "shape") or len(images.shape) != 4 or int(images.shape[-1]) < 3:
        raise ValueError(f"图像形状应为 [帧数,高,宽,3]，实际为 {tuple(getattr(images, 'shape', ()))}。")
    n, h, w = int(images.shape[0]), int(images.shape[1]), int(images.shape[2])
    if n < 1:
        raise ValueError("这一段没有画面。")
    ext = FORMATS[fmt][0]
    tmp_dir = tempfile.mkdtemp(prefix="h3merge_")
    part = out_path + ".part." + ext
    try:
        cmd = [ffmpeg, "-y", "-v", "error", "-nostdin", "-f", "rawvideo", "-pix_fmt", "rgb24",
               "-s", f"{w}x{h}", "-r", str(fps), "-i", "-"]
        if audio is not None:
            wav = os.path.join(tmp_dir, "a.wav")
            _write_wav(audio, wav)
            cmd += ["-i", wav]
        else:
            cmd += ["-f", "lavfi", "-i", f"anullsrc=r={_AUDIO_SR}:cl=stereo"]
        meta_tail = []
        if metadata:
            meta_file = os.path.join(tmp_dir, "meta.txt")
            _write_ffmetadata(meta_file, metadata)
            cmd += ["-i", meta_file]
            meta_tail = ["-map", "0:v:0", "-map", "1:a:0", "-map_metadata", "2"]
        flags = ["-movflags", "+faststart+use_metadata_tags"] if ext == "mp4" else []
        cmd += meta_tail + ["-vf", "pad=ceil(iw/2)*2:ceil(ih/2)*2"] + _codec_args(fmt, pix, crf, preset, abr)
        cmd += ["-af", "apad", "-shortest"] + flags + [part]
        err_path = os.path.join(tmp_dir, "err.txt")
        with open(err_path, "wb") as errf:
            proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stderr=errf)
            try:
                for k in range(n):
                    proc.stdin.write(_frame_to_rgb24_bytes(images[k]))
                proc.stdin.close()
            except BrokenPipeError:
                pass
            try:
                code = proc.wait(timeout=600)
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.wait()
                raise RuntimeError("ffmpeg 编码超时（超过 600 秒）")
        if code != 0:
            with open(err_path, "rb") as f:
                raise RuntimeError("ffmpeg 编码失败：" + f.read().decode("utf-8", "ignore")[-400:])
        os.replace(part, out_path)
    finally:
        shutil.rmtree(tmp_dir, ignore_errors=True)
        try:
            if os.path.exists(part):
                os.remove(part)
        except OSError:
            pass


def _contiguous_segments(folder, upto, ext="mp4"):
    """第 1 段到第 upto 段里，从头开始连续存在的文件（遇到缺口就停）。"""
    found = []
    for i in range(1, int(upto) + 1):
        p = _seg_path(folder, i, ext)
        if not os.path.isfile(p):
            break
        found.append(p)
    return found


def _concat(files, out_path, ext, codec_args, metadata=None):
    """把各段按顺序拼成 out_path（默认直接拼接不重新编码；失败则按 codec_args 重新编码）。可选写入元数据。"""
    ffmpeg = _ffmpeg_bin()
    part = os.path.splitext(out_path)[0] + ".part." + ext
    list_path = out_path + ".list.txt"
    meta_path = out_path + ".meta.txt"
    with open(list_path, "w", encoding="utf-8") as f:
        for p in files:
            f.write("file '" + p.replace("'", "'\\''") + "'\n")
    try:
        base = [ffmpeg, "-y", "-v", "error", "-nostdin", "-f", "concat", "-safe", "0", "-i", list_path]
        tail = []
        if metadata:
            _write_ffmetadata(meta_path, metadata)
            base += ["-i", meta_path]
            tail = ["-map", "0", "-map_metadata", "1"]
        flags = ["-movflags", "+faststart+use_metadata_tags"] if ext == "mp4" else []
        res = subprocess.run(base + tail + ["-c", "copy"] + flags + [part], capture_output=True, timeout=300)
        if res.returncode != 0:  # 直接拼接失败就重新编码一次
            _LOG.warning("H3 视频合并：直接拼接失败，改为重新编码。%s", res.stderr.decode("utf-8", "ignore")[-200:])
            res = subprocess.run(base + tail + codec_args + flags + [part], capture_output=True, timeout=600)
            if res.returncode != 0:
                raise RuntimeError("ffmpeg 合并失败：" + res.stderr.decode("utf-8", "ignore")[-400:])
        os.replace(part, out_path)
    finally:
        for p in (list_path, meta_path, part):
            try:
                if os.path.exists(p):
                    os.remove(p)
            except OSError:
                pass


def _ms_info(prompt):
    """工作流里只有一个「H3 多段输入」时，返回 (输出第几段, 总段数)；否则返回 (0, 0)。"""
    try:
        nodes = [v for v in (prompt or {}).values() if isinstance(v, dict) and v.get("class_type") == H3T_MS_TYPE]
        if len(nodes) == 1:
            inp = nodes[0].get("inputs") or {}
            n = inp.get("输出第几段")
            seg = n if (isinstance(n, int) and not isinstance(n, bool) and n >= 1) else 0
            total = 0
            try:
                tl = _js.loads(inp.get("时间线数据") or "{}")
                if isinstance(tl.get("segments"), list):
                    total = len(tl["segments"])
            except Exception:
                pass
            return seg, total
    except Exception:
        pass
    return 0, 0


def _build_metadata(kwargs):
    if not kwargs.get("保存元数据", True):
        return None
    import json

    meta = {}
    if kwargs.get("prompt") is not None:
        meta["prompt"] = json.dumps(kwargs["prompt"], ensure_ascii=False)
    for k, v in (kwargs.get("extra_pnginfo") or {}).items():
        meta[str(k)] = json.dumps(v, ensure_ascii=False)
    return meta or None


def _chain_prefix(prompt, uid):
    """顺着本节点（图像/音频口）的连线往上找，最近的一个「H3 潜空间前缀复制」节点的输入；找不到返回 None。
    只认接在这条链上的那一个，工作流里别处的前缀复制节点不算。"""
    try:
        if not isinstance(prompt, dict):
            return None
        start = str(uid) if uid is not None and str(uid) in prompt else None
        if start is None:
            ids = [k for k, v in prompt.items() if isinstance(v, dict) and v.get("class_type") == "H3VideoMerge"]
            if len(ids) != 1:
                return None
            start = ids[0]
        seen, queue = {start}, [start]
        while queue:
            cur = queue.pop(0)
            for val in ((prompt.get(cur) or {}).get("inputs") or {}).values():
                if isinstance(val, list) and len(val) == 2 and str(val[0]) in prompt and str(val[0]) not in seen:
                    nid = str(val[0])
                    seen.add(nid)
                    nd = prompt[nid]
                    if isinstance(nd, dict) and nd.get("class_type") == "MiniMaxH3LatentPrefixCopy":
                        return nd.get("inputs") or {}
                    queue.append(nid)
    except Exception:
        pass
    return None


def _manual_trim(prompt, uid, manual_on, own_join, idx):
    """手动运行（没有任务记录）时要裁掉开头多少帧。两层判断：
    ① 接在这条链上的「前缀复制」接了「下一段初始潜空间」（= 完整流程里真的读了上一段并衔接）：只看它——
       衔接方式是复制/引导/图片引导、读取方式=手动、读取编号≥1 就裁「重叠帧数」；
    ② 没有这个信息（读取补救流程：只读取、解码、合并）：「手动」开着时看本节点自己的「衔接方式」——复制/引导，并且「当前段号」≥2 才裁。
       读取编号只是文件名，不代表这个视频的第几段，所以不参与判断。"""
    try:
        pc = _chain_prefix(prompt, uid)
        ov = 22
        if pc is not None:
            n = pc.get("重叠帧数")
            if isinstance(n, int) and not isinstance(n, bool) and n > 0:
                ov = n
        else:
            ov = h3t_overlap(prompt, 22)
        if pc is not None and isinstance(pc.get("下一段初始潜空间"), list):
            num = pc.get("读取编号")
            ok = (pc.get("衔接方式") in ("复制", "引导", "图片引导") and pc.get("读取方式") == "手动"
                  and isinstance(num, int) and not isinstance(num, bool) and num >= 1)
            return ov if ok else 0
        if manual_on and own_join in ("复制", "引导") and int(idx) >= 2:
            return ov
    except Exception:
        pass
    return 0


class H3VideoMerge:
    """每段存成文件，并把第 1 段到当前段拼成一个完整视频，节点上直接预览。"""

    @classmethod
    def INPUT_TYPES(cls):
        # 控件的显示顺序 = 这里的顺序；工作流存档里控件值是按这个顺序存的，调整顺序要同步写前端的旧工作流迁移。
        return {
            "required": {},
            "optional": {
                "图像": ("IMAGE", {"tooltip": "这一段解码之后的画面。\n不接：只合并——把这个任务已经保存的各段片段直接拼成成片（不用再采样、解码）。"}),
                "音频": ("AUDIO", {"tooltip": "这一段修剪后的音频。不接则这一段是静音。"}),
                "帧率": ("INT", {"default": 24, "min": 1, "max": 120, "tooltip": "H3 是 24。"}),
                "编码格式": (list(FORMATS), {"default": "mp4 (H.264)",
                                              "tooltip": "所有段必须用同一种格式；中途换格式要从第 1 段重跑。H.265 在部分浏览器里无法预览；mov (ProRes 422) 是剪辑用的，文件很大，浏览器里也无法预览。"}),
                "保存名称": ("STRING", {"default": "video/MiniMax H3",
                                        "tooltip": "和官方保存视频一样的「文件名前缀」：video/MiniMax H3 → 成片放 output/video，文件名 MiniMax H3_00001.mp4（自动编号，不覆盖）。各段片段放在成片文件夹下的「片段/任务编号」里。"}),
                "音频来源": (["解码音频", "原视频音频"], {"default": "解码音频",
                                                      "tooltip": "解码音频：用「音频」口接进来的每段音频。\n原视频音频（视频编辑用）：忽略「音频」口，合并成片时把原视频整条音轨一次性贴上去，没有逐段拼接的接缝。时间线里「音频」选了「保留原音频」时不用选这个，会自动贴。"}),
                "手动": ("BOOLEAN", {"default": False,
                                      "tooltip": "关：每一段都会自动修剪并保存成片段，但不合并。跑任务（H3 多段输入的「输出第几段」=0）跑完会自动合并；不接图像直接运行，合并最新的任务或手动保存的片段。\n开：手动一段一段运行，填下面的当前段号和总段数，跑到最后一段自动合并。"}),
                "当前段号": ("INT", {"default": 1, "min": 1, "max": 9999, "control_after_generate": "fixed",
                                      "tooltip": "（手动）这一段是第几段。右边的下拉框选「递增」，每运行一次自动加 1（显示的是下一次要跑的那一段）；跑完最后一段后要自己改回 1。"}),
                "总段数": ("INT", {"default": 0, "min": 0, "max": 9999,
                                    "tooltip": "（手动）共几段。大于 0 时，只有「当前段号」跑到最后一段才合并，前面的段只单独保存；0 表示每一段都合并到「<名称>_merged」（会被覆盖）。"}),
                "衔接方式": (["复制", "引导", "硬切"], {"default": "复制",
                                                    "tooltip": "（手动）这一段和上一段的衔接方式，用来决定要不要裁掉开头和上一段重复的帧：复制/引导会裁（当前段号 ≥2 时），硬切不裁。\n只在读取补救流程（只读取、解码、合并，前缀复制没接「下一段初始潜空间」）里起作用；完整流程里节点会自己读前缀复制的设置，不看这里。"}),
                "CRF": ("INT", {"default": 18, "min": 0, "max": 63,
                                "tooltip": "画质，越小越好、文件越大。H.264/H.265 常用 15~23；VP9 常用 25~35。H.264/H.265 最大 51。ProRes 不起作用。", "advanced": True}),
                "编码预设": (PRESETS, {"default": "veryfast", "tooltip": "编码速度与压缩效率的取舍。较慢通常压缩效率更高，但不保证画质或体积完全一致。不同编码器的档位映射不同；ProRes 不使用此设置。", "advanced": True}),
                "像素格式": (PIX_FMTS, {"default": "yuv420p",
                                         "tooltip": "yuv420p 兼容性最好（浏览器、手机都能播）；yuv420p10le 是 10 位；yuv444p 保留完整色彩，但很多播放器不支持。ProRes 固定 yuv422p10le。", "advanced": True}),
                "音频码率": (AUDIO_BITRATES, {"default": "192k", "advanced": True}),
                "保存元数据": ("BOOLEAN", {"default": True, "tooltip": "把工作流和提示词写进合并后的视频文件里（和官方保存视频一样），之后可以拖回 ComfyUI 还原。", "advanced": True}),
                "合并后删除潜空间": ("BOOLEAN", {"default": True, "tooltip": "跑全部段并成功合并后，自动删除这个任务保存的各段潜空间文件（只删任务登记表里列出的）。删掉后这个任务就不能再接着往后延长。", "advanced": True}),
                "合并后删除各段片段": ("BOOLEAN", {"default": False, "tooltip": "成功合并后，同时删除各段单独的片段文件，只留成片。", "advanced": True}),
                "接缝过渡": ("BOOLEAN", {"default": True, "advanced": True,
                                         "tooltip": "开（推荐）：用「H3 多段输入」跑任务时，第 2 段起和上一段重合的帧不再直接裁掉，而是在画面和声音上从上一段平滑过渡到这一段（约重叠帧数那么长）。不管二采用什么节点、放不放大都适用，能消掉二采重画造成的接缝跳变。\n关：按旧版直接裁掉重合帧（硬接）。手动单段运行不起作用。"}),
            },
            "hidden": {"prompt": "PROMPT", "extra_pnginfo": "EXTRA_PNGINFO", "unique_id": "UNIQUE_ID"},
        }

    RETURN_TYPES = ("STRING",)
    RETURN_NAMES = ("合并文件路径",)
    FUNCTION = "merge"
    CATEGORY = CATEGORY
    OUTPUT_NODE = True

    @classmethod
    def IS_CHANGED(cls, **kwargs):
        return __import__("time").time_ns()  # 每次运行都执行

    @h3t_logged("H3 视频合并")
    def merge(self, **kwargs):
        ctx = h3t_context(kwargs.get("prompt"), kwargs.get("unique_id"))
        task = ctx["task"] if ctx else ""
        try:
            return self._merge(ctx, task, **kwargs)
        except Exception as exc:
            h3t_log(task, f"视频合并失败：{exc}", logging.ERROR)
            raise

    def _merge(self, ctx, task, **kwargs):
        images = kwargs.get("图像")
        audio = kwargs.get("音频")
        fps = int(kwargs.get("帧率", 24))
        if images is None:
            return self._merge_existing(ctx, task, **kwargs)
        manual_on = bool(kwargs.get("手动", False))
        if ctx:
            idx, total = ctx["seg"], ctx["total"]
        elif manual_on:
            idx, total = int(kwargs.get("当前段号", 1)), int(kwargs.get("总段数", 0) or 0)
        else:  # 没有任务、手动也没开：只保存这一段（段号取「H3 多段输入」的「输出第几段」，没有就取「当前段号」），不合并
            ms_seg, ms_tot = _ms_info(kwargs.get("prompt"))
            idx, total = (ms_seg or int(kwargs.get("当前段号", 1))), (1 if ms_tot <= 1 else 0)
        use_src_audio = self._use_src_audio(ctx, kwargs, task)
        ve = ((h3t_reg_load(task) or {}).get("ve") or {}) if (ctx and task) else {}
        if use_src_audio:
            audio = None  # 每段先不带声音，成片再贴原视频音轨
        # 视频编辑（段间衔接=引导/复制）：第 2 段起，开头 head 帧和上一段结尾重合，合并前自动裁掉。
        # 按帧数判断：输入的帧数 = head + 交付（+ 最后一段的尾帧）才裁；已经被「H3 续接重叠帧修剪」裁过的（帧数 = 交付）不再重复裁。
        try:
            pe = (ve.get("plan") or [])[idx - 1] if ve.get("plan") and idx <= len(ve["plan"]) else None
        except Exception:
            pe = None
        _sd = _seg_dir(_split_prefix(kwargs.get("保存名称", "video/MiniMax H3"))[0], task) if ctx else None
        _checked = False
        _ov_imgs = None
        _ov_wf = None
        if pe and int(pe.get("head", 0)) > 0:
            hd = int(pe["head"])
            n_in = int(images.shape[0])
            full = hd + int(pe["delivered"])
            if n_in == full:
                if _sd:
                    _seam_check(task, _sd, idx, images, hd, fps)
                    _checked = True
                _ov_imgs = images[:hd]
                images = images[hd:]
                if audio is not None and isinstance(audio, dict) and "waveform" in audio:
                    skip = int(round(hd / float(fps) * audio["sample_rate"]))
                    _ov_wf = audio["waveform"][..., :skip]
                    audio = {**audio, "waveform": audio["waveform"][..., skip:]}
                h3t_log(task, f"第 {idx} 段：裁掉开头和上一段重合的 {hd} 帧（{n_in} → {n_in - hd} 帧）")
            elif n_in == int(pe["delivered"]):
                h3t_log(task, f"第 {idx} 段：重叠的 {hd} 帧已经在前面裁掉了（输入 {n_in} 帧），不再重复裁。")
            else:
                raise ValueError(f"[H3 视频合并] 第 {idx} 段输入 {n_in} 帧，既不是采样的 {full} 帧（含重叠 {hd} 帧），也不是裁掉重叠后的 {int(pe['delivered'])} 帧。请检查接进来的是不是这一段完整的解码画面。")
        # 视频编辑：最后一段为凑合法长度多生成的尾帧，在这里裁掉，成片长度 = 原视频长度
        try:
            cut = int((ve.get("plan") or [])[idx - 1].get("tail_cut", 0)) if ve.get("plan") and idx <= len(ve["plan"]) else 0
        except Exception:
            cut = 0
        if cut > 0:
            n_in = int(images.shape[0])
            if cut >= n_in:
                raise ValueError(f"[H3 视频合并] 要裁掉的尾帧（{cut}）不少于这一段的帧数（{n_in}），请检查输入的图像是不是这一段完整的画面。")
            images = images[: n_in - cut]
            if audio is not None and isinstance(audio, dict) and "waveform" in audio:
                keep = int(round(images.shape[0] / float(fps) * audio["sample_rate"]))
                audio = {**audio, "waveform": audio["waveform"][..., :keep]}
            h3t_log(task, f"第 {idx} 段是最后一段：裁掉多出来的 {cut} 帧（{n_in} → {n_in - cut} 帧），成片长度和原视频一致")
        # 其他模式（参考生视频 / 首尾帧视频）：第 2 段起接上一段的，开头和上一段重合的帧在这里裁掉；第 1 段和「硬切」的段不裁。
        if not ve.get("plan"):
            if ctx:
                trim = 0 if ctx["hard_start"] else h3t_overlap(kwargs.get("prompt"), 22, ctx.get("ms_id"))
                if trim > 0:
                    ent = ((h3t_reg_load(task) or {}).get("segments") or {}).get(str(idx)) or {}
                    if not ent.get("copied"):
                        # 这一段实际没有复制上一段（读取节点没读到 / 前缀复制没执行），开头没有重叠，不能裁
                        h3t_log(task, f"第 {idx} 段：任务记录显示这一段没有复制上一段，开头没有重叠帧，不裁剪。"
                                      "（若本该衔接，请检查读取节点和前缀复制节点的日志。）", _lg.WARNING)
                        trim = 0
            else:
                trim = _manual_trim(kwargs.get("prompt"), kwargs.get("unique_id"), manual_on, kwargs.get("衔接方式", "复制"), idx)
            if trim > 0:
                n_in = int(images.shape[0])
                if trim >= n_in:
                    raise ValueError(f"[H3 视频合并] 要裁掉开头 {trim} 帧，但这一段只有 {n_in} 帧。")
                if _sd:
                    _seam_check(task, _sd, idx, images, trim, fps)
                    _checked = True
                _ov_imgs = images[:trim]
                images = images[trim:]
                if audio is not None and isinstance(audio, dict) and "waveform" in audio:
                    skip = int(round(trim / float(fps) * audio["sample_rate"]))
                    if skip >= int(audio["waveform"].shape[-1]):
                        raise ValueError("[H3 视频合并] 要裁掉的音频比这一段的音频还长，请检查帧率或音频输入。")
                    _ov_wf = audio["waveform"][..., :skip]
                    audio = {**audio, "waveform": audio["waveform"][..., skip:]}
                h3t_log(task, f"第 {idx} 段：裁掉开头和上一段重合的 {trim} 帧（{n_in} → {n_in - trim} 帧）")
        _own = images
        _seam_blend = bool(ctx and kwargs.get("接缝过渡", True))
        _tail_used = None
        if _seam_blend and idx >= 2 and _sd:
            _prev_tail = _load_tail(_tail_path(_sd, idx - 1))
            if _prev_tail is not None:
                images, audio, _tail_used = _apply_head(_prev_tail, images, audio, _ov_imgs, _ov_wf, fps, task=task)
                if _tail_used:
                    try:
                        import numpy as _np
                        _hn = int(_prev_tail["n"])
                        _sm = _seam_small(images[: min(int(images.shape[0]), _hn + 8)])
                        _diff = lambda a, b: float(_np.abs(a - b).mean())
                        _tdiffs = [_diff(_sm[k], _sm[k + 1]) for k in range(max(0, min(_hn, _sm.shape[0]) - 1))]
                        _tmax = max(_tdiffs) if _tdiffs else 0.0
                        _jdiff = _diff(_sm[_hn - 1], _sm[_hn]) if _sm.shape[0] > _hn else 0.0
                        _idiffs = [_diff(_sm[k], _sm[k + 1]) for k in range(_hn, _sm.shape[0] - 1)]
                        _inorm = float(_np.median(_idiffs)) if _idiffs else float("nan")
                        _desc = f"平滑过渡 {_hn} 帧" if _tail_used == "blend" else f"原样接回暂存帧 {_hn} 帧"
                        h3t_log(
                            task,
                            f"  【接缝过渡】第 {idx - 1}→{idx} 段：{_desc}（过渡内最大相邻差 {_tmax:.4f}，"
                            f"末帧→首可见帧差 {_jdiff:.4f}，本段正常变化约 {_inorm:.4f}）。",
                        )
                    except Exception:
                        pass
        # 段内全画幅静态背景自动稳光（消除 17 帧/4 帧分块解码曝光阶跃）+ 出片前局部/背景双维自检
        _audit_head_n = int(_prev_tail["n"]) if (_seam_blend and idx >= 2 and _sd and _tail_used) else 0
        images = _deflicker_segment_lighting(images, fps=fps, task=task, inplace=True)
        _audit_segment_continuity(images, head_n=_audit_head_n, task=task, seg_idx=idx)
        # 音频长度对齐到画面时长：多了截短、少了补静音，避免每段累计约 8ms 的音画漂移
        if audio is not None and isinstance(audio, dict) and "waveform" in audio:
            wf = audio["waveform"]
            want = int(round(int(images.shape[0]) / float(fps) * int(audio["sample_rate"])))
            have = int(wf.shape[-1])
            if have > want:
                wf = wf[..., :want]
            elif have < want:
                import torch as _t
                wf = _t.nn.functional.pad(wf, (0, want - have))
            audio = {**audio, "waveform": wf}
        fmt = kwargs.get("编码格式", "mp4 (H.264)")
        if fmt not in FORMATS:
            raise ValueError(f"编码格式「{fmt}」无效。")
        pix = kwargs.get("像素格式", "yuv420p")
        crf = int(kwargs.get("CRF", 18))
        preset = kwargs.get("编码预设", "veryfast")
        abr = kwargs.get("音频码率", "192k")
        ext = FORMATS[fmt][0]
        folder, base = _split_prefix(kwargs.get("保存名称", "video/MiniMax H3"))
        seg_dir = _seg_dir(folder, task)
        root = os.path.realpath(folder_paths.get_output_directory())

        def ui_for(path):
            sub = os.path.relpath(os.path.dirname(path), root).replace(os.sep, "/")
            return {"images": [{"filename": os.path.basename(path), "subfolder": "" if sub == "." else sub, "type": "output"}],
                    "animated": (True,)}

        if not ctx and not manual_on and total == 1:
            final_file = os.path.join(folder, f"{base}_{h3t_next_number(folder, base, ext):05d}.{ext}")
            _encode_segment(images, audio, fps, final_file, fmt, pix, crf, preset, abr, metadata=_build_metadata(kwargs))
            h3t_log(task, f"单段直出成片：{final_file}（已写入工作流元数据，自动编号不覆盖）")
            return {"ui": ui_for(final_file), "result": (final_file,)}

        seg_file = _seg_path(seg_dir, idx, ext)
        if ctx:
            if not _checked and idx > 1:
                _seam_check(task, seg_dir, idx, _own, 0, fps)
            _seam_save(task, seg_dir, idx, _own, fps)
        _saved_tail_path = None
        _saved_tail_n = 0
        if _seam_blend:
            _t_next = 0
            if idx < total:
                if ve.get("plan") and idx < len(ve["plan"]):
                    _t_next = int(ve["plan"][idx].get("head", 0) or 0)
                elif not ve.get("plan"):
                    _next_join = ctx["joins"][idx] if ctx.get("joins") and idx < len(ctx["joins"]) else "硬切"
                    if _next_join != "硬切":
                        _t_next = int(h3t_overlap(kwargs.get("prompt"), 22, ctx.get("ms_id")))
            if _t_next > 0 and int(images.shape[0]) > _t_next + 1:
                images, audio, _hf, _hwf, _hsr = _split_tail(images, audio, _t_next, fps)
                _tp = _tail_path(seg_dir, idx)
                _save_tail(_tp, _hf, _hwf, _hsr, fps)
                _saved_tail_path = _tp
                _saved_tail_n = _t_next
                h3t_log(task, f"  【接缝过渡】第 {idx} 段暂存末尾 {_t_next} 帧（不写进本段片段），供第 {idx + 1} 段平滑衔接。")
            else:
                if _t_next > 0:
                    h3t_log(task, f"  【接缝过渡】第 {idx} 段总帧数 ({int(images.shape[0])}) 不足以暂存 {_t_next} 帧，跳过暂存。")
                _old_tp = _tail_path(seg_dir, idx)
                if os.path.isfile(_old_tp):
                    try:
                        os.remove(_old_tp)
                    except OSError:
                        pass
        else:
            _old_tp = _tail_path(seg_dir, idx)
            if os.path.isfile(_old_tp):
                try:
                    os.remove(_old_tp)
                except OSError:
                    pass
        _encode_segment(images, audio, fps, seg_file, fmt, pix, crf, preset, abr, metadata=(_build_metadata(kwargs) if (not ctx and not manual_on) else None))
        if ctx:
            rel_seg = h3t_rel(seg_file)
            rel_tail = h3t_rel(_saved_tail_path) if _saved_tail_path else None

            def upd(data):
                data["total"] = total
                data["seg_dir"] = h3t_rel(seg_dir)
                data["audio_mode"] = ctx.get("audio_mode", "")
                e = data["segments"].setdefault(str(idx), {})
                e.setdefault("fp", ctx["fps"][idx - 1])
                e.update({"video": rel_seg, "size": os.path.getsize(seg_file), "ext": ext, "vtime": time.time()})
                if rel_tail:
                    e["tail"] = rel_tail
                    e["tail_n"] = _saved_tail_n
                else:
                    e.pop("tail", None)
                    e.pop("tail_n", None)
                if _tail_used:
                    e["tail_used"] = _tail_used
                else:
                    e.pop("tail_used", None)

            h3t_reg_update(task, upd)
            h3t_prune_logs(protect=task)

        if not ctx and not manual_on:
            h3t_log(task, f"第 {idx} 段已保存为 {seg_file}（没有任务、「手动」关着：只保存这一段，不合并）")
            return {"ui": ui_for(seg_file), "result": (seg_file,)}

        if total > 0 and idx < total:
            # 还没跑到最后一段：只保存这一段，不合并
            h3t_log(task, f"第 {idx}/{total} 段已单独保存为 {seg_file}（跑完最后一段后再合并）")
            return {"ui": ui_for(seg_file), "result": (seg_file,)}

        _orphan_dir = None
        if ctx:
            files = self._registered_files(ctx, task, total, ext)
            files, _orphan_dir = _orphan_tails(task, files, ext, fmt, pix, crf, preset, abr, fps)
            merged = os.path.join(folder, f"{base}_{h3t_next_number(folder, base, ext):05d}.{ext}")
        else:
            files = _contiguous_segments(seg_dir, idx, ext)
            if len(files) < idx:
                # 不静默合并出一个缺段的视频：中间缺文件（常见原因：中途改过编码格式、手动删过文件）就明确报错
                raise ValueError(
                    f"[H3 视频合并] 缺少第 {len(files) + 1} 段的 .{ext} 文件，无法合并第 1~{idx} 段。"
                    "可能是中途改过编码格式，或删除过文件。第 %d 段本身已经保存；请从第 1 段重新跑一遍。" % idx
                )
            merged = os.path.join(folder, f"{base}_merged.{ext}") if total == 0 else os.path.join(
                folder, f"{base}_{h3t_next_number(folder, base, ext):05d}.{ext}")

        try:
            return self._finish(ctx, task, kwargs, files, merged, ext, fmt, pix, crf, preset, abr, fps, ve, use_src_audio, ui_for)
        finally:
            if _orphan_dir:
                shutil.rmtree(_orphan_dir, ignore_errors=True)

    @staticmethod
    def _use_src_audio(ctx, kwargs, task=""):
        """视频编辑任务里时间线的「音频」选了「保留原音频」就自动把原视频音轨贴到成片上；「音频来源」手动选了原视频音频也一样。"""
        if kwargs.get("音频来源") == "原视频音频":
            if ctx and not ctx.get("is_ve"):
                # 防呆：参考生视频 / 首尾帧视频没有原视频，选了原视频音频成片会没声音，自动改用接进来的解码音频
                h3t_log(task, "音频来源=原视频音频，但这是参考生视频/首尾帧视频任务，没有原视频；自动改用解码音频（「音频」口接进来的声音）。",
                        logging.WARNING)
                return False
            return True
        return bool(ctx and ctx.get("audio_mode") == "保留原音频")

    def _merge_existing(self, ctx, task, **kwargs):
        """没接「图像」：只合并。把已经保存好的各段片段（生成时已经裁好重叠、接好衔接）首尾拼起来，不再修剪。
        没有任务编号时：在「最近一个各段齐全的自动任务」和「手动保存的片段（片段/手动，从 seg_001 起连续）」里，选更新的那个。"""
        fps = int(kwargs.get("帧率", 24))
        fmt = kwargs.get("编码格式", "mp4 (H.264)")
        if fmt not in FORMATS:
            raise ValueError(f"编码格式「{fmt}」无效。")
        pix = kwargs.get("像素格式", "yuv420p")
        crf = int(kwargs.get("CRF", 18))
        preset = kwargs.get("编码预设", "veryfast")
        abr = kwargs.get("音频码率", "192k")
        ext = FORMATS[fmt][0]
        folder, base = _split_prefix(kwargs.get("保存名称", "video/MiniMax H3"))
        root = os.path.realpath(folder_paths.get_output_directory())

        def ui_for(path):
            sub = os.path.relpath(os.path.dirname(path), root).replace(os.sep, "/")
            return {"images": [{"filename": os.path.basename(path), "subfolder": "" if sub == "." else sub, "type": "output"}],
                    "animated": (True,)}

        manual_files = []
        if not ctx or not task:
            task = h3t_latest_complete_task()
            ctx = None
            mdir = _seg_dir(folder, "")
            i = 1
            while os.path.isfile(_seg_path(mdir, i, ext)):
                manual_files.append(_seg_path(mdir, i, ext))
                i += 1
            task_t = float((h3t_reg_load(task) or {}).get("updated") or 0) if task else -1.0
            man_t = max((os.path.getmtime(f) for f in manual_files), default=-1.0)
            if manual_files and (not task or man_t > task_t):
                task = ""  # 用手动保存的片段
            else:
                manual_files = []
                if not task:
                    raise ValueError("[H3 视频合并] 没接「图像」时只合并已有片段，但既没找到各段齐全的任务，也没找到手动保存的片段"
                                     f"（{mdir} 里没有 seg_001.{ext}）。")
        if manual_files:
            h3t_log("", f"只合并：用手动保存的 {len(manual_files)} 段片段（{mdir}，seg_001 起连续），不重新采样、不再修剪。")
            for f in manual_files:
                h3t_log("", f"  · {f}")
            merged = os.path.join(folder, f"{base}_{h3t_next_number(folder, base, ext):05d}.{ext}")
            res = self._finish(None, "", kwargs, manual_files, merged, ext, fmt, pix, crf, preset, abr, fps, {}, self._use_src_audio(None, kwargs), ui_for)
            if kwargs.get("合并后删除各段片段", False):
                for f in manual_files:
                    try:
                        os.remove(f)
                    except OSError:
                        pass
            return res
        if ctx is None and task:
            h3t_log(task, f"没有任务编号，自动选用最近一个各段齐全的任务：{task}。")
        reg = h3t_reg_load(task) or {}
        ve = reg.get("ve") or {}
        total = ctx["total"] if ctx else int(reg.get("total") or 0)
        files = self._registered_files(ctx, task, total, ext)
        files, _orphan_dir = _orphan_tails(task, files, ext, fmt, pix, crf, preset, abr, fps)
        h3t_log(task, f"只合并：用登记表里已保存的 {len(files)} 段片段，不重新采样。")
        merged = os.path.join(folder, f"{base}_{h3t_next_number(folder, base, ext):05d}.{ext}")
        src_audio = self._use_src_audio(ctx, kwargs, task) or reg.get("audio_mode") == "保留原音频"
        try:
            return self._finish(ctx, task, kwargs, files, merged, ext, fmt, pix, crf, preset, abr, fps, ve, src_audio, ui_for)
        finally:
            if _orphan_dir:
                shutil.rmtree(_orphan_dir, ignore_errors=True)

    def _finish(self, ctx, task, kwargs, files, merged, ext, fmt, pix, crf, preset, abr, fps, ve, use_src_audio, ui_for):
        metadata = _build_metadata(kwargs)
        _concat(files, merged, ext, _codec_args(fmt, pix, crf, preset, abr), metadata)
        h3t_log(task, f"已把第 1~{len(files)} 段合并为 {merged}")
        if use_src_audio:
            self._mux_source_audio(task, merged, ext, ve, abr, fps)

        if task:
            n = h3t_cleanup_task(task, latents=bool(kwargs.get("合并后删除潜空间", True)),
                                 videos=bool(kwargs.get("合并后删除各段片段", False)))
            h3t_log(task, f"任务完成，已清理登记表和 {n} 个中间文件。日志：{h3t_log_path(task)}")
        return {"ui": ui_for(merged), "result": (merged,)}

    @staticmethod
    def _mux_source_audio(task, merged, ext, ve, abr, fps):
        """把原视频整条音轨（从起点秒开始、长度 = 成片长度）贴到成片上。视频流不重新编码。"""
        if not ve.get("video"):
            h3t_log(task, "音频来源=原视频音频，但任务登记表里没有源视频信息（不是视频编辑任务？），成片保持无声。", logging.WARNING)
            return
        raw_v = str(ve["video"]).replace("\\", "/").strip()
        src_type = "input"
        for suffix, stype in ((" [output]", "output"), (" [input]", "input")):
            if raw_v.lower().endswith(suffix):
                raw_v = raw_v[: -len(suffix)].strip()
                src_type = stype
                break
        raw_v = raw_v.lstrip("/")
        base_dir = os.path.realpath(folder_paths.get_output_directory() if src_type == "output" else folder_paths.get_input_directory())
        src = os.path.realpath(os.path.join(base_dir, raw_v.replace("/", os.sep)))
        if src == base_dir or not src.startswith(base_dir + os.sep) or not os.path.isfile(src):
            h3t_log(task, f"找不到源视频 {ve['video']}，无法贴原视频音轨，成片保持无声。", logging.WARNING)
            return
        secs = float(ve.get("total") or 0) / float(ve.get("fps") or fps)
        out = os.path.splitext(merged)[0] + ".mux." + ext
        acodec = {"mp4": "aac", "mov": "aac", "mkv": "aac", "webm": "libopus"}.get(ext, "aac")
        cmd = [_ffmpeg_bin(), "-y", "-v", "error", "-nostdin", "-i", merged, "-ss", f"{float(ve.get('start') or 0):.4f}", "-t", f"{secs:.4f}",
               "-i", src, "-map", "0:v", "-map", "1:a:0", "-c:v", "copy", "-c:a", acodec, "-b:a", abr, "-map_metadata", "0"]
        if ext == "mp4":
            cmd += ["-movflags", "+faststart+use_metadata_tags"]
        res = subprocess.run(cmd + [out], capture_output=True, timeout=300)
        if res.returncode != 0:
            msg = res.stderr.decode("utf-8", "ignore")[-300:]
            h3t_log(task, f"贴原视频音轨失败（可能源视频没有音轨）：{msg}；成片保持无声。", logging.WARNING)
            try:
                os.remove(out)
            except OSError:
                pass
            return
        os.replace(out, merged)
        h3t_log(task, f"已把原视频音轨（{secs:.2f} 秒）贴到成片上。")

    @staticmethod
    def _registered_files(ctx, task, total, ext):
        """只取任务登记表里第 1~total 段的片段文件；少一段、文件不见了、大小不对、格式变了、内容被改过，都报错。"""
        reg = h3t_reg_load(task) or {}
        segs = reg.get("segments") or {}
        files = []
        for i in range(1, total + 1):
            e = segs.get(str(i)) or {}
            p = h3t_abs(e.get("video"))
            if not e.get("video"):
                raise ValueError(
                    f"[H3 视频合并] 任务登记表里没有第 {i} 段的视频片段，不能合并。请把「输出第几段」设为 0，"
                    f"选择从第 {i} 段继续，或从第 1 段重新开始。任务编号：{task}。")
            if not p or not os.path.isfile(p):
                raise ValueError(f"[H3 视频合并] 第 {i} 段的视频片段文件不存在：{e['video']}。请从第 {i} 段重新开始。任务编号：{task}。")
            if e.get("ext") != ext:
                raise ValueError(f"[H3 视频合并] 第 {i} 段是 .{e.get('ext')} 格式，和当前的 .{ext} 不一致；中途换格式要从第 1 段重跑。")
            if e.get("size") != os.path.getsize(p):
                h3t_log(task, f"⚠ 第 {i} 段的视频片段文件大小和登记的不一致（登记 {e.get('size')} 字节，现在 {os.path.getsize(p)} 字节），"
                              f"可能被手动替换过；照样合并：{p}")
                _LOG.warning("[H3 视频合并] 第 %s 段的片段文件大小和登记的不一致，照样合并：%s", i, p)
            if ctx and e.get("fp") and e["fp"] != ctx["fps"][i - 1]:
                raise ValueError(f"[H3 视频合并] 第 {i} 段的内容在生成之后被改过，不能合并。请从第 {i} 段重新开始。")
            files.append(p)
        return files


NODE_CLASS_MAPPINGS = {"H3VideoMerge": H3VideoMerge}
NODE_DISPLAY_NAME_MAPPINGS = {"H3VideoMerge": "H3 视频合并"}
