# -*- coding: utf-8 -*-
"""
h3_subject_uncrop.py — H3 主体还原 (内部类名保持 MVEx_SubjectUncropEnhanced 以 100% 兼容旧工作流)

双模式通用还原引擎（4K 流式零堆积）：
1. 普通主体遮罩模式（不接「人脸数据包」时 100% 保持原 MVEx 主体还原优化版逻辑）：
   - 自适应硬边 SAM3 / RMBG 发丝软遮罩 / 任意宽模糊遮罩；
   - 全通道 RGB 防漏底锁核 + 白天黑夜双向空间色差对齐 + 3 层拉普拉斯金字塔多频融合。
2. 精准人脸无痕贴回模式（连接「H3 人脸追踪提取」输出的「人脸数据包」自动激活）：
   - 自动拆解单脸特写或多人 Atlas 宫格（支持中间放大/超分后的任意比例分辨率）；
   - 相位相关亚像素微位移锁正（消除重绘后五官 1~3px 漂移）；
   - BiSeNet 19类局部语义纯脸抠图 + 原图/重绘图双路防手部/话筒遮挡 + 5帧时域遮罩平滑（彻底告别 SAM3 飘边）；
   - 紧致 ROI 逆仿射贴回 + 皮肤邻域空间光影色温对齐 + 远景光学锐度匹配 + 3层拉普拉斯多频融合；
   - 遮罩以外所有像素 100% 保留原图，零重采样损耗；空镜头直接透传不中断多段任务。
"""
from __future__ import annotations

import logging
import math
import time
from typing import Any, Dict, List, Optional, Tuple

import cv2
import numpy as np
import torch
import torch.nn.functional as F

try:
    import _h3_face_core as fc
except ImportError:
    from . import _h3_face_core as fc

_LOG = logging.getLogger("ComfyUI-Prompt.h3_subject_uncrop")
CATEGORY = "自定义/H3视频"


def _resize_image_hwc(img_hwc, width, height, resize_method="auto"):
    """按 MVEx 原规则缩放单帧 [H, W, C]。"""
    src_h, src_w = int(img_hwc.shape[0]), int(img_hwc.shape[1])
    if src_h == height and src_w == width:
        return img_hwc[..., :3]
    method = resize_method
    if method == "auto":
        method = "lanczos" if width * height < src_w * src_h else "bicubic"
    try:
        import comfy.utils

        return (
            comfy.utils.common_upscale(
                img_hwc[..., :3].movedim(-1, 0).unsqueeze(0),
                width,
                height,
                method,
                "disabled",
            )
            .squeeze(0)
            .movedim(0, -1)
        )
    except Exception:
        mode = "bilinear" if method in ("lanczos", "area") else method
        if mode not in ("nearest", "nearest-exact", "bilinear", "bicubic"):
            mode = "bilinear"
        align = False if mode in ("bilinear", "bicubic") else None
        kw = {"align_corners": align} if align is not None else {}
        return (
            F.interpolate(
                img_hwc[..., :3].movedim(-1, 0).unsqueeze(0).float(),
                size=(height, width),
                mode=mode,
                **kw,
            )
            .squeeze(0)
            .movedim(0, -1)
            .to(dtype=img_hwc.dtype)
        )


def _resize_mask_bilinear(mask_hw, width, height):
    """双线性缩放遮罩 [H, W] 并钳制到 [0, 1]，消除锯齿边。"""
    if int(mask_hw.shape[0]) == height and int(mask_hw.shape[1]) == width:
        return mask_hw.float().clamp(0.0, 1.0)
    return (
        F.interpolate(
            mask_hw[None, None].float(),
            size=(height, width),
            mode="bilinear",
            align_corners=False,
        )[0, 0]
        .clamp(0.0, 1.0)
    )


def _dilate_2d(mask_hw, steps):
    """快速形态学膨胀（steps <= 0 原样返回）。"""
    if steps <= 0:
        return mask_hw
    x = mask_hw[None, None]
    for _ in range(int(steps)):
        x = F.max_pool2d(x, 3, stride=1, padding=1)
    return x[0, 0]


def _erode_2d(mask_hw, steps):
    """快速形态学腐蚀（steps <= 0 原样返回）。"""
    if steps <= 0:
        return mask_hw
    return 1.0 - _dilate_2d(1.0 - mask_hw, steps)


_GAUSS_CACHE: Dict[Tuple[int, int, str, str], torch.Tensor] = {}
_LAP_CACHE: Dict[Tuple[str, str], torch.Tensor] = {}


def _gaussian_kernel_1d(sigma, radius, device, dtype):
    key = (int(round(float(sigma) * 1000.0)), int(radius), str(device), str(dtype))
    cached = _GAUSS_CACHE.get(key)
    if cached is not None:
        return cached
    coords = torch.arange(-radius, radius + 1, device=device, dtype=dtype)
    k = torch.exp(-(coords * coords) / (2.0 * float(sigma) * float(sigma)))
    k = k / k.sum()
    if len(_GAUSS_CACHE) >= 128:
        _GAUSS_CACHE.clear()
    _GAUSS_CACHE[key] = k
    return k


def _laplacian_kernel_2d(device, dtype):
    key = (str(device), str(dtype))
    cached = _LAP_CACHE.get(key)
    if cached is not None:
        return cached
    k = torch.tensor([[0.0, 1.0, 0.0], [1.0, -4.0, 1.0], [0.0, 1.0, 0.0]], device=device, dtype=dtype).view(1, 1, 3, 3)
    _LAP_CACHE[key] = k
    return k


def _gaussian_blur_2d(tensor_hw_or_hwc, sigma=7.5, radius=23):
    """二维可分离高斯模糊（自动适配 [H, W] 与 [H, W, C]，安全处理极小尺寸）。"""
    is_2d = tensor_hw_or_hwc.ndim == 2
    x = tensor_hw_or_hwc[None, None].float() if is_2d else tensor_hw_or_hwc.movedim(-1, 0).unsqueeze(0).float()

    _, c, h, w = x.shape
    rx = min(int(radius), max(0, w - 1))
    ry = min(int(radius), max(0, h - 1))
    if rx > 0:
        kx = _gaussian_kernel_1d(sigma, rx, x.device, x.dtype).view(1, 1, 1, -1).expand(c, 1, 1, -1)
        x = F.pad(x, (rx, rx, 0, 0), mode="reflect")
        x = F.conv2d(x, kx, groups=c)
    if ry > 0:
        ky = _gaussian_kernel_1d(sigma, ry, x.device, x.dtype).view(1, 1, -1, 1).expand(c, 1, -1, 1)
        x = F.pad(x, (0, 0, ry, ry), mode="reflect")
        x = F.conv2d(x, ky, groups=c)

    if is_2d:
        return x[0, 0]
    return x.squeeze(0).movedim(0, -1)


def _gaussian_blur_nchw(x, sigma=6.0, radius=18):
    """批量 4D 张量 [N, C, H, W] 的可分离高斯平滑，供 64×64 低频黑位/背景场插值使用。"""
    _, c, h, w = x.shape
    rx = min(int(radius), max(0, w - 1))
    ry = min(int(radius), max(0, h - 1))
    if rx > 0:
        kx = _gaussian_kernel_1d(sigma, rx, x.device, x.dtype).view(1, 1, 1, -1).expand(c, 1, 1, -1)
        x = F.pad(x, (rx, rx, 0, 0), mode="replicate")
        x = F.conv2d(x, kx, groups=c)
    if ry > 0:
        ky = _gaussian_kernel_1d(sigma, ry, x.device, x.dtype).view(1, 1, -1, 1).expand(c, 1, -1, 1)
        x = F.pad(x, (0, 0, ry, ry), mode="replicate")
        x = F.conv2d(x, ky, groups=c)
    return x


def _border_feather_mask(x, y, w, h, img_w, img_h, feather, device, dtype):
    """裁剪框内缩线性羽化（紧贴画幅外边缘的一侧不衰减）。"""
    alpha = torch.ones((h, w), dtype=dtype, device=device)
    fx, fy = min(int(feather), w // 2), min(int(feather), h // 2)
    if fy > 0:
        ramp = torch.linspace(0, 1, fy + 2, dtype=dtype, device=device)[1:-1]
        if y > 0:
            alpha[:fy, :] *= ramp[:, None]
        if y + h < img_h:
            alpha[h - fy :, :] *= ramp.flip(0)[:, None]
    if fx > 0:
        ramp = torch.linspace(0, 1, fx + 2, dtype=dtype, device=device)[1:-1]
        if x > 0:
            alpha[:, :fx] *= ramp[None, :]
        if x + w < img_w:
            alpha[:, w - fx :] *= ramp.flip(0)[None, :]
    return alpha


def _luminance(rgb_hwc):
    return 0.2126 * rgb_hwc[..., 0] + 0.7152 * rgb_hwc[..., 1] + 0.0722 * rgb_hwc[..., 2]


def _temporal_smooth_grid(stack_nchw, n, k1):
    """沿时间维 N 对 [N, C, H, W] 做 1D 高斯平滑。"""
    if n <= 1:
        return stack_nchw
    rad = int(k1.shape[-1] // 2)
    _, c, gh, gw = stack_nchw.shape
    t = stack_nchw.permute(1, 2, 3, 0).reshape(-1, 1, n)
    t = F.conv1d(F.pad(t, (rad, rad), mode="replicate"), k1)
    return t.reshape(c, gh, gw, n).permute(3, 0, 1, 2)


def _solve_spatial_fields(wd_list, wbg_list, w_list, med_d_list, med_bg_list, valid):
    """对 64×64 低频色差场与局部背景基准色场做缺失填补、时间轴平滑与归一化空间插值。"""
    n = len(wd_list)
    if not any(valid):
        return None, None, False

    valid_idx = [i for i, ok in enumerate(valid) if ok]
    filled_wd = []
    filled_wbg = []
    filled_w = []
    filled_md = []
    filled_mbg = []
    for i in range(n):
        src = i if valid[i] else min(valid_idx, key=lambda j: abs(j - i))
        filled_wd.append(wd_list[src])
        filled_wbg.append(wbg_list[src])
        filled_w.append(w_list[src])
        filled_md.append(med_d_list[src])
        filled_mbg.append(med_bg_list[src])

    wd_stack = torch.cat(filled_wd, dim=0)      # [N, 3, 64, 64]
    wbg_stack = torch.cat(filled_wbg, dim=0)    # [N, 3, 64, 64]
    w_stack = torch.cat(filled_w, dim=0)        # [N, 1, 64, 64]
    md_stack = torch.stack(filled_md, dim=0)    # [N, 3]
    mbg_stack = torch.stack(filled_mbg, dim=0)  # [N, 3]

    if n > 1:
        rad = min(9, n - 1)
        k = _gaussian_kernel_1d(3.0, rad, wd_stack.device, torch.float32)
        k1 = k.view(1, 1, -1)
        wd_stack = _temporal_smooth_grid(wd_stack, n, k1)
        wbg_stack = _temporal_smooth_grid(wbg_stack, n, k1)
        w_stack = _temporal_smooth_grid(w_stack, n, k1)
        k3 = k1.expand(3, 1, -1)
        md_stack = F.conv1d(F.pad(md_stack.transpose(0, 1).unsqueeze(0), (rad, rad), mode="replicate"), k3, groups=3)[0].transpose(0, 1)
        mbg_stack = F.conv1d(F.pad(mbg_stack.transpose(0, 1).unsqueeze(0), (rad, rad), mode="replicate"), k3, groups=3)[0].transpose(0, 1)

    num_d = _gaussian_blur_nchw(wd_stack, sigma=6.0, radius=18)
    num_bg = _gaussian_blur_nchw(wbg_stack, sigma=6.0, radius=18)
    den = _gaussian_blur_nchw(w_stack, sigma=6.0, radius=18)

    conf = (den / 0.025).clamp(0.0, 1.0)
    local_d = num_d / (den + 1e-5)
    local_bg = num_bg / (den + 1e-5)

    delta_grid = (conf * local_d + (1.0 - conf) * md_stack.view(n, 3, 1, 1)).clamp(-0.16, 0.16)
    bg_grid = (conf * local_bg + (1.0 - conf) * mbg_stack.view(n, 3, 1, 1)).clamp(0.0, 1.0)
    return delta_grid, bg_grid, True


def _pyr_down(tensor_hw_or_hwc):
    blurred = _gaussian_blur_2d(tensor_hw_or_hwc, sigma=1.0, radius=2)
    h, w = int(blurred.shape[0]), int(blurred.shape[1])
    nh, nw = max(1, h // 2), max(1, w // 2)
    if blurred.ndim == 2:
        return F.interpolate(blurred[None, None], size=(nh, nw), mode="bilinear", align_corners=False)[0, 0]
    return (
        F.interpolate(blurred.movedim(-1, 0).unsqueeze(0), size=(nh, nw), mode="bilinear", align_corners=False)
        .squeeze(0)
        .movedim(0, -1)
    )


def _pyr_up(tensor_hwc, target_h, target_w):
    return (
        F.interpolate(
            tensor_hwc.movedim(-1, 0).unsqueeze(0),
            size=(target_h, target_w),
            mode="bilinear",
            align_corners=False,
        )
        .squeeze(0)
        .movedim(0, -1)
    )


def _laplacian_blend(fg, bg, alpha, levels=3):
    """自适应多层拉普拉斯金字塔多频段融合（高频保持锐利贴合，低频跨羽化带平滑过渡）。"""
    h, w = int(fg.shape[0]), int(fg.shape[1])
    eff_levels = max(2, min(int(levels), 6))
    if min(h, w) < 24:
        a = alpha[..., None]
        return fg * a + bg * (1.0 - a)

    g_fg = [fg]
    g_bg = [bg]
    g_m = [alpha]
    for _ in range(eff_levels):
        if min(int(g_fg[-1].shape[0]), int(g_fg[-1].shape[1])) < 8:
            break
        g_fg.append(_pyr_down(g_fg[-1]))
        g_bg.append(_pyr_down(g_bg[-1]))
        g_m.append(_pyr_down(g_m[-1]))

    top = len(g_fg) - 1
    cur = g_fg[top] * g_m[top][..., None] + g_bg[top] * (1.0 - g_m[top][..., None])
    for lvl in range(top - 1, -1, -1):
        th, tw = int(g_fg[lvl].shape[0]), int(g_fg[lvl].shape[1])
        l_fg = g_fg[lvl] - _pyr_up(g_fg[lvl + 1], th, tw)
        l_bg = g_bg[lvl] - _pyr_up(g_bg[lvl + 1], th, tw)
        m_l = g_m[lvl][..., None]
        cur = _pyr_up(cur, th, tw) + (l_fg * m_l + l_bg * (1.0 - m_l))
    return cur


def _normalize_boxes(bboxes, orig_shape, crop_count, mask_count):
    """完全对齐 MVEx_SubjectUncropNode 的帧数与框归一化逻辑；无边界框时按全画幅处理。"""
    img_h, img_w = int(orig_shape[1]), int(orig_shape[2])
    if bboxes is None:
        bboxes = {"x": 0, "y": 0, "width": img_w, "height": img_h}
    if isinstance(bboxes, dict):
        frames = None
    elif isinstance(bboxes, list) and bboxes and all(isinstance(f, list) and f for f in bboxes):
        frames = bboxes
    else:
        raise ValueError("边界框必须是单个框或按帧排列的框列表")

    counts = {"裁剪图像": crop_count, "原始图像": int(orig_shape[0])}
    if frames is not None and len(frames) > 1:
        counts["边界框"] = len(frames)
    if mask_count is not None and mask_count > 1:
        counts["裁剪遮罩"] = mask_count
    n = min(counts.values())
    if n < max(counts.values()):
        got = ", ".join(f"{k}={v}" for k, v in counts.items())
        _LOG.warning(f"[H3 主体还原] 输入帧数不一致（{got}），将取前 {n} 帧")

    if frames is None:
        boxes = [bboxes] * n
    else:
        boxes = [f[0] for f in (frames * n if len(frames) == 1 else frames[:n])]
    return n, boxes


def _build_universal_alpha(m_hw, mask_feather_px=14):
    """
    自适应任意上游遮罩边缘像素宽度（硬边 / 精细软发丝 / 任意宽模糊）：
    - soft_w <= 2.5px（硬边/裸 SAM3）：微扩 2px 锁死核心 1.0 + 单向平滑外羽化
    - 2.5 < soft_w <= 9.0px（RMBG 等发丝精细遮罩）：仅锁定腐蚀 2px 内实心核，完整保留边缘半透明发丝
    - soft_w > 9.0px（任意 GrowMaskWithBlur 等宽模糊）：m>=0.38 锁死 1.0 + 外尾 C1 单向衰减
    """
    h, w = int(m_hw.shape[0]), int(m_hw.shape[1])
    fg = (m_hw >= 0.5).to(torch.float32)
    soft = ((m_hw > 0.05) & (m_hw < 0.95)).to(torch.float32)
    perim = float((_dilate_2d(fg, 1) - fg).sum().item())
    soft_area = float(soft.sum().item())
    soft_w = soft_area / max(perim, 1.0)

    if soft_w <= 2.5:
        core_base = _dilate_2d((m_hw >= 0.45).to(torch.float32), 2)
        if mask_feather_px > 0:
            scale = max(0.5, min(2.5, min(h, w) / 720.0))
            eff_f = max(2, int(round(mask_feather_px * scale)))
            sigma = max(1.0, eff_f / 2.2)
            rad = min(max(3, int(math.ceil(sigma * 3.0))), 64)
            blurred = _gaussian_blur_2d(core_base, sigma=sigma, radius=rad)
            t = (blurred * 2.0).clamp(0.0, 1.0)
            alpha_base = torch.maximum(core_base, t * t * (3.0 - 2.0 * t))
        else:
            alpha_base = core_base
        return core_base, alpha_base, "hard"

    if soft_w <= 9.0:
        core_base = _erode_2d((m_hw >= 0.85).to(torch.float32), 2)
        return core_base, m_hw.clamp(0.0, 1.0), "soft"

    core_base = (m_hw >= 0.38).to(torch.float32)
    t = (m_hw / 0.38).clamp(0.0, 1.0)
    alpha_base = t * t * (3.0 - 2.0 * t)
    return core_base, alpha_base, "wide"


def seamless_subject_uncrop_enhanced(
    cropped_images,
    original_images,
    border_feather=24,
    mask_feather=14,
    color_align="自动全场景",
    multiband_blend=True,
    resize_method="auto",
    bboxes=None,
    cropped_masks=None,
):
    """通用全场景双遍流式主体还原实现（返回 (out_images, full_masks)）。"""
    has_mask = cropped_masks is not None
    n, boxes = _normalize_boxes(
        bboxes,
        original_images.shape,
        int(cropped_images.shape[0]),
        int(cropped_masks.shape[0]) if has_mask else None,
    )
    cropped_images = cropped_images[:n]
    original_images = original_images[:n]
    if has_mask:
        cropped_masks = cropped_masks.expand(n, -1, -1) if cropped_masks.shape[0] == 1 else cropped_masks[:n]

    img_h, img_w = int(original_images.shape[1]), int(original_images.shape[2])
    out = original_images.clone()
    out_mask = torch.zeros((n, img_h, img_w), dtype=torch.float32, device=out.device)

    need_color = color_align in ("自动全场景", "仅暗部黑位")
    box_meta = []
    wd_list = []
    wbg_list = []
    w_list = []
    med_d_list = []
    med_bg_list = []
    valid_flags = []

    # 第一遍：仅用 <=384px 缩略尺度采样 64×64 空间色差与局部背景参考色（零 4K 内存堆积）
    for i, b in enumerate(boxes):
        bx, by, bw, bh = (int(round(b[k])) for k in ("x", "y", "width", "height"))
        x0 = max(0, bx)
        y0 = max(0, by)
        x1 = min(img_w, bx + bw)
        y1 = min(img_h, by + bh)
        if x1 <= x0 or y1 <= y0 or bw <= 0 or bh <= 0:
            box_meta.append(None)
            wd_list.append(torch.zeros((1, 3, 64, 64), dtype=torch.float32, device=out.device))
            wbg_list.append(torch.zeros((1, 3, 64, 64), dtype=torch.float32, device=out.device))
            w_list.append(torch.zeros((1, 1, 64, 64), dtype=torch.float32, device=out.device))
            med_d_list.append(torch.zeros(3, dtype=torch.float32, device=out.device))
            med_bg_list.append(torch.zeros(3, dtype=torch.float32, device=out.device))
            valid_flags.append(False)
            continue

        rw, rh = x1 - x0, y1 - y0
        cx0, cy0 = x0 - bx, y0 - by
        cx1, cy1 = cx0 + rw, cy0 + rh
        box_meta.append((i, bx, by, bw, bh, x0, y0, x1, y1, rw, rh, cx0, cy0, cx1, cy1))

        if not need_color:
            valid_flags.append(False)
            continue

        scale = min(1.0, 384.0 / float(max(bw, bh)))
        sbw = max(8, int(round(bw * scale)))
        sbh = max(8, int(round(bh * scale)))
        scx0 = max(0, min(sbw - 1, int(round(cx0 * sbw / float(bw)))))
        scy0 = max(0, min(sbh - 1, int(round(cy0 * sbh / float(bh)))))
        scx1 = min(sbw, max(scx0 + 1, int(round(cx1 * sbw / float(bw)))))
        scy1 = min(sbh, max(scy0 + 1, int(round(cy1 * sbh / float(bh)))))
        srw, srh = scx1 - scx0, scy1 - scy0

        crop_s_full = _resize_image_hwc(cropped_images[i], sbw, sbh, resize_method).float()
        crop_s = crop_s_full[scy0:scy1, scx0:scx1, :3].to(device=out.device, dtype=torch.float32)
        region_s = (
            F.interpolate(
                original_images[i, y0:y1, x0:x1, :3].movedim(-1, 0).unsqueeze(0).float().to(device=out.device),
                size=(srh, srw),
                mode="area",
            )
            .squeeze(0)
            .movedim(0, -1)
        )

        if has_mask:
            mask_s_full = _resize_mask_bilinear(cropped_masks[i], sbw, sbh)
            m_s = mask_s_full[scy0:scy1, scx0:scx1].to(device=out.device, dtype=torch.float32)
            subj_s = (m_s >= 0.45).to(torch.float32)
            ring_geom = (_dilate_2d(subj_s, 14) > 0.5) & (_dilate_2d(subj_s, 2) <= 0.5)
            if int(ring_geom.sum().item()) < 24:
                ring_geom = (_dilate_2d(subj_s, 22) > 0.5) & (subj_s <= 0.5)
        else:
            ba_s = _border_feather_mask(
                x0, y0, srw, srh, img_w, img_h, max(4, int(round(border_feather * scale))), out.device, torch.float32
            )
            ring_geom = (ba_s > 0.02) & (ba_s < 0.95)

        if color_align == "自动全场景":
            rgb_diff_max = (region_s - crop_s).abs().amax(dim=-1)
            sample_mask = ring_geom & (rgb_diff_max < 0.22)
            if int(sample_mask.sum().item()) < 24:
                sample_mask = ring_geom & (rgb_diff_max < 0.32)
            raw_d = region_s - crop_s
            diff_pair = raw_d.sign() * (raw_d.abs() - 0.004).clamp(0.0, 0.16)
        else:  # 仅暗部黑位
            y_orig_s = _luminance(region_s)
            y_crop_s = _luminance(crop_s)
            sample_mask = ring_geom & (y_orig_s < 0.25) & (y_crop_s < 0.25) & ((y_orig_s - y_crop_s).abs() < 0.20)
            diff_pair = ((region_s - crop_s) - 0.004).clamp(0.0, 0.16)

        if int(sample_mask.sum().item()) >= 24:
            w_f = sample_mask.to(torch.float32)
            wd_f = diff_pair * w_f[..., None]
            wbg_f = region_s * w_f[..., None]
            w_low = F.interpolate(w_f[None, None], size=(64, 64), mode="area")
            wd_low = F.interpolate(wd_f.movedim(-1, 0).unsqueeze(0), size=(64, 64), mode="area")
            wbg_low = F.interpolate(wbg_f.movedim(-1, 0).unsqueeze(0), size=(64, 64), mode="area")
            med_d = diff_pair[sample_mask].median(dim=0).values
            med_bg = region_s[sample_mask].median(dim=0).values
            ok = True
        else:
            w_low = torch.zeros((1, 1, 64, 64), dtype=torch.float32, device=out.device)
            wd_low = torch.zeros((1, 3, 64, 64), dtype=torch.float32, device=out.device)
            wbg_low = torch.zeros((1, 3, 64, 64), dtype=torch.float32, device=out.device)
            med_d = torch.zeros(3, dtype=torch.float32, device=out.device)
            med_bg = torch.zeros(3, dtype=torch.float32, device=out.device)
            ok = False

        wd_list.append(wd_low)
        wbg_list.append(wbg_low)
        w_list.append(w_low)
        med_d_list.append(med_d)
        med_bg_list.append(med_bg)
        valid_flags.append(ok)

    if need_color:
        delta_grid, bg_grid, has_color_field = _solve_spatial_fields(
            wd_list, wbg_list, w_list, med_d_list, med_bg_list, valid_flags
        )
    else:
        delta_grid, bg_grid, has_color_field = None, None, False

    # 第二遍：每次只处理 1 帧全分辨率张量，处理完立即覆写释放
    for idx, meta in enumerate(box_meta):
        if meta is None:
            continue
        i, bx, by, bw, bh, x0, y0, x1, y1, rw, rh, cx0, cy0, cx1, cy1 = meta

        crop_full = _resize_image_hwc(cropped_images[i], bw, bh, resize_method).float()
        crop = crop_full[cy0:cy1, cx0:cx1, :3].to(device=out.device, dtype=torch.float32)
        del crop_full

        if has_mask:
            mask_full = _resize_mask_bilinear(cropped_masks[i], bw, bh)
            m = mask_full[cy0:cy1, cx0:cx1].to(device=out.device, dtype=torch.float32)
            del mask_full
            core_base, alpha_base, mask_mode = _build_universal_alpha(m, mask_feather)
        else:
            m = None
            mask_mode = "none"
            core_base = torch.zeros((rh, rw), dtype=torch.float32, device=out.device)
            alpha_base = torch.ones((rh, rw), dtype=torch.float32, device=out.device)

        region = out[i, y0:y1, x0:x1, :3].float()
        border_alpha = _border_feather_mask(x0, y0, rw, rh, img_w, img_h, border_feather, out.device, torch.float32)

        if has_color_field and delta_grid is not None:
            delta_map = F.interpolate(delta_grid[idx : idx + 1], size=(rh, rw), mode="bilinear", align_corners=False)[0].movedim(0, -1)
            if float(delta_map.abs().max().item()) > 1e-4:
                if color_align == "自动全场景":
                    bg_ref_map = F.interpolate(bg_grid[idx : idx + 1], size=(rh, rw), mode="bilinear", align_corners=False)[0].movedim(0, -1)
                    if has_mask:
                        qh, qw = max(8, rh // 4), max(8, rw // 4)
                        fg_q = F.interpolate((m >= 0.5).to(torch.float32)[None, None], size=(qh, qw), mode="area")[0, 0]
                        erode_steps = max(2, int(round(min(rh, rw) * 0.035 / 4.0)))
                        shield_q = _gaussian_blur_2d(
                            _erode_2d((fg_q >= 0.5).to(torch.float32), erode_steps), sigma=3.0, radius=9
                        ).clamp(0.0, 1.0)
                        interior_shield = F.interpolate(shield_q[None, None], size=(rh, rw), mode="bilinear", align_corners=False)[0, 0]
                        w_spatial = 1.0 - 0.85 * interior_shield
                    else:
                        w_spatial = 1.0 - 0.85 * (border_alpha > 0.95).to(torch.float32)

                    bg_dist = (crop - bg_ref_map).abs().amax(dim=-1)
                    u_sim = ((0.30 - bg_dist) / 0.12).clamp(0.0, 1.0)
                    w_bg_sim = u_sim * u_sim * (3.0 - 2.0 * u_sim)
                    w_apply = (w_spatial * w_bg_sim)[..., None]
                    crop_matched = (crop + delta_map * w_apply).clamp(0.0, 1.0)
                else:
                    y_crop = _luminance(crop)
                    u_dark = ((0.36 - y_crop) / 0.20).clamp(0.0, 1.0)
                    w_dark = (u_dark * u_dark * (3.0 - 2.0 * u_dark))[..., None]
                    crop_matched = (crop + delta_map.clamp(0.0, 0.16) * w_dark).clamp(0.0, 1.0)
            else:
                crop_matched = crop.clamp(0.0, 1.0)
            del delta_map
        else:
            crop_matched = crop.clamp(0.0, 1.0)

        # 全通道 RGB 内容感知防漏底锁核（对宽模糊/硬边保护外凸高反差，对精细发丝仅锁定主体反差带）
        if has_mask:
            rgb_diff = (region - crop_matched).abs().amax(dim=-1)
            if mask_mode == "soft":
                anti_raw = ((m >= 0.35) & (rgb_diff > 0.25)).to(torch.float32)
                anti_core = _dilate_2d(anti_raw, 1)
                core_subj = torch.maximum(core_base, anti_core)
                anti_soft = _gaussian_blur_2d(anti_core, sigma=1.5, radius=4).clamp(0.0, 1.0)
                alpha_subj = torch.maximum(core_subj, torch.maximum(alpha_base, anti_soft))
            else:
                anti_raw = ((m >= 0.16) & (rgb_diff > 0.22)).to(torch.float32)
                anti_core = _dilate_2d(anti_raw, 2)
                core_subj = torch.maximum(core_base, anti_core)
                anti_soft = _gaussian_blur_2d(anti_core, sigma=2.0, radius=6).clamp(0.0, 1.0)
                alpha_subj = torch.maximum(core_subj, torch.maximum(alpha_base, anti_soft))
            alpha = alpha_subj * border_alpha
            core_eff = core_subj * border_alpha
        else:
            alpha = border_alpha
            core_eff = (border_alpha >= 0.999).to(torch.float32)

        if multiband_blend:
            clean_w = torch.maximum(core_eff, ((alpha - 0.5) * 2.0).clamp(0.0, 1.0))[..., None]
            bg_clean = clean_w * crop_matched + (1.0 - clean_w) * region
            recon = _laplacian_blend(crop_matched, bg_clean, alpha, levels=3)
            blended = torch.where(alpha[..., None] > 1e-4, recon.clamp(0.0, 1.0), region)
        else:
            a = alpha[..., None]
            blended = crop_matched * a + region * (1.0 - a)

        out[i, y0:y1, x0:x1, :3] = blended.to(dtype=out.dtype)
        out_mask[i, y0:y1, x0:x1] = alpha.clamp(0.0, 1.0)

    return out, out_mask


# ─── 人脸精准无痕贴回流水线（接了「人脸数据包」自动启用）───────────────────────
def _frame_to_f32_np(frame_hwc: torch.Tensor) -> np.ndarray:
    return np.ascontiguousarray(frame_hwc[..., :3].detach().float().clamp(0.0, 1.0).cpu().numpy())


def _soft_shrink_deadzone(v: float, thresh: float) -> float:
    """1-Lipschitz 软阈值死区：小残差严格归零消热浪，跨阈值斜率恒 <= 1.0 绝不产生陡跳。"""
    av = abs(float(v))
    if av <= thresh:
        return 0.0
    return math.copysign(av - float(thresh), float(v))


def _temporal_gaussian_1d(
    t_list: List[int],
    values: List[float],
    gates: List[float],
    window: int,
    sigma: float,
) -> List[float]:
    """5帧时域中值去单帧尖峰 + 真实帧间距1D高斯平滑（跳过拒贴帧）。"""
    n = len(values)
    if n <= 1 or window <= 1:
        return list(values)
    # 阶段 1：5 帧时域中值（|dt| <= 2），彻底掐掉模糊帧引起的单帧飞点
    med: List[float] = []
    for i in range(n):
        if gates[i] <= 1e-4:
            med.append(0.0)
            continue
        ti = int(t_list[i])
        nbrs = [
            float(values[j])
            for j in range(max(0, i - 2), min(n, i + 3))
            if gates[j] > 0.1 and abs(int(t_list[j]) - ti) <= 2
        ]
        med.append(float(np.median(nbrs)) if nbrs else float(values[i]))

    # 阶段 2：1D 时域高斯滤波
    half_w = max(0, int(window) // 2)
    sig = max(float(sigma), 1e-4)
    out: List[float] = []
    for i in range(n):
        if gates[i] <= 1e-4:
            out.append(0.0)
            continue
        ti = int(t_list[i])
        acc = 0.0
        wsum = 0.0
        for j in range(max(0, i - half_w), min(n, i + half_w + 1)):
            if gates[j] <= 0.1:
                continue
            dt = abs(int(t_list[j]) - ti)
            if dt > half_w:
                continue
            w = math.exp(-0.5 * ((float(dt) / sig) ** 2))
            acc += w * med[j]
            wsum += w
        out.append(acc / max(wsum, 1e-6))
    return out


def _feather_outer_and_occ_256(
    m_raw_256: np.ndarray,
    feather_px_256: float,
    expand_factor: float = 1.6,
) -> Tuple[np.ndarray, np.ndarray]:
    """将单帧原始遮罩拆分为连续外轮廓 C2 宽羽化场与内部防遮挡保留因子（下颌自动加宽，先空间羽化再时序平滑）。"""
    m_clamped = np.clip(m_raw_256, 0.0, 1.0).astype(np.float32)
    m_bin = (m_clamped >= 0.40).astype(np.uint8)
    if int(m_bin.sum()) == 0:
        return np.zeros_like(m_clamped, dtype=np.float32), np.ones_like(m_clamped, dtype=np.float32)
    contours, _ = cv2.findContours(m_bin, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if contours:
        m_outer = np.zeros_like(m_bin)
        cv2.drawContours(m_outer, contours, -1, 1, thickness=cv2.FILLED)
    else:
        m_outer = m_bin
    dt = cv2.distanceTransform(m_outer, cv2.DIST_L2, 5)
    # 若上游裁剪外扩偏紧（<1.5），适当放宽羽化带并用下颌 1.3x 渐变过渡消除贴回边缘紧绷感
    exp_boost = 1.0 + max(0.0, 1.50 - float(expand_factor)) * 0.60
    base_f = max(float(feather_px_256) * exp_boost, 2.0)
    yy = np.linspace(0.0, 1.0, m_outer.shape[0], dtype=np.float32)[:, None]
    jaw_mult = (1.0 + 0.30 * np.clip((yy - 0.48) / 0.25, 0.0, 1.0)).astype(np.float32)
    t_in = np.clip(dt / np.maximum(base_f * jaw_mult, 2.0), 0.0, 1.0)
    # Quintic smootherstep C2 连续过渡，杜绝梯度折线边界
    alpha_outer = (t_in * t_in * t_in * (10.0 + t_in * (-15.0 + 6.0 * t_in))).astype(np.float32)
    occ_keep = np.where(m_outer > 0, np.clip(m_clamped / 0.45, 0.0, 1.0), 1.0).astype(np.float32)
    return alpha_outer, occ_keep


def _normalized_blur_64(img64: np.ndarray, weight64: np.ndarray, sigma: float = 4.5) -> np.ndarray:
    """在 64×64 网格上用纯皮肤归一化卷积提取平滑光照场，彻底隔绝张嘴黑腔与黑发污染。"""
    w = np.clip(weight64.astype(np.float32), 0.0, 1.0)
    w_sum = float(w.sum())
    if w_sum >= 4.0:
        # 用有效像素加权中位数作无权重外围兜底基准
        valid_mask = w > 0.25
        fallback = np.median(img64[valid_mask], axis=0) if int(valid_mask.sum()) >= 4 else np.median(img64.reshape(-1, 3), axis=0)
    else:
        fallback = np.median(img64.reshape(-1, 3), axis=0)
    num = cv2.GaussianBlur(img64 * w[..., None], (0, 0), sigma)
    den = cv2.GaussianBlur(w, (0, 0), sigma)
    conf = np.clip(den / 0.12, 0.0, 1.0)[..., None]
    local_mean = num / np.maximum(den[..., None], 1e-4)
    return (conf * local_mean + (1.0 - conf) * fallback.reshape(1, 1, 3)).astype(np.float32)


def _load_auto_face_upscaler(device: torch.device) -> Tuple[Optional[Any], str]:
    """按优先级自动加载本地人脸/人像超分模型（FaceUpDAT 首选，无模型时静默回退程序化真肤质）。"""
    try:
        import folder_paths
        import comfy.utils
        from spandrel import ModelLoader, ImageModelDescriptor
    except Exception as exc:
        _LOG.info("[H3 主体还原·真肤质] 超分依赖不可用（%s），将仅使用参考人脸与自适应纹理合成。", exc)
        return None, ""

    try:
        from spandrel_extra_arches import EXTRA_REGISTRY
        from spandrel import MAIN_REGISTRY

        MAIN_REGISTRY.add(*EXTRA_REGISTRY)
    except Exception:
        pass

    try:
        names = list(folder_paths.get_filename_list("upscale_models") or [])
    except Exception:
        names = []
    if not names:
        return None, ""

    priorities = ("faceupdat", "faceup", "remacri", "siax", "ultrasharp", "realesrgan")
    chosen = ""
    for kw in priorities:
        for nm in names:
            if kw in nm.lower():
                chosen = nm
                break
        if chosen:
            break
    if not chosen:
        return None, ""

    try:
        path = folder_paths.get_full_path("upscale_models", chosen)
        if not path:
            return None, ""
        sd = comfy.utils.load_torch_file(path, safe_load=True)
        if "module.layers.0.residual_group.blocks.0.norm1.weight" in sd:
            sd = comfy.utils.state_dict_prefix_replace(sd, {"module.": ""})
        desc = ModelLoader().load_from_state_dict(sd).eval()
        if not isinstance(desc, ImageModelDescriptor):
            return None, ""
        desc.model.to(device)
        if device.type == "cuda":
            try:
                desc.model.half()
                with torch.no_grad():
                    _smoke = torch.zeros((1, 3, 64, 64), device=device, dtype=torch.float16)
                    _ = desc(_smoke)
                    del _smoke
            except Exception:
                desc.model.to(device=device, dtype=torch.float32)
        return desc, chosen
    except Exception as exc:
        _LOG.warning("[H3 主体还原·真肤质] 加载超分模型 %s 失败（%s），已平滑回退。", chosen, exc)
        return None, ""


def _run_face_upscaler_aligned_seq(
    upscaler: Any,
    aligned_crops_u8: List[np.ndarray],
    work_sz: int,
    device: torch.device,
) -> List[np.ndarray]:
    """
    先缩至 256×256 剥离 H3 视频 VAE 塑料蜡感中频，再批量送入 FaceUpDAT/人像超分模型重塑真毛孔与五官高频，
    并在标准对齐空间内做 3 帧运动自适应时域稳像锁死纹理（零 24Hz 闪烁、零运动拖影）。
    """
    n_f = len(aligned_crops_u8)
    if n_f == 0:
        return []
    model_scale = max(1, int(getattr(upscaler, "scale", 4)))
    in_edge = max(128, min(256, work_sz // model_scale)) if model_scale >= 2 else 256
    batch_sz = (12 if work_sz <= 512 else 6) if device.type == "cuda" else 2
    try:
        model_dtype = next(upscaler.model.parameters()).dtype
    except Exception:
        model_dtype = torch.float32
    raw_outs: List[np.ndarray] = []

    with torch.no_grad():
        for start in range(0, n_f, batch_sz):
            chunk = aligned_crops_u8[start : start + batch_sz]
            imgs_in = []
            for cu8 in chunk:
                c_ds = cv2.resize(cu8, (in_edge, in_edge), interpolation=cv2.INTER_AREA) if cu8.shape[:2] != (in_edge, in_edge) else cu8
                imgs_in.append(c_ds.astype(np.float32) / 255.0)
            t_in = torch.from_numpy(np.stack(imgs_in, axis=0)).movedim(-1, 1).to(device=device, dtype=model_dtype)
            try:
                t_out = upscaler(t_in).float().clamp(0.0, 1.0)
            except (RuntimeError, TypeError):
                if model_dtype != torch.float32 and hasattr(upscaler, "model"):
                    upscaler.model.to(device=device, dtype=torch.float32)
                    model_dtype = torch.float32
                    t_out = upscaler(t_in.float()).float().clamp(0.0, 1.0)
                else:
                    raise
            if int(t_out.shape[-2]) != work_sz or int(t_out.shape[-1]) != work_sz:
                t_out = F.interpolate(t_out, size=(work_sz, work_sz), mode="area" if int(t_out.shape[-2]) > work_sz else "bicubic")
            out_np = (t_out.movedim(1, -1).detach().cpu().numpy() * 255.0 + 0.5).clip(0.0, 255.0).astype(np.uint8)
            for k in range(out_np.shape[0]):
                raw_outs.append(np.ascontiguousarray(out_np[k]))
            del t_in, t_out, out_np

    if n_f < 3:
        return raw_outs

    # 对齐空间内 3 帧运动门控细节稳像：静止皮肤毛孔稳稳锁死，眨眼/说话瞬间细节绝不拖影
    blur_sig = 3.8 * (float(work_sz) / 512.0)
    motion_sig = 2.4 * (float(work_sz) / 512.0)
    lows: List[np.ndarray] = []
    hfs: List[np.ndarray] = []
    m_lows: List[np.ndarray] = []
    for i in range(n_f):
        df = raw_outs[i].astype(np.float32) / 255.0
        dl = cv2.GaussianBlur(df, (0, 0), blur_sig)
        lows.append(dl)
        hfs.append(df - dl)
        bf = cv2.resize(aligned_crops_u8[i], (work_sz, work_sz), interpolation=cv2.INTER_LINEAR).astype(np.float32) / 255.0 if aligned_crops_u8[i].shape[:2] != (work_sz, work_sz) else aligned_crops_u8[i].astype(np.float32) / 255.0
        m_lows.append(cv2.GaussianBlur(bf, (0, 0), motion_sig))

    locked_outs: List[np.ndarray] = [raw_outs[0]]
    for i in range(1, n_f - 1):
        md_prev = np.max(np.abs(m_lows[i] - m_lows[i - 1]), axis=-1)
        md_next = np.max(np.abs(m_lows[i + 1] - m_lows[i]), axis=-1)
        mot = np.maximum(md_prev, md_next)
        g_still = np.clip((0.032 - mot) / 0.018, 0.0, 1.0)[..., None]
        hf_sm = 0.25 * hfs[i - 1] + 0.50 * hfs[i] + 0.25 * hfs[i + 1]
        hf_mix = hfs[i] + 0.55 * g_still * (hf_sm - hfs[i])
        rec = np.clip(lows[i] + hf_mix, 0.0, 1.0)
        locked_outs.append(np.clip(rec * 255.0 + 0.5, 0.0, 255.0).astype(np.uint8))
    locked_outs.append(raw_outs[-1])
    return locked_outs


_SKIN_RELIEF_CACHE: Dict[Tuple[int, int], np.ndarray] = {}


def _build_canonical_skin_relief(work_sz: int, expand_factor: float) -> np.ndarray:
    """
    在标准对齐人脸坐标系 [work_sz, work_sz] 上生成确定性、逐帧物理锁定在脸部的解剖学真皮微浮雕场（零 24Hz 闪烁）：
    - Multi-scale 细胞状毛孔凹陷（T区/鼻翼更致密，脸颊/额头微椭圆舒展）+ 光影侧打高光棱边（微米级立体凹凸感）；
    - 极微弱交织皮沟网 + 14px 柔和生理微斑驳（打破 AI 磨皮“均匀蜡板感”）。
    """
    exp_q = int(round(float(expand_factor) * 100.0))
    key = (int(work_sz), exp_q)
    cached = _SKIN_RELIEF_CACHE.get(key)
    if cached is not None:
        return cached

    sz = int(work_sz)
    rng = np.random.default_rng(42017)

    # 1. 多尺度柔和孔洞点（模拟真实毛孔：稀疏于白噪，先稀疏点阵再按物理孔径渲染，零雪花感）
    # 以 1024px 特写为基准（512px 自动缩放保持真实物理像素密度）
    sc = float(sz) / 1024.0
    # 主毛孔层：约每 ~6.5px 一颗微孔（随机抖动网格避免规律棋盘纹）
    step1 = max(3, int(round(6.2 * sc)))
    gh1, gw1 = sz // step1, sz // step1
    grid_y, grid_x = np.mgrid[0:gh1, 0:gw1].astype(np.float32)
    jy = rng.uniform(-0.38, 0.38, size=(gh1, gw1)).astype(np.float32)
    jx = rng.uniform(-0.38, 0.38, size=(gh1, gw1)).astype(np.float32)
    py = np.clip(((grid_y + 0.5 + jy) * step1).round().astype(np.int32), 0, sz - 1)
    px = np.clip(((grid_x + 0.5 + jx) * step1).round().astype(np.int32), 0, sz - 1)
    amp1 = rng.uniform(0.45, 1.0, size=(gh1, gw1)).astype(np.float32)
    pits1 = np.zeros((sz, sz), dtype=np.float32)
    pits1[py.ravel(), px.ravel()] = amp1.ravel()

    # 用斜向差分核塑造真实侧光立体凹坑：暗孔心 + 轻微受光边缘反光
    pore_blur = cv2.GaussianBlur(pits1, (0, 0), max(0.85, 1.25 * sc))
    pore_blur /= max(float(pore_blur.std()), 1e-6)
    pore_rim = cv2.GaussianBlur(pits1, (0, 0), max(1.8, 2.7 * sc))
    pore_rim /= max(float(pore_rim.std()), 1e-6)
    # 凹陷中心负向微暗、周围微凸受光：(-1.0 * center + 0.55 * rim)
    pore_bump = (-0.75 * pore_blur + 0.45 * pore_rim).astype(np.float32)
    # 轻微斜向微起伏方向导数，呈现自然斜射日光下的微立体感
    gx = cv2.Sobel(pore_blur, cv2.CV_32F, 1, 0, ksize=3) * 0.14
    gy = cv2.Sobel(pore_blur, cv2.CV_32F, 0, 1, ksize=3) * 0.18
    pores_relief = (pore_bump - 0.5 * gx - 0.6 * gy)

    # 2. 次级细毛孔 & 微皮沟纹理（略精细 ~3.6px 尺度 + 微小有机分布）
    n2 = rng.normal(0.0, 1.0, size=(sz, sz)).astype(np.float32)
    micro_tex = cv2.GaussianBlur(n2, (0, 0), max(0.75, 1.05 * sc)) - cv2.GaussianBlur(n2, (0, 0), max(1.9, 2.8 * sc))
    micro_tex /= max(float(micro_tex.std()), 1e-6)

    # 3. 14px 有机微肌理慢变（消除蜡像/硅胶表面过度一致的平面感）
    low_var = cv2.GaussianBlur(n2, (0, 0), max(3.5, 6.5 * sc)) - cv2.GaussianBlur(n2, (0, 0), max(9.0, 16.0 * sc))
    low_var /= max(float(low_var.std()), 1e-6)

    # 4. 脸部区域空间密度调制：T区/鼻梁毛孔稍细密，苹果肌自然舒展，太阳穴/外缘轻柔减弱
    kps = fc.canonical_landmarks(sz, float(expand_factor))
    nose_pt = kps[2]
    yy, xx = np.mgrid[0:sz, 0:sz].astype(np.float32)
    d_nose = np.hypot(xx - float(nose_pt[0]), (yy - float(nose_pt[1])) * 0.85) / max(float(sz) * 0.28, 1.0)
    t_zone = np.exp(-0.5 * (d_nose ** 2)).astype(np.float32)
    zone_gain = 0.85 + 0.35 * t_zone

    # 合成标准化物理相对微浮雕（标准差 ~0.017 相对亮度，实际注入时再按缺损度与受光自适应调节）
    relief = (0.0125 * pores_relief + 0.0085 * micro_tex + 0.0055 * low_var) * zone_gain
    relief = (0.048 * np.tanh(relief / 0.048)).astype(np.float32)
    relief.setflags(write=False)
    if len(_SKIN_RELIEF_CACHE) >= 8:
        _SKIN_RELIEF_CACHE.clear()
    _SKIN_RELIEF_CACHE[key] = relief
    return relief


def _despike_hallucinated_filaments(
    rep_f32: np.ndarray,
    orig_f32: np.ndarray,
    dlow_work: Optional[np.ndarray],
    cls_512: Optional[np.ndarray],
) -> np.ndarray:
    """
    瞬态高光幻觉去刺器：
    1) 在鼻孔下方到上唇峰之间的人中窄走廊（philtrum），用横向 1D 开运算精准消掉任何竖向亮白拉丝异物（哪怕原片底图已有淡痕）；
    2) 在其余皮肤/唇部区域，对比闭环光照对齐后的原图，只压制原图本不存在的新生窄条亮斑，100% 保护牙齿(11)、双眼(4,5)与原生光泽。
    """
    if cls_512 is None:
        return rep_f32
    h, w = rep_f32.shape[:2]
    cls_w = cv2.resize(cls_512, (w, h), interpolation=cv2.INTER_NEAREST) if cls_512.shape[:2] != (h, w) else cls_512

    target = np.isin(cls_w, (1, 10, 12, 13)).astype(np.uint8)
    if int(target.sum()) < 64:
        return rep_f32

    # 严格排除牙齿(11)与双眼眉区(2,3,4,5)及其外扩边界，100% 保护眼神光与牙齿
    protect = np.isin(cls_w, (2, 3, 4, 5, 11)).astype(np.uint8)
    prot_px = max(3, int(round(w * 0.010)) | 1)
    protect_dil = cv2.dilate(protect, fc._ellipse_kernel(prot_px))
    allow = ((target > 0) & (protect_dil == 0)).astype(np.float32)
    allow = cv2.GaussianBlur(allow, (0, 0), max(1.0, float(w) / 384.0))

    # 通用 2D 形态学开运算
    k_sz = max(7, min(17, int(round(w * 0.015)) | 1))
    rep_open = cv2.morphologyEx(rep_f32, cv2.MORPH_OPEN, fc._ellipse_kernel(k_sz))

    # 定向横向 1D 开运算（hk ~ 3.2% 宽：33px@1024，可铲平较粗竖直拉丝而完整保留横向唇峰自然唇釉高光）
    hk = max(13, min(37, int(round(w * 0.032)) | 1))
    h_ker = cv2.getStructuringElement(cv2.MORPH_RECT, (hk, 1))
    y_rep = 0.299 * rep_f32[..., 0] + 0.587 * rep_f32[..., 1] + 0.114 * rep_f32[..., 2]

    # 精确锁定鼻小柱下缘到上唇峰之间的人中内侧走廊（避开左右外侧鼻孔，防止横向开运算把黑鼻孔阴影抹到鼻底）
    nose_m = (cls_w == 10).astype(np.uint8)
    ulip_m = (cls_w == 12).astype(np.uint8)
    philtrum_mask = np.zeros((h, w), dtype=np.float32)
    rep_for_hopen = rep_f32
    if int(nose_m.sum()) >= 32 and int(ulip_m.sum()) >= 32:
        yn, xn = np.where(nose_m > 0)
        yu, _ = np.where(ulip_m > 0)
        y_nmax = int(yn.max())
        y_utop, y_ubot = int(yu.min()), int(yu.max())
        x_mid = 0.5 * float(xn.min() + xn.max())
        x_half = max(10.0, 0.32 * float(xn.max() - xn.min()))
        py0 = max(0, y_nmax - max(4, int(round(h * 0.016))))
        py1 = min(h, max(y_utop + 6, y_ubot - 2))
        px0 = max(0, int(round(x_mid - x_half)))
        px1 = min(w, int(round(x_mid + x_half)))
        if py1 > py0 + 4 and px1 > px0 + 4:
            # 取人中纯皮肤中位数作为暗鼻孔屏蔽垫底色，防止暗鼻孔被 1D 开运算横向拖出黑带
            sub_skin = (cls_w[y_nmax : max(y_nmax + 4, y_utop), px0:px1] == 1) & (
                y_rep[y_nmax : max(y_nmax + 4, y_utop), px0:px1] > 0.25
            )
            if int(sub_skin.sum()) >= 16:
                phil_med_rgb = np.median(rep_f32[y_nmax : max(y_nmax + 4, y_utop), px0:px1][sub_skin], axis=0).astype(np.float32)
            else:
                face_skin = (cls_w == 1) & (y_rep > 0.25)
                phil_med_rgb = (
                    np.median(rep_f32[face_skin], axis=0).astype(np.float32)
                    if int(face_skin.sum()) >= 16
                    else np.array([0.55, 0.48, 0.44], dtype=np.float32)
                )
            phil_med_y = float(0.299 * phil_med_rgb[0] + 0.587 * phil_med_rgb[1] + 0.114 * phil_med_rgb[2])
            dark_hole = (y_rep < max(0.26, 0.72 * phil_med_y)).astype(np.uint8)
            if int(dark_hole.sum()) > 0:
                dk_k = max(5, int(round(w * 0.012)) | 1)
                dark_dil = cv2.dilate(dark_hole, fc._ellipse_kernel(dk_k))
                w_dark = cv2.GaussianBlur(dark_dil.astype(np.float32), (0, 0), max(1.5, float(w) / 384.0))[..., None]
                rep_for_hopen = rep_f32 * (1.0 - w_dark) + np.maximum(rep_f32, phil_med_rgb.reshape(1, 1, 3)) * w_dark

            p_box = np.zeros((h, w), dtype=np.float32)
            p_box[py0:py1, px0:px1] = 1.0
            p_box = cv2.GaussianBlur(p_box, (0, 0), max(3.5, float(w) / 96.0))
            p_allow = (((cls_w == 1) | (cls_w == 10) | (cls_w == 12)) & (protect_dil == 0)).astype(np.float32)
            philtrum_mask = np.clip(p_box * 1.15, 0.0, 1.0) * cv2.GaussianBlur(p_allow, (0, 0), max(1.0, float(w) / 384.0))

    rep_hopen = cv2.morphologyEx(rep_for_hopen, cv2.MORPH_OPEN, h_ker)

    y_open = 0.299 * rep_open[..., 0] + 0.587 * rep_open[..., 1] + 0.114 * rep_open[..., 2]
    y_hopen = 0.299 * rep_hopen[..., 0] + 0.587 * rep_hopen[..., 1] + 0.114 * rep_hopen[..., 2]

    orig_lit = np.clip(orig_f32 - dlow_work, 0.0, 1.0) if dlow_work is not None else orig_f32
    y_orig = 0.299 * orig_lit[..., 0] + 0.587 * orig_lit[..., 1] + 0.114 * orig_lit[..., 2]
    y_orig_tol = cv2.dilate(y_orig, fc._ellipse_kernel(max(3, (k_sz // 2) | 1)))

    # 通道 A：通用突变亮丝（vs 原图）
    w_gen = np.clip((y_rep - y_open - 0.045) / 0.055, 0.0, 1.0) * np.clip((y_rep - y_orig_tol - 0.050) / 0.065, 0.0, 1.0) * allow
    # 通道 B：人中竖向丝条专项消除（哪怕淡丝也压回两侧正常肤色/唇色）
    w_phil = np.clip((y_rep - y_hopen - 0.012) / 0.024, 0.0, 1.0) * philtrum_mask

    w_gen = np.clip(w_gen, 0.0, 0.94)[..., None]
    w_phil = np.clip(w_phil, 0.0, 0.96)[..., None]
    out = rep_f32 * (1.0 - w_gen) + rep_open * w_gen
    out = out * (1.0 - w_phil) + rep_hopen * w_phil
    return np.clip(out, 0.0, 1.0).astype(np.float32)


def _enhance_semantic_skin_details(
    rep_aligned_u8: np.ndarray,
    orig_u8: np.ndarray,
    dat_u8: Optional[np.ndarray],
    cls_512: Optional[np.ndarray],
    ref_detail_512: Optional[np.ndarray],
    dlow_64: Optional[np.ndarray],
    work_sz: int,
    orig_face_px: float,
    cell_a: int,
    expand_factor: float = 1.6,
) -> np.ndarray:
    """
    自适应分频语义真肤质精修：
    1) 自动测量当前帧皮肤平滑度（越磨皮增强越大，已清晰自动减力）；
    2) 按人脸像素大小自动分配细毛孔/真皮肌理 vs 眉眼轮廓锐度；
    3) 融合 FaceUpDAT 五官高频 + 2K 参考人脸微浮雕 + 物理锁定标准坐标的真皮毛孔立体凹凸 + 牙齿去黄校正 + 原片高分辨率真肌理回补。
    """
    def _to_work_f32(u8_im: np.ndarray) -> np.ndarray:
        if u8_im.shape[0] == work_sz and u8_im.shape[1] == work_sz:
            return u8_im.astype(np.float32) / 255.0
        interp = cv2.INTER_AREA if u8_im.shape[0] > work_sz else cv2.INTER_LANCZOS4
        return cv2.resize(u8_im, (work_sz, work_sz), interpolation=interp).astype(np.float32) / 255.0

    base_f = _to_work_f32(rep_aligned_u8)
    orig_f = _to_work_f32(orig_u8)
    y_base = (0.299 * base_f[..., 0] + 0.587 * base_f[..., 1] + 0.114 * base_f[..., 2]).astype(np.float32)

    if cls_512 is not None:
        cls_w = cv2.resize(cls_512, (work_sz, work_sz), interpolation=cv2.INTER_NEAREST) if cls_512.shape[:2] != (work_sz, work_sz) else cls_512
    else:
        cls_w = None

    # 1. 自动测定输入皮肤高频缺损度 (0.18~1.0)
    sc = float(work_sz) / 512.0
    hp_in = y_base - cv2.GaussianBlur(y_base, (0, 0), 1.6 * sc)
    if cls_w is not None and int(np.sum((cls_w == 1) | (cls_w == 10))) >= 200:
        sigma_in = float(np.std(hp_in[(cls_w == 1) | (cls_w == 10)]))
    else:
        c0, c1 = work_sz // 4, (work_sz * 3) // 4
        sigma_in = float(np.std(hp_in[c0:c1, c0:c1]))
    w_deficit = float(np.clip((0.025 - sigma_in) / 0.017, 0.20, 1.0))

    # 2. 按镜头远近自适应调节：近景/特写重真毛孔立体肌理，远景重眉眼鼻唇轮廓锐度
    w_closeup = float(np.clip((orig_face_px - 105.0) / 200.0, 0.0, 1.0))
    w_closeup = w_closeup * w_closeup * (3.0 - 2.0 * w_closeup)
    w_distant_boost = 1.0 + 0.25 * (1.0 - w_closeup)

    # 3. 物理受光调制：死暗影与过曝极高光少加毛孔，中间调及明暗交界最细腻立体
    w_light = np.clip(4.0 * y_base * (1.0 - y_base) - 0.05, 0.15, 1.0)[..., None]

    # 4. 计算 FaceUpDAT 三频段增强残差
    delta = np.zeros_like(base_f, dtype=np.float32)
    s1 = 1.6 * sc
    s2 = 4.6 * sc

    if dat_u8 is not None:
        dat_f = _to_work_f32(dat_u8)
        dat_b1 = cv2.GaussianBlur(dat_f, (0, 0), s1)
        dat_b2 = cv2.GaussianBlur(dat_b1, (0, 0), s2)
        base_b1 = cv2.GaussianBlur(base_f, (0, 0), s1)
        base_b2 = cv2.GaussianBlur(base_b1, (0, 0), s2)
        d_fine = (dat_f - dat_b1) - 0.55 * (base_f - base_b1)
        d_mid = (dat_b1 - dat_b2) - 0.65 * (base_b1 - base_b2)
        df_y = (0.299 * d_fine[..., 0] + 0.587 * d_fine[..., 1] + 0.114 * d_fine[..., 2])[..., None]
        dm_y = (0.299 * d_mid[..., 0] + 0.587 * d_mid[..., 1] + 0.114 * d_mid[..., 2])[..., None]
        d_fine = 0.65 * df_y + 0.35 * d_fine
        d_mid = 0.60 * dm_y + 0.40 * d_mid
    else:
        d_fine = np.zeros_like(base_f, dtype=np.float32)
        d_mid = np.zeros_like(base_f, dtype=np.float32)

    # 5. 参考人脸 2K 真毛孔 + 物理标准坐标解剖真皮微浮雕协同融合（单次受光调制，不再三重折损！）
    pore_relief_y = np.zeros((work_sz, work_sz, 1), dtype=np.float32)
    ref_strength = 0.0
    if ref_detail_512 is not None and w_closeup > 0.04:
        ref_f = ref_detail_512.astype(np.float32)
        if ref_f.shape[:2] != (work_sz, work_sz):
            ref_f = cv2.resize(ref_f, (work_sz, work_sz), interpolation=cv2.INTER_CUBIC)
        # 按参考图实际包含的皮肤高频纹理能量自适应分配：平滑参考图少取，高清纹理参考图多取
        ref_energy = float(np.std(ref_f))
        ref_strength = float(np.clip(ref_energy / 0.020, 0.25, 1.0)) * 0.85 * w_deficit * w_closeup
        pore_relief_y += (ref_f * ref_strength)[..., None]

    if w_closeup > 0.05:
        can_rel = _build_canonical_skin_relief(work_sz, expand_factor=expand_factor)
        # 若参考图已提供充足高清细节则互补，否则补足真人毛孔与真皮微凹凸
        can_gain = (0.75 + 0.45 * (1.0 - min(1.0, ref_strength))) * w_deficit * w_closeup
        pore_relief_y += (can_rel * can_gain)[..., None]

    pore_delta = pore_relief_y * np.maximum(base_f, 0.12)

    # 6. 特写高像素原片干净皮肤细节回补（当原片人脸大过采样格子时，救回 H3 压缩损失的真实毛孔）
    orig_hf_rescue = np.zeros_like(base_f, dtype=np.float32)
    if orig_face_px > float(cell_a) * 1.15:
        y_orig = (0.299 * orig_f[..., 0] + 0.587 * orig_f[..., 1] + 0.114 * orig_f[..., 2]).astype(np.float32)
        orig_lp = cv2.GaussianBlur(y_orig, (0, 0), 3.6 * sc)
        base_lp = cv2.GaussianBlur(y_base, (0, 0), 3.6 * sc)
        struct_sim = np.exp(-((orig_lp - base_lp) / 0.085) ** 2)
        orig_hp = (y_orig - cv2.GaussianBlur(y_orig, (0, 0), 1.8 * sc)) - (y_base - cv2.GaussianBlur(y_base, (0, 0), 1.8 * sc))
        orig_hf_rescue = (np.clip(orig_hp, -0.05, 0.05) * struct_sim * 0.45)[..., None]

    # 7. BiSeNet 19 类语义分器官精细注入
    if cls_w is not None:
        skin_m = np.isin(cls_w, (1, 10)).astype(np.float32)
        erode_k = max(3, int(round(3.0 * sc)) | 1)
        skin_inner = cv2.GaussianBlur(cv2.erode(skin_m, fc._ellipse_kernel(erode_k)), (0, 0), 1.5 * sc)[..., None]
        eye_m = cv2.GaussianBlur(np.isin(cls_w, (2, 3, 4, 5)).astype(np.float32), (0, 0), 1.0 * sc)[..., None]
        lip_m = cv2.GaussianBlur(np.isin(cls_w, (12, 13)).astype(np.float32), (0, 0), 1.0 * sc)[..., None]
        tooth_m = np.isin(cls_w, (11,)).astype(np.float32)[..., None]

        # 皮肤：FaceUpDAT 真高频 + 参考/解剖真毛孔凹凸 + 原片高像素回补
        w_sk = (0.65 + 0.35 * w_deficit) * skin_inner * w_light
        delta += w_sk * (0.95 * d_fine + 0.70 * d_mid + pore_delta + orig_hf_rescue)

        # 眉眼睫毛瞳孔：干净锐利，绝不叠毛孔浮雕
        delta += eye_m * ((1.10 * w_distant_boost) * d_fine + (0.80 * w_distant_boost) * d_mid)

        # 上下唇：保留竖向唇纹质感，同时非对称限幅彻底封杀唇周暗黑振铃
        lip_raw = 0.80 * d_fine + 0.60 * d_mid + 0.35 * pore_delta * w_light
        delta += lip_m * np.clip(lip_raw, -0.040, 0.055)

        # 牙齿去塑料黄气校正：适度减黄降饱和使牙釉质自然润亮
        if float(tooth_m.max()) > 0.1:
            ivory = np.stack([y_base * 1.01, y_base * 1.00, y_base * 0.97], axis=-1)
            tooth_bright = np.clip((y_base - 0.30) / 0.18, 0.0, 1.0)[..., None]
            tooth_corr = (ivory - base_f) * (0.26 * tooth_bright * tooth_m)
            delta += tooth_corr + tooth_m * np.clip(0.50 * d_fine, -0.035, 0.045)
    else:
        delta = (0.60 + 0.40 * w_deficit) * w_light * (0.90 * d_fine + 0.65 * d_mid + pore_delta)

    enhanced = np.clip(base_f + delta, 0.0, 1.0).astype(np.float32)

    # 8. 瞬态亮丝幻觉去刺（专杀第55帧类鼻孔到上唇亮白拉丝异物，不伤牙齿与眼神光）
    dlow_work = cv2.resize(dlow_64, (work_sz, work_sz), interpolation=cv2.INTER_LINEAR) if dlow_64 is not None else None
    enhanced = _despike_hallucinated_filaments(enhanced, orig_f, dlow_work, cls_512)
    return np.clip(enhanced * 255.0 + 0.5, 0.0, 255.0).astype(np.uint8)


def _smooth_float_seq_temporal(
    arrs: List[np.ndarray],
    t_list: List[int],
    window: int,
    sigma: float,
    clamp_low_thresh: float = -1.0,
) -> List[np.ndarray]:
    """沿真实帧号做 [H,W] 或 [H,W,C] float32 序列的 1D 高斯时序平滑。"""
    n = len(arrs)
    if n <= 1 or window <= 1:
        return [a.astype(np.float32, copy=False) for a in arrs]
    half_w = max(0, int(window) // 2)
    sig = max(float(sigma), 1e-4)
    out: List[np.ndarray] = []
    for i in range(n):
        ti = int(t_list[i])
        raw = arrs[i].astype(np.float32, copy=False)
        acc = np.zeros_like(raw, dtype=np.float32)
        wsum = 0.0
        for j in range(max(0, i - half_w), min(n, i + half_w + 1)):
            dt = abs(int(t_list[j]) - ti)
            if dt > half_w:
                continue
            w = math.exp(-0.5 * ((float(dt) / sig) ** 2))
            acc += w * arrs[j].astype(np.float32, copy=False)
            wsum += w
        sm = acc / max(wsum, 1e-6)
        if clamp_low_thresh > 0.0:
            sm = np.where(raw < clamp_low_thresh, np.minimum(sm, raw), sm)
        out.append(sm.astype(np.float32))
    return out


def _apply_ring_grain_match(
    rep_lit: torch.Tensor,
    orig_roi: torch.Tensor,
    alpha_hw: torch.Tensor,
    match_grain: float,
    seed: int,
) -> torch.Tensor:
    """从人脸外围干净皮肤/颈部提取高频微颗粒标准差并按比例混回修后脸区，消除塑料贴片感。"""
    g_w = float(max(0.0, min(1.0, match_grain)))
    if g_w <= 1e-3 or min(int(rep_lit.shape[0]), int(rep_lit.shape[1])) < 16:
        return rep_lit
    ring = (_dilate_2d((alpha_hw > 0.45).float(), 10) > 0.5) & (alpha_hw <= 0.15)
    if int(ring.sum().item()) < 48:
        ring = alpha_hw <= 0.15
    if int(ring.sum().item()) < 16:
        return rep_lit
    hf = orig_roi - _gaussian_blur_2d(orig_roi, sigma=1.0, radius=3)
    sigma_g = min(0.022, 1.4826 * float(hf[ring].abs().median().item()))
    if sigma_g <= 1e-4:
        return rep_lit
    gen = torch.Generator(device="cpu").manual_seed(int(seed))
    noise = torch.randn(
        (int(rep_lit.shape[0]), int(rep_lit.shape[1]), 1),
        generator=gen,
        dtype=torch.float32,
    ).to(device=rep_lit.device)
    grain = noise * (sigma_g * g_w * 0.85)
    return (rep_lit + grain * alpha_hw[..., None]).clamp(0.0, 1.0)


def _apply_distant_sharpness_match(
    rep_roi: torch.Tensor,
    orig_roi: torch.Tensor,
    alpha_hw: torch.Tensor,
    face_px: float,
    match_strength: float,
) -> torch.Tensor:
    """远景光学锐度匹配：防止极锐利的修复人脸硬贴在偏软的远景身体上产生“高清大头贴”违和感。"""
    s = float(max(0.0, min(1.0, match_strength)))
    if s <= 1e-3 or face_px >= 240.0:
        return rep_roi
    h, w = int(rep_roi.shape[0]), int(rep_roi.shape[1])
    if min(h, w) < 20:
        return rep_roi

    orig_y = _luminance(orig_roi)
    rep_y = _luminance(rep_roi)
    # 围绕人脸的外圈（脖子/头发/衣领）高频能量作为镜头实际清晰度基准
    in_face = alpha_hw > 0.5
    ring = (_dilate_2d(in_face.float(), max(4, int(round(face_px * 0.12)))) > 0.5) & (~in_face)
    if int(ring.sum().item()) < 32 or int(in_face.sum().item()) < 32:
        return rep_roi

    lap_k = _laplacian_kernel_2d(rep_roi.device, torch.float32)
    lap_orig = F.conv2d(F.pad(orig_y[None, None], (1, 1, 1, 1), mode="reflect"), lap_k)[0, 0]
    lap_rep = F.conv2d(F.pad(rep_y[None, None], (1, 1, 1, 1), mode="reflect"), lap_k)[0, 0]

    e_orig = float(lap_orig[ring].abs().mean().item())
    e_rep = float(lap_rep[in_face].abs().mean().item())
    if e_rep <= 1e-5 or e_rep <= e_orig * 1.35:
        return rep_roi

    ratio = min(4.0, e_rep / max(e_orig, 1e-4))
    # 远景系数：脸越小越需要柔和一点贴合镜头景深
    dist_w = max(0.0, min(1.0, (240.0 - face_px) / 160.0))
    sigma = min(1.35, 0.35 + 0.32 * (ratio - 1.35)) * s * (0.4 + 0.6 * dist_w)
    if sigma < 0.25:
        return rep_roi
    rad = max(1, int(math.ceil(sigma * 2.5)))
    softened = _gaussian_blur_2d(rep_roi, sigma=sigma, radius=rad)
    blend_w = min(0.65, 0.55 * s)
    return (rep_roi * (1.0 - blend_w) + softened * blend_w).clamp(0.0, 1.0)


def seamless_face_pasteback(
    repaired_video: torch.Tensor,
    original_video: torch.Tensor,
    face_data: Dict[str, Any],
    color_align: str = "自动全场景",
    multiband_blend: bool = True,
    face_mask_mode: str = "纯脸部（防遮挡）",
    face_feather_ratio: float = 0.10,
    shift_lock: bool = True,
    color_strength: float = 0.85,
    sharpness_match: float = 0.20,
    blend_strength: float = 1.0,
    auto_download_parser: bool = True,
    parser_model: str = "",
    parser_override: Any = None,
    detector_override: Any = None,
    temporal_smooth_win: int = 7,
    match_grain: float = 0.30,
    skin_detail_mode: str = "自动自适应（推荐）",
) -> Tuple[torch.Tensor, torch.Tensor]:
    """精准人脸无痕贴回流水线：拆宫格 → 5点+光流时序稳定锁正 → 先空间羽化再时间高斯锁边 → 时序光影对齐 → 逆仿射多频融合+微颗粒匹配。"""
    t0 = time.time()
    n_orig_vid, img_h, img_w = int(original_video.shape[0]), int(original_video.shape[1]), int(original_video.shape[2])
    out_mask = torch.zeros((n_orig_vid, img_h, img_w), dtype=torch.float32, device=original_video.device)
    eff_win = max(1, int(temporal_smooth_win))
    eff_color_w = 0.0 if color_align == "关闭" else float(max(0.0, min(1.0, color_strength)))
    eff_blend_w = float(max(0.0, min(1.0, blend_strength)))
    # 1080p/2K 高清成片对远景小脸减半额外柔化，保住高清远景五官锐度
    dist_sharp_eff = float(sharpness_match) * (0.50 if max(img_w, img_h) >= 1600 else 1.0)

    if not isinstance(face_data, dict) or not face_data.get("has_face"):
        _LOG.info("[H3 主体还原·人脸模式] 空镜头数据包（未检测到人脸），零拷贝原样透传原视频。")
        return original_video, out_mask

    slots = face_data.get("slots") or []
    n_rep = int(repaired_video.shape[0])
    n_data = int(face_data.get("orig_frames", n_orig_vid))
    n = min(n_orig_vid, n_rep, n_data)
    if n < n_orig_vid or n < n_data:
        _LOG.warning(
            "[H3 主体还原·人脸模式] 输入帧数不一致（原视频=%d、修复人脸视频=%d、人脸数据包=%d），将仅贴回前 %d 帧，其余帧保持原图。",
            n_orig_vid,
            n_rep,
            n_data,
            n,
        )
    if not slots or n < 1:
        return original_video, out_mask

    out = original_video.clone()

    atlas_w, atlas_h = int(face_data["atlas_size"][0]), int(face_data["atlas_size"][1])
    rep_h, rep_w = int(repaired_video.shape[1]), int(repaired_video.shape[2])
    sx = float(rep_w) / max(float(atlas_w), 1.0)
    sy = float(rep_h) / max(float(atlas_h), 1.0)
    expand_factor = float(face_data.get("expand_factor", 1.6))

    # ── 第 1A 遍：5 点关键点缩放/旋转/位移对齐 + 姿态合理性门控（用完立即释放 SCRFD 显存）──
    is_synthetic_parser_only = (parser_override is not None and detector_override is None)
    slot_aligns: List[Dict[int, Tuple[float, float, float, float]]] = [{} for _ in slots]
    slot_gates: List[Dict[int, float]] = [{} for _ in slots]
    gated_cnt = 0

    if shift_lock and not is_synthetic_parser_only:
        det_sess = None
        det = detector_override
        if det is None:
            d_path = fc.resolve_model_path("detector", auto_download=False, required=False)
            if d_path:
                try:
                    det_sess = fc.create_ort_session(d_path)
                    det = fc.SCRFDDetector(det_sess)
                except Exception as exc:
                    _LOG.warning("[H3 主体还原·人脸模式] SCRFD 加载失败（%s），5 点锁正降级为平移对齐。", exc)
                    det = None
        try:
            for s_idx, sr in enumerate(slots):
                x0_a, y0_a, cell_a = int(sr["x0"]), int(sr["y0"]), int(sr["cell_size"])
                cx0 = int(round(x0_a * sx))
                cy0 = int(round(y0_a * sy))
                cx1 = min(rep_w, max(cx0 + 1, int(round((x0_a + cell_a) * sx))))
                cy1 = min(rep_h, max(cy0 + 1, int(round((y0_a + cell_a) * sy))))

                fm = sr["frames"]
                active_f = [t for t in sorted(fm.keys()) if 0 <= t < n]
                by_track: Dict[int, List[int]] = {}
                for t in active_f:
                    by_track.setdefault(int(fm[t].get("track_id", 0)), []).append(t)

                for _tid, t_list in by_track.items():
                    ds_sz = max(48, min(256, cell_a))
                    sc_ds = float(ds_sz) / max(float(cell_a), 1.0)
                    raw_dx: List[float] = []
                    raw_dy: List[float] = []
                    raw_lsc: List[float] = []
                    raw_ang: List[float] = []
                    raw_g: List[float] = []
                    orig_g_ds: List[np.ndarray] = []
                    rep_g_ds: List[np.ndarray] = []
                    for t in t_list:
                        rep_cell_u8 = fc.tensor_frame_to_u8(repaired_video[t, cy0:cy1, cx0:cx1, :3])
                        if rep_cell_u8.shape[0] != cell_a or rep_cell_u8.shape[1] != cell_a:
                            rep_u8 = cv2.resize(rep_cell_u8, (cell_a, cell_a), interpolation=cv2.INTER_AREA)
                        else:
                            rep_u8 = rep_cell_u8
                        orig_fr_u8 = fc.tensor_frame_to_u8(original_video[t])
                        orig_u8 = cv2.warpAffine(
                            orig_fr_u8, fm[t]["M"], (cell_a, cell_a), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE
                        )
                        # Tier-1：仅用 SCRFD 5 点粗对齐，避免稠密光流误检把噪点带进时序滤波
                        dx_c, dy_c, lsc, ang, gw = fc.align_repaired_crop_by_kps(
                            det, rep_u8, fm[t].get("kps_crop"), orig_u8, refine_lk=False
                        )
                        raw_dx.append(dx_c)
                        raw_dy.append(dy_c)
                        raw_lsc.append(lsc)
                        raw_ang.append(ang)
                        raw_g.append(gw)
                        og = cv2.cvtColor(orig_u8, cv2.COLOR_RGB2GRAY)
                        rg = cv2.cvtColor(rep_u8, cv2.COLOR_RGB2GRAY)
                        if cell_a != ds_sz:
                            og = cv2.resize(og, (ds_sz, ds_sz), interpolation=cv2.INTER_AREA)
                            rg = cv2.resize(rg, (ds_sz, ds_sz), interpolation=cv2.INTER_AREA)
                        orig_g_ds.append(og)
                        rep_g_ds.append(rg)

                    # Tier-1 时域稳定（5 帧中值去尖峰 + 时域高斯平滑，缩放/旋转加 1-Lipschitz 死区防模糊帧热浪）
                    win_al = max(7, eff_win + 2) if eff_win > 1 else 1
                    sig_al = max(2.2, float(win_al) * 0.31)
                    sm_dx = _temporal_gaussian_1d(t_list, raw_dx, raw_g, window=win_al, sigma=sig_al)
                    sm_dy = _temporal_gaussian_1d(t_list, raw_dy, raw_g, window=win_al, sigma=sig_al)
                    sm_lsc = _temporal_gaussian_1d(t_list, raw_lsc, raw_g, window=win_al, sigma=sig_al)
                    sm_ca = _temporal_gaussian_1d(t_list, [math.cos(a) for a in raw_ang], raw_g, window=win_al, sigma=sig_al)
                    sm_sa = _temporal_gaussian_1d(t_list, [math.sin(a) for a in raw_ang], raw_g, window=win_al, sigma=sig_al)
                    sm_g_seq = _temporal_gaussian_1d(t_list, raw_g, [1.0] * len(raw_g), window=min(5, win_al), sigma=1.2)
                    apply_deadzone = (len(t_list) >= 3 and eff_win > 1)
                    half_c = 0.5 * float(cell_a)
                    for idx_l, t in enumerate(t_list):
                        gw = float(raw_g[idx_l])
                        if gw < 1.0 - 1e-6:
                            gated_cnt += 1
                        eff_g = 0.0 if gw <= 1e-4 else min(1.0, float(sm_g_seq[idx_l]))
                        slot_gates[s_idx][t] = eff_g
                        if gw > 1e-4:
                            dx1 = float(sm_dx[idx_l])
                            dy1 = float(sm_dy[idx_l])
                            lsc1 = float(sm_lsc[idx_l])
                            ang1 = float(math.atan2(sm_sa[idx_l], sm_ca[idx_l]))
                            if apply_deadzone:
                                lsc1 = _soft_shrink_deadzone(lsc1, 0.018)
                                ang1 = _soft_shrink_deadzone(ang1, math.radians(1.0))
                            sc1 = float(math.exp(lsc1))
                            # Tier-2：逐帧内脸五官 ECC 亚像素精锁，吃掉下游 H3/SeedVR2 产生的 24Hz 锯齿跳动
                            M1_ds = fc.compose_align_matrix(dx1 * sc_ds, dy1 * sc_ds, sc1, ang1, ds_sz, ds_sz)
                            rep_c_ds = cv2.warpAffine(
                                rep_g_ds[idx_l], M1_ds, (ds_sz, ds_sz), flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE
                            )
                            dx2, dy2, ang2, cc_t1, _w = fc.refine_align_inner_ecc(
                                orig_g_ds[idx_l],
                                rep_c_ds,
                                fm[t].get("kps_crop"),
                                expand_factor=expand_factor,
                                cell_size=cell_a,
                                ds_size=ds_sz,
                            )
                            if (
                                (math.hypot(dx1, dy1) > 6.0 or abs(sc1 - 1.0) > 0.05 or abs(math.degrees(ang1)) > 4.0)
                                and cc_t1 < 0.92
                            ):
                                dx0, dy0, ang0, cc_raw, _w0 = fc.refine_align_inner_ecc(
                                    orig_g_ds[idx_l],
                                    rep_g_ds[idx_l],
                                    fm[t].get("kps_crop"),
                                    expand_factor=expand_factor,
                                    cell_size=cell_a,
                                    ds_size=ds_sz,
                                )
                                if cc_raw >= 0.94 and cc_raw > cc_t1 + 0.04:
                                    dx1, dy1, sc1, ang1 = 0.0, 0.0, 1.0, 0.0
                                    dx2, dy2, ang2 = dx0, dy0, ang0
                            if abs(dx2) > 1e-4 or abs(dy2) > 1e-4 or abs(ang2) > 1e-5:
                                M1 = fc.compose_align_matrix(dx1, dy1, sc1, ang1, cell_a, cell_a)
                                M2 = fc.compose_align_matrix(dx2, dy2, 1.0, ang2, cell_a, cell_a)
                                M_tot = (np.vstack([M2, [0.0, 0.0, 1.0]]) @ np.vstack([M1, [0.0, 0.0, 1.0]]))[:2]
                                a_t, b_t = float(M_tot[0, 0]), float(M_tot[1, 0])
                                sc_tot = float(math.hypot(a_t, b_t))
                                ang_tot = float(math.atan2(b_t, a_t))
                                dx_tot = float((a_t * half_c - b_t * half_c + float(M_tot[0, 2])) - half_c)
                                dy_tot = float((b_t * half_c + a_t * half_c + float(M_tot[1, 2])) - half_c)
                                slot_aligns[s_idx][t] = (dx_tot, dy_tot, sc_tot, ang_tot)
                            else:
                                slot_aligns[s_idx][t] = (dx1, dy1, sc1, ang1)
                        else:
                            slot_aligns[s_idx][t] = (0.0, 0.0, 1.0, 0.0)
                    del orig_g_ds, rep_g_ds
        finally:
            fc.release_ort_session(det_sess)

    # ── 第 1C 遍：全自适应真人肤质超分与对齐空间3帧纹理锁定（与 SCRFD/BiSeNet 严格分时加载，显存零叠加）──
    enable_skin_refine = (str(skin_detail_mode or "自动自适应（推荐）") != "关闭") and not is_synthetic_parser_only
    ref_detail_512 = face_data.get("ref_detail_512") if isinstance(face_data, dict) else None
    slot_work_sizes: List[int] = []
    slot_dat_u8: List[Dict[int, np.ndarray]] = [{} for _ in slots]
    slot_enhanced_u8: List[Dict[int, np.ndarray]] = [{} for _ in slots]
    used_upscaler_name = ""

    for s_idx, sr in enumerate(slots):
        cell_a = int(sr["cell_size"])
        fm = sr["frames"]
        max_box_px = max((float(fm[t]["face_px"]) * expand_factor for t in fm if 0 <= t < n), default=float(cell_a))
        w_sz = 1024 if max_box_px > 520.0 else 512
        slot_work_sizes.append(w_sz)

    if enable_skin_refine:
        up_dev = original_video.device if original_video.device.type == "cuda" else (torch.device("cuda") if torch.cuda.is_available() else torch.device("cpu"))
        upscaler, used_upscaler_name = _load_auto_face_upscaler(up_dev)
        if upscaler is not None:
            try:
                for s_idx, sr in enumerate(slots):
                    x0_a, y0_a, cell_a = int(sr["x0"]), int(sr["y0"]), int(sr["cell_size"])
                    w_sz = slot_work_sizes[s_idx]
                    cx0 = int(round(x0_a * sx))
                    cy0 = int(round(y0_a * sy))
                    cx1 = min(rep_w, max(cx0 + 1, int(round((x0_a + cell_a) * sx))))
                    cy1 = min(rep_h, max(cy0 + 1, int(round((y0_a + cell_a) * sy))))
                    fm = sr["frames"]
                    active_f = [t for t in sorted(fm.keys()) if 0 <= t < n]
                    by_track_up: Dict[int, List[int]] = {}
                    for t in active_f:
                        by_track_up.setdefault(int(fm[t].get("track_id", 0)), []).append(t)

                    for _tid, t_list in by_track_up.items():
                        aligned_seq: List[np.ndarray] = []
                        for t in t_list:
                            rep_cell_u8 = fc.tensor_frame_to_u8(repaired_video[t, cy0:cy1, cx0:cx1, :3])
                            rep_u8 = (
                                cv2.resize(rep_cell_u8, (cell_a, cell_a), interpolation=cv2.INTER_AREA)
                                if (rep_cell_u8.shape[0] != cell_a or rep_cell_u8.shape[1] != cell_a)
                                else rep_cell_u8
                            )
                            dx_s, dy_s, sc_s, ang_s = slot_aligns[s_idx].get(t, (0.0, 0.0, 1.0, 0.0))
                            if shift_lock and (abs(dx_s) >= 0.15 or abs(dy_s) >= 0.15 or abs(sc_s - 1.0) >= 0.005 or abs(ang_s) >= 0.005):
                                M_al = fc.compose_align_matrix(dx_s, dy_s, sc_s, ang_s, cell_a, cell_a)
                                rep_al = cv2.warpAffine(rep_u8, M_al, (cell_a, cell_a), flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE)
                            else:
                                rep_al = rep_u8
                            aligned_seq.append(rep_al)
                        dat_outs = _run_face_upscaler_aligned_seq(upscaler, aligned_seq, work_sz=w_sz, device=up_dev)
                        for idx_l, t in enumerate(t_list):
                            slot_dat_u8[s_idx][t] = dat_outs[idx_l]
            finally:
                try:
                    del upscaler
                except Exception:
                    pass
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()

    # ── 第 1B 遍：BiSeNet 局部人脸语义遮罩 + 纯肤色归一化闭环锁光（与 SCRFD/Upscaler 分时加载）──
    parser_sess = None
    parser = parser_override
    used_bisenet = False
    if parser is None and face_mask_mode != "关键点凸包" and str(parser_model or "").strip() != fc.MODEL_NONE:
        p_path = fc.resolve_model_path(
            "parser",
            auto_download=auto_download_parser,
            required=False,
            selected=parser_model,
        )
        if p_path:
            try:
                parser_sess = fc.create_ort_session(p_path)
                parser = fc.BiSeNetParser(parser_sess)
                used_bisenet = True
            except Exception as exc:
                _LOG.warning("[H3 主体还原·人脸模式] BiSeNet 加载失败（%s），降级使用关键点解剖遮罩。", exc)
                parser = None
        else:
            _LOG.warning("[H3 主体还原·人脸模式] 未找到 BiSeNet 模型，已降级使用关键点解剖遮罩。")
    elif parser is not None and face_mask_mode != "关键点凸包":
        used_bisenet = True

    slot_masks: List[Dict[int, np.ndarray]] = []
    slot_color_deltas: List[Dict[int, np.ndarray]] = []
    slot_color_weights: List[Dict[int, float]] = []
    slot_wphoto: List[Dict[int, np.ndarray]] = []
    anat_256_cache: Optional[np.ndarray] = None

    try:
        feather_256 = max(2.0, min(42.0, (256.0 / max(expand_factor, 1.0)) * float(face_feather_ratio)))
        for s_idx, sr in enumerate(slots):
            x0_a, y0_a, cell_a = int(sr["x0"]), int(sr["y0"]), int(sr["cell_size"])
            w_sz = slot_work_sizes[s_idx]
            cx0 = int(round(x0_a * sx))
            cy0 = int(round(y0_a * sy))
            cx1 = min(rep_w, max(cx0 + 1, int(round((x0_a + cell_a) * sx))))
            cy1 = min(rep_h, max(cy0 + 1, int(round((y0_a + cell_a) * sy))))

            fm = sr["frames"]
            active_f = [t for t in sorted(fm.keys()) if 0 <= t < n]

            by_track = {}
            for t in active_f:
                tid = int(fm[t].get("track_id", 0))
                by_track.setdefault(tid, []).append(t)

            masks_map: Dict[int, np.ndarray] = {}
            color_map: Dict[int, np.ndarray] = {}
            cweight_map: Dict[int, float] = {}
            wphoto_map: Dict[int, np.ndarray] = {}

            for _tid, t_list in by_track.items():
                if shift_lock and is_synthetic_parser_only:
                    raw_dx_s: List[float] = []
                    raw_dy_s: List[float] = []
                    for t in t_list:
                        rep_c_u8 = fc.tensor_frame_to_u8(repaired_video[t, cy0:cy1, cx0:cx1, :3])
                        rep_u8_s = (
                            cv2.resize(rep_c_u8, (cell_a, cell_a), interpolation=cv2.INTER_AREA)
                            if (rep_c_u8.shape[0] != cell_a or rep_c_u8.shape[1] != cell_a)
                            else rep_c_u8
                        )
                        orig_fr_u8 = fc.tensor_frame_to_u8(original_video[t])
                        orig_u8_s = cv2.warpAffine(
                            orig_fr_u8, fm[t]["M"], (cell_a, cell_a), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE
                        )
                        dx_p, dy_p = fc.estimate_crop_shift(orig_u8_s, rep_u8_s)
                        raw_dx_s.append(-dx_p)
                        raw_dy_s.append(-dy_p)
                    ones_g = [1.0] * len(t_list)
                    sm_dx_s = _temporal_gaussian_1d(t_list, raw_dx_s, ones_g, window=max(5, eff_win) if eff_win > 1 else 1, sigma=1.5)
                    sm_dy_s = _temporal_gaussian_1d(t_list, raw_dy_s, ones_g, window=max(5, eff_win) if eff_win > 1 else 1, sigma=1.5)
                    for idx_l, t in enumerate(t_list):
                        slot_aligns[s_idx][t] = (float(sm_dx_s[idx_l]), float(sm_dy_s[idx_l]), 1.0, 0.0)
                        slot_gates[s_idx][t] = 1.0

                outer_seq: List[np.ndarray] = []
                occ_seq: List[np.ndarray] = []
                oskin_low64_seq: List[np.ndarray] = []
                rskin_low64_seq: List[np.ndarray] = []
                oskin_mean_y: List[float] = []
                rskin_mean_y: List[float] = []
                lfdiff64_seq: List[np.ndarray] = []
                organ64_seq: List[np.ndarray] = []
                cls_rep_seq: List[Optional[np.ndarray]] = []
                rep_al_seq: List[np.ndarray] = []
                orig_seq: List[np.ndarray] = []

                for t in t_list:
                    rep_cell_u8 = fc.tensor_frame_to_u8(repaired_video[t, cy0:cy1, cx0:cx1, :3])
                    rep_u8 = (
                        cv2.resize(rep_cell_u8, (cell_a, cell_a), interpolation=cv2.INTER_AREA)
                        if (rep_cell_u8.shape[0] != cell_a or rep_cell_u8.shape[1] != cell_a)
                        else rep_cell_u8
                    )
                    dx_s, dy_s, sc_s, ang_s = slot_aligns[s_idx].get(t, (0.0, 0.0, 1.0, 0.0))
                    if shift_lock and (abs(dx_s) >= 0.15 or abs(dy_s) >= 0.15 or abs(sc_s - 1.0) >= 0.005 or abs(ang_s) >= 0.005):
                        M_al = fc.compose_align_matrix(dx_s, dy_s, sc_s, ang_s, cell_a, cell_a)
                        rep_aligned = cv2.warpAffine(
                            rep_u8, M_al, (cell_a, cell_a), flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE
                        )
                    else:
                        rep_aligned = rep_u8

                    orig_fr_u8 = fc.tensor_frame_to_u8(original_video[t])
                    orig_u8 = cv2.warpAffine(
                        orig_fr_u8,
                        fm[t]["M"],
                        (cell_a, cell_a),
                        flags=cv2.INTER_LINEAR,
                        borderMode=cv2.BORDER_REPLICATE,
                    )
                    rep_al_seq.append(rep_aligned)
                    orig_seq.append(orig_u8)

                    kps_c = fm[t].get("kps_crop")
                    cls_rep_512: Optional[np.ndarray] = None
                    cls_orig_512: Optional[np.ndarray] = None
                    if parser is not None:
                        m_f, cls_rep_512, cls_orig_512 = fc.build_bisenet_face_mask(
                            parser=parser,
                            orig_crop_u8=orig_u8,
                            repaired_crop_u8=rep_aligned,
                            mask_mode=face_mask_mode,
                            orig_face_px=float(fm[t]["face_px"]),
                            expand_factor=expand_factor,
                            kps_crop=kps_c,
                            return_classes=True,
                        )
                        m_256_f = cv2.resize(m_f, (256, 256), interpolation=cv2.INTER_AREA) if m_f.shape[:2] != (256, 256) else m_f
                    else:
                        if kps_c is not None:
                            kps_256 = np.asarray(kps_c, dtype=np.float32) * (256.0 / max(float(cell_a), 1.0))
                            m_256_f = fc.build_anatomical_face_mask_from_kps(
                                256, kps_256, expand_factor=expand_factor, include_hair=(face_mask_mode == "脸部+头发")
                            )
                        else:
                            if anat_256_cache is None:
                                anat_256_cache = fc.build_anatomical_face_mask(
                                    256, expand_factor, include_hair=(face_mask_mode == "脸部+头发")
                                )
                            m_256_f = anat_256_cache
                    cls_rep_seq.append(cls_rep_512)

                    a_outer, occ_keep = _feather_outer_and_occ_256(m_256_f, feather_256, expand_factor=expand_factor)
                    outer_seq.append(a_outer)
                    occ_seq.append(occ_keep)

                    # 纯肤色归一化闭环光影场：彻底隔绝口腔黑腔与黑发，消除第12帧下唇发黑与第17->18/52->53帧光线跳变
                    o64 = cv2.resize(orig_u8, (64, 64), interpolation=cv2.INTER_AREA).astype(np.float32) / 255.0
                    r64 = cv2.resize(rep_aligned, (64, 64), interpolation=cv2.INTER_AREA).astype(np.float32) / 255.0
                    y_o64 = 0.299 * o64[..., 0] + 0.587 * o64[..., 1] + 0.114 * o64[..., 2]
                    y_r64 = 0.299 * r64[..., 0] + 0.587 * r64[..., 1] + 0.114 * r64[..., 2]

                    if cls_rep_512 is not None:
                        cls_r64 = cv2.resize(cls_rep_512, (64, 64), interpolation=cv2.INTER_NEAREST)
                        w_skin64 = np.where((cls_r64 == 1) | (cls_r64 == 10), 1.0, np.where(np.isin(cls_r64, (7, 8, 14)), 0.30, 0.0)).astype(np.float32)
                        if cls_orig_512 is not None:
                            cls_o64 = cv2.resize(cls_orig_512, (64, 64), interpolation=cv2.INTER_NEAREST)
                            # 若原图对应像素是口腔(11)/衣物(16)/头发(17)/帽子(18)/背景(0)，剔除采样防暗腔污染
                            bad_o = np.isin(cls_o64, (0, 11, 16, 17, 18))
                            w_skin64 = np.where(bad_o, 0.0, w_skin64)
                        # 暗腔与爆白高光硬屏蔽
                        w_skin64 *= ((y_o64 > 0.14) & (y_o64 < 0.92) & (y_r64 > 0.14) & (y_r64 < 0.92)).astype(np.float32)
                        if float(w_skin64.sum()) < 6.0:
                            w_skin64 = ((y_o64 > 0.18) & (y_r64 > 0.18) & (cv2.resize(m_256_f, (64, 64), interpolation=cv2.INTER_AREA) > 0.4)).astype(np.float32)
                        # 五官核心保护罩：豁免嘴唇/口腔/双眼被 w_photo 挖洞导致黑口腔透底
                        org_512 = np.isin(cls_rep_512, (2, 3, 4, 5, 10, 11, 12, 13)).astype(np.float32)
                        org_64 = cv2.GaussianBlur(cv2.resize(org_512, (64, 64), interpolation=cv2.INTER_AREA), (0, 0), 1.0)
                        organ64_seq.append(np.clip(org_64 * 1.15, 0.0, 0.96).astype(np.float32))
                    else:
                        w_skin64 = ((y_o64 > 0.16) & (y_r64 > 0.16) & (cv2.resize(m_256_f, (64, 64), interpolation=cv2.INTER_AREA) > 0.4)).astype(np.float32)
                        organ64_seq.append(np.zeros((64, 64), dtype=np.float32))

                    o_low = _normalized_blur_64(o64, w_skin64, sigma=4.5)
                    r_low = _normalized_blur_64(r64, w_skin64, sigma=4.5)
                    oskin_low64_seq.append(o_low)
                    rskin_low64_seq.append(r_low)
                    skin_b = w_skin64 > 0.3
                    oskin_mean_y.append(float(y_o64[skin_b].mean()) if int(skin_b.sum()) >= 4 else float(y_o64.mean()))
                    rskin_mean_y.append(float(y_r64[skin_b].mean()) if int(skin_b.sum()) >= 4 else float(y_r64.mean()))

                    d_instant = np.clip(o_low - r_low, -0.22, 0.22)
                    r_lit64 = np.clip(r64 + d_instant * eff_color_w, 0.0, 1.0)
                    r_mix64 = 0.5 * (r64 + r_lit64)
                    y_r_mix64 = 0.299 * r_mix64[..., 0] + 0.587 * r_mix64[..., 1] + 0.114 * r_mix64[..., 2]
                    y_o_lf = cv2.GaussianBlur(y_o64, (0, 0), 1.4)
                    y_r_lf = cv2.GaussianBlur(y_r_mix64, (0, 0), 1.4)
                    lfdiff64_seq.append(np.abs(y_o_lf - y_r_lf).astype(np.float32))

                sm_outer = _smooth_float_seq_temporal(
                    outer_seq, t_list, window=eff_win, sigma=max(1.0, float(eff_win) * 0.28), clamp_low_thresh=-1.0
                )
                occ_win = min(3, eff_win)
                sm_occ = _smooth_float_seq_temporal(
                    occ_seq, t_list, window=occ_win, sigma=0.9, clamp_low_thresh=0.35
                )
                # 闭环锁光：只对原片平滑光照场做时序平滑，补偿量瞬时追踪 rep_skin 彻底抵消上游批次闪光！
                sm_oskin = _smooth_float_seq_temporal(
                    oskin_low64_seq, t_list, window=max(7, eff_win) if eff_win > 1 else 1, sigma=2.0
                )
                sm_lf = _smooth_float_seq_temporal(
                    lfdiff64_seq, t_list, window=occ_win, sigma=0.9
                )

                for idx_l, t in enumerate(t_list):
                    final_a = np.clip(sm_outer[idx_l] * sm_occ[idx_l], 0.0, 1.0)
                    masks_map[t] = np.clip(final_a * 255.0 + 0.5, 0.0, 255.0).astype(np.uint8)
                    d_closed = np.clip(sm_oskin[idx_l] - rskin_low64_seq[idx_l], -0.24, 0.24).astype(np.float32)
                    color_map[t] = d_closed

                    # 自适应锁光强度：若检测到上游重绘存在大于原片的批次突变阶跃，自动推满至 1.0 锁死光影
                    cw_t = eff_color_w
                    if idx_l > 0 and eff_color_w > 1e-3:
                        dr = abs(rskin_mean_y[idx_l] - rskin_mean_y[idx_l - 1])
                        do = abs(oskin_mean_y[idx_l] - oskin_mean_y[idx_l - 1])
                        if dr > do + 0.006:
                            boost = min(1.0, (dr - do - 0.006) / 0.012)
                            cw_t = eff_color_w + (1.0 - eff_color_w) * boost
                    cweight_map[t] = float(cw_t)

                    raw_lf = lfdiff64_seq[idx_l]
                    eff_lf = np.where(raw_lf > 0.30, np.maximum(sm_lf[idx_l], raw_lf), sm_lf[idx_l])
                    u_ph = np.clip((0.28 - eff_lf) / 0.11, 0.0, 1.0)
                    w_ph = (u_ph * u_ph * (3.0 - 2.0 * u_ph)).astype(np.float32)
                    # 五官核心区豁免，绝不因开口/闭口微动在唇内挖出黑腔洞
                    w_ph = np.maximum(w_ph, organ64_seq[idx_l])
                    wphoto_map[t] = np.clip(w_ph * 255.0 + 0.5, 0.0, 255.0).astype(np.uint8)

                    if enable_skin_refine and not is_synthetic_parser_only:
                        dat_u8_t = slot_dat_u8[s_idx].pop(t, None)
                        slot_enhanced_u8[s_idx][t] = _enhance_semantic_skin_details(
                            rep_aligned_u8=rep_al_seq[idx_l],
                            orig_u8=orig_seq[idx_l],
                            dat_u8=dat_u8_t,
                            cls_512=cls_rep_seq[idx_l],
                            ref_detail_512=ref_detail_512,
                            dlow_64=d_closed * float(cw_t),
                            work_sz=w_sz,
                            orig_face_px=float(fm[t]["face_px"]),
                            cell_a=cell_a,
                            expand_factor=expand_factor,
                        )

            slot_masks.append(masks_map)
            slot_color_deltas.append(color_map)
            slot_color_weights.append(cweight_map)
            slot_wphoto.append(wphoto_map)
    finally:
        fc.release_ort_session(parser_sess)

    # ── 第 2 遍：逐帧流式紧致 ROI 逆仿射贴回 + 时序稳定光影对齐 + 远景锐度匹配 + 微颗粒匹配 + 3层拉普拉斯融合 ──

    for t in range(n):
        active_items: List[Tuple[float, int, Dict[str, Any]]] = []
        for s_idx, sr in enumerate(slots):
            ent = sr["frames"].get(t)
            if ent is not None and t in slot_masks[s_idx]:
                active_items.append((float(ent["face_px"]), s_idx, ent))
        if not active_items:
            continue

        # 按人脸尺寸从小到大贴回（远景人先贴，近景人压在上面，自然处理多人前后遮挡）
        active_items.sort(key=lambda x: x[0])
        frame_work = out[t, :, :, :3].float()
        frame_mask_acc = out_mask[t]

        for face_px, s_idx, ent in active_items:
            sr = slots[s_idx]
            x0_a, y0_a, cell_a = int(sr["x0"]), int(sr["y0"]), int(sr["cell_size"])
            cx0 = int(round(x0_a * sx))
            cy0 = int(round(y0_a * sy))
            cx1 = min(rep_w, max(cx0 + 1, int(round((x0_a + cell_a) * sx))))
            cy1 = min(rep_h, max(cy0 + 1, int(round((y0_a + cell_a) * sy))))
            cw, ch = cx1 - cx0, cy1 - cy0

            M_inv = ent["M_inv"]
            # 计算细胞四角映射回原图的紧致 ROI
            corners = np.array([[0.0, 0.0], [float(cell_a), 0.0], [float(cell_a), float(cell_a)], [0.0, float(cell_a)]], dtype=np.float32)
            pts_dst = corners @ M_inv[:, :2].T + M_inv[:, 2]
            margin = max(16, int(round(face_px * 0.22)))
            rx0 = max(0, int(math.floor(float(pts_dst[:, 0].min()))) - margin)
            ry0 = max(0, int(math.floor(float(pts_dst[:, 1].min()))) - margin)
            rx1 = min(img_w, int(math.ceil(float(pts_dst[:, 0].max()))) + margin)
            ry1 = min(img_h, int(math.ceil(float(pts_dst[:, 1].max()))) + margin)
            rw, rh = rx1 - rx0, ry1 - ry0
            if rw < 4 or rh < 4:
                continue

            # 若已完成自适应分频精修，直接取已对齐增强的帧（否则按原逻辑取解码帧并做5点对齐）
            enh_u8 = slot_enhanced_u8[s_idx].pop(t, None)
            if enh_u8 is not None:
                rep_cell_f = enh_u8.astype(np.float32) / 255.0
                cw, ch = int(rep_cell_f.shape[1]), int(rep_cell_f.shape[0])
            else:
                rep_cell_f = _frame_to_f32_np(repaired_video[t, cy0:cy1, cx0:cx1, :3])
                dx_s, dy_s, sc_s, ang_s = slot_aligns[s_idx].get(t, (0.0, 0.0, 1.0, 0.0))
                if shift_lock and (abs(dx_s) >= 0.15 or abs(dy_s) >= 0.15 or abs(sc_s - 1.0) >= 0.005 or abs(ang_s) >= 0.005):
                    M_al = fc.compose_align_matrix(
                        dx_s * (cw / float(cell_a)), dy_s * (ch / float(cell_a)), sc_s, ang_s, cw, ch
                    )
                    rep_cell_f = cv2.warpAffine(
                        rep_cell_f, M_al, (cw, ch), flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE
                    )

            # 远景抗混叠保锐贴回：当源特写远大于原片目标脸框时，先 INTER_AREA 面积积分下采样再 LANCZOS4 贴回
            dst_cell_px = max(64, int(round(face_px * expand_factor)))
            if min(cw, ch) > dst_cell_px * 1.65:
                pre_sz = max(64, int(round(dst_cell_px * 1.50)))
                if pre_sz < min(cw, ch):
                    rep_cell_f = cv2.resize(rep_cell_f, (pre_sz, pre_sz), interpolation=cv2.INTER_AREA)
                    cw, ch = pre_sz, pre_sz

            # 逆仿射矩阵适配当前（可能已超分）的 cell 尺寸并平移到 ROI 局部坐标
            M_roi_img = M_inv.copy().astype(np.float32)
            M_roi_img[:, 0] *= float(cell_a) / float(cw)
            M_roi_img[:, 1] *= float(cell_a) / float(ch)
            M_roi_img[0, 2] -= float(rx0)
            M_roi_img[1, 2] -= float(ry0)

            M_roi_msk = M_inv.copy().astype(np.float32)
            M_roi_msk[:, 0] *= float(cell_a) / 256.0
            M_roi_msk[:, 1] *= float(cell_a) / 256.0
            M_roi_msk[0, 2] -= float(rx0)
            M_roi_msk[1, 2] -= float(ry0)

            M_roi_64 = M_inv.copy().astype(np.float32)
            M_roi_64[:, 0] *= float(cell_a) / 64.0
            M_roi_64[:, 1] *= float(cell_a) / 64.0
            M_roi_64[0, 2] -= float(rx0)
            M_roi_64[1, 2] -= float(ry0)

            warp_flag = cv2.INTER_LANCZOS4 if face_px < 180.0 else cv2.INTER_CUBIC
            warped_rep_np = cv2.warpAffine(
                rep_cell_f, M_roi_img, (rw, rh), flags=warp_flag, borderMode=cv2.BORDER_REPLICATE
            )
            m_256_f = slot_masks[s_idx][t].astype(np.float32) / 255.0
            warped_m_np = cv2.warpAffine(
                m_256_f, M_roi_msk, (rw, rh), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=0.0
            )
            wph_64_f = slot_wphoto[s_idx][t].astype(np.float32) / 255.0
            warped_wph_np = cv2.warpAffine(
                wph_64_f, M_roi_64, (rw, rh), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE
            )
            gate_w = float(slot_gates[s_idx].get(t, 1.0))
            alpha_np = np.clip(
                warped_m_np * warped_wph_np * float(ent.get("fade", 1.0)) * gate_w * eff_blend_w, 0.0, 1.0
            ).astype(np.float32)

            rep_roi = torch.from_numpy(np.clip(warped_rep_np, 0.0, 1.0)).to(device=out.device, dtype=torch.float32)
            alpha = torch.from_numpy(alpha_np).to(device=out.device, dtype=torch.float32)
            orig_roi = frame_work[ry0:ry1, rx0:rx1, :3]

            if float(alpha.max().item()) <= 1e-4:
                continue

            # 时序平滑后的纯皮肤闭环光影与色温对齐（消除逐帧肤色闪烁与上游批次跳光）
            cw_frame = float(slot_color_weights[s_idx].get(t, eff_color_w))
            if cw_frame > 1e-3:
                dlow_np = cv2.warpAffine(
                    slot_color_deltas[s_idx][t], M_roi_64, (rw, rh), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE
                )
                delta_low = torch.from_numpy(np.clip(dlow_np, -0.24, 0.24)).to(device=out.device, dtype=torch.float32)
                if color_align == "仅暗部黑位":
                    y_rep = _luminance(rep_roi)
                    u_dark = ((0.36 - y_rep) / 0.20).clamp(0.0, 1.0)
                    w_dark = (u_dark * u_dark * (3.0 - 2.0 * u_dark))[..., None]
                    rep_lit = (rep_roi + delta_low.clamp(0.0, 0.20) * (cw_frame * w_dark)).clamp(0.0, 1.0)
                else:
                    rep_lit = (rep_roi + delta_low * cw_frame).clamp(0.0, 1.0)
            else:
                rep_lit = rep_roi

            # 远景光学锐度匹配（高清 1080p/2K 成片已自动减半模糊保留清晰度）
            if dist_sharp_eff > 1e-3:
                rep_lit = _apply_distant_sharpness_match(rep_lit, orig_roi, alpha, face_px, dist_sharp_eff)

            # 原片微颗粒匹配（若已启用真实肤质精修且微颗粒<=0.3，适度轻柔化避免冲淡真毛孔质感）
            eff_grain = float(match_grain) * (0.45 if (enable_skin_refine and used_upscaler_name) else 1.0)
            if eff_grain > 1e-3:
                rep_lit = _apply_ring_grain_match(rep_lit, orig_roi, alpha, eff_grain, seed=1337 + t * 97 + s_idx)

            # 按人脸尺寸动态扩展 3~6 层拉普拉斯多频融合，特写大脸过渡丝滑无痕；快速转头差异较大时自动收窄金字塔层数防透影
            if multiband_blend:
                pyr_lvls = max(3, min(6, int(round(math.log2(max(face_px, 48.0) / 24.0)))))
                k_mot = max(3, min(21, (int(round(max(face_px, 48.0) * 0.08)) // 2) * 2 + 1))
                low_rep = F.avg_pool2d(rep_lit.movedim(-1, 0).unsqueeze(0), kernel_size=k_mot, stride=1, padding=k_mot // 2)
                low_orig = F.avg_pool2d(orig_roi.movedim(-1, 0).unsqueeze(0), kernel_size=k_mot, stride=1, padding=k_mot // 2)
                ring_m = (alpha > 0.05) & (alpha < 0.95)
                if bool(ring_m.any()):
                    struct_diff = float((low_rep - low_orig).abs().squeeze(0).mean(dim=0)[ring_m].mean().item())
                else:
                    struct_diff = 0.0
                if struct_diff > 0.045:
                    pyr_lvls = min(pyr_lvls, 2 if struct_diff > 0.085 else 3)
                clean_w = ((alpha - 0.5) * 2.0).clamp(0.0, 1.0)[..., None]
                bg_clean = clean_w * rep_lit + (1.0 - clean_w) * orig_roi
                recon = _laplacian_blend(rep_lit, bg_clean, alpha, levels=pyr_lvls)
                if struct_diff > 0.060:
                    hard_alpha = alpha[..., None]
                    direct_mix = (rep_lit * hard_alpha + orig_roi * (1.0 - hard_alpha)).clamp(0.0, 1.0)
                    fade = min(0.65, (struct_diff - 0.060) / 0.080)
                    recon = recon * (1.0 - fade) + direct_mix * fade
                t_zero = (alpha / 0.04).clamp(0.0, 1.0)[..., None]
                recon_safe = (orig_roi + (recon.clamp(0.0, 1.0) - orig_roi) * t_zero).clamp(0.0, 1.0)
                blended = torch.where(alpha[..., None] > 1e-4, recon_safe, orig_roi)
            else:
                a = alpha[..., None]
                blended = torch.where(alpha[..., None] > 1e-4, (rep_lit * a + orig_roi * (1.0 - a)).clamp(0.0, 1.0), orig_roi)

            frame_work[ry0:ry1, rx0:rx1, :3] = blended
            frame_mask_acc[ry0:ry1, rx0:rx1] = torch.maximum(frame_mask_acc[ry0:ry1, rx0:rx1], alpha)

        out[t, :, :, :3] = frame_work.to(dtype=out.dtype)
        out_mask[t] = frame_mask_acc

    _LOG.info(
        "[H3 主体还原·人脸模式] 完成：%d 帧贴回（遮罩=%s/%s，真肤质=%s，5点锁正=%s，时序平滑=%d帧，颗粒匹配=%.2f，姿态拦截/衰减=%d 帧，多频融合=%s），用时 %.2f 秒",
        n,
        face_mask_mode,
        "BiSeNet" if used_bisenet else "关键点兜底",
        used_upscaler_name if (enable_skin_refine and used_upscaler_name) else ("程序+参考" if enable_skin_refine else "关闭"),
        "开" if shift_lock else "关",
        eff_win,
        float(match_grain),
        gated_cnt,
        "开" if multiband_blend else "关",
        time.time() - t0,
    )
    return out, out_mask


class MVExSubjectUncropEnhanced:
    """H3 主体还原：兼容原主体遮罩还原 + 新增无 SAM3 人脸精准无痕贴回。"""

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "裁剪图像": (
                    "IMAGE",
                    {
                        "tooltip": "主体模式：采样解码后的局部/全图画面；人脸模式：中间重绘/超分后的修复人脸视频（放首位以兼容旧工作流绕过直通）。"
                    },
                ),
                "原始图像": ("IMAGE", {"tooltip": "作为底图贴回的原视频帧（接 VAE 解码输出）。"}),
                "边框羽化": (
                    "INT",
                    {
                        "default": 24,
                        "min": 0,
                        "max": 512,
                        "step": 1,
                        "tooltip": "（主体遮罩模式）裁剪框四边向内羽化像素宽度（贴着画幅边缘的一侧不羽化）。",
                    },
                ),
                "遮罩外羽化": (
                    "INT",
                    {
                        "default": 14,
                        "min": 0,
                        "max": 256,
                        "step": 1,
                        "tooltip": "（主体遮罩模式）输入硬边遮罩时自动向外单向羽化的基准宽度（按 720p 短边比例自适应）。",
                    },
                ),
                "色彩对齐": (
                    ["自动全场景", "仅暗部黑位", "关闭"],
                    {
                        "default": "自动全场景",
                        "tooltip": "自动全场景：主体模式双向对齐边缘背景且不染衣服；人脸模式按原图局部皮肤光影与色温对齐。\n仅暗部黑位：只抬升偏黑暗底。\n关闭：仅做多频融合。",
                    },
                ),
                "多频融合": ("BOOLEAN", {"default": True, "tooltip": "开启 3 层拉普拉斯金字塔多频段融合，接缝更平顺。"}),
                "缩放方式": (
                    ["auto", "nearest-exact", "bilinear", "area", "bicubic", "lanczos"],
                    {
                        "default": "auto",
                        "tooltip": "（主体遮罩模式）裁剪图与边界框尺寸不同时使用的重采样方式。",
                    },
                ),
            },
            "optional": {
                "边界框": (
                    "BOUNDING_BOX",
                    {
                        "forceInput": True,
                        "tooltip": "（主体遮罩模式）连接主体裁剪的边界框；不接时自动按全画幅同尺寸遮罩合成。",
                    },
                ),
                "裁剪遮罩": (
                    "MASK",
                    {
                        "tooltip": "（主体遮罩模式）支持硬边 SAM3、RMBG 发丝软遮罩或任意模糊遮罩；连接「人脸数据包」时自动改用局部精准人脸解析遮罩。"
                    },
                ),
                "人脸数据包": (
                    "H3_FACE_DATA",
                    {
                        "forceInput": True,
                        "tooltip": "连接「H3 人脸追踪提取」输出的「人脸数据包」。接上后自动切换为无 SAM3 精准人脸无痕贴回模式；不接则 100% 走原有主体遮罩还原逻辑。",
                    },
                ),
                "人脸解析模型": (
                    fc.list_local_models("parser", include_none=True),
                    {
                        "default": fc.MODEL_AUTO,
                        "tooltip": "（人脸模式）手动选择 BiSeNet 19 类语义解析 ONNX 模型（bisenet_resnet_34.onnx，防手/头发挡脸）。\n将手动下载的模型放到 models/h3_face/ 或 models/face_parsing/ 后重启即可在此选择；选「不使用」则直接走关键点解剖遮罩。",
                    },
                ),
                "人脸遮罩模式": (
                    ["纯脸部（防遮挡）", "脸部+耳颈", "脸部+头发", "关键点凸包"],
                    {
                        "default": "纯脸部（防遮挡）",
                        "advanced": True,
                        "tooltip": "（人脸模式）纯脸部（防遮挡）：用 BiSeNet 仅抠皮肤+眉眼鼻嘴，自动避开手/话筒/衣物/头发遮挡，绝不碰背景。\n脸部+耳颈 / 脸部+头发：扩大替换范围。\n关键点凸包：不加载 BiSeNet，纯几何解剖遮罩。",
                    },
                ),
                "人脸羽化比例": (
                    "FLOAT",
                    {
                        "default": 0.10,
                        "min": 0.02,
                        "max": 0.30,
                        "step": 0.01,
                        "advanced": True,
                        "tooltip": "（人脸模式）按原视频人脸实际像素宽度动态内缩羽化的比例（0.10 表示 100px 人脸羽化 10px），远景近景都自然且不溢边。",
                    },
                ),
                "重绘位移锁正": (
                    "BOOLEAN",
                    {
                        "default": True,
                        "advanced": True,
                        "tooltip": "（人脸模式）通过相位相关自动校正 H3 重绘产生的 1~4px 亚像素漂移，防止脸在头上轻微晃动。",
                    },
                ),
                "光影对齐强度": (
                    "FLOAT",
                    {
                        "default": 0.85,
                        "min": 0.0,
                        "max": 1.0,
                        "step": 0.05,
                        "advanced": True,
                        "tooltip": "（人脸模式）保留原视频脸部低频光照方向与色温的强度（仅保留修复图清晰五官高频，消除色偏与贴片感）。",
                    },
                ),
                "远景锐度匹配": (
                    "FLOAT",
                    {
                        "default": 0.20,
                        "min": 0.0,
                        "max": 1.0,
                        "step": 0.05,
                        "advanced": True,
                        "tooltip": "（人脸模式）远景小脸修复后若比周围身体过锐，轻微匹配镜头焦平面清晰度避免“高清大头贴”感；设 0 则保持 100% 原始锐度。",
                    },
                ),
                "修复强度": (
                    "FLOAT",
                    {
                        "default": 1.0,
                        "min": 0.0,
                        "max": 1.0,
                        "step": 0.05,
                        "advanced": True,
                        "tooltip": "（人脸模式）最终修复人脸与原图人脸的混合权重。",
                    },
                ),
                "自动下载解析模型": (
                    "BOOLEAN",
                    {
                        "default": True,
                        "advanced": True,
                        "tooltip": "（人脸模式）本地未找到 bisenet_resnet_34.onnx 时自动下载到 models/h3_face/；下载失败或关闭时自动降级为关键点解剖遮罩。",
                    },
                ),
                "遮罩时序平滑窗口": (
                    "INT",
                    {
                        "default": 7,
                        "min": 1,
                        "max": 15,
                        "step": 2,
                        "advanced": True,
                        "tooltip": "（人脸模式）在对齐人脸空间沿时间轴对融合遮罩、光影与对齐参数做高斯平滑的帧窗口（推荐 7 帧），彻底消除脸部边缘像蜡烛火焰上方的热浪扭动/沸腾感；设 1 关闭时序平滑。",
                    },
                ),
                "原片颗粒匹配": (
                    "FLOAT",
                    {
                        "default": 0.30,
                        "min": 0.0,
                        "max": 1.0,
                        "step": 0.05,
                        "advanced": True,
                        "tooltip": "（人脸模式）提取原片周围皮肤/颈部的高频微颗粒标准差并按比例融合到修后脸部，消除修脸过于光滑导致的“贴片/塑料感”；设 0 关闭。",
                    },
                ),
                "真人肤质精修": (
                    ["自动自适应（推荐）", "关闭"],
                    {
                        "default": "自动自适应（推荐）",
                        "advanced": True,
                        "tooltip": "（人脸模式）自动调用本地 FaceUpDAT/人像超分模型与参考人脸做三频段语义真毛孔、睫毛、唇纹与自然牙齿重建，并按每帧清晰度、人脸远近与受光自动调节强度。",
                    },
                ),
            },
        }

    RETURN_TYPES = ("IMAGE", "MASK")
    RETURN_NAMES = ("图像", "遮罩")
    FUNCTION = "uncrop"
    CATEGORY = CATEGORY
    DESCRIPTION = (
        "H3 主体还原（原 MVEx 主体还原优化版升级）：\n"
        "· 不接「人脸数据包」：完整保留通用主体遮罩还原（自适应硬边/发丝/宽模糊、防漏底、双向色彩对齐、3层多频融合）；\n"
        "· 接上「H3 人脸追踪提取」的「人脸数据包」：自动切换为无 SAM3 精准人脸无痕贴回（拆宫格、微位移锁正、BiSeNet 防遮挡纯脸遮罩、皮肤光影对齐与锐度匹配，人脸以外零改动）。"
    )

    def uncrop(
        self,
        裁剪图像,
        原始图像,
        边框羽化=24,
        遮罩外羽化=14,
        色彩对齐="自动全场景",
        多频融合=True,
        缩放方式="auto",
        边界框=None,
        裁剪遮罩=None,
        人脸数据包=None,
        人脸解析模型=fc.MODEL_AUTO,
        人脸遮罩模式="纯脸部（防遮挡）",
        人脸羽化比例=0.10,
        重绘位移锁正=True,
        光影对齐强度=0.85,
        远景锐度匹配=0.20,
        修复强度=1.0,
        自动下载解析模型=True,
        遮罩时序平滑窗口=7,
        原片颗粒匹配=0.30,
        真人肤质精修="自动自适应（推荐）",
    ):
        if 人脸数据包 is not None:
            out, mask = seamless_face_pasteback(
                repaired_video=裁剪图像,
                original_video=原始图像,
                face_data=人脸数据包,
                color_align=色彩对齐,
                multiband_blend=bool(多频融合),
                face_mask_mode=人脸遮罩模式,
                face_feather_ratio=float(人脸羽化比例),
                shift_lock=bool(重绘位移锁正),
                color_strength=float(光影对齐强度),
                sharpness_match=float(远景锐度匹配),
                blend_strength=float(修复强度),
                auto_download_parser=bool(自动下载解析模型),
                parser_model=str(人脸解析模型 or fc.MODEL_AUTO),
                temporal_smooth_win=int(遮罩时序平滑窗口),
                match_grain=float(原片颗粒匹配),
                skin_detail_mode=str(真人肤质精修 or "自动自适应（推荐）"),
            )
            return (out, mask)

        out, mask = seamless_subject_uncrop_enhanced(
            cropped_images=裁剪图像,
            original_images=原始图像,
            border_feather=int(边框羽化),
            mask_feather=int(遮罩外羽化),
            color_align=色彩对齐,
            multiband_blend=bool(多频融合),
            resize_method=缩放方式,
            bboxes=边界框,
            cropped_masks=裁剪遮罩,
        )
        return (out, mask)


NODE_CLASS_MAPPINGS = {"MVEx_SubjectUncropEnhanced": MVExSubjectUncropEnhanced}
NODE_DISPLAY_NAME_MAPPINGS = {"MVEx_SubjectUncropEnhanced": "H3 主体还原"}
