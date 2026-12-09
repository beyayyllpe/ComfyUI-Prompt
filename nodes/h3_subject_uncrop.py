"""
h3_subject_uncrop.py — 显式通用节点：MVEx 主体还原优化版 (MVEx_SubjectUncropEnhanced)

核心能力（4K 双遍流式零堆积）：
1. 自适应任意上游遮罩（自动测算边缘像素宽度，兼容裸 SAM3 硬遮罩、RMBG 发丝软遮罩与任意参数 GrowMaskWithBlur）；
2. 全通道 RGB 内容感知防漏底锁核（白衣/黑衣/同亮度红绿撞色均无重影，绝不碰未遮罩配角）；
3. 全色彩/白天黑夜双向空间色差对齐（自动对齐偏黑/发灰/偏色背景，并通过空间衰减+背景色门控保护人物深色/彩色衣服零染色）；
4. 平滑净核 3 层拉普拉斯金字塔多频融合；不接边界框时自动按全画幅同尺寸遮罩合成。
"""

import logging
import math

import torch
import torch.nn.functional as F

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


def _gaussian_kernel_1d(sigma, radius, device, dtype):
    coords = torch.arange(-radius, radius + 1, device=device, dtype=dtype)
    k = torch.exp(-(coords * coords) / (2.0 * sigma * sigma))
    return k / k.sum()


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
    """3 层拉普拉斯金字塔多频段融合（高频保持锐利贴合，低频跨羽化带平滑过渡）。"""
    h, w = int(fg.shape[0]), int(fg.shape[1])
    if min(h, w) < 24:
        a = alpha[..., None]
        return fg * a + bg * (1.0 - a)

    g_fg = [fg]
    g_bg = [bg]
    g_m = [alpha]
    for _ in range(levels):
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
        _LOG.warning(f"[MVEx 主体还原优化版] 输入帧数不一致（{got}），将取前 {n} 帧")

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
    """通用全场景双遍流式主体还原实现。"""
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
            ba_s = _border_feather_mask(x0, y0, srw, srh, img_w, img_h, max(4, int(round(border_feather * scale))), out.device, torch.float32)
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
        delta_grid, bg_grid, has_color_field = _solve_spatial_fields(wd_list, wbg_list, w_list, med_d_list, med_bg_list, valid_flags)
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
                        shield_q = _gaussian_blur_2d(_erode_2d((fg_q >= 0.5).to(torch.float32), erode_steps), sigma=3.0, radius=9).clamp(0.0, 1.0)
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

    return out


class MVExSubjectUncropEnhanced:
    """MVEx 主体还原优化版：支持任意遮罩形态与全场景色彩自适应无缝回贴。"""

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "裁剪图像": ("IMAGE", {"tooltip": "采样解码后的局部/全图画面（放首位以兼容绕过节点直通生成画面）。"}),
                "原始图像": ("IMAGE", {"tooltip": "作为底图贴回的原视频帧。"}),
                "边框羽化": ("INT", {"default": 24, "min": 0, "max": 512, "step": 1, "tooltip": "裁剪框四边向内羽化像素宽度（贴着画幅边缘的一侧不羽化）。"}),
                "遮罩外羽化": ("INT", {"default": 14, "min": 0, "max": 256, "step": 1, "tooltip": "输入硬边遮罩（如直接接 SAM3 未接模糊节点）时自动向外单向羽化的基准宽度（按 720p 短边比例自适应）。"}),
                "色彩对齐": (["自动全场景", "仅暗部黑位", "关闭"], {"default": "自动全场景", "tooltip": "自动全场景：白天黑夜全色彩双向对齐边缘背景，同时门控保护人物深色/彩色衣服零染色。\n仅暗部黑位：只抬升偏黑舞台暗底。\n关闭：只做防漏底与多频融合。"}),
                "多频融合": ("BOOLEAN", {"default": True, "tooltip": "开启 3 层拉普拉斯金字塔多频段融合，接缝更平顺。"}),
                "缩放方式": (["auto", "nearest-exact", "bilinear", "area", "bicubic", "lanczos"], {"default": "auto", "tooltip": "裁剪图与边界框尺寸不同时使用的重采样方式（auto=放大用 bicubic，缩小用 lanczos）。"}),
            },
            "optional": {
                "边界框": ("BOUNDING_BOX", {"forceInput": True, "tooltip": "连接 MVEx 主体裁剪的边界框；不接时自动按全画幅同尺寸遮罩合成，通用任意工作流。"}),
                "裁剪遮罩": ("MASK", {"tooltip": "支持任意遮罩：裸 SAM3 硬遮罩、RMBG 发丝软遮罩或任意 GrowMaskWithBlur 遮罩均自动适配。"}),
            },
        }

    RETURN_TYPES = ("IMAGE",)
    RETURN_NAMES = ("图像",)
    FUNCTION = "uncrop"
    CATEGORY = CATEGORY
    DESCRIPTION = "MVEx 主体还原的显式通用升级版：自动适配硬边/发丝/宽模糊任意遮罩，全通道 RGB 防漏底，白天黑夜双向色差对齐且不染人物衣服，支持 4K 流式低内存运行。"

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
    ):
        out = seamless_subject_uncrop_enhanced(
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
        return (out,)


NODE_CLASS_MAPPINGS = {"MVEx_SubjectUncropEnhanced": MVExSubjectUncropEnhanced}
NODE_DISPLAY_NAME_MAPPINGS = {"MVEx_SubjectUncropEnhanced": "MVEx 主体还原优化版"}
