# -*- coding: utf-8 -*-
"""
h3_face_refine.py — H3 人脸追踪提取节点 (H3FaceExtract)

定位：接在 VAE 解码之后（像素空间），配合「H3 主体还原」节点构成无 SAM3 精准人脸重绘链路：
  VAE 解码 ─▶ [H3 人脸追踪提取] ─▶ (稳定摆正的 512×512 特写 / 多人宫格视频 + 人脸数据包 + 帧数)
                                       │
                        【中间：MiniMax H3（shift=12 下 BasicScheduler denoise 请设 0.04~0.08，
                          填 0.30~0.45 实际加噪达 84%~91% 会重画假脸）或 SeedVR2 视频超分】
                                       │
  VAE 解码 + 修复后人脸视频 + 人脸数据包 ─▶ [H3 主体还原] ─▶ 最终视频（只修人脸，其余像素零改动）
"""
from __future__ import annotations

import logging
import math
import time
from typing import Any, Dict, List, Optional, Tuple

import cv2
import numpy as np
import torch

try:
    import _h3_face_core as fc
except ImportError:
    from . import _h3_face_core as fc

_LOG = logging.getLogger("ComfyUI-Prompt.h3_face_refine")
CATEGORY = "自定义/H3视频"


def _pick_cell_size(requested_cell: int, grid: int, max_atlas_edge: int) -> int:
    """保证单脸格与最终 Atlas 总尺寸均为 32 的倍数，且不超过拼图最大边长（保护 RTX 3080 20GB 显存）。"""
    req = max(128, int(round(requested_cell / 32.0)) * 32)
    if grid <= 1:
        return req
    max_per_cell = max(128, (int(max_atlas_edge) // grid // 32) * 32)
    return min(req, max_per_cell)


def _match_track_by_reference(
    tracks: List[Dict[str, Any]],
    video: torch.Tensor,
    ref_image: torch.Tensor,
    detector: fc.SCRFDDetector,
    auto_download: bool,
    rec_model: str = "",
) -> Dict[str, Any]:
    """单人模式且接入了「参考人脸」：用 ArcFace 特征比对精准锁定对应角色。"""
    ref_u8 = fc.tensor_frame_to_u8(ref_image[0])
    ref_dets = detector.detect(ref_u8, det_thresh=0.30, min_face_px=16, enable_tiled_boost=True)
    if not ref_dets:
        _LOG.warning("[H3 人脸追踪提取] 「参考人脸」里未检测到人脸，回退为自动选择最显著主角。")
        return tracks[0]

    def _ref_face_rank(d):
        bw = max(1.0, float(d["bbox"][2] - d["bbox"][0]))
        bh = max(1.0, float(d["bbox"][3] - d["bbox"][1]))
        kps = d["kps"]
        eye_dx = abs(float(kps[1][0] - kps[0][0]))
        eye_mid_x = 0.5 * (float(kps[0][0]) + float(kps[1][0]))
        nose_off = abs(float(kps[2][0]) - eye_mid_x) / max(eye_dx, 1.0)
        frontal_bonus = max(0.25, 1.0 - 0.85 * nose_off) * min(1.0, (eye_dx / bw) / 0.28)
        return (bw * bh) * (float(d["score"]) ** 2) * frontal_bonus

    ref_det = max(ref_dets, key=_ref_face_rank)

    if str(rec_model or "").strip() == fc.MODEL_NONE:
        _LOG.info("[H3 人脸追踪提取] 认人模型已设为「不使用」，直接选择最显著主角。")
        return tracks[0]
    rec_path = fc.resolve_model_path("recognizer", auto_download=auto_download, required=False, selected=rec_model)
    if not rec_path:
        _LOG.warning("[H3 人脸追踪提取] 未找到 ArcFace 模型 (w600k_r50.onnx)，无法按参考图认人，回退为最显著主角。")
        return tracks[0]

    rec_sess = None
    try:
        rec_sess = fc.create_ort_session(rec_path)
        embedder = fc.ArcFaceEmbedder(rec_sess)
        ref_feat = embedder.embed(ref_u8, ref_det["kps"])

        best_tr = tracks[0]
        best_sim = -2.0
        for tr in tracks:
            # 抽样该轨迹中检测得分最高且人脸较大的最多 8 帧计算中位特征
            real_fs = [f for f, d in tr["frames"].items() if not d.get("interpolated")]
            if not real_fs:
                continue
            real_fs.sort(
                key=lambda f: float(tr["frames"][f]["score"])
                * float(tr["frames"][f]["bbox"][2] - tr["frames"][f]["bbox"][0]),
                reverse=True,
            )
            sample_fs = real_fs[:8]
            feats = []
            for f_idx in sample_fs:
                fr_u8 = fc.tensor_frame_to_u8(video[f_idx])
                feats.append(embedder.embed(fr_u8, tr["frames"][f_idx]["kps"]))
            mean_feat = np.mean(np.stack(feats, axis=0), axis=0)
            mean_feat /= max(float(np.linalg.norm(mean_feat)), 1e-6)
            sim = float(np.dot(ref_feat, mean_feat))
            if sim > best_sim:
                best_sim = sim
                best_tr = tr

        _LOG.info(
            "[H3 人脸追踪提取] 参考人脸认人完成：命中轨迹 #%d（余弦相似度 %.3f，共 %d 帧）",
            best_tr["track_id"],
            best_sim,
            len(best_tr["frames"]),
        )
        return best_tr
    except Exception as exc:
        _LOG.warning("[H3 人脸追踪提取] ArcFace 认人异常（%s），回退为最显著主角。", exc)
        return tracks[0]
    finally:
        fc.release_ort_session(rec_sess)


def extract_faces_pipeline(
    video: torch.Tensor,
    single_person: bool = False,
    cell_size: int = 512,
    expand_factor: float = 1.6,
    align_h3_grid: bool = False,
    ref_face: Optional[torch.Tensor] = None,
    min_face_px: int = 24,
    det_thresh: float = 0.45,
    max_faces: int = 9,
    max_atlas_edge: int = 1024,
    smooth_strength: float = 0.65,
    max_gap: int = 6,
    auto_download: bool = True,
    det_model: str = "",
    rec_model: str = "",
    detector_override: Any = None,
) -> Tuple[torch.Tensor, Dict[str, Any], int, bool]:
    """核心人脸追踪提取实现（支持测试注入 detector_override）。"""
    t0 = time.time()
    if not torch.is_tensor(video) or video.ndim != 4 or int(video.shape[0]) < 1 or int(video.shape[-1]) < 3:
        raise ValueError(f"[H3 人脸追踪提取] 输入「视频」形状应为 [N, H, W, 3]，实际为 {tuple(video.shape) if torch.is_tensor(video) else type(video).__name__}")

    n_orig, img_h, img_w = int(video.shape[0]), int(video.shape[1]), int(video.shape[2])
    target_n = fc.h3_align_frame_count(n_orig) if align_h3_grid else n_orig

    det_sess = None
    try:
        if detector_override is not None:
            detector = detector_override
        else:
            det_path = fc.resolve_model_path("detector", auto_download=auto_download, required=True, selected=det_model)
            det_sess = fc.create_ort_session(det_path)
            detector = fc.SCRFDDetector(det_sess)

        # 第 1 步：流式逐帧小脸检测 + 64×64 缩略帧收集（镜头硬切检测用）
        per_frame_dets: List[List[Dict[str, Any]]] = []
        small_frames: List[np.ndarray] = []
        for t in range(n_orig):
            fr_u8 = fc.tensor_frame_to_u8(video[t])
            small_frames.append(cv2.resize(fr_u8, (64, 64), interpolation=cv2.INTER_AREA))
            dets = detector.detect(
                fr_u8,
                det_thresh=float(det_thresh),
                min_face_px=int(min_face_px),
                enable_tiled_boost=True,
            )
            per_frame_dets.append(dets)

        shot_cuts = fc.detect_shot_cuts(small_frames)
        del small_frames

        tracks = fc.track_faces_across_frames(
            per_frame_dets,
            shot_cuts=shot_cuts,
            max_gap=int(max_gap),
            min_track_len=3 if n_orig >= 6 else 1,
        )

        # 空镜头极速透传：仅输出最小占位帧（不补齐 1 帧，对齐 H3 时 5 帧），防止下游 SeedVR2 对 124 帧黑屏白做超分
        if not tracks:
            dummy_n = 5 if align_h3_grid else 1
            _LOG.info("[H3 人脸追踪提取] 共 %d 帧未检测到有效人脸（最小像素=%d），已输出 %d 帧极速空镜头占位。", n_orig, min_face_px, dummy_n)
            dummy = torch.zeros((dummy_n, 64, 64, 3), dtype=torch.float32)
            face_data: Dict[str, Any] = {
                "version": 1,
                "has_face": False,
                "orig_frames": n_orig,
                "aligned_frames": dummy_n,
                "orig_size": (img_w, img_h),
                "grid": 1,
                "cell_size": 64,
                "atlas_size": (64, 64),
                "expand_factor": float(expand_factor),
                "slots": [],
            }
            return dummy, face_data, dummy_n, False

        ref_detail_512: Optional[np.ndarray] = None
        if ref_face is not None:
            try:
                ref_detail_512 = fc.extract_reference_detail_map(
                    fc.tensor_frame_to_u8(ref_face[0]),
                    detector,
                    expand_factor=float(expand_factor),
                    target_size=512,
                )
            except Exception as exc:
                _LOG.warning("[H3 人脸追踪提取] 参考人脸肤质细节提取跳过（%s）。", exc)
                ref_detail_512 = None

        # 第 2 步：单人模式 vs 全部修复（最大人脸数==1 且接了参考人脸时同样用 ArcFace 锁定主角）
        if single_person or (int(max_faces) == 1 and ref_face is not None and len(tracks) > 1):
            if ref_face is not None:
                chosen = _match_track_by_reference(tracks, video, ref_face, detector, auto_download, rec_model=rec_model)
            else:
                chosen = tracks[0]
            selected_tracks = [chosen]
            slots = [[chosen]]
            grid = 1
        else:
            slots, grid = fc.pack_tracks_into_atlas_slots(tracks, max_slots=max(1, min(9, int(max_faces))))
            selected_tracks = [tr for sl in slots for tr in sl]
    finally:
        fc.release_ort_session(det_sess)

    eff_cell = _pick_cell_size(cell_size, grid, max_atlas_edge)
    atlas_w = eff_cell * grid
    atlas_h = eff_cell * grid
    dst_kps = fc.canonical_landmarks(eff_cell, expand_factor)

    # 第 3 步：每条轨迹做 5 点相似变换 + One-Euro 零相位防抖，生成逐帧变换矩阵、半脸出画门控与淡入淡出权重
    slot_records: List[Dict[str, Any]] = []
    gated_frames = 0
    dst_eye_nose = dst_kps[:3].astype(np.float32)
    for slot_idx, tr_list in enumerate(slots):
        r_idx, c_idx = divmod(slot_idx, grid)
        x_off, y_off = c_idx * eff_cell, r_idx * eff_cell

        # 为该槽位构建 [0..n_orig-1] 的活跃轨迹映射（同槽内轨迹在时间上互不重叠）
        frame_map: Dict[int, Dict[str, Any]] = {}
        for tr in tr_list:
            f_keys = sorted(tr["frames"].keys())
            raw_poses: List[Tuple[float, float, float, float]] = []
            raw_face_px: List[float] = []
            for f_idx in f_keys:
                d = tr["frames"][f_idx]
                M_raw = fc._similarity_from_kps(d["kps"], dst_kps)
                raw_poses.append(fc.decompose_similarity(M_raw, eff_cell))
                bw = float(d["bbox"][2] - d["bbox"][0])
                bh = float(d["bbox"][3] - d["bbox"][1])
                raw_face_px.append(max(12.0, 0.5 * (bw + bh)))

            smooth_poses = fc.smooth_pose_sequence(
                raw_poses,
                smooth_strength=float(smooth_strength),
                fps=24.0,
                cell_size=eff_cell,
                expand_factor=float(expand_factor),
            )
            tr_len = len(f_keys)
            # 轨迹如果在视频中间进出（非镜头首帧/末帧），首尾做 3 帧平滑淡入淡出防突兀跳变
            fade_in = (f_keys[0] > 0) and (f_keys[0] not in shot_cuts)
            fade_out = (f_keys[-1] < n_orig - 1) and ((f_keys[-1] + 1) not in shot_cuts)

            m_s_list: List[np.ndarray] = []
            m_inv_list: List[np.ndarray] = []
            kps_crop_list: List[np.ndarray] = []
            raw_vis: List[int] = []
            for local_i in range(tr_len):
                cx_s, cy_s, sc_s, ang_s = smooth_poses[local_i]
                M_s = fc.compose_similarity(cx_s, cy_s, sc_s, ang_s, eff_cell)
                M_inv = fc.invert_affine_2x3(M_s)
                m_s_list.append(M_s)
                m_inv_list.append(M_inv)
                f_idx = f_keys[local_i]
                kps_orig = tr["frames"][f_idx]["kps"].astype(np.float32)
                kps_c = (kps_orig @ M_s[:, :2].T + M_s[:, 2]).astype(np.float32)
                kps_crop_list.append(kps_c)
                src_pts = dst_eye_nose @ M_inv[:, :2].T + M_inv[:, 2]
                margin = 0.04 * float(raw_face_px[local_i])
                ok = bool(
                    np.all(
                        (src_pts[:, 0] >= margin)
                        & (src_pts[:, 0] <= float(img_w) - margin)
                        & (src_pts[:, 1] >= margin)
                        & (src_pts[:, 1] <= float(img_h) - margin)
                    )
                )
                raw_vis.append(1 if ok else 0)

            if all(raw_vis):
                vis_list = [1.0] * tr_len
            else:
                inf_d = tr_len + 10
                dists = [0 if rv == 0 else inf_d for rv in raw_vis]
                for i in range(1, tr_len):
                    if dists[i] > dists[i - 1] + 1:
                        dists[i] = dists[i - 1] + 1
                for i in range(tr_len - 2, -1, -1):
                    if dists[i] > dists[i + 1] + 1:
                        dists[i] = dists[i + 1] + 1
                vis_list = [min(1.0, max(0.0, float(d) / 4.0)) for d in dists]

            for local_i, f_idx in enumerate(f_keys):
                w_fade = 1.0
                if fade_in and local_i < 3:
                    w_fade = min(w_fade, float(local_i + 1) / 4.0)
                if fade_out and (tr_len - 1 - local_i) < 3:
                    w_fade = min(w_fade, float(tr_len - local_i) / 4.0)
                vis_w = float(vis_list[local_i])
                if vis_w < 1.0 - 1e-6:
                    gated_frames += 1
                w_fade = min(w_fade, vis_w)
                frame_map[f_idx] = {
                    "M": m_s_list[local_i],
                    "M_inv": m_inv_list[local_i],
                    "kps_crop": kps_crop_list[local_i],
                    "face_px": float(raw_face_px[local_i]),
                    "vis": vis_w,
                    "fade": float(w_fade),
                    "track_id": int(tr["track_id"]),
                }

        slot_records.append(
            {
                "slot_idx": slot_idx,
                "row": r_idx,
                "col": c_idx,
                "x0": x_off,
                "y0": y_off,
                "cell_size": eff_cell,
                "frames": frame_map,
                "active_keys": sorted(frame_map.keys()),
            }
        )

    # 第 4 步：流式构建摆正后的人脸特写 / 多人 Atlas 宫格视频（缺帧格用当前帧配最近有效变换实时占位，边缘用 REPLICATE 杜绝镜像）
    atlas_np = np.zeros((target_n, atlas_h, atlas_w, 3), dtype=np.float32)

    # 先为每个槽位缓存每一帧对应的最近有效参考帧索引
    nearest_valid: List[List[int]] = []
    for sr in slot_records:
        ak = sr["active_keys"]
        nv: List[int] = []
        ptr = 0
        for t in range(n_orig):
            while ptr + 1 < len(ak) and abs(ak[ptr + 1] - t) <= abs(ak[ptr] - t):
                ptr += 1
            nv.append(ak[ptr])
        nearest_valid.append(nv)

    corners_norm = np.array(
        [[0.0, 0.0], [float(eff_cell), 0.0], [float(eff_cell), float(eff_cell)], [0.0, float(eff_cell)]],
        dtype=np.float32,
    )
    live_placeholder_frames = 0
    oob_fill_frames = 0

    for t in range(n_orig):
        fr_u8 = fc.tensor_frame_to_u8(video[t])
        for s_i, sr in enumerate(slot_records):
            y0, x0 = sr["y0"], sr["x0"]
            fm = sr["frames"]
            if t in fm:
                ent = fm[t]
            else:
                ent = fm[nearest_valid[s_i][t]]
                live_placeholder_frames += 1
            M = ent["M"]
            M_inv = ent["M_inv"]
            pts = corners_norm @ M_inv[:, :2].T + M_inv[:, 2]
            if (
                np.any(pts[:, 0] < -0.5)
                or np.any(pts[:, 0] > float(img_w) - 0.5)
                or np.any(pts[:, 1] < -0.5)
                or np.any(pts[:, 1] > float(img_h) - 0.5)
            ):
                oob_fill_frames += 1
            crop_u8 = cv2.warpAffine(
                fr_u8,
                M,
                (eff_cell, eff_cell),
                flags=cv2.INTER_CUBIC,
                borderMode=cv2.BORDER_REPLICATE,
            )
            atlas_np[t, y0 : y0 + eff_cell, x0 : x0 + eff_cell, :] = crop_u8.astype(np.float32) / 255.0

    # 若需对齐 H3 17k+5 网格，尾部复制末帧补齐（贴回时自动裁回 n_orig）
    if target_n > n_orig:
        atlas_np[n_orig:target_n] = atlas_np[n_orig - 1 : n_orig]

    out_video = torch.from_numpy(atlas_np)
    face_data = {
        "version": 1,
        "has_face": True,
        "orig_frames": n_orig,
        "aligned_frames": target_n,
        "orig_size": (img_w, img_h),
        "grid": grid,
        "cell_size": eff_cell,
        "atlas_size": (atlas_w, atlas_h),
        "expand_factor": float(expand_factor),
        "ref_detail_512": ref_detail_512,
        "slots": [
            {
                "slot_idx": sr["slot_idx"],
                "row": sr["row"],
                "col": sr["col"],
                "x0": sr["x0"],
                "y0": sr["y0"],
                "cell_size": sr["cell_size"],
                "frames": sr["frames"],
            }
            for sr in slot_records
        ],
    }

    _LOG.info(
        "[H3 人脸追踪提取] 完成：%d 帧→%d 帧（%s），共 %d 条人脸轨迹、%d 个宫格槽位（%d×%d Atlas=%d×%d，单脸=%d），硬切=%d 处，半脸出画被门控=%d 帧，检测不到人脸实时画面占位=%d 帧，裁剪框伸出画面（边缘延伸填充）=%d 帧，用时 %.2f 秒",
        n_orig,
        target_n,
        "单人模式" if single_person else "全部修复",
        len(selected_tracks),
        len(slot_records),
        grid,
        grid,
        atlas_w,
        atlas_h,
        eff_cell,
        len(shot_cuts),
        gated_frames,
        live_placeholder_frames,
        oob_fill_frames,
        time.time() - t0,
    )
    return out_video, face_data, target_n, True


class H3FaceExtract:
    """H3 人脸追踪提取：无 SAM3 小脸精准追踪 + 5点仿射摆正 + 多人 Atlas 宫格一次采样。"""

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "视频": ("IMAGE", {"tooltip": "接 VAE 解码输出的视频帧 [N, H, W, 3]。"}),
                "单人模式": (
                    "BOOLEAN",
                    {
                        "default": False,
                        "label_on": "单人",
                        "label_off": "全部人脸",
                        "tooltip": "关闭（默认）：修复画面中全部人脸（1人出单脸特写，2~4人自动拼2×2宫格，5~9人拼3×3宫格，1次采样同时修完）。\n开启：只锁定 1 位主角（接了「参考人脸」按特征认人，不接则自动选最显著主角）。",
                    },
                ),
                "单脸尺寸": (
                    "INT",
                    {
                        "default": 512,
                        "min": 256,
                        "max": 1024,
                        "step": 32,
                        "tooltip": "每张人脸摆正后的特写分辨率（默认 512；多人拼图时会受高级参数「拼图最大边长」保护以防显存溢出）。",
                    },
                ),
                "外扩倍率": (
                    "FLOAT",
                    {
                        "default": 1.6,
                        "min": 1.2,
                        "max": 2.4,
                        "step": 0.05,
                        "tooltip": "送给重绘模型的上下文视野倍率（1.6 为黄金值，包含完整额头、下巴和周边光线，让 H3 稳定生成高保真五官；贴回时会自动只取纯脸区）。",
                    },
                ),
                "对齐H3帧网格": (
                    "BOOLEAN",
                    {
                        "default": False,
                        "label_on": "自动补齐17k+5",
                        "label_off": "保持原帧数",
                        "tooltip": "开启：若输入帧数不在 H3 合法的 17k+5 网格上，自动复制末帧补齐（贴回时由「H3 主体还原」自动裁回原帧数）；输入本身已是 17k+5 时不做任何补帧。",
                    },
                ),
            },
            "optional": {
                "参考人脸": (
                    "IMAGE",
                    {
                        "tooltip": "可选：开启「单人模式」时，接入主角清晰参考图（如 H3 多段输入的参考图1），自动通过 ArcFace 特征精准锁定该角色。"
                    },
                ),
                "检测模型": (
                    fc.list_local_models("detector", include_none=False),
                    {
                        "default": fc.MODEL_AUTO,
                        "tooltip": "手动选择 SCRFD 检测与5点关键点 ONNX 模型（默认「自动选择（推荐）」会优先扫描 models/h3_face/ 与 models/insightface/models/buffalo_l/ 下的 det_10g.onnx）。\n把手动下载的 det_10g.onnx 放进 models/h3_face/ 后重启/刷新节点即可在此选择。",
                    },
                ),
                "认人模型": (
                    fc.list_local_models("recognizer", include_none=True),
                    {
                        "default": fc.MODEL_AUTO,
                        "tooltip": "仅在「单人模式 + 接参考人脸」时用于 ArcFace 特征锁人（w600k_r50.onnx）。\n支持手动放入 models/h3_face/ 选择，或选「不使用」直接锁最显著主角。",
                    },
                ),
                "最小人脸像素": (
                    "INT",
                    {
                        "default": 24,
                        "min": 12,
                        "max": 256,
                        "step": 4,
                        "advanced": True,
                        "tooltip": "仅用于过滤极小远景噪点误检，大于此像素的远近景人脸全部修复（不设上限跳过）。",
                    },
                ),
                "检测置信度": (
                    "FLOAT",
                    {
                        "default": 0.45,
                        "min": 0.15,
                        "max": 0.90,
                        "step": 0.05,
                        "advanced": True,
                        "tooltip": "SCRFD 人脸检测阈值；极远景模糊脸漏检时可适当调低至 0.30~0.35。",
                    },
                ),
                "最大人脸数": (
                    "INT",
                    {
                        "default": 9,
                        "min": 1,
                        "max": 9,
                        "step": 1,
                        "advanced": True,
                        "tooltip": "多人全部修复模式下的最大同时人脸宫格数（1=单图，2~4=2×2宫格，5~9=3×3宫格）。",
                    },
                ),
                "拼图最大边长": (
                    "INT",
                    {
                        "default": 1024,
                        "min": 512,
                        "max": 1536,
                        "step": 64,
                        "advanced": True,
                        "tooltip": "多人宫格拼图时的画布最大边长（默认 1024，确保 2×2=1024×1024、3×3=960×960 在 20GB 显存上稳跑不爆）。",
                    },
                ),
                "轨迹平滑强度": (
                    "FLOAT",
                    {
                        "default": 0.65,
                        "min": 0.0,
                        "max": 1.0,
                        "step": 0.05,
                        "advanced": True,
                        "tooltip": "One-Euro 零相位轨迹防抖强度，越高人脸裁剪视频越稳如三脚架（0=不平滑）。",
                    },
                ),
                "最大漏检补帧": (
                    "INT",
                    {
                        "default": 6,
                        "min": 0,
                        "max": 24,
                        "step": 1,
                        "advanced": True,
                        "tooltip": "人物快速转头或运动模糊导致短暂漏检时，自动按前后帧姿态线性插值补齐的最大连续帧数。",
                    },
                ),
                "自动下载检测模型": (
                    "BOOLEAN",
                    {
                        "default": True,
                        "advanced": True,
                        "tooltip": "本地未找到 det_10g.onnx（及认人用 w600k_r50.onnx）时自动下载到 models/h3_face/（优先复用 models/insightface/models/buffalo_l/ 已有模型）。",
                    },
                ),
            },
        }

    RETURN_TYPES = ("IMAGE", "H3_FACE_DATA", "INT", "BOOLEAN")
    RETURN_NAMES = ("人脸视频", "人脸数据包", "帧数", "检测到人脸")
    FUNCTION = "extract"
    CATEGORY = CATEGORY
    DESCRIPTION = (
        "H3 远景/全场景人脸追踪提取：用 SCRFD 专用小脸检测 + 5点仿射摆正 + One-Euro 防抖 + 多人 Atlas 宫格一次采样，"
        "彻底替代 SAM3。把输出的人脸视频送去 H3 低重绘（shift=12 下 denoise 请设 0.04~0.08，设 0.30~0.45 实际加噪超 84% 会重画假脸）"
        "或 SeedVR2 超分后，再接回「H3 主体还原」即可只修人脸、其余像素零改动。"
    )

    def extract(
        self,
        视频,
        单人模式=False,
        单脸尺寸=512,
        外扩倍率=1.6,
        对齐H3帧网格=False,
        参考人脸=None,
        检测模型=fc.MODEL_AUTO,
        认人模型=fc.MODEL_AUTO,
        最小人脸像素=24,
        检测置信度=0.45,
        最大人脸数=9,
        拼图最大边长=1024,
        轨迹平滑强度=0.65,
        最大漏检补帧=6,
        自动下载检测模型=True,
    ):
        return extract_faces_pipeline(
            video=视频,
            single_person=bool(单人模式),
            cell_size=int(单脸尺寸),
            expand_factor=float(外扩倍率),
            align_h3_grid=bool(对齐H3帧网格),
            ref_face=参考人脸,
            min_face_px=int(最小人脸像素),
            det_thresh=float(检测置信度),
            max_faces=int(最大人脸数),
            max_atlas_edge=int(拼图最大边长),
            smooth_strength=float(轨迹平滑强度),
            max_gap=int(最大漏检补帧),
            auto_download=bool(自动下载检测模型),
            det_model=str(检测模型 or fc.MODEL_AUTO),
            rec_model=str(认人模型 or fc.MODEL_AUTO),
        )


NODE_CLASS_MAPPINGS = {"H3FaceExtract": H3FaceExtract}
NODE_DISPLAY_NAME_MAPPINGS = {"H3FaceExtract": "H3 人脸追踪提取"}
