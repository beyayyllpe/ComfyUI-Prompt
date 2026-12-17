# -*- coding: utf-8 -*-
"""
_h3_face_core.py — H3 人脸追踪提取与无痕贴回共享底层引擎（下划线开头，框架不作为节点加载）

核心模块：
1. 模型发现与可选自动下载（复用已有 insightface/buffalo_l 与 facefusion/bisenet 模型目录，支持 HF_ENDPOINT 镜像）；
2. SCRFD (det_10g.onnx) 小脸检测 + 高清广角自动 2×2 分块增强 + 5 点关键点解码；
3. 可选 ArcFace (w600k_r50.onnx) 身份特征提取（供单人模式按参考图锁人）；
4. 镜头硬切检测 + 多人跨帧追踪 + 短暂漏检线性插值 + One-Euro 时域防抖（余弦/正弦防角度跳变）；
5. 5 点相似变换（Umeyama 无剪切摆正）+ 区间染色多人 Atlas 宫格排布（1×1 / 2×2 / 3×3）；
6. BiSeNet 19 类局部人脸解析（原图+重绘图双路防手部/话筒遮挡）+ 无模型时的解剖学兜底遮罩；
7. 重绘后相位相关微位移锁正（Flow/Shift Lock）+ 显存用完即卸载（适配 RTX 3080 20GB）。
"""
from __future__ import annotations

import functools
import gc
import logging
import math
import os
import urllib.request
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import cv2
import numpy as np

_LOG = logging.getLogger("ComfyUI-Prompt.h3_face_core")

# 标准 ArcFace 112×112 5点模板（左眼、右眼、鼻尖、左嘴角、右嘴角）
ARCFACE_DST_112 = np.array(
    [
        [38.2946, 51.6963],
        [73.5318, 51.5014],
        [56.0252, 71.7366],
        [41.5493, 92.3655],
        [70.7299, 92.2041],
    ],
    dtype=np.float32,
)

# CelebAMask-HQ / FaceFusion bisenet_resnet_34.onnx 19 类语义索引
# 0:bg, 1:skin, 2:l_brow, 3:r_brow, 4:l_eye, 5:r_eye, 6:glasses, 7:l_ear, 8:r_ear,
# 9:ear_r, 10:nose, 11:mouth, 12:u_lip, 13:l_lip, 14:neck, 15:neck_l, 16:cloth, 17:hair, 18:hat
BISENET_FACE_CORE = (1, 2, 3, 4, 5, 6, 10, 11, 12, 13)
BISENET_FACE_EAR_NECK = (1, 2, 3, 4, 5, 6, 7, 8, 10, 11, 12, 13, 14)
BISENET_FACE_HAIR = (1, 2, 3, 4, 5, 6, 7, 8, 10, 11, 12, 13, 14, 17)
BISENET_OCCLUDER_CLASSES = (0, 16, 17, 18)

_IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32).reshape(1, 3, 1, 1)
_IMAGENET_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32).reshape(1, 3, 1, 1)

MODEL_SPECS: Dict[str, Dict[str, Any]] = {
    "detector": {
        "default_name": "det_10g.onnx",
        "candidates": ("det_10g.onnx", "scrfd_10g_bnkps.onnx", "det_2.5g.onnx", "scrfd_2.5g.onnx"),
        "urls": (
            "https://huggingface.co/lithiumice/insightface/resolve/main/models/buffalo_l/det_10g.onnx",
            "https://huggingface.co/maze/faceX/resolve/main/det_10g.onnx",
        ),
        "desc": "SCRFD 人脸检测与5点关键点模型 (~16.9MB)",
    },
    "recognizer": {
        "default_name": "w600k_r50.onnx",
        "candidates": ("w600k_r50.onnx", "arcface_w600k_r50.onnx", "w600k_mbf.onnx"),
        "urls": (
            "https://huggingface.co/maze/faceX/resolve/main/w600k_r50.onnx",
            "https://huggingface.co/Aitrepreneur/insightface/resolve/main/models/buffalo_l/w600k_r50.onnx",
        ),
        "desc": "ArcFace 身份特征比对模型 (~174MB，仅在单人模式接参考人脸时使用)",
    },
    "parser": {
        "default_name": "bisenet_resnet_34.onnx",
        "candidates": ("bisenet_resnet_34.onnx", "face_parsing_bisenet.onnx", "bisenet_resnet_18.onnx", "resnet34.onnx", "79999_iter.onnx"),
        "urls": (
            "https://huggingface.co/facefusion/models-3.0.0/resolve/main/bisenet_resnet_34.onnx",
        ),
        "desc": "BiSeNet 19类人脸语义解析模型 (~93.6MB)",
    },
}


# ─── 路径与模型管理 ────────────────────────────────────────────────────────────
def _models_root() -> str:
    try:
        import folder_paths

        return os.path.realpath(folder_paths.models_dir)
    except Exception:
        return os.path.realpath(os.path.join(os.getcwd(), "models"))


MODEL_AUTO = "自动选择（推荐）"
MODEL_NONE = "不使用"

_KIND_MATCH_HINTS: Dict[str, Tuple[str, ...]] = {
    "detector": ("det_10g", "det_2.5g", "det_500m", "scrfd"),
    "recognizer": ("w600k", "arcface", "glintr", "r50", "r100", "mbf"),
    "parser": ("bisenet", "face_parsing", "parsing", "resnet34", "resnet_34", "resnet_18", "79999_iter"),
}


def _candidate_dirs() -> List[str]:
    root = _models_root()
    dirs = [
        os.path.join(root, "h3_face"),
        os.path.join(root, "insightface", "models", "buffalo_l"),
        os.path.join(root, "insightface", "models", "buffalo_s"),
        os.path.join(root, "insightface", "models", "antelopev2"),
        os.path.join(root, "insightface"),
        os.path.join(root, "face_parsing"),
        os.path.join(root, "facerestore_models"),
        os.path.join(root, "onnx"),
        os.path.expanduser(os.path.join("~", ".insightface", "models", "buffalo_l")),
        os.path.expanduser(os.path.join("~", ".insightface", "models", "buffalo_s")),
        os.path.expanduser(os.path.join("~", ".insightface", "models", "antelopev2")),
    ]
    seen, out = set(), []
    for d in dirs:
        nd = os.path.normpath(d)
        if nd not in seen:
            seen.add(nd)
            out.append(nd)
    return out


def _matches_kind_onnx(kind: str, filename: str, in_h3_face_dir: bool) -> bool:
    low = filename.lower()
    if not low.endswith(".onnx"):
        return False
    spec = MODEL_SPECS[kind]
    if low in {c.lower() for c in spec["candidates"]}:
        return True
    if any(h in low for h in _KIND_MATCH_HINTS.get(kind, ())):
        return True
    if in_h3_face_dir:
        # models/h3_face/ 下允许用户自定义改名，但排除明确属于另外两类的标准文件名
        other_hints = [
            h
            for k, hs in _KIND_MATCH_HINTS.items()
            if k != kind
            for h in hs
        ]
        if not any(h in low for h in other_hints):
            return True
    return False


def _format_model_label(full_path: str) -> str:
    root = _models_root()
    real_p = os.path.realpath(full_path)
    if real_p.startswith(root + os.sep):
        return os.path.relpath(real_p, root).replace(os.sep, "/")
    home = os.path.realpath(os.path.expanduser("~"))
    if real_p.startswith(home + os.sep):
        return "~/" + os.path.relpath(real_p, home).replace(os.sep, "/")
    return full_path.replace(os.sep, "/")


def list_local_models(kind: str, include_none: bool = False) -> List[str]:
    """扫描本地目录中符合该角色（SCRFD / ArcFace / BiSeNet）的 ONNX 模型，供节点下拉手动选择。"""
    opts: List[str] = [MODEL_AUTO]
    if include_none:
        opts.append(MODEL_NONE)

    root = _models_root()
    h3_dir = os.path.normpath(os.path.join(root, "h3_face"))
    seen_real: set = set()
    found: List[Tuple[int, str]] = []
    cand_order = {c.lower(): idx for idx, c in enumerate(MODEL_SPECS[kind]["candidates"])}

    for d in _candidate_dirs():
        if not os.path.isdir(d):
            continue
        in_h3 = os.path.normpath(d) == h3_dir
        try:
            entries = sorted(os.listdir(d))
        except OSError:
            continue
        for fn in entries:
            full = os.path.join(d, fn)
            if not os.path.isfile(full):
                continue
            try:
                if os.path.getsize(full) <= 1024 * 50:
                    continue
            except OSError:
                continue
            if not _matches_kind_onnx(kind, fn, in_h3):
                continue
            rp = os.path.realpath(full)
            if rp in seen_real:
                continue
            seen_real.add(rp)
            pri = cand_order.get(fn.lower(), 50) + (0 if in_h3 else 10)
            found.append((pri, _format_model_label(full)))

    found.sort(key=lambda x: (x[0], x[1]))
    for _pri, lbl in found:
        if lbl not in opts:
            opts.append(lbl)
    return opts


def _rewrite_hf_mirror(url: str) -> str:
    ep = os.environ.get("HF_ENDPOINT", "").strip().rstrip("/")
    if ep and url.startswith("https://huggingface.co"):
        return ep + url[len("https://huggingface.co") :]
    return url


def _download_file(urls: Sequence[str], dest_path: str, timeout: int = 120) -> str:
    os.makedirs(os.path.dirname(dest_path), exist_ok=True)
    tmp_path = dest_path + ".downloading.tmp"
    last_err: Optional[Exception] = None
    for raw_url in urls:
        url = _rewrite_hf_mirror(raw_url)
        try:
            _LOG.info("[H3 人脸引擎] 正在下载模型：%s -> %s", url, dest_path)
            req = urllib.request.Request(url, headers={"User-Agent": "ComfyUI-Prompt-H3Face/1.0"})
            with urllib.request.urlopen(req, timeout=timeout) as resp, open(tmp_path, "wb") as f:
                while True:
                    chunk = resp.read(1024 * 1024)
                    if not chunk:
                        break
                    f.write(chunk)
            if os.path.getsize(tmp_path) < 1024 * 100:
                raise RuntimeError("下载到的文件过小，疑似网页重定向或镜像错误")
            os.replace(tmp_path, dest_path)
            _LOG.info("[H3 人脸引擎] 模型下载完成：%s (%.1f MB)", dest_path, os.path.getsize(dest_path) / 1e6)
            return dest_path
        except Exception as exc:
            last_err = exc
            _LOG.warning("[H3 人脸引擎] 从 %s 下载失败：%s", url, exc)
            try:
                if os.path.exists(tmp_path):
                    os.remove(tmp_path)
            except OSError:
                pass
    raise RuntimeError(f"模型下载失败：{last_err}")


def _resolve_explicit_model(selected: str) -> Optional[str]:
    s = str(selected or "").strip()
    if not s or s in (MODEL_AUTO, MODEL_NONE):
        return None
    root = _models_root()
    candidates = []
    if s.startswith("~/"):
        candidates.append(os.path.expanduser(s))
    elif os.path.isabs(s):
        candidates.append(s)
    else:
        candidates.append(os.path.join(root, s.replace("/", os.sep)))
        for d in _candidate_dirs():
            candidates.append(os.path.join(d, s.replace("/", os.sep)))
            candidates.append(os.path.join(d, os.path.basename(s)))
    for p in candidates:
        if os.path.isfile(p) and os.path.getsize(p) > 1024 * 50:
            return os.path.realpath(p)
    return None


def resolve_model_path(
    kind: str,
    auto_download: bool = True,
    required: bool = True,
    selected: str = "",
) -> Optional[str]:
    spec = MODEL_SPECS[kind]
    sel = str(selected or "").strip()
    if sel == MODEL_NONE:
        return None
    if sel and sel != MODEL_AUTO:
        explicit = _resolve_explicit_model(sel)
        if explicit:
            return explicit
        target_dir = os.path.join(_models_root(), "h3_face")
        msg = (
            f"[H3 人脸引擎] 手动指定的模型不存在：{sel}（{spec['desc']}）。\n"
            f"请确认文件位于 {target_dir} 或对应 models 子目录，或将下拉框切回「{MODEL_AUTO}」。"
        )
        if required:
            raise FileNotFoundError(msg)
        _LOG.warning(msg)
        return None

    for d in _candidate_dirs():
        if not os.path.isdir(d):
            continue
        for name in spec["candidates"]:
            p = os.path.join(d, name)
            if os.path.isfile(p) and os.path.getsize(p) > 1024 * 50:
                return p

    target_dir = os.path.join(_models_root(), "h3_face")
    dest = os.path.join(target_dir, spec["default_name"])
    if auto_download:
        try:
            return _download_file(spec["urls"], dest)
        except Exception as exc:
            msg = (
                f"[H3 人脸引擎] 未找到且自动下载失败：{spec['desc']}。\n"
                f"请手动下载 {spec['default_name']} 放到：{target_dir}\n"
                f"官方地址：{spec['urls'][0]}\n"
                f"国内镜像可将 huggingface.co 替换为 hf-mirror.com\n原始错误：{exc}"
            )
            if required:
                raise RuntimeError(msg) from exc
            _LOG.warning(msg)
            return None

    msg = (
        f"[H3 人脸引擎] 未找到 {spec['desc']}。\n"
        f"请手动下载 {spec['default_name']} 放到：{target_dir}（或 models/insightface/models/buffalo_l/），"
        f"下载地址：{spec['urls'][0]}（国内可换 hf-mirror.com），或在高级输入里打开「自动下载」。"
    )
    if required:
        raise FileNotFoundError(msg)
    _LOG.warning(msg)
    return None


def create_ort_session(model_path: str):
    """按需创建 ONNX Runtime Session（优先 CUDA，其次 CPU），调用方用完后需显式 release_ort_session。"""
    try:
        import onnxruntime as ort
    except ImportError as exc:
        raise RuntimeError(
            "[H3 人脸引擎] 缺少 onnxruntime。请在你的 ComfyUI Python 环境中安装：\n"
            "pip install onnxruntime-gpu  （或无 GPU 推理时 pip install onnxruntime）"
        ) from exc

    opts = ort.SessionOptions()
    opts.log_severity_level = 3
    if hasattr(ort, "preload_dlls"):
        try:
            ort.preload_dlls(cuda=True, cudnn=True)
        except Exception:
            pass
    avail = ort.get_available_providers()
    providers: List[Any] = []
    if "CUDAExecutionProvider" in avail:
        providers.append(("CUDAExecutionProvider", {"arena_extend_strategy": "kSameAsRequested", "cudnn_conv_algo_search": "HEURISTIC"}))
    providers.append("CPUExecutionProvider")
    try:
        return ort.InferenceSession(model_path, sess_options=opts, providers=providers)
    except Exception as exc:
        _LOG.warning("[H3 人脸引擎] CUDA 创建 ONNX 会话失败，回退 CPU：%s", exc)
        return ort.InferenceSession(model_path, sess_options=opts, providers=["CPUExecutionProvider"])


def tensor_frame_to_u8(frame_hwc: Any) -> np.ndarray:
    """ComfyUI 单帧张量 [H, W, C] -> 连续 RGB uint8 numpy。"""
    arr = frame_hwc[..., :3].detach().float().clamp(0.0, 1.0).cpu().numpy()
    return np.ascontiguousarray((arr * 255.0 + 0.5).astype(np.uint8))


def release_ort_session(sess: Any) -> None:
    """用完立即释放 ONNX Session 与 CUDA 显存缓存，避免常驻占用 20GB 显存。"""
    if sess is not None:
        del sess
    gc.collect()
    try:
        import comfy.model_management as mm

        mm.soft_empty_cache()
        return
    except Exception:
        pass
    try:
        import torch

        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    except Exception:
        pass


# ─── SCRFD 人脸检测 + 5点关键点 ────────────────────────────────────────────────
def _nms_boxes(dets: np.ndarray, iou_thresh: float = 0.4) -> List[int]:
    if len(dets) == 0:
        return []
    x1, y1, x2, y2, scores = dets[:, 0], dets[:, 1], dets[:, 2], dets[:, 3], dets[:, 4]
    areas = np.maximum(0.0, x2 - x1 + 1.0) * np.maximum(0.0, y2 - y1 + 1.0)
    order = scores.argsort()[::-1]
    keep: List[int] = []
    while order.size > 0:
        i = int(order[0])
        keep.append(i)
        if order.size == 1:
            break
        xx1 = np.maximum(x1[i], x1[order[1:]])
        yy1 = np.maximum(y1[i], y1[order[1:]])
        xx2 = np.minimum(x2[i], x2[order[1:]])
        yy2 = np.minimum(y2[i], y2[order[1:]])
        w = np.maximum(0.0, xx2 - xx1 + 1.0)
        h = np.maximum(0.0, yy2 - yy1 + 1.0)
        inter = w * h
        ovr = inter / np.maximum(areas[i] + areas[order[1:]] - inter, 1e-6)
        inds = np.where(ovr <= iou_thresh)[0]
        order = order[inds + 1]
    return keep


class SCRFDDetector:
    """纯 ONNX Runtime 实现的 InsightFace SCRFD (det_10g / det_2.5g) 检测器，无 insightface 编译依赖。"""

    def __init__(self, session: Any, input_size: Tuple[int, int] = (640, 640)):
        self.session = session
        inp = session.get_inputs()[0]
        self.input_name = inp.name
        shape = inp.shape
        if (
            isinstance(shape, (list, tuple))
            and len(shape) == 4
            and isinstance(shape[2], int)
            and isinstance(shape[3], int)
            and shape[2] > 0
            and shape[3] > 0
        ):
            self.input_size = (int(shape[3]), int(shape[2]))  # (W, H)
        else:
            self.input_size = (int(input_size[0]), int(input_size[1]))

        outs = session.get_outputs()
        self.output_names = [o.name for o in outs]
        n_out = len(outs)
        if n_out == 9:
            self.fmc = 3
            self.strides = (8, 16, 32)
            self.num_anchors = 2
            self.use_kps = True
        elif n_out == 6:
            self.fmc = 3
            self.strides = (8, 16, 32)
            self.num_anchors = 2
            self.use_kps = False
        elif n_out == 15:
            self.fmc = 5
            self.strides = (8, 16, 32, 64, 128)
            self.num_anchors = 1
            self.use_kps = True
        else:
            raise ValueError(f"不支持的 SCRFD 模型输出数量：{n_out}（预期 9 / 6 / 15）")
        self._center_cache: Dict[Tuple[int, int, int], np.ndarray] = {}

    def _anchor_centers(self, gh: int, gw: int, stride: int) -> np.ndarray:
        key = (gh, gw, stride)
        cached = self._center_cache.get(key)
        if cached is not None:
            return cached
        centers = np.stack(np.mgrid[:gh, :gw][::-1], axis=-1).astype(np.float32) * float(stride)
        centers = centers.reshape(-1, 2)
        if self.num_anchors > 1:
            centers = np.stack([centers] * self.num_anchors, axis=1).reshape(-1, 2)
        self._center_cache[key] = centers
        return centers

    def _forward_single(self, rgb_u8: np.ndarray, det_thresh: float) -> Tuple[np.ndarray, np.ndarray]:
        h, w = rgb_u8.shape[:2]
        in_w, in_h = self.input_size
        im_ratio = float(h) / max(float(w), 1.0)
        model_ratio = float(in_h) / float(in_w)
        if im_ratio > model_ratio:
            new_h = in_h
            new_w = max(1, int(round(new_h / im_ratio)))
        else:
            new_w = in_w
            new_h = max(1, int(round(new_w * im_ratio)))
        det_scale = float(new_h) / max(float(h), 1.0)

        interp = cv2.INTER_AREA if det_scale < 1.0 else cv2.INTER_LINEAR
        resized = cv2.resize(rgb_u8, (new_w, new_h), interpolation=interp)
        canvas = np.zeros((in_h, in_w, 3), dtype=np.uint8)
        canvas[:new_h, :new_w, :] = resized

        blob = (canvas.astype(np.float32) - 127.5) / 128.0
        blob = np.transpose(blob, (2, 0, 1))[None, ...]  # [1, 3, H, W] RGB

        net_outs = self.session.run(self.output_names, {self.input_name: blob})

        scores_list: List[np.ndarray] = []
        bboxes_list: List[np.ndarray] = []
        kpss_list: List[np.ndarray] = []
        for idx, stride in enumerate(self.strides):
            scores = net_outs[idx].reshape(-1)
            bbox_preds = net_outs[idx + self.fmc].reshape(-1, 4) * float(stride)
            gh, gw = in_h // stride, in_w // stride
            centers = self._anchor_centers(gh, gw, stride)
            if centers.shape[0] != scores.shape[0]:
                # 兼容非标准对齐尺寸
                continue
            pos = np.where(scores >= det_thresh)[0]
            if pos.size == 0:
                continue
            c_pos = centers[pos]
            b_pos = bbox_preds[pos]
            x1 = c_pos[:, 0] - b_pos[:, 0]
            y1 = c_pos[:, 1] - b_pos[:, 1]
            x2 = c_pos[:, 0] + b_pos[:, 2]
            y2 = c_pos[:, 1] + b_pos[:, 3]
            boxes = np.stack([x1, y1, x2, y2], axis=-1) / det_scale
            scores_list.append(scores[pos])
            bboxes_list.append(boxes)

            if self.use_kps:
                kps_preds = net_outs[idx + self.fmc * 2].reshape(-1, 10) * float(stride)
                kp = kps_preds[pos].reshape(-1, 5, 2)
                kp[..., 0] = (c_pos[:, 0:1] + kp[..., 0]) / det_scale
                kp[..., 1] = (c_pos[:, 1:2] + kp[..., 1]) / det_scale
                kpss_list.append(kp)
            else:
                kpss_list.append(_synth_kps_from_boxes(boxes))

        if not scores_list:
            return np.zeros((0, 5), dtype=np.float32), np.zeros((0, 5, 2), dtype=np.float32)

        all_scores = np.concatenate(scores_list, axis=0)
        all_boxes = np.concatenate(bboxes_list, axis=0)
        all_kps = np.concatenate(kpss_list, axis=0)
        dets = np.hstack([all_boxes, all_scores[:, None]]).astype(np.float32)
        keep = _nms_boxes(dets, 0.4)
        return dets[keep], all_kps[keep].astype(np.float32)

    def detect(
        self,
        rgb_u8: np.ndarray,
        det_thresh: float = 0.45,
        min_face_px: int = 24,
        enable_tiled_boost: bool = True,
    ) -> List[Dict[str, Any]]:
        """检测单帧人脸，高清广角自动追加 2×2 重叠分块扫描防漏检远景小脸。"""
        h, w = rgb_u8.shape[:2]
        dets, kpss = self._forward_single(rgb_u8, det_thresh)

        # 高清图（长边 >= 1152）自动用 2×2 重叠分块补充扫描远景小脸（如 24~56px）
        if enable_tiled_boost and max(h, w) >= 1152:
            tile_dets = [dets] if len(dets) else []
            tile_kps = [kpss] if len(kpss) else []
            overlap = 0.15
            tw = int(round(w * (0.5 + overlap * 0.5)))
            th = int(round(h * (0.5 + overlap * 0.5)))
            xs = [0, max(0, w - tw)]
            ys = [0, max(0, h - th)]
            for y0 in ys:
                for x0 in xs:
                    crop = rgb_u8[y0 : y0 + th, x0 : x0 + tw]
                    td, tk = self._forward_single(crop, det_thresh)
                    if len(td):
                        td = td.copy()
                        td[:, [0, 2]] += float(x0)
                        td[:, [1, 3]] += float(y0)
                        tk = tk.copy()
                        tk[..., 0] += float(x0)
                        tk[..., 1] += float(y0)
                        tile_dets.append(td)
                        tile_kps.append(tk)
            if len(tile_dets) > 1 or (len(tile_dets) == 1 and len(dets) == 0):
                merged_d = np.concatenate(tile_dets, axis=0)
                merged_k = np.concatenate(tile_kps, axis=0)
                keep = _nms_boxes(merged_d, 0.42)
                dets, kpss = merged_d[keep], merged_k[keep]

        out: List[Dict[str, Any]] = []
        min_px = float(max(8, min_face_px))
        for i in range(len(dets)):
            x1, y1, x2, y2, sc = [float(v) for v in dets[i]]
            bw, bh = x2 - x1, y2 - y1
            if bw < min_px and bh < min_px:
                continue
            if bw <= 4.0 or bh <= 4.0:
                continue
            # 过滤完全超出画面的异常框
            cx, cy = 0.5 * (x1 + x2), 0.5 * (y1 + y2)
            if cx < -0.25 * bw or cx > w + 0.25 * bw or cy < -0.25 * bh or cy > h + 0.25 * bh:
                continue
            out.append(
                {
                    "bbox": np.array([x1, y1, x2, y2], dtype=np.float32),
                    "score": sc,
                    "kps": kpss[i].astype(np.float32),
                }
            )
        return out


def _synth_kps_from_boxes(boxes: np.ndarray) -> np.ndarray:
    x1, y1, x2, y2 = boxes[:, 0], boxes[:, 1], boxes[:, 2], boxes[:, 3]
    w, h = x2 - x1, y2 - y1
    kps = np.stack(
        [
            np.stack([x1 + 0.32 * w, y1 + 0.38 * h], axis=-1),
            np.stack([x1 + 0.68 * w, y1 + 0.38 * h], axis=-1),
            np.stack([x1 + 0.50 * w, y1 + 0.58 * h], axis=-1),
            np.stack([x1 + 0.35 * w, y1 + 0.78 * h], axis=-1),
            np.stack([x1 + 0.65 * w, y1 + 0.78 * h], axis=-1),
        ],
        axis=1,
    )
    return kps.astype(np.float32)


# ─── ArcFace 身份特征提取 ──────────────────────────────────────────────────────
class ArcFaceEmbedder:
    """纯 ONNX Runtime 实现的 ArcFace (w600k_r50.onnx) 身份特征提取器。"""

    def __init__(self, session: Any):
        self.session = session
        self.input_name = session.get_inputs()[0].name
        self.output_name = session.get_outputs()[0].name

    def embed(self, rgb_u8: np.ndarray, kps: np.ndarray) -> np.ndarray:
        M, _ = cv2.estimateAffinePartial2D(kps.astype(np.float32), ARCFACE_DST_112, method=cv2.LMEDS)
        if M is None:
            M = _similarity_from_kps(kps, ARCFACE_DST_112)
        aligned = cv2.warpAffine(rgb_u8, M, (112, 112), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
        blob = (aligned.astype(np.float32) - 127.5) / 127.5
        blob = np.transpose(blob, (2, 0, 1))[None, ...]
        feat = self.session.run([self.output_name], {self.input_name: blob})[0].reshape(-1).astype(np.float32)
        norm = float(np.linalg.norm(feat))
        return feat / max(norm, 1e-6)


# ─── BiSeNet 19类人脸语义解析 + 解剖学兜底遮罩 ─────────────────────────────────
class BiSeNetParser:
    """FaceFusion / CelebAMask-HQ 标准 bisenet_resnet_34.onnx 推理器。"""

    def __init__(self, session: Any):
        self.session = session
        self.input_name = session.get_inputs()[0].name
        self.output_name = session.get_outputs()[0].name

    def parse(self, crop_rgb_u8: np.ndarray) -> np.ndarray:
        """返回 [512, 512] uint8 语义类别图 (0..18)。"""
        if crop_rgb_u8.shape[0] != 512 or crop_rgb_u8.shape[1] != 512:
            img = cv2.resize(crop_rgb_u8, (512, 512), interpolation=cv2.INTER_LINEAR)
        else:
            img = crop_rgb_u8
        x = img.astype(np.float32) / 255.0
        x = np.transpose(x, (2, 0, 1))[None, ...]
        x = (x - _IMAGENET_MEAN) / _IMAGENET_STD
        logits = self.session.run([self.output_name], {self.input_name: x})[0]
        if logits.ndim == 4:
            cls_map = np.argmax(logits[0], axis=0).astype(np.uint8)
        elif logits.ndim == 3:
            cls_map = np.argmax(logits, axis=0).astype(np.uint8)
        else:
            raise ValueError(f"BiSeNet 输出维度异常：{logits.shape}")
        return cls_map


def canonical_landmarks(cell_size: int, expand_factor: float) -> np.ndarray:
    """在 [cell_size, cell_size] 裁剪框内计算标准 5 点目标坐标（eyes ~45%, nose ~57%, mouth ~68%）。"""
    exp = float(max(1.05, min(3.0, expand_factor)))
    norm = (ARCFACE_DST_112 / 112.0 - np.array([0.5, 0.56], dtype=np.float32)) / exp + np.array([0.5, 0.52], dtype=np.float32)
    return (norm * float(cell_size)).astype(np.float32)


@functools.lru_cache(maxsize=16)
def _ellipse_kernel(size: int) -> np.ndarray:
    return cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (size, size))


@functools.lru_cache(maxsize=32)
def _build_anatomical_face_mask_cached(cell_size: int, exp_q: int, include_hair: bool) -> np.ndarray:
    expand_factor = float(exp_q) / 1000.0
    pts = canonical_landmarks(cell_size, expand_factor)
    mask = _build_anatomical_face_mask_points(cell_size, pts, include_hair=include_hair, scale_mult=1.0)
    mask.setflags(write=False)
    return mask


def _build_anatomical_face_mask_points(
    cell_size: int,
    pts: np.ndarray,
    include_hair: bool = False,
    scale_mult: float = 1.0,
) -> np.ndarray:
    le, re, _nose, lm, rm = pts[0], pts[1], pts[2], pts[3], pts[4]
    dv = re - le
    eye_dist = max(4.0, float(np.linalg.norm(dv)))
    ux, uy = float(dv[0]) / eye_dist, float(dv[1]) / eye_dist
    vx, vy = -uy, ux
    eye_mid = 0.5 * (le + re)
    mouth_mid = 0.5 * (lm + rm)
    cx = float(0.45 * eye_mid[0] + 0.55 * mouth_mid[0] - 0.12 * eye_dist * vx)
    cy = float(0.45 * eye_mid[1] + 0.55 * mouth_mid[1] - 0.12 * eye_dist * vy)

    rx = eye_dist * (1.28 if include_hair else 1.05) * float(scale_mult)
    ry_top = eye_dist * (1.55 if include_hair else 1.08) * float(scale_mult)
    ry_bot = eye_dist * 1.18 * float(scale_mult)

    yy, xx = np.mgrid[0:cell_size, 0:cell_size].astype(np.float32)
    off_x = xx - cx
    off_y = yy - cy
    dx_rot = off_x * ux + off_y * uy
    dy_rot = off_x * vx + off_y * vy

    dx = dx_rot / max(rx, 1.0)
    ry = np.where(dy_rot < 0.0, ry_top, ry_bot)
    jaw_taper = np.where(dy_rot > 0.0, 1.0 - 0.22 * np.clip(dy_rot / max(ry_bot, 1.0), 0.0, 1.0), 1.0)
    dist = np.sqrt((dx / np.maximum(jaw_taper, 0.5)) ** 2 + (dy_rot / np.maximum(ry, 1.0)) ** 2)
    return np.clip((1.05 - dist) / 0.18, 0.0, 1.0).astype(np.float32)


def build_anatomical_face_mask_from_kps(
    cell_size: int,
    kps_crop: Optional[np.ndarray],
    expand_factor: float = 1.6,
    include_hair: bool = False,
    scale_mult: float = 1.0,
) -> np.ndarray:
    """按实际关键点动态生成对齐空间鹅蛋脸解剖包络（kps_crop 缺失时回退标准模板）。"""
    if kps_crop is None:
        return build_anatomical_face_mask(cell_size, expand_factor, include_hair=include_hair)
    pts = np.asarray(kps_crop, dtype=np.float32)
    if pts.shape != (5, 2) or not np.all(np.isfinite(pts)):
        return build_anatomical_face_mask(cell_size, expand_factor, include_hair=include_hair)
    return _build_anatomical_face_mask_points(cell_size, pts, include_hair=include_hair, scale_mult=scale_mult)


def build_anatomical_face_mask(cell_size: int, expand_factor: float, include_hair: bool = False) -> np.ndarray:
    """无 BiSeNet 模型或用户选择「关键点凸包」时的对齐空间解剖学人脸遮罩（只算一次，全片缓存）。"""
    return _build_anatomical_face_mask_cached(int(cell_size), int(round(float(expand_factor) * 1000.0)), bool(include_hair))


def build_bisenet_face_mask(
    parser: BiSeNetParser,
    orig_crop_u8: np.ndarray,
    repaired_crop_u8: np.ndarray,
    mask_mode: str,
    orig_face_px: float,
    expand_factor: float,
    kps_crop: Optional[np.ndarray] = None,
    return_classes: bool = False,
):
    """
    在对齐特写图上生成精准人脸遮罩并自动扣除原图前景遮挡物（手、话筒、衣物、垂发）：
    - 在修复后清晰图上取干净的语义五官边界；
    - 同步解析原裁剪图，对非脸遮挡物做高斯柔边扣除，避免硬挖洞造成距离变换弹坑；
    - 结合当前帧真实 5 点关键点紧致包络限制，排除伸进画框边缘的手臂皮肤误识别。
    """
    h, w = repaired_crop_u8.shape[:2]
    if mask_mode == "脸部+耳颈":
        target_cls = BISENET_FACE_EAR_NECK
    elif mask_mode == "脸部+头发":
        target_cls = BISENET_FACE_HAIR
    else:
        target_cls = BISENET_FACE_CORE

    kps_512 = None
    if kps_crop is not None:
        arr = np.asarray(kps_crop, dtype=np.float32)
        if arr.shape == (5, 2) and np.all(np.isfinite(arr)):
            kps_512 = arr.copy()
            kps_512[:, 0] *= 512.0 / max(float(w), 1.0)
            kps_512[:, 1] *= 512.0 / max(float(h), 1.0)

    cls_rep = parser.parse(repaired_crop_u8)
    m_rep = np.isin(cls_rep, target_cls).astype(np.uint8)

    # 填充五官内部极小孔洞，保持轮廓连续
    k_close = _ellipse_kernel(7)
    m_rep = cv2.morphologyEx(m_rep, cv2.MORPH_CLOSE, k_close)

    # 安全校验：若解析面积异常过小（极端大侧脸/低光照导致 BiSeNet 失灵），回退解剖遮罩
    if int(m_rep.sum()) < 512 * 512 * 0.012:
        fallback_m = build_anatomical_face_mask_from_kps(
            h, kps_crop, expand_factor=expand_factor, include_hair=(mask_mode == "脸部+头发")
        )
        if return_classes:
            return fallback_m, cls_rep, None
        return fallback_m

    m_f = m_rep.astype(np.float32)
    cls_orig: Optional[np.ndarray] = None

    # 防遮挡：仅在「纯脸部（防遮挡）」或「脸部+耳颈」时扣除手/话筒/衣物/头发遮挡（软衰减防硬断崖）
    if mask_mode != "脸部+头发":
        cls_orig = parser.parse(orig_crop_u8)
        m_orig_face = np.isin(cls_orig, BISENET_FACE_EAR_NECK).astype(np.uint8)
        rep_area = float(m_rep.sum())
        orig_area = float(m_orig_face.sum())

        if orig_face_px >= 85.0 and orig_area >= 0.25 * rep_area:
            raw_occ = ((m_rep > 0) & (m_orig_face == 0)).astype(np.uint8)
            k_open = _ellipse_kernel(9)
            occ = cv2.morphologyEx(raw_occ, cv2.MORPH_OPEN, k_open)
            if int(occ.sum()) > 120:
                k_dil = _ellipse_kernel(5)
                occ = cv2.dilate(occ, k_dil)
                occ_soft = cv2.GaussianBlur(occ.astype(np.float32), (0, 0), 2.0)
                m_f *= np.clip(1.0 - occ_soft, 0.0, 1.0)
        elif orig_face_px >= 40.0 and orig_area >= 0.20 * rep_area:
            hard_occ = ((m_rep > 0) & np.isin(cls_orig, (16, 17, 18))).astype(np.uint8)
            k_open = _ellipse_kernel(11)
            occ = cv2.morphologyEx(hard_occ, cv2.MORPH_OPEN, k_open)
            if int(occ.sum()) > 180:
                occ_soft = cv2.GaussianBlur(occ.astype(np.float32), (0, 0), 2.0)
                m_f *= np.clip(1.0 - occ_soft, 0.0, 1.0)

        # 五官一致性防鬼影：原图清晰可辨五官时，禁止重绘在原图裸臂/纯肤色区凭空贴出眼球、眉毛或双层嘴唇
        if orig_face_px >= 100.0:
            _organ_cls = (2, 3, 4, 5, 11, 12, 13)
            m_orig_org = np.isin(cls_orig, _organ_cls).astype(np.uint8)
            if int(m_orig_org.sum()) >= 200:
                m_rep_org = np.isin(cls_rep, _organ_cls).astype(np.uint8)
                orig_org_zone = cv2.dilate(m_orig_org, _ellipse_kernel(23))
                org_occ = ((m_rep_org > 0) & (orig_org_zone == 0)).astype(np.uint8)
                if int(org_occ.sum()) > 24:
                    org_occ = cv2.dilate(org_occ, _ellipse_kernel(5))
                    org_occ_soft = cv2.GaussianBlur(org_occ.astype(np.float32), (0, 0), 2.0)
                    m_f *= np.clip(1.0 - org_occ_soft, 0.0, 1.0)
    elif return_classes:
        cls_orig = parser.parse(orig_crop_u8)

    # 限制在基于当前帧真实关键点的安全鹅蛋脸包络内（排除伸入边缘的手臂皮肤误识别）
    if kps_512 is not None:
        env_mult = 1.18 if mask_mode == "纯脸部（防遮挡）" else 1.28
        safety = build_anatomical_face_mask_from_kps(
            512, kps_512, expand_factor=expand_factor, include_hair=(mask_mode == "脸部+头发"), scale_mult=env_mult
        )
    else:
        safety = build_anatomical_face_mask(512, expand_factor * 0.82, include_hair=(mask_mode == "脸部+头发"))
    m_f = m_f * np.clip(safety * 2.0, 0.0, 1.0)
    if h != 512 or w != 512:
        m_f = cv2.resize(m_f, (w, h), interpolation=cv2.INTER_LINEAR)
    out_m = np.clip(m_f, 0.0, 1.0).astype(np.float32)
    if return_classes:
        return out_m, cls_rep, cls_orig
    return out_m


def extract_reference_detail_map(
    ref_u8: np.ndarray,
    detector: SCRFDDetector,
    expand_factor: float = 1.6,
    target_size: int = 512,
) -> Optional[np.ndarray]:
    """
    从高清参考人脸中提取绑定在标准五官坐标系的无光照皮肤毛孔/唇纹微浮雕高频图（float16, [target_size, target_size]）。
    通过局部包络归一化与双曲正切软限幅，剔除硬边阶跃（发丝/鼻孔影），只保留纯净皮肤真微肌理。
    """
    if ref_u8 is None or detector is None:
        return None
    try:
        dets = detector.detect(ref_u8, det_thresh=0.30, min_face_px=16, enable_tiled_boost=True)
    except Exception:
        return None
    if not dets:
        return None

    def _rank(d):
        bw = max(1.0, float(d["bbox"][2] - d["bbox"][0]))
        bh = max(1.0, float(d["bbox"][3] - d["bbox"][1]))
        kps = d["kps"]
        eye_dx = abs(float(kps[1][0] - kps[0][0]))
        eye_mid_x = 0.5 * (float(kps[0][0]) + float(kps[1][0]))
        nose_off = abs(float(kps[2][0]) - eye_mid_x) / max(eye_dx, 1.0)
        frontal_bonus = max(0.25, 1.0 - 0.85 * nose_off) * min(1.0, (eye_dx / bw) / 0.28)
        return (bw * bh) * (float(d["score"]) ** 2) * frontal_bonus

    best = max(dets, key=_rank)
    sz = int(max(128, target_size))
    dst_kps = canonical_landmarks(sz, float(expand_factor))
    M = _similarity_from_kps(best["kps"], dst_kps)
    aligned = cv2.warpAffine(ref_u8, M, (sz, sz), flags=cv2.INTER_LANCZOS4, borderMode=cv2.BORDER_REPLICATE)
    rgb_f = aligned.astype(np.float32) / 255.0
    y = (0.299 * rgb_f[..., 0] + 0.587 * rgb_f[..., 1] + 0.114 * rgb_f[..., 2]).astype(np.float32)

    g07 = cv2.GaussianBlur(y, (0, 0), 0.7)
    g20 = cv2.GaussianBlur(y, (0, 0), 2.0)
    g46 = cv2.GaussianBlur(y, (0, 0), 4.6)
    g_env = np.maximum(cv2.GaussianBlur(y, (0, 0), 6.0), 0.18)

    fine = (g07 - g20) / g_env
    mid = (g20 - g46) / g_env
    detail = 0.72 * fine + 0.42 * mid
    # 剔除发丝、鼻翼影、高光边缘的强阶跃，只留纯净真毛孔/唇纹微浮雕
    detail = 0.035 * np.tanh(detail / 0.035)
    # 若参考图本身是极低清模糊图导致无纹理，过滤掉无效全零图
    if float(np.std(detail)) < 1e-4:
        return None
    return detail.astype(np.float16)


# ─── 相似变换（Umeyama 无剪切）+ One-Euro 平滑 ─────────────────────────────────
def _similarity_from_kps(src_pts: np.ndarray, dst_pts: np.ndarray) -> np.ndarray:
    """Umeyama 2D 相似变换（仅平移+均匀缩放+旋转），保证永远有解且无剪切畸变。"""
    src = src_pts.astype(np.float64)
    dst = dst_pts.astype(np.float64)
    src_mean = src.mean(axis=0)
    dst_mean = dst.mean(axis=0)
    src_c = src - src_mean
    dst_c = dst - dst_mean
    var = float(np.sum(src_c ** 2)) / max(len(src), 1)
    if var < 1e-8:
        return np.array([[1.0, 0.0, dst_mean[0] - src_mean[0]], [0.0, 1.0, dst_mean[1] - src_mean[1]]], dtype=np.float32)
    cov = (dst_c.T @ src_c) / float(len(src))
    U, S, Vt = np.linalg.svd(cov)
    d = np.ones(2, dtype=np.float64)
    if np.linalg.det(U) * np.linalg.det(Vt) < 0:
        d[1] = -1.0
    R = U @ np.diag(d) @ Vt
    scale = float(np.sum(S * d)) / var
    t = dst_mean - scale * (R @ src_mean)
    M = np.zeros((2, 3), dtype=np.float32)
    M[:, :2] = (scale * R).astype(np.float32)
    M[:, 2] = t.astype(np.float32)
    return M


def decompose_similarity(M: np.ndarray, cell_size: int) -> Tuple[float, float, float, float]:
    """将 2×3 相似矩阵解析分解为 (src_cx, src_cy, scale, angle_rad)（利用正交缩放解析逆，无需通用矩阵求逆）。"""
    a, b = float(M[0, 0]), float(M[1, 0])
    s2 = max(1e-8, a * a + b * b)
    scale = math.sqrt(s2)
    angle = math.atan2(b, a)
    dx = 0.5 * float(cell_size) - float(M[0, 2])
    dy = 0.5 * float(cell_size) - float(M[1, 2])
    src_cx = (a * dx + b * dy) / s2
    src_cy = (-b * dx + a * dy) / s2
    return src_cx, src_cy, scale, angle


def compose_similarity(src_cx: float, src_cy: float, scale: float, angle: float, cell_size: int) -> np.ndarray:
    """由平滑后的 (src_cx, src_cy, scale, angle) 精确重建 2×3 相似变换矩阵。"""
    ca, sa = math.cos(angle) * scale, math.sin(angle) * scale
    half = 0.5 * float(cell_size)
    tx = half - (ca * src_cx - sa * src_cy)
    ty = half - (sa * src_cx + ca * src_cy)
    return np.array([[ca, -sa, tx], [sa, ca, ty]], dtype=np.float32)


def invert_affine_2x3(M: np.ndarray) -> np.ndarray:
    A = M[:, :2].astype(np.float64)
    b = M[:, 2].astype(np.float64)
    A_inv = np.linalg.inv(A)
    b_inv = -(A_inv @ b)
    out = np.zeros((2, 3), dtype=np.float32)
    out[:, :2] = A_inv.astype(np.float32)
    out[:, 2] = b_inv.astype(np.float32)
    return out


class OneEuroFilter1D:
    """自适应低通滤波器：静止时极稳零抖动，快速转头时低延迟紧跟。"""

    def __init__(self, freq: float = 24.0, min_cutoff: float = 1.2, beta: float = 0.04, d_cutoff: float = 1.0):
        self.freq = float(freq)
        self.min_cutoff = float(min_cutoff)
        self.beta = float(beta)
        self.d_cutoff = float(d_cutoff)
        self.x_prev: Optional[float] = None
        self.dx_prev: float = 0.0

    @staticmethod
    def _alpha(cutoff: float, freq: float) -> float:
        tau = 1.0 / (2.0 * math.pi * max(cutoff, 1e-4))
        te = 1.0 / max(freq, 1e-4)
        return 1.0 / (1.0 + tau / te)

    def __call__(self, x: float) -> float:
        if self.x_prev is None:
            self.x_prev = float(x)
            self.dx_prev = 0.0
            return self.x_prev
        dx = (float(x) - self.x_prev) * self.freq
        a_d = self._alpha(self.d_cutoff, self.freq)
        dx_hat = a_d * dx + (1.0 - a_d) * self.dx_prev
        cutoff = self.min_cutoff + self.beta * abs(dx_hat)
        a = self._alpha(cutoff, self.freq)
        x_hat = a * float(x) + (1.0 - a) * self.x_prev
        self.x_prev = x_hat
        self.dx_prev = dx_hat
        return x_hat


def smooth_pose_sequence(
    poses: List[Tuple[float, float, float, float]],
    smooth_strength: float = 0.65,
    fps: float = 24.0,
    max_pos_ratio: float = 0.12,
    cell_size: int = 512,
    expand_factor: float = 1.6,
) -> List[Tuple[float, float, float, float]]:
    """对连续帧序列的 (cx, cy, scale, angle) 做 3 帧中值去单帧尖峰 + 前向/后向零相位 One-Euro 平滑。"""
    n = len(poses)
    s = float(max(0.0, min(1.0, smooth_strength)))
    if n <= 1 or s <= 1e-3:
        return list(poses)

    # 先对单帧 SCRFD 尖峰做 3 帧中值抑制并按平滑强度渐进混入，消除钳制向尖峰回拉的问题
    if n >= 3:
        med_mix = min(1.0, s / 0.25)
        poses_clean: List[Tuple[float, float, float, float]] = []
        for i in range(n):
            i0 = max(0, i - 1)
            i1 = min(n, i + 2)
            sl = poses[i0:i1]
            cx0, cy0, sc0, a0 = poses[i]
            cx_m = float(np.median([p[0] for p in sl]))
            cy_m = float(np.median([p[1] for p in sl]))
            lsc0 = math.log(max(sc0, 1e-4))
            lsc_m = float(np.median([math.log(max(p[2], 1e-4)) for p in sl]))
            da_m = float(np.median([math.atan2(math.sin(p[3] - a0), math.cos(p[3] - a0)) for p in sl]))
            cx_c = cx0 + med_mix * (cx_m - cx0)
            cy_c = cy0 + med_mix * (cy_m - cy0)
            sc_c = math.exp(lsc0 + med_mix * (lsc_m - lsc0))
            a_c = math.atan2(math.sin(a0 + med_mix * da_m), math.cos(a0 + med_mix * da_m))
            poses_clean.append((cx_c, cy_c, sc_c, a_c))
    else:
        poses_clean = list(poses)

    # smooth_strength 越大，min_cutoff 越小；同时保持较高动态 beta 防止快速转头滞后
    min_cut_pos = 3.5 * (1.0 - s) + 0.45 * s
    min_cut_ang = 2.5 * (1.0 - s) + 0.30 * s
    beta_pos = 0.15 * (1.0 - 0.5 * s) + 0.03
    beta_ang = 0.25 * (1.0 - 0.5 * s) + 0.05

    def _run_pass(seq: List[Tuple[float, float, float, float]]) -> List[Tuple[float, float, float, float]]:
        fx = OneEuroFilter1D(fps, min_cut_pos, beta_pos)
        fy = OneEuroFilter1D(fps, min_cut_pos, beta_pos)
        fs = OneEuroFilter1D(fps, min_cut_ang, beta_ang)
        fc = OneEuroFilter1D(fps, min_cut_ang, beta_ang)
        fn = OneEuroFilter1D(fps, min_cut_ang, beta_ang)
        out = []
        for cx, cy, sc, ang in seq:
            cx_s = fx(cx)
            cy_s = fy(cy)
            sc_s = math.exp(fs(math.log(max(sc, 1e-4))))
            ca = fc(math.cos(ang))
            sa = fn(math.sin(ang))
            ang_s = math.atan2(sa, ca)
            out.append((cx_s, cy_s, sc_s, ang_s))
        return out

    fwd = _run_pass(poses_clean)
    bwd = _run_pass(list(reversed(poses_clean)))
    bwd.reverse()

    # 零相位平均 + 相对去尖峰姿态的安全偏差钳制（防快速运动拖偏脸部中心，同时避免被单帧毛刺回拉）
    merged: List[Tuple[float, float, float, float]] = []
    max_ang_rad = 0.122  # ±7°
    for (x0, y0, sc0, a0), (x1, y1, s1, a1), (x2, y2, s2, a2) in zip(poses_clean, fwd, bwd):
        ca = 0.5 * (math.cos(a1) + math.cos(a2))
        sa = 0.5 * (math.sin(a1) + math.sin(a2))
        xs = 0.5 * (x1 + x2)
        ys = 0.5 * (y1 + y2)
        scs = math.sqrt(max(s1 * s2, 1e-8))
        angs = math.atan2(sa, ca)

        est_face_px = max(16.0, 0.55 * float(cell_size) / max(float(expand_factor), 1.0) / max(sc0, 1e-4))
        max_dx = float(max_pos_ratio) * est_face_px
        dx = xs - x0
        dy = ys - y0
        dist = math.hypot(dx, dy)
        if max_dx > 0.0 and dist > max_dx:
            ratio = max_dx / dist
            xs = x0 + dx * ratio
            ys = y0 + dy * ratio

        sc_ratio = max(0.90, min(1.11, scs / max(sc0, 1e-4)))
        scs = sc0 * sc_ratio

        da = math.atan2(math.sin(angs - a0), math.cos(angs - a0))
        da = max(-max_ang_rad, min(max_ang_rad, da))
        angs = math.atan2(math.sin(a0 + da), math.cos(a0 + da))

        merged.append((xs, ys, scs, angs))
    return merged


# ─── 镜头硬切检测与多人轨迹追踪 ────────────────────────────────────────────────
def detect_shot_cuts(frames_small_u8: Sequence[np.ndarray]) -> set:
    """在 64×64 缩略帧序列上检测镜头硬切，返回发生硬切的帧索引集合（该帧为新镜头首帧）。"""
    cuts = set()
    if len(frames_small_u8) <= 1:
        return cuts
    prev_f = frames_small_u8[0].astype(np.float32) / 255.0
    prev_hist = cv2.calcHist([frames_small_u8[0]], [0, 1, 2], None, [8, 8, 8], [0, 256, 0, 256, 0, 256]).flatten()
    prev_hist /= max(float(prev_hist.sum()), 1e-6)
    for t in range(1, len(frames_small_u8)):
        cur_u8 = frames_small_u8[t]
        cur_f = cur_u8.astype(np.float32) / 255.0
        mad = float(np.mean(np.abs(cur_f - prev_f)))
        cur_hist = cv2.calcHist([cur_u8], [0, 1, 2], None, [8, 8, 8], [0, 256, 0, 256, 0, 256]).flatten()
        cur_hist /= max(float(cur_hist.sum()), 1e-6)
        hist_corr = float(cv2.compareHist(prev_hist.astype(np.float32), cur_hist.astype(np.float32), cv2.HISTCMP_CORREL))
        if mad > 0.32 and hist_corr < 0.62:
            cuts.add(t)
        prev_f = cur_f
        prev_hist = cur_hist
    return cuts


def _bbox_iou(a: np.ndarray, b: np.ndarray) -> float:
    xx1 = max(float(a[0]), float(b[0]))
    yy1 = max(float(a[1]), float(b[1]))
    xx2 = min(float(a[2]), float(b[2]))
    yy2 = min(float(a[3]), float(b[3]))
    inter = max(0.0, xx2 - xx1) * max(0.0, yy2 - yy1)
    area_a = max(0.0, float(a[2] - a[0])) * max(0.0, float(a[3] - a[1]))
    area_b = max(0.0, float(b[2] - b[0])) * max(0.0, float(b[3] - b[1]))
    return inter / max(area_a + area_b - inter, 1e-6)


def track_faces_across_frames(
    per_frame_dets: List[List[Dict[str, Any]]],
    shot_cuts: set,
    max_gap: int = 6,
    min_track_len: int = 3,
) -> List[Dict[str, Any]]:
    """
    多人跨帧追踪（同一镜头内按位置+IoU+尺度匹配，镜头硬切自动断开，短暂漏检自动插值）：
    返回轨迹列表，每条轨迹包含：
      - track_id: int
      - shot_id: int
      - frames: Dict[int, Dict]  # frame_idx -> {bbox, kps, score, interpolated}
      - start_f, end_f: int
      - median_size: float
      - prominence: float
    """
    n_frames = len(per_frame_dets)
    eff_min_len = min(int(min_track_len), max(1, n_frames))
    tracks: List[Dict[str, Any]] = []
    active_ids: List[int] = []
    next_id = 0
    shot_id = 0

    for t in range(n_frames):
        if t in shot_cuts:
            active_ids = []
            shot_id += 1

        dets = per_frame_dets[t]
        # 剔除超出最大失联帧数的活跃轨迹
        active_ids = [tid for tid in active_ids if t - tracks[tid]["last_f"] <= max_gap + 1]

        matched_tracks = set()
        matched_dets = set()
        pairs: List[Tuple[float, int, int]] = []

        for tid in active_ids:
            tr = tracks[tid]
            last = tr["frames"][tr["last_f"]]
            lb = last["bbox"]
            lcx, lcy = 0.5 * (lb[0] + lb[2]), 0.5 * (lb[1] + lb[3])
            lsize = max(12.0, math.hypot(lb[2] - lb[0], lb[3] - lb[1]))
            # 简单匀速预测
            vx, vy = tr["vel"]
            dt = float(t - tr["last_f"])
            pcx, pcy = lcx + vx * min(dt, 3.0), lcy + vy * min(dt, 3.0)

            for di, det in enumerate(dets):
                db = det["bbox"]
                dcx, dcy = 0.5 * (db[0] + db[2]), 0.5 * (db[1] + db[3])
                dsize = max(12.0, math.hypot(db[2] - db[0], db[3] - db[1]))
                dist_norm = math.hypot(dcx - pcx, dcy - pcy) / max(lsize, dsize)
                scale_ratio = max(lsize, dsize) / max(min(lsize, dsize), 1.0)
                if dist_norm > 1.35 + 0.18 * dt or scale_ratio > 2.2:
                    continue
                iou = _bbox_iou(lb, db)
                score = iou * 2.0 - dist_norm - 0.35 * (scale_ratio - 1.0)
                pairs.append((score, tid, di))

        pairs.sort(key=lambda x: x[0], reverse=True)
        for _sc, tid, di in pairs:
            if tid in matched_tracks or di in matched_dets:
                continue
            matched_tracks.add(tid)
            matched_dets.add(di)
            tr = tracks[tid]
            det = dets[di]
            lb = tr["frames"][tr["last_f"]]["bbox"]
            db = det["bbox"]
            dt = max(1.0, float(t - tr["last_f"]))
            vx = (0.5 * (db[0] + db[2]) - 0.5 * (lb[0] + lb[2])) / dt
            vy = (0.5 * (db[1] + db[3]) - 0.5 * (lb[1] + lb[3])) / dt
            tr["vel"] = (0.6 * vx + 0.4 * tr["vel"][0], 0.6 * vy + 0.4 * tr["vel"][1])
            tr["frames"][t] = {
                "bbox": det["bbox"].copy(),
                "kps": det["kps"].copy(),
                "score": float(det["score"]),
                "interpolated": False,
            }
            tr["last_f"] = t

        for di, det in enumerate(dets):
            if di in matched_dets:
                continue
            tid = next_id
            next_id += 1
            tracks.append(
                {
                    "track_id": tid,
                    "shot_id": shot_id,
                    "frames": {
                        t: {
                            "bbox": det["bbox"].copy(),
                            "kps": det["kps"].copy(),
                            "score": float(det["score"]),
                            "interpolated": False,
                        }
                    },
                    "last_f": t,
                    "vel": (0.0, 0.0),
                }
            )
            active_ids.append(tid)

    # 过滤短噪点轨迹 + 短暂漏检线性插值
    valid_tracks: List[Dict[str, Any]] = []
    for tr in tracks:
        raw_keys = sorted(tr["frames"].keys())
        if len(raw_keys) < eff_min_len:
            continue
        for k_idx in range(len(raw_keys) - 1):
            f0, f1 = raw_keys[k_idx], raw_keys[k_idx + 1]
            gap = f1 - f0 - 1
            if 0 < gap <= max_gap:
                d0, d1 = tr["frames"][f0], tr["frames"][f1]
                for g in range(1, gap + 1):
                    w1 = float(g) / float(gap + 1)
                    w0 = 1.0 - w1
                    tr["frames"][f0 + g] = {
                        "bbox": (w0 * d0["bbox"] + w1 * d1["bbox"]).astype(np.float32),
                        "kps": (w0 * d0["kps"] + w1 * d1["kps"]).astype(np.float32),
                        "score": float(w0 * d0["score"] + w1 * d1["score"]),
                        "interpolated": True,
                    }
        all_keys = sorted(tr["frames"].keys())
        sizes = [
            0.5 * (float(tr["frames"][f]["bbox"][2] - tr["frames"][f]["bbox"][0]) + float(tr["frames"][f]["bbox"][3] - tr["frames"][f]["bbox"][1]))
            for f in all_keys
        ]
        med_size = float(np.median(sizes)) if sizes else 0.0
        tr["start_f"] = all_keys[0]
        tr["end_f"] = all_keys[-1]
        tr["median_size"] = med_size
        tr["prominence"] = float(len(all_keys)) * (med_size ** 1.3)
        valid_tracks.append(tr)

    valid_tracks.sort(key=lambda x: x["prominence"], reverse=True)
    return valid_tracks


def pack_tracks_into_atlas_slots(tracks: List[Dict[str, Any]], max_slots: int = 9) -> Tuple[List[List[Dict[str, Any]]], int]:
    """
    将多人轨迹打包进最少数量的 Atlas 宫格槽位（区间着色）：
    同一镜头同时出现的多人分到不同格子；跨镜互不重叠的轨迹自动复用格子，减少无效分辨率浪费。
    返回 (slots, grid_side)，grid_side ∈ {1, 2, 3}。
    """
    slots: List[List[Dict[str, Any]]] = []
    # 按显著度优先 + 出现顺序分配（max_faces=1 时保住最显著主角，不被早期短误检占坑）
    ordered = sorted(tracks, key=lambda tr: (-tr["prominence"], tr["start_f"]))
    for tr in ordered:
        placed = False
        for sl in slots:
            # 优先复用与槽内已有轨迹间隔至少 5 帧的槽位（避开 H3 3D-VAE 同一个 4 帧时间块，防跨镜串影）
            if all(tr["end_f"] + 5 < other["start_f"] or tr["start_f"] > other["end_f"] + 5 for other in sl):
                sl.append(tr)
                placed = True
                break
        if not placed:
            if len(slots) < max_slots:
                slots.append([tr])
            else:
                # 槽位数已达上限时，允许复用完全无帧重叠的槽位（如快速拉远/切镜导致的相邻分段轨迹），选最小间隔最大的槽位
                best_sl = None
                best_gap = -1
                for sl in slots:
                    if sl and all(tr["end_f"] < other["start_f"] or tr["start_f"] > other["end_f"] for other in sl):
                        gap = min(
                            (other["start_f"] - tr["end_f"] if tr["end_f"] < other["start_f"] else tr["start_f"] - other["end_f"])
                            for other in sl
                        )
                        if gap > best_gap:
                            best_gap = gap
                            best_sl = sl
                if best_sl is not None:
                    best_sl.append(tr)
                else:
                    # 仅当所有槽位均与当前轨迹存在同帧重叠时，才判定为同屏多余路人跳过
                    _LOG.warning("[H3 人脸追踪提取] 画面同时出现人脸超过上限 %d，已跳过较小路人轨迹", max_slots)

    n_slots = len(slots)
    if n_slots <= 1:
        grid = 1
    elif n_slots <= 4:
        grid = 2
    else:
        grid = 3
    return slots, grid


# ─── 重绘后亚像素微位移锁正（Phase Correlation Shift Lock）─────────────────────
def estimate_crop_shift(orig_crop_u8: np.ndarray, rep_crop_u8: np.ndarray, max_shift_ratio: float = 0.04) -> Tuple[float, float]:
    """测算重绘后裁剪图相对原裁剪图在五官核心区的亚像素位移 (dx, dy)，用于贴回前锁回原位。"""
    h, w = orig_crop_u8.shape[:2]
    if rep_crop_u8.shape[:2] != (h, w):
        rep_crop_u8 = cv2.resize(rep_crop_u8, (w, h), interpolation=cv2.INTER_AREA)

    # 仅在中心五官带 [22%:78%, 22%:78%] 测算，排除背景边缘干扰
    y0, y1 = int(h * 0.22), int(h * 0.78)
    x0, x1 = int(w * 0.22), int(w * 0.78)
    if y1 - y0 < 24 or x1 - x0 < 24:
        return 0.0, 0.0

    g0 = cv2.cvtColor(orig_crop_u8[y0:y1, x0:x1], cv2.COLOR_RGB2GRAY).astype(np.float32)
    g1 = cv2.cvtColor(rep_crop_u8[y0:y1, x0:x1], cv2.COLOR_RGB2GRAY).astype(np.float32)

    # 轻度高斯平滑压掉远景原图马赛克与重绘高频细节差异，对齐五官大结构
    g0 = cv2.GaussianBlur(g0, (5, 5), 1.2)
    g1 = cv2.GaussianBlur(g1, (5, 5), 1.2)

    win = cv2.createHanningWindow((g0.shape[1], g0.shape[0]), cv2.CV_32F)
    (dx, dy), response = cv2.phaseCorrelate(g0, g1, win)
    max_shift = max(2.0, float(min(h, w)) * float(max_shift_ratio))
    if not (math.isfinite(dx) and math.isfinite(dy)) or response < 0.08:
        return 0.0, 0.0
    if abs(dx) > max_shift or abs(dy) > max_shift:
        return 0.0, 0.0
    return float(dx), float(dy)


def shift_image_subpixel(img_f32: np.ndarray, dx: float, dy: float) -> np.ndarray:
    """将重绘图平移 (-dx, -dy) 对齐回原图坐标。"""
    if abs(dx) < 0.15 and abs(dy) < 0.15:
        return img_f32
    h, w = img_f32.shape[:2]
    M = np.array([[1.0, 0.0, -dx], [0.0, 1.0, -dy]], dtype=np.float32)
    return cv2.warpAffine(img_f32, M, (w, h), flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE)


def compose_align_matrix(dx_c: float, dy_c: float, scale: float, ang_rad: float, w: int, h: int) -> np.ndarray:
    """按画面中心重建重绘图对齐原图的 2×3 相似变换矩阵（适配任意超分缩放比例）。"""
    cx, cy = 0.5 * float(w), 0.5 * float(h)
    ca = float(scale) * math.cos(float(ang_rad))
    sa = float(scale) * math.sin(float(ang_rad))
    tx = cx + float(dx_c) - (ca * cx - sa * cy)
    ty = cy + float(dy_c) - (sa * cx + ca * cy)
    return np.array([[ca, -sa, tx], [sa, ca, ty]], dtype=np.float32)


def _refine_similarity_lk_ransac(
    orig_crop_u8: np.ndarray,
    rep_crop_u8: np.ndarray,
    M_coarse: np.ndarray,
) -> np.ndarray:
    """在粗相似变换后使用前后向一致性 PyrLK 光流 + RANSAC 做 0.1~0.3px 亚像素相似微调。"""
    h, w = orig_crop_u8.shape[:2]
    rep_w = cv2.warpAffine(rep_crop_u8, M_coarse, (w, h), flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE)
    g_orig = cv2.GaussianBlur(cv2.cvtColor(orig_crop_u8, cv2.COLOR_RGB2GRAY), (7, 7), 1.4)
    g_repw = cv2.GaussianBlur(cv2.cvtColor(rep_w, cv2.COLOR_RGB2GRAY), (7, 7), 1.4)
    roi_mask = np.zeros((h, w), dtype=np.uint8)
    roi_mask[int(h * 0.18) : int(h * 0.84), int(w * 0.18) : int(w * 0.82)] = 255
    p0 = cv2.goodFeaturesToTrack(g_repw, maxCorners=120, qualityLevel=0.01, minDistance=7, mask=roi_mask)
    if p0 is None or len(p0) < 10:
        return M_coarse
    p1, st, _ = cv2.calcOpticalFlowPyrLK(g_repw, g_orig, p0, None, winSize=(25, 25), maxLevel=3)
    if p1 is None or st is None:
        return M_coarse
    p0_b, st_b, _ = cv2.calcOpticalFlowPyrLK(g_orig, g_repw, p1, None, winSize=(25, 25), maxLevel=3)
    if p0_b is None or st_b is None:
        return M_coarse
    fb = np.linalg.norm((p0 - p0_b).reshape(-1, 2), axis=1)
    good = (st.reshape(-1) == 1) & (st_b.reshape(-1) == 1) & (fb < 1.2)
    if int(np.sum(good)) < 10:
        return M_coarse
    M_ref, inl = cv2.estimateAffinePartial2D(p0[good], p1[good], method=cv2.RANSAC, ransacReprojThreshold=1.8)
    n_good = int(np.sum(good))
    n_inl = int(np.sum(inl)) if inl is not None else 0
    if M_ref is None or n_inl < 16 or (float(n_inl) / max(n_good, 1)) < 0.50:
        return M_coarse
    a, b = float(M_ref[0, 0]), float(M_ref[1, 0])
    sc_r = math.hypot(a, b)
    ang_r_deg = abs(math.degrees(math.atan2(b, a)))
    cx, cy = 0.5 * float(w), 0.5 * float(h)
    dx_r = (a * cx - b * cy + float(M_ref[0, 2])) - cx
    dy_r = (b * cx + a * cy + float(M_ref[1, 2])) - cy
    if not (0.95 <= sc_r <= 1.05 and ang_r_deg <= 2.5 and math.hypot(dx_r, dy_r) <= 0.025 * float(min(w, h))):
        return M_coarse
    M3_c = np.vstack([M_coarse, [0.0, 0.0, 1.0]])
    M3_r = np.vstack([M_ref, [0.0, 0.0, 1.0]])
    return (M3_r @ M3_c)[:2].astype(np.float32)


def _smoothstep01(x: float) -> float:
    t = max(0.0, min(1.0, float(x)))
    return t * t * (3.0 - 2.0 * t)


def refine_align_inner_ecc(
    orig_img: np.ndarray,
    rep_coarse_img: np.ndarray,
    kps_dst: Optional[np.ndarray],
    expand_factor: float = 1.6,
    cell_size: Optional[int] = None,
    ds_size: int = 256,
) -> Tuple[float, float, float, float, float]:
    """
    在内脸五官椭圆 ROI（排除刘海/头发/背景）上跑欧几里得 ECC 亚像素精锁，
    将平滑粗对齐后的重绘图精准锁回原图五官位置，彻底消除 24Hz 窄幅跳动。
    支持 3 通道 RGB 或已降采样的单通道灰度图，返回 (dx_cell, dy_cell, ang_rad, cc, weight)。
    """
    h0, w0 = orig_img.shape[:2]
    eff_cell = int(cell_size) if cell_size is not None and int(cell_size) > 0 else max(h0, w0)
    if min(h0, w0) < 32:
        return 0.0, 0.0, 0.0, 0.0, 0.0

    def _to_gray(im: np.ndarray) -> np.ndarray:
        if im.ndim == 2:
            return im
        if im.shape[2] == 1:
            return im[:, :, 0]
        return cv2.cvtColor(im[:, :, :3], cv2.COLOR_RGB2GRAY)

    go_src = _to_gray(orig_img)
    gr_src = _to_gray(rep_coarse_img)
    if gr_src.shape[:2] != (h0, w0):
        gr_src = cv2.resize(gr_src, (w0, h0), interpolation=cv2.INTER_AREA)

    if max(h0, w0) > int(ds_size):
        sc_ds = float(ds_size) / float(max(h0, w0))
        nw = max(48, int(round(w0 * sc_ds)))
        nh = max(48, int(round(h0 * sc_ds)))
        go_u8 = cv2.resize(go_src, (nw, nh), interpolation=cv2.INTER_AREA)
        gr_u8 = cv2.resize(gr_src, (nw, nh), interpolation=cv2.INTER_AREA)
    else:
        nw, nh = w0, h0
        go_u8 = go_src
        gr_u8 = gr_src

    if kps_dst is not None:
        k_arr = np.asarray(kps_dst, dtype=np.float32)
        if k_arr.shape != (5, 2) or not np.all(np.isfinite(k_arr)):
            k_arr = canonical_landmarks(eff_cell, expand_factor)
    else:
        k_arr = canonical_landmarks(eff_cell, expand_factor)

    k = k_arr.copy()
    k[:, 0] *= float(nw) / max(float(eff_cell), 1.0)
    k[:, 1] *= float(nh) / max(float(eff_cell), 1.0)

    eye_c = 0.5 * (k[0] + k[1])
    mouth_c = 0.5 * (k[3] + k[4])
    eye_d = max(8.0, float(np.linalg.norm(k[1] - k[0])))
    face_h = max(10.0, float(np.linalg.norm(mouth_c - eye_c)))
    cx_e = float(0.55 * k[2, 0] + 0.225 * eye_c[0] + 0.225 * mouth_c[0])
    cy_e = float(0.45 * eye_c[1] + 0.55 * mouth_c[1])
    rx = max(6, int(round(eye_d * 0.92)))
    ry = max(6, int(round(face_h * 0.88)))

    roi = np.zeros((nh, nw), dtype=np.uint8)
    cv2.ellipse(roi, (int(round(cx_e)), int(round(cy_e))), (rx, ry), 0.0, 0.0, 360.0, 255, -1)
    mb = roi > 128
    if int(mb.sum()) < 48:
        return 0.0, 0.0, 0.0, 0.0, 0.0

    go_g = go_u8.astype(np.float32)
    gr_g = gr_u8.astype(np.float32)
    sharp_o = float(np.mean(np.abs(cv2.Laplacian(go_g, cv2.CV_32F)[mb])))

    go_b = cv2.GaussianBlur(go_g, (3, 3), 0.8)
    gr_b = cv2.GaussianBlur(gr_g, (3, 3), 0.8)
    vo = go_b[mb]
    vr = gr_b[mb]
    so_std = float(vo.std())
    sr_std = float(vr.std())
    if so_std < 4.0 or sr_std < 4.0:
        return 0.0, 0.0, 0.0, 0.0, 0.0

    go_n = ((go_b - float(vo.mean())) / max(so_std, 1.0)).astype(np.float32)
    gr_n = ((gr_b - float(vr.mean())) / max(sr_std, 1.0)).astype(np.float32)

    warp = np.eye(2, 3, dtype=np.float32)
    crit = (cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 30, 1e-4)
    try:
        cc, warp = cv2.findTransformECC(
            go_n, gr_n, warp, cv2.MOTION_EUCLIDEAN, crit, inputMask=roi, gaussFiltSize=3
        )
    except cv2.error:
        return 0.0, 0.0, 0.0, 0.0, 0.0

    try:
        M_inv = invert_affine_2x3(warp)
    except np.linalg.LinAlgError:
        return 0.0, 0.0, 0.0, 0.0, 0.0

    a, b = float(M_inv[0, 0]), float(M_inv[1, 0])
    ang = math.atan2(b, a)
    cx_i, cy_i = 0.5 * float(nw), 0.5 * float(nh)
    scale_to_cell_x = float(eff_cell) / max(float(nw), 1.0)
    scale_to_cell_y = float(eff_cell) / max(float(nh), 1.0)
    dx_cell = ((a * cx_i - b * cy_i + float(M_inv[0, 2])) - cx_i) * scale_to_cell_x
    dy_cell = ((b * cx_i + a * cy_i + float(M_inv[1, 2])) - cy_i) * scale_to_cell_y

    if not (
        math.isfinite(dx_cell)
        and math.isfinite(dy_cell)
        and math.isfinite(ang)
        and math.isfinite(float(cc))
    ):
        return 0.0, 0.0, 0.0, 0.0, 0.0

    dist = math.hypot(dx_cell, dy_cell)
    d_lo = 0.024 * float(eff_cell)
    d_hi = 0.036 * float(eff_cell)
    ang_lo = math.radians(2.2)
    ang_hi = math.radians(3.8)
    if dist > d_hi or abs(ang) > ang_hi:
        return 0.0, 0.0, 0.0, float(cc), 0.0

    w_cc = _smoothstep01((float(cc) - 0.925) / 0.035)
    w_sh = _smoothstep01((sharp_o - 1.2) / 1.8)
    w_dist = 1.0 if dist <= d_lo else _smoothstep01((d_hi - dist) / max(d_hi - d_lo, 1e-6))
    w_ang = 1.0 if abs(ang) <= ang_lo else _smoothstep01((ang_hi - abs(ang)) / max(ang_hi - ang_lo, 1e-6))
    w = float(w_cc * w_sh * w_dist * w_ang)
    return float(dx_cell * w), float(dy_cell * w), float(ang * w), float(cc), w


def align_repaired_crop_by_kps(
    detector: Any,
    rep_crop_u8: np.ndarray,
    kps_orig_crop: Optional[np.ndarray],
    orig_crop_u8: np.ndarray,
    refine_lk: bool = True,
) -> Tuple[float, float, float, float, float]:
    """
    在重绘裁剪图上跑 5 点关键点检测并与原裁剪图关键点对齐：
    返回 (dx_c, dy_c, log_sc, ang_rad, gate_w)。
    当重绘把脸画小/画大/歪斜时自动缩回并摆正；当重绘完全崩坏成非人脸或姿态严重偏离时 gate_w=0.0 拒贴保原片。
    """
    h, w = orig_crop_u8.shape[:2]
    if rep_crop_u8.shape[:2] != (h, w):
        rep_crop_u8 = cv2.resize(rep_crop_u8, (w, h), interpolation=cv2.INTER_AREA)

    y0, y1 = int(h * 0.22), int(h * 0.78)
    x0, x1 = int(w * 0.22), int(w * 0.78)
    center_mad = 1.0
    if y1 - y0 >= 16 and x1 - x0 >= 16:
        g0 = cv2.GaussianBlur(cv2.cvtColor(orig_crop_u8[y0:y1, x0:x1], cv2.COLOR_RGB2GRAY).astype(np.float32) / 255.0, (5, 5), 1.2)
        g1 = cv2.GaussianBlur(cv2.cvtColor(rep_crop_u8[y0:y1, x0:x1], cv2.COLOR_RGB2GRAY).astype(np.float32) / 255.0, (5, 5), 1.2)
        center_mad = float(np.mean(np.abs(g0 - g1)))

    if detector is not None and kps_orig_crop is not None:
        kps_dst = np.asarray(kps_orig_crop, dtype=np.float32)
        if kps_dst.shape == (5, 2) and np.all(np.isfinite(kps_dst)):
            dets = detector.detect(rep_crop_u8, det_thresh=0.30, min_face_px=24, enable_tiled_boost=False)
            if dets:
                tgt_c = np.mean(kps_dst, axis=0)
                # 同尺度对称检测：优先使用 orig_crop_u8 上同分辨率检测到的 5 点关键点，消除跨分辨率检测偏移
                orig_dets = detector.detect(orig_crop_u8, det_thresh=0.30, min_face_px=24, enable_tiled_boost=False)
                if orig_dets:
                    best_o = min(
                        orig_dets,
                        key=lambda d: float(
                            np.hypot(
                                0.5 * (d["bbox"][0] + d["bbox"][2]) - tgt_c[0],
                                0.5 * (d["bbox"][1] + d["bbox"][3]) - tgt_c[1],
                            )
                        ),
                    )
                    o_kps = np.asarray(best_o["kps"], dtype=np.float32)
                    o_c = np.mean(o_kps, axis=0)
                    o_eye = float(np.linalg.norm(o_kps[1] - o_kps[0]))
                    dst_eye = float(np.linalg.norm(kps_dst[1] - kps_dst[0]))
                    eye_ratio = o_eye / max(dst_eye, 4.0)
                    if (
                        float(best_o.get("score", 0.0)) >= 0.40
                        and float(np.hypot(o_c[0] - tgt_c[0], o_c[1] - tgt_c[1])) < 0.24 * float(min(h, w))
                        and 0.55 <= eye_ratio <= 1.65
                    ):
                        kps_dst = o_kps
                        tgt_c = o_c
                best = min(
                    dets,
                    key=lambda d: float(
                        np.hypot(
                            0.5 * (d["bbox"][0] + d["bbox"][2]) - tgt_c[0],
                            0.5 * (d["bbox"][1] + d["bbox"][3]) - tgt_c[1],
                        )
                    ),
                )
                kps_rep = np.asarray(best["kps"], dtype=np.float32)
                M_sim = _similarity_from_kps(kps_rep, kps_dst)
                a, b = float(M_sim[0, 0]), float(M_sim[1, 0])
                sc = math.sqrt(max(1e-8, a * a + b * b))
                ang = math.atan2(b, a)
                cx0, cy0 = 0.5 * float(w), 0.5 * float(h)
                dx_c = (a * cx0 - b * cy0 + float(M_sim[0, 2])) - cx0
                dy_c = (b * cx0 + a * cy0 + float(M_sim[1, 2])) - cy0

                kps_aligned = kps_rep @ M_sim[:, :2].T + M_sim[:, 2]
                eye_dist = max(4.0, float(np.linalg.norm(kps_dst[1] - kps_dst[0])))
                rmse = float(np.sqrt(np.mean(np.sum((kps_aligned - kps_dst) ** 2, axis=1))))
                norm_err = rmse / eye_dist

                if (
                    sc < 0.72
                    or sc > 1.42
                    or abs(math.degrees(ang)) > 22.0
                    or math.hypot(dx_c, dy_c) > 0.22 * float(min(h, w))
                    or norm_err > 0.22
                ):
                    return 0.0, 0.0, 0.0, 0.0, 0.0
                gate_w = 1.0 if norm_err <= 0.13 else max(0.0, (0.22 - norm_err) / (0.22 - 0.13))
                if refine_lk:
                    M_fine = _refine_similarity_lk_ransac(orig_crop_u8, rep_crop_u8, M_sim)
                    fa, fb = float(M_fine[0, 0]), float(M_fine[1, 0])
                    fsc = math.sqrt(max(1e-8, fa * fa + fb * fb))
                    fang = math.atan2(fb, fa)
                    fdx_c = (fa * cx0 - fb * cy0 + float(M_fine[0, 2])) - cx0
                    fdy_c = (fb * cx0 + fa * cy0 + float(M_fine[1, 2])) - cy0
                    if (
                        0.72 <= fsc <= 1.42
                        and abs(math.degrees(fang)) <= 22.0
                        and math.hypot(fdx_c, fdy_c) <= 0.22 * float(min(h, w))
                    ):
                        dx_c, dy_c, sc, ang = fdx_c, fdy_c, fsc, fang
                return float(dx_c), float(dy_c), float(math.log(max(sc, 1e-4))), float(ang), float(gate_w)

            # SCRFD 未检测到人脸：仅当低频结构几乎未偏离时（极低重绘/严重遮挡但结构一致）保留兜底对齐，否则拒贴
            if center_mad < 0.06:
                if refine_lk:
                    M_id = np.array([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]], dtype=np.float32)
                    M_lk = _refine_similarity_lk_ransac(orig_crop_u8, rep_crop_u8, M_id)
                    if not np.allclose(M_lk, M_id, atol=1e-4):
                        la, lb = float(M_lk[0, 0]), float(M_lk[1, 0])
                        lsc = math.sqrt(max(1e-8, la * la + lb * lb))
                        lang = math.atan2(lb, la)
                        lcx, lcy = 0.5 * float(w), 0.5 * float(h)
                        ldx = (la * lcx - lb * lcy + float(M_lk[0, 2])) - lcx
                        ldy = (lb * lcx + la * lcy + float(M_lk[1, 2])) - lcy
                        return float(ldx), float(ldy), float(math.log(max(lsc, 1e-4))), float(lang), 1.0
                dx_p, dy_p = estimate_crop_shift(orig_crop_u8, rep_crop_u8)
                return float(-dx_p), float(-dy_p), 0.0, 0.0, 1.0
            return 0.0, 0.0, 0.0, 0.0, 0.0

    # 无 detector 或无 kps_orig_crop：回退 phaseCorrelate 平移对齐
    dx_p, dy_p = estimate_crop_shift(orig_crop_u8, rep_crop_u8)
    return float(-dx_p), float(-dy_p), 0.0, 0.0, 1.0


def h3_align_frame_count(n_frames: int) -> int:
    """将任意帧数向上对齐到 MiniMax H3 合法的 17k + 5 时间网格（最小 5 帧）。"""
    n = max(1, int(n_frames))
    if n <= 5:
        return 5
    rem = (n - 5) % 17
    return n if rem == 0 else (n + (17 - rem))
