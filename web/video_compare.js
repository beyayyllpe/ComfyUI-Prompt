/**
 * H3 视频对比 —— 单 Canvas 合成前端扩展
 * 支持：左右/上下虚线卷帘、悬停跟随、并排同播（2屏/3屏）、闪切（按住 C）、差异热力图（1x~10x 增益）、
 *       按住 Z 局部 3x 悬浮放大镜、1x~6x 无极缩放平移、逐帧步进、帧偏移微调、A-B 区间循环、
 *       遮罩灰度流彩色叠加、参考图画中画、双击角标直接改名、原分辨率对比图 PNG 截图、全屏审片弹窗。
 */
import { app } from "../../scripts/app.js";
import { api } from "../../scripts/api.js";

const NODE_NAME = "H3VideoCompare";
const CFG_WIDGET = "角标配置";
const EXPORT_TOGGLE = "导出对比视频";
const EXPORT_SUB_WIDGETS = ["导出样式", "导出保存名称"];

// 预计算 256 级感知热力图查找表 (黑蓝 -> 青 -> 黄 -> 亮红白)
const HEAT_LUT = (() => {
  const lut = new Uint8Array(256 * 3);
  const stops = [
    [0, 10, 12, 24],
    [48, 28, 72, 175],
    [110, 18, 195, 215],
    [175, 245, 215, 40],
    [230, 245, 55, 25],
    [255, 255, 245, 245],
  ];
  for (let i = 0; i < 256; i++) {
    let s0 = stops[0], s1 = stops[stops.length - 1];
    for (let k = 0; k < stops.length - 1; k++) {
      if (i >= stops[k][0] && i <= stops[k + 1][0]) {
        s0 = stops[k];
        s1 = stops[k + 1];
        break;
      }
    }
    const t = s1[0] === s0[0] ? 0 : (i - s0[0]) / (s1[0] - s0[0]);
    lut[i * 3] = Math.round(s0[1] + (s1[1] - s0[1]) * t);
    lut[i * 3 + 1] = Math.round(s0[2] + (s1[2] - s0[2]) * t);
    lut[i * 3 + 2] = Math.round(s0[3] + (s1[3] - s0[3]) * t);
  }
  return lut;
})();

const CSS = `
.lg-node-widget:has(.vc-host){flex:1 1 0px;min-height:0;overflow:hidden}
.lg-node-widget:has(.vc-host)>div,.lg-node-widget:has(.vc-host)>div>div{height:100%;min-height:0;align-self:stretch}
.vc-host{height:100%;min-height:360px;display:flex;flex-direction:column;overflow:hidden}
.vc-card{display:flex;flex-direction:column;flex:1 1 0px;min-height:0;height:100%;background:#15161a;border:1px solid #32353f;border-radius:8px;color:#e4e6ec;font:12px/1.35 system-ui,-apple-system,sans-serif;user-select:none;overflow:hidden}
.vc-card *{box-sizing:border-box}
.vc-top,.vc-bot{display:flex;flex-wrap:wrap;align-items:center;gap:4px;padding:5px 7px;background:#1d1f25}
.vc-top{border-bottom:1px solid #2d3039}
.vc-bot{border-top:1px solid #2d3039}
.vc-infobar{display:flex;align-items:center;justify-content:space-between;gap:8px;padding:3px 10px;min-height:24px;background:#12141a;border-bottom:1px solid #252832;font-size:11.5px;color:#cfd4e0}
.vc-infobar:empty{display:none}
.vc-info-item{display:inline-flex;align-items:center;gap:6px;min-width:0;cursor:text;padding:1px 5px;border-radius:4px;transition:background .15s}
.vc-info-item:hover{background:rgba(255,255,255,.06)}
.vc-info-item.dim{opacity:.42}
.vc-info-item.active{background:rgba(255,214,88,.12);color:#fff}
.vc-info-dot{width:7px;height:7px;border-radius:50%;flex:0 0 auto}
.vc-info-name{font-weight:600;color:#eef1f7;white-space:nowrap;overflow:hidden;text-overflow:ellipsis}
.vc-info-meta{color:#868e9f;font-size:11px;font-variant-numeric:tabular-nums;white-space:nowrap}
.vc-info-edit{background:#181b24;color:#fff;border:1px solid #ffd454;border-radius:4px;padding:1px 6px;font-size:11.5px;outline:none;width:110px}
.vc-card button,.vc-card select{background:#2a2d36;color:#dcdfe8;border:1px solid #414554;border-radius:5px;padding:2px 7px;font-size:11.5px;cursor:pointer;height:24px;display:inline-flex;align-items:center;gap:3px}
.vc-card button:hover,.vc-card select:hover{background:#353945;color:#fff}
.vc-card button.on{background:#2f6848;border-color:#4cb078;color:#fff;font-weight:600}
.vc-card button.warn{background:#5a441c;border-color:#d8a438;color:#ffe6a6}
.vc-card .vc-sep{width:1px;height:16px;background:#363a46;margin:0 2px}
.vc-card .vc-sp{flex:1 1 auto}
.vc-stage{position:relative;flex:1 1 0px;min-height:220px;background:#0c0d10;overflow:hidden}
.vc-stage canvas{display:block;width:100%;height:100%}
.vc-empty{position:absolute;inset:0;display:flex;flex-direction:column;align-items:center;justify-content:center;color:#787e8f;font-size:12.5px;gap:6px;pointer-events:none;text-align:center;padding:16px}
.vc-edit{position:absolute;z-index:10;background:#14161c;color:#fff;border:1.5px solid #ffd454;border-radius:6px;padding:3px 8px;font-size:12px;outline:none;box-shadow:0 4px 14px rgba(0,0,0,.65);min-width:96px}
.vc-scrub{display:flex;align-items:center;gap:6px;padding:4px 8px;background:#181a20;border-top:1px solid #282b33}
.vc-track{position:relative;flex:1;height:16px;display:flex;align-items:center;cursor:pointer}
.vc-rail{width:100%;height:5px;background:#2e323d;border-radius:3px;position:relative;overflow:hidden}
.vc-ab{position:absolute;top:0;bottom:0;background:rgba(82,196,128,.45);pointer-events:none}
.vc-prog{position:absolute;left:0;top:0;bottom:0;background:#4fa36a;pointer-events:none}
.vc-thumb{position:absolute;top:50%;width:11px;height:11px;border-radius:50%;background:#fff;border:2px solid #4fa36a;transform:translate(-50%,-50%);pointer-events:none;box-shadow:0 1px 4px rgba(0,0,0,.6)}
.vc-time{font-variant-numeric:tabular-nums;color:#a8afbf;font-size:11.5px;white-space:nowrap}
.vc-gain{display:inline-flex;align-items:center;gap:4px;font-size:11px;color:#ffb870}
.vc-gain input[type=range]{width:68px;accent-color:#ff8a3d;cursor:pointer}
.vc-fs-modal{position:fixed;inset:0;z-index:100050;background:rgba(8,9,12,.94);display:flex;flex-direction:column;padding:10px}
.vc-fs-modal .vc-card{border-color:#454a59;box-shadow:0 16px 48px rgba(0,0,0,.8)}
.vc-toast{position:absolute;bottom:10px;left:50%;transform:translateX(-50%);background:rgba(16,18,24,.88);border:1px solid #4a5060;color:#eef;padding:4px 12px;border-radius:14px;font-size:11.5px;pointer-events:none;z-index:8;transition:opacity .2s}
`;

let cssInjected = false;
function ensureCss() {
  if (cssInjected) return;
  cssInjected = true;
  const s = document.createElement("style");
  s.textContent = CSS;
  document.head.appendChild(s);
}

function buildViewUrl(item, ts) {
  const p = new URLSearchParams({
    filename: item.filename,
    type: item.type || "temp",
  });
  if (item.subfolder) p.set("subfolder", item.subfolder);
  if (ts) p.set("t", String(ts));
  return api.apiURL(`/view?${p.toString()}`);
}

function showWidget(w, visible) {
  if (!w) return;
  if (visible) {
    w.hidden = false;
    if (w.__vcOrigCompute !== undefined) {
      if (w.__vcOrigCompute) w.computeSize = w.__vcOrigCompute;
      else delete w.computeSize;
      w.__vcOrigCompute = undefined;
    }
    if (w.element) w.element.style.display = "";
    if (w.inputEl) w.inputEl.style.display = "";
  } else {
    w.hidden = true;
    if (w.__vcOrigCompute === undefined) {
      w.__vcOrigCompute = Object.prototype.hasOwnProperty.call(w, "computeSize") ? w.computeSize : null;
    }
    w.computeSize = () => [0, -4];
    if (w.element) w.element.style.display = "none";
    if (w.inputEl) w.inputEl.style.display = "none";
  }
}

function isTypingTarget(el) {
  if (!el) return false;
  const tag = el.tagName;
  if (tag === "TEXTAREA" || tag === "SELECT" || el.isContentEditable) return true;
  if (tag === "INPUT") {
    const tp = (el.type || "").toLowerCase();
    return !["range", "checkbox", "radio", "button"].includes(tp);
  }
  return false;
}

function el(tag, attrs = {}, children = []) {
  const node = document.createElement(tag);
  for (const [k, v] of Object.entries(attrs)) {
    if (k === "class") node.className = v;
    else if (k === "text") node.textContent = v;
    else if (k.startsWith("on") && typeof v === "function") node.addEventListener(k.slice(2), v);
    else if (v !== undefined && v !== null && v !== false) node.setAttribute(k, v === true ? "" : String(v));
  }
  for (const c of children) {
    if (c != null) node.appendChild(typeof c === "string" ? document.createTextNode(c) : c);
  }
  return node;
}

function fmtSec(sec) {
  if (!Number.isFinite(sec) || sec < 0) sec = 0;
  const m = Math.floor(sec / 60);
  const s = (sec - m * 60).toFixed(2).padStart(5, "0");
  return `${m}:${s}`;
}

function createVideoComparer(node) {
  ensureCss();

  // 隐藏底层媒体解码器（不挂载可见 DOM，统一由单一 Canvas 合成）
  const makeHiddenVideo = () => {
    const v = document.createElement("video");
    v.playsInline = true;
    v.preload = "auto";
    v.muted = true;
    v.loop = false;
    v.crossOrigin = "anonymous";
    return v;
  };

  const vids = {
    a: makeHiddenVideo(),
    b: makeHiddenVideo(),
    c: makeHiddenVideo(),
    mask: makeHiddenVideo(),
  };
  const lastFrameCache = new WeakMap();
  const clearFrameCaches = () => {
    for (const v of Object.values(vids)) {
      const c = lastFrameCache.get(v);
      if (c) c.ready = false;
    }
  };
  const getDrawableFrame = (vid) => {
    if (!vid) return null;
    let c = lastFrameCache.get(vid);
    if (vid.readyState >= 2 && vid.videoWidth > 0 && vid.videoHeight > 0) {
      if (!c) {
        const cvs = document.createElement("canvas");
        c = { canvas: cvs, ctx: cvs.getContext("2d"), ready: false };
        lastFrameCache.set(vid, c);
      }
      if (c.canvas.width !== vid.videoWidth || c.canvas.height !== vid.videoHeight) {
        c.canvas.width = vid.videoWidth;
        c.canvas.height = vid.videoHeight;
      }
      c.ctx.drawImage(vid, 0, 0);
      c.ready = true;
      return vid;
    }
    if (c && c.ready) return c.canvas;
    return null;
  };
  const refImg = new Image();
  refImg.crossOrigin = "anonymous";

  // 离屏工作画布（用于热力图与遮罩像素运算）
  const workCanvasA = document.createElement("canvas");
  const workCanvasB = document.createElement("canvas");
  const workCanvasOut = document.createElement("canvas");
  const workCtxA = workCanvasA.getContext("2d", { willReadFrequently: true });
  const workCtxB = workCanvasB.getContext("2d", { willReadFrequently: true });
  const workCtxOut = workCanvasOut.getContext("2d");

  const st = {
    loaded: false,
    tracks: [], // [{id, width, height, fps, frames, duration, has_audio, url}]
    trackMap: {},
    hasMask: false,
    hasRef: false,
    fps: 24,
    totalFrames: 0,
    duration: 0,

    mode: "wipe_h", // wipe_h | wipe_v | side | side3 | flash | diff
    leftId: "a",
    rightId: "b",
    splitPos: 0.5,
    hoverFollow: false,
    wheelLock: false,
    flashShowLeft: false, // 闪切模式或按住 C 键时置 true
    holdC: false,
    holdZ: false,

    heatGain: 3.0,
    showMask: false,
    showRef: true,
    pipRect: { x: 0.76, y: 0.66, scale: 0.2 }, // 归一化位置与宽度占比

    zoom: 1.0,
    panX: 0.0, // 归一化偏移
    panY: 0.0,

    playing: false,
    rate: 1.0,
    frameOffset: 0, // 右路相对左路帧偏移 (-20 ~ +20)
    loopA: null,
    loopB: null,
    audioSource: "mute", // mute | b | a

    labels: { a: "原视频", b: "处理后", c: "第三路" },
    ptr: { x: 0, y: 0, inside: false },
    badgeHits: [], // [{id, x, y, w, h}]
    fullscreen: false,
    destroyed: false,
  };

  // 读取并同步隐藏的「角标配置」控件
  const readCfgWidget = () => {
    const w = node.widgets?.find((x) => x.name === CFG_WIDGET);
    if (!w || typeof w.value !== "string") return;
    try {
      const obj = JSON.parse(w.value || "{}");
      if (obj && typeof obj === "object") {
        if (obj.a) st.labels.a = String(obj.a);
        if (obj.b) st.labels.b = String(obj.b);
        if (obj.c) st.labels.c = String(obj.c);
        if (typeof obj.split === "number") st.splitPos = Math.max(0.02, Math.min(0.98, obj.split));
      }
    } catch (_) {}
  };

  const writeCfgWidget = () => {
    const w = node.widgets?.find((x) => x.name === CFG_WIDGET);
    if (!w) return;
    const next = JSON.stringify({
      a: st.labels.a,
      b: st.labels.b,
      c: st.labels.c,
      split: Math.round(st.splitPos * 1000) / 1000,
    });
    if (w.value !== next) {
      w.value = next;
      w.callback?.(next);
      app.graph?.setDirtyCanvas?.(true, true);
    }
  };
  readCfgWidget();

  // ─── 构建界面 DOM ──────────────────────────────────────────────────────────
  const host = el("div", { class: "vc-host" });
  const card = el("div", { class: "vc-card" });

  // 顶部模式与工具栏
  const modeBtns = {};
  const mkModeBtn = (key, label, tip) => {
    const b = el("button", {
      text: label,
      title: tip,
      onclick: () => {
        st.mode = key;
        refreshToolbar();
        requestDraw();
      },
    });
    modeBtns[key] = b;
    return b;
  };

  const btnWipeH = mkModeBtn("wipe_h", "左右卷帘", "拖动竖向虚线左右对比");
  const btnWipeV = mkModeBtn("wipe_v", "上下卷帘", "拖动横向虚线上下对比");
  const btnSide = mkModeBtn("side", "并排", "左右双屏同步同播（支持同步放大平移）");
  const btnSide3 = mkModeBtn("side3", "三屏", "A / B / C 三路同屏并排对比");
  btnSide3.style.display = "none";
  const btnFlash = mkModeBtn("flash", "闪切", "在画面按住鼠标（或任意模式下按住 C 键）切回旧视频");
  const btnDiff = mkModeBtn("diff", "热力图", "高亮显示像素变化区域，揪出背景误改与闪烁");

  const selLeft = el("select", {
    title: "左路 / 旧画面源",
    style: "display:none",
    onchange: () => {
      st.leftId = selLeft.value;
      syncSlavesToMaster(true);
      updateInfoBar();
      requestDraw();
    },
  });
  const selRight = el("select", {
    title: "右路 / 新画面源",
    style: "display:none",
    onchange: () => {
      st.rightId = selRight.value;
      syncSlavesToMaster(true);
      updateInfoBar();
      requestDraw();
    },
  });

  const gainInp = el("input", {
    type: "range",
    min: "1",
    max: "10",
    step: "0.5",
    value: "3",
    title: "热力图敏感度增益（1x ~ 10x）",
    oninput: () => {
      st.heatGain = Number(gainInp.value) || 3;
      gainText.textContent = `${st.heatGain}×`;
      requestDraw();
    },
  });
  const gainText = el("span", { text: "3×" });
  const gainBox = el("span", { class: "vc-gain", style: "display:none" }, ["增益", gainInp, gainText]);

  const btnHover = el("button", {
    text: "🖱 跟随",
    title: "开启后无需按住鼠标，光标移到哪虚线跟到哪",
    onclick: () => {
      st.hoverFollow = !st.hoverFollow;
      refreshToolbar();
    },
  });

  const btnWheelLock = el("button", {
    text: "🔍 滚轮缩放",
    title: "画布内默认按住 Ctrl+滚轮缩放视频（不抢 ComfyUI 画布滚轮）；点亮此开关可直接用滚轮缩放视频",
    onclick: () => {
      st.wheelLock = !st.wheelLock;
      refreshToolbar();
    },
  });

  const btnZoomReset = el("button", {
    text: "100%",
    title: "点击复位 1:1 视图（按住 Z 键可随时呼出 3x 局部悬浮放大镜）",
    onclick: () => {
      st.zoom = 1.0;
      st.panX = 0;
      st.panY = 0;
      refreshToolbar();
      requestDraw();
    },
  });

  const btnMask = el("button", {
    text: "🎭 遮罩",
    title: "叠加显示遮罩区域与边缘",
    style: "display:none",
    onclick: () => {
      st.showMask = !st.showMask;
      refreshToolbar();
      requestDraw();
    },
  });

  const btnRef = el("button", {
    text: "🖼 参考图",
    title: "开关角落参考图画中画（可直接在画面上拖拽位置，右键画中画切换大小）",
    style: "display:none",
    onclick: () => {
      st.showRef = !st.showRef;
      refreshToolbar();
      requestDraw();
    },
  });

  const btnSnap = el("button", {
    text: "📷 截图",
    title: "按原始高清分辨率导出当前帧对比 PNG（含虚线、角标、热力图或遮罩）",
    onclick: () => exportSnapshotPng(),
  });

  const btnFs = el("button", {
    text: "⛶ 全屏",
    title: "弹出全屏高清审片窗（双击画面空白处也可进入，按 Esc 退出）",
    onclick: () => toggleFullscreen(),
  });

  const topBar = el("div", { class: "vc-top" }, [
    btnWipeH,
    btnWipeV,
    btnSide,
    btnSide3,
    btnFlash,
    btnDiff,
    gainBox,
    selLeft,
    selRight,
    el("span", { class: "vc-sep" }),
    btnHover,
    btnWheelLock,
    btnZoomReset,
    btnMask,
    btnRef,
    el("span", { class: "vc-sp" }),
    btnSnap,
    btnFs,
  ]);

  // 顶部外置信息条（不遮挡视频画面，双击即可直接改名）
  const infoBar = el("div", { class: "vc-infobar" });
  const trackColors = { a: "#5ea8ff", b: "#58d68d", c: "#f5b041" };

  function updateInfoBar() {
    infoBar.textContent = "";
    if (!st.loaded || !st.tracks.length) return;
    const hasR = !!rightVid();
    const isFlash = st.holdC || st.flashShowLeft || st.mode === "flash";
    const showOld = st.holdC || st.flashShowLeft;

    let ids = [];
    if (!hasR) {
      ids = [st.leftId];
    } else if (st.mode === "side3" && st.trackMap.c) {
      ids = ["a", "b", "c"];
    } else {
      ids = [st.leftId, st.rightId];
    }

    ids.forEach((id) => {
      const tr = st.trackMap[id];
      if (!tr) return;
      const name = st.labels[id] || tr.default_label || id.toUpperCase();
      const meta = `${tr.width}×${tr.height} · ${Math.round(tr.fps * 10) / 10}fps`;
      const dot = el("span", { class: "vc-info-dot", style: `background:${trackColors[id] || "#aab"}` });
      const nameEl = el("span", { class: "vc-info-name", text: name });
      const metaEl = el("span", { class: "vc-info-meta", text: meta });

      let cls = "vc-info-item";
      if (isFlash && hasR) {
        const isActive = (showOld && id === st.leftId) || (!showOld && id === st.rightId);
        cls += isActive ? " active" : " dim";
      }

      const item = el(
        "div",
        {
          class: cls,
          title: "双击修改此路视频标签名称",
          ondblclick: (ev) => {
            ev.preventDefault();
            ev.stopPropagation();
            const inp = el("input", { class: "vc-info-edit", type: "text", value: st.labels[id] || name });
            let done = false;
            const commit = (save) => {
              if (done) return;
              done = true;
              if (save) {
                const v = inp.value.trim();
                if (v) {
                  st.labels[id] = v;
                  rebuildTrackSelectors();
                  applyAudioState();
                  writeCfgWidget();
                }
              }
              updateInfoBar();
            };
            inp.addEventListener("keydown", (ke) => {
              ke.stopPropagation();
              if (ke.key === "Enter") commit(true);
              else if (ke.key === "Escape") commit(false);
            });
            inp.addEventListener("blur", () => commit(true));
            nameEl.replaceWith(inp);
            inp.focus();
            inp.select();
          },
        },
        [dot, nameEl, metaEl]
      );
      infoBar.appendChild(item);
    });
  }

  // 画布舞台
  const canvas = el("canvas");
  const ctx = canvas.getContext("2d");
  const emptyTitle = el("div", { text: "🎬 等待运行「H3 视频对比」节点…" });
  const emptyOverlay = el("div", { class: "vc-empty" }, [
    emptyTitle,
    el("div", {
      style: "font-size:11.5px;color:#5f6575",
      text: "快捷键：空格 播放/暂停 · ←/→ 逐帧 · 按住 Z 局部3x放大镜 · 按住 C 闪切看原片 · 双击角标改名",
    }),
  ]);
  const toastEl = el("div", { class: "vc-toast", style: "opacity:0" });
  let toastTimer = 0;
  const flashToast = (msg) => {
    toastEl.textContent = msg;
    toastEl.style.opacity = "1";
    clearTimeout(toastTimer);
    toastTimer = setTimeout(() => {
      toastEl.style.opacity = "0";
    }, 1800);
  };

  const stage = el("div", { class: "vc-stage" }, [canvas, emptyOverlay, toastEl]);

  // 进度条
  const abBar = el("div", { class: "vc-ab", style: "display:none" });
  const progBar = el("div", { class: "vc-prog", style: "width:0%" });
  const scrubThumb = el("div", { class: "vc-thumb", style: "left:0%" });
  const rail = el("div", { class: "vc-rail" }, [abBar, progBar]);
  const scrubTrack = el("div", { class: "vc-track" }, [rail, scrubThumb]);
  const timeLabel = el("span", { class: "vc-time", text: "0 / 0 帧 · 0:00.00" });
  const scrubRow = el("div", { class: "vc-scrub" }, [scrubTrack, timeLabel]);

  // 底部播控栏
  const btnPlay = el("button", {
    text: "▶ 播放",
    title: "播放 / 暂停（空格键）",
    onclick: () => togglePlay(),
  });
  const btnPrev = el("button", {
    text: "◀",
    title: "上一帧（← 键，Shift+← 退 5 帧）",
    onclick: (e) => stepFrames(e.shiftKey ? -5 : -1),
  });
  const btnNext = el("button", {
    text: "▶|",
    title: "下一帧（→ 键，Shift+→ 进 5 帧）",
    onclick: (e) => stepFrames(e.shiftKey ? 5 : 1),
  });

  const selRate = el("select", {
    title: "倍速播放",
    onchange: () => {
      st.rate = Number(selRate.value) || 1.0;
      for (const v of Object.values(vids)) v.playbackRate = st.rate;
    },
  }, [
    el("option", { value: "0.25", text: "0.25×" }),
    el("option", { value: "0.5", text: "0.5×" }),
    el("option", { value: "1", text: "1.0×", selected: "selected" }),
    el("option", { value: "2", text: "2.0×" }),
  ]);

  const btnPeek = el("button", {
    text: "⚡ 按住看旧片",
    title: "按住不放临时切换为纯旧视频（快捷键：按住 C）",
  });
  btnPeek.addEventListener("pointerdown", (e) => {
    e.preventDefault();
    st.flashShowLeft = true;
    updateInfoBar();
    requestDraw();
  });
  const releasePeek = () => {
    if (st.flashShowLeft && !st.holdC) {
      st.flashShowLeft = false;
      updateInfoBar();
      requestDraw();
    }
  };
  btnPeek.addEventListener("pointerup", releasePeek);
  btnPeek.addEventListener("pointerleave", releasePeek);
  btnPeek.addEventListener("pointercancel", releasePeek);

  // 帧偏移微调
  const btnOffMinus = el("button", {
    text: "-1帧",
    title: "新视频往回偏移 1 帧（补偿处理后错位）",
    onclick: () => setFrameOffset(st.frameOffset - 1),
  });
  const btnOffReset = el("button", {
    text: "偏移:0",
    title: "点击归零帧偏移",
    onclick: () => setFrameOffset(0),
  });
  const btnOffPlus = el("button", {
    text: "+1帧",
    title: "新视频往后偏移 1 帧（补偿处理后错位）",
    onclick: () => setFrameOffset(st.frameOffset + 1),
  });

  // A-B 区间循环
  const btnLoopA = el("button", {
    text: "[A",
    title: "将当前位置设为区间循环起点 A",
    onclick: () => {
      const m = masterVid();
      if (!m || !st.loaded) return;
      st.loopA = m.currentTime;
      if (st.loopB !== null && st.loopB <= st.loopA) st.loopB = null;
      updateAbBar();
      refreshToolbar();
    },
  });
  const btnLoopB = el("button", {
    text: "B]",
    title: "将当前位置设为区间循环终点 B",
    onclick: () => {
      const m = masterVid();
      if (!m || !st.loaded) return;
      st.loopB = m.currentTime;
      if (st.loopA === null || st.loopA >= st.loopB) st.loopA = Math.max(0, st.loopB - 0.5);
      updateAbBar();
      refreshToolbar();
    },
  });
  const btnLoopClr = el("button", {
    text: "×区间",
    title: "清除 A-B 区间循环",
    style: "display:none",
    onclick: () => {
      st.loopA = null;
      st.loopB = null;
      updateAbBar();
      refreshToolbar();
    },
  });

  const btnAudio = el("button", {
    text: "🔇 静音",
    title: "切换静音 / 新视频音轨 / 旧视频音轨",
    onclick: () => cycleAudio(),
  });

  const botBar = el("div", { class: "vc-bot" }, [
    btnPlay,
    btnPrev,
    btnNext,
    selRate,
    btnPeek,
    el("span", { class: "vc-sep" }),
    btnOffMinus,
    btnOffReset,
    btnOffPlus,
    el("span", { class: "vc-sep" }),
    btnLoopA,
    btnLoopB,
    btnLoopClr,
    el("span", { class: "vc-sp" }),
    btnAudio,
  ]);

  card.append(topBar, infoBar, stage, scrubRow, botBar);
  host.appendChild(card);

  // ─── 辅助状态与音视频同步控制 ──────────────────────────────────────────────
  const masterVid = () => vids[st.leftId] || vids.a;
  const rightVid = () => (st.rightId && st.rightId !== st.leftId && st.trackMap[st.rightId] ? vids[st.rightId] : null);

  function applyAudioState() {
    for (const [id, v] of Object.entries(vids)) {
      v.muted = !(st.audioSource === id && st.trackMap[id]?.has_audio);
    }
    if (st.audioSource === "mute") {
      btnAudio.textContent = "🔇 静音";
      btnAudio.classList.remove("on");
    } else {
      const lbl = st.labels[st.audioSource] || st.audioSource.toUpperCase();
      btnAudio.textContent = `🔊 ${lbl}`;
      btnAudio.classList.add("on");
    }
  }

  function cycleAudio() {
    const avail = st.tracks.filter((t) => t.has_audio).map((t) => t.id);
    if (!avail.length) {
      flashToast("当前输入视频不含音轨");
      return;
    }
    const order = ["mute", ...avail];
    const idx = order.indexOf(st.audioSource);
    st.audioSource = order[(idx + 1) % order.length];
    applyAudioState();
  }

  function setFrameOffset(val) {
    st.frameOffset = Math.max(-30, Math.min(30, Math.round(val)));
    btnOffReset.textContent = `偏移:${st.frameOffset > 0 ? "+" : ""}${st.frameOffset}`;
    btnOffReset.classList.toggle("warn", st.frameOffset !== 0);
    syncSlavesToMaster(true);
    requestDraw();
  }

  function targetTimeFor(id, masterTime) {
    const v = vids[id];
    if (!v || !Number.isFinite(v.duration) || v.duration <= 0) return masterTime;
    const off = id === st.rightId ? st.frameOffset / st.fps : 0;
    return Math.max(0, Math.min(v.duration - 0.001, masterTime + off));
  }

  const lastHardSeekAt = {};

  function syncSlavesToMaster(force = false) {
    const m = masterVid();
    if (!m || !st.loaded) return;
    const mt = m.currentTime || 0;
    const now = performance.now();

    for (const id of ["a", "b", "c", "mask"]) {
      const v = vids[id];
      if (!v || v === m || !v.src) continue;
      if (id !== "mask" && !st.trackMap[id]) continue;
      if (id === "mask" && !st.hasMask) continue;
      const want = targetTimeFor(id, mt);
      const drift = (v.currentTime || 0) - want;

      if (force) {
        if (Math.abs(v.playbackRate - st.rate) > 0.001) v.playbackRate = st.rate;
        if (Math.abs(drift) > 0.001 && !v.seeking) {
          try {
            v.currentTime = want;
          } catch (_) {}
        }
        continue;
      }

      // 播放中优先通过微调倍速平滑追帧，避免频繁硬 seek 导致 readyState 跌落引发黑闪
      const absDrift = Math.abs(drift);
      if (absDrift > 0.30) {
        if (!v.seeking && now - (lastHardSeekAt[id] || 0) > 400) {
          lastHardSeekAt[id] = now;
          try {
            v.currentTime = want;
          } catch (_) {}
        }
      } else if (absDrift > 0.04) {
        const nudge = st.rate * (drift > 0 ? 0.93 : 1.07);
        if (Math.abs(v.playbackRate - nudge) > 0.005) v.playbackRate = nudge;
      } else if (Math.abs(v.playbackRate - st.rate) > 0.001) {
        v.playbackRate = st.rate;
      }
    }
  }

  async function togglePlay() {
    if (!st.loaded) return;
    const m = masterVid();
    if (st.playing) {
      pauseAll();
    } else {
      st.playing = true;
      refreshToolbar();
      syncSlavesToMaster(true);
      const activeIds = st.tracks.map((t) => t.id);
      if (st.hasMask) activeIds.push("mask");
      for (const id of activeIds) {
        const v = vids[id];
        if (v && v.src) {
          v.playbackRate = st.rate;
          v.play().catch(() => {});
        }
      }
      startLoop();
    }
  }

  function pauseAll() {
    st.playing = false;
    for (const v of Object.values(vids)) {
      try {
        v.pause();
      } catch (_) {}
    }
    refreshToolbar();
    syncSlavesToMaster(true);
    requestDraw();
  }

  function seekToFrame(frameIdx) {
    if (!st.loaded) return;
    pauseAll();
    const maxF = Math.max(0, st.totalFrames - 1);
    const f = Math.max(0, Math.min(maxF, Math.round(frameIdx)));
    const t = (f + 0.35) / st.fps;
    const m = masterVid();
    try {
      const clamped = Number.isFinite(m.duration) && m.duration > 0 ? Math.min(Math.max(0, m.duration - 0.001), t) : t;
      m.currentTime = clamped;
    } catch (_) {}
    syncSlavesToMaster(true);
    updateScrubberUI();
    requestDraw();
  }

  function stepFrames(delta) {
    if (!st.loaded) return;
    const m = masterVid();
    const curF = Math.max(0, Math.floor((m.currentTime || 0) * st.fps + 1e-3));
    seekToFrame(curF + delta);
  }

  function updateAbBar() {
    if (st.loopA === null && st.loopB === null) {
      abBar.style.display = "none";
      return;
    }
    const dur = st.duration || 1;
    const a = st.loopA ?? 0;
    const b = st.loopB ?? dur;
    abBar.style.display = "";
    abBar.style.left = `${Math.max(0, Math.min(100, (a / dur) * 100))}%`;
    abBar.style.width = `${Math.max(0.5, Math.min(100, ((b - a) / dur) * 100))}%`;
  }

  function updateScrubberUI() {
    const m = masterVid();
    if (!m || !st.loaded) return;
    const t = m.currentTime || 0;
    const dur = Math.max(0.01, st.duration || m.duration || 1);
    const pct = Math.max(0, Math.min(100, (t / dur) * 100));
    progBar.style.width = `${pct}%`;
    scrubThumb.style.left = `${pct}%`;
    const curF = Math.min(st.totalFrames, Math.max(0, Math.floor(t * st.fps + 1e-3)) + 1);
    timeLabel.textContent = `${curF} / ${st.totalFrames} 帧 · ${fmtSec(t)}`;
  }

  function refreshToolbar() {
    for (const [k, b] of Object.entries(modeBtns)) {
      b.classList.toggle("on", st.mode === k);
    }
    gainBox.style.display = st.mode === "diff" ? "inline-flex" : "none";
    btnHover.style.display = st.mode === "wipe_h" || st.mode === "wipe_v" ? "" : "none";
    btnHover.classList.toggle("on", st.hoverFollow);
    btnWheelLock.style.display = st.fullscreen ? "none" : "";
    btnWheelLock.classList.toggle("on", st.wheelLock);
    btnZoomReset.textContent = `${Math.round(st.zoom * 100)}%`;
    btnZoomReset.classList.toggle("on", Math.abs(st.zoom - 1) > 0.01);
    btnMask.style.display = st.hasMask ? "" : "none";
    btnMask.classList.toggle("on", st.showMask);
    btnRef.style.display = st.hasRef ? "" : "none";
    btnRef.classList.toggle("on", st.showRef);
    btnPlay.textContent = st.playing ? "⏸ 暂停" : "▶ 播放";
    btnLoopA.classList.toggle("on", st.loopA !== null);
    btnLoopB.classList.toggle("on", st.loopB !== null);
    btnLoopClr.style.display = st.loopA !== null || st.loopB !== null ? "" : "none";
    btnFs.textContent = st.fullscreen ? "✕ 退出全屏" : "⛶ 全屏";
    updateInfoBar();
  }

  // ─── 单一 Canvas 合成绘制管线（预览与高清截图共用）────────────────────────
  let rafId = 0;
  let drawQueued = false;

  function requestDraw() {
    if (drawQueued || st.destroyed) return;
    drawQueued = true;
    requestAnimationFrame(() => {
      drawQueued = false;
      if (!st.destroyed) drawDisplay();
    });
  }

  function startLoop() {
    cancelAnimationFrame(rafId);
    const tick = () => {
      if (st.destroyed || !st.playing) return;
      const m = masterVid();
      if (m && !m.seeking) {
        const dur = st.duration || m.duration || 0;
        if (st.loopB !== null && m.currentTime >= st.loopB) {
          m.currentTime = st.loopA ?? 0;
          syncSlavesToMaster(true);
        } else if (dur > 0 && (m.ended || m.currentTime >= dur - 0.01)) {
          m.currentTime = st.loopA ?? 0;
          syncSlavesToMaster(true);
          if (m.paused) {
            for (const id of st.tracks.map((t) => t.id)) vids[id]?.play().catch(() => {});
            if (st.hasMask) vids.mask.play().catch(() => {});
          }
        } else {
          syncSlavesToMaster(false);
        }
      }
      updateScrubberUI();
      drawDisplay();
      rafId = requestAnimationFrame(tick);
    };
    rafId = requestAnimationFrame(tick);
  }

  // 绑定视频帧解码回调，保证拖动进度条后立刻刷新画面；缓存过期 404 时优雅回退提示层
  for (const [id, v] of Object.entries(vids)) {
    v.addEventListener("seeked", () => {
      updateScrubberUI();
      requestDraw();
    });
    v.addEventListener("loadeddata", () => {
      updateScrubberUI();
      requestDraw();
    });
    v.addEventListener("error", () => {
      if (!v.getAttribute("src") || id === "mask") return;
      if (v === masterVid() && st.loaded) {
        st.loaded = false;
        pauseAll();
        emptyTitle.textContent = "⚠️ 预览缓存已过期（可能已重启 ComfyUI），请重新运行节点";
        emptyOverlay.style.display = "";
        requestDraw();
      }
    });
  }

  function getBaseAspectSize() {
    const tL = st.trackMap[st.leftId] || st.tracks[0];
    const tR = st.trackMap[st.rightId];
    if (!tL) return { w: 1280, h: 720 };
    if (!tR) return { w: tL.width, h: tL.height };
    return tR.width * tR.height >= tL.width * tL.height
      ? { w: tR.width, h: tR.height }
      : { w: tL.width, h: tL.height };
  }

  function fitRect(boxX, boxY, boxW, boxH, contentW, contentH) {
    const scale = Math.min(boxW / contentW, boxH / contentH);
    const w = contentW * scale;
    const h = contentH * scale;
    return { x: boxX + (boxW - w) / 2, y: boxY + (boxH - h) / 2, w, h };
  }

  /** 将单个 <video> 按当前 zoom / pan 等比绘制到目标视口区域内（带尾帧缓存防黑闪） */
  function drawVideoInViewport(targetCtx, vid, vpRect) {
    const src = getDrawableFrame(vid);
    if (!src) return;
    const sw = src.videoWidth || src.width;
    const sh = src.videoHeight || src.height;
    if (!sw || !sh) return;
    const z = st.zoom;
    const dw = vpRect.w * z;
    const dh = vpRect.h * z;
    const maxShiftX = Math.max(0, (dw - vpRect.w) / 2);
    const maxShiftY = Math.max(0, (dh - vpRect.h) / 2);
    st.panX = maxShiftX > 0 ? Math.max(-1, Math.min(1, st.panX)) : 0;
    st.panY = maxShiftY > 0 ? Math.max(-1, Math.min(1, st.panY)) : 0;

    const cx = vpRect.x + vpRect.w / 2 + st.panX * maxShiftX;
    const cy = vpRect.y + vpRect.h / 2 + st.panY * maxShiftY;
    const fitted = fitRect(cx - dw / 2, cy - dh / 2, dw, dh, sw, sh);
    targetCtx.drawImage(src, fitted.x, fitted.y, fitted.w, fitted.h);
  }

  function drawHeatmap(targetCtx, vL, vR, vpRect) {
    if (!getDrawableFrame(vL) || !getDrawableFrame(vR)) return;
    const maxDim = st.playing ? 540 : 960;
    const ratio = vpRect.w / Math.max(1, vpRect.h);
    const cw = Math.max(16, Math.round(ratio >= 1 ? maxDim : maxDim * ratio));
    const ch = Math.max(16, Math.round(ratio >= 1 ? maxDim / ratio : maxDim));
    if (workCanvasA.width !== cw || workCanvasA.height !== ch) {
      workCanvasA.width = workCanvasB.width = workCanvasOut.width = cw;
      workCanvasA.height = workCanvasB.height = workCanvasOut.height = ch;
    }
    const localRect = { x: 0, y: 0, w: cw, h: ch };
    workCtxA.clearRect(0, 0, cw, ch);
    workCtxB.clearRect(0, 0, cw, ch);
    drawVideoInViewport(workCtxA, vL, localRect);
    drawVideoInViewport(workCtxB, vR, localRect);

    const dA = workCtxA.getImageData(0, 0, cw, ch).data;
    const dB = workCtxB.getImageData(0, 0, cw, ch).data;
    const outImg = workCtxOut.createImageData(cw, ch);
    const dst = outImg.data;
    const gain = st.heatGain;

    for (let i = 0, len = dA.length; i < len; i += 4) {
      const diff = ((Math.abs(dA[i] - dB[i]) + Math.abs(dA[i + 1] - dB[i + 1]) + Math.abs(dA[i + 2] - dB[i + 2])) / 3) * gain;
      const idx = (diff >= 255 ? 255 : diff | 0) * 3;
      const baseLuma = (dB[i] * 0.299 + dB[i + 1] * 0.587 + dB[i + 2] * 0.114) * 0.22;
      dst[i] = Math.min(255, baseLuma + HEAT_LUT[idx] * 0.88);
      dst[i + 1] = Math.min(255, baseLuma + HEAT_LUT[idx + 1] * 0.88);
      dst[i + 2] = Math.min(255, baseLuma + HEAT_LUT[idx + 2] * 0.88);
      dst[i + 3] = 255;
    }
    workCtxOut.putImageData(outImg, 0, 0);
    targetCtx.save();
    targetCtx.beginPath();
    targetCtx.rect(vpRect.x, vpRect.y, vpRect.w, vpRect.h);
    targetCtx.clip();
    targetCtx.drawImage(workCanvasOut, vpRect.x, vpRect.y, vpRect.w, vpRect.h);
    targetCtx.restore();
  }

  function drawMaskOverlay(targetCtx, vpRect) {
    const vm = vids.mask;
    if (!st.hasMask || !st.showMask || !vm || vm.readyState < 2) return;
    const cw = Math.max(16, Math.min(720, Math.round(vpRect.w)));
    const ch = Math.max(16, Math.min(720, Math.round(vpRect.h)));
    if (workCanvasA.width !== cw || workCanvasA.height !== ch) {
      workCanvasA.width = workCanvasOut.width = cw;
      workCanvasA.height = workCanvasOut.height = ch;
    }
    workCtxA.clearRect(0, 0, cw, ch);
    drawVideoInViewport(workCtxA, vm, { x: 0, y: 0, w: cw, h: ch });
    const src = workCtxA.getImageData(0, 0, cw, ch).data;
    const out = workCtxOut.createImageData(cw, ch);
    const dst = out.data;

    for (let y = 0; y < ch; y++) {
      for (let x = 0; x < cw; x++) {
        const p = (y * cw + x) * 4;
        const val = src[p];
        if (val < 16) continue;
        // 边缘高亮检测
        const rightVal = x + 1 < cw ? src[p + 4] : val;
        const downVal = y + 1 < ch ? src[p + cw * 4] : val;
        const edge = Math.abs(val - rightVal) + Math.abs(val - downVal) > 45;
        if (edge) {
          dst[p] = 255;
          dst[p + 1] = 70;
          dst[p + 2] = 190;
          dst[p + 3] = 235;
        } else {
          dst[p] = 35;
          dst[p + 1] = 225;
          dst[p + 2] = 170;
          dst[p + 3] = Math.round((val / 255) * 115);
        }
      }
    }
    workCtxOut.putImageData(out, 0, 0);
    targetCtx.save();
    targetCtx.beginPath();
    targetCtx.rect(vpRect.x, vpRect.y, vpRect.w, vpRect.h);
    targetCtx.clip();
    targetCtx.drawImage(workCanvasOut, vpRect.x, vpRect.y, vpRect.w, vpRect.h);
    targetCtx.restore();
  }

  function drawCornerBadge(targetCtx, x, y, trackId, alignRight, scaleK, recordHit) {
    const tr = st.trackMap[trackId];
    if (!tr) return;
    const name = st.labels[trackId] || tr.default_label || trackId.toUpperCase();
    const meta = `${tr.width}×${tr.height} · ${Math.round(tr.fps * 10) / 10}fps`;
    const text = `${name}  ${meta}`;
    const fontSize = Math.round(12.5 * scaleK);
    targetCtx.save();
    targetCtx.font = `600 ${fontSize}px system-ui, -apple-system, sans-serif`;
    const tw = targetCtx.measureText(text).width;
    const padX = Math.round(10 * scaleK);
    const padY = Math.round(5 * scaleK);
    const bw = tw + padX * 2;
    const bh = fontSize + padY * 2;
    const rx = alignRight ? x - bw : x;

    targetCtx.fillStyle = "rgba(15, 17, 23, 0.76)";
    targetCtx.strokeStyle = "rgba(255, 255, 255, 0.22)";
    targetCtx.lineWidth = Math.max(1, scaleK);
    targetCtx.beginPath();
    if (targetCtx.roundRect) targetCtx.roundRect(rx, y, bw, bh, 6 * scaleK);
    else targetCtx.rect(rx, y, bw, bh);
    targetCtx.fill();
    targetCtx.stroke();

    targetCtx.fillStyle = "#f2f4f8";
    targetCtx.textBaseline = "middle";
    targetCtx.fillText(text, rx + padX, y + bh / 2 + 0.5 * scaleK);
    targetCtx.restore();

    if (recordHit) {
      st.badgeHits.push({ id: trackId, x: rx, y, w: bw, h: bh });
    }
  }

  function drawDashedDivider(targetCtx, vpRect, vertical, scaleK) {
    targetCtx.save();
    if (vertical) {
      const sx = vpRect.x + vpRect.w * st.splitPos;
      // 阴影衬底 + 醒目黄白虚线
      targetCtx.strokeStyle = "rgba(0,0,0,0.75)";
      targetCtx.lineWidth = 3.5 * scaleK;
      targetCtx.setLineDash([8 * scaleK, 6 * scaleK]);
      targetCtx.beginPath();
      targetCtx.moveTo(sx, vpRect.y);
      targetCtx.lineTo(sx, vpRect.y + vpRect.h);
      targetCtx.stroke();

      targetCtx.strokeStyle = "#ffd658";
      targetCtx.lineWidth = 2 * scaleK;
      targetCtx.beginPath();
      targetCtx.moveTo(sx, vpRect.y);
      targetCtx.lineTo(sx, vpRect.y + vpRect.h);
      targetCtx.stroke();

      // 拖拽圆柄
      targetCtx.setLineDash([]);
      const cy = vpRect.y + vpRect.h / 2;
      const r = 13 * scaleK;
      targetCtx.fillStyle = "rgba(18, 20, 26, 0.88)";
      targetCtx.strokeStyle = "#ffd658";
      targetCtx.lineWidth = 2 * scaleK;
      targetCtx.beginPath();
      targetCtx.arc(sx, cy, r, 0, Math.PI * 2);
      targetCtx.fill();
      targetCtx.stroke();

      targetCtx.fillStyle = "#ffd658";
      targetCtx.font = `700 ${Math.round(12 * scaleK)}px sans-serif`;
      targetCtx.textAlign = "center";
      targetCtx.textBaseline = "middle";
      targetCtx.fillText("⇄", sx, cy + 0.5 * scaleK);
    } else {
      const sy = vpRect.y + vpRect.h * st.splitPos;
      targetCtx.strokeStyle = "rgba(0,0,0,0.75)";
      targetCtx.lineWidth = 3.5 * scaleK;
      targetCtx.setLineDash([8 * scaleK, 6 * scaleK]);
      targetCtx.beginPath();
      targetCtx.moveTo(vpRect.x, sy);
      targetCtx.lineTo(vpRect.x + vpRect.w, sy);
      targetCtx.stroke();

      targetCtx.strokeStyle = "#ffd658";
      targetCtx.lineWidth = 2 * scaleK;
      targetCtx.beginPath();
      targetCtx.moveTo(vpRect.x, sy);
      targetCtx.lineTo(vpRect.x + vpRect.w, sy);
      targetCtx.stroke();

      targetCtx.setLineDash([]);
      const cx = vpRect.x + vpRect.w / 2;
      const r = 13 * scaleK;
      targetCtx.fillStyle = "rgba(18, 20, 26, 0.88)";
      targetCtx.strokeStyle = "#ffd658";
      targetCtx.lineWidth = 2 * scaleK;
      targetCtx.beginPath();
      targetCtx.arc(cx, sy, r, 0, Math.PI * 2);
      targetCtx.fill();
      targetCtx.stroke();

      targetCtx.fillStyle = "#ffd658";
      targetCtx.font = `700 ${Math.round(12 * scaleK)}px sans-serif`;
      targetCtx.textAlign = "center";
      targetCtx.textBaseline = "middle";
      targetCtx.fillText("⇅", cx, sy + 0.5 * scaleK);
    }
    targetCtx.restore();
  }

  /** 按住 Z 键：在光标处绘制局部 3x 悬浮对比放大镜（左半旧片 / 右半新片 + 中央虚线） */
  function drawZLoupe(targetCtx, viewW, viewH, vpRect, vL, vR, scaleK) {
    if (!st.holdZ || !st.ptr.inside) return;
    const mx = st.ptr.x;
    const my = st.ptr.y;
    const radius = (st.fullscreen ? 145 : 105) * scaleK;
    const mag = 3.0;

    // 围绕光标放大 3 倍后的虚拟视口
    const magRect = {
      x: mx - (mx - vpRect.x) * mag,
      y: my - (my - vpRect.y) * mag,
      w: vpRect.w * mag,
      h: vpRect.h * mag,
    };

    targetCtx.save();
    targetCtx.beginPath();
    targetCtx.arc(mx, my, radius, 0, Math.PI * 2);
    targetCtx.clip();

    targetCtx.fillStyle = "#0a0b0e";
    targetCtx.fillRect(mx - radius, my - radius, radius * 2, radius * 2);

    if (vR) {
      targetCtx.save();
      targetCtx.beginPath();
      targetCtx.rect(mx - radius, my - radius, radius, radius * 2);
      targetCtx.clip();
      drawVideoInViewport(targetCtx, vL, magRect);
      targetCtx.restore();

      targetCtx.save();
      targetCtx.beginPath();
      targetCtx.rect(mx, my - radius, radius, radius * 2);
      targetCtx.clip();
      drawVideoInViewport(targetCtx, vR, magRect);
      targetCtx.restore();

      targetCtx.strokeStyle = "#ffd658";
      targetCtx.lineWidth = 1.6 * scaleK;
      targetCtx.setLineDash([5 * scaleK, 4 * scaleK]);
      targetCtx.beginPath();
      targetCtx.moveTo(mx, my - radius);
      targetCtx.lineTo(mx, my + radius);
      targetCtx.stroke();
    } else {
      drawVideoInViewport(targetCtx, vL, magRect);
    }
    targetCtx.restore();

    // 外圈金边与 3x 标签
    targetCtx.save();
    targetCtx.strokeStyle = "#ffd658";
    targetCtx.lineWidth = 2.4 * scaleK;
    targetCtx.beginPath();
    targetCtx.arc(mx, my, radius, 0, Math.PI * 2);
    targetCtx.stroke();

    const pillTxt = vR ? `${st.labels[st.leftId]} | 3× | ${st.labels[st.rightId]}` : "3× 放大镜";
    targetCtx.font = `600 ${Math.round(11 * scaleK)}px system-ui, sans-serif`;
    const pw = targetCtx.measureText(pillTxt).width + 14 * scaleK;
    const ph = 18 * scaleK;
    const py = Math.max(6 * scaleK, my - radius - ph - 4 * scaleK);
    targetCtx.fillStyle = "rgba(15,17,23,0.88)";
    targetCtx.fillRect(mx - pw / 2, py, pw, ph);
    targetCtx.fillStyle = "#ffd658";
    targetCtx.textAlign = "center";
    targetCtx.textBaseline = "middle";
    targetCtx.fillText(pillTxt, mx, py + ph / 2);
    targetCtx.restore();
  }

  function drawRefPip(targetCtx, viewW, viewH, scaleK) {
    if (!st.hasRef || !st.showRef || !refImg.complete || !refImg.naturalWidth) return null;
    const pw = Math.max(72 * scaleK, viewW * st.pipRect.scale);
    const ph = pw * (refImg.naturalHeight / refImg.naturalWidth);
    const px = Math.max(6 * scaleK, Math.min(viewW - pw - 6 * scaleK, st.pipRect.x * viewW));
    const py = Math.max(6 * scaleK, Math.min(viewH - ph - 6 * scaleK, st.pipRect.y * viewH));

    targetCtx.save();
    targetCtx.fillStyle = "rgba(16,18,24,0.9)";
    targetCtx.strokeStyle = "#6aa8ff";
    targetCtx.lineWidth = 1.8 * scaleK;
    targetCtx.fillRect(px - 2, py - 2, pw + 4, ph + 4);
    targetCtx.drawImage(refImg, px, py, pw, ph);
    targetCtx.strokeRect(px - 1, py - 1, pw + 2, ph + 2);

    targetCtx.fillStyle = "rgba(16,18,24,0.82)";
    const tagH = 17 * scaleK;
    targetCtx.fillRect(px, py, Math.min(pw, 52 * scaleK), tagH);
    targetCtx.fillStyle = "#9ec5ff";
    targetCtx.font = `600 ${Math.round(10.5 * scaleK)}px system-ui, sans-serif`;
    targetCtx.textBaseline = "middle";
    targetCtx.fillText("参考图", px + 5 * scaleK, py + tagH / 2);
    targetCtx.restore();
    return { x: px, y: py, w: pw, h: ph };
  }

  let lastPipScreenRect = null;
  let lastMainVp = { x: 0, y: 0, w: 1, h: 1 };
  let lastVps = [];

  function getVpAt(x, y) {
    for (const vp of lastVps) {
      if (x >= vp.x && x <= vp.x + vp.w && y >= vp.y && y <= vp.y + vp.h) return vp;
    }
    return lastMainVp;
  }

  function renderScene(targetCtx, viewW, viewH, opts = {}) {
    const scaleK = opts.scaleK || 1;
    const isInteractive = !!opts.interactive;
    if (isInteractive) st.badgeHits = [];

    targetCtx.fillStyle = "#0c0d10";
    targetCtx.fillRect(0, 0, viewW, viewH);
    if (!st.loaded || !st.tracks.length) return;

    const vL = vids[st.leftId] || vids.a;
    const vR = rightVid();
    const base = getBaseAspectSize();
    const pad = 10 * scaleK;

    // 1. 单路模式（未接新视频）
    if (!vR) {
      const vp = fitRect(0, 0, viewW, viewH, base.w, base.h);
      if (isInteractive) {
        lastMainVp = vp;
        lastVps = [vp];
      }
      targetCtx.save();
      targetCtx.beginPath();
      targetCtx.rect(vp.x, vp.y, vp.w, vp.h);
      targetCtx.clip();
      drawVideoInViewport(targetCtx, vL, vp);
      targetCtx.restore();
      drawMaskOverlay(targetCtx, vp);
      if (isInteractive) {
        lastPipScreenRect = drawRefPip(targetCtx, viewW, viewH, scaleK);
        drawZLoupe(targetCtx, viewW, viewH, vp, vL, null, scaleK);
      } else {
        drawRefPip(targetCtx, viewW, viewH, scaleK);
      }
      return;
    }

    // 2. 按住 C 或闪切按下时：全屏瞬切纯看旧片 / 新片
    if (st.holdC || st.flashShowLeft || st.mode === "flash") {
      const vp = fitRect(0, 0, viewW, viewH, base.w, base.h);
      if (isInteractive) {
        lastMainVp = vp;
        lastVps = [vp];
      }
      const showOld = st.holdC || st.flashShowLeft;
      const activeV = showOld ? vL : vR;
      targetCtx.save();
      targetCtx.beginPath();
      targetCtx.rect(vp.x, vp.y, vp.w, vp.h);
      targetCtx.clip();
      drawVideoInViewport(targetCtx, activeV, vp);
      targetCtx.restore();
      drawMaskOverlay(targetCtx, vp);
      if (isInteractive) {
        lastPipScreenRect = drawRefPip(targetCtx, viewW, viewH, scaleK);
        drawZLoupe(targetCtx, viewW, viewH, vp, vL, vR, scaleK);
      } else {
        drawRefPip(targetCtx, viewW, viewH, scaleK);
      }
      return;
    }

    // 3. 三屏并排模式
    if (st.mode === "side3" && st.trackMap.c) {
      const ids = ["a", "b", "c"];
      const colW = viewW / 3;
      if (isInteractive) lastVps = [];
      ids.forEach((id, idx) => {
        const vp = fitRect(idx * colW, 0, colW, viewH, base.w, base.h);
        if (isInteractive) {
          if (idx === 0) lastMainVp = vp;
          lastVps.push(vp);
        }
        targetCtx.save();
        targetCtx.beginPath();
        targetCtx.rect(vp.x, vp.y, vp.w, vp.h);
        targetCtx.clip();
        drawVideoInViewport(targetCtx, vids[id], vp);
        targetCtx.restore();
        drawMaskOverlay(targetCtx, vp);
        if (idx > 0) {
          targetCtx.fillStyle = "rgba(255,214,88,0.65)";
          targetCtx.fillRect(idx * colW - 1, 0, 2 * scaleK, viewH);
        }
      });
      if (isInteractive) lastPipScreenRect = drawRefPip(targetCtx, viewW, viewH, scaleK);
      else drawRefPip(targetCtx, viewW, viewH, scaleK);
      return;
    }

    // 4. 双屏左右并排模式
    if (st.mode === "side") {
      const halfW = viewW / 2;
      const vpL = fitRect(0, 0, halfW, viewH, base.w, base.h);
      const vpR = fitRect(halfW, 0, halfW, viewH, base.w, base.h);
      if (isInteractive) {
        lastMainVp = vpL;
        lastVps = [vpL, vpR];
      }

      for (const [vp, vid] of [[vpL, vL], [vpR, vR]]) {
        targetCtx.save();
        targetCtx.beginPath();
        targetCtx.rect(vp.x, vp.y, vp.w, vp.h);
        targetCtx.clip();
        drawVideoInViewport(targetCtx, vid, vp);
        targetCtx.restore();
        drawMaskOverlay(targetCtx, vp);
      }
      targetCtx.fillStyle = "rgba(255,214,88,0.7)";
      targetCtx.fillRect(halfW - 1, 0, 2 * scaleK, viewH);
      if (isInteractive) lastPipScreenRect = drawRefPip(targetCtx, viewW, viewH, scaleK);
      else drawRefPip(targetCtx, viewW, viewH, scaleK);
      return;
    }

    // 5. 差异热力图模式
    const vp = fitRect(0, 0, viewW, viewH, base.w, base.h);
    if (isInteractive) {
      lastMainVp = vp;
      lastVps = [vp];
    }
    if (st.mode === "diff") {
      drawHeatmap(targetCtx, vL, vR, vp);
      drawMaskOverlay(targetCtx, vp);
      if (isInteractive) {
        lastPipScreenRect = drawRefPip(targetCtx, viewW, viewH, scaleK);
        drawZLoupe(targetCtx, viewW, viewH, vp, vL, vR, scaleK);
      } else {
        drawRefPip(targetCtx, viewW, viewH, scaleK);
      }
      return;
    }

    // 6. 左右卷帘 / 上下卷帘模式
    const isVert = st.mode !== "wipe_v";
    // 先铺底新视频 (Right)，再按 splitPos 裁剪铺旧视频 (Left)
    targetCtx.save();
    targetCtx.beginPath();
    targetCtx.rect(vp.x, vp.y, vp.w, vp.h);
    targetCtx.clip();
    drawVideoInViewport(targetCtx, vR, vp);
    targetCtx.restore();

    targetCtx.save();
    targetCtx.beginPath();
    if (isVert) targetCtx.rect(vp.x, vp.y, vp.w * st.splitPos, vp.h);
    else targetCtx.rect(vp.x, vp.y, vp.w, vp.h * st.splitPos);
    targetCtx.clip();
    drawVideoInViewport(targetCtx, vL, vp);
    targetCtx.restore();

    drawMaskOverlay(targetCtx, vp);
    drawDashedDivider(targetCtx, vp, isVert, scaleK);

    if (isInteractive) {
      lastPipScreenRect = drawRefPip(targetCtx, viewW, viewH, scaleK);
      drawZLoupe(targetCtx, viewW, viewH, vp, vL, vR, scaleK);
    } else {
      drawRefPip(targetCtx, viewW, viewH, scaleK);
    }
  }

  function drawDisplay() {
    const cw = stage.clientWidth;
    const ch = stage.clientHeight;
    if (cw <= 2 || ch <= 2) return;
    const dpr = Math.min(2.5, window.devicePixelRatio || 1);
    const bw = Math.round(cw * dpr);
    const bh = Math.round(ch * dpr);
    if (canvas.width !== bw || canvas.height !== bh) {
      canvas.width = bw;
      canvas.height = bh;
    }
    ctx.save();
    ctx.scale(dpr, dpr);
    renderScene(ctx, cw, ch, { scaleK: 1, interactive: true });
    ctx.restore();
  }

  // ─── 一键导出原始高清分辨率对比截图 PNG（顶部外置信息栏，不遮挡视频） ──────
  function exportSnapshotPng() {
    if (!st.loaded) return;
    const base = getBaseAspectSize();
    const hasR = !!rightVid();
    let outW = base.w;
    let outH = base.h;
    if (st.mode === "side" && hasR) outW = base.w * 2;
    else if (st.mode === "side3" && st.trackMap.c) outW = base.w * 3;

    const scaleK = Math.max(0.85, Math.min(outW, outH) / 600);
    const headerH = Math.round(34 * scaleK);
    const snapCanvas = document.createElement("canvas");
    snapCanvas.width = outW;
    snapCanvas.height = outH + headerH;
    const sctx = snapCanvas.getContext("2d");

    // 顶部独立信息栏
    sctx.fillStyle = "#12141a";
    sctx.fillRect(0, 0, outW, headerH);
    sctx.fillStyle = "#252832";
    sctx.fillRect(0, headerH - 1, outW, 1);

    const drawHeaderItem = (x, trackId, alignRight) => {
      const tr = st.trackMap[trackId];
      if (!tr) return;
      const name = st.labels[trackId] || tr.default_label || trackId.toUpperCase();
      const text = `${name}  ${tr.width}×${tr.height} · ${Math.round(tr.fps * 10) / 10}fps`;
      sctx.save();
      sctx.font = `600 ${Math.round(13 * scaleK)}px system-ui, -apple-system, sans-serif`;
      sctx.fillStyle = "#e8ecf4";
      sctx.textAlign = alignRight ? "right" : "left";
      sctx.textBaseline = "middle";
      sctx.fillText(text, x, headerH / 2);
      sctx.restore();
    };
    const padX = Math.round(14 * scaleK);
    if (!hasR) {
      drawHeaderItem(padX, st.leftId, false);
    } else if (st.mode === "side3" && st.trackMap.c) {
      drawHeaderItem(padX, "a", false);
      drawHeaderItem(outW / 3 + padX, "b", false);
      drawHeaderItem((outW * 2) / 3 + padX, "c", false);
    } else if (st.mode === "side") {
      drawHeaderItem(padX, st.leftId, false);
      drawHeaderItem(outW / 2 + padX, st.rightId, false);
    } else {
      drawHeaderItem(padX, st.leftId, false);
      drawHeaderItem(outW - padX, st.rightId, true);
    }

    sctx.save();
    sctx.translate(0, headerH);
    renderScene(sctx, outW, outH, { scaleK, interactive: false });
    sctx.restore();

    const curF = Math.max(1, Math.floor((masterVid().currentTime || 0) * st.fps + 1e-3) + 1);
    const nameL = st.labels[st.leftId] || st.leftId || "原视频";
    const nameR = hasR ? st.labels[st.rightId] || st.rightId : null;
    snapCanvas.toBlob((blob) => {
      if (!blob) return;
      const a = document.createElement("a");
      a.href = URL.createObjectURL(blob);
      a.download = nameR ? `视频对比_第${curF}帧_${nameL}_vs_${nameR}.png` : `视频对比_第${curF}帧_${nameL}.png`;
      document.body.appendChild(a);
      a.click();
      a.remove();
      setTimeout(() => URL.revokeObjectURL(a.href), 4000);
      flashToast(`已保存高清对比图 (${outW}×${outH})`);
    }, "image/png");
  }

  // ─── 指针交互（兼容 ComfyUI 画布任意缩放比例，不抢滚轮） ───────────────────
  function stageCoords(e) {
    const r = stage.getBoundingClientRect();
    const w = stage.clientWidth || 1;
    const h = stage.clientHeight || 1;
    return {
      x: ((e.clientX - r.left) / (r.width || 1)) * w,
      y: ((e.clientY - r.top) / (r.height || 1)) * h,
      w,
      h,
    };
  }

  function hitBadge(x, y) {
    return st.badgeHits.find((b) => x >= b.x && x <= b.x + b.w && y >= b.y && y <= b.y + b.h) || null;
  }

  function isNearSplitLine(x, y) {
    if (!rightVid()) return false;
    const vp = lastMainVp;
    if (st.mode === "wipe_h") {
      const sx = vp.x + vp.w * st.splitPos;
      return Math.abs(x - sx) <= 18 && y >= vp.y && y <= vp.y + vp.h;
    }
    if (st.mode === "wipe_v") {
      const sy = vp.y + vp.h * st.splitPos;
      return Math.abs(y - sy) <= 18 && x >= vp.x && x <= vp.x + vp.w;
    }
    return false;
  }

  function updateSplitFromPos(x, y) {
    const vp = lastMainVp;
    if (st.mode === "wipe_h") {
      st.splitPos = Math.max(0.01, Math.min(0.99, (x - vp.x) / Math.max(1, vp.w)));
    } else if (st.mode === "wipe_v") {
      st.splitPos = Math.max(0.01, Math.min(0.99, (y - vp.y) / Math.max(1, vp.h)));
    }
    requestDraw();
  }

  let dragMode = null; // "split" | "pan" | "pip" | "flash"
  let dragStart = null;

  stage.addEventListener("pointerenter", () => {
    st.ptr.inside = true;
  });
  stage.addEventListener("pointerleave", () => {
    st.ptr.inside = false;
    if (st.holdZ) requestDraw();
  });

  stage.addEventListener("pointermove", (e) => {
    const p = stageCoords(e);
    st.ptr.x = p.x;
    st.ptr.y = p.y;
    st.ptr.inside = true;

    if (dragMode === "split") {
      updateSplitFromPos(p.x, p.y);
      return;
    }
    if (dragMode === "pan" && dragStart) {
      const vp = dragStart.vp || lastMainVp;
      const maxShiftX = Math.max(1, (vp.w * st.zoom - vp.w) / 2);
      const maxShiftY = Math.max(1, (vp.h * st.zoom - vp.h) / 2);
      st.panX = Math.max(-1, Math.min(1, dragStart.panX + (p.x - dragStart.x) / maxShiftX));
      st.panY = Math.max(-1, Math.min(1, dragStart.panY + (p.y - dragStart.y) / maxShiftY));
      requestDraw();
      return;
    }
    if (dragMode === "pip" && dragStart) {
      st.pipRect.x = Math.max(0, Math.min(0.9, dragStart.px + (p.x - dragStart.x) / p.w));
      st.pipRect.y = Math.max(0, Math.min(0.9, dragStart.py + (p.y - dragStart.y) / p.h));
      requestDraw();
      return;
    }

    if (st.hoverFollow && (st.mode === "wipe_h" || st.mode === "wipe_v") && rightVid()) {
      updateSplitFromPos(p.x, p.y);
      return;
    }

    // 动态鼠标指针样式提示
    if (hitBadge(p.x, p.y)) stage.style.cursor = "text";
    else if (lastPipScreenRect && p.x >= lastPipScreenRect.x && p.x <= lastPipScreenRect.x + lastPipScreenRect.w && p.y >= lastPipScreenRect.y && p.y <= lastPipScreenRect.y + lastPipScreenRect.h) {
      stage.style.cursor = "move";
    } else if (isNearSplitLine(p.x, p.y)) {
      stage.style.cursor = st.mode === "wipe_v" ? "ns-resize" : "ew-resize";
    } else if (st.zoom > 1.01) {
      stage.style.cursor = "grab";
    } else {
      stage.style.cursor = "default";
    }

    if (st.holdZ) requestDraw();
  });

  stage.addEventListener("pointerdown", (e) => {
    if (!st.loaded || e.target.tagName === "INPUT") return;
    const p = stageCoords(e);

    // 右键参考图画中画：切换 S / M / L 尺寸
    if (
      lastPipScreenRect &&
      p.x >= lastPipScreenRect.x &&
      p.x <= lastPipScreenRect.x + lastPipScreenRect.w &&
      p.y >= lastPipScreenRect.y &&
      p.y <= lastPipScreenRect.y + lastPipScreenRect.h
    ) {
      e.preventDefault();
      e.stopPropagation();
      if (e.button === 2) {
        const sizes = [0.15, 0.22, 0.32];
        const nextIdx = (sizes.findIndex((s) => Math.abs(s - st.pipRect.scale) < 0.03) + 1) % sizes.length;
        st.pipRect.scale = sizes[nextIdx];
        requestDraw();
        return;
      }
      dragMode = "pip";
      dragStart = { x: p.x, y: p.y, px: st.pipRect.x, py: st.pipRect.y };
      stage.setPointerCapture?.(e.pointerId);
      return;
    }

    if (e.button === 1 && st.zoom > 1.01) {
      e.preventDefault();
      e.stopPropagation();
      dragMode = "pan";
      dragStart = { x: p.x, y: p.y, panX: st.panX, panY: st.panY, vp: getVpAt(p.x, p.y) };
      stage.setPointerCapture?.(e.pointerId);
      return;
    }

    if (e.button !== 0) return;
    e.stopPropagation();

    if (st.mode === "flash") {
      dragMode = "flash";
      st.flashShowLeft = true;
      stage.setPointerCapture?.(e.pointerId);
      requestDraw();
      return;
    }

    const onSplit = isNearSplitLine(p.x, p.y);
    if (onSplit || (st.zoom <= 1.01 && (st.mode === "wipe_h" || st.mode === "wipe_v") && !hitBadge(p.x, p.y))) {
      dragMode = "split";
      updateSplitFromPos(p.x, p.y);
      stage.setPointerCapture?.(e.pointerId);
    } else if (st.zoom > 1.01 && !hitBadge(p.x, p.y)) {
      dragMode = "pan";
      dragStart = { x: p.x, y: p.y, panX: st.panX, panY: st.panY, vp: getVpAt(p.x, p.y) };
      stage.style.cursor = "grabbing";
      stage.setPointerCapture?.(e.pointerId);
    }
  });

  const endStageDrag = (e) => {
    if (!dragMode) return;
    if (dragMode === "split") writeCfgWidget();
    if (dragMode === "flash") {
      st.flashShowLeft = false;
      requestDraw();
    }
    dragMode = null;
    dragStart = null;
    try {
      stage.releasePointerCapture?.(e.pointerId);
    } catch (_) {}
  };
  stage.addEventListener("pointerup", endStageDrag);
  stage.addEventListener("pointercancel", endStageDrag);
  stage.addEventListener("contextmenu", (e) => {
    const p = stageCoords(e);
    if (
      lastPipScreenRect &&
      p.x >= lastPipScreenRect.x &&
      p.x <= lastPipScreenRect.x + lastPipScreenRect.w &&
      p.y >= lastPipScreenRect.y &&
      p.y <= lastPipScreenRect.y + lastPipScreenRect.h
    ) {
      e.preventDefault();
    }
  });

  // 双击角标直接改名；双击空白画面进入/退出全屏
  stage.addEventListener("dblclick", (e) => {
    if (!st.loaded) return;
    const p = stageCoords(e);
    const badge = hitBadge(p.x, p.y);
    if (badge) {
      e.preventDefault();
      e.stopPropagation();
      openInlineBadgeEditor(badge);
      return;
    }
    toggleFullscreen();
  });

  function openInlineBadgeEditor(badge) {
    stage.querySelector(".vc-edit")?.remove();
    const inp = el("input", {
      class: "vc-edit",
      type: "text",
      value: st.labels[badge.id] || "",
    });
    inp.style.left = `${Math.max(6, Math.min(stage.clientWidth - 130, badge.x))}px`;
    inp.style.top = `${Math.max(6, badge.y)}px`;

    let closed = false;
    const commitEdit = (saveVal) => {
      if (closed) return;
      closed = true;
      if (saveVal) {
        const val = inp.value.trim();
        if (val) {
          st.labels[badge.id] = val;
          rebuildTrackSelectors();
          applyAudioState();
          writeCfgWidget();
        }
      }
      inp.remove();
      requestDraw();
    };

    inp.addEventListener("keydown", (ev) => {
      ev.stopPropagation();
      if (ev.key === "Enter") commitEdit(true);
      else if (ev.key === "Escape") commitEdit(false);
    });
    inp.addEventListener("blur", () => commitEdit(true));
    stage.appendChild(inp);
    inp.focus();
    inp.select();
  }

  // 滚轮缩放隔离：画布内默认不抢 ComfyUI 滚轮，仅在全屏、按住 Ctrl 或开启滚轮锁定时缩放视频
  stage.addEventListener(
    "wheel",
    (e) => {
      if (!st.loaded) return;
      const shouldZoomVideo = st.fullscreen || e.ctrlKey || st.wheelLock;
      if (!shouldZoomVideo) return;

      e.preventDefault();
      e.stopPropagation();
      const factor = e.deltaY < 0 ? 1.16 : 1 / 1.16;
      const nextZoom = Math.max(1.0, Math.min(6.0, st.zoom * factor));
      if (Math.abs(nextZoom - st.zoom) < 0.001) return;

      const p = stageCoords(e);
      const vp = getVpAt(p.x, p.y);
      if (nextZoom <= 1.01) {
        st.zoom = 1.0;
        st.panX = 0;
        st.panY = 0;
      } else {
        // 围绕光标位置缩放，锁定画面焦点不跑偏
        const oldMaxX = Math.max(0, (vp.w * st.zoom - vp.w) / 2);
        const oldMaxY = Math.max(0, (vp.h * st.zoom - vp.h) / 2);
        const curOffX = st.panX * oldMaxX;
        const curOffY = st.panY * oldMaxY;
        const relX = p.x - (vp.x + vp.w / 2);
        const relY = p.y - (vp.y + vp.h / 2);
        const k = nextZoom / st.zoom;
        const newOffX = relX - (relX - curOffX) * k;
        const newOffY = relY - (relY - curOffY) * k;
        const newMaxX = Math.max(1, (vp.w * nextZoom - vp.w) / 2);
        const newMaxY = Math.max(1, (vp.h * nextZoom - vp.h) / 2);
        st.zoom = nextZoom;
        st.panX = Math.max(-1, Math.min(1, newOffX / newMaxX));
        st.panY = Math.max(-1, Math.min(1, newOffY / newMaxY));
      }
      refreshToolbar();
      requestDraw();
    },
    { passive: false }
  );

  // 进度条拖拽定位
  let scrubbing = false;
  const scrubAt = (clientX) => {
    if (!st.loaded) return;
    const r = scrubTrack.getBoundingClientRect();
    const ratio = Math.max(0, Math.min(1, (clientX - r.left) / Math.max(1, r.width)));
    const f = Math.round(ratio * Math.max(0, st.totalFrames - 1));
    seekToFrame(f);
  };
  scrubTrack.addEventListener("pointerdown", (e) => {
    if (e.button !== 0 || !st.loaded) return;
    e.preventDefault();
    e.stopPropagation();
    scrubbing = true;
    scrubTrack.setPointerCapture?.(e.pointerId);
    scrubAt(e.clientX);
  });
  scrubTrack.addEventListener("pointermove", (e) => {
    if (scrubbing) scrubAt(e.clientX);
  });
  const stopScrub = (e) => {
    if (!scrubbing) return;
    scrubbing = false;
    try {
      scrubTrack.releasePointerCapture?.(e.pointerId);
    } catch (_) {}
  };
  scrubTrack.addEventListener("pointerup", stopScrub);
  scrubTrack.addEventListener("pointercancel", stopScrub);

  // ─── 全屏审片弹窗（零复制无缝迁移同一个 card 实例） ───────────────────────
  let fsModal = null;
  function toggleFullscreen(forceVal) {
    const want = forceVal !== undefined ? !!forceVal : !st.fullscreen;
    if (want === st.fullscreen) return;
    st.fullscreen = want;
    if (want) {
      fsModal = el("div", { class: "vc-fs-modal" });
      fsModal.addEventListener("wheel", (e) => e.stopPropagation());
      fsModal.addEventListener("pointerdown", (e) => e.stopPropagation());
      fsModal.appendChild(card);
      document.body.appendChild(fsModal);
    } else {
      host.appendChild(card);
      if (fsModal) {
        fsModal.remove();
        fsModal = null;
      }
    }
    refreshToolbar();
    requestDraw();
  }

  // ─── 全局快捷键隔离（仅在聚焦/悬停本对比器或全屏，且非打字状态时触发） ────
  let cardHover = false;
  card.addEventListener("mouseenter", () => {
    cardHover = true;
  });
  card.addEventListener("mouseleave", () => {
    cardHover = false;
  });

  const onKeyDown = (e) => {
    if (st.destroyed) return;
    if (isTypingTarget(e.target)) return;
    if (document.querySelector(".h3ms-lb, .h3ms-pk, dialog[open]")) return;

    if (st.fullscreen && e.key === "Escape") {
      e.preventDefault();
      e.stopPropagation();
      toggleFullscreen(false);
      return;
    }

    const activeHere = st.fullscreen || cardHover || card.contains(document.activeElement);
    if (!activeHere || !st.loaded) return;
    if (e.ctrlKey || e.metaKey || e.altKey) return;

    const k = e.key;
    if (k === " ") {
      e.preventDefault();
      e.stopPropagation();
      togglePlay();
    } else if (k === "ArrowLeft") {
      e.preventDefault();
      e.stopPropagation();
      stepFrames(e.shiftKey ? -5 : -1);
    } else if (k === "ArrowRight") {
      e.preventDefault();
      e.stopPropagation();
      stepFrames(e.shiftKey ? 5 : 1);
    } else if (k === "Home") {
      e.preventDefault();
      e.stopPropagation();
      seekToFrame(0);
    } else if (k === "End") {
      e.preventDefault();
      e.stopPropagation();
      seekToFrame(st.totalFrames - 1);
    } else if (k === "z" || k === "Z") {
      if (!st.holdZ) {
        st.holdZ = true;
        requestDraw();
      }
      e.preventDefault();
      e.stopPropagation();
    } else if (k === "c" || k === "C") {
      if (!st.holdC) {
        st.holdC = true;
        updateInfoBar();
        requestDraw();
      }
      e.preventDefault();
      e.stopPropagation();
    } else if (k === "f" || k === "F") {
      e.preventDefault();
      e.stopPropagation();
      toggleFullscreen();
    }
  };

  const onKeyUp = (e) => {
    if (e.key === "z" || e.key === "Z") {
      if (st.holdZ) {
        st.holdZ = false;
        requestDraw();
      }
    } else if (e.key === "c" || e.key === "C") {
      if (st.holdC) {
        st.holdC = false;
        updateInfoBar();
        requestDraw();
      }
    }
  };

  const onWindowBlur = () => {
    if (st.holdZ || st.holdC || st.flashShowLeft) {
      st.holdZ = false;
      st.holdC = false;
      st.flashShowLeft = false;
      requestDraw();
    }
  };

  window.addEventListener("keydown", onKeyDown, true);
  window.addEventListener("keyup", onKeyUp, true);
  window.addEventListener("blur", onWindowBlur);

  const resizeObs = new ResizeObserver(() => requestDraw());
  resizeObs.observe(stage);

  // ─── 加载后端返回的预览数据 ────────────────────────────────────────────────
  function rebuildTrackSelectors() {
    const hasThree = st.tracks.length >= 3;
    btnSide3.style.display = hasThree ? "" : "none";
    selLeft.style.display = hasThree ? "" : "none";
    selRight.style.display = hasThree ? "" : "none";
    if (!hasThree) return;

    for (const [sel, cur] of [[selLeft, st.leftId], [selRight, st.rightId]]) {
      sel.textContent = "";
      for (const t of st.tracks) {
        const opt = el("option", {
          value: t.id,
          text: `${t.id.toUpperCase()}: ${st.labels[t.id] || t.default_label}`,
        });
        if (t.id === cur) opt.selected = true;
        sel.appendChild(opt);
      }
    }
  }

  function releaseAllMedia() {
    pauseAll();
    clearFrameCaches();
    for (const v of Object.values(vids)) {
      try {
        v.pause();
        v.removeAttribute("src");
        v.load();
      } catch (_) {}
    }
    refImg.src = "";
  }

  function loadPayload(payload) {
    if (!payload || !Array.isArray(payload.tracks) || !payload.tracks.length) return;
    releaseAllMedia();
    readCfgWidget();

    const ts = payload.ts || Date.now();
    st.tracks = payload.tracks.map((t) => ({
      ...t,
      url: buildViewUrl(t, ts),
    }));
    st.trackMap = {};
    for (const t of st.tracks) {
      st.trackMap[t.id] = t;
      if (!st.labels[t.id] && t.default_label) st.labels[t.id] = t.default_label;
      const v = vids[t.id];
      if (v) {
        v.src = t.url;
        v.load();
      }
    }

    st.leftId = "a";
    st.rightId = st.trackMap.b ? "b" : null;
    if (st.mode === "side3" && !st.trackMap.c) st.mode = "wipe_h";

    const refTrack = st.trackMap.b || st.trackMap.a;
    st.fps = Number(payload.fps) || refTrack.fps || 24;
    st.totalFrames = Math.max(1, refTrack.frames || Math.round((refTrack.duration || 1) * st.fps));
    st.duration = Math.max(0.04, refTrack.duration || st.totalFrames / st.fps);

    st.hasMask = !!payload.mask;
    if (payload.mask) {
      vids.mask.src = buildViewUrl(payload.mask, ts);
      vids.mask.load();
    } else {
      st.showMask = false;
    }

    st.hasRef = !!payload.ref;
    if (payload.ref) {
      refImg.onload = () => requestDraw();
      refImg.src = buildViewUrl(payload.ref, ts);
    }

    st.loaded = true;
    st.loopA = null;
    st.loopB = null;
    updateAbBar();
    emptyTitle.textContent = "🎬 等待运行「H3 视频对比」节点…";
    emptyOverlay.style.display = "none";
    rebuildTrackSelectors();
    applyAudioState();
    refreshToolbar();

    if (payload.exported_path) {
      flashToast(`已导出对比成品：${payload.exported_path}`);
    }
    requestDraw();
  }

  function destroy() {
    if (st.destroyed) return;
    st.destroyed = true;
    clearTimeout(toastTimer);
    cancelAnimationFrame(rafId);
    toggleFullscreen(false);
    releaseAllMedia();
    resizeObs.disconnect();
    window.removeEventListener("keydown", onKeyDown, true);
    window.removeEventListener("keyup", onKeyUp, true);
    window.removeEventListener("blur", onWindowBlur);
  }

  refreshToolbar();
  return { host, loadPayload, destroy };
}

// ─── 注册 ComfyUI 前端扩展 ───────────────────────────────────────────────────
app.registerExtension({
  name: "H3.VideoCompare",

  async beforeRegisterNodeDef(nodeType, nodeData) {
    if (nodeData?.name !== NODE_NAME) return;

    const syncExportWidgets = (node) => {
      const cfgW = node.widgets?.find((w) => w.name === CFG_WIDGET);
      showWidget(cfgW, false);
      const expOn = !!node.widgets?.find((w) => w.name === EXPORT_TOGGLE)?.value;
      for (const nm of EXPORT_SUB_WIDGETS) {
        showWidget(node.widgets?.find((w) => w.name === nm), expOn);
      }
      node.setDirtyCanvas?.(true, true);
      app.graph?.setDirtyCanvas?.(true, true);
    };

    const onCreated = nodeType.prototype.onNodeCreated;
    nodeType.prototype.onNodeCreated = function () {
      const r = onCreated?.apply(this, arguments);
      const node = this;

      const expW = node.widgets?.find((w) => w.name === EXPORT_TOGGLE);
      if (expW && !expW.__vcHooked) {
        expW.__vcHooked = true;
        const origCb = expW.callback;
        expW.callback = function () {
          const ret = origCb?.apply(this, arguments);
          syncExportWidgets(node);
          return ret;
        };
      }
      syncExportWidgets(node);

      const player = createVideoComparer(node);
      node.__vcPlayer = player;

      const dom = node.addDOMWidget("vc_comparer", "vc_comparer", player.host, {
        serialize: false,
        hideOnZoom: false,
        getMinHeight: () => 400,
      });
      if (dom) dom.computeSize = (w) => [w, 440];

      // 同步设一次初始尺寸（不加延迟，保留用户保存工作流后的自定义拖拽尺寸）
      const cur = node.size || [0, 0];
      node.setSize?.([Math.max(cur[0], 620), Math.max(cur[1], 600)]);

      const origRemoved = node.onRemoved;
      node.onRemoved = function () {
        try {
          node.__vcPlayer?.destroy();
          node.__vcPlayer = null;
        } catch (_) {}
        return origRemoved?.apply(this, arguments);
      };

      return r;
    };

    const onConfigure = nodeType.prototype.onConfigure;
    nodeType.prototype.onConfigure = function (info) {
      const r = onConfigure?.apply(this, arguments);
      syncExportWidgets(this);
      if (info?.properties?.__vc_last) {
        try {
          this.__vcPlayer?.loadPayload(info.properties.__vc_last);
        } catch (_) {}
      }
      return r;
    };

    const onExecuted = nodeType.prototype.onExecuted;
    nodeType.prototype.onExecuted = function (output) {
      const r = onExecuted?.apply(this, arguments);
      const payload = output?.vc_data?.[0];
      if (payload) {
        this.properties = this.properties || {};
        this.properties.__vc_last = payload;
        this.__vcPlayer?.loadPayload(payload);
      }
      return r;
    };
  },
});