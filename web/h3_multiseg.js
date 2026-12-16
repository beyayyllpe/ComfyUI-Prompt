/** H3 多段输入 —— 前端编辑器。
 *
 * 数据只存一份：节点上的「时间线数据」（JSON 文本）。本文件只是它的编辑器；
 * 编辑器没加载时，「时间线数据」文本框仍可直接手改。
 * 编号/校验规则与后端对应（每段下面的预览显示最终发给模型的提示词）。
 * 输出口按需自动增减（只从末尾增删，位置永远和后端一致）。
 */
import { app } from "../../scripts/app.js";
import { api } from "../../scripts/api.js";

const NODE_NAME = "H3MultiSegmentInput";
const DATA_WIDGET = "时间线数据";
const MODE_WIDGET = "生成模式";
const GLOBAL_INPUT = "全局提示词"; // 视频编辑：接线时替换全局提示词
const SEG_PROMPT_MAX = 20; // 每段一个「第 N 段提示词」输入口，最多 20 段
const segInputName = (i) => `第${i}段提示词`;
/** 这个输入口有没有接线 */
function inputLinked(node, name) {
    const inp = node?.inputs?.find((i) => i.name === name);
    return !!inp && inp.link != null;
}

const KINDS = {
    img: { key: "images", tag: "Picture", max: 9, cn: "图片", short: "图", accept: "image/*" },
    vid: { key: "videos", tag: "Video", max: 3, cn: "视频", short: "视频", accept: "video/*" },
    aud: { key: "audios", tag: "Audio", max: 3, cn: "音频", short: "音频", accept: "audio/*" },
};
const KIND_ORDER = ["img", "vid", "aud"];

/* ----------------------------------------------------------------- 清爽动态版输出口定义（与后端 ref_layout / fl_layout / ve_layout 一一对应） */
export const MODE_REF = "参考生视频";
export const MODE_FL = "首尾帧视频";
export const MODE_VE = "视频编辑";
export const GUIDE_MAX = 6;
export const MAX_GUIDE_POINTS = 30;
export const SYNTH_DEFAULT_FRAMES = 124;
export const SYNTH_MAX_SAMPLED = 345;

export function refLayoutSpec(nImg = 0, nVid = 0, nAud = 0) {
    const out = [
        { name: "提示词", type: "STRING" },
        { name: "长度", type: "INT" },
    ];
    for (let r = 1; r <= Math.min(9, Math.max(0, nImg)); r++) out.push({ name: `参考图${r}`, type: "IMAGE" });
    for (let r = 1; r <= Math.min(3, Math.max(0, nVid)); r++) {
        out.push({ name: `参考视频${r}`, type: "IMAGE" });
        out.push({ name: `参考视频音轨${r}`, type: "AUDIO" });
    }
    for (let r = 1; r <= Math.min(3, Math.max(0, nAud)); r++) out.push({ name: `参考音频${r}`, type: "AUDIO" });
    out.push({ name: "引导", type: "H3_GUIDES" });
    return out;
}

export function flLayoutSpec() {
    return [
        { name: "首帧", type: "IMAGE" },
        { name: "尾帧", type: "IMAGE" },
        { name: "提示词", type: "STRING" },
        { name: "长度", type: "INT" },
        { name: "引导", type: "H3_GUIDES" },
    ];
}

export function veLayoutSpec(nRef = 0) {
    const out = [
        { name: "缩放视频", type: "IMAGE" },
        { name: "原视频", type: "IMAGE" },
        { name: "音频", type: "AUDIO" },
        { name: "提示词", type: "STRING" },
        { name: "长度", type: "INT" },
    ];
    for (let r = 1; r <= Math.min(9, Math.max(0, nRef)); r++) out.push({ name: `参考图${r}`, type: "IMAGE" });
    out.push({ name: "引导", type: "H3_GUIDES" });
    return out;
}

export function refLayoutFromState(state) {
    let nImg = 0, nVid = 0, nAud = 0;
    const cImg = state?.common?.images?.length || 0;
    const cVid = state?.common?.videos?.length || 0;
    const cAud = state?.common?.audios?.length || 0;
    for (const seg of state?.segments || []) {
        nImg = Math.max(nImg, cImg + (seg.images?.length || 0));
        nVid = Math.max(nVid, cVid + (seg.videos?.length || 0));
        nAud = Math.max(nAud, cAud + (seg.audios?.length || 0));
    }
    return refLayoutSpec(Math.min(9, nImg), Math.min(3, nVid), Math.min(3, nAud));
}

export function applyDynamicOutputs(node, spec) {
    if (!node || !Array.isArray(node.outputs) || !node.addOutput || !node.removeOutput) return;
    if (app.configuringGraph) return;
    const want = spec.length;
    const g = node.graph || app.rootGraph || app.graph;
    if (node.__h3Hydrating) {
        let touched = false;
        while (node.outputs.length > want) {
            const last = node.outputs[node.outputs.length - 1];
            if (last?.links?.length) break;
            node.removeOutput(node.outputs.length - 1);
            touched = true;
        }
        while (node.outputs.length < want) {
            const s = spec[node.outputs.length];
            node.addOutput(s.name, s.type);
            touched = true;
        }
        for (let i = 0; i < want; i++) {
            const nm = spec[i].name;
            const tp = spec[i].type;
            const o = node.outputs[i];
            if (o.name !== nm || o.label !== nm || (o.localized_name !== undefined && o.localized_name !== nm)) {
                o.name = nm;
                o.label = nm;
                if (o.localized_name !== undefined) o.localized_name = nm;
                touched = true;
            }
            if (o.type !== tp) {
                o.type = tp;
                delete o.color_on;
                delete o.color_off;
                touched = true;
            }
        }
        node.__h3Hydrating = false;
        if (touched) app.graph?.setDirtyCanvas?.(true, true);
        return;
    }
    const oldConns = new Map();
    let hasLinks = false;
    for (let i = 0; i < node.outputs.length; i++) {
        const o = node.outputs[i];
        if (!o || !Array.isArray(o.links) || !o.links.length) continue;
        const nm = String(o.name || o.label || "");
        const list = [];
        for (const id of [...o.links]) {
            const l = g?.links?.get ? g.links.get(id) : g?.links?.[id];
            const tn = l ? g?.getNodeById?.(l.target_id) : null;
            if (!l || !tn) return;
            list.push({ node: tn, slot: l.target_slot });
        }
        if (list.length) {
            oldConns.set(nm, list);
            hasLinks = true;
        }
    }
    let structureChanged = node.outputs.length !== want;
    if (!structureChanged) {
        for (let i = 0; i < want; i++) {
            if (node.outputs[i]?.name !== spec[i].name) {
                structureChanged = true;
                break;
            }
        }
    }
    if (structureChanged && hasLinks) {
        for (let i = node.outputs.length - 1; i >= 0; i--) {
            if (node.outputs[i]?.links?.length) {
                try { node.disconnectOutput?.(i); } catch (_) {}
            }
        }
    }
    let touched = structureChanged;
    while (node.outputs.length > want) {
        node.removeOutput(node.outputs.length - 1);
        touched = true;
    }
    while (node.outputs.length < want) {
        const s = spec[node.outputs.length];
        node.addOutput(s.name, s.type);
        touched = true;
    }
    for (let i = 0; i < want; i++) {
        const nm = spec[i].name;
        const tp = spec[i].type;
        const o = node.outputs[i];
        if (o.name !== nm || o.label !== nm || (o.localized_name !== undefined && o.localized_name !== nm)) {
            o.name = nm;
            o.label = nm;
            if (o.localized_name !== undefined) o.localized_name = nm;
            touched = true;
        }
        if (o.type !== tp) {
            o.type = tp;
            delete o.color_on;
            delete o.color_off;
            touched = true;
        }
    }
    if (structureChanged && hasLinks) {
        for (let i = 0; i < want; i++) {
            const list = oldConns.get(spec[i].name);
            if (!list) continue;
            for (const m of list) {
                try { node.connect(i, m.node, m.slot); } catch (_) {}
            }
        }
    }
    if (touched) app.graph?.setDirtyCanvas?.(true, true);
}

/* ----------------------------------------------------------------- 数据 */
export const JOINS = ["复制", "引导", "硬切"];

export function emptyMedia() {
    return { images: [], videos: [], audios: [] };
}
export function newSegment(frames = SYNTH_DEFAULT_FRAMES) {
    return { prompt: "", frames, join: null, first: null, last: null, guides: [], ...emptyMedia() };
}
export function snapSampledFrames(rawFrames, headFrames = 0) {
    const h = Math.max(0, Math.round(Number(headFrames) || 0));
    const lo = h <= 0 ? 5 : (h + 17);
    const hi = SYNTH_MAX_SAMPLED;
    let val = Number.isFinite(Number(rawFrames)) ? Math.round(Number(rawFrames)) : SYNTH_DEFAULT_FRAMES;
    val = Math.max(lo, Math.min(hi, val));
    const k = Math.max(0, Math.round((val - 5) / 17));
    return Math.max(lo, Math.min(hi, 17 * k + 5));
}
export function synthPlan(state) {
    const segs = Array.isArray(state?.segments) ? state.segments : [];
    const rawJ = state?.ve?.join;
    const join = (rawJ === "复制" || rawJ === "引导") ? rawJ : "硬切";
    const head = snapHead(state?.ve?.head);
    const plan = [];
    const warns = [];
    let pos = 0;
    for (let i = 0; i < segs.length; i++) {
        const hard = (i === 0) || (join === "硬切");
        const jCur = hard ? "硬切" : join;
        const h = hard ? 0 : head;
        const sampled = snapSampledFrames(segs[i]?.frames || SYNTH_DEFAULT_FRAMES, h);
        const delivered = sampled - h;
        if (sampled < VE_MIN) {
            warns.push(`第 ${i + 1} 段采样 ${sampled} 帧（约 ${(sampled / VE_FPS).toFixed(1)} 秒），低于模型训练范围 ${VE_MIN} 帧（4 秒），效果可能变差。`);
        }
        plan.push({ index: i, head: h, delivered, sampled, story_start: pos, story_end: pos + delivered, join: jCur, tail_cut: 0 });
        pos += delivered;
    }
    return { plan, warns, total: pos };
}
export const VE_HEADS = [5, 22, 39, 56];
/** 重叠帧数吸附到最近的合法值（平局取大），和后端 h3t_ve_settings 一致 */
export const snapHead = (h) => {
    const x = Number.isFinite(Number(h)) ? Number(h) : 22;
    return VE_HEADS.reduce((best, c) => (Math.abs(c - x) < Math.abs(best - x) || (Math.abs(c - x) === Math.abs(best - x) && c > best) ? c : best), VE_HEADS[0]);
};
export const VE_MIN = 96;
export const VE_MAX = 360;
export const VE_FPS = 24;
export const VE_AUDIO = ["静音", "保留原音频", "模型生成"];
export function defaultVE() {
    return {
        head: 22, long_edge: 1344, width: 0, height: 0, audio: "静音",
        mask_file: "", mask_shape: "边界框", mask_grow: 16, mask_threshold: 0.5,
        sam_text: "person", sam_threshold: 0.5, sam_refine: 2, sam_model: "",
    };
}
export function defaultState() {
    return {
        version: 1, common: { prompt: "", ...emptyMedia() }, segments: [newSegment()], ui: { common_open: true }, progress: { done: 0, fps: [] },
        video: { file: "", start: 0, end: 0, duration: 0 }, cuts: [], ve: defaultVE(),
    };
}

function cleanItems(raw) {
    const out = [];
    for (const it of Array.isArray(raw) ? raw : []) {
        const f = String(typeof it === "string" ? it : it?.file || "").replace(/\\/g, "/").trim();
        if (f) out.push({ file: f });
    }
    return out;
}

export function normalizeState(data) {
    const st = defaultState();
    if (!data || typeof data !== "object") return st;
    const c = data.common || {};
    st.common.prompt = String(c.prompt || "");
    for (const k of KIND_ORDER) st.common[KINDS[k].key] = cleanItems(c[KINDS[k].key]);
    const segs = Array.isArray(data.segments) ? data.segments : [];
    st.segments = segs.map((s) => {
        const seg = newSegment(Number.isFinite(Number(s?.frames)) ? Math.max(5, Math.min(360, Math.round(Number(s.frames)))) : SYNTH_DEFAULT_FRAMES);
        seg.prompt = String(s?.prompt || "");
        seg.join = null; // 逐段衔接已取消：衔接方式统一在「前缀复制」节点上选
        seg.first = cleanItems(s?.first ? [s.first] : [])[0] || null;
        seg.last = cleanItems(s?.last ? [s.last] : [])[0] || null;
        seg.guides = cleanItems(s?.guides);
        for (const k of KIND_ORDER) seg[KINDS[k].key] = cleanItems(s?.[KINDS[k].key]);
        return seg;
    });
    if (!st.segments.length) st.segments.push(newSegment());
    st.ui = { common_open: data.ui?.common_open !== false, ve_open: data.ui?.ve_open !== false };
    const v = data.video && typeof data.video === "object" ? data.video : {};
    st.video = {
        file: String(v.file || "").replace(/\\/g, "/").trim(),
        start: Math.max(0, Number(v.start) || 0), end: Math.max(0, Number(v.end) || 0), duration: Math.max(0, Number(v.duration) || 0),
    };
    st.cuts = (Array.isArray(data.cuts) ? data.cuts : []).map(Number).filter((x) => Number.isFinite(x));
    const ve = data.ve && typeof data.ve === "object" ? data.ve : {};
    const d = defaultVE();
    st.ve = {
        head: VE_HEADS.includes(ve.head) ? ve.head : d.head,
        long_edge: Math.max(64, parseInt(ve.long_edge, 10) || d.long_edge),
        width: Math.max(0, parseInt(ve.width, 10) || 0), height: Math.max(0, parseInt(ve.height, 10) || 0),
        audio: VE_AUDIO.includes(ve.audio) ? ve.audio : d.audio,
        mask_file: String(ve.mask_file || ""),
        mask_shape: ve.mask_shape === "轮廓" ? "轮廓" : "边界框",
        mask_grow: Math.max(0, Number.isFinite(Number(ve.mask_grow)) ? Math.round(Number(ve.mask_grow)) : d.mask_grow),
        mask_threshold: Number.isFinite(Number(ve.mask_threshold)) && ve.mask_threshold !== "" ? Number(ve.mask_threshold) : d.mask_threshold,
        sam_text: String(ve.sam_text ?? d.sam_text), sam_threshold: Number.isFinite(Number(ve.sam_threshold)) ? Number(ve.sam_threshold) : d.sam_threshold,
        sam_refine: Math.min(5, Math.max(0, parseInt(ve.sam_refine, 10) || 0)) || (ve.sam_refine === 0 ? 0 : d.sam_refine),
        sam_model: String(ve.sam_model || ""),
    };
    const pr = data.progress || {};
    st.progress = {
        done: Math.max(0, parseInt(pr.done, 10) || 0),
        fps: Array.isArray(pr.fps) ? pr.fps.map(String) : [],
        task: typeof pr.task === "string" ? pr.task : "",
    };
    // 视频编辑的图片轨 / 提示词：本编辑器不用，但原样带着，切换生成模式时不丢
    for (const k of ["vtracks", "vidtracks", "audtracks", "gtracks", "gpoints", "tl_v2"]) if (data[k] !== undefined) st[k] = data[k];
    return st;
}


/* ----------------------------------------------------------------- 视频编辑：分段规划（与后端 h3t_ve_plan 完全一致） */
export function veJoins(state) {
    const j = state.ve && (state.ve.join === "引导" || state.ve.join === "复制" || state.ve.join === "图片引导") ? state.ve.join : "硬切";
    return state.segments.map((_, i) => (i === 0 ? "硬切" : j)); // 第 1 段永远硬切；其余由「段间衔接」决定
}
export function veTotalFrames(state) {
    const v = state.video;
    const end = v.end > 0 ? Math.min(v.end, v.duration || v.end) : v.duration;
    return Math.max(0, Math.floor((end - v.start) * VE_FPS + 0.5));
}
function roundTo(value, lo, step, offset) {
    const k = Math.max(0, Math.floor((Math.max(value, lo) - offset) / step + 0.5));
    return Math.max(offset + step * k, lo);
}
/** → {plan, warns, error}：出错时 plan 为空数组、error 是提示。 */
export function vePlan(state, total) {
    const n = state.segments.length;
    const cuts = state.cuts;
    const fail = (error) => ({ plan: [], warns: [], error });
    if (cuts.length !== n - 1) return fail(`分割点有 ${cuts.length} 个，应该比分段数少 1（现在 ${n} 段）。`);
    for (let i = 1; i < cuts.length; i++) if (cuts[i] <= cuts[i - 1]) return fail("分割点必须按时间从小到大。");
    if (cuts.length && cuts[0] <= 0) return fail("分割点必须在视频开头之后。");
    const head = snapHead(state.ve.head);
    const joins = veJoins(state);
    const plan = [];
    const warns = [];
    let pos = 0;
    for (let i = 0; i < n; i++) {
        const hard = joins[i] === "硬切";
        const h = hard ? 0 : head;
        const [lo, step, off] = hard ? [5, 17, 5] : [17, 17, 0];
        if (!hard && pos < h) return fail(`第 ${i + 1} 段需要 ${h} 帧衔接头，但前面只有 ${pos} 帧：请把前面的分割点往后移。`);
        let delivered;
        if (i < n - 1) {
            const want = Math.floor(cuts[i] * VE_FPS + 0.5) - pos;
            delivered = roundTo(want, lo, step, off);
            if (pos + delivered >= total) return fail(`第 ${i + 1} 段的分割点吸附后已到视频结尾，请把分割点往前移或减少分段。`);
        } else {
            const remain = total - pos;
            if (remain <= 0) return fail("最后一段没有画面：分割点太靠近视频结尾。");
            delivered = roundTo(remain, lo, step, off);
            if (delivered < remain) delivered += step;
        }
        const sampled = h + delivered;
        if (sampled > VE_MAX) return fail(`第 ${i + 1} 段采样 ${sampled} 帧，超过模型范围 ${VE_MAX} 帧（约 15 秒）：请再加分割点。`);
        if (sampled < VE_MIN) warns.push(`第 ${i + 1} 段只有 ${sampled} 帧（约 ${(sampled / VE_FPS).toFixed(1)} 秒），低于模型训练范围 ${VE_MIN} 帧，效果可能变差。`);
        plan.push({ index: i, head: h, delivered, sampled, story_start: pos, story_end: pos + delivered, join: joins[i], tail_cut: 0 });
        pos += delivered;
    }
    plan[plan.length - 1].tail_cut = pos - total;
    return { plan, warns, error: "" };
}

/* ----------------------------------------------------------------- 解析（与 core 部分对应） */
const TOKEN_RE = /\[\[\s*([cs])\s*:\s*(img|vid|aud)\s*:\s*(\d+)\s*\]\]/gi;
const LITERAL_RE = /<(Picture|Video|Audio)\s+(\d+)\s*>/gi;
const TAG_TO_KIND = { picture: "img", video: "vid", audio: "aud" };

function resolvePrompt(text, commonCounts, segCounts, errors) {
    const totals = {};
    for (const k of KIND_ORDER) totals[k] = commonCounts[k] + segCounts[k];
    const out = text.replace(TOKEN_RE, (m, scope, kind, nStr) => {
        scope = scope.toLowerCase();
        kind = kind.toLowerCase();
        const n = parseInt(nStr, 10);
        const K = KINDS[kind];
        if (n < 1) {
            errors.push(`引用编号必须从 1 开始：${m}`);
            return m;
        }
        if (scope === "c") {
            if (n > commonCounts[kind]) {
                errors.push(`引用了全局区域第 ${n} 个${K.cn}，但全局区域只有 ${commonCounts[kind]} 个`);
                return m;
            }
            return `<${K.tag} ${n}>`;
        }
        if (n > segCounts[kind]) {
            errors.push(`引用了本段第 ${n} 个${K.cn}，但本段只添加了 ${segCounts[kind]} 个`);
            return m;
        }
        return `<${K.tag} ${commonCounts[kind] + n}>`;
    });
    out.replace(LITERAL_RE, (m, tag, nStr) => {
        const kind = TAG_TO_KIND[tag.toLowerCase()];
        const n = parseInt(nStr, 10);
        if (n < 1 || n > totals[kind]) {
            errors.push(`提示词里的 <${KINDS[kind].tag} ${n}> 找不到对应${KINDS[kind].cn}（本段共有 ${totals[kind]} 个）`);
        }
        return m;
    });
    return out;
}

/** 返回 {prompt, errors[], files:{img,vid,aud}, commonCounts, segCounts}
 *  mode：参考生视频 / 首尾帧视频（首尾帧不使用参考素材）；commonLinked：公共提示词由连线提供（运行时才知道，这里不检查）。 */
export function resolveSegment(state, index, mode = MODE_REF, commonLinked = false) {
    const errors = [];
    const seg = state.segments[index];
    const files = {};
    const commonCounts = {};
    const segCounts = {};
    for (const k of KIND_ORDER) {
        const key = KINDS[k].key;
        if (mode === MODE_FL) {
            commonCounts[k] = 0;
            segCounts[k] = 0;
            files[k] = [];
            continue;
        }
        commonCounts[k] = state.common[key].length;
        segCounts[k] = seg[key].length;
        files[k] = [...state.common[key], ...seg[key]].map((x) => x.file);
        if (files[k].length > KINDS[k].max) {
            errors.push(
                `${KINDS[k].cn}共 ${files[k].length} 个（全局 ${commonCounts[k]} + 本段 ${segCounts[k]}），超过官方上限 ${KINDS[k].max} 个`,
            );
        }
    }
    if (seg.guides.length > GUIDE_MAX) errors.push(`引导图片 ${seg.guides.length} 张，超过上限 ${GUIDE_MAX} 张`);
    const segPrompt = resolvePrompt(seg.prompt.trim(), commonCounts, segCounts, errors);
    // 规则：本段有提示词就只用本段；本段为空才用全局提示词；两个都空就正常生成（不报错）
    let prompt = segPrompt;
    if (!segPrompt.trim() && !commonLinked) prompt = resolvePrompt(state.common.prompt.trim(), commonCounts, segCounts, errors);
    return { prompt, errors: [...new Set(errors)], files, commonCounts, segCounts };
}

/* ----------------------------------------------------------------- 样式 */
const CSS = `
.lg-node-widget:has(.h3wrap){flex:1 1 0px;min-height:0;overflow:hidden}
.lg-node-widget:has(.h3wrap)>div,.lg-node-widget:has(.h3wrap)>div>div{height:100%;min-height:0;align-self:stretch}
.h3wrap{height:100%;min-height:0;overflow:hidden;display:flex;flex-direction:column}
.h3ms{box-sizing:border-box;flex:1 1 0px;min-height:0;height:100%;overflow:auto;padding:6px;font:13px/1.45 sans-serif;color:#ddd;background:#1b1b1b;border-radius:6px}
.h3ms *{box-sizing:border-box}
.h3ms button{background:#3a3a3a;color:#ddd;border:1px solid #555;border-radius:4px;padding:3px 9px;cursor:pointer;font-size:12px}
.h3ms button:hover{background:#4a4a4a}
.h3ms button.danger:hover{background:#7a2a2a}
.h3ms textarea{width:100%;min-height:84px;resize:vertical;background:#141414;color:#eee;border:1px solid #444;border-radius:4px;padding:6px;font:13px/1.45 sans-serif}
.h3ms textarea:focus{border-color:#4fa36a;outline:none}
.h3ms details.common{border:1px solid #4a6a8a;border-radius:6px;margin-bottom:8px;background:#222}
.h3ms details.common>summary{cursor:pointer;padding:7px 10px;font-weight:600;background:#2a2f36;border-radius:6px;list-style:none;display:flex;gap:8px;align-items:center}
.h3ms details.common>summary::before{content:"▸";color:#8ab}
.h3ms details.common[open]>summary::before{content:"▾"}
.h3ms details.common .sum{color:#9ab;font-weight:400;font-size:12px}
.h3ms .pad{padding:8px}
.h3ms .tabs{display:flex;gap:4px;overflow-x:auto;padding-bottom:4px;margin-bottom:6px;border-bottom:1px solid #3a3a3a}
.h3ms .tab{flex:0 0 auto;border-radius:6px 6px 0 0!important;padding:5px 12px!important;background:#2a2a2a!important}
.h3ms .tab.on{background:#3d6b4f!important;border-color:#4fa36a!important;color:#fff!important;font-weight:600}
.h3ms .tab .warn{color:#ffb86b;margin-left:4px}
.h3ms .tab.add{background:#2d3a2d!important}
.h3ms .bar{display:flex;flex-wrap:wrap;align-items:center;gap:6px;margin-bottom:6px}
.h3ms .bar .sp{flex:1}
.h3ms label{display:inline-flex;align-items:center;gap:5px;cursor:pointer}
.h3ms .sec{margin-top:10px;color:#9ab;font-size:12px}
.h3ms .joinbox{display:flex;gap:4px;align-items:center;color:#9cb;margin-right:8px}
.h3ms .status{margin:4px 0 6px;font-size:12px;color:#9ab;display:flex;gap:8px;align-items:center}
.h3ms .status:empty{display:none}
.h3ms textarea:disabled{opacity:.5}
.h3ms select{background:#2b2b2b;color:#ddd;border:1px solid #555;border-radius:4px;padding:2px 4px}
.h3ms .kind{margin-top:6px}
.h3ms .kind .kt{color:#999;font-size:12px;margin-bottom:3px}
.h3ms .cards{display:flex;flex-wrap:wrap;gap:8px}
.h3ms .card{width:132px;border:1px solid #4a4a4a;border-radius:6px;background:#262626;overflow:hidden}
.h3ms .card .thumb{position:relative;width:100%;height:100px;background:#0f0f0f;display:flex;align-items:center;justify-content:center;font-size:34px}
.h3ms .card .thumb img,.h3ms .card .thumb video{width:100%;height:100%;object-fit:cover}
.h3ms .card .no{position:absolute;left:4px;top:4px;background:rgba(0,0,0,.7);color:#8fd;font-weight:700;font-size:12px;padding:0 6px;border-radius:9px}
.h3ms .card .nm{padding:3px 6px 0;font-size:11px;overflow:hidden;text-overflow:ellipsis;white-space:nowrap;color:#bbb}
.h3ms .card .acts{display:flex;gap:4px;padding:4px 6px 6px}
.h3ms .card .acts button{flex:1;padding:1px 0}
.h3ms .card.ro{opacity:.9;border-style:dashed}
.h3ms .addbtn{padding:6px 14px!important;border:1px dashed #666!important;border-radius:6px!important;background:#222!important;font-size:13px!important}
.h3ms .addbtn.big{width:132px;height:154px}
.h3ms .preview{margin-top:6px;padding:7px;background:#161616;border:1px dashed #444;border-radius:4px;white-space:pre-wrap;word-break:break-word;color:#9bd;font-size:12px}
.h3ms .err{margin-top:4px;color:#ff7b7b;font-size:12px}
.h3ms .hint{color:#888;font-size:12px;margin-top:4px}
.h3ms .card .thumb{cursor:zoom-in}
.h3ms .card .srcb{position:absolute;right:4px;top:4px;background:rgba(16,22,28,.78);color:#8fd;font-size:10px;padding:0 5px;border-radius:6px}
.h3ms-pk{position:fixed;inset:0;z-index:100001;background:rgba(0,0,0,.62);display:flex;align-items:center;justify-content:center;font:13px/1.4 sans-serif;color:#e6e6e8;user-select:none}
.h3ms-pk *{box-sizing:border-box}
.h3ms-pk .dlg{position:relative;width:min(840px,94vw);max-height:min(80vh,680px);background:#232428;border:1px solid #3c3e45;border-radius:14px;box-shadow:0 18px 50px rgba(0,0,0,.65);display:flex;flex-direction:column;overflow:hidden}
.h3ms-pk .pk-top{display:flex;align-items:center;justify-content:space-between;padding:12px 14px 8px;gap:10px}
.h3ms-pk .pk-tabs{display:flex;gap:4px;align-items:center}
.h3ms-pk .pk-tab{background:transparent;border:none;color:#9da0a8;font-size:13px;font-weight:600;padding:6px 12px;border-radius:8px;cursor:pointer}
.h3ms-pk .pk-tab:hover{color:#e6e6e8;background:#2c2d33}
.h3ms-pk .pk-tab.on{background:#35373c;color:#fff}
.h3ms-pk .pk-up{display:inline-flex;align-items:center;gap:6px;background:#f2f2f3;color:#141416;border:none;border-radius:9px;padding:6px 13px;font-size:13px;font-weight:600;cursor:pointer}
.h3ms-pk .pk-up:hover{background:#fff}
.h3ms-pk .pk-up:disabled{opacity:.6;cursor:wait}
.h3ms-pk .pk-bar{display:flex;align-items:center;gap:6px;padding:0 14px 10px;border-bottom:1px solid #30323a}
.h3ms-pk .pk-search{flex:1;display:flex;align-items:center;gap:6px;background:#1c1d21;border:1px solid #35373e;border-radius:8px;padding:5px 10px;min-width:0}
.h3ms-pk .pk-search:focus-within{border-color:#5a8f6f}
.h3ms-pk .pk-search input{flex:1;min-width:0;background:transparent;border:none;color:#eee;outline:none;font-size:13px}
.h3ms-pk .pk-search .clr{background:transparent;border:none;color:#8b8e98;cursor:pointer;font-size:13px;padding:0 2px}
.h3ms-pk .pk-ibtn{background:#2c2d33;border:1px solid #3b3d45;color:#d2d4da;border-radius:8px;height:31px;min-width:31px;padding:0 8px;cursor:pointer;display:inline-flex;align-items:center;justify-content:center;font-size:12px}
.h3ms-pk .pk-ibtn:hover{background:#363840;color:#fff}
.h3ms-pk .pk-vgrp{display:inline-flex;background:#1c1d21;border:1px solid #35373e;border-radius:8px;padding:2px;gap:2px}
.h3ms-pk .pk-vbtn{background:transparent;border:none;color:#8b8e98;border-radius:6px;width:27px;height:25px;cursor:pointer;display:inline-flex;align-items:center;justify-content:center;font-size:13px}
.h3ms-pk .pk-vbtn.on{background:#35373c;color:#fff}
.h3ms-pk .pk-main{flex:1;min-height:240px;display:flex;overflow:hidden}
.h3ms-pk .pk-side{width:205px;flex:0 0 205px;border-right:1px solid #35373e;overflow:auto;padding:6px 6px 12px;background:#1e1f24}
.h3ms-pk .pk-sgrp{font-size:11px;color:#7e828f;padding:8px 8px 3px;font-weight:600;letter-spacing:.3px}
.h3ms-pk .pk-fnode{display:flex;align-items:center;gap:4px;padding:5px 7px;border-radius:6px;cursor:pointer;color:#c9ccd4;font-size:12px;white-space:nowrap}
.h3ms-pk .pk-fnode:hover{background:#2a2c33;color:#fff}
.h3ms-pk .pk-fnode.on{background:#353740;color:#fff;font-weight:600}
.h3ms-pk .pk-ftog{width:14px;flex:0 0 14px;text-align:center;color:#8b8e98;font-size:10px;border-radius:4px;line-height:14px}
.h3ms-pk .pk-ftog:hover{background:#3e414b;color:#fff}
.h3ms-pk .pk-fname{flex:1;min-width:0;overflow:hidden;text-overflow:ellipsis}
.h3ms-pk .pk-fcnt{font-size:11px;color:#8b8e98;flex:0 0 auto}
.h3ms-pk .pk-right{flex:1;min-width:0;display:flex;flex-direction:column;overflow:hidden}
.h3ms-pk .pk-crumb{display:flex;align-items:center;gap:4px;padding:5px 14px 6px;font-size:12px;color:#9da0a8;border-bottom:1px solid #2d2f36;flex-wrap:wrap;background:#202126}
.h3ms-pk .pk-cseg{cursor:pointer;color:#c9ccd4;border-radius:4px;padding:1px 5px}
.h3ms-pk .pk-cseg:hover{background:#2d2f36;color:#fff}
.h3ms-pk .pk-csep{color:#666a75}
.h3ms-pk .pk-call{margin-left:auto;background:transparent;border:1px solid #3b3d45;color:#aeb2bd;border-radius:5px;padding:1px 8px;font-size:11px;cursor:pointer}
.h3ms-pk .pk-call:hover{background:#2c2d33;color:#fff}
.h3ms-pk .pk-body{flex:1;min-height:0;overflow:auto;padding:8px 14px 14px}
.h3ms-pk .pk-empty{padding:48px 16px;text-align:center;color:#8b8e98;font-size:13px}
.h3ms-pk .pk-ebtn{margin-top:10px;background:#2c2d33;border:1px solid #444750;color:#ddd;border-radius:7px;padding:5px 12px;cursor:pointer;font-size:12px}
.h3ms-pk .pk-ebtn:hover{background:#363840;color:#fff}
.h3ms-pk .pk-grid{display:grid;grid-template-columns:repeat(auto-fill,minmax(122px,1fr));gap:10px}
.h3ms-pk .pk-card{position:relative;border-radius:10px;padding:5px;border:1px solid transparent;cursor:pointer;display:flex;flex-direction:column}
.h3ms-pk .pk-card:hover{background:#2d2f36}
.h3ms-pk .pk-card.sel{background:#353740;border-color:#9ca0ab}
.h3ms-pk .pk-thumb{position:relative;width:100%;aspect-ratio:1/1;border-radius:8px;background:#141518;overflow:hidden;display:flex;align-items:center;justify-content:center}
.h3ms-pk .pk-thumb img,.h3ms-pk .pk-thumb video{width:100%;height:100%;object-fit:cover;display:block}
.h3ms-pk .pk-chk{position:absolute;left:6px;top:6px;width:20px;height:20px;border-radius:50%;background:rgba(255,255,255,.94);color:#141518;font-weight:700;font-size:12px;display:none;align-items:center;justify-content:center;box-shadow:0 2px 6px rgba(0,0,0,.45)}
.h3ms-pk .pk-card.sel .pk-chk,.h3ms-pk .pk-row.sel .pk-chk{display:flex}
.h3ms-pk .pk-src{position:absolute;right:5px;top:5px;font-size:10px;padding:1px 5px;border-radius:5px;background:rgba(16,22,28,.8);color:#8fd;border:1px solid rgba(143,221,255,.25)}
.h3ms-pk .pk-zoom{position:absolute;right:5px;bottom:5px;font-size:12px;padding:1px 5px;border-radius:5px;background:rgba(0,0,0,.68);color:#eee;border:none;cursor:zoom-in;opacity:0}
.h3ms-pk .pk-card:hover .pk-zoom,.h3ms-pk .pk-row:hover .pk-zoom{opacity:1}
.h3ms-pk .pk-name{margin-top:6px;font-size:12px;color:#e6e6e8;text-align:center;line-height:1.3;word-break:break-word;display:-webkit-box;-webkit-line-clamp:2;-webkit-box-orient:vertical;overflow:hidden}
.h3ms-pk .pk-meta{margin-top:2px;font-size:11px;color:#8b8e98;text-align:center;white-space:nowrap;overflow:hidden;text-overflow:ellipsis}
.h3ms-pk .pk-sub{margin-top:1px;font-size:10px;color:#7d8594;text-align:center;white-space:nowrap;overflow:hidden;text-overflow:ellipsis}
.h3ms-pk .pk-list{display:flex;flex-direction:column;gap:4px}
.h3ms-pk .pk-row{position:relative;display:flex;align-items:center;gap:10px;padding:6px 8px;border-radius:8px;border:1px solid transparent;cursor:pointer}
.h3ms-pk .pk-row:hover{background:#2d2f36}
.h3ms-pk .pk-row.sel{background:#353740;border-color:#9ca0ab}
.h3ms-pk .pk-rthumb{position:relative;width:44px;height:44px;border-radius:6px;background:#141518;overflow:hidden;flex:0 0 44px;display:flex;align-items:center;justify-content:center}
.h3ms-pk .pk-rthumb img,.h3ms-pk .pk-rthumb video{width:100%;height:100%;object-fit:cover}
.h3ms-pk .pk-rinfo{flex:1;min-width:0}
.h3ms-pk .pk-rname{font-size:13px;color:#e6e6e8;white-space:nowrap;overflow:hidden;text-overflow:ellipsis}
.h3ms-pk .pk-rmeta{font-size:11px;color:#8b8e98;display:flex;gap:8px;align-items:center;margin-top:2px}
.h3ms-pk .pk-play{background:#32353d;border:1px solid #484c56;color:#eee;border-radius:6px;padding:3px 9px;cursor:pointer;font-size:12px}
.h3ms-pk .pk-foot{display:flex;align-items:center;justify-content:space-between;gap:8px;padding:10px 14px;border-top:1px solid #35373e;background:#1e1f24}
.h3ms-pk .pk-finfo{font-size:12px;color:#9da0a8;overflow:hidden;text-overflow:ellipsis;white-space:nowrap}
.h3ms-pk .pk-facts{display:flex;gap:8px}
.h3ms-pk .pk-btn{background:#2c2d33;border:1px solid #444750;color:#ddd;border-radius:7px;padding:5px 14px;cursor:pointer;font-size:12px}
.h3ms-pk .pk-btn.pri{background:#3d6b4f;border-color:#4fa36a;color:#fff;font-weight:600}
.h3ms-pk .pk-btn.pri:disabled{opacity:.45;cursor:not-allowed}
.h3ms-pk .pk-drop{position:absolute;inset:8px;border:2px dashed #6ad;border-radius:10px;background:rgba(24,30,38,.88);display:none;align-items:center;justify-content:center;font-size:15px;font-weight:600;color:#bfe;z-index:5;pointer-events:none}
.h3ms-pk .dlg.dragging .pk-drop{display:flex}
@media (max-width:640px){.h3ms-pk .pk-main{flex-direction:column}.h3ms-pk .pk-side{width:auto;flex:0 0 auto;max-height:130px;border-right:none;border-bottom:1px solid #35373e}}
 .h3ms .ve{border:1px solid #6a5a8a;border-radius:6px;margin-bottom:8px;background:#222}
.h3ms .ve>summary{cursor:pointer;padding:7px 10px;font-weight:600;background:#2f2a3a;border-radius:6px;list-style:none;display:flex;gap:8px;align-items:center}
.h3ms .ve>summary::before{content:"▸";color:#a9b}
.h3ms .ve[open]>summary::before{content:"▾"}
.h3ms .ve video{width:100%;max-height:260px;background:#000;border-radius:4px;display:block}
.h3ms .vebar{position:relative;height:44px;margin:8px 0 2px;background:#111;border:1px solid #444;border-radius:4px;user-select:none;cursor:pointer;overflow:hidden}
.h3ms .vebar .blk{position:absolute;top:0;bottom:0;display:flex;align-items:center;justify-content:center;font-size:12px;color:#fff;border-right:1px solid #0008;overflow:hidden;white-space:nowrap}
.h3ms .vebar .blk.on{outline:2px solid #fff;outline-offset:-2px;z-index:1}
.h3ms .vebar .cut{position:absolute;top:0;bottom:0;width:9px;margin-left:-4px;cursor:ew-resize;z-index:3;display:flex;justify-content:center}
.h3ms .vebar .cut::after{content:"";width:3px;background:#ffd24a;height:100%}
.h3ms .vebar .head{position:absolute;top:0;bottom:0;width:2px;background:#ff5a5a;z-index:2;pointer-events:none}
.h3ms .vegrid{display:grid;grid-template-columns:repeat(auto-fill,minmax(150px,1fr));gap:6px 10px;margin:6px 0}
.h3ms .vegrid label{display:flex;flex-direction:column;align-items:flex-start;gap:2px;color:#9ab;font-size:12px}
.h3ms .vegrid input,.h3ms .vegrid select{width:100%;background:#141414;color:#eee;border:1px solid #444;border-radius:4px;padding:3px 5px}
.h3ms .cutrow{display:flex;gap:6px;align-items:center;margin:2px 0}
.h3ms .cutrow input{width:84px;background:#141414;color:#eee;border:1px solid #444;border-radius:4px;padding:2px 5px}
.h3ms .plan{margin-top:6px;padding:6px 8px;background:#161616;border:1px dashed #444;border-radius:4px;font-size:12px;color:#9bd;white-space:pre-wrap}
.h3ms .plan .w{color:#ffb86b}
.h3ms-lb{position:fixed;inset:0;z-index:100000;background:rgba(0,0,0,.88);display:flex;align-items:center;justify-content:center;overflow:hidden;font:13px/1.4 sans-serif;color:#ddd;user-select:none}
.h3ms-lb .stage{position:absolute;inset:0;display:flex;align-items:center;justify-content:center}
.h3ms-lb img{max-width:92vw;max-height:88vh;cursor:grab;transform-origin:center center;will-change:transform}
.h3ms-lb img.drag{cursor:grabbing}
.h3ms-lb video{max-width:92vw;max-height:88vh;background:#000}
.h3ms-lb .au{padding:30px 40px;background:#222;border:1px solid #555;border-radius:8px;text-align:center}
.h3ms-lb .au audio{width:min(80vw,520px);margin-top:10px}
.h3ms-lb .top{position:absolute;top:0;left:0;right:0;display:flex;justify-content:space-between;align-items:center;padding:10px 16px;background:linear-gradient(#000a,#0000);z-index:1;pointer-events:none}
.h3ms-lb .top *{pointer-events:auto}
.h3ms-lb button{background:#3a3a3a;color:#ddd;border:1px solid #666;border-radius:4px;padding:4px 12px;cursor:pointer;font-size:13px;margin-left:6px}
.h3ms-lb .tip{color:#aaa;font-size:12px}
.h3ms-sp .dlg{width:min(740px,94vw);max-height:min(86vh,760px)}
.h3ms-sp .sp-head{display:flex;align-items:center;justify-content:space-between;padding:12px 16px 8px;border-bottom:1px solid #35373e}
.h3ms-sp .sp-head b{font-size:14px;color:#fff}
.h3ms-sp .sp-body{flex:1;overflow:auto;padding:12px 16px;display:flex;flex-direction:column;gap:10px}
.h3ms-sp .sp-lbl{font-size:12px;color:#aeb4c0;margin-bottom:4px;display:flex;align-items:center;justify-content:space-between;gap:8px}
.h3ms-sp textarea{width:100%;min-height:92px;resize:vertical;background:#16171a;color:#eee;border:1px solid #3b3e47;border-radius:7px;padding:8px;font:13px/1.5 sans-serif}
.h3ms-sp textarea:focus,.h3ms-sp input:focus,.h3ms-sp select:focus{border-color:#58b87c;outline:none}
.h3ms-sp .sp-row{display:flex;flex-wrap:wrap;align-items:center;gap:8px}
.h3ms-sp select,.h3ms-sp input[type=text],.h3ms-sp input[type=number]{background:#16171a;color:#eee;border:1px solid #3b3e47;border-radius:6px;padding:4px 8px;font-size:12px}
.h3ms-sp .sp-plan{padding:7px 10px;background:#191b20;border:1px dashed #3d424d;border-radius:6px;font-size:12px;color:#9bd;line-height:1.5}
.h3ms-sp .sp-err{padding:8px 10px;background:rgba(190,55,55,.16);border:1px solid rgba(230,90,90,.45);border-radius:6px;color:#ff9b9b;font-size:12px;white-space:pre-wrap}
.h3ms-sp .sp-note{padding:7px 10px;background:rgba(70,140,95,.16);border:1px solid rgba(90,180,120,.38);border-radius:6px;color:#bde8cb;font-size:12px;white-space:pre-wrap}
.h3ms-sp .sp-res{display:flex;flex-direction:column;gap:8px;padding-top:6px;border-top:1px solid #35373e}
.h3ms-sp .sp-segcard{background:#1b1d22;border:1px solid #353842;border-radius:7px;padding:8px}
.h3ms-sp .sp-segcard textarea{min-height:66px}
.h3ms-sp .sp-mpick{position:fixed;z-index:100005;width:320px;max-height:360px;display:flex;flex-direction:column;background:#1f2024;border:1px solid #4c505c;border-radius:8px;box-shadow:0 10px 30px rgba(0,0,0,.7);overflow:hidden}
.h3ms-sp .sp-mpick input{margin:8px;padding:5px 8px;background:#15161a;color:#eee;border:1px solid #444752;border-radius:6px}
.h3ms-sp .sp-mpick .mlist{overflow:auto;padding:0 4px 6px}
.h3ms-sp .sp-mpick .mitem{padding:5px 9px;border-radius:4px;cursor:pointer;font-size:12px;color:#ddd}
.h3ms-sp .sp-mpick .mitem:hover{background:#343844;color:#fff}
.h3ms-sp .sp-refs{display:flex;flex-wrap:wrap;align-items:center;gap:6px;padding:7px 9px;background:#181a1f;border:1px solid #323640;border-radius:7px}
.h3ms-sp .sp-refs-hdr{width:100%;display:flex;align-items:center;justify-content:space-between;gap:8px;font-size:11px;color:#9da6b5}
.h3ms-sp .sp-rcard{position:relative;display:inline-flex;align-items:center;gap:6px;padding:3px 7px 3px 3px;background:#22252d;border:1px solid #3c4250;border-radius:6px;cursor:pointer;max-width:210px;transition:border-color .12s,background .12s}
.h3ms-sp .sp-rcard:hover{border-color:#58b87c;background:#28312c}
.h3ms-sp .sp-rcard .sp-rthumb{position:relative;width:38px;height:38px;border-radius:4px;overflow:hidden;background:#111;flex:0 0 38px;display:flex;align-items:center;justify-content:center}
.h3ms-sp .sp-rcard .sp-rthumb img{width:100%;height:100%;object-fit:cover;display:block}
.h3ms-sp .sp-rcard .sp-rtag{font-size:11px;font-weight:700;color:#8fd;line-height:1.25}
.h3ms-sp .sp-rcard .sp-rname{font-size:10px;color:#a5aebc;overflow:hidden;text-overflow:ellipsis;white-space:nowrap;max-width:110px}
.h3ms-sp .sp-rcard .sp-rinfo{display:flex;flex-direction:column;min-width:0}
.h3ms-sp .sp-rcard .sp-rzoom{position:absolute;right:1px;bottom:1px;font-size:10px;line-height:1;padding:1px 2px;background:rgba(0,0,0,.72);color:#eee;border-radius:3px;border:none;cursor:zoom-in}
.h3ms-sp .sp-rcard .sp-rvis{display:inline-flex;align-items:center;gap:2px;font-size:10px;color:#9dc;margin-left:2px;cursor:pointer}
.h3ms-sp .sp-rpill{display:inline-flex;align-items:center;gap:5px;padding:4px 8px;background:#22252d;border:1px solid #444b5a;border-radius:6px;cursor:pointer;font-size:12px;color:#dce4f0}
.h3ms-sp .sp-rpill:hover{border-color:#58b87c;background:#28312c;color:#fff}
.h3ms-sp .sp-atmenu{position:fixed;z-index:100006;width:300px;max-height:240px;overflow:auto;background:#1e2026;border:1px solid #525866;border-radius:8px;box-shadow:0 10px 28px rgba(0,0,0,.72);padding:4px}
.h3ms-sp .sp-atitem{display:flex;align-items:center;gap:8px;padding:5px 7px;border-radius:5px;cursor:pointer;font-size:12px;color:#e4e8f0}
.h3ms-sp .sp-atitem:hover,.h3ms-sp .sp-atitem.on{background:#2d4a3a;color:#fff}
.h3ms-sp .sp-atitem img{width:30px;height:30px;border-radius:4px;object-fit:cover;flex:0 0 30px;background:#111}
.h3ms-sp .sp-atitem .atic{width:30px;height:30px;border-radius:4px;background:#2a2e38;display:flex;align-items:center;justify-content:center;flex:0 0 30px;font-size:15px}
.h3ms-sp .sp-atitem .attxt{flex:1;min-width:0;display:flex;flex-direction:column}
.h3ms-sp .sp-atitem .attag{font-weight:700;color:#8fd;font-size:12px}
.h3ms-sp .sp-atitem .atfn{font-size:11px;color:#aab3c2;overflow:hidden;text-overflow:ellipsis;white-space:nowrap}
.h3ve .tool button.ai{background:#2d4a3a!important;border-color:#4fa36a!important;color:#e6fff0!important;font-weight:600}
.h3ve .tool button.ai:hover{background:#3a604b!important}
`;
let cssDone = false;
export function injectCss() {
    if (cssDone) return;
    cssDone = true;
    const s = document.createElement("style");
    s.textContent = CSS;
    document.head.appendChild(s);
}

export function hashText(str) {
    let h = 5381;
    for (let i = 0; i < str.length; i++) h = ((h * 33) ^ str.charCodeAt(i)) >>> 0;
    return h.toString(36);
}

/** 点缩略图弹出的放大预览：图片（滚轮缩放、拖动、双击切换适应/原始大小）、视频播放、音频试听。Esc 或点空白处关闭。 */
export function openViewer(kind, url, title) {
    injectCss();
    const lb = document.createElement("div");
    lb.className = "h3ms-lb";
    const stage = document.createElement("div");
    stage.className = "stage";
    const top = document.createElement("div");
    top.className = "top";
    const name = document.createElement("span");
    name.textContent = title;
    const right = document.createElement("span");
    const tip = document.createElement("span");
    tip.className = "tip";
    const closeBtn = document.createElement("button");
    closeBtn.textContent = "✕ 关闭";
    right.append(tip, closeBtn);
    top.append(name, right);
    lb.append(stage, top);

    let vEl = null; // 视频预览里的 video（键盘用）
    const onKey = (e) => {
        if (e.key === "Escape") { close(); return; }
        if (!vEl || e.ctrlKey || e.metaKey || e.altKey) return;
        const t = e.target;
        if (t && t.tagName === "INPUT" && t.type !== "range") return; // 帧号输入框里打字
        const FPS = 24;
        const f = Math.max(0, Math.floor(vEl.currentTime * FPS + 1e-3));
        const total = Number.isFinite(vEl.duration) ? Math.floor(vEl.duration * FPS + 1e-3) : 0;
        const go = (n) => {
            vEl.pause();
            const hi = total > 0 ? total - 1 : n;
            vEl.currentTime = (Math.max(0, Math.min(hi, n)) + 0.5) / FPS;
        };
        let handled = true;
        if (e.key === "ArrowLeft") go(f - (e.shiftKey ? 10 : 1));
        else if (e.key === "ArrowRight") go(f + (e.shiftKey ? 10 : 1));
        else if (e.key === "Home") go(0);
        else if (e.key === "End") go(total - 1);
        else if (e.key === " " && !(t && (t.tagName === "BUTTON"))) { if (vEl.paused) vEl.play().catch(() => {}); else vEl.pause(); }
        else handled = false;
        if (handled) { e.preventDefault(); e.stopPropagation(); }
    };
    const close = () => {
        document.removeEventListener("keydown", onKey, true);
        lb.querySelectorAll("video,audio").forEach((m) => m.pause?.());
        lb.remove();
    };
    document.addEventListener("keydown", onKey, true);
    closeBtn.addEventListener("click", close);
    lb.addEventListener("mousedown", (e) => {
        if (e.target === lb || e.target === stage) close();
    });

    if (kind === "img") {
        const img = document.createElement("img");
        img.src = url;
        img.draggable = false;
        let scale = 1, tx = 0, ty = 0;
        const apply = () => {
            img.style.transform = `translate(${tx}px,${ty}px) scale(${scale})`;
            tip.textContent = `${Math.round(scale * 100)}%　滚轮缩放 · 拖动平移 · 双击还原`;
        };
        const reset = () => {
            scale = 1; tx = 0; ty = 0; apply();
        };
        img.addEventListener("load", () => {
            tip.dataset.size = `${img.naturalWidth}×${img.naturalHeight}`;
            name.textContent = `${title}　${img.naturalWidth}×${img.naturalHeight}`;
        });
        stage.addEventListener("wheel", (e) => {
            e.preventDefault();
            const r = img.getBoundingClientRect();
            const cx = r.left + r.width / 2, cy = r.top + r.height / 2;
            const f = e.deltaY < 0 ? 1.15 : 1 / 1.15;
            const ns = Math.max(0.1, Math.min(40, scale * f));
            const k = ns / scale;
            tx += (e.clientX - cx) * (1 - k);
            ty += (e.clientY - cy) * (1 - k);
            scale = ns;
            apply();
        }, { passive: false });
        let drag = null;
        img.addEventListener("pointerdown", (e) => {
            drag = { x: e.clientX - tx, y: e.clientY - ty };
            img.classList.add("drag");
            img.setPointerCapture?.(e.pointerId);
        });
        img.addEventListener("pointermove", (e) => {
            if (!drag) return;
            tx = e.clientX - drag.x;
            ty = e.clientY - drag.y;
            apply();
        });
        const end = () => {
            drag = null;
            img.classList.remove("drag");
        };
        img.addEventListener("pointerup", end);
        img.addEventListener("pointercancel", end);
        img.addEventListener("dblclick", () => {
            if (Math.abs(scale - 1) > 0.01) reset();
            else {
                const fit = Math.min(img.clientWidth ? img.naturalWidth / img.clientWidth : 1, 8);
                scale = fit > 1 ? fit : 2;
                tx = 0; ty = 0; apply();
            }
        });
        stage.appendChild(img);
        apply();
    } else if (kind === "vid") {
        const v = document.createElement("video");
        v.src = url;
        v.controls = true;
        v.autoplay = true;
        v.loop = true;
        stage.appendChild(v);
        vEl = v;
        const FPS = 24;
        const fmtTime = (sec) => {
            const m = Math.floor(sec / 60);
            return `${m}:${(sec - m * 60).toFixed(2).padStart(5, "0")}`;
        };
        const jump = document.createElement("input");
        jump.type = "number";
        jump.min = "0";
        jump.placeholder = "跳到帧";
        jump.title = "输入帧号，按回车跳转（24 fps，从 0 数）";
        jump.style.width = "76px";
        right.insertBefore(jump, tip);
        const refresh = () => {
            tip.textContent = `第 ${Math.max(0, Math.floor(v.currentTime * FPS + 1e-3))} 帧 · ${fmtTime(v.currentTime)}　← → 逐帧（Shift 10 帧）· 空格 播放/暂停 · Home/End`;
        };
        v.addEventListener("timeupdate", refresh);
        v.addEventListener("seeked", refresh);
        v.addEventListener("loadedmetadata", refresh);
        if (typeof v.requestVideoFrameCallback === "function") {
            const tick = () => { refresh(); v.requestVideoFrameCallback(tick); };
            v.requestVideoFrameCallback(tick);
        }
        jump.addEventListener("keydown", (e) => {
            if (e.key !== "Enter") return;
            const n = parseInt(jump.value, 10);
            if (!Number.isFinite(n)) return;
            v.pause();
            v.currentTime = (Math.max(0, n) + 0.5) / FPS;
        });
        refresh();
    } else {
        const box = document.createElement("div");
        box.className = "au";
        const a = document.createElement("audio");
        a.src = url;
        a.controls = true;
        a.autoplay = true;
        box.append(document.createTextNode("🎵 " + title), document.createElement("br"), a);
        stage.appendChild(box);
    }
    document.body.appendChild(lb);
    return lb;
}

export function el(tag, props = {}, children = []) {
    const e = document.createElement(tag);
    for (const [k, v] of Object.entries(props)) {
        if (k === "class") e.className = v;
        else if (k === "text") e.textContent = v;
        else if (k.startsWith("on")) e.addEventListener(k.slice(2), v);
        else if (v !== undefined && v !== null && v !== false) e.setAttribute(k, v === true ? "" : v);
    }
    for (const c of [].concat(children)) if (c) e.appendChild(typeof c === "string" ? document.createTextNode(c) : c);
    return e;
}

export function parseMediaRef(rel) {
    let raw = String(rel || "").replace(/\\/g, "/").trim();
    let type = "input";
    const m = /^(.*?)\s+\[(input|output)\]$/i.exec(raw);
    if (m) {
        raw = m[1].trim();
        type = m[2].toLowerCase();
    }
    raw = raw.replace(/^\/+/, "");
    const i = raw.lastIndexOf("/");
    return i < 0
        ? { path: raw, subfolder: "", filename: raw, type }
        : { path: raw, subfolder: raw.slice(0, i), filename: raw.slice(i + 1), type };
}
export function splitPath(rel) {
    const { subfolder, filename, type, path } = parseMediaRef(rel);
    return { subfolder, filename, type, path };
}
export function viewUrl(rel) {
    const { subfolder, filename, type } = parseMediaRef(rel);
    const p = new URLSearchParams({ filename, type });
    if (subfolder) p.set("subfolder", subfolder);
    return api.apiURL(`/view?${p.toString()}`);
}
export async function uploadFile(file) {
    const body = new FormData();
    body.append("file", file);
    const resp = await api.fetchApi("/h3/upload", { method: "POST", body });
    if (resp.status !== 404) {
        const j = await resp.json().catch(() => null);
        if (resp.ok && j?.ok && j.value) return j.value;
        throw new Error(j?.error || `上传失败：HTTP ${resp.status}`);
    }
    const fb = new FormData();
    fb.append("image", file);
    fb.append("type", "input");
    fb.append("overwrite", "false");
    const r2 = await api.fetchApi("/upload/image", { method: "POST", body: fb });
    if (r2.status !== 200) throw new Error(`上传失败：HTTP ${r2.status}`);
    const j2 = await r2.json();
    return (j2.subfolder ? `${j2.subfolder}/` : "") + j2.name;
}

const _pkPrefs = { source: "all", sort: "newest", view: "grid" };
function fmtDurSec(s) {
    if (!Number.isFinite(s) || s <= 0) return "";
    const m = Math.floor(s / 60);
    const sec = Math.floor(s % 60);
    return m > 0 ? `${m}:${String(sec).padStart(2, "0")}` : `${s.toFixed(1)}s`;
}
function fmtBytes(n) {
    if (!Number.isFinite(n) || n <= 0) return "";
    if (n < 1024) return `${n} B`;
    if (n < 1048576) return `${(n / 1024).toFixed(1)} KB`;
    return `${(n / 1048576).toFixed(1)} MB`;
}

/** 官方 Nodes 2.0 风格素材库弹窗（全部 / 已导入 / 已生成 + 子文件夹分类树 + 去重上传），支持 img / vid / aud，单选或最多 maxCount 个多选。 */
export function openMediaPicker({ kind = "img", multiple = false, maxCount = 1, current = "", title = "" } = {}) {
    injectCss();
    const K = KINDS[kind] || KINDS.img;
    const maxSel = multiple ? Math.max(1, Number(maxCount) || 1) : 1;
    const curRef = current ? String(current).trim() : "";
    let allItems = [];
    let loading = true;
    let errText = "";
    let statusMsg = "";
    let query = "";
    let source = _pkPrefs.source;
    let sortMode = _pkPrefs.sort;
    let viewMode = _pkPrefs.view;
    let selected = [];
    let selectedFolder = { source: "all", dir: null };
    const expandedDirs = new Set();
    let expandedInited = false;
    let vidObserver = null;
    let playingAudio = null;
    let playingBtn = null;

    return new Promise((resolve) => {
        let done = false;
        const finish = (vals) => {
            if (done) return;
            done = true;
            document.removeEventListener("keydown", onKey, true);
            if (vidObserver) {
                try { vidObserver.disconnect(); } catch (_) {}
                vidObserver = null;
            }
            if (playingAudio) {
                try { playingAudio.pause(); } catch (_) {}
                playingAudio = null;
            }
            overlay.remove();
            resolve(vals);
        };

        const overlay = el("div", { class: "h3ms-pk" });
        const dlg = el("div", { class: "dlg" });
        const dropHint = el("div", { class: "pk-drop", text: `松开即可上传${K.cn}（自动去重）` });

        // ---- 顶栏：全部 / 已导入 / 已生成 + 上传
        const tabBtns = {};
        const setTab = (key) => {
            source = key;
            _pkPrefs.source = key;
            if (selectedFolder.dir !== null && source !== "all" && selectedFolder.source !== source) {
                selectedFolder = { source: "all", dir: null };
            }
            Object.entries(tabBtns).forEach(([k2, el2]) => el2.classList.toggle("on", k2 === source));
        };
        const tabsBox = el("div", { class: "pk-tabs" });
        for (const [key, label] of [["all", "全部"], ["input", "已导入"], ["output", "已生成"]]) {
            const b = el("button", {
                class: "pk-tab" + (source === key ? " on" : ""),
                text: label,
                onclick: () => {
                    setTab(key);
                    renderFolderTree();
                    renderList();
                },
            });
            tabBtns[key] = b;
            tabsBox.appendChild(b);
        }

        const fileInp = el("input", { type: "file", accept: K.accept, style: "display:none" });
        if (multiple) fileInp.setAttribute("multiple", "multiple");
        const upIcon = document.createElementNS("http://www.w3.org/2000/svg", "svg");
        upIcon.setAttribute("width", "15");
        upIcon.setAttribute("height", "15");
        upIcon.setAttribute("viewBox", "0 0 24 24");
        upIcon.setAttribute("fill", "none");
        upIcon.setAttribute("stroke", "currentColor");
        upIcon.setAttribute("stroke-width", "2");
        upIcon.innerHTML = '<path d="M3 7a2 2 0 0 1 2-2h4l2 2h8a2 2 0 0 1 2 2v8a2 2 0 0 1-2 2H5a2 2 0 0 1-2-2z"/><path d="M12 11v6m-2.5-3.5L12 11l2.5 2.5"/>';
        const upBtn = el("button", { class: "pk-up", title: "从电脑上传（内容相同自动复用已有文件，不重复占用空间）", onclick: () => fileInp.click() }, [
            upIcon,
            el("span", { text: "上传" }),
        ]);

        const handleUploadFiles = async (fileList) => {
            const files = [...(fileList || [])];
            if (!files.length) return;
            upBtn.disabled = true;
            const added = [];
            let reusedCount = 0;
            try {
                for (const f of files) {
                    try {
                        const res = await (async () => {
                            const body = new FormData();
                            body.append("file", f);
                            const resp = await api.fetchApi("/h3/upload", { method: "POST", body });
                            if (resp.status !== 404) {
                                const j = await resp.json().catch(() => null);
                                if (resp.ok && j?.ok && j.value) return { value: j.value, reused: !!j.reused };
                                throw new Error(j?.error || `上传失败：HTTP ${resp.status}`);
                            }
                            return { value: await uploadFile(f), reused: false };
                        })();
                        added.push(res.value);
                        if (res.reused) reusedCount++;
                    } catch (err) {
                        alert(`${f.name}：${err.message}`);
                    }
                }
            } finally {
                upBtn.disabled = false;
            }
            if (!added.length) return;
            if (!multiple) {
                finish([added[0]]);
                return;
            }
            if (!selected.length) {
                finish(added.slice(0, maxSel));
                return;
            }
            for (const v of added) {
                if (!selected.includes(v) && selected.length < maxSel) selected.push(v);
            }
            statusMsg = reusedCount ? `已复用 ${reusedCount} 个已有相同文件` : `已上传 ${added.length} 个文件`;
            await fetchMedia();
        };
        fileInp.addEventListener("change", () => {
            const files = [...(fileInp.files || [])];
            fileInp.value = "";
            handleUploadFiles(files);
        });

        // ---- 工具栏：搜索 + 排序 + 刷新 + 视图切换
        const searchInp = el("input", { type: "text", placeholder: "搜索 ..." });
        const clrBtn = el("button", { class: "clr", text: "✕", title: "清空搜索", style: "display:none", onclick: () => {
            query = "";
            searchInp.value = "";
            clrBtn.style.display = "none";
            renderList();
            searchInp.focus();
        } });
        searchInp.addEventListener("input", () => {
            query = searchInp.value.trim().toLowerCase();
            clrBtn.style.display = query ? "" : "none";
            renderList();
        });
        const sortTitle = () => (sortMode === "newest" ? "排序：最新优先（点击切换）" : sortMode === "oldest" ? "排序：最早优先（点击切换）" : "排序：按文件名（点击切换）");
        const sortIcon = () => (sortMode === "newest" ? "↓↑" : sortMode === "oldest" ? "↑↓" : "AZ");
        const sortBtn = el("button", { class: "pk-ibtn", text: sortIcon(), title: sortTitle(), onclick: () => {
            sortMode = sortMode === "newest" ? "name" : sortMode === "name" ? "oldest" : "newest";
            _pkPrefs.sort = sortMode;
            sortBtn.textContent = sortIcon();
            sortBtn.title = sortTitle();
            renderList();
        } });
        const refBtn = el("button", { class: "pk-ibtn", text: "↻", title: "刷新素材列表", onclick: () => fetchMedia() });
        const listBtn = el("button", { class: "pk-vbtn" + (viewMode === "list" ? " on" : ""), text: "☰", title: "列表视图" });
        const gridBtn = el("button", { class: "pk-vbtn" + (viewMode === "grid" ? " on" : ""), text: "⊞", title: "网格视图" });
        const setView = (vm) => {
            viewMode = vm;
            _pkPrefs.view = vm;
            listBtn.classList.toggle("on", vm === "list");
            gridBtn.classList.toggle("on", vm === "grid");
            renderList();
        };
        listBtn.addEventListener("click", () => setView("list"));
        gridBtn.addEventListener("click", () => setView("grid"));

        const sideBox = el("div", { class: "pk-side" });
        const crumbBox = el("div", { class: "pk-crumb", style: "display:none" });
        const bodyBox = el("div", { class: "pk-body" });
        const mainBox = el("div", { class: "pk-main" }, [
            sideBox,
            el("div", { class: "pk-right" }, [crumbBox, bodyBox]),
        ]);
        const footInfo = el("div", { class: "pk-finfo" });
        const okBtn = el("button", { class: "pk-btn pri", text: "确认添加", onclick: () => { if (selected.length) finish([...selected]); } });
        const cancelBtn = el("button", { class: "pk-btn", text: "取消", onclick: () => finish(null) });
        const footBox = el("div", { class: "pk-foot" }, [
            footInfo,
            el("div", { class: "pk-facts" }, [cancelBtn, multiple ? okBtn : null]),
        ]);

        const updateFoot = (shownCount) => {
            if (multiple) {
                footInfo.textContent = statusMsg || `共 ${shownCount} 个可用 · 已选 ${selected.length}/${maxSel}（点击勾选，双击直接添加）`;
                okBtn.disabled = selected.length === 0;
                okBtn.textContent = selected.length ? `确认添加 (${selected.length})` : "确认添加";
            } else {
                footInfo.textContent = statusMsg || (title ? `${title} · 共 ${shownCount} 个可用（点击即选中，可直接拖入文件上传）` : `共 ${shownCount} 个可用（点击即选中）`);
            }
        };

        const buildTreeForSource = (items, src) => {
            const root = { rootCount: 0, totalCount: 0, children: new Map() };
            for (const it of items) {
                if (it.source !== src) continue;
                root.totalCount++;
                const sub = String(it.subfolder || "").trim();
                if (!sub) {
                    root.rootCount++;
                    continue;
                }
                const parts = sub.split("/").filter(Boolean);
                let cur = root;
                let acc = "";
                for (let i = 0; i < parts.length; i++) {
                    const seg = parts[i];
                    acc = acc ? `${acc}/${seg}` : seg;
                    let child = cur.children.get(seg);
                    if (!child) {
                        child = { path: acc, name: seg, directCount: 0, totalCount: 0, children: new Map() };
                        cur.children.set(seg, child);
                    }
                    child.totalCount++;
                    if (i === parts.length - 1) child.directCount++;
                    cur = child;
                }
            }
            return root;
        };

        const renderFolderTree = () => {
            sideBox.textContent = "";
            if (loading || errText) return;
            const totalInTab = source === "all"
                ? allItems.length
                : allItems.filter((it) => it.source === source).length;
            const allRow = el("div", {
                class: "pk-fnode" + (selectedFolder.dir === null ? " on" : ""),
                title: "显示当前分类下的全部文件",
                onclick: () => {
                    selectedFolder = { source: "all", dir: null };
                    renderFolderTree();
                    renderList();
                },
            }, [
                el("span", { class: "pk-ftog" }),
                el("span", { text: "📁" }),
                el("span", { class: "pk-fname", text: "全部目录" }),
                el("span", { class: "pk-fcnt", text: String(totalInTab) }),
            ]);
            sideBox.appendChild(allRow);

            const sources = source === "all" ? ["input", "output"] : [source];
            const renderNode = (src, node, depth) => {
                const key = `${src}:${node.path}`;
                const hasKids = node.children.size > 0;
                const isExp = expandedDirs.has(key);
                const isOn = selectedFolder.source === src && selectedFolder.dir === node.path;
                const tog = el("span", {
                    class: "pk-ftog",
                    text: hasKids ? (isExp ? "▾" : "▸") : "",
                    onclick: hasKids ? (e) => {
                        e.stopPropagation();
                        if (expandedDirs.has(key)) expandedDirs.delete(key);
                        else expandedDirs.add(key);
                        renderFolderTree();
                    } : null,
                });
                const row = el("div", {
                    class: "pk-fnode" + (isOn ? " on" : ""),
                    style: `padding-left:${8 + depth * 12}px`,
                    title: `${src === "output" ? "已生成" : "已导入"} / ${node.path}（${node.totalCount}）`,
                    onclick: () => {
                        selectedFolder = { source: src, dir: node.path };
                        renderFolderTree();
                        renderList();
                    },
                }, [
                    tog,
                    el("span", { text: "📁" }),
                    el("span", { class: "pk-fname", text: node.name }),
                    el("span", { class: "pk-fcnt", text: String(node.totalCount) }),
                ]);
                sideBox.appendChild(row);
                if (hasKids && isExp) {
                    const kids = [...node.children.values()].sort((a, b) => a.name.localeCompare(b.name, "zh-CN", { numeric: true }));
                    for (const ch of kids) renderNode(src, ch, depth + 1);
                }
            };

            for (const src of sources) {
                const tree = buildTreeForSource(allItems, src);
                if (!tree.totalCount) continue;
                if (source === "all") {
                    sideBox.appendChild(el("div", { class: "pk-sgrp", text: src === "input" ? "已导入" : "已生成" }));
                }
                if (tree.rootCount > 0) {
                    const isOn = selectedFolder.source === src && selectedFolder.dir === "";
                    sideBox.appendChild(el("div", {
                        class: "pk-fnode" + (isOn ? " on" : ""),
                        style: "padding-left:8px",
                        title: `${src === "output" ? "已生成" : "已导入"}根目录（${tree.rootCount}）`,
                        onclick: () => {
                            selectedFolder = { source: src, dir: "" };
                            renderFolderTree();
                            renderList();
                        },
                    }, [
                        el("span", { class: "pk-ftog" }),
                        el("span", { text: "📂" }),
                        el("span", { class: "pk-fname", text: "根目录" }),
                        el("span", { class: "pk-fcnt", text: String(tree.rootCount) }),
                    ]));
                }
                const topKids = [...tree.children.values()].sort((a, b) => a.name.localeCompare(b.name, "zh-CN", { numeric: true }));
                for (const ch of topKids) renderNode(src, ch, 0);
            }
        };

        const renderCrumb = () => {
            crumbBox.textContent = "";
            if (selectedFolder.dir === null) {
                crumbBox.style.display = "none";
                return;
            }
            crumbBox.style.display = "";
            const srcLabel = selectedFolder.source === "output" ? "已生成" : "已导入";
            crumbBox.appendChild(el("span", {
                class: "pk-cseg",
                text: srcLabel,
                onclick: () => {
                    setTab(selectedFolder.source);
                    selectedFolder = { source: "all", dir: null };
                    renderFolderTree();
                    renderList();
                },
            }));
            if (selectedFolder.dir === "") {
                crumbBox.appendChild(el("span", { class: "pk-csep", text: "/" }));
                crumbBox.appendChild(el("span", { class: "pk-cseg", text: "根目录" }));
            } else {
                const parts = selectedFolder.dir.split("/").filter(Boolean);
                let acc = "";
                for (const seg of parts) {
                    acc = acc ? `${acc}/${seg}` : seg;
                    const targetDir = acc;
                    crumbBox.appendChild(el("span", { class: "pk-csep", text: "/" }));
                    crumbBox.appendChild(el("span", {
                        class: "pk-cseg",
                        text: seg,
                        onclick: () => {
                            selectedFolder = { source: selectedFolder.source, dir: targetDir };
                            renderFolderTree();
                            renderList();
                        },
                    }));
                }
            }
            crumbBox.appendChild(el("button", {
                class: "pk-call",
                text: "返回全部",
                onclick: () => {
                    selectedFolder = { source: "all", dir: null };
                    renderFolderTree();
                    renderList();
                },
            }));
        };

        const filteredItems = () => {
            let arr = allItems.filter((it) => {
                if (source !== "all" && it.source !== source) return false;
                if (selectedFolder.dir !== null) {
                    if (it.source !== selectedFolder.source) return false;
                    const sub = it.subfolder || "";
                    if (selectedFolder.dir === "") {
                        if (sub) return false;
                    } else if (sub !== selectedFolder.dir && !sub.startsWith(selectedFolder.dir + "/")) {
                        return false;
                    }
                }
                if (query) {
                    const hay = `${it.name} ${it.rel}`.toLowerCase();
                    if (!hay.includes(query)) return false;
                }
                return true;
            });
            arr = arr.slice();
            if (sortMode === "oldest") arr.sort((a, b) => a.mtime - b.mtime || a.name.localeCompare(b.name));
            else if (sortMode === "name") arr.sort((a, b) => a.name.localeCompare(b.name, "zh-CN"));
            else arr.sort((a, b) => b.mtime - a.mtime || a.name.localeCompare(b.name));
            return arr;
        };

        const toggleAudio = (it, btn) => {
            if (playingAudio && playingBtn === btn) {
                playingAudio.pause();
                playingAudio = null;
                btn.textContent = "▶";
                playingBtn = null;
                return;
            }
            if (playingAudio) {
                try { playingAudio.pause(); } catch (_) {}
                if (playingBtn) playingBtn.textContent = "▶";
            }
            const a = new Audio(viewUrl(it.value));
            playingAudio = a;
            playingBtn = btn;
            btn.textContent = "⏹";
            a.addEventListener("ended", () => {
                if (playingBtn === btn) btn.textContent = "▶";
                if (playingAudio === a) { playingAudio = null; playingBtn = null; }
            });
            a.play().catch(() => { btn.textContent = "▶"; });
        };

        const isSel = (it) => (multiple ? selected.includes(it.value) : curRef && it.value === curRef);
        const onItemClick = (it, itemEl) => {
            if (!multiple) {
                finish([it.value]);
                return;
            }
            const idx = selected.indexOf(it.value);
            if (idx >= 0) selected.splice(idx, 1);
            else {
                if (selected.length >= maxSel) {
                    statusMsg = `最多选择 ${maxSel} 个`;
                    updateFoot(filteredItems().length);
                    return;
                }
                selected.push(it.value);
            }
            statusMsg = "";
            if (itemEl) itemEl.classList.toggle("sel", selected.includes(it.value));
            updateFoot(filteredItems().length);
        };

        const resetVidObserver = () => {
            if (vidObserver) {
                try { vidObserver.disconnect(); } catch (_) {}
                vidObserver = null;
            }
            if (kind !== "vid" || typeof IntersectionObserver === "undefined") return;
            vidObserver = new IntersectionObserver((entries) => {
                for (const ent of entries) {
                    if (!ent.isIntersecting) continue;
                    const v = ent.target;
                    const ds = v.dataset?.src;
                    if (ds && !v.getAttribute("src")) v.src = ds;
                    vidObserver.unobserve(v);
                }
            }, { root: bodyBox, rootMargin: "200px" });
        };

        const renderThumb = (it, metaEl, isRow) => {
            const url = viewUrl(it.value);
            if (kind === "img") {
                const img = el("img", { src: url, alt: it.name, loading: "lazy" });
                img.addEventListener("load", () => {
                    if (!it.w && img.naturalWidth) {
                        it.w = img.naturalWidth;
                        it.h = img.naturalHeight;
                        if (metaEl) metaEl.textContent = isRow ? `${it.w} × ${it.h}` : `${it.w} × ${it.h}`;
                    }
                });
                return img;
            }
            if (kind === "vid") {
                const v = el("video", { muted: "muted", preload: "metadata" });
                const srcUrl = `${url}#t=0.1`;
                if (vidObserver) {
                    v.dataset.src = srcUrl;
                    vidObserver.observe(v);
                } else {
                    v.src = srcUrl;
                }
                v.addEventListener("loadedmetadata", () => {
                    const parts = [];
                    if (v.videoWidth && v.videoHeight) parts.push(`${v.videoWidth}×${v.videoHeight}`);
                    const ds = fmtDurSec(v.duration);
                    if (ds) parts.push(ds);
                    it._meta = parts.join(" · ");
                    if (metaEl && it._meta) metaEl.textContent = it._meta;
                });
                return v;
            }
            return el("span", { text: "🎵", style: isRow ? "font-size:20px" : "font-size:32px" });
        };

        const renderList = () => {
            resetVidObserver();
            renderCrumb();
            bodyBox.textContent = "";
            if (loading) {
                bodyBox.appendChild(el("div", { class: "pk-empty", text: "加载素材中…" }));
                updateFoot(0);
                return;
            }
            if (errText) {
                bodyBox.appendChild(el("div", { class: "pk-empty", text: `加载失败：${errText}` }));
                updateFoot(0);
                return;
            }
            const items = filteredItems();
            updateFoot(items.length);
            if (!items.length) {
                const emptyEl = el("div", { class: "pk-empty" }, [
                    el("div", { text: query ? "没有匹配的素材，试试清空搜索或点右上角「上传」。" : "当前目录下还没有素材，点右上角「上传」或拖入文件即可导入。" }),
                ]);
                if (selectedFolder.dir !== null && query) {
                    emptyEl.appendChild(el("button", {
                        class: "pk-ebtn",
                        text: "在全部目录中搜索",
                        onclick: () => {
                            selectedFolder = { source: "all", dir: null };
                            renderFolderTree();
                            renderList();
                        },
                    }));
                }
                bodyBox.appendChild(emptyEl);
                return;
            }
            if (viewMode === "list") {
                const list = el("div", { class: "pk-list" });
                for (const it of items) {
                    const metaText = it.w && it.h ? `${it.w} × ${it.h}` : it._meta || fmtBytes(it.size);
                    const metaSpan = el("span", { text: metaText });
                    const row = el("div", {
                        class: "pk-row" + (isSel(it) ? " sel" : ""),
                        title: `${it.rel}（${it.source === "output" ? "已生成" : "已导入"}）`,
                        onclick: () => onItemClick(it, row),
                    });
                    if (multiple) row.addEventListener("dblclick", () => finish([it.value]));
                    const rt = el("div", { class: "pk-rthumb" }, [renderThumb(it, metaSpan, true)]);
                    const info = el("div", { class: "pk-rinfo" }, [
                        el("div", { class: "pk-rname", text: it.subfolder ? `${it.subfolder}/${it.name}` : it.name }),
                        el("div", { class: "pk-rmeta" }, [
                            el("span", { text: it.source === "output" ? "已生成" : "已导入", style: it.source === "output" ? "color:#8fd" : "color:#9ab" }),
                            metaSpan,
                        ]),
                    ]);
                    row.append(rt, info);
                    if (kind === "aud") {
                        const pb = el("button", { class: "pk-play", text: "▶", title: "试听", onclick: (e) => { e.stopPropagation(); toggleAudio(it, pb); } });
                        row.appendChild(pb);
                    }
                    row.appendChild(el("button", {
                        class: "pk-zoom",
                        style: "position:static;opacity:1",
                        text: "🔍",
                        title: "放大预览",
                        onclick: (e) => { e.stopPropagation(); openViewer(kind, viewUrl(it.value), it.name); },
                    }));
                    list.appendChild(row);
                }
                bodyBox.appendChild(list);
                return;
            }
            const grid = el("div", { class: "pk-grid" });
            for (const it of items) {
                const metaText = it.w && it.h ? `${it.w} × ${it.h}` : it._meta || fmtBytes(it.size);
                const metaEl = el("div", { class: "pk-meta", text: metaText });
                const thumbChildren = [
                    renderThumb(it, metaEl, false),
                    el("span", { class: "pk-chk", text: "✓" }),
                    it.source === "output" ? el("span", { class: "pk-src", text: "已生成" }) : null,
                ];
                if (kind === "aud") {
                    const pb = el("button", {
                        class: "pk-play",
                        text: "▶",
                        title: "试听",
                        style: "position:absolute;left:5px;bottom:5px",
                        onclick: (e) => { e.stopPropagation(); toggleAudio(it, pb); },
                    });
                    thumbChildren.push(pb);
                }
                thumbChildren.push(el("button", {
                    class: "pk-zoom",
                    text: "🔍",
                    title: "放大预览",
                    onclick: (e) => { e.stopPropagation(); openViewer(kind, viewUrl(it.value), it.name); },
                }));
                const cardEl = el("div", {
                    class: "pk-card" + (isSel(it) ? " sel" : ""),
                    title: `${it.rel}（${it.source === "output" ? "已生成" : "已导入"}）`,
                    onclick: () => onItemClick(it, cardEl),
                }, [
                    el("div", { class: "pk-thumb" }, thumbChildren),
                    el("div", { class: "pk-name", text: it.name }),
                    metaEl,
                    it.subfolder ? el("div", { class: "pk-sub", text: it.subfolder, title: it.subfolder }) : null,
                ]);
                if (multiple) cardEl.addEventListener("dblclick", () => finish([it.value]));
                grid.appendChild(cardEl);
            }
            bodyBox.appendChild(grid);
        };

        const fetchMedia = async () => {
            loading = true;
            errText = "";
            renderFolderTree();
            renderList();
            try {
                const r = await api.fetchApi(`/h3/media?kind=${encodeURIComponent(kind)}`);
                if (!r.ok) throw new Error(`HTTP ${r.status}`);
                const j = await r.json();
                if (!j?.ok) throw new Error(j?.error || "未知错误");
                allItems = Array.isArray(j.items) ? j.items : [];
                if (!expandedInited) {
                    expandedInited = true;
                    for (const src of ["input", "output"]) {
                        const tree = buildTreeForSource(allItems, src);
                        for (const ch of tree.children.values()) expandedDirs.add(`${src}:${ch.path}`);
                    }
                }
            } catch (err) {
                errText = err?.message || String(err);
            } finally {
                loading = false;
                renderFolderTree();
                renderList();
            }
        };

        // ---- 拖拽本地文件直接上传
        let dragDepth = 0;
        dlg.addEventListener("dragenter", (e) => {
            if (!e.dataTransfer?.types?.includes("Files")) return;
            e.preventDefault();
            dragDepth++;
            dlg.classList.add("dragging");
        });
        dlg.addEventListener("dragover", (e) => {
            if (!e.dataTransfer?.types?.includes("Files")) return;
            e.preventDefault();
        });
        dlg.addEventListener("dragleave", () => {
            dragDepth = Math.max(0, dragDepth - 1);
            if (!dragDepth) dlg.classList.remove("dragging");
        });
        dlg.addEventListener("drop", (e) => {
            e.preventDefault();
            dragDepth = 0;
            dlg.classList.remove("dragging");
            if (e.dataTransfer?.files?.length) handleUploadFiles(e.dataTransfer.files);
        });

        const onKey = (e) => {
            if (e.key === "Escape") {
                if (document.querySelector(".h3ms-lb")) return;
                e.preventDefault();
                e.stopPropagation();
                finish(null);
            }
        };
        document.addEventListener("keydown", onKey, true);
        overlay.addEventListener("mousedown", (e) => {
            if (e.target === overlay) finish(null);
        });
        overlay.addEventListener("wheel", (e) => e.stopPropagation());
        overlay.addEventListener("pointerdown", (e) => e.stopPropagation());

        dlg.append(
            dropHint,
            el("div", { class: "pk-top" }, [tabsBox, upBtn, fileInp]),
            el("div", { class: "pk-bar" }, [
                el("div", { class: "pk-search" }, [
                    el("span", { text: "🔍", style: "opacity:.65;font-size:12px" }),
                    searchInp,
                    clrBtn,
                ]),
                sortBtn,
                refBtn,
                el("div", { class: "pk-vgrp" }, [listBtn, gridBtn]),
            ]),
            mainBox,
            footBox,
        );
        overlay.appendChild(dlg);
        document.body.appendChild(overlay);
        fetchMedia();
        setTimeout(() => searchInp.focus(), 0);
    });
}

const _AI_SPLIT_PREF_KEY = "h3ms_ai_split_prefs";
function _loadSplitPrefs() {
    try {
        const raw = localStorage.getItem(_AI_SPLIT_PREF_KEY);
        const o = raw ? JSON.parse(raw) : {};
        return o && typeof o === "object" ? o : {};
    } catch (_) {
        return {};
    }
}
function _saveSplitPrefs(patch) {
    try {
        const cur = { ..._loadSplitPrefs(), ...patch };
        localStorage.setItem(_AI_SPLIT_PREF_KEY, JSON.stringify(cur));
    } catch (_) {}
}

/** 根据目标总时长与段数，按 H3 17k+5 网格预演每段的真实帧数与重叠时间窗（与后端 synth_plan 完全一致）。
 *  startIndex > 0 且 startPos > 0 时表示「追加到末尾」的新段，首段起同样按衔接方式带 head 重叠帧。 */
function previewSynthSplitPlan(totalSecRaw, nRaw, joinMode, headFrames, startIndex = 0, startPos = 0) {
    const N = Math.max(1, Math.min(SEG_PROMPT_MAX, parseInt(nRaw, 10) || 1));
    const totalSec = Math.max(2, Math.min(180, Number(totalSecRaw) || 15));
    const totalWant = Math.max(N * 22, Math.round(totalSec * VE_FPS));
    const perDeliv = Math.max(17, Math.round(totalWant / N));
    const effJoin = (joinMode === "复制" || joinMode === "引导") ? joinMode : "硬切";
    const effHead = snapHead(headFrames);
    const plan = [];
    let pos = Math.max(0, Math.round(Number(startPos) || 0));
    for (let i = 0; i < N; i++) {
        const gIdx = startIndex + i;
        const hard = (gIdx === 0) || (effJoin === "硬切");
        const h = hard ? 0 : effHead;
        const off = h === 0 ? 5 : 0;
        const minD = h === 0 ? 22 : 17;
        const rawDeliv = Math.max(minD, off + Math.round((perDeliv - off) / 17) * 17);
        const sampled = snapSampledFrames(h + rawDeliv, h);
        const delivered = sampled - h;
        plan.push({
            index: gIdx,
            head: h,
            delivered,
            sampled,
            story_start: pos,
            story_end: pos + delivered,
            join: hard ? "硬切" : effJoin,
            tail_cut: 0,
        });
        pos += delivered;
    }
    return { plan, total: pos };
}

/** 为任意文本框绑定 @ 呼出当前时间轴素材（图片/视频/音频）缩略图联想菜单。 */
function attachInlineAtMention(ta, getItems, onAfterInsert) {
    if (!ta || ta.__h3AtBound) return;
    ta.__h3AtBound = true;
    let menuEl = null;
    let stAt = null;
    const closeMenu = () => {
        if (menuEl) { menuEl.remove(); menuEl = null; }
        stAt = null;
    };
    const applyPick = (it) => {
        if (!stAt || !it) return;
        const { startPos, endPos } = stAt;
        closeMenu();
        ta.value = ta.value.slice(0, startPos) + it.tag + ta.value.slice(endPos);
        const pos = startPos + it.tag.length;
        ta.selectionStart = ta.selectionEnd = pos;
        ta.focus();
        ta.dispatchEvent(new Event("input"));
        onAfterInsert?.();
    };
    const renderMenu = () => {
        if (!stAt || !stAt.items.length) { closeMenu(); return; }
        if (!menuEl) {
            menuEl = el("div", { class: "h3ms-sp" });
            Object.assign(menuEl.style, { position: "fixed", inset: "auto", zIndex: "100006", background: "transparent", pointerEvents: "auto" });
            const inner = el("div", { class: "sp-atmenu", style: "position:static" });
            menuEl.appendChild(inner);
            document.body.appendChild(menuEl);
        }
        const inner = menuEl.firstChild;
        const r = ta.getBoundingClientRect();
        menuEl.style.left = `${Math.max(10, Math.min(r.left + 8, window.innerWidth - 315))}px`;
        const belowY = r.bottom + 4;
        const aboveY = Math.max(10, r.top - 246);
        menuEl.style.top = `${belowY + 220 < window.innerHeight ? belowY : aboveY}px`;
        inner.textContent = "";
        stAt.items.forEach((it, idx) => {
            const iconEl = it.kind === "img"
                ? el("img", { src: viewUrl(it.file), alt: "" })
                : el("div", { class: "atic", text: it.kind === "vid" ? "🎬" : "🎵" });
            inner.appendChild(el("div", {
                class: "sp-atitem" + (idx === stAt.selIdx ? " on" : ""),
                onmousedown: (ev) => { ev.preventDefault(); applyPick(it); },
            }, [
                iconEl,
                el("div", { class: "attxt" }, [
                    el("span", { class: "attag", text: `${it.label}  ${it.tag}` }),
                    el("span", { class: "atfn", text: it.name }),
                ]),
            ]));
        });
    };
    const onDocDown = (e) => {
        if (!ta.isConnected) { closeMenu(); document.removeEventListener("mousedown", onDocDown, true); return; }
        if (menuEl && !menuEl.contains(e.target) && e.target !== ta) closeMenu();
    };
    document.addEventListener("mousedown", onDocDown, true);
    ta.addEventListener("input", () => {
        const items = getItems() || [];
        if (!items.length) { closeMenu(); return; }
        const pos = ta.selectionStart ?? 0;
        const before = ta.value.slice(0, pos);
        const m = /(?:^|[\s，。！？,.;:：；(（\[【])@([^\s@<>]{0,16})$/.exec(before);
        if (!m) { closeMenu(); return; }
        const q = m[1].trim().toLowerCase();
        const atIdx = before.length - m[1].length - 1;
        const hits = items.filter((it) => !q || `${it.label} ${it.tag} ${it.name}`.toLowerCase().includes(q));
        if (!hits.length) { closeMenu(); return; }
        stAt = { startPos: atIdx, endPos: pos, items: hits, selIdx: 0 };
        renderMenu();
    });
    ta.addEventListener("keydown", (e) => {
        if (!stAt) return;
        if (e.key === "ArrowDown") {
            e.preventDefault();
            stAt.selIdx = (stAt.selIdx + 1) % stAt.items.length;
            renderMenu();
        } else if (e.key === "ArrowUp") {
            e.preventDefault();
            stAt.selIdx = (stAt.selIdx - 1 + stAt.items.length) % stAt.items.length;
            renderMenu();
        } else if (e.key === "Enter" || e.key === "Tab") {
            e.preventDefault();
            applyPick(stAt.items[stAt.selIdx]);
        } else if (e.key === "Escape") {
            e.preventDefault();
            e.stopPropagation();
            closeMenu();
        }
    });
}

/** 从当前时间轴提取所有可用素材（与后端 <Picture N> / <Video N> / <Audio N> 编号保持一致）。 */
function collectSplitMedia(st, genMode, activeSeg = 0) {
    const images = [];
    const videos = [];
    const audios = [];
    const pickFile = (tr, prefIdx) => {
        if (!Array.isArray(tr) || !tr.length) return "";
        const hit = tr.find((c) => c?.file && c.a <= prefIdx && prefIdx <= c.b);
        return (hit?.file || tr.find((c) => c?.file)?.file || "").trim();
    };
    if (genMode === MODE_FL) {
        const seg = st?.segments?.[activeSeg] || st?.segments?.[0] || {};
        if (seg.first?.file) {
            images.push({ index: 1, file: seg.first.file, tag: "", label: "首帧图", name: splitPath(seg.first.file).filename });
        }
        if (seg.last?.file) {
            images.push({ index: 2, file: seg.last.file, tag: "", label: "尾帧图", name: splitPath(seg.last.file).filename });
        }
        return { images, videos, audios };
    }
    if (genMode === MODE_VE) {
        if (st?.video?.file) {
            videos.push({ index: 1, file: st.video.file, tag: "<Video 1>", label: "源视频", name: splitPath(st.video.file).filename });
        }
        (st?.vtracks || []).forEach((tr) => {
            const f = pickFile(tr, activeSeg);
            if (f && images.length < 9) {
                const idx = images.length + 1;
                images.push({ index: idx, file: f, tag: `<Picture ${idx}>`, label: `图${idx}`, name: splitPath(f).filename });
            }
        });
        return { images, videos, audios };
    }
    // 参考生视频：按轨道顺序收集参考图1..9、参考视频1..3、参考音频1..3
    (st?.vtracks || []).forEach((tr) => {
        const f = pickFile(tr, activeSeg);
        if (f && images.length < 9) {
            const idx = images.length + 1;
            images.push({ index: idx, file: f, tag: `<Picture ${idx}>`, label: `图${idx}`, name: splitPath(f).filename });
        }
    });
    (st?.vidtracks || []).forEach((tr) => {
        const f = pickFile(tr, activeSeg);
        if (f && videos.length < 3) {
            const idx = videos.length + 1;
            videos.push({ index: idx, file: f, tag: `<Video ${idx}>`, label: `视频${idx}`, name: splitPath(f).filename });
        }
    });
    (st?.audtracks || []).forEach((tr) => {
        const f = pickFile(tr, activeSeg);
        if (f && audios.length < 3) {
            const idx = audios.length + 1;
            audios.push({ index: idx, file: f, tag: `<Audio ${idx}>`, label: `音频${idx}`, name: splitPath(f).filename });
        }
    });
    return { images, videos, audios };
}

/** AI 一键拆段弹窗 v3：支持 @引用图片/视频/音频（输入 @ 联想弹窗 + 点缩略图插入）+ 多张参考图同时发给 AI 看图 + 分幕追加 / 局部重写 / 整片重拆。 */
export function openAiSplitDialog({
    initialText = "",
    existingGlobal = "",
    existingSegPrompts = [],
    genMode = MODE_REF,
    currentPlan = [],
    joinMode = "复制",
    headFrames = 22,
    allowResplit = true,
    refImage = "",
    media = null,
} = {}) {
    injectCss();
    const prefs = _loadSplitPrefs();
    const curN = Math.max(1, currentPlan.length || 1);
    const curTotalFrames = currentPlan.length ? currentPlan[currentPlan.length - 1].story_end : 0;
    const curTotalSec = curTotalFrames / VE_FPS;
    const maxCanAppend = Math.max(0, SEG_PROMPT_MAX - curN);
    const hasFilledSegs = existingSegPrompts.some((p) => String(p || "").trim());

    // 整理可用素材列表（兼容旧 refImage 单图参数）
    const mediaImgs = Array.isArray(media?.images) && media.images.length
        ? media.images.map((it, idx) => ({
            index: it.index || (idx + 1),
            file: it.file,
            tag: it.tag !== undefined ? it.tag : `<Picture ${it.index || (idx + 1)}>`,
            label: it.label || `图${it.index || (idx + 1)}`,
            name: it.name || splitPath(it.file).filename,
            vision: idx < 4, // 默认勾选前 4 张发给 AI 看图（可手动自由勾选最多 9 张）
        }))
        : (refImage ? [{
            index: 1,
            file: refImage,
            tag: genMode === MODE_FL ? "" : "<Picture 1>",
            label: genMode === MODE_FL ? "首帧图" : "图1",
            name: splitPath(refImage).filename,
            vision: true,
        }] : []);
    const mediaVids = Array.isArray(media?.videos) ? media.videos.map((it, idx) => ({
        index: it.index || (idx + 1),
        file: it.file || "",
        tag: it.tag || `<Video ${it.index || (idx + 1)}>`,
        label: it.label || `视频${it.index || (idx + 1)}`,
        name: it.name || (it.file ? splitPath(it.file).filename : `视频${idx + 1}`),
    })) : [];
    const mediaAuds = Array.isArray(media?.audios) ? media.audios.map((it, idx) => ({
        index: it.index || (idx + 1),
        file: it.file || "",
        tag: it.tag || `<Audio ${it.index || (idx + 1)}>`,
        label: it.label || `音频${it.index || (idx + 1)}`,
        name: it.name || (it.file ? splitPath(it.file).filename : `音频${idx + 1}`),
    })) : [];

    // 可被 @ 插入的条目（排除首尾帧等不带 <Picture N> 标签的纯看图项）
    const mentionItems = [
        ...mediaImgs.filter((x) => x.tag).map((x) => ({ kind: "img", tag: x.tag, label: x.label, name: x.name, file: x.file })),
        ...mediaVids.filter((x) => x.tag).map((x) => ({ kind: "vid", tag: x.tag, label: x.label, name: x.name, file: x.file })),
        ...mediaAuds.filter((x) => x.tag).map((x) => ({ kind: "aud", tag: x.tag, label: x.label, name: x.name, file: x.file })),
    ];

    let writeMode = "replace_all";
    if (allowResplit && curN >= 2 && hasFilledSegs && maxCanAppend >= 1) {
        writeMode = "append";
    }

    let resplit = allowResplit && curN <= 1;
    let targetSec = Number.isFinite(Number(prefs.targetSec)) && Number(prefs.targetSec) >= 4
        ? Number(prefs.targetSec)
        : (curN <= 1 ? 15 : Math.round(curTotalSec * 10) / 10);
    let targetN = Number.isFinite(Number(prefs.targetN)) && Number(prefs.targetN) >= 2
        ? Math.min(SEG_PROMPT_MAX, Math.round(Number(prefs.targetN)))
        : (curN <= 1 ? 4 : curN);
    let appendSec = Number.isFinite(Number(prefs.appendSec)) && Number(prefs.appendSec) >= 3
        ? Number(prefs.appendSec)
        : 11;
    let appendN = Math.min(Math.max(1, maxCanAppend || 1), Number.isFinite(Number(prefs.appendN)) && Number(prefs.appendN) >= 1
        ? Math.round(Number(prefs.appendN))
        : 3);
    let rangeStart = 1;
    let rangeEnd = curN;
    let updateGlobal = writeMode !== "range";

    let splitMode = ["auto", "brief_expand", "story_split", "h3_struct"].includes(prefs.mode) ? prefs.mode : "auto";
    let useVision = prefs.useVision !== false;
    let providers = [];
    let busy = false;
    let lastResult = null;
    let mpickEl = null;
    let atMenuEl = null;
    let atState = null; // { ta, startPos, endPos, items, selIdx }
    let activeTA = null;

    return new Promise((resolve) => {
        let done = false;
        const closeMpick = () => {
            if (mpickEl) { mpickEl.remove(); mpickEl = null; }
        };
        const closeAtMenu = () => {
            if (atMenuEl) { atMenuEl.remove(); atMenuEl = null; }
            atState = null;
        };
        const finish = (val) => {
            if (done) return;
            done = true;
            closeMpick();
            closeAtMenu();
            document.removeEventListener("keydown", onKey, true);
            overlay.remove();
            resolve(val);
        };

        const overlay = el("div", { class: "h3ms-pk h3ms-sp" });
        const dlg = el("div", { class: "dlg" });

        // 在当前激活文本框光标处插入标签
        const insertTagAtCursor = (tag, targetTa = null, replaceRange = null) => {
            const ta = (targetTa && targetTa.isConnected) ? targetTa : ((activeTA && activeTA.isConnected) ? activeTA : srcTA);
            if (!ta) return;
            const s = replaceRange ? replaceRange[0] : (ta.selectionStart ?? ta.value.length);
            const e = replaceRange ? replaceRange[1] : (ta.selectionEnd ?? s);
            ta.value = ta.value.slice(0, s) + tag + ta.value.slice(e);
            const pos = s + tag.length;
            ta.selectionStart = ta.selectionEnd = pos;
            ta.focus();
            ta.dispatchEvent(new Event("input"));
        };

        // 渲染 @ 联想浮窗
        const renderAtMenu = () => {
            if (!atState || !atState.items.length) { closeAtMenu(); return; }
            if (!atMenuEl) {
                atMenuEl = el("div", { class: "sp-atmenu" });
                overlay.appendChild(atMenuEl);
            }
            const r = atState.ta.getBoundingClientRect();
            atMenuEl.style.left = `${Math.max(10, Math.min(r.left + 8, window.innerWidth - 315))}px`;
            const belowY = r.bottom + 4;
            const aboveY = Math.max(10, r.top - 246);
            atMenuEl.style.top = `${belowY + 220 < window.innerHeight ? belowY : aboveY}px`;
            atMenuEl.textContent = "";
            atState.items.forEach((it, idx) => {
                const iconEl = it.kind === "img"
                    ? el("img", { src: viewUrl(it.file), alt: "" })
                    : el("div", { class: "atic", text: it.kind === "vid" ? "🎬" : "🎵" });
                const row = el("div", {
                    class: "sp-atitem" + (idx === atState.selIdx ? " on" : ""),
                    onmousedown: (ev) => {
                        ev.preventDefault();
                        const stCur = atState;
                        closeAtMenu();
                        if (stCur) insertTagAtCursor(it.tag, stCur.ta, [stCur.startPos, stCur.endPos]);
                    },
                }, [
                    iconEl,
                    el("div", { class: "attxt" }, [
                        el("span", { class: "attag", text: `${it.label}  ${it.tag}` }),
                        el("span", { class: "atfn", text: it.name }),
                    ]),
                ]);
                atMenuEl.appendChild(row);
            });
        };

        const bindAtMention = (ta) => {
            ta.addEventListener("focus", () => { activeTA = ta; });
            ta.addEventListener("input", () => {
                if (!mentionItems.length) return;
                const pos = ta.selectionStart ?? 0;
                const before = ta.value.slice(0, pos);
                const m = /(?:^|[\s，。！？,.;:：；(（\[【])@([^\s@<>]{0,16})$/.exec(before);
                if (!m) {
                    if (atState?.ta === ta) closeAtMenu();
                    return;
                }
                const q = m[1].trim().toLowerCase();
                const atIdx = before.length - m[1].length - 1;
                const hits = mentionItems.filter((it) => {
                    if (!q) return true;
                    return `${it.label} ${it.tag} ${it.name}`.toLowerCase().includes(q);
                });
                if (!hits.length) {
                    if (atState?.ta === ta) closeAtMenu();
                    return;
                }
                atState = { ta, startPos: atIdx, endPos: pos, items: hits, selIdx: 0 };
                renderAtMenu();
            });
            ta.addEventListener("keydown", (e) => {
                if (!atState || atState.ta !== ta) return;
                if (e.key === "ArrowDown") {
                    e.preventDefault();
                    atState.selIdx = (atState.selIdx + 1) % atState.items.length;
                    renderAtMenu();
                } else if (e.key === "ArrowUp") {
                    e.preventDefault();
                    atState.selIdx = (atState.selIdx - 1 + atState.items.length) % atState.items.length;
                    renderAtMenu();
                } else if (e.key === "Enter" || e.key === "Tab") {
                    e.preventDefault();
                    const picked = atState.items[atState.selIdx];
                    const stCur = atState;
                    closeAtMenu();
                    if (picked && stCur) insertTagAtCursor(picked.tag, stCur.ta, [stCur.startPos, stCur.endPos]);
                } else if (e.key === "Escape") {
                    e.preventDefault();
                    e.stopPropagation();
                    closeAtMenu();
                }
            });
        };

        // 顶栏
        const head = el("div", { class: "sp-head" }, [
            el("b", { text: `✨ AI 一键拆段（${genMode}）` }),
            el("button", { class: "pk-btn", text: "✕ 关闭", onclick: () => finish(null) }),
        ]);

        // 写入方式选择
        const writeOpts = [];
        if (allowResplit && maxCanAppend >= 1) {
            writeOpts.push(el("option", { value: "append", text: `追加到末尾（保留前 1~${curN} 段，继续加下一幕）` }));
        }
        if (curN >= 2) {
            writeOpts.push(el("option", { value: "range", text: `仅重写指定范围（第 A ~ B 段，其余不动）` }));
        }
        writeOpts.push(el("option", { value: "replace_all", text: "覆盖全部分段（整片重拆）" }));
        const writeSel = el("select", { style: "min-width:260px" }, writeOpts);
        writeSel.value = writeMode;

        const ctxBanner = el("div", { class: "sp-note", style: "display:none" });

        // 总提示词输入（支持直接键入 @ 呼出图片/视频/音频联想菜单）
        const srcTA = el("textarea", {
            placeholder: "输入本幕提示词或一两句大白话（支持直接键入 @ 选图，或点下方缩略图插入 <Picture N>）。\n"
                + "例如：让 <Picture 2> 的女孩在 <Picture 1> 的客厅里跳爵士舞。\n"
                + "· 一两句话：自动定死具体类型，按「起→承→转→合」编排为多段中文大白话；\n"
                + "· 多句长剧情：按每段实际重叠时间窗忠实分配；\n"
                + "· H3 英文结构词：硬锁 subject_definitions 等不变量，重算段内时间戳。",
        });
        srcTA.value = writeMode === "append" ? "" : (initialText || "");
        activeTA = srcTA;
        bindAtMention(srcTA);

        // 素材 @ 引用与多图看图条
        const visCountSpan = el("span", { style: "color:#8fd" });
        const refreshVisCount = () => {
            if (!mediaImgs.length) {
                visCountSpan.textContent = "时间轴暂无图片";
                return;
            }
            const cnt = mediaImgs.filter((x) => x.vision).length;
            visCountSpan.textContent = useVision ? `已勾选发给 AI 看图：${cnt}/${mediaImgs.length} 张` : "已关闭看图（纯文本拆段）";
        };
        const refsBar = el("div", { class: "sp-refs" });
        if (mediaImgs.length || mediaVids.length || mediaAuds.length) {
            refsBar.appendChild(el("div", { class: "sp-refs-hdr" }, [
                el("span", {
                    text: mentionItems.length
                        ? "素材引用（点卡片或在文本框里输入 @ 插入标签；勾选「看图」让 AI 同时看清多张图）："
                        : "当前模式辅助看图（首尾帧模式不插 <Picture N> 标签，仅发给 AI 看清画面）：",
                }),
                visCountSpan,
            ]));
            mediaImgs.forEach((it) => {
                const vChk = el("input", { type: "checkbox", title: "勾选后将这张图一并发给 AI 看图" });
                vChk.checked = it.vision;
                vChk.addEventListener("click", (e) => e.stopPropagation());
                vChk.addEventListener("change", () => {
                    it.vision = vChk.checked;
                    refreshVisCount();
                });
                const cardEl = el("div", {
                    class: "sp-rcard",
                    title: it.tag ? `${it.name}\n点击在光标处插入 ${it.tag}` : `${it.name}（${it.label}，供 AI 看图）`,
                    onmousedown: (e) => { if (e.target.tagName !== "INPUT") e.preventDefault(); },
                    onclick: () => { if (it.tag) insertTagAtCursor(it.tag); },
                }, [
                    el("div", { class: "sp-rthumb" }, [
                        el("img", { src: viewUrl(it.file), alt: "" }),
                        el("button", {
                            class: "sp-rzoom",
                            text: "🔍",
                            title: "放大查看原图",
                            onmousedown: (e) => e.stopPropagation(),
                            onclick: (e) => { e.stopPropagation(); openViewer("img", viewUrl(it.file), it.name); },
                        }),
                    ]),
                    el("div", { class: "sp-rinfo" }, [
                        el("span", { class: "sp-rtag", text: it.tag ? `@${it.label} ${it.tag}` : it.label }),
                        el("span", { class: "sp-rname", text: it.name }),
                    ]),
                    el("label", { class: "sp-rvis", title: "发给 AI 看图", onclick: (e) => e.stopPropagation() }, [
                        vChk,
                        el("span", { text: "看图" }),
                    ]),
                ]);
                refsBar.appendChild(cardEl);
            });
            mediaVids.forEach((it) => {
                refsBar.appendChild(el("button", {
                    class: "sp-rpill",
                    text: `🎬 @${it.label} ${it.tag}`,
                    title: `${it.name}\n点击在光标处插入 ${it.tag}`,
                    onmousedown: (e) => e.preventDefault(),
                    onclick: () => insertTagAtCursor(it.tag),
                }));
            });
            mediaAuds.forEach((it) => {
                refsBar.appendChild(el("button", {
                    class: "sp-rpill",
                    text: `🎵 @${it.label} ${it.tag}`,
                    title: `${it.name}\n点击在光标处插入 ${it.tag}`,
                    onmousedown: (e) => e.preventDefault(),
                    onclick: () => insertTagAtCursor(it.tag),
                }));
            });
        } else {
            refsBar.style.display = "none";
        }

        // 三种写入模式对应的分段参数行
        const appendSecInp = el("input", { type: "number", min: "3", max: "180", step: "0.5", value: String(appendSec), style: "width:64px" });
        const appendNInp = el("input", { type: "number", min: "1", max: String(Math.max(1, maxCanAppend)), step: "1", value: String(appendN), style: "width:52px" });
        const appendRow = el("div", { class: "sp-row" }, [
            el("span", { text: `在现有 ${curN} 段后新增：总长`, style: "font-size:12px;color:#cde" }),
            appendSecInp,
            el("span", { text: "秒 · 拆成", style: "font-size:12px;color:#aeb4c0" }),
            appendNInp,
            el("span", { text: `段（最多还可加 ${maxCanAppend} 段）`, style: "font-size:12px;color:#aeb4c0" }),
        ]);

        const rStartInp = el("input", { type: "number", min: "1", max: String(curN), step: "1", value: String(rangeStart), style: "width:54px" });
        const rEndInp = el("input", { type: "number", min: "1", max: String(curN), step: "1", value: String(rangeEnd), style: "width:54px" });
        const rangeRow = el("div", { class: "sp-row" }, [
            el("span", { text: "仅重写：第", style: "font-size:12px;color:#cde" }),
            rStartInp,
            el("span", { text: "段 到 第", style: "font-size:12px;color:#aeb4c0" }),
            rEndInp,
            el("span", { text: `段（共 ${curN} 段，范围外不动）`, style: "font-size:12px;color:#aeb4c0" }),
        ]);

        const resplitChk = el("input", { type: "checkbox" });
        resplitChk.checked = resplit;
        const secInp = el("input", { type: "number", min: "3", max: "180", step: "0.5", value: String(targetSec), style: "width:66px" });
        const nInp = el("input", { type: "number", min: "2", max: String(SEG_PROMPT_MAX), step: "1", value: String(targetN), style: "width:54px" });
        const replaceRow = el("div", { class: "sp-row" }, [
            el("label", { style: "display:inline-flex;align-items:center;gap:5px;font-size:12px;color:#eee;cursor:pointer" }, [
                resplitChk,
                el("span", { text: curN <= 1 ? "自动将时间轴切分为多段：" : "重新均分时间轴（不勾选则沿用当前分段）：" }),
            ]),
            el("span", { text: "总长", style: "font-size:12px;color:#aeb4c0" }), secInp,
            el("span", { text: "秒 · 拆成", style: "font-size:12px;color:#aeb4c0" }), nInp,
            el("span", { text: "段", style: "font-size:12px;color:#aeb4c0" }),
        ]);

        const updGlobalChk = el("input", { type: "checkbox" });
        updGlobalChk.checked = updateGlobal;
        updGlobalChk.addEventListener("change", () => { updateGlobal = updGlobalChk.checked; });
        const updGlobalLabel = el("label", { style: "display:inline-flex;align-items:center;gap:5px;font-size:12px;color:#cdd;cursor:pointer" }, [
            updGlobalChk,
            el("span", { text: "同步更新「全局提示词」（换新场景时自动去掉旧室内/灯光设定，防前后场景打架）" }),
        ]);

        const planSummary = el("div", { class: "sp-plan" });

        const getEffectivePlan = () => {
            if (writeMode === "append") {
                const addN = Math.max(1, Math.min(Math.max(1, maxCanAppend), parseInt(appendNInp.value, 10) || 1));
                return previewSynthSplitPlan(appendSecInp.value, addN, joinMode, headFrames, curN, curTotalFrames).plan;
            }
            if (writeMode === "range") {
                const a = Math.max(1, Math.min(curN, parseInt(rStartInp.value, 10) || 1));
                const b = Math.max(a, Math.min(curN, parseInt(rEndInp.value, 10) || a));
                return currentPlan.slice(a - 1, b);
            }
            if (allowResplit && resplit) {
                return previewSynthSplitPlan(secInp.value, nInp.value, joinMode, headFrames, 0, 0).plan;
            }
            return currentPlan;
        };

        const getAdjacentPrompts = (usedPlan) => {
            if (!usedPlan || !usedPlan.length) return { prev: "", next: "" };
            const firstIdx = usedPlan[0].index;
            const lastIdx = usedPlan[usedPlan.length - 1].index;
            const prev = firstIdx > 0 ? String(existingSegPrompts[firstIdx - 1] || "").trim() : "";
            const next = (writeMode === "range" && lastIdx + 1 < existingSegPrompts.length)
                ? String(existingSegPrompts[lastIdx + 1] || "").trim()
                : "";
            return { prev, next };
        };

        const refreshPlanSummary = () => {
            appendRow.style.display = writeMode === "append" ? "" : "none";
            rangeRow.style.display = writeMode === "range" ? "" : "none";
            replaceRow.style.display = (writeMode === "replace_all" && allowResplit) ? "" : "none";
            secInp.disabled = !resplit;
            nInp.disabled = !resplit;
            const pl = getEffectivePlan();
            const adj = getAdjacentPrompts(pl);
            if ((writeMode === "append" || writeMode === "range") && adj.prev) {
                const prevNo = pl[0].index;
                ctxBanner.textContent = `自动承接第 ${prevNo} 段结尾：「${adj.prev.slice(0, 72)}${adj.prev.length > 72 ? "…" : ""}」`;
                ctxBanner.style.display = "";
            } else {
                ctxBanner.style.display = "none";
            }
            if (!pl || !pl.length) {
                planSummary.textContent = "⚠ 当前分段规划无效。";
                return;
            }
            const spanF = pl.reduce((s, e) => s + (e.delivered || 0), 0);
            const parts = pl.map((e) => {
                const t0 = Math.max(0, (e.story_start - (e.head || 0)) / VE_FPS).toFixed(1);
                const t1 = (e.story_end / VE_FPS).toFixed(1);
                return `第${e.index + 1}段[${t0}~${t1}s, ${e.sampled}帧${e.head ? `,含${e.head}帧衔接` : ""}]`;
            });
            const tag = writeMode === "append"
                ? `将在末尾追加 ${pl.length} 段（新增 ${(spanF / VE_FPS).toFixed(2)} 秒，总计 ${curN + pl.length} 段，衔接=${joinMode}）：`
                : writeMode === "range"
                    ? `将重写第 ${pl[0].index + 1}~${pl[pl.length - 1].index + 1} 段（共 ${pl.length} 段）：`
                    : `整片拆段规划（共 ${pl.length} 段，成片 ${(spanF / VE_FPS).toFixed(2)} 秒，衔接=${joinMode}）：`;
            planSummary.textContent = tag + parts.join("  ");
        };

        writeSel.addEventListener("change", () => {
            writeMode = writeSel.value;
            if (writeMode === "append" && srcTA.value.trim() === (initialText || "").trim()) {
                srcTA.value = "";
            } else if (writeMode === "replace_all" && !srcTA.value.trim() && initialText) {
                srcTA.value = initialText;
            }
            updGlobalChk.checked = writeMode !== "range";
            updateGlobal = updGlobalChk.checked;
            refreshPlanSummary();
        });
        resplitChk.addEventListener("change", () => { resplit = resplitChk.checked; refreshPlanSummary(); });
        secInp.addEventListener("input", () => { targetSec = Number(secInp.value) || 15; refreshPlanSummary(); });
        nInp.addEventListener("input", () => { targetN = parseInt(nInp.value, 10) || 4; refreshPlanSummary(); });
        appendSecInp.addEventListener("input", () => { appendSec = Number(appendSecInp.value) || 11; refreshPlanSummary(); });
        appendNInp.addEventListener("input", () => { appendN = parseInt(appendNInp.value, 10) || 3; refreshPlanSummary(); });
        rStartInp.addEventListener("input", () => {
            rangeStart = Math.max(1, Math.min(curN, parseInt(rStartInp.value, 10) || 1));
            if (rangeEnd < rangeStart) { rangeEnd = rangeStart; rEndInp.value = String(rangeEnd); }
            refreshPlanSummary();
        });
        rEndInp.addEventListener("input", () => {
            rangeEnd = Math.max(rangeStart, Math.min(curN, parseInt(rEndInp.value, 10) || rangeStart));
            refreshPlanSummary();
        });

        // 拆段模式 + 视觉参考图总开关
        const modeSel = el("select", {}, [
            el("option", { value: "auto", text: "自动判断（推荐）" }),
            el("option", { value: "brief_expand", text: "一句话编排（起承转合→中文大白话）" }),
            el("option", { value: "story_split", text: "长剧情切分（按时间窗忠实拆分）" }),
            el("option", { value: "h3_struct", text: "H3 英文结构词（锁设定+重算时间戳）" }),
        ]);
        modeSel.value = splitMode;
        modeSel.addEventListener("change", () => { splitMode = modeSel.value; _saveSplitPrefs({ mode: splitMode }); });

        const visChk = el("input", { type: "checkbox" });
        visChk.checked = useVision;
        visChk.addEventListener("change", () => {
            useVision = visChk.checked;
            _saveSplitPrefs({ useVision });
            refreshVisCount();
        });
        const visLabel = el("label", { style: "display:inline-flex;align-items:center;gap:5px;font-size:12px;color:#cdd;cursor:pointer" }, [
            visChk,
            el("span", { text: mediaImgs.length ? `附带勾选参考图给 AI 看图（共 ${mediaImgs.length} 张可选）` : "当前时间轴无参考图（纯文本拆段）" }),
        ]);
        if (!mediaImgs.length) { visChk.disabled = true; visLabel.style.opacity = "0.6"; }
        refreshVisCount();

        // 服务商 & 模型选择
        const provSel = el("select", { style: "min-width:128px" }, [el("option", { value: "", text: "读取服务商中…" })]);
        const modelInp = el("input", { type: "text", placeholder: "留空使用推荐模型", value: prefs.model || "", style: "flex:1;min-width:150px" });
        const proxyInp = el("input", { type: "text", placeholder: "代理（可选，如 127.0.0.1:7890）", value: prefs.proxy || "", style: "width:170px" });
        const modelBtn = el("button", { class: "pk-btn", text: "🔄 选模型" });

        const openModelList = (models, anchorBtn) => {
            closeMpick();
            const box = el("div", { class: "sp-mpick" });
            const r = anchorBtn.getBoundingClientRect();
            box.style.left = `${Math.max(10, Math.min(r.left, window.innerWidth - 335))}px`;
            box.style.top = `${Math.max(10, Math.min(r.bottom + 4, window.innerHeight - 375))}px`;
            const qInp = el("input", { type: "text", placeholder: `搜索模型（共 ${models.length} 个）` });
            const mlist = el("div", { class: "mlist" });
            const draw = () => {
                const q = qInp.value.trim().toLowerCase();
                mlist.textContent = "";
                for (const m of models) {
                    if (q && !m.toLowerCase().includes(q)) continue;
                    mlist.appendChild(el("div", {
                        class: "mitem",
                        text: m + (m === modelInp.value.trim() ? " ✓" : ""),
                        onclick: () => {
                            modelInp.value = m;
                            _saveSplitPrefs({ model: m });
                            closeMpick();
                        },
                    }));
                }
            };
            qInp.addEventListener("input", draw);
            box.append(qInp, mlist);
            overlay.appendChild(box);
            mpickEl = box;
            draw();
            qInp.focus();
        };

        modelBtn.addEventListener("click", async () => {
            const prov = provSel.value;
            if (!prov) return;
            modelBtn.disabled = true;
            modelBtn.textContent = "获取中…";
            errBox.style.display = "none";
            try {
                const r = await api.fetchApi("/h3/ai_models", {
                    method: "POST",
                    headers: { "Content-Type": "application/json" },
                    body: JSON.stringify({ provider: prov, proxy: proxyInp.value.trim() }),
                });
                const j = await r.json();
                if (!j?.ok || !Array.isArray(j.models) || !j.models.length) {
                    errBox.textContent = j?.error || "没有获取到可用模型列表。";
                    errBox.style.display = "";
                } else {
                    openModelList(j.models, modelBtn);
                }
            } catch (err) {
                errBox.textContent = `获取模型列表失败：${err?.message || err}`;
                errBox.style.display = "";
            } finally {
                modelBtn.disabled = false;
                modelBtn.textContent = "🔄 选模型";
            }
        });
        provSel.addEventListener("change", () => {
            const info = providers.find((p) => p.name === provSel.value);
            modelInp.placeholder = info?.default_model ? `留空用推荐（${info.default_model}）` : "留空使用推荐模型";
            _saveSplitPrefs({ provider: provSel.value });
        });
        modelInp.addEventListener("change", () => _saveSplitPrefs({ model: modelInp.value.trim() }));
        proxyInp.addEventListener("change", () => _saveSplitPrefs({ proxy: proxyInp.value.trim() }));

        const errBox = el("div", { class: "sp-err", style: "display:none" });
        const resBox = el("div", { class: "sp-res", style: "display:none" });
        let previewGlobalTA = null;
        let previewSegTAs = [];

        const footInfo = el("div", { class: "pk-finfo", text: "拆完会先在这里预览确认（预览框同样支持 @ 插图），点击「写入时间轴」才会修改，且支持 ↶ 撤销。" });
        const runBtn = el("button", { class: "pk-btn pri", text: "✨ 开始拆段" });
        const applyBtn = el("button", { class: "pk-btn pri", text: "✓ 写入时间轴", style: "display:none" });
        const cancelBtn = el("button", { class: "pk-btn", text: "取消", onclick: () => finish(null) });

        const renderPreview = (res, usedPlan) => {
            resBox.textContent = "";
            resBox.style.display = "";
            const modeLabel = {
                brief_expand: "一句话起承转合编排",
                story_split: "按时间窗忠实切分",
                h3_struct: "H3 英文结构保真拆段",
            }[res.mode] || res.mode;
            const visInfo = res.used_vision
                ? ` · 已看 ${res.used_vision_count || 1} 张参考图`
                : "";
            const headTxt = `已完成（${modeLabel} · ${res.used_provider}/${res.used_model}${visInfo}）`
                + (res.note ? `\n编排说明：${res.note}` : "");
            resBox.appendChild(el("div", { class: "sp-note", text: headTxt }));

            previewGlobalTA = el("textarea", { style: "min-height:54px", placeholder: "（留空或不勾选上方「同步更新全局提示词」则保持原全局词不变；支持键入 @ 插图）" });
            previewGlobalTA.value = res.global_prompt || "";
            bindAtMention(previewGlobalTA);
            resBox.appendChild(el("div", { class: "sp-segcard" }, [
                el("div", { class: "sp-lbl" }, [
                    el("b", { text: "全局提示词（不变设定，供下游「视频提示词」读取）", style: "color:#8fd" }),
                ]),
                previewGlobalTA,
            ]));

            previewSegTAs = [];
            (res.segments || []).forEach((segTxt, idx) => {
                const pe = usedPlan[idx];
                const segNo = pe ? pe.index + 1 : (idx + 1);
                const tInfo = pe
                    ? `覆盖 ${Math.max(0, (pe.story_start - (pe.head || 0)) / VE_FPS).toFixed(2)}s ~ ${(pe.story_end / VE_FPS).toFixed(2)}s · 采样 ${pe.sampled} 帧${pe.head ? `（前 ${(pe.head / VE_FPS).toFixed(2)}s 衔接上段）` : ""}`
                    : "";
                const ta = el("textarea");
                ta.value = segTxt || "";
                bindAtMention(ta);
                previewSegTAs.push(ta);
                resBox.appendChild(el("div", { class: "sp-segcard" }, [
                    el("div", { class: "sp-lbl" }, [
                        el("b", { text: `第 ${segNo} 段提示词`, style: "color:#fff" }),
                        el("span", { text: tInfo, style: "color:#8ca" }),
                    ]),
                    ta,
                ]));
            });
            applyBtn.style.display = "";
            runBtn.textContent = "↻ 重新生成";
            footInfo.textContent = "你可以直接在上方微调任何一段文字（也可键入 @ 或点上方缩略图补插标签），满意后点「✓ 写入时间轴」。";
            try { resBox.scrollIntoView({ behavior: "smooth", block: "nearest" }); } catch (_) {}
        };

        runBtn.addEventListener("click", async () => {
            if (busy) return;
            closeMpick();
            closeAtMenu();
            const txt = srcTA.value.trim();
            if (!txt) {
                errBox.textContent = "请先在上方输入框填写本幕提示词或想法。";
                errBox.style.display = "";
                srcTA.focus();
                return;
            }
            const usedPlan = getEffectivePlan();
            if (!usedPlan || !usedPlan.length) {
                errBox.textContent = "当前时间轴分段规划无效，请检查时长或分段范围。";
                errBox.style.display = "";
                return;
            }
            const adj = getAdjacentPrompts(usedPlan);
            busy = true;
            errBox.style.display = "none";
            runBtn.disabled = true;
            applyBtn.disabled = true;
            runBtn.textContent = "AI 正在拆段中…";
            const visCnt = useVision ? mediaImgs.filter((x) => x.vision).length : 0;
            footInfo.textContent = visCnt > 0
                ? `正在发送 ${visCnt} 张参考图给 AI 分析时间窗并拆分各段，请稍候…`
                : "正在调用 AI 分析时间窗并拆分各段，请稍候…";
            _saveSplitPrefs({
                provider: provSel.value,
                model: modelInp.value.trim(),
                proxy: proxyInp.value.trim(),
                mode: splitMode,
                useVision,
                targetSec: Number(secInp.value) || 15,
                targetN: parseInt(nInp.value, 10) || 4,
                appendSec: Number(appendSecInp.value) || 11,
                appendN: parseInt(appendNInp.value, 10) || 3,
            });
            try {
                const payload = {
                    text: txt,
                    mode: splitMode,
                    write_mode: writeMode,
                    prev_seg_prompt: adj.prev,
                    next_seg_prompt: adj.next,
                    existing_global: existingGlobal || "",
                    provider: provSel.value,
                    model: modelInp.value.trim(),
                    proxy: proxyInp.value.trim(),
                    gen_mode: genMode,
                    ref_image: mediaImgs[0]?.file || "",
                    ref_images: mediaImgs.map((it) => ({
                        index: it.index,
                        file: it.file,
                        tag: it.tag,
                        label: it.label,
                        vision: !!it.vision,
                    })),
                    ref_videos: mediaVids.map((it) => ({
                        index: it.index,
                        file: it.file,
                        tag: it.tag,
                        name: it.name,
                    })),
                    ref_audios: mediaAuds.map((it) => ({
                        index: it.index,
                        file: it.file,
                        tag: it.tag,
                        name: it.name,
                    })),
                    use_vision: useVision && visCnt > 0,
                    segments: usedPlan.map((e) => ({
                        index: e.index + 1,
                        sampled: e.sampled,
                        head: e.head || 0,
                        delivered: e.delivered,
                        story_start: e.story_start,
                        story_end: e.story_end,
                        join: e.join || "硬切",
                    })),
                };
                const resp = await api.fetchApi("/h3/split_prompt", {
                    method: "POST",
                    headers: { "Content-Type": "application/json" },
                    body: JSON.stringify(payload),
                });
                const j = await resp.json().catch(() => null);
                if (!resp.ok || !j?.ok) {
                    throw new Error(j?.error || `HTTP ${resp.status}`);
                }
                lastResult = {
                    writeMode,
                    resplit: writeMode === "replace_all" && allowResplit && resplit,
                    targetSec: Number(secInp.value) || 15,
                    targetN: parseInt(nInp.value, 10) || usedPlan.length,
                    usedPlan,
                    mode: j.mode,
                };
                renderPreview(j, usedPlan);
            } catch (err) {
                errBox.textContent = String(err?.message || err);
                errBox.style.display = "";
                footInfo.textContent = "拆段未成功，请根据上方提示调整后重试。";
            } finally {
                busy = false;
                runBtn.disabled = false;
                applyBtn.disabled = false;
                if (!lastResult) runBtn.textContent = "✨ 开始拆段";
            }
        });

        applyBtn.addEventListener("click", () => {
            if (!lastResult || !previewSegTAs.length) return;
            finish({
                writeMode: lastResult.writeMode,
                resplit: lastResult.resplit,
                targetSec: lastResult.targetSec,
                targetN: lastResult.targetN,
                usedPlan: lastResult.usedPlan,
                mode: lastResult.mode,
                updateGlobal,
                globalPrompt: previewGlobalTA ? previewGlobalTA.value.trim() : "",
                segments: previewSegTAs.map((ta) => ta.value.trim()),
            });
        });

        const loadProviders = async () => {
            try {
                const r = await api.fetchApi("/h3/ai_providers");
                const j = await r.json();
                providers = Array.isArray(j?.providers) ? j.providers : [];
                provSel.textContent = "";
                if (!providers.length) {
                    provSel.appendChild(el("option", { value: "", text: "未检测到可用服务商" }));
                    return;
                }
                for (const p of providers) {
                    const tag = p.has_key ? (p.vision ? "（已配Key·支持看图）" : "（已配Key）") : "（未填Key）";
                    provSel.appendChild(el("option", { value: p.name, text: `${p.name} ${tag}` }));
                }
                const saved = prefs.provider && providers.some((p) => p.name === prefs.provider) ? prefs.provider : "";
                const firstKeyed = providers.find((p) => p.has_key)?.name || providers[0].name;
                provSel.value = saved || firstKeyed;
                provSel.dispatchEvent(new Event("change"));
            } catch (err) {
                provSel.textContent = "";
                provSel.appendChild(el("option", { value: "", text: "读取服务商失败" }));
            }
        };

        const body = el("div", { class: "sp-body" }, [
            el("div", { class: "sp-row" }, [
                el("span", { text: "写入方式", style: "font-size:12px;color:#aeb4c0" }),
                writeSel,
            ]),
            ctxBanner,
            el("div", {}, [
                el("div", { class: "sp-lbl" }, [
                    el("span", { text: "本幕提示词 / 想法（支持键入 @ 选素材，也支持大白话、长剧情或 H3 英文结构词）" }),
                ]),
                srcTA,
            ]),
            refsBar,
            appendRow,
            rangeRow,
            allowResplit ? replaceRow : null,
            planSummary,
            el("div", { class: "sp-row" }, [
                el("span", { text: "拆段模式", style: "font-size:12px;color:#aeb4c0" }),
                modeSel,
                visLabel,
            ]),
            updGlobalLabel,
            el("div", { class: "sp-row" }, [
                el("span", { text: "服务商", style: "font-size:12px;color:#aeb4c0" }),
                provSel,
                modelInp,
                modelBtn,
                proxyInp,
            ]),
            errBox,
            resBox,
        ]);

        const foot = el("div", { class: "pk-foot" }, [
            footInfo,
            el("div", { class: "pk-facts" }, [cancelBtn, runBtn, applyBtn]),
        ]);

        const onKey = (e) => {
            if (e.key === "Escape") {
                if (atMenuEl) { closeAtMenu(); e.preventDefault(); e.stopPropagation(); return; }
                if (mpickEl) { closeMpick(); e.preventDefault(); e.stopPropagation(); return; }
                if (document.querySelector(".h3ms-lb")) return;
                e.preventDefault();
                e.stopPropagation();
                finish(null);
            }
        };
        document.addEventListener("keydown", onKey, true);
        overlay.addEventListener("mousedown", (e) => {
            if (mpickEl && !mpickEl.contains(e.target) && e.target !== modelBtn) closeMpick();
            if (atMenuEl && !atMenuEl.contains(e.target)) closeAtMenu();
            if (e.target === overlay && !busy) finish(null);
        });
        overlay.addEventListener("wheel", (e) => e.stopPropagation());
        overlay.addEventListener("pointerdown", (e) => e.stopPropagation());

        dlg.append(head, body, foot);
        overlay.appendChild(dlg);
        document.body.appendChild(overlay);
        refreshPlanSummary();
        loadProviders();
        setTimeout(() => srcTA.focus(), 0);
    });
}


/* ----------------------------------------------------------------- 输出口按需增减 */
function syncOutputs(node, state, mode) {
    if (node) syncPromptInputs(node, state.segments.length);
    if (mode === MODE_FL) {
        applyDynamicOutputs(node, flLayoutSpec());
    } else {
        applyDynamicOutputs(node, refLayoutFromState(state));
    }
}


/** 按段数显示「第 N 段提示词」输入口（最多 20 个）；已连线的口不删，免得丢连线。 */
function syncPromptInputs(node, n) {
    if (!node || !Array.isArray(node.inputs) || !node.addInput || !node.removeInput) return;
    if (app.configuringGraph) return;
    const want = Math.min(Math.max(1, n), SEG_PROMPT_MAX);
    let touched = false;
    for (let i = node.inputs.length - 1; i >= 0; i--) {
        if (node.inputs[i]?.name === "局部提示词") { node.removeInput(i); touched = true; continue; }
        const m = /^第(\d+)段提示词$/.exec(node.inputs[i]?.name || "");
        if (m && Number(m[1]) > want && node.inputs[i].link == null) { node.removeInput(i); touched = true; }
    }
    for (let i = 1; i <= want; i++) {
        if (!node.inputs.some((x) => x && x.name === segInputName(i))) { node.addInput(segInputName(i), "STRING"); touched = true; }
    }
    if (touched) app.graph?.setDirtyCanvas?.(true, true);
}

/* ================================================================= 视频编辑：时间轴编辑器（原 h3_videoedit.js，现已并入本文件） */
const MAX_GUIDE = 30; // 最多 30 个引导点（与后端 MAX_GUIDE_POINTS 一致）
const MAX_TRACKS = 9;

const VE_CSS = `
.h3ve .vtop{display:flex;flex-wrap:wrap;align-items:center;gap:8px;margin-bottom:6px}
.h3ve .vtop .nm{color:#9ab;font-size:12px}
.h3ve video{width:100%;max-height:240px;background:#000;border-radius:4px;display:block}
.h3ve .tool{display:flex;flex-wrap:wrap;align-items:center;gap:6px;margin:8px 0 6px}
.h3ve .tool input[type=number]{width:54px;background:#141414;color:#eee;border:1px solid #444;border-radius:4px;padding:2px 4px}
.h3ve .tool .sep{width:1px;height:18px;background:#444;margin:0 2px}
.h3ve .tl{position:relative;border:1px solid #3a3a3a;border-radius:4px;background:#151515;padding:4px 0;user-select:none}
.h3ve .row{display:flex;align-items:stretch}
.h3ve .lab{flex:0 0 74px;display:flex;align-items:center;justify-content:space-between;gap:2px;padding:0 4px 0 8px;color:#9ab;font-size:12px}
.h3ve .lab button{padding:0 6px!important;line-height:18px}
.h3ve .lane{position:relative;flex:1;margin-right:8px}
.h3ve .ruler{height:20px;border-bottom:1px solid #333;cursor:pointer}
.h3ve .ruler .tk{position:absolute;top:8px;bottom:0;width:1px;background:#555}
.h3ve .ruler .tt{position:absolute;top:-1px;font-size:10px;color:#888;transform:translateX(3px);pointer-events:none}
.h3ve .vlane{height:42px;margin-top:4px}
.h3ve .vlane .blk{position:absolute;top:0;bottom:0;border-radius:4px;display:flex;flex-direction:column;align-items:center;justify-content:center;color:#fff;font-size:12px;line-height:1.2;cursor:pointer;overflow:hidden;white-space:nowrap}
.h3ve .vlane .blk small{opacity:.8;font-size:10px}
.h3ve .vlane .blk.on{outline:2px solid #fff;outline-offset:-2px}
.h3ve .vlane .cut{position:absolute;top:-2px;bottom:-2px;width:11px;margin-left:-5px;cursor:ew-resize;z-index:4}
.h3ve .vlane .cut::after{content:"";position:absolute;left:4px;width:3px;top:0;bottom:0;background:#ffd24a;border-radius:2px}
.h3ve .ilane{height:38px;margin-top:4px;background:repeating-linear-gradient(90deg,#1f1f1f 0 1px,transparent 1px 100%);border-radius:4px;background-color:#1c1c1c}
.h3ve .ilane .gap{position:absolute;top:0;bottom:0;width:0;border-left:1px dashed #333}
.h3ve .clip.sel{outline:2px solid #fff;outline-offset:-2px;z-index:2}
.h3ve .clip{position:absolute;top:2px;bottom:2px;border:1px solid #6aa;border-radius:4px;background:#27424a;display:flex;align-items:center;gap:4px;overflow:hidden;cursor:grab;padding:0 14px}
.h3ve .clip.drag{cursor:grabbing;opacity:.9}
.h3ve .clip.bad{outline:2px solid #e05a4a;outline-offset:-1px;opacity:.8}
.h3ve .clip img{height:100%;aspect-ratio:1/1;object-fit:cover;border-radius:3px;pointer-events:none}
.h3ve .clip .cn{font-size:11px;color:#dff;overflow:hidden;text-overflow:ellipsis;white-space:nowrap;pointer-events:none}
.h3ve .clip .x{position:absolute;right:14px;top:1px;font-size:11px;padding:0 4px;background:#0008;border-radius:3px;cursor:pointer;color:#fcc;z-index:2}
.h3ve .clip .rh{position:absolute;top:0;bottom:0;width:10px;cursor:ew-resize;z-index:3;background:linear-gradient(90deg,#8cc8 0 3px,transparent 3px)}
.h3ve .clip .rh.l{left:0}
.h3ve .clip .rh.r{right:0;transform:scaleX(-1)}
.h3ve .glane{height:30px;margin-top:4px;background-color:#1c1c1c;border-radius:4px;cursor:crosshair}
.h3ve .glane .ghint{position:absolute;inset:0;display:flex;align-items:center;padding:0 10px;font-size:11px;color:#888;pointer-events:none;white-space:nowrap;overflow:hidden;text-overflow:ellipsis}
.h3ve .glane.drag,.h3ve .ilane.drag{outline:2px dashed #6ad;outline-offset:-2px;background-color:#22303a}
.h3ve .glane .gban{position:absolute;top:0;bottom:0;background:repeating-linear-gradient(-45deg,rgba(230,140,50,.26) 0 4px,rgba(230,140,50,.07) 4px 8px);border-right:1px dashed rgba(240,165,70,.65);pointer-events:auto;z-index:1}
.h3ve .gmark{position:absolute;top:2px;bottom:2px;width:22px;margin-left:-11px;border-radius:5px;background:#6a5420;border:1px solid #e0b24a;cursor:ew-resize;z-index:3;display:flex;align-items:center;justify-content:center;color:#ffd24a;font-size:14px;line-height:1;user-select:none}
.h3ve .gmark.on{background:#e0b24a;color:#000;outline:2px solid #fff}
.h3ve .gmark.empty{background:transparent}
.h3ve .gmark.es::after{left:-1px}
.h3ve .gmark.ee::after{left:auto;right:-1px}
.h3ve .vlane .blk.lk{box-shadow:0 0 0 2px #ffd24a inset;filter:brightness(1.15)}
.h3ve .vlane .blk.hl{outline:2px solid #ffd24a;outline-offset:-2px;filter:brightness(1.25)}
.h3ve .tool button.tgl.on{background:#3d6b4f!important;color:#fff!important}
.h3ve .gmark::after{content:"";position:absolute;left:50%;top:-3px;bottom:-3px;width:1px;background:#ffd24a;pointer-events:none;opacity:.6}
.h3ve .gbox{margin-top:8px;border:1px solid #6a5a2a;border-radius:6px;padding:8px;background:#242018}
.h3ve .gbox .gwarn{color:#f0b860;font-size:12px;padding:3px 6px;background:rgba(230,140,50,.12);border:1px solid rgba(230,140,50,.32);border-radius:5px;margin-top:4px}
.h3ve .gbox .chips{display:flex;flex-wrap:wrap;gap:4px;margin:6px 0}
.h3ve .gbox .chip{padding:2px 8px!important;border:1px solid #6a5a2a!important;background:#2c271a!important;color:#dcb!important;border-radius:12px!important;font-size:12px}
.h3ve .gbox .chip.on{background:#e0b24a!important;color:#000!important}
.h3ve .gbox .gc{display:flex;flex-wrap:wrap;align-items:center;gap:6px;font-size:12px;color:#dcb;margin-top:4px}
.h3ve .gbox .gc input[type=number]{width:70px;background:#141414;color:#eee;border:1px solid #444;border-radius:4px;padding:2px 4px}
.h3ve .vwrap{position:relative}
.h3ve .cmp{position:absolute;left:0;right:0;top:0;bottom:44px;display:none;background:#000;z-index:3}
.h3ve .cmp .half{flex:1;position:relative;overflow:hidden;display:flex;align-items:center;justify-content:center;min-width:0}
.h3ve .cmp .half.r{cursor:ew-resize;border-left:2px solid #ffd24a;user-select:none}
.h3ve .cmp canvas,.h3ve .cmp img{max-width:100%;max-height:100%;object-fit:contain;pointer-events:none}
.h3ve .cmp .ctip{position:absolute;left:4px;top:4px;background:#000b;color:#ffd24a;font-size:12px;padding:1px 6px;border-radius:3px;pointer-events:none}
.h3ve .cmp .cl{position:absolute;left:4px;bottom:2px;background:#000b;color:#9bd;font-size:11px;padding:0 4px;border-radius:3px;pointer-events:none}
.h3ve .segbar{position:relative;height:16px;margin-top:4px;background:#111;border-radius:3px;cursor:pointer;overflow:hidden}
.h3ve .segbar .sg{position:absolute;top:0;bottom:0;font-size:10px;color:#fff;line-height:16px;text-align:center;overflow:hidden;white-space:nowrap}
.h3ve .segbar .sc{position:absolute;top:0;bottom:0;width:4px;margin-left:-2px;background:#fff;z-index:2}
.h3ve .segbar .shead{position:absolute;top:0;bottom:0;width:2px;margin-left:-1px;background:#ff5a5a;z-index:3}
.h3ve .tlwrap{overflow-x:auto;overflow-y:hidden}
.h3ve .tlin{min-width:100%}
.h3ve .lab{position:sticky;left:0;z-index:7;background:#151515}
.h3ve .ruler{height:30px}
.h3ve .ruler .fine{position:absolute;left:0;right:0;bottom:0;height:5px;background-image:linear-gradient(90deg,#777 1px,transparent 1px);pointer-events:none}
.h3ve .ruler .tk{top:12px;background:#aaa}
.h3ve .ruler .tt{top:0;color:#bbb}
.h3ve .ruler .ft{position:absolute;bottom:5px;font-size:9px;color:#8a8;transform:translateX(2px);pointer-events:none}
.h3-gtip{position:fixed;z-index:99999;width:104px;height:104px;background:#000e;border:2px solid #e0b24a;border-radius:6px;padding:2px;pointer-events:auto;cursor:zoom-in;box-shadow:0 4px 14px #000a;display:flex;align-items:center;justify-content:center}
.h3-gtip img{max-width:100%;max-height:100%;object-fit:contain;display:block}
.h3-gtip b{position:absolute;left:3px;bottom:2px;font-size:10px;color:#ffd24a;background:#000b;padding:0 3px;border-radius:2px}
.h3-rdo{position:fixed;z-index:99999;background:#000d;color:#ffd24a;font-size:12px;padding:1px 7px;border-radius:3px;pointer-events:none;white-space:nowrap;box-shadow:0 2px 8px #000a}
.h3ve .head .hf{position:absolute;top:0;left:3px;background:#c33;color:#fff;font-size:10px;padding:0 3px;border-radius:2px;white-space:nowrap}
.h3ve .head{position:absolute;top:0;bottom:0;width:2px;margin-left:-1px;background:#ff5a5a;z-index:6;pointer-events:none}
.h3ve .info{margin-top:8px;padding:6px 8px;background:#161616;border:1px dashed #444;border-radius:4px;font-size:12px;color:#9bd;white-space:pre-wrap}
.h3ve .info .w{color:#ffb86b}.h3ve .info .e{color:#ff7b7b}
.h3ve .pbox{margin-top:8px;border:1px solid #3a3a3a;border-radius:6px;padding:8px;background:#202020}
.h3ve .pmode{display:inline-flex;border:1px solid #555;border-radius:5px;overflow:hidden;margin-right:8px}
.h3ve .pmode button{border:none!important;border-radius:0!important;padding:3px 12px!important;background:#2a2a2a!important}
.h3ve .pmode button.on{background:#3d6b4f!important;color:#fff!important}
.h3ve .refs{display:flex;flex-wrap:wrap;gap:6px;margin-top:6px;align-items:center;font-size:12px;color:#9ab}
.h3ve .refs .rc{position:relative;width:46px;height:46px;border:1px solid #4a4a4a;border-radius:4px;overflow:hidden;cursor:zoom-in}
.h3ve .refs .rc img{width:100%;height:100%;object-fit:cover}
.h3ve .refs .rc b{position:absolute;left:0;top:0;background:#000a;color:#8fd;font-size:10px;padding:0 4px}
`;
let veCssDone = false;

function buildVideoEditEditor(node, dataWidget, D) {
    const { app, el, viewUrl, uploadFile, splitPath, openViewer, openMediaPicker, openAiSplitDialog, findActivePrefixWidget, hashText, vePlan, veJoins, veTotalFrames, JOINS, VE_FPS, injectCss } = D;
    injectCss();
    if (!veCssDone) {
        veCssDone = true;
        const s = document.createElement("style");
        s.textContent = VE_CSS;
        document.head.appendChild(s);
    }
    const COLORS = ["#3d6b4f", "#4a5f8a", "#8a5a3d", "#6a4a8a", "#3d7a80", "#8a3d5a", "#6a7a3d", "#5a5a5a"];

    const mkSeg = () => ({ prompt: "", join: null, first: null, last: null, guides: [], images: [], videos: [], audios: [] });
    const blank = () => ({
        version: 1, common: { prompt: "", images: [], videos: [], audios: [] }, segments: [mkSeg()],
        video: { file: "", start: 0, end: 0, duration: 0 }, cuts: [],
        ve: { head: 22, join: "硬切" },
        vtracks: [[]], gpoints: [],
        progress: { done: 0, fps: [], task: "" }, ui: {},
    });
    let st = blank();
    let active = 0;
    let runText = "";
    let videoEl = null;
    let videoFile = "";
    let statusBox = null;
    let headEl = null;
    let stopAt = null;
    let raf = 0;
    let dragRaf = 0;
    let gsel = null; // 选中的引导点（对象引用）
    let selKind = "seg"; // 最后点的是什么："seg" 片段 / "guide" 引导点 / "clip" 图片轨上的图片（Del 删除的就是它）
    // 选中的图片轨图片块：记「第几条轨 + 文件 + 开始段」。fixTrack 每次都会复制对象，所以不能只记对象本身
    let selClip = null;
    const clipIs = (ti, c) => !!selClip && selClip.ti === ti && selClip.file === c.file && selClip.a === c.a;
    const findSelClip = () => {
        const tr = selClip && st.vtracks[selClip.ti];
        return tr ? tr.find((c) => c.file === selClip.file && c.a === selClip.a) || null : null;
    };
    let zoom = 1;
    let zoomCenter = null;
    let cmpOn = false;
    let headFrame = null;
    let ovl = null, ovlImg = null, ovlCvs = null, ovlTip = null, ovlSrc = "";
    let rate = 1;            // 播放速度
    let segLocked = false;   // 点了视频轨上的片段 = 选定：预览跳到这一段开头，播放只播这一段；点别处自动取消
    let lockIdx = -1;
    let loopSeg = false;     // 循环播放当前这一段
    let hlSeg = -1;          // 拖引导点时，高亮它所属的那一段
    let restoring = false;   // 撤销/重做过程中不记录
    let lastSnap = null;     // 上一次记录的结构（分割、图片轨、引导点）
    const undoStack = [], redoStack = [];

    const root = el("div", { class: "h3ms h3ve" });
    // 可以拿到键盘焦点：点引导点 / 图片块时把焦点交给编辑器，Del 才不会打进刚才的文本框
    root.tabIndex = -1;
    root.style.outline = "none";
    const focusRoot = () => {
        const a = document.activeElement;
        if (a && a !== root && (a.tagName === "TEXTAREA" || a.tagName === "INPUT") && a.blur) a.blur();
        try { root.focus({ preventScroll: true }); } catch (_) {}
    };
    const topBox = el("div");
    const tlBox = el("div");
    const toolHost = el("div");
    const tlHost = el("div");
    tlBox.append(toolHost, tlHost);
    const guideBox = el("div");
    const panelBox = el("div");
    const infoBox = el("div");
    const infoDetail = el("div");
    const segBar = el("div", { class: "segbar" });
    const segHead = el("div", { class: "shead" });
    statusBox = el("div", { class: "status" });
    infoBox.append(infoDetail, statusBox);
    root.append(topBox, tlBox, guideBox, panelBox, infoBox);

    /* ---------------------------------------------------------------- 数据 */
    const parse = (data) => {
        const s = blank();
        if (!data || typeof data !== "object") return s;
        const v = data.video && typeof data.video === "object" ? data.video : {};
        s.video = { file: String(v.file || "").replace(/\\/g, "/").trim(), start: 0, end: 0, duration: Math.max(0, Number(v.duration) || 0) };
        s.cuts = (Array.isArray(data.cuts) ? data.cuts : []).map(Number).filter(Number.isFinite).sort((a, b) => a - b);
        const n = s.cuts.length + 1;
        // 旧存档（有 lprompts）：全局在 gprompt，局部只在「局部」模式下生效；新版：全局在 common.prompt，每段在 segments[i].prompt
        const legacy = Array.isArray(data.lprompts);
        s.common.prompt = String(legacy ? (data.gprompt ?? "") : (data.common?.prompt ?? data.gprompt ?? ""));
        s.segments = Array.from({ length: n }, (_, i) => {
            const g = mkSeg();
            g.join = "硬切"; // 视频编辑固定硬切
            if (legacy) g.prompt = data.pmode === "local" ? String(data.lprompts?.[i] ?? "") : "";
            else g.prompt = String(data.segments?.[i]?.prompt ?? "");
            return g;
        });
        const tracks = [];
        for (const tr of Array.isArray(data.vtracks) ? data.vtracks : []) {
            const clips = [];
            for (const c of Array.isArray(tr) ? tr : []) {
                const file = String(c?.file || "").replace(/\\/g, "/").trim();
                const a = parseInt(c?.a, 10);
                const b = parseInt(c?.b, 10);
                if (file && Number.isInteger(a) && Number.isInteger(b) && a >= 0 && b >= a) clips.push({ file, a, b });
            }
            tracks.push(fixTrack(clips));
        }
        s.vtracks = tracks.length ? tracks.slice(0, MAX_TRACKS) : [[]];
        const rawG = Array.isArray(data.gpoints) ? data.gpoints : Array.isArray(data.gtracks) ? data.gtracks : []; // 兼容 v7 的 gtracks
        s.gpoints = rawG.slice(0, MAX_GUIDE).map((g) => ({
            file: String(g?.file || "").replace(/\\/g, "/").trim(), f: Math.max(0, parseInt(g?.f, 10) || 0),
        }));
        const vd = data.ve && typeof data.ve === "object" ? data.ve : {};
        s.ve = { head: snapHead(vd.head), join: ["引导", "复制", "图片引导"].includes(vd.join) ? vd.join : "硬切" };
        const pr = data.progress || {};
        s.progress = { done: Math.max(0, parseInt(pr.done, 10) || 0), fps: Array.isArray(pr.fps) ? pr.fps.map(String) : [], task: typeof pr.task === "string" ? pr.task : "" };
        for (const k of ["vidtracks", "audtracks", "synth_segs", "tl_v2"]) if (data[k] !== undefined) s[k] = data[k];
        return s;
    };

    /** 同一条轨道里不能重叠：后面的和前面重叠就合并（同一张图）或丢掉 */
    function fixTrack(track) {
        const t = track.slice().sort((x, y) => x.a - y.a);
        const out = [];
        for (const c of t) {
            const p = out[out.length - 1];
            if (p && c.a <= p.b) {
                if (p.file === c.file) p.b = Math.max(p.b, c.b);
            } else out.push({ ...c });
        }
        return out;
    }
    const mapClips = (fn) => {
        st.vtracks = st.vtracks.map((tr) => fixTrack(tr.map((c) => {
            const [a, b] = fn(c.a, c.b);
            return { file: c.file, a, b };
        }).filter((c) => c.b >= c.a)));
    };

    /** 把图片轨 / 提示词换算成后端认识的 segments */
    const derive = () => {
        const n = st.segments.length;
        for (let i = 0; i < n; i++) {
            const seg = st.segments[i];
            seg.images = [];
            for (const tr of st.vtracks) for (const c of tr) if (c.a <= i && i <= c.b) seg.images.push({ file: c.file });
            seg.join = "硬切";
        }
    };

    const totalT = () => {
        const d = st.video.duration;
        return d > 0 ? veTotalFrames(st) / VE_FPS : 0;
    };
    const curPlan = () => (totalT() > 0 ? vePlan(st, veTotalFrames(st)) : null);
    /** 每个分段的起止时间点（n+1 个）：规划成功就用实际吸附后的位置 */
    const bounds = (pl) => {
        const T = totalT();
        const p = pl === undefined ? curPlan() : pl;
        const b = [0];
        if (p && p.plan.length === st.segments.length) p.plan.slice(0, -1).forEach((e) => b.push(e.story_end / VE_FPS));
        else st.cuts.forEach((c) => b.push(c));
        b.push(T);
        return b;
    };
    /** 分割点吸附到模型的帧网格（规划成功时，把分割点改成实际位置） */
    const snapCuts = () => {
        if (!(totalT() > 0)) return;
        const r = vePlan(st, veTotalFrames(st));
        if (!r.error && r.plan.length === st.segments.length) r.plan.slice(0, -1).forEach((e, i) => { st.cuts[i] = e.story_end / VE_FPS; });
    };

    const syncOutputs = () => {
        syncPromptInputs(node, st.segments.length);
        let maxImg = 0;
        for (const s of st.segments) maxImg = Math.max(maxImg, s.images.length);
        applyDynamicOutputs(node, veLayoutSpec(maxImg));
    };

    /** 重叠帧数不在本节点设置：读工作流里「H3 潜空间前缀复制」节点（含启用子图及其暴露代理控件）的「重叠帧数」（没有就 22）。和后端 h3t_overlap 同一规则。 */
    const graphHead = () => {
        try {
            const v = findActivePrefixWidget("重叠帧数", (x) => Number.isInteger(x) && x > 0);
            if (v != null) return snapHead(v);
        } catch (_) {}
        return 22;
    };
    /** 衔接方式以「H3 潜空间前缀复制」节点（含启用子图及其暴露代理控件）上的下拉框为准（和后端 h3t_prefix_join 同一规则）；工作流里没有这个节点才用「硬切」 */
    const graphJoin = () => {
        try {
            return findActivePrefixWidget("衔接方式", (x) => JOIN_OPTIONS.includes(x));
        } catch (_) {}
        return null;
    };
    /** 每次保存都同步进时间线数据（后端也会再覆盖一次） */
    const syncSettings = () => {
        const gj = graphJoin();
        st.ve.join = gj || "硬切"; // 没有前缀复制节点：没有衔接方式可选，每段独立
        st.ve.head = graphHead();
    };
    // 前缀复制节点的「重叠帧数」或「衔接方式」改了，时间轴规划要跟着变：每秒看一次
    const headTimer = setInterval(() => {
        try {
            if (node.graph === null) { clearInterval(headTimer); return; }
            if (getW(node, MODE_WIDGET)?.value !== MODE_VE) return;
            if (graphHead() !== st.ve.head || (graphJoin() || "硬切") !== st.ve.join) commit();
        } catch (_) {}
    }, 1000);
    const save = () => {
        syncSettings();
        derive();
        const text = JSON.stringify(st);
        if (dataWidget.value !== text) {
            dataWidget.value = text;
            try { dataWidget.callback?.(text); } catch (_) {}
            app.graph?.setDirtyCanvas?.(true, true);
        }
        syncOutputs();
    };
    const mpVal = () => Math.max(0, Math.round(Number(node.widgets?.find((w) => w.name === "参考视频最大边长")?.value) || 0));
    const evenR = (v) => Math.max(2, Math.round(v / 2) * 2);
    const genSize = () => {  // 和后端 fit_edge_size 同一规则：0=原样；否则长边=设定值，等比，宽高取偶数
        const w = videoEl?.videoWidth, h = videoEl?.videoHeight;
        if (!w || !h) return null;
        const k = mpVal() > 0 ? mpVal() / Math.max(w, h) : 1;
        return [evenR(w * k), evenR(h * k)];
    };
    /** 引导点（整条视频的第 f 帧）落在哪一段：返回规划里的那一项；规划失败或超出范围返回 null */
    const guideSeg = (f) => {
        const p = curPlan();
        if (!p || p.error) return null;
        const total = veTotalFrames(st);
        if (f < 0 || f >= total) return null;
        return p.plan.find((e) => e.story_start <= f && f < e.story_end) || null;
    };
    let guideGuardNote = "";
    const safeHeadGap = (e) => (e && e.index > 0 && (e.head || 0) > 0 ? Math.min(12, Math.max(0, (e.delivered || 0) - 5)) : 0);
    const clampGuideFrame = (rawF) => {
        const tf = totalT() > 0 ? veTotalFrames(st) : 0;
        let f = Math.max(0, Math.round(Number(rawF) || 0));
        if (tf > 0) f = Math.min(f, tf - 1);
        const e = guideSeg(f);
        const gap = safeHeadGap(e);
        if (e && gap > 0 && f < e.story_start + gap) {
            const safeF = Math.min(tf > 0 ? tf - 1 : e.story_start + gap, e.story_start + gap);
            return { f: safeF, clamped: safeF !== f, seg: e, gap };
        }
        return { f, clamped: false, seg: e, gap };
    };
    const fp = (i) => hashText(JSON.stringify([st.segments[i]?.images, st.segments[i]?.prompt, veJoins(st)[i], veJoins(st)[i] === "硬切" ? 0 : snapHead(st.ve.head), st.video.file, st.cuts,
        Number(mpVal()), i === st.segments.length - 1 ? "last" : "",
        st.gpoints.filter((g) => g.file && guideSeg(g.f)?.index === i).map((g) => [g.file, g.f])]));
    const validDone = () => {
        const pr = st.progress || { done: 0, fps: [] };
        let n = 0;
        while (n < pr.done && n < st.segments.length && pr.fps[n] === fp(n)) n++;
        return n;
    };
    const refreshStatus = () => {
        if (!statusBox) return;
        statusBox.textContent = "";
        const done = validDone();
        if (runText) statusBox.appendChild(el("span", { text: runText }));
        else if (done > 0 && done < st.segments.length) statusBox.appendChild(el("span", { text: `进度：已完成 ${done}/${st.segments.length} 段（要继续：把「输出第几段」设为 ${done + 1}，打开「到最后一段」）` }));
    };
    const setProgress = (done, task) => {
        derive();
        const fps = [];
        for (let j = 0; j < done && j < st.segments.length; j++) fps.push(fp(j));
        st.progress = { done: fps.length, fps, task: task !== undefined ? task : (st.progress?.task || "") };
        save();
        refreshStatus();
    };

    /** 任何结构变化都走这里：吸附分割点 → 写回数据 → 重画时间轴和下面的面板 */
    const commit = () => {
        derive();
        snapCuts();
        const tf = totalT() > 0 ? veTotalFrames(st) : 0;
        if (tf > 0) {
            let anyClamped = false;
            for (const gp of st.gpoints) {
                const c = clampGuideFrame(gp.f);
                if (c.clamped) anyClamped = true;
                gp.f = c.f;
            }
            st.gpoints.sort((a, b) => a.f - b.f);
            const usedF = new Set();
            for (const gp of st.gpoints) {
                while (usedF.has(gp.f) && gp.f + 1 < tf) {
                    const nxt = clampGuideFrame(gp.f + 1).f;
                    gp.f = nxt > gp.f ? nxt : gp.f + 1;
                }
                usedF.add(gp.f);
            }
            if (anyClamped) guideGuardNote = "🛡 防呆已生效：第 2 段起开头前 12 帧（0.5 秒）紧贴上一段锁定画面易闪烁，引导点已自动推到安全起点（17 帧黄金位）。";
        } else {
            st.gpoints.sort((a, b) => a.f - b.f);
        }
        if (gsel && !st.gpoints.includes(gsel)) gsel = null;
        const snap = snapNow();
        if (!restoring && lastSnap !== null && snap !== lastSnap) {
            undoStack.push(lastSnap);
            if (undoStack.length > 100) undoStack.shift();
            redoStack.length = 0;
        }
        lastSnap = snap;
        save();
        renderTimeline();
        renderPanel();
        renderSegBar();
    };

    /* ---------------------------------------------------------------- 撤销 / 重做（分割、图片轨、引导点） */
    const snapNow = () => JSON.stringify({
        cp: st.common.prompt || "",
        cuts: st.cuts, n: st.segments.length, sp: st.segments.map((x) => x.prompt), vt: st.vtracks,
        gp: st.gpoints.map((g) => ({ file: g.file, f: g.f })),
    });
    const applySnap = (text) => {
        const o = JSON.parse(text);
        if (o.cp !== undefined) st.common.prompt = o.cp;
        st.cuts = o.cuts;
        st.segments = Array.from({ length: o.n }, (_, i) => { const g = mkSeg(); g.join = "硬切"; g.prompt = o.sp?.[i] || ""; return g; });
        st.vtracks = o.vt;
        st.gpoints = o.gp;
        gsel = null;
        active = Math.min(active, o.n - 1);
        restoring = true;
        try { commit(); } finally { restoring = false; }
    };
    const undo = () => {
        if (!undoStack.length) return false;
        redoStack.push(snapNow());
        applySnap(undoStack.pop());
        return true;
    };
    const redo = () => {
        if (!redoStack.length) return false;
        undoStack.push(snapNow());
        applySnap(redoStack.pop());
        return true;
    };

    /* ---------------------------------------------------------------- 编辑动作 */
    const fmtT = (s) => {
        const m = Math.floor(s / 60);
        return `${m}:${(s - m * 60).toFixed(2).padStart(5, "0")}`;
    };
    const segAt = (t, bd) => {
        let k = 0;
        for (let i = 0; i < st.segments.length; i++) if (t >= bd[i] - 1e-6) k = i;
        return k;
    };
    const addCutAt = (t) => {
        const T = totalT();
        if (!T) return alert("先上传视频。");
        if (!(t > 0.1 && t < T - 0.1)) return alert(`分割位置必须在 0.1 ~ ${(T - 0.1).toFixed(1)} 秒之间。`);
        const bd = bounds();
        if (bd.some((x) => Math.abs(x - t) < 0.1)) return alert("这里已经有分割了。");
        const k = segAt(t, bd);
        st.cuts.splice(k, 0, t);
        if (st.segments.length >= SEG_PROMPT_MAX) return alert(`最多 ${SEG_PROMPT_MAX} 段。`);
        const nw = mkSeg();
        nw.prompt = st.segments[k]?.prompt || "";
        st.segments.splice(k + 1, 0, nw);
        mapClips((a, b) => [a > k ? a + 1 : a, b >= k ? b + 1 : b]);
        active = k + 1;
        commit();
    };
    const removeSplit = () => {
        const n = st.segments.length;
        if (n < 2) return;
        const b = active === 0 ? 0 : active - 1; // 第 1 段并入下一段，其余并入上一段
        st.cuts.splice(b, 1);
        if (!String(st.segments[b].prompt || "").trim()) st.segments[b].prompt = st.segments[b + 1].prompt || "";
        st.segments.splice(b + 1, 1);
        mapClips((a, c) => [a <= b ? a : a - 1, c <= b ? c : c - 1]);
        active = b;
        commit();
    };
    const clearSplits = () => {
        st.cuts = [];
        st.segments = [st.segments[0] || mkSeg()];
        mapClips(() => [0, 0]);
        active = 0;
        commit();
    };
    const equalSplit = (nRaw) => {
        const T = totalT();
        if (!T) return alert("先上传视频。");
        const N = Math.max(1, Math.min(SEG_PROMPT_MAX, parseInt(nRaw, 10) || 1));
        const oldN = st.segments.length;
        const oldSegs = st.segments;
        st.cuts = Array.from({ length: N - 1 }, (_, k) => (T * (k + 1)) / N);
        st.segments = Array.from({ length: N }, (_, i) => {
            const g = mkSeg();
            g.join = "硬切";
            g.prompt = oldSegs[i]?.prompt || "";
            return g;
        });
        mapClips((a, b) => [Math.min(a, N - 1), b === oldN - 1 ? N - 1 : Math.min(b, N - 1)]);
        active = Math.min(active, N - 1);
        commit();
    };

    const addImageRel = (trackIdx, rel) => {
        if (!rel) return;
        const tr = st.vtracks[trackIdx];
        if (!tr.length) {
            tr.push({ file: rel, a: 0, b: Math.max(0, st.segments.length - 1) });
            st.vtracks[trackIdx] = fixTrack(tr);
            commit();
            return;
        }
        const free = (i) => !tr.some((c) => c.a <= i && i <= c.b);
        let seg = free(active) ? active : -1;
        for (let i = 0; seg < 0 && i < st.segments.length; i++) if (free(i)) seg = i;
        if (seg < 0) return alert("这条图片轨已经被占满了：请换一条轨道，或点「＋ 图片轨」再加一条。");
        tr.push({ file: rel, a: seg, b: seg });
        st.vtracks[trackIdx] = fixTrack(tr);
        commit();
    };

    const curFrame = () => (videoEl ? Math.max(0, Math.floor(videoEl.currentTime * VE_FPS + 1e-3)) : 0);
    const frameTime = (f) => (f + 0.5) / VE_FPS; // 定位到帧的中间，避免浮点误差落到前一帧
    const totalFrames = () => (totalT() > 0 ? veTotalFrames(st) : 0);
    const addGuidePointRel = (rel, frameOverride) => {
        if (!rel) return;
        if (st.gpoints.length >= MAX_GUIDE) return alert(`最多 ${MAX_GUIDE} 个引导点。`);
        const p = curPlan();
        let rawF = frameOverride !== undefined ? frameOverride : (videoEl ? curFrame() : (p && !p.error && p.plan[active] ? p.plan[active].story_start : 0));
        const cg = clampGuideFrame(rawF);
        let f = cg.f;
        const tf = totalFrames();
        if (tf > 0) f = Math.min(f, tf - 1);
        while (st.gpoints.some((g) => g.f === f) && f < (tf || 1e9) - 1) {
            const nxt = clampGuideFrame(f + 1).f;
            f = nxt > f ? nxt : f + 1;
        }
        while (st.gpoints.some((g) => g.f === f) && f > 0) {
            const prv = clampGuideFrame(f - 1).f;
            if (prv >= f) break;
            f = prv;
        }
        if (st.gpoints.some((g) => g.f === f)) return alert(`第 ${f} 帧已经有引导点了，可以选中它再「换图」。`);
        guideGuardNote = cg.clamped && cg.seg
            ? `🛡 防呆：第 ${cg.seg.index + 1} 段开头前 ${cg.gap} 帧为接缝过渡禁区，已自动放入安全起点第 ${f} 帧（段内第 ${f - cg.seg.story_start + (cg.seg.head || 0)} 帧）。`
            : "";
        const g = { file: rel, f };
        st.gpoints.push(g);
        gsel = g;
        commit();
        if (videoEl) seekTo(frameTime(g.f));
        updateCompare();
        try { guideBox.scrollIntoView?.({ block: "nearest", behavior: "smooth" }); } catch (_) {}
    };
    /** 双击引导点：对比画面（左边原视频这一帧、右边引导图）开/关；再双击同一个点就关 */
    const toggleCompare = (g) => {
        if (cmpOn && gsel === g) { setCmp(false); return; }
        if (gsel !== g) selectPoint(g);
        setCmp(true);
    };
    const selectPoint = (g) => {
        gsel = g;
        selKind = "guide";
        if (g && videoEl) seekTo(frameTime(g.f));
        renderTimeline(true);
        renderGuideBox();
        updateCompare();
    };
    /** 改引导点的帧号：只更新数据，重画时间轴和引导区（拖动时不卡）；seek=true 时视频跟着定位 */
    const setPointFrame = (g, f, seek) => {
        if (!g) return;
        const c = clampGuideFrame(f);
        g.f = c.f;
        guideGuardNote = c.clamped && c.seg
            ? `🛡 防呆：第 ${c.seg.index + 1} 段开头前 ${c.gap} 帧（0.5 秒）为接缝过渡禁区，最早可放在第 ${c.f} 帧（段内第 ${c.f - c.seg.story_start + (c.seg.head || 0)} 帧）。`
            : "";
        save();
        renderTimeline(true);
        renderGuideBox();
        if (seek && videoEl) seekTo(frameTime(g.f));
        updateCompare();
    };
    const setPointImageRel = (g, rel) => {
        if (!rel) return;
        g.file = rel;
        commit();
        updateCompare();
    };
    const setCmp = (v) => {
        cmpOn = !!v;
        if (cmpOn && gsel && videoEl) seekTo(frameTime(gsel.f));
        updateCompare();
    };
    /** 对比层：开着并且视频停在选中引导点的那一帧时，左边原视频这一帧、右边引导图；右边可以左右拖动改帧号 */
    const updateCompare = () => {
        if (!ovl) return;
        const g = gsel;
        const show = cmpOn && g && g.file && videoEl && curFrame() === g.f;
        ovl.style.display = show ? "flex" : "none";
        if (!show) return;
        const url = viewUrl(g.file);
        if (ovlSrc !== url) { ovlSrc = url; ovlImg.src = url; }
        try {
            if (videoEl.videoWidth) {
                ovlCvs.width = videoEl.videoWidth;
                ovlCvs.height = videoEl.videoHeight;
                ovlCvs.getContext("2d").drawImage(videoEl, 0, 0);
            }
        } catch (_) {}
        ovlTip.textContent = `第 ${g.f} 帧（左右拖动改变所在帧）`;
    };
    const buildOverlay = () => {
        ovlCvs = el("canvas");
        ovlImg = el("img", { alt: "" });
        ovlTip = el("div", { class: "ctip" });
        const left = el("div", { class: "half l" }, [ovlCvs, el("div", { class: "cl", text: "原视频这一帧" })]);
        const right = el("div", { class: "half r", title: "左右拖动：每 8 像素移动一帧" }, [ovlImg, ovlTip, el("div", { class: "cl", text: "引导图" })]);
        right.addEventListener("mousedown", (ev) => {
            if (!gsel) return;
            ev.preventDefault();
            const g = gsel, x0 = ev.clientX, f0 = g.f;
            const move = (e) => setPointFrame(g, f0 + Math.round((e.clientX - x0) / 8), true);
            const up = () => {
                document.removeEventListener("mousemove", move);
                document.removeEventListener("mouseup", up);
                commit();
                updateCompare();
            };
            document.addEventListener("mousemove", move);
            document.addEventListener("mouseup", up);
        });
        ovl = el("div", { class: "cmp" }, [left, right]);
    };

    /* ---------------------------------------------------------------- 视频区（只在换视频时重建，保证播放不被打断） */
    const renderTop = () => {
        topBox.textContent = "";
        const v = st.video;
        topBox.appendChild(el("div", { class: "vtop" }, [
            el("button", {
                class: "addbtn",
                text: v.file ? "更换视频" : "＋ 选择 / 上传视频",
                onclick: async () => {
                    if ((st.cuts.length || st.vtracks.some((t) => t.length)) && v.file && !confirm("更换源视频会重置所有分割点，继续吗？图片轨上的图片会保留。")) return;
                    const picked = await openMediaPicker({ kind: "vid", multiple: false, current: v.file, title: "选择源视频" });
                    if (!picked || !picked[0]) return;
                    st.video = { file: picked[0], start: 0, end: 0, duration: 0 };
                    st.cuts = [];
                    st.segments = [st.segments[0] || mkSeg()];
                    mapClips(() => [0, 0]);
                    active = 0;
                    videoFile = "";
                    save();
                    renderTop();
                    renderTimeline();
                    renderPanel();
                },
            }),
            el("span", { class: "nm", text: v.file ? `${splitPath(v.file).filename}${v.duration ? "　时长 " + fmtT(v.duration) : "　读取中…"}` : "先选择或上传要换人的视频" }),
        ]));
        if (!v.file) { videoEl = null; videoFile = ""; return; }
        if (!videoEl || videoFile !== v.file) {
            videoFile = v.file;
            videoEl = el("video", { src: viewUrl(v.file), controls: "controls", preload: "metadata" });
            videoEl.addEventListener("loadedmetadata", () => {
                const d = Math.round((videoEl.duration || 0) * 100) / 100;
                if (d && Math.abs(d - (st.video.duration || 0)) > 0.01) {
                    st.video.duration = d;
                    commit();
                    renderTop();
                } else renderTimeline(); // 读到宽高后刷新「生成尺寸」
            });
            videoEl.playbackRate = rate;
            videoEl.addEventListener("play", () => { videoEl.playbackRate = rate; onPlay(); });
            videoEl.addEventListener("ended", () => {
                if (!loopSeg) return;
                const k = segAt(Math.max(0, videoEl.currentTime - 0.05), bounds());
                videoEl.currentTime = frameTime(Math.round(bounds()[k] * VE_FPS));
                videoEl.play().catch(() => {});
            });
            videoEl.addEventListener("pause", () => { cancelAnimationFrame(raf); movePlayhead(); });
            videoEl.addEventListener("seeked", () => { movePlayhead(); updateCompare(); });
            videoEl.addEventListener("timeupdate", movePlayhead);
        }
        if (!ovl) buildOverlay();
        topBox.appendChild(el("div", { class: "vwrap" }, [videoEl, ovl]));
        renderSegBar();
    };

    /** 视频下面的分段条：每段一种颜色，分割处是粗白线，红线是播放位置，点一下定位 */
    const renderSegBar = () => {
        segBar.textContent = "";
        const T = totalT();
        if (!(T > 0)) return;
        const bd = bounds();
        const n = st.segments.length;
        for (let i = 0; i < n; i++) {
            const d = el("div", { class: "sg", text: `第${i + 1}段` });
            d.style.left = `${(bd[i] / T) * 100}%`;
            d.style.width = `${((bd[i + 1] - bd[i]) / T) * 100}%`;
            d.style.background = COLORS[i % COLORS.length];
            if (i === active) d.style.outline = "1px solid #fff";
            segBar.appendChild(d);
        }
        for (let k = 1; k < n; k++) {
            const c = el("div", { class: "sc" });
            c.style.left = `${(bd[k] / T) * 100}%`;
            segBar.appendChild(c);
        }
        segBar.appendChild(segHead);
        movePlayhead();
    };
    segBar.addEventListener("click", (ev) => {
        const T = totalT();
        if (!(T > 0)) return;
        const r = segBar.getBoundingClientRect();
        const t = Math.min(T - 0.5 / VE_FPS, Math.max(0, ((ev.clientX - r.left) / r.width) * T));
        const k = segAt(t, bounds());
        seekTo(t);
        selKind = "seg";
        if (k !== active) { active = k; renderTimeline(); renderPanel(); renderSegBar(); }
    });

    /** 刻度尺读数：浮层挂在 body 上，位置按屏幕坐标算（不被时间轴的滚动容器裁掉；靠近屏幕右边时翻到鼠标左边） */
    let rdoEl = null;
    const showRdo = (x, y, text) => {
        if (!rdoEl) { rdoEl = document.createElement("div"); rdoEl.className = "h3-rdo"; document.body.appendChild(rdoEl); }
        rdoEl.textContent = text;
        rdoEl.style.display = "block";
        const w = rdoEl.offsetWidth || 150;
        const left = x + 14 + w > window.innerWidth - 4 ? x - 14 - w : x + 14;
        rdoEl.style.left = `${Math.max(4, left)}px`;
        rdoEl.style.top = `${Math.max(4, y - 32)}px`;
    };
    const hideRdo = () => { if (rdoEl) rdoEl.style.display = "none"; };
    /** 引导点缩略图浮窗（鼠标放在标记上才出现，在标记上方） */
    let gtipEl = null, gtipTimer = 0;
    const hideGtipNow = () => { clearTimeout(gtipTimer); if (gtipEl) { gtipEl.remove(); gtipEl = null; } };
    const hideGtip = () => { clearTimeout(gtipTimer); gtipTimer = setTimeout(hideGtipNow, 220); }; // 稍等一下：给鼠标从标记移到缩略图的时间
    /** 缩略图浮窗：引导点和图片轨上的图片块共用。label = 左下角小标签；cx = 浮窗对准的横坐标（图片块很宽，对准鼠标；不给就对准标记中心） */
    const showGtip = (mk, g, label, cx) => {
        clearTimeout(gtipTimer);
        if (gtipEl && gtipEl.__g === g) return;
        hideGtipNow();
        if (!g.file) return;
        gtipEl = document.createElement("div");
        gtipEl.className = "h3-gtip";
        gtipEl.__g = g;
        gtipEl.title = "点击放大预览";
        gtipEl.append(Object.assign(document.createElement("img"), { src: viewUrl(g.file), alt: "" }), Object.assign(document.createElement("b"), { textContent: label ?? `第 ${g.f} 帧` }));
        gtipEl.addEventListener("mouseenter", () => clearTimeout(gtipTimer));
        gtipEl.addEventListener("mouseleave", hideGtip);
        gtipEl.addEventListener("click", () => { hideGtipNow(); openViewer("img", viewUrl(g.file), splitPath(g.file).filename); });
        document.body.appendChild(gtipEl);
        const r = mk.getBoundingClientRect();
        const h = gtipEl.offsetHeight || 108;
        const left = Math.min(window.innerWidth - 112, Math.max(4, (cx ?? (r.left + r.width / 2)) - 52));
        const top = r.top - h + 2 < 4 ? r.bottom - 2 : r.top - h + 2; // 和标记贴在一起（重叠 2 像素），鼠标往上移不会掉出去
        gtipEl.style.left = `${left}px`;
        gtipEl.style.top = `${top}px`;
    };

    /** 播放：没选定片段 = 从当前位置一直播到结束，不在分割处停；选定了片段（点了视频轨上的片段）= 只播这一段，播完暂停；「循环本段」= 在这一段里循环 */
    const onPlay = () => {
        const bd = bounds();
        const t = videoEl.currentTime;
        let k = null;
        if (segLocked && lockIdx >= 0 && lockIdx < bd.length - 1) k = lockIdx;
        else if (loopSeg) k = segAt(t + 0.03, bd);
        stopAt = null;
        if (k != null) {
            if (t < bd[k] - 0.02 || t >= bd[k + 1] - 0.02) videoEl.currentTime = frameTime(Math.round(bd[k] * VE_FPS)); // 不在这一段里：先回到这一段开头
            stopAt = bd[k + 1];
            if (k !== active) { active = k; renderTimeline(); renderPanel(); }
        }
        const loop = () => {
            if (!videoEl || videoEl.paused) return;
            if (stopAt != null && videoEl.currentTime >= stopAt - 0.02 && (loopSeg || stopAt < totalT() - 0.02)) {
                if (loopSeg) videoEl.currentTime = frameTime(Math.round(bd[k] * VE_FPS)); // 循环：回到本段第一帧继续放
                else {
                    videoEl.pause();
                    videoEl.currentTime = stopAt;
                    return;
                }
            }
            movePlayhead();
            raf = requestAnimationFrame(loop);
        };
        cancelAnimationFrame(raf);
        raf = requestAnimationFrame(loop);
    };
    const movePlayhead = () => {
        // 红线画在「当前帧的起点」（和刻度、帧号一致）；定位视频时仍然落在帧中间，只是画的位置取整
        const tf = totalFrames();
        const pos = videoEl && tf > 0 ? `${Math.min(100, Math.max(0, (curFrame() / tf) * 100))}%` : null;
        if (headEl && headEl.isConnected && pos) headEl.style.left = pos;
        if (headFrame && videoEl) headFrame.textContent = String(curFrame());
        if (segHead.isConnected && pos) segHead.style.left = pos;
        updateCompare();
    };
    const seekTo = (t) => {
        if (videoEl) videoEl.currentTime = Math.max(0, t);
        movePlayhead();
    };

    /* ---------------------------------------------------------------- 时间轴 */
    function renderTimeline(bodyOnly) {
        hideGtipNow();
        const oldWrap = tlHost.querySelector(".tlwrap");
        const oldScroll = oldWrap ? oldWrap.scrollLeft : 0;
        if (!bodyOnly) toolHost.textContent = "";
        tlHost.textContent = "";
        const T = totalT();
        if (!st.video.file) return;
        const pl = curPlan();
        const bd = bounds(pl);
        const n = st.segments.length;
        if (lockIdx >= n) { segLocked = false; lockIdx = -1; }
        const pct = (t) => `${(t / T) * 100}%`;

        // ---- 工具栏
        const splitN = el("input", { type: "number", min: "1", max: "40", value: String(n), title: "平均分成几段" });
        const zoomInp = el("input", { type: "range", min: "1", max: "10", step: "0.5", value: String(zoom), style: "width:110px", title: "时间轴缩放：放大后左右滚动查看，可以精确到一帧" });
        const zoomLbl = el("span", { text: `${zoom}×` });
        // 速度滑块：对数刻度，中间 = 1×，往左慢放、往右快放；0.25× 0.5× 1× 2× 4× 处有刻度，靠近自动吸附
        const SPEED_TICKS = [-2, -1, 0, 1, 2];
        const speedList = el("datalist", { id: `h3spd${Math.random().toString(36).slice(2, 8)}` }, SPEED_TICKS.map((v) => el("option", { value: String(v) })));
        const speedInp = el("input", { type: "range", min: "-2", max: "2", step: "0.01", value: String(Math.log2(rate)), style: "width:150px", title: "播放速度：中间 1×，往左慢放（0.5× / 0.25×），往右快放（2× / 4×），靠近刻度自动吸附" });
        speedInp.setAttribute("list", speedList.id);
        const speedLbl = el("span", { text: `${rate}×`, style: "min-width:34px;display:inline-block" });
        speedInp.addEventListener("input", () => {
            let v = Number(speedInp.value);
            const near = Math.round(v);
            if (Math.abs(v - near) < 0.12) { v = near; speedInp.value = String(v); }
            rate = Math.round(Math.pow(2, v) * 100) / 100;
            speedLbl.textContent = `${rate}×`;
            if (videoEl) videoEl.playbackRate = rate;
        });
        zoomInp.addEventListener("input", () => applyZoom(Number(zoomInp.value), zoomLbl));
        if (!bodyOnly) toolHost.appendChild(el("div", { class: "tool" }, [
            el("button", { text: "✂ 在播放位置分割", title: "先在上面的视频里拖到想分割的地方，再点这个", onclick: () => addCutAt(videoEl?.currentTime || 0) }),
            el("span", { text: "均分" }), splitN, el("span", { text: "段" }),
            el("button", { text: "均分", onclick: () => equalSplit(splitN.value) }),
            el("span", { class: "sep" }),
            el("button", { class: "danger", text: "删除本段分割", title: "把选中的这一段和相邻的一段合并（第 1 段并入下一段，其余并入上一段）", onclick: removeSplit }),
            el("button", { class: "danger", text: "清除全部分割", onclick: clearSplits }),
            el("span", { class: "sep" }),
            el("span", { text: "缩放" }), zoomInp, zoomLbl,
        ]));
        if (!bodyOnly) toolHost.appendChild(el("div", { class: "tool" }, [
            el("button", { text: "↶ 撤销", title: "撤销分割、图片轨、引导点的修改（Ctrl+Z；鼠标放在编辑器上时有效）", disabled: undoStack.length ? undefined : "disabled", onclick: () => { undo(); } }),
            el("button", { text: "↷ 重做", title: "重做（Ctrl+Shift+Z 或 Ctrl+Y）", disabled: redoStack.length ? undefined : "disabled", onclick: () => { redo(); } }),
            el("span", { class: "sep" }),
            el("span", { text: "速度" }), speedInp, speedList, speedLbl,
            el("button", { class: "tgl" + (loopSeg ? " on" : ""), text: "⟲ 循环本段", title: "播放时在当前这一段内循环，不往下一段走", onclick: () => { loopSeg = !loopSeg; renderTimeline(); } }),
            el("span", { class: "sep" }),
            el("button", { text: "提取", title: "把预览视频当前这一帧下载成 PNG 图片（快捷键 G）", onclick: saveFramePng }),
            el("span", { class: "sep" }),
            el("button", {
                class: "ai",
                text: "✨ AI 拆段",
                title: "把一段完整提示词或一两句想法，按当前视频分段规划自动拆成各段提示词",
                onclick: async () => {
                    const p = curPlan();
                    if (!p || p.error || !p.plan.length) return alert(p?.error || "请先上传源视频并确认分段规划无误。");
                    const initTxt = (st.common.prompt || "").trim() || (st.segments.length === 1 ? (st.segments[0]?.prompt || "").trim() : "");
                    const mediaList = collectSplitMedia(st, MODE_VE, active);
                    const res = await openAiSplitDialog({
                        initialText: initTxt,
                        existingGlobal: st.common.prompt || "",
                        existingSegPrompts: st.segments.map((s) => s.prompt || ""),
                        genMode: MODE_VE,
                        currentPlan: p.plan,
                        joinMode: st.ve.join || "硬切",
                        headFrames: st.ve.head || 22,
                        allowResplit: false,
                        refImage: mediaList.images[0]?.file || "",
                        media: mediaList,
                    });
                    if (!res) return;
                    if (res.writeMode === "range" && Array.isArray(res.usedPlan)) {
                        res.usedPlan.forEach((pe, idx) => {
                            if (st.segments[pe.index]) st.segments[pe.index].prompt = res.segments[idx] || "";
                        });
                    } else {
                        res.segments.forEach((txt, idx) => { if (st.segments[idx]) st.segments[idx].prompt = txt; });
                    }
                    if (res.mode !== "h3_struct" && res.updateGlobal && res.globalPrompt) st.common.prompt = res.globalPrompt;
                    commit();
                },
            }),
        ]));

        // ---- 时间轴本体
        const tl = el("div", { class: "tl" });
        const lanes = [];
        const mkRow = (label, cls, extra) => {
            const lane = el("div", { class: `lane ${cls}` });
            lanes.push(lane);
            tl.appendChild(el("div", { class: "row" }, [el("div", { class: "lab" }, [el("span", { text: label }), extra || null]), lane]));
            return lane;
        };
        // 刻度：每帧一条细线；每秒一条粗线 + 时间；放大后标出帧号
        const TF = Math.max(1, Math.round(T * VE_FPS));
        const ruler = mkRow("", "ruler");
        const laneW = Math.max(200, (tlHost.clientWidth || tlBox.clientWidth || 400) - 82) * zoom;
        const ppf = laneW / TF;
        const pps = ppf * VE_FPS;
        const kf = [1, 5, 10, 25, 50, 100, 250].find((k) => ppf * k >= 3);
        if (kf) ruler.appendChild(el("div", { class: "fine", style: `background-size:${((kf / TF) * 100).toFixed(5)}% 100%` }));
        const secStep = [1, 2, 5, 10, 30, 60, 300].find((k) => pps * k >= 6) || 600;
        const lblStep = [1, 2, 5, 10, 15, 30, 60, 120, 300, 600].find((k) => pps * k >= 54) || 600;
        for (let sec = 0; sec <= T + 1e-6; sec += secStep) {
            ruler.appendChild(el("div", { class: "tk", style: `left:${pct(sec)}` }));
            if (sec % lblStep < 1e-6) ruler.appendChild(el("div", { class: "tt", style: `left:${pct(sec)}`, text: `${Math.floor(sec / 60)}:${String(Math.round(sec % 60)).padStart(2, "0")}` }));
        }
        if (ppf >= 6) {
            const fs = [1, 5, 10, 25, 50].find((k) => ppf * k >= 26) || 100;
            for (let f = 0; f < TF; f += fs) ruler.appendChild(el("div", { class: "ft", style: `left:${(f / TF) * 100}%`, text: String(f) }));
        }
        const frameAt = (clientX, r) => Math.min(TF - 1, Math.max(0, Math.floor(((clientX - r.left) / r.width) * TF)));
        /** 在某条轨道上按下并拖动：红线和预览视频跟着走，松开后选中红线所在的那一段 */
        const startScrub = (ev, laneEl, lock) => {
            ev.preventDefault();
            const r0 = laneEl.getBoundingClientRect(); // 按下时记下轨道位置（松开前不重画）
            let lastK = active;
            const x0 = ev.clientX;
            let moved = false;
            const go = (e) => {
                if (Math.abs(e.clientX - x0) > 3) moved = true;
                const f = frameAt(e.clientX, r0);
                if (videoEl) { if (!videoEl.paused) videoEl.pause(); seekTo(frameTime(f)); }
                lastK = segAt(frameTime(f), bd);
                showRdo(e.clientX, e.clientY, `第 ${f} 帧 · ${fmtT(f / VE_FPS)}`);
            };
            go(ev);
            const up = () => {
                document.removeEventListener("mousemove", go);
                document.removeEventListener("mouseup", up);
                hideRdo();
                selKind = "seg";
                if (lock) { // 点在视频轨上的片段 = 选定这一段；只是点一下（没拖动）就让预览跳到这一段开头
                    if (!moved && segLocked && lockIdx === lastK) { // 已经选定的这一段，再点一下 = 取消选定
                        segLocked = false;
                        lockIdx = -1;
                        active = lastK;
                        renderTimeline(); renderPanel(); renderSegBar();
                        return;
                    }
                    segLocked = true;
                    lockIdx = lastK;
                    if (!moved && videoEl) { if (!videoEl.paused) videoEl.pause(); seekTo(frameTime(Math.round(bd[lastK] * VE_FPS))); }
                    active = lastK;
                    renderTimeline(); renderPanel(); renderSegBar();
                    return;
                }
                if (lastK !== active) { active = lastK; renderTimeline(); renderPanel(); renderSegBar(); }
            };
            document.addEventListener("mousemove", go);
            document.addEventListener("mouseup", up);
        };
        ruler.addEventListener("mousemove", (ev) => {
            const f = frameAt(ev.clientX, ruler.getBoundingClientRect());
            showRdo(ev.clientX, ev.clientY, `第 ${f} 帧 · ${fmtT(f / VE_FPS)}`);
        });
        ruler.addEventListener("mouseleave", hideRdo);
        ruler.addEventListener("mousedown", (ev) => { if (ev.button === 0) startScrub(ev, ruler); });
        const xToT = (clientX, rect) => {
            const r = rect || lanes[0].getBoundingClientRect();
            return Math.min(T, Math.max(0, ((clientX - r.left) / r.width) * T));
        };

        // 视频轨
        const vlane = mkRow("视频", "vlane");
        const GAP = 1.5; // 分割处断开的缝（px，每侧）
        for (let i = 0; i < n; i++) {
            const a = bd[i], b = bd[i + 1];
            const blk = el("div", { class: "blk" + (i === active ? " on" : "") + (i === hlSeg ? " hl" : "") + (segLocked && i === lockIdx ? " lk" : ""), title: `第 ${i + 1} 段：点一下选定这一段（预览跳到这一段开头，播放只播这一段）；再点一下这一段、按 Esc、或点别处取消选定；左右拖动可以定位` }, [
                el("span", { text: `第${i + 1}段` }), el("small", { text: pl?.plan?.[i] ? `${pl.plan[i].delivered - pl.plan[i].tail_cut}帧 ${((pl.plan[i].delivered - pl.plan[i].tail_cut) / VE_FPS).toFixed(2)}s` : `${(b - a).toFixed(2)}s` }),
            ]);
            blk.style.left = `calc(${pct(a)} + ${i === 0 ? 0 : GAP}px)`;
            blk.style.width = `calc(${Math.max(0, ((b - a) / T) * 100)}% - ${(i === 0 ? 0 : GAP) + (i === n - 1 ? 0 : GAP)}px)`;
            blk.style.background = COLORS[i % COLORS.length];
            vlane.appendChild(blk);
        }
        vlane.addEventListener("mousedown", (ev) => { if (ev.button !== 0 || ev.target.closest(".cut")) return; startScrub(ev, vlane, true); });
        for (let k = 0; k < n - 1; k++) {
            const h = el("div", { class: "cut", title: `分割线 ${k + 1}：${fmtT(bd[k + 1])}，左右拖动调整` });
            h.style.left = pct(bd[k + 1]);
            h.addEventListener("mousedown", (ev) => {
                ev.preventDefault();
                ev.stopPropagation();
                const r0 = lanes[0].getBoundingClientRect(); // 拖动中会重画，所以按下时就把轨道的位置记下来
                const move = (e) => {
                    const lo = (k > 0 ? st.cuts[k - 1] : 0) + 0.1;
                    const hi = (k < st.cuts.length - 1 ? st.cuts[k + 1] : T) - 0.1;
                    st.cuts[k] = Math.min(hi, Math.max(lo, xToT(e.clientX, r0)));
                    snapCuts();
                    if (!dragRaf) dragRaf = requestAnimationFrame(() => { dragRaf = 0; renderTimeline(); });
                };
                const up = () => {
                    document.removeEventListener("mousemove", move);
                    document.removeEventListener("mouseup", up);
                    commit();
                };
                document.addEventListener("mousemove", move);
                document.addEventListener("mouseup", up);
            });
            vlane.appendChild(h);
        }

        const bindImgDrop = (targetEl, onDropImg) => {
            targetEl.addEventListener("dragover", (e) => {
                if (!e.dataTransfer?.types?.includes("Files")) return;
                e.preventDefault();
                targetEl.classList.add("drag");
            });
            targetEl.addEventListener("dragleave", () => targetEl.classList.remove("drag"));
            targetEl.addEventListener("drop", async (e) => {
                targetEl.classList.remove("drag");
                const files = [...(e.dataTransfer?.files || [])].filter((f) => !f.type || f.type.startsWith("image/"));
                if (!files.length) return;
                e.preventDefault();
                e.stopPropagation();
                try {
                    const rel = await uploadFile(files[0]);
                    if (rel) onDropImg(rel, e);
                } catch (err) {
                    alert(`${files[0].name}：${err?.message || err}`);
                }
            });
        };

        // 图片轨
        st.vtracks.forEach((track, ti) => {
            const addBtn = el("button", {
                text: "＋",
                title: "给这条轨道添加一张图片（放在选中的那一段，再拖动边缘拉长）",
                onclick: async () => {
                    const picked = await openMediaPicker({ kind: "img", multiple: false, title: `图片${ti + 1} · 选择参考图` });
                    if (picked && picked[0]) addImageRel(ti, picked[0]);
                },
            });
            const lab = el("span", {}, [addBtn]);
            const lane = mkRow(`图片${ti + 1}`, "ilane", lab);
            bindImgDrop(lane, (rel) => addImageRel(ti, rel));
            for (let i = 1; i < n; i++) lane.appendChild(Object.assign(el("div", { class: "gap" }), { style: `left:${pct(bd[i])}` }));
            if (st.vtracks.length > 1 && !track.length) {
                lab.appendChild(el("button", { class: "danger", text: "×", title: "删除这条空轨道", onclick: () => { st.vtracks.splice(ti, 1); commit(); } }));
            }
            track.forEach((c, ci) => {
                const clip = el("div", { class: "clip" + (c._bad ? " bad" : "") + (clipIs(ti, c) ? " sel" : "") }, [
                    el("img", { src: viewUrl(c.file), alt: "" }),
                    el("span", { class: "cn", text: splitPath(c.file).filename }),
                    el("span", { class: "x", text: "×", title: "移除这张图", onmousedown: (e) => e.stopPropagation(), onclick: () => { track.splice(ci, 1); commit(); } }),
                    el("div", { class: "rh l" }), el("div", { class: "rh r" }),
                ]);
                clip.style.left = `calc(${pct(bd[c.a])} + 1px)`;
                clip.style.width = `calc(${((bd[c.b + 1] - bd[c.a]) / T) * 100}% - 2px)`;
                // 鼠标放上去：和引导点一样弹出缩略图，鼠标移到缩略图上点一下就放大预览
                clip.addEventListener("mouseenter", (e) => showGtip(clip, c, `图片${ti + 1} · 第${c.a + 1}${c.b > c.a ? `-${c.b + 1}` : ""}段`, e.clientX));
                clip.addEventListener("mouseleave", hideGtip);
                clip.addEventListener("mousedown", (ev) => {
                    if (ev.button !== 0 || ev.target.classList.contains("x")) return;
                    ev.preventDefault();
                    hideGtipNow();
                    focusRoot();
                    selClip = { ti, file: c.file, a: c.a };
                    selKind = "clip";
                    root.querySelectorAll(".clip.sel").forEach((x) => x.classList.remove("sel"));
                    clip.classList.add("sel");
                    const mode = ev.target.classList.contains("l") ? "l" : ev.target.classList.contains("r") ? "r" : "m";
                    const r0 = lanes[0].getBoundingClientRect();
                    const idxAt = (clientX) => segAt(xToT(clientX, r0), bd);
                    const grab = idxAt(ev.clientX);
                    const a0 = c.a, b0 = c.b, ti0 = st.vtracks.findIndex((t) => t.includes(c));
                    const trackOf = () => st.vtracks.findIndex((t) => t.includes(c));
                    const others = () => st.vtracks[trackOf()].filter((o) => o !== c);
                    const clash = (a, b) => others().some((o) => !(b < o.a || a > o.b));
                    // 竖着拖：按鼠标的高度判断落在哪条图片轨上（按下时记下各条图片轨的位置，拖动中会重画）
                    const irects = lanes.filter((l) => l.classList.contains("ilane")).map((l) => l.getBoundingClientRect());
                    const trackAtY = (y) => {
                        let best = 0, bestD = Infinity;
                        irects.forEach((r, k) => { const d = y < r.top ? r.top - y : y > r.bottom ? y - r.bottom : 0; if (d < bestD) { bestD = d; best = k; } });
                        return best;
                    };
                    const move = (e) => {
                        const idx = idxAt(e.clientX);
                        if (mode === "l") {
                            const prev = others().filter((o) => o.b < a0).pop();
                            c.a = Math.min(b0, Math.max(prev ? prev.b + 1 : 0, idx));
                        } else if (mode === "r") {
                            const next = others().find((o) => o.a > b0);
                            c.b = Math.max(a0, Math.min(next ? next.a - 1 : n - 1, idx));
                        } else {
                            const len = b0 - a0;
                            const tj = trackAtY(e.clientY), cj = trackOf();
                            if (tj !== cj && st.vtracks[tj]) { // 换轨道
                                st.vtracks[cj].splice(st.vtracks[cj].indexOf(c), 1);
                                st.vtracks[tj].push(c);
                            }
                            const na = Math.min(n - 1 - len, Math.max(0, a0 + (idx - grab)));
                            c.a = na;
                            c.b = na + len;
                            c._bad = clash(c.a, c.b); // 落点已经被这条轨道上的别的图片占了：红框，松开会回到原位
                            showRdo(e.clientX, e.clientY, c._bad ? "这里已经有图片了，松开会回到原位" : `图片${trackOf() + 1} · 第 ${c.a + 1}${c.b > c.a ? `-${c.b + 1}` : ""} 段`);
                        }
                        if (!dragRaf) dragRaf = requestAnimationFrame(() => { dragRaf = 0; renderTimeline(); });
                    };
                    const up = () => {
                        document.removeEventListener("mousemove", move);
                        document.removeEventListener("mouseup", up);
                        hideRdo();
                        if (c._bad) { // 回到原位（原来那条轨道）
                            const cj = trackOf();
                            if (cj !== ti0) { st.vtracks[cj].splice(st.vtracks[cj].indexOf(c), 1); st.vtracks[ti0].push(c); }
                            c.a = a0;
                            c.b = b0;
                        }
                        delete c._bad;
                        if (selClip && selClip.file === c.file) { // 拖动后：选中记到它的新位置
                            const tj = st.vtracks.findIndex((t) => t.includes(c));
                            if (tj >= 0) selClip = { ti: tj, file: c.file, a: c.a };
                        }
                        st.vtracks = st.vtracks.map((tr) => fixTrack(tr));
                        commit();
                    };
                    document.addEventListener("mousemove", move);
                    document.addEventListener("mouseup", up);
                });
                lane.appendChild(clip);
            });
        });
        // 引导：一条轨道，上面可以有多个引导点（一个点 = 一张图 = 一帧）；拖动点左右移动
        const gAddBtn = el("button", {
            text: "＋",
            title: "从素材库或上传选一张图，插入到当前播放位置（只做引导，不当参考图）",
            disabled: st.gpoints.length >= MAX_GUIDE ? "disabled" : undefined,
            onclick: async () => {
                const picked = await openMediaPicker({ kind: "img", multiple: false, title: "添加引导点图片" });
                if (picked && picked[0]) addGuidePointRel(picked[0]);
            },
        });
        const gl = mkRow("引导", "glane", el("span", {}, [gAddBtn]));
        if (!st.gpoints.length) {
            gl.appendChild(el("div", { class: "ghint", text: "点左侧 ＋、双击此轨道位置，或拖入图片添加引导点" }));
        }
        bindImgDrop(gl, (rel, ev) => {
            const rawF = frameAt(ev.clientX, gl.getBoundingClientRect());
            addGuidePointRel(rel, rawF);
        });
        for (const pe of (pl?.plan || [])) {
            const gap = safeHeadGap(pe);
            if (gap > 0) {
                gl.appendChild(Object.assign(el("div", {
                    class: "gban",
                    title: `第 ${pe.index + 1} 段开头前 ${gap} 帧（0.5 秒）接缝禁区：紧贴上一段锁定画面，放引导图易闪烁，拖入会自动吸附到第 ${pe.story_start + gap} 帧`,
                }), { style: `left:${(pe.story_start / TF) * 100}%;width:${(gap / TF) * 100}%` }));
            }
        }
        for (let i = 1; i < n; i++) gl.appendChild(Object.assign(el("div", { class: "gap" }), { style: `left:${pct(bd[i])}` }));
        const cutFrames = bd.slice(1, -1).map((t) => Math.round(t * VE_FPS)); // 每条分割线 = 下一段的第一帧
        const SNAP_PX = 8;
        const gLabel = (f) => {
            const e = guideSeg(f);
            if (!e) return `第 ${f} 帧`;
            const side = f === e.story_start ? " · 首帧" : f === e.story_end - e.tail_cut - 1 || f === e.story_end - 1 ? " · 末帧" : "";
            return `第 ${e.index + 1} 段${side}（第 ${f} 帧）`;
        };
        st.gpoints.forEach((g) => {
            const se = guideSeg(g.f);
            const isStart = !!se && se.index > 0 && g.f === se.story_start;       // 紧挨分割线右边的第一帧
            const isEnd = !!se && se.index < n - 1 && g.f === se.story_end - 1;   // 紧挨分割线左边的最后一帧
            const mk = el("div", {
                class: "gmark" + (g === gsel ? " on" : "") + (g.file ? "" : " empty") + (isStart ? " es" : "") + (isEnd ? " ee" : ""),
                text: g.file ? "▣" : "▢",
                title: `整条视频第 ${g.f} 帧（${fmtT(g.f / VE_FPS)}）${se ? `；第 ${se.index + 1} 段${isStart ? "首帧" : isEnd ? "末帧" : ""}` : ""}；左右拖动改帧号；点一下放大预览`,
            });
            mk.addEventListener("mouseenter", () => showGtip(mk, g));
            mk.addEventListener("mouseleave", hideGtip);
            // 标记画在这一帧的起点（和刻度、红线一致）；分割线两侧的首帧/末帧贴在各自那一边，一眼分得清
            mk.style.left = `${((isEnd ? g.f + 1 : g.f) / TF) * 100}%`;
            if (isStart) mk.style.marginLeft = "1px"; else if (isEnd) mk.style.marginLeft = "-23px";
            if (se) mk.style.borderBottom = `3px solid ${COLORS[se.index % COLORS.length]}`;
            mk.addEventListener("mousedown", (ev) => {
                ev.preventDefault();
                ev.stopPropagation();
                hideGtipNow();
                focusRoot();
                const r0 = gl.getBoundingClientRect();
                if (ev.detail >= 2) { toggleCompare(g); return; } // 双击：打开/关闭这个引导点的对比画面
                selKind = "guide";
                if (gsel !== g) selectPoint(g); else if (videoEl) seekTo(frameTime(g.f));
                const f0 = g.f;
                const pickFrame = (clientX) => {
                    const x = clientX - r0.left;
                    let f = Math.floor((x / r0.width) * TF);
                    for (const c of cutFrames) { // 靠近分割线（8 像素内）：左侧吸到上一段末帧，右侧吸到安全起点（非硬切段避开前 12 帧禁区）
                        const xc = (c / TF) * r0.width;
                        if (Math.abs(x - xc) <= SNAP_PX) { f = x < xc ? c - 1 : clampGuideFrame(c).f; break; }
                    }
                    return clampGuideFrame(Math.max(0, Math.min(TF - 1, f))).f;
                };
                const move = (e) => {
                    const f = pickFrame(e.clientX);
                    const se2 = guideSeg(f);
                    hlSeg = se2 ? se2.index : -1;
                    setPointFrame(g, f, true);
                    showRdo(e.clientX, e.clientY, gLabel(g.f));
                };
                const up = () => {
                    document.removeEventListener("mousemove", move);
                    document.removeEventListener("mouseup", up);
                    hideRdo();
                    hlSeg = -1;
                    commit();
                    updateCompare();
                };
                document.addEventListener("mousemove", move);
                document.addEventListener("mouseup", up);
            });
            gl.appendChild(mk);
        });
        gl.addEventListener("mousedown", (ev) => { if (!ev.target.closest(".gmark") && ev.button === 0) startScrub(ev, gl); });
        gl.addEventListener("dblclick", async (ev) => {
            if (ev.target.closest(".gmark") || ev.button !== 0) return;
            if (st.gpoints.length >= MAX_GUIDE) return alert(`最多 ${MAX_GUIDE} 个引导点。`);
            const rawF = frameAt(ev.clientX, gl.getBoundingClientRect());
            if (videoEl) { if (!videoEl.paused) videoEl.pause(); seekTo(frameTime(rawF)); }
            const picked = await openMediaPicker({ kind: "img", multiple: false, title: `第 ${rawF} 帧 · 选择引导点图片` });
            if (picked && picked[0]) addGuidePointRel(picked[0], rawF);
        });
        // 播放头：盖在所有轨道上
        const overlay = el("div", { class: "row", style: "position:absolute;left:0;right:0;top:4px;bottom:4px;pointer-events:none" }, [
            el("div", { style: "flex:0 0 74px" }),
            el("div", { class: "lane", style: "pointer-events:none;margin-top:0" }, [(headEl = el("div", { class: "head" }, [(headFrame = el("span", { class: "hf", text: "0" }))]))]),
        ]);
        tl.appendChild(overlay);
        tl.appendChild(el("div", { class: "row", style: "margin-top:4px" }, [
            el("div", { class: "lab" }),
            el("div", { class: "lane", style: "margin-top:0" }, [
                el("button", { text: "＋ 图片轨", title: "参考图轨道：图片盖住哪几段，那几段就输出这张参考图", disabled: st.vtracks.length >= MAX_TRACKS ? "disabled" : undefined, onclick: () => { st.vtracks.push([]); commit(); } }),
            ]),
        ]));
        const wrap = el("div", { class: "tlwrap" }, [el("div", { class: "tlin", style: `width:${zoom * 100}%` }, [tl])]);
        tlHost.appendChild(wrap);
        if (zoomCenter != null) { wrap.scrollLeft = zoomCenter * wrap.scrollWidth - wrap.clientWidth / 2; zoomCenter = null; } else wrap.scrollLeft = oldScroll;
        movePlayhead();

        // ---- 规划摘要
        infoDetail.textContent = "";
        const info = el("div", { class: "info" });
        const lines = [];
        if (pl?.error) info.appendChild(el("div", { class: "e", text: `⚠ ${pl.error}` }));
        else if (pl?.plan.length) {
            const frames = pl.plan.reduce((s, e) => s + e.delivered, 0) - pl.plan[pl.plan.length - 1].tail_cut;
            const gs = genSize();
            lines.push(`共 ${n} 段，成片 ${frames} 帧（${(frames / VE_FPS).toFixed(2)} 秒，${VE_FPS} fps）${gs ? `，原视频 ${videoEl.videoWidth}×${videoEl.videoHeight} → 缩放视频 ${gs[0]}×${gs[1]}（${mpVal() > 0 ? "最大边长=" + mpVal() : "最大边长=0，不缩放，两个视频口是同一份"}）` : ""}。分割位置会自动吸附到模型能接受的帧数上，所以实际分割线可能和你点的位置差几帧。`);
        }
        const bare = [];
        for (let i = 0; i < n; i++) if (!st.segments[i].images.length) bare.push(i + 1);
        if (bare.length) info.appendChild(el("div", { class: "w", text: `第 ${bare.join("、")} 段还没有参考图：把图片轨上的图片拉到覆盖这些段。` }));
        for (const w of pl?.warns || []) info.appendChild(el("div", { class: "w", text: w }));
        if (lines.length) info.prepend(el("div", { text: lines[0] }));
        if (pl?.plan?.length && !pl.error) {  // 逐段明细：每段起止、输出长度（帧）、秒数
            const box = el("div", { class: "segtab" });
            for (const e of pl.plan) {
                const keep = e.delivered - e.tail_cut;
                const t = `第${e.index + 1}段　${fmtT(e.story_start / VE_FPS)} → ${fmtT((e.story_end - e.tail_cut) / VE_FPS)}　`
                    + `长度输出 ${e.sampled} 帧（${(e.sampled / VE_FPS).toFixed(2)} 秒）`
                    + (e.head ? `（含往前多取的 ${e.head} 帧，合并时自动裁掉）` : "")
                    + (e.tail_cut ? `；最后一段多出 ${e.tail_cut} 帧，合并时裁掉，成片保留 ${keep} 帧（${(keep / VE_FPS).toFixed(2)} 秒）` : "");
                box.appendChild(el("div", { text: t }));
            }
            info.insertBefore(box, info.children[1] || null);
        }
        infoDetail.appendChild(info);
        refreshStatus();
        renderSegBar();
    }
    /** 缩放时间轴：保持当前看的中心位置不变 */
    function applyZoom(z, lbl) {
        const nz = Math.min(10, Math.max(1, Math.round(z * 2) / 2));
        if (nz === zoom) return;
        const w = tlHost.querySelector(".tlwrap");
        zoomCenter = w && w.scrollWidth ? (w.scrollLeft + w.clientWidth / 2) / w.scrollWidth : 0.5;
        zoom = nz;
        if (lbl) lbl.textContent = `${zoom}×`;
        else renderTimeline();
        if (lbl) renderTimeline(true);
        const zi = toolHost.querySelector("input[type=range]");
        if (zi && Number(zi.value) !== zoom) zi.value = String(zoom);
        const zl = zi?.nextSibling;
        if (zl && !lbl) zl.textContent = `${zoom}×`;
    }

    /* ---------------------------------------------------------------- 选中段信息 + 提示词 */
    function renderPanel() {
        panelBox.textContent = "";
        if (!st.video.file) return;
        const n = st.segments.length;
        if (active >= n) active = n - 1;
        const pl = curPlan();
        const refs = (i) => st.segments[i].images;
        let curTa = null;
        /** 在提示词光标处插入标签 */
        const insertTag = (tag) => {
            const ta = curTa;
            if (!ta) return;
            const a = ta.selectionStart ?? ta.value.length, b = ta.selectionEnd ?? a;
            ta.value = ta.value.slice(0, a) + tag + ta.value.slice(b);
            ta.focus();
            ta.selectionStart = ta.selectionEnd = a + tag.length;
            ta.dispatchEvent(new Event("input"));
        };
        const refRow = (i) => {
            const row = el("div", { class: "refs" }, [el("span", { text: `第 ${i + 1} 段的参考图（点一下在提示词光标处插入标签）：` })]);
            row.appendChild(el("button", { text: "源视频 <Video 1>", title: "在光标处插入 <Video 1>（源视频片段）", onclick: () => insertTag("<Video 1>") }));
            const cI = st.common.images || [], sI = st.segments[i]?.images || [];
            if (!cI.length && !sI.length) row.appendChild(el("span", { text: "（无）" }));
            [...cI, ...sI].forEach((it, idxAll) => {
                const tok = `<Picture ${idxAll + 1}>`;
                const lab = `图${idxAll + 1}`;
                const rc = el("div", { class: "rc", title: `${splitPath(it.file).filename}\n点击：插入 ${tok}`, style: "cursor:pointer", onmousedown: (ev) => ev.preventDefault(), onclick: () => insertTag(tok) }, [
                    el("img", { src: viewUrl(it.file), alt: "" }), el("b", { text: lab }),
                    el("i", { text: "🔍", title: "查看大图", style: "position:absolute;right:0;bottom:0;font-size:11px;font-style:normal;background:#000a;padding:0 2px;cursor:zoom-in",
                        onmousedown: (ev) => ev.stopPropagation(),
                        onclick: (ev) => { ev.stopPropagation(); openViewer("img", viewUrl(it.file), splitPath(it.file).filename); } }),
                ]);
                row.appendChild(rc);
            });
            return row;
        };

        // 选中段信息
        const e = pl?.plan?.[active];
        const head = el("div", { class: "bar" }, [
            el("b", { text: `第 ${active + 1} 段` }),
            el("span", { class: "hint", text: e ? `${fmtT(e.story_start / VE_FPS)} – ${fmtT(e.story_end / VE_FPS)}　长度输出 ${e.sampled} 帧（${(e.sampled / VE_FPS).toFixed(2)} 秒）` : "" }),
        ]);

        const getVeMentions = () => {
            const m = collectSplitMedia(st, MODE_VE, active);
            return [
                ...m.videos.filter((x) => x.tag).map((x) => ({ kind: "vid", tag: x.tag, label: x.label, name: x.name, file: x.file })),
                ...m.images.filter((x) => x.tag).map((x) => ({ kind: "img", tag: x.tag, label: x.label, name: x.name, file: x.file })),
            ];
        };
        const box = el("div", { class: "pbox" });
        const gta = el("textarea", { placeholder: "全局提示词（支持直接键入 @ 选图）：对所有段生效的人物、画风等；某段留空时用它" });
        gta.value = st.common.prompt || "";
        const gLinked = inputLinked(node, GLOBAL_INPUT);
        gta.disabled = gLinked;
        gta.addEventListener("focus", () => { curTa = gta; });
        gta.addEventListener("input", () => { st.common.prompt = gta.value; lastSnap = snapNow(); save(); });
        attachInlineAtMention(gta, getVeMentions);
        box.appendChild(el("div", { class: "hint", text: gLinked ? "全局提示词已由连线提供，这里写的内容不使用。" : "全局提示词（支持键入 @ 或点下方缩略图插标签）：段落留空时直接输出它；下游接「视频提示词（AI当导演）」时，始终作为全片统一基调与大纲一起生效。" }));
        box.appendChild(gta);
        box.appendChild(el("div", { class: "bar" }, [el("b", { text: `第 ${active + 1} 段提示词` })]));
        const ta = el("textarea", { placeholder: `第 ${active + 1} 段的提示词（支持键入 @ 选图）；留空则使用全局提示词` });
        ta.value = st.segments[active]?.prompt || "";
        curTa = ta;
        const sLinked = inputLinked(node, segInputName(active + 1));
        ta.disabled = sLinked;
        ta.addEventListener("focus", () => { curTa = ta; });
        ta.addEventListener("input", () => { st.segments[active].prompt = ta.value; lastSnap = snapNow(); save(); });
        attachInlineAtMention(ta, getVeMentions);
        box.appendChild(ta);
        if (sLinked) box.appendChild(el("div", { class: "hint", text: `第 ${active + 1} 段提示词已由连线提供，这里写的内容不使用。` }));
        box.appendChild(refRow(active));
        if (!String(st.segments[active]?.prompt || "").trim()) box.appendChild(el("div", { class: "hint", text: `这一段留空，实际使用全局提示词：${st.common.prompt || "（全局提示词也是空的）"}` }));
        panelBox.append(head, box);
        renderGuideBox();
    }

    /** 引导区：点的列表（标签式）+ 选中点的控制（帧号 / ◀ ▶ / 换图 / 删除 / 对比） */
    function renderGuideBox() {
        guideBox.textContent = "";
        if (!st.video.file) return;
        const box = el("div", { class: "gbox" });
        const total = totalFrames();
        box.appendChild(el("div", { class: "bar" }, [
            el("b", { text: "引导" }),
            el("button", {
                text: "＋ 添加引导点",
                title: "从素材库或上传选一张图，插到当前播放位置那一帧（只做引导，不当参考图）",
                disabled: st.gpoints.length >= MAX_GUIDE ? "disabled" : undefined,
                onclick: async () => {
                    const picked = await openMediaPicker({ kind: "img", multiple: false, title: "添加引导点图片" });
                    if (picked && picked[0]) addGuidePointRel(picked[0]);
                },
            }),
            el("span", { class: "hint", text: "一个点 = 一张图 = 一帧。第 1 段可放首帧；第 2 段起自动避开开头 12 帧接缝禁区。右边最后「引导」口接「H3 批量添加引导」。" }),
        ]));
        if (!st.gpoints.length) {
            if (guideGuardNote) box.appendChild(el("div", { class: "gwarn", text: guideGuardNote }));
            guideBox.appendChild(box);
            return;
        }
        const chips = el("div", { class: "chips" });
        st.gpoints.forEach((g, i) => chips.appendChild(el("button", {
            class: "chip" + (g === gsel ? " on" : ""), text: `${i + 1} · 第${g.f}帧`,
            title: g.file ? splitPath(g.file).filename : "（还没有图片）", onclick: () => selectPoint(g),
        })));
        box.appendChild(chips);
        const g = gsel;
        if (!g) box.appendChild(el("div", { class: "hint", text: "点上面的标签（或时间轴上的黄色标记）选中一个引导点。" }));
        else {
            const num = el("input", { type: "number", min: "0", max: String(Math.max(0, total - 1)), value: String(g.f), title: "整条视频里的第几帧（从 0 数，24 fps）" });
            num.addEventListener("change", () => setPointFrame(g, parseInt(num.value, 10) || 0, true));
            const e = guideSeg(g.f);
            const gap = safeHeadGap(e);
            box.appendChild(el("div", { class: "gc" }, [
                el("span", { text: "第" }), num, el("span", { text: "帧" }),
                el("button", { text: "◀", title: "上一帧", onclick: () => setPointFrame(g, g.f - 1, true) }),
                el("button", { text: "▶", title: "下一帧", onclick: () => setPointFrame(g, g.f + 1, true) }),
                el("span", { text: `${fmtT(g.f / VE_FPS)}　${e ? `落在第 ${e.index + 1} 段，段内第 ${g.f - e.story_start + (e.head || 0)} 帧（从 0 数${e.head ? `，已含本段往前多取的 ${e.head} 帧` : ""}）` : "超出视频范围，或分段规划有错"}` }),
            ]));
            box.appendChild(el("div", { class: "gc" }, [
                el("span", { text: g.file ? `图片：${splitPath(g.file).filename}` : "还没有图片" }),
                el("button", {
                    text: g.file ? "换图" : "选择图片",
                    onclick: async () => {
                        const picked = await openMediaPicker({ kind: "img", multiple: false, current: g.file, title: "选择引导图" });
                        if (picked && picked[0]) setPointImageRel(g, picked[0]);
                    },
                }),
                el("button", { class: "danger", text: "删除", onclick: () => { st.gpoints.splice(st.gpoints.indexOf(g), 1); gsel = null; commit(); updateCompare(); } }),
            ]));
            if (guideGuardNote || (e && gap > 0 && g.f === e.story_start + gap)) {
                box.appendChild(el("div", {
                    class: "gwarn",
                    text: guideGuardNote || `🛡 防呆提示：第 ${e.index + 1} 段开头前 ${gap} 帧（0.5 秒）为接缝过渡禁区，当前停在本段最早安全起点（段内第 ${g.f - e.story_start + (e.head || 0)} 帧，17 帧黄金位）。`,
                }));
            }
        }
        guideBox.appendChild(box);
    }

    /* ---------------------------------------------------------------- 抓取当前帧 */
    /** 把预览视频当前这一帧画到画布上，返回 PNG（原视频分辨率） */
    const frameBlob = () => new Promise((resolve, reject) => {
        if (!videoEl || !videoEl.videoWidth) return reject(new Error("视频还没有加载好。"));
        const go = () => {
            try {
                const c = document.createElement("canvas");
                c.width = videoEl.videoWidth;
                c.height = videoEl.videoHeight;
                c.getContext("2d").drawImage(videoEl, 0, 0);
                c.toBlob((b) => (b ? resolve(b) : reject(new Error("截取画面失败。"))), "image/png");
            } catch (err) { reject(err); }
        };
        if (videoEl.seeking) videoEl.addEventListener("seeked", go, { once: true }); else go();
    });
    const saveFramePng = async () => {
        try {
            const f = curFrame();
            const b = await frameBlob();
            // 默认文件名：分秒_整段帧号，例如整段第 25 帧（第 1 秒）→ 001_25.png（分钟 1 位 + 秒 2 位，按 24 fps 换算）
            const sec = Math.floor(f / VE_FPS);
            const a = document.createElement("a");
            a.href = URL.createObjectURL(b);
            a.download = `${Math.floor(sec / 60)}${String(sec % 60).padStart(2, "0")}_${f}.png`;
            document.body.appendChild(a);
            a.click();
            a.remove();
            setTimeout(() => URL.revokeObjectURL(a.href), 4000);
        } catch (err) { alert(`保存当前帧失败：${err?.message || err}`); }
    };

    /* ---------------------------------------------------------------- 键盘（鼠标放在编辑器上才生效） */
    /** 跳到整条视频的第 f 帧（暂停），并选中它所在的那一段 */
    const gotoFrame = (f) => {
        const tf = totalFrames();
        if (!videoEl || !(tf > 0)) return;
        f = Math.max(0, Math.min(tf - 1, Math.round(f)));
        if (!videoEl.paused) videoEl.pause();
        seekTo(frameTime(f));
        const k = segAt(frameTime(f), bounds());
        selKind = "seg";
        if (k !== active) { active = k; renderTimeline(); renderPanel(); renderSegBar(); }
    };
    /** 跳到上一个（dir<0）/ 下一个（dir>0）分割点（每段第一帧）或引导点 */
    const jumpPoint = (dir) => {
        const cur = curFrame();
        const pts = new Set([0]);
        const p = curPlan();
        if (p && !p.error) p.plan.forEach((e) => pts.add(e.story_start));
        st.gpoints.forEach((g) => pts.add(g.f));
        const arr = [...pts].sort((a, b) => a - b);
        const tgt = dir < 0 ? [...arr].reverse().find((x) => x < cur) : arr.find((x) => x > cur);
        if (tgt !== undefined) gotoFrame(tgt);
    };
    let hover = false;
    let nudgeTimer = null;
    root.addEventListener("mouseenter", () => { hover = true; });
    root.addEventListener("mouseleave", () => { hover = false; });
    const onKey = (e) => {
        if (!root.isConnected) { window.removeEventListener("keydown", onKey, true); return; }
        if (e.altKey || !(hover || root.contains(document.activeElement))) return;
        if (document.querySelector(".h3ms-lb, .h3ms-pk")) return; // 放大预览或素材弹窗开着：键盘归弹窗
        const t = e.target, tag = t && t.tagName;
        const typing = tag === "TEXTAREA" || tag === "SELECT" || !!(t && t.isContentEditable)
            || (tag === "INPUT" && !["range", "checkbox", "radio", "button", "file"].includes(t.type));
        if (typing) return; // 在输入框里打字：方向键、空格照常
        const k = e.key;
        if (k === "Escape" && segLocked) { // Esc：取消片段选定
            segLocked = false;
            lockIdx = -1;
            renderTimeline();
            e.preventDefault(); e.stopPropagation();
            return;
        }
        const mod = e.ctrlKey || e.metaKey;
        if (mod) {
            if (k === "z" || k === "Z" || k === "y" || k === "Y") {
                const wantRedo = k === "y" || k === "Y" || e.shiftKey;
                if (wantRedo ? redo() : undo()) { e.preventDefault(); e.stopPropagation(); }
            }
            return;
        }
        const guideOn = selKind === "guide" && gsel && st.gpoints.includes(gsel);
        const clipOn = selKind === "clip" && !!findSelClip();
        if (clipOn && k === "Escape") { // Esc：取消选中图片块
            selClip = null; selKind = "seg";
            renderTimeline(true);
            e.preventDefault(); e.stopImmediatePropagation();
            return;
        }
        if (k === "Delete" || k === "Backspace") {
            // 删除最后点的那个：图片块删图片块；引导点删引导点；片段就并入上一段（第 1 段并入下一段）
            if (clipOn) {
                const cc = findSelClip(), tr = st.vtracks[selClip.ti];
                tr.splice(tr.indexOf(cc), 1);
                selClip = null; selKind = "seg";
                commit();
            }
            else if (guideOn) { st.gpoints.splice(st.gpoints.indexOf(gsel), 1); gsel = null; selKind = "seg"; commit(); updateCompare(); }
            else if (st.segments.length > 1) removeSplit();
            else return;
            e.preventDefault(); e.stopImmediatePropagation();
            return;
        }
        if (guideOn && (k === "ArrowLeft" || k === "ArrowRight")) {
            // 选中了引导点：左右键挪它的帧号（Shift 一次 10 帧），预览跟着走；停手后再记一次撤销
            const g = gsel;
            setPointFrame(g, g.f + (k === "ArrowLeft" ? -1 : 1) * (e.shiftKey ? 10 : 1), false);
            if (videoEl) { if (!videoEl.paused) videoEl.pause(); seekTo(frameTime(g.f)); }
            clearTimeout(nudgeTimer);
            nudgeTimer = setTimeout(() => { if (root.isConnected) { commit(); updateCompare(); } }, 400);
            e.preventDefault(); e.stopImmediatePropagation();
            return;
        }
        if (guideOn && k === "Escape") { // Esc：取消选中引导点，方向键回到移动播放头
            gsel = null; selKind = "seg";
            renderTimeline(true); renderGuideBox(); updateCompare();
            e.preventDefault(); e.stopImmediatePropagation();
            return;
        }
        if (!videoEl || !(totalFrames() > 0)) return;
        let handled = true;
        if (k === "g" || k === "G") saveFramePng();
        else if (k === "ArrowLeft") gotoFrame(curFrame() - (e.shiftKey ? 10 : 1));
        else if (k === "ArrowRight") gotoFrame(curFrame() + (e.shiftKey ? 10 : 1));
        else if (k === "ArrowUp") jumpPoint(-1);
        else if (k === "ArrowDown") jumpPoint(1);
        else if (k === "Home") gotoFrame(0);
        else if (k === "End") gotoFrame(totalFrames() - 1);
        else if (k === " " && tag !== "BUTTON" && !(tag === "INPUT" && ["checkbox", "radio", "file", "button"].includes(t.type))) {
            if (videoEl.paused) videoEl.play().catch(() => {}); else videoEl.pause();
        } else handled = false;
        if (handled) { e.preventDefault(); e.stopPropagation(); }
    };
    // 挂在 window 的捕获阶段：比 ComfyUI 自己的快捷键先收到，Del 不会被当成「删除画布上选中的节点」
    window.addEventListener("keydown", onKey, true);
    /** 选定的片段：点了视频轨上的片段、预览视频、工具栏以外的地方，就自动取消选定 */
    const onDown = (e) => {
        if (!root.isConnected) { document.removeEventListener("mousedown", onDown, true); document.removeEventListener("pointerdown", onDown, true); return; }
        if (!segLocked) return;
        const t = e.target;
        if (t && t.closest && root.contains(t) && (t.closest(".vlane") || t.closest(".vwrap") || t.closest(".tool"))) return;
        if (t && t.closest && t.closest(".h3-gtip,.h3-rdo")) return;
        segLocked = false;
        lockIdx = -1;
        root.querySelectorAll(".blk.lk").forEach((x) => x.classList.remove("lk")); // 只去掉高亮，不重画（重画会让这一下点击落空）
    };
    document.addEventListener("mousedown", onDown, true);
    document.addEventListener("pointerdown", onDown, true); // 点画布空白处时 ComfyUI 可能不再发 mousedown，所以两种事件都听

    /* ---------------------------------------------------------------- 对外接口（和 H3 多段输入的编辑器一致） */
    const load = () => {
        let data = null;
        try { data = dataWidget.value ? JSON.parse(dataWidget.value) : null; } catch (_) { data = null; }
        st = parse(data);
        derive();
        active = 0;
        videoFile = "";
        undoStack.length = 0;
        redoStack.length = 0;
        lastSnap = snapNow();
        renderTop();
        renderTimeline();
        renderPanel();
        syncOutputs();
    };
    const destroy = () => {
        clearInterval(headTimer);
        cancelAnimationFrame(raf);
        window.removeEventListener("keydown", onKey, true);
        document.removeEventListener("mousedown", onDown, true);
        document.removeEventListener("pointerdown", onDown, true);
    };
    return {
        root, load, destroy, getState: () => st, validDone, setProgress,
        getTask: () => st.progress?.task || "",
        rerender: () => { renderTop(); renderTimeline(); renderPanel(); },
        settingsChanged: () => commit(),
        refreshLive: () => { syncOutputs(); refreshStatus(); },
        setRunText: (t) => { runText = t || ""; refreshStatus(); },
    };
}



/* ================================================================= 参考生视频 / 首尾帧视频：全轨道时间轴编辑器 */
const SYNTH_CSS = `
.h3ve .ilane.vid{background-color:#1b1e26}
.h3ve .ilane.aud{background-color:#201b26}
.h3ve .clip.vid{border-color:#68a;background:#26334d}
.h3ve .clip.aud{border-color:#96a;background:#3a264d}
.h3ve .clip .aplay{background:#0007;border:1px solid #a8d;color:#eef;border-radius:3px;padding:0 5px;font-size:11px;cursor:pointer;flex:0 0 auto}
.h3ve .flane{height:68px;margin-top:4px;background:#1a1c20;border-radius:4px}
.h3ve .flseg{position:absolute;top:2px;bottom:2px;border:1px solid #3c424d;border-radius:5px;background:#232730;display:flex;align-items:center;justify-content:space-between;gap:4px;padding:3px 6px;overflow:hidden}
.h3ve .flseg.on{border-color:#7bc695;box-shadow:0 0 0 1px #7bc695 inset}
.h3ve .flslot{flex:1;min-width:0;height:100%;border:1px dashed #4a5260;border-radius:4px;background:#16181d;display:flex;align-items:center;gap:5px;padding:2px 4px;cursor:pointer;position:relative;overflow:hidden}
.h3ve .flslot.has{border-style:solid;border-color:#5a7b9c;background:#1f2836}
.h3ve .flslot.drag{outline:2px dashed #6ad;background:#22303a}
.h3ve .flslot img{height:100%;aspect-ratio:1/1;object-fit:cover;border-radius:3px;flex:0 0 auto;cursor:zoom-in}
.h3ve .flslot .fltxt{font-size:11px;color:#cdd;overflow:hidden;text-overflow:ellipsis;white-space:nowrap;flex:1;min-width:0}
.h3ve .flslot .flx{background:#0008;color:#fcc;border-radius:3px;padding:0 4px;font-size:11px;cursor:pointer;flex:0 0 auto}
.h3ve .flarr{color:#789;font-size:12px;flex:0 0 auto}
.h3ve .flrelay{position:absolute;top:50%;transform:translate(-50%,-50%);z-index:5;padding:1px 6px!important;font-size:11px!important;border-radius:10px!important;background:#2b2f38!important;border:1px solid #5c6475!important;color:#cde!important}
.h3ve .flrelay.linked{background:#2d5a3f!important;border-color:#58b87c!important;color:#fff!important}
.h3ve .qlen{display:flex;flex-wrap:wrap;align-items:center;gap:5px;margin:4px 0 6px}
.h3ve .qlen button{padding:2px 7px!important;font-size:11px!important}
`;
let synthCssDone = false;

function buildSynthTimelineEditor(node, dataWidget, modeWidget, D) {
    const { app, el, viewUrl, uploadFile, splitPath, openViewer, openMediaPicker, openAiSplitDialog, findActivePrefixWidget, hashText, VE_FPS, injectCss } = D;
    injectCss();
    if (!veCssDone) {
        veCssDone = true;
        const s = document.createElement("style");
        s.textContent = VE_CSS;
        document.head.appendChild(s);
    }
    if (!synthCssDone) {
        synthCssDone = true;
        const s = document.createElement("style");
        s.textContent = SYNTH_CSS;
        document.head.appendChild(s);
    }
    const COLORS = ["#3d6b4f", "#4a5f8a", "#8a5a3d", "#6a4a8a", "#3d7a80", "#8a3d5a", "#6a7a3d", "#5a5a5a"];
    const TRACK_CFG = {
        img: { field: "vtracks", maxTracks: 9, label: "图片", cls: "ilane", kind: "img", cn: "参考图", accept: "image/*" },
        vid: { field: "vidtracks", maxTracks: 3, label: "视频", cls: "ilane vid", kind: "vid", cn: "参考视频", accept: "video/*" },
        aud: { field: "audtracks", maxTracks: 3, label: "音频", cls: "ilane aud", kind: "aud", cn: "参考音频", accept: "audio/*" },
    };

    const mkSeg = (frames = SYNTH_DEFAULT_FRAMES) => ({
        prompt: "", frames, join: null, first: null, last: null, guides: [], images: [], videos: [], audios: [],
    });
    const blank = () => ({
        version: 1, tl_v2: true,
        common: { prompt: "", images: [], videos: [], audios: [] },
        segments: [mkSeg(SYNTH_DEFAULT_FRAMES)],
        video: { file: "", start: 0, end: 0, duration: 0 }, cuts: [],
        ve: { head: 22, join: "硬切" },
        vtracks: [[]], vidtracks: [[]], audtracks: [[]], gpoints: [],
        progress: { done: 0, fps: [], task: "" }, ui: {},
    });

    let st = blank();
    let active = 0;
    let playFrame = 0;
    let runText = "";
    let statusBox = null;
    let headEl = null;
    let headFrame = null;
    let dragRaf = 0;
    let gsel = null;
    let selKind = "seg"; // "seg" | "guide" | "clip"
    let selClip = null;  // { field, ti, file, a }
    let zoom = 1;
    let zoomCenter = null;
    let hlSeg = -1;
    let restoring = false;
    let lastSnap = null;
    const undoStack = [], redoStack = [];
    let playingAudio = null;
    let playingBtn = null;

    const isFL = () => modeWidget?.value === MODE_FL;
    const clipIs = (field, ti, c) => !!selClip && selClip.field === field && selClip.ti === ti && selClip.file === c.file && selClip.a === c.a;
    const findSelClip = () => {
        const tr = selClip && st[selClip.field]?.[selClip.ti];
        return tr ? tr.find((c) => c.file === selClip.file && c.a === selClip.a) || null : null;
    };

    const root = el("div", { class: "h3ms h3ve h3synth" });
    root.tabIndex = -1;
    root.style.outline = "none";
    const focusRoot = () => {
        const a = document.activeElement;
        if (a && a !== root && (a.tagName === "TEXTAREA" || a.tagName === "INPUT") && a.blur) a.blur();
        try { root.focus({ preventScroll: true }); } catch (_) {}
    };

    const tlBox = el("div");
    const toolHost = el("div");
    const tlHost = el("div");
    tlBox.append(toolHost, tlHost);
    const guideBox = el("div");
    const panelBox = el("div");
    const infoBox = el("div");
    const infoDetail = el("div");
    statusBox = el("div", { class: "status" });
    infoBox.append(infoDetail, statusBox);
    root.append(tlBox, guideBox, panelBox, infoBox);

    /* ---------------------------------------------------------------- 轨道整理与旧数据迁移 */
    function fixTrack(track) {
        const t = (Array.isArray(track) ? track : []).slice().sort((x, y) => x.a - y.a);
        const out = [];
        for (const c of t) {
            const p = out[out.length - 1];
            if (p && c.a <= p.b) {
                if (p.file === c.file) p.b = Math.max(p.b, c.b);
            } else {
                out.push({ file: c.file, a: c.a, b: c.b });
            }
        }
        return out;
    }

    function itemsToTracks(commonItems, segItemsList, n, maxTracks) {
        const tracks = [];
        const place = (file, a, b) => {
            for (const tr of tracks) {
                if (!tr.some((c) => !(b < c.a || a > c.b))) {
                    tr.push({ file, a, b });
                    return;
                }
            }
            if (tracks.length < maxTracks) tracks.push([{ file, a, b }]);
        };
        for (const it of commonItems || []) {
            if (it?.file) place(it.file, 0, Math.max(0, n - 1));
        }
        for (let i = 0; i < n; i++) {
            for (const it of segItemsList[i] || []) {
                if (it?.file) place(it.file, i, i);
            }
        }
        return tracks.length ? tracks.map(fixTrack) : [[]];
    }

    function parseTracks(raw, n, maxTracks) {
        const out = [];
        for (const tr of Array.isArray(raw) ? raw : []) {
            const clips = [];
            for (const c of Array.isArray(tr) ? tr : []) {
                const file = String(c?.file || "").replace(/\\/g, "/").trim();
                const a = parseInt(c?.a, 10);
                const b = parseInt(c?.b, 10);
                if (file && Number.isInteger(a) && Number.isInteger(b) && a >= 0 && b >= a && b < n) {
                    clips.push({ file, a, b });
                }
            }
            out.push(fixTrack(clips));
        }
        return out.length ? out.slice(0, maxTracks) : [[]];
    }

    const mapAllClips = (fn) => {
        for (const cfg of Object.values(TRACK_CFG)) {
            st[cfg.field] = (st[cfg.field] || [[]]).map((tr) => fixTrack(tr.map((c) => {
                const [a, b] = fn(c.a, c.b);
                return { file: c.file, a, b };
            }).filter((c) => c.b >= c.a)));
        }
    };

    const parse = (data) => {
        const s = blank();
        if (!data || typeof data !== "object") return s;
        const c = data.common || {};
        s.common.prompt = String(c.prompt || "");
        const rawSegsIn = Array.isArray(data.segments) && data.segments.length ? data.segments : [mkSeg()];
        const savedSynth = Array.isArray(data.synth_segs) && data.synth_segs.length ? data.synth_segs : null;
        const segsRaw = (savedSynth && !(Array.isArray(data.cuts) && data.cuts.length))
            ? savedSynth.map((ss, idx) => ({
                ...ss,
                prompt: rawSegsIn[idx]?.prompt !== undefined ? rawSegsIn[idx].prompt : ss.prompt,
            }))
            : rawSegsIn;
        const n = segsRaw.length;
        s.segments = segsRaw.map((sr) => {
            const g = mkSeg(Number.isFinite(Number(sr?.frames)) ? Math.max(5, Math.min(360, Math.round(Number(sr.frames)))) : SYNTH_DEFAULT_FRAMES);
            g.prompt = String(sr?.prompt || "");
            g.first = cleanItems(sr?.first ? [sr.first] : [])[0] || null;
            g.last = cleanItems(sr?.last ? [sr.last] : [])[0] || null;
            g.guides = cleanItems(sr?.guides);
            for (const k of KIND_ORDER) g[KINDS[k].key] = cleanItems(sr?.[KINDS[k].key]);
            return g;
        });
        const hasVtracks = Array.isArray(data.vtracks) && data.vtracks.some((tr) => Array.isArray(tr) && tr.length);
        const hasLegacyImg = (Array.isArray(c.images) && c.images.length) || s.segments.some((sg) => sg.images.length);
        s.vtracks = (hasVtracks || !hasLegacyImg)
            ? parseTracks(data.vtracks, n, TRACK_CFG.img.maxTracks)
            : itemsToTracks(cleanItems(c.images), s.segments.map((sg) => sg.images), n, TRACK_CFG.img.maxTracks);

        const hasVidTracks = Array.isArray(data.vidtracks) && data.vidtracks.some((tr) => Array.isArray(tr) && tr.length);
        const hasLegacyVid = (Array.isArray(c.videos) && c.videos.length) || s.segments.some((sg) => sg.videos.length);
        s.vidtracks = (hasVidTracks || !hasLegacyVid)
            ? parseTracks(data.vidtracks, n, TRACK_CFG.vid.maxTracks)
            : itemsToTracks(cleanItems(c.videos), s.segments.map((sg) => sg.videos), n, TRACK_CFG.vid.maxTracks);

        const hasAudTracks = Array.isArray(data.audtracks) && data.audtracks.some((tr) => Array.isArray(tr) && tr.length);
        const hasLegacyAud = (Array.isArray(c.audios) && c.audios.length) || s.segments.some((sg) => sg.audios.length);
        s.audtracks = (hasAudTracks || !hasLegacyAud)
            ? parseTracks(data.audtracks, n, TRACK_CFG.aud.maxTracks)
            : itemsToTracks(cleanItems(c.audios), s.segments.map((sg) => sg.audios), n, TRACK_CFG.aud.maxTracks);

        const vd = data.ve && typeof data.ve === "object" ? data.ve : {};
        s.ve = { head: snapHead(vd.head), join: (vd.join === "复制" || vd.join === "引导") ? vd.join : "硬切" };
        const rawG = Array.isArray(data.gpoints) ? data.gpoints : [];
        if (rawG.length) {
            s.gpoints = rawG.slice(0, MAX_GUIDE_POINTS).map((g) => ({
                file: String(g?.file || "").replace(/\\/g, "/").trim(),
                f: Math.max(0, parseInt(g?.f, 10) || 0),
            }));
        } else if (s.segments.some((sg) => sg.guides.length)) {
            const pl0 = synthPlan(s).plan;
            const pts = [];
            s.segments.forEach((sg, idx) => {
                const pe = pl0[idx];
                if (!pe || !sg.guides.length) return;
                const gap = (idx > 0 && pe.head > 0) ? Math.min(12, Math.max(0, pe.delivered - 5)) : 0;
                const f0 = pe.story_start + gap;
                sg.guides.forEach((gd, gi) => {
                    if (pts.length < MAX_GUIDE_POINTS && gd.file) pts.push({ file: gd.file, f: f0 + gi });
                });
            });
            s.gpoints = pts;
        }
        const pr = data.progress || {};
        s.progress = {
            done: Math.max(0, parseInt(pr.done, 10) || 0),
            fps: Array.isArray(pr.fps) ? pr.fps.map(String) : [],
            task: typeof pr.task === "string" ? pr.task : "",
        };
        if (data.video && typeof data.video === "object") s.video = data.video;
        if (Array.isArray(data.cuts)) s.cuts = data.cuts;
        return s;
    };

    /** 读取下游「H3 潜空间前缀复制」设置 */
    const graphHead = () => {
        try {
            const v = findActivePrefixWidget("重叠帧数", (x) => Number.isInteger(x) && x > 0);
            if (v != null) return snapHead(v);
        } catch (_) {}
        return 22;
    };
    const graphJoin = () => {
        try {
            const j = findActivePrefixWidget("衔接方式", (x) => ["硬切", "复制", "引导", "图片引导"].includes(x));
            return (j === "复制" || j === "引导") ? j : "硬切";
        } catch (_) {}
        return "硬切";
    };
    const syncSettings = () => {
        st.ve.join = graphJoin();
        st.ve.head = graphHead();
    };
    const headTimer = setInterval(() => {
        try {
            if (node.graph === null) { clearInterval(headTimer); return; }
            if (getW(node, MODE_WIDGET)?.value === MODE_VE) return;
            if (graphHead() !== st.ve.head || graphJoin() !== st.ve.join) commit();
        } catch (_) {}
    }, 1000);

    /** 把轨道与帧网格同步写回 st.segments，保证后端无前端脚本时也能直接读取 */
    const derive = () => {
        syncSettings();
        st.tl_v2 = true;
        st.common.images = [];
        st.common.videos = [];
        st.common.audios = [];
        const n = st.segments.length;
        const pl = synthPlan(st).plan;
        for (let i = 0; i < n; i++) {
            const seg = st.segments[i];
            if (pl[i]) seg.frames = pl[i].sampled;
            seg.images = [];
            for (const tr of st.vtracks) for (const c of tr) if (c.a <= i && i <= c.b) seg.images.push({ file: c.file });
            seg.videos = [];
            for (const tr of st.vidtracks) for (const c of tr) if (c.a <= i && i <= c.b) seg.videos.push({ file: c.file });
            seg.audios = [];
            for (const tr of st.audtracks) for (const c of tr) if (c.a <= i && i <= c.b) seg.audios.push({ file: c.file });
        }
        st.synth_segs = st.segments.map((sg) => ({
            prompt: sg.prompt || "",
            frames: sg.frames || SYNTH_DEFAULT_FRAMES,
            first: sg.first || null,
            last: sg.last || null,
        }));
    };

    const curPlan = () => synthPlan(st);
    const totalFrames = () => Math.max(5, curPlan().total);
    const totalT = () => totalFrames() / VE_FPS;
    const bounds = (pl) => {
        const p = pl || curPlan();
        const b = [0];
        for (const e of p.plan) b.push(e.story_end / VE_FPS);
        return b;
    };
    const segAt = (t, bd) => {
        let k = 0;
        for (let i = 0; i < st.segments.length; i++) if (t >= bd[i] - 1e-6) k = i;
        return k;
    };
    const guideSeg = (f) => {
        const p = curPlan();
        const tf = p.total;
        if (f < 0 || f >= tf) return null;
        return p.plan.find((e) => e.story_start <= f && f < e.story_end) || null;
    };
    let guideGuardNote = "";
    const safeHeadGap = (e) => (e && e.index > 0 && (e.head || 0) > 0 ? Math.min(12, Math.max(0, (e.delivered || 0) - 5)) : 0);
    const clampGuideFrame = (rawF) => {
        const tf = totalFrames();
        let f = Math.max(0, Math.min(tf - 1, Math.round(Number(rawF) || 0)));
        const e = guideSeg(f);
        const gap = safeHeadGap(e);
        if (e && gap > 0 && f < e.story_start + gap) {
            const safeF = Math.min(tf - 1, e.story_start + gap);
            return { f: safeF, clamped: safeF !== f, seg: e, gap };
        }
        return { f, clamped: false, seg: e, gap };
    };

    const syncOutputs = () => {
        syncPromptInputs(node, st.segments.length);
        if (isFL()) {
            applyDynamicOutputs(node, flLayoutSpec());
        } else {
            applyDynamicOutputs(node, refLayoutFromState(st));
        }
    };

    const save = () => {
        derive();
        const text = JSON.stringify(st);
        if (dataWidget.value !== text) {
            dataWidget.value = text;
            try { dataWidget.callback?.(text); } catch (_) {}
            app.graph?.setDirtyCanvas?.(true, true);
        }
        syncOutputs();
    };

    const fp = (i) => hashText(JSON.stringify([
        modeWidget?.value || MODE_REF,
        st.common.prompt,
        st.segments[i],
        st.ve.head, st.ve.join,
        st.gpoints.filter((g) => g.file && guideSeg(g.f)?.index === i).map((g) => [g.file, g.f]),
    ]));
    const validDone = () => {
        const pr = st.progress || { done: 0, fps: [] };
        let n = 0;
        while (n < pr.done && n < st.segments.length && pr.fps[n] === fp(n)) n++;
        return n;
    };
    const refreshStatus = () => {
        if (!statusBox) return;
        statusBox.textContent = "";
        const done = validDone();
        if (runText) statusBox.appendChild(el("span", { text: runText }));
        else if (done > 0 && done < st.segments.length) {
            statusBox.appendChild(el("span", { text: `进度：已完成 ${done}/${st.segments.length} 段（要继续：把「输出第几段」设为 ${done + 1}，打开「到最后一段」）` }));
        }
    };
    const setProgress = (done, task) => {
        derive();
        const fps = [];
        for (let j = 0; j < done && j < st.segments.length; j++) fps.push(fp(j));
        st.progress = { done: fps.length, fps, task: task !== undefined ? task : (st.progress?.task || "") };
        save();
        refreshStatus();
    };

    const snapNow = () => JSON.stringify({
        cp: st.common.prompt || "",
        segs: st.segments.map((x) => ({ prompt: x.prompt, frames: x.frames, first: x.first, last: x.last })),
        vt: st.vtracks, vidt: st.vidtracks, audt: st.audtracks,
        gp: st.gpoints.map((g) => ({ file: g.file, f: g.f })),
    });
    const applySnap = (text) => {
        const o = JSON.parse(text);
        if (o.cp !== undefined) st.common.prompt = o.cp;
        st.segments = (o.segs || []).map((x) => {
            const g = mkSeg(x.frames || SYNTH_DEFAULT_FRAMES);
            g.prompt = x.prompt || "";
            g.first = x.first || null;
            g.last = x.last || null;
            return g;
        });
        if (!st.segments.length) st.segments = [mkSeg()];
        st.vtracks = o.vt || [[]];
        st.vidtracks = o.vidt || [[]];
        st.audtracks = o.audt || [[]];
        st.gpoints = o.gp || [];
        gsel = null;
        selClip = null;
        active = Math.min(active, st.segments.length - 1);
        restoring = true;
        try { commit(); } finally { restoring = false; }
    };
    const undo = () => {
        if (!undoStack.length) return false;
        redoStack.push(snapNow());
        applySnap(undoStack.pop());
        return true;
    };
    const redo = () => {
        if (!redoStack.length) return false;
        undoStack.push(snapNow());
        applySnap(redoStack.pop());
        return true;
    };

    const commit = () => {
        derive();
        const tf = totalFrames();
        if (playFrame >= tf) playFrame = Math.max(0, tf - 1);
        let anyClamped = false;
        for (const gp of st.gpoints) {
            const c = clampGuideFrame(gp.f);
            if (c.clamped) anyClamped = true;
            gp.f = c.f;
        }
        st.gpoints.sort((a, b) => a.f - b.f);
        const usedF = new Set();
        for (const gp of st.gpoints) {
            while (usedF.has(gp.f) && gp.f + 1 < tf) {
                const nxt = clampGuideFrame(gp.f + 1).f;
                gp.f = nxt > gp.f ? nxt : gp.f + 1;
            }
            usedF.add(gp.f);
        }
        if (anyClamped) guideGuardNote = "🛡 防呆已生效：第 2 段起开头前 12 帧（0.5 秒）紧贴上一段锁定画面易闪烁，引导点已自动推到安全起点。";
        if (gsel && !st.gpoints.includes(gsel)) gsel = null;
        const snap = snapNow();
        if (!restoring && lastSnap !== null && snap !== lastSnap) {
            undoStack.push(lastSnap);
            if (undoStack.length > 100) undoStack.shift();
            redoStack.length = 0;
        }
        lastSnap = snap;
        save();
        renderTimeline();
        renderPanel();
    };

    /* ---------------------------------------------------------------- 编辑操作 */
    const fmtT = (s) => {
        const m = Math.floor(s / 60);
        return `${m}:${(s - m * 60).toFixed(2).padStart(5, "0")}`;
    };

    const captureGuideAnchors = () => {
        const pl = curPlan().plan;
        return st.gpoints.map((gp) => {
            const hit = pl.find((e) => e.story_start <= gp.f && gp.f < e.story_end) || pl[pl.length - 1];
            const segIdx = hit ? hit.index : 0;
            const localOff = hit ? Math.max(0, gp.f - hit.story_start) : gp.f;
            return { gp, segIdx, localOff };
        });
    };

    const restoreGuideAnchors = (anchors, segMapFn = (i) => i) => {
        const pl = curPlan().plan;
        if (!pl.length) return;
        for (const { gp, segIdx, localOff } of anchors) {
            const mapped = Math.max(0, Math.min(pl.length - 1, segMapFn(segIdx)));
            const e = pl[mapped];
            gp.f = Math.min(e.story_end - 1, e.story_start + Math.min(localOff, Math.max(0, e.delivered - 1)));
        }
    };

    const addSegmentEnd = () => {
        if (st.segments.length >= SEG_PROMPT_MAX) return alert(`最多 ${SEG_PROMPT_MAX} 段。`);
        const anchors = captureGuideAnchors();
        const oldN = st.segments.length;
        const lastSeg = st.segments[oldN - 1];
        const nw = mkSeg(lastSeg?.frames || SYNTH_DEFAULT_FRAMES);
        if (isFL() && lastSeg?.last) nw.first = { file: lastSeg.last.file };
        st.segments.push(nw);
        // 原本铺满全片的全局轨道素材自动延伸到新加的这一段
        mapAllClips((a, b) => [a, (a === 0 && b === oldN - 1) ? oldN : b]);
        restoreGuideAnchors(anchors);
        active = oldN;
        commit();
    };

    const duplicateSegment = () => {
        if (st.segments.length >= SEG_PROMPT_MAX) return alert(`最多 ${SEG_PROMPT_MAX} 段。`);
        const anchors = captureGuideAnchors();
        const k = active;
        const src = st.segments[k];
        const copy = JSON.parse(JSON.stringify(src));
        st.segments.splice(k + 1, 0, copy);
        mapAllClips((a, b) => [a > k ? a + 1 : a, b >= k ? b + 1 : b]);
        restoreGuideAnchors(anchors, (i) => (i > k ? i + 1 : i));
        active = k + 1;
        commit();
    };

    const removeSegment = () => {
        if (st.segments.length <= 1) return alert("至少保留一段。");
        const anchors = captureGuideAnchors();
        const k = active;
        st.segments.splice(k, 1);
        mapAllClips((a, b) => [a > k ? a - 1 : a, b >= k ? b - 1 : b]);
        restoreGuideAnchors(anchors, (i) => (i > k ? i - 1 : i));
        active = Math.min(k, st.segments.length - 1);
        commit();
    };

    const splitAtFrame = (fRaw) => {
        if (st.segments.length >= SEG_PROMPT_MAX) return alert(`最多 ${SEG_PROMPT_MAX} 段。`);
        const p = curPlan();
        const f = Math.max(0, Math.min(p.total - 1, Math.round(fRaw)));
        const hit = p.plan.find((e) => e.story_start <= f && f < e.story_end);
        if (!hit) return;
        const k = hit.index;
        const leftDeliv = f - hit.story_start;
        const rightDeliv = hit.story_end - f;
        if (leftDeliv < 17 || rightDeliv < 17) return alert("分割位置太靠近段首或段尾，每段至少保留 17 帧。");
        const anchors = captureGuideAnchors();
        const leftFrames = hit.head + leftDeliv;
        const rightFrames = (st.ve.join === "硬切" ? 0 : st.ve.head) + rightDeliv;
        const orig = st.segments[k];
        orig.frames = leftFrames;
        const nw = mkSeg(rightFrames);
        nw.prompt = orig.prompt || "";
        if (isFL() && orig.last) {
            nw.last = { file: orig.last.file };
            orig.last = null;
        }
        st.segments.splice(k + 1, 0, nw);
        mapAllClips((a, b) => [a > k ? a + 1 : a, b >= k ? b + 1 : b]);
        for (const item of anchors) {
            if (item.segIdx > k) item.segIdx += 1;
            else if (item.segIdx === k && item.localOff >= leftDeliv) {
                item.segIdx = k + 1;
                item.localOff -= leftDeliv;
            }
        }
        restoreGuideAnchors(anchors);
        active = k + 1;
        commit();
    };

    const equalSplitTotal = (totalSecRaw, nRaw) => {
        const anchors = captureGuideAnchors();
        const N = Math.max(1, Math.min(SEG_PROMPT_MAX, parseInt(nRaw, 10) || 1));
        const totalSec = Math.max(1, Math.min(180, Number(totalSecRaw) || 5));
        const totalWant = Math.max(N * 22, Math.round(totalSec * VE_FPS));
        const perDeliv = Math.max(17, Math.round(totalWant / N));
        const oldN = st.segments.length;
        const oldSegs = st.segments;
        st.segments = Array.from({ length: N }, (_, i) => {
            const h = (i === 0 || st.ve.join === "硬切") ? 0 : st.ve.head;
            const off = h === 0 ? 5 : 0;
            const minD = h === 0 ? 22 : 17;
            const snappedDeliv = Math.max(minD, off + Math.round((perDeliv - off) / 17) * 17);
            const g = mkSeg(h + snappedDeliv);
            g.prompt = oldSegs[i]?.prompt || "";
            g.first = oldSegs[i]?.first || null;
            g.last = oldSegs[i]?.last || null;
            return g;
        });
        mapAllClips((a, b) => [Math.min(a, N - 1), b === oldN - 1 ? N - 1 : Math.min(b, N - 1)]);
        restoreGuideAnchors(anchors);
        active = Math.min(active, N - 1);
        commit();
    };

    const setSegFrames = (idx, rawFrames) => {
        const seg = st.segments[idx];
        if (!seg) return;
        const anchors = captureGuideAnchors();
        const h = (idx === 0 || st.ve.join === "硬切") ? 0 : st.ve.head;
        seg.frames = snapSampledFrames(rawFrames, h);
        restoreGuideAnchors(anchors);
        commit();
    };

    const addTrackClipRel = (field, ti, rel) => {
        if (!rel) return;
        const tr = st[field][ti];
        if (!tr.length) {
            tr.push({ file: rel, a: 0, b: Math.max(0, st.segments.length - 1) });
            st[field][ti] = fixTrack(tr);
            commit();
            return;
        }
        const free = (i) => !tr.some((c) => c.a <= i && i <= c.b);
        let seg = free(active) ? active : -1;
        for (let i = 0; seg < 0 && i < st.segments.length; i++) if (free(i)) seg = i;
        if (seg < 0) return alert("这条轨道已经被占满了：请换一条轨道，或点下方「＋ 新增轨道」。");
        tr.push({ file: rel, a: seg, b: seg });
        st[field][ti] = fixTrack(tr);
        commit();
    };

    const addGuidePointRel = (rel, frameOverride) => {
        if (!rel) return;
        if (st.gpoints.length >= MAX_GUIDE_POINTS) return alert(`最多 ${MAX_GUIDE_POINTS} 个引导点。`);
        const rawF = frameOverride !== undefined ? frameOverride : playFrame;
        const cg = clampGuideFrame(rawF);
        let f = cg.f;
        const tf = totalFrames();
        while (st.gpoints.some((g) => g.f === f) && f + 1 < tf) {
            const nxt = clampGuideFrame(f + 1).f;
            f = nxt > f ? nxt : f + 1;
        }
        while (st.gpoints.some((g) => g.f === f) && f > 0) {
            const prv = clampGuideFrame(f - 1).f;
            if (prv >= f) break;
            f = prv;
        }
        if (st.gpoints.some((g) => g.f === f)) return alert(`第 ${f} 帧已经有引导点了。`);
        guideGuardNote = cg.clamped && cg.seg
            ? `🛡 防呆：第 ${cg.seg.index + 1} 段开头前 ${cg.gap} 帧为接缝过渡禁区，已自动放入安全起点第 ${f} 帧。`
            : "";
        const g = { file: rel, f };
        st.gpoints.push(g);
        gsel = g;
        playFrame = f;
        commit();
    };

    const selectPoint = (g) => {
        gsel = g;
        selKind = "guide";
        if (g) playFrame = g.f;
        renderTimeline(true);
        renderGuideBox();
        movePlayhead();
    };

    const setPointFrame = (g, f) => {
        if (!g) return;
        const c = clampGuideFrame(f);
        g.f = c.f;
        playFrame = c.f;
        guideGuardNote = c.clamped && c.seg
            ? `🛡 防呆：第 ${c.seg.index + 1} 段开头前 ${c.gap} 帧为接缝过渡禁区，最早可放在第 ${c.f} 帧。`
            : "";
        save();
        renderTimeline(true);
        renderGuideBox();
        movePlayhead();
    };

    const toggleAudio = (rel, btn) => {
        if (playingAudio && playingBtn === btn) {
            playingAudio.pause();
            playingAudio = null;
            btn.textContent = "▶";
            playingBtn = null;
            return;
        }
        if (playingAudio) {
            try { playingAudio.pause(); } catch (_) {}
            if (playingBtn) playingBtn.textContent = "▶";
        }
        const a = new Audio(viewUrl(rel));
        playingAudio = a;
        playingBtn = btn;
        btn.textContent = "⏹";
        a.addEventListener("ended", () => {
            if (playingBtn === btn) btn.textContent = "▶";
            if (playingAudio === a) { playingAudio = null; playingBtn = null; }
        });
        a.play().catch(() => { btn.textContent = "▶"; });
    };

    /* ---------------------------------------------------------------- 浮窗读数与播放头 */
    let rdoEl = null;
    const showRdo = (x, y, text) => {
        if (!rdoEl) { rdoEl = document.createElement("div"); rdoEl.className = "h3-rdo"; document.body.appendChild(rdoEl); }
        rdoEl.textContent = text;
        rdoEl.style.display = "block";
        const w = rdoEl.offsetWidth || 150;
        const left = x + 14 + w > window.innerWidth - 4 ? x - 14 - w : x + 14;
        rdoEl.style.left = `${Math.max(4, left)}px`;
        rdoEl.style.top = `${Math.max(4, y - 32)}px`;
    };
    const hideRdo = () => { if (rdoEl) rdoEl.style.display = "none"; };

    let gtipEl = null, gtipTimer = 0;
    const hideGtipNow = () => { clearTimeout(gtipTimer); if (gtipEl) { gtipEl.remove(); gtipEl = null; } };
    const hideGtip = () => { clearTimeout(gtipTimer); gtipTimer = setTimeout(hideGtipNow, 220); };
    const showGtip = (mk, g, label, cx, kind = "img") => {
        clearTimeout(gtipTimer);
        if (gtipEl && gtipEl.__g === g) return;
        hideGtipNow();
        if (!g?.file) return;
        gtipEl = document.createElement("div");
        gtipEl.className = "h3-gtip";
        gtipEl.__g = g;
        gtipEl.title = "点击放大预览";
        const mediaEl = kind === "vid"
            ? Object.assign(document.createElement("video"), { src: `${viewUrl(g.file)}#t=0.1`, muted: true, preload: "metadata" })
            : Object.assign(document.createElement("img"), { src: viewUrl(g.file), alt: "" });
        gtipEl.append(mediaEl, Object.assign(document.createElement("b"), { textContent: label ?? `第 ${g.f} 帧` }));
        gtipEl.addEventListener("mouseenter", () => clearTimeout(gtipTimer));
        gtipEl.addEventListener("mouseleave", hideGtip);
        gtipEl.addEventListener("click", () => { hideGtipNow(); openViewer(kind, viewUrl(g.file), splitPath(g.file).filename); });
        document.body.appendChild(gtipEl);
        const r = mk.getBoundingClientRect();
        const h = gtipEl.offsetHeight || 108;
        const left = Math.min(window.innerWidth - 112, Math.max(4, (cx ?? (r.left + r.width / 2)) - 52));
        const top = r.top - h + 2 < 4 ? r.bottom - 2 : r.top - h + 2;
        gtipEl.style.left = `${left}px`;
        gtipEl.style.top = `${top}px`;
    };

    const movePlayhead = () => {
        const tf = totalFrames();
        const f = Math.max(0, Math.min(tf - 1, playFrame));
        if (headEl && headEl.isConnected) headEl.style.left = `${(f / tf) * 100}%`;
        if (headFrame) headFrame.textContent = String(f);
    };

    /* ---------------------------------------------------------------- 时间轴渲染 */
    function renderTimeline(bodyOnly) {
        hideGtipNow();
        const oldWrap = tlHost.querySelector(".tlwrap");
        const oldScroll = oldWrap ? oldWrap.scrollLeft : 0;
        if (!bodyOnly) toolHost.textContent = "";
        tlHost.textContent = "";

        const pl = curPlan();
        const bd = bounds(pl);
        const n = st.segments.length;
        const TF = totalFrames();
        const T = TF / VE_FPS;
        const pct = (t) => `${(t / T) * 100}%`;

        // ---- 工具栏（无源视频基准：支持新增段、红线分割、总时长均分、复制/删除本段、撤销重做、缩放）
        const totSecInp = el("input", { type: "number", min: "1", max: "180", step: "0.5", value: T.toFixed(1), style: "width:56px", title: "整条时间轴总时长（秒）" });
        const splitN = el("input", { type: "number", min: "1", max: String(SEG_PROMPT_MAX), value: String(n), title: "平均分成几段" });
        const zoomInp = el("input", { type: "range", min: "1", max: "10", step: "0.5", value: String(zoom), style: "width:100px", title: "时间轴缩放" });
        const zoomLbl = el("span", { text: `${zoom}×` });
        zoomInp.addEventListener("input", () => applyZoom(Number(zoomInp.value), zoomLbl));

        if (!bodyOnly) {
            toolHost.appendChild(el("div", { class: "tool" }, [
                el("button", { text: "＋ 新增一段", title: "在末尾增加一段（全局轨道素材自动延伸覆盖）", onclick: addSegmentEnd }),
                el("button", { text: "✂ 在红线处分割", title: "在当前红色播放指针所在的帧切开当前段", onclick: () => splitAtFrame(playFrame) }),
                el("span", { class: "sep" }),
                el("span", { text: "总长" }), totSecInp, el("span", { text: "秒 均分" }), splitN, el("span", { text: "段" }),
                el("button", { text: "应用", onclick: () => equalSplitTotal(totSecInp.value, splitN.value) }),
                el("span", { class: "sep" }),
                el("button", {
                    class: "ai",
                    text: "✨ AI 拆段",
                    title: "输入 15 秒总提示词或一两句大白话，自动按每段帧数与重叠区拆成多段并回填（支持 ↶ 撤销）",
                    onclick: async () => {
                        const initTxt = (st.common.prompt || "").trim() || (st.segments.length === 1 ? (st.segments[0]?.prompt || "").trim() : "");
                        const curGenMode = modeWidget?.value || MODE_REF;
                        const mediaList = collectSplitMedia(st, curGenMode, active);
                        const res = await openAiSplitDialog({
                            initialText: initTxt,
                            existingGlobal: st.common.prompt || "",
                            existingSegPrompts: st.segments.map((s) => s.prompt || ""),
                            genMode: curGenMode,
                            currentPlan: curPlan().plan,
                            joinMode: st.ve.join || "硬切",
                            headFrames: st.ve.head || 22,
                            allowResplit: true,
                            refImage: mediaList.images[0]?.file || "",
                            media: mediaList,
                        });
                        if (!res) return;
                        if (res.writeMode === "append") {
                            const anchors = captureGuideAnchors();
                            const oldN = st.segments.length;
                            const addPlan = Array.isArray(res.usedPlan) ? res.usedPlan : [];
                            const canAdd = Math.max(0, SEG_PROMPT_MAX - oldN);
                            const count = Math.min(canAdd, res.segments.length);
                            for (let k = 0; k < count; k++) {
                                const pe = addPlan[k];
                                const g = mkSeg(pe?.sampled || SYNTH_DEFAULT_FRAMES);
                                g.prompt = res.segments[k] || "";
                                if (isFL() && k === 0 && st.segments[oldN - 1]?.last) {
                                    g.first = { file: st.segments[oldN - 1].last.file };
                                }
                                st.segments.push(g);
                            }
                            const newN = st.segments.length;
                            if (newN > oldN) {
                                mapAllClips((a, b) => [a, (a === 0 && b === oldN - 1) ? (newN - 1) : b]);
                                active = oldN;
                            }
                            restoreGuideAnchors(anchors);
                        } else if (res.writeMode === "range" && Array.isArray(res.usedPlan)) {
                            res.usedPlan.forEach((pe, idx) => {
                                if (st.segments[pe.index]) st.segments[pe.index].prompt = res.segments[idx] || "";
                            });
                            if (res.usedPlan.length) active = res.usedPlan[0].index;
                        } else if (res.resplit) {
                            const anchors = captureGuideAnchors();
                            const N = Math.max(1, Math.min(SEG_PROMPT_MAX, res.segments.length));
                            const planned = previewSynthSplitPlan(res.targetSec, N, st.ve.join, st.ve.head).plan;
                            const oldN = st.segments.length;
                            const oldSegs = st.segments;
                            st.segments = planned.map((pe, idx) => {
                                const g = mkSeg(pe.sampled);
                                g.prompt = res.segments[idx] || "";
                                g.first = oldSegs[idx]?.first || null;
                                g.last = oldSegs[idx]?.last || null;
                                return g;
                            });
                            mapAllClips((a, b) => [Math.min(a, N - 1), (a === 0 && b === oldN - 1) ? N - 1 : Math.min(b, N - 1)]);
                            restoreGuideAnchors(anchors);
                            active = 0;
                        } else {
                            res.segments.forEach((txt, idx) => { if (st.segments[idx]) st.segments[idx].prompt = txt; });
                        }
                        if (res.mode !== "h3_struct" && res.updateGlobal && res.globalPrompt) st.common.prompt = res.globalPrompt;
                        commit();
                    },
                }),
            ]));
            toolHost.appendChild(el("div", { class: "tool" }, [
                el("button", { text: "复制本段", onclick: duplicateSegment }),
                el("button", { class: "danger", text: "删除本段", disabled: n <= 1 ? "disabled" : undefined, onclick: removeSegment }),
                el("span", { class: "sep" }),
                el("button", { text: "↶ 撤销", disabled: undoStack.length ? undefined : "disabled", onclick: () => { undo(); } }),
                el("button", { text: "↷ 重做", disabled: redoStack.length ? undefined : "disabled", onclick: () => { redo(); } }),
                el("span", { class: "sep" }),
                el("span", { text: "缩放" }), zoomInp, zoomLbl,
            ]));
        }

        // ---- 时间轴本体
        const tl = el("div", { class: "tl" });
        const lanes = [];
        const mkRow = (label, cls, extra) => {
            const lane = el("div", { class: `lane ${cls}` });
            lanes.push(lane);
            tl.appendChild(el("div", { class: "row" }, [el("div", { class: "lab" }, [el("span", { text: label }), extra || null]), lane]));
            return lane;
        };

        // 刻度尺
        const ruler = mkRow("", "ruler");
        const laneW = Math.max(200, (tlHost.clientWidth || tlBox.clientWidth || 400) - 82) * zoom;
        const ppf = laneW / TF;
        const pps = ppf * VE_FPS;
        const kf = [1, 5, 10, 25, 50, 100].find((k) => ppf * k >= 3);
        if (kf) ruler.appendChild(el("div", { class: "fine", style: `background-size:${((kf / TF) * 100).toFixed(5)}% 100%` }));
        const secStep = [1, 2, 5, 10, 30, 60].find((k) => pps * k >= 6) || 120;
        const lblStep = [1, 2, 5, 10, 15, 30, 60].find((k) => pps * k >= 54) || 120;
        for (let sec = 0; sec <= T + 1e-6; sec += secStep) {
            ruler.appendChild(el("div", { class: "tk", style: `left:${pct(sec)}` }));
            if (sec % lblStep < 1e-6) {
                ruler.appendChild(el("div", { class: "tt", style: `left:${pct(sec)}`, text: `${Math.floor(sec / 60)}:${String(Math.round(sec % 60)).padStart(2, "0")}` }));
            }
        }
        if (ppf >= 6) {
            const fs = [1, 5, 10, 25, 50].find((k) => ppf * k >= 26) || 100;
            for (let f = 0; f < TF; f += fs) ruler.appendChild(el("div", { class: "ft", style: `left:${(f / TF) * 100}%`, text: String(f) }));
        }

        const frameAt = (clientX, r) => Math.min(TF - 1, Math.max(0, Math.floor(((clientX - r.left) / r.width) * TF)));
        const startScrub = (ev, laneEl) => {
            ev.preventDefault();
            const r0 = laneEl.getBoundingClientRect();
            let lastK = active;
            const go = (e) => {
                const f = frameAt(e.clientX, r0);
                playFrame = f;
                movePlayhead();
                lastK = segAt((f + 0.5) / VE_FPS, bd);
                showRdo(e.clientX, e.clientY, `第 ${f} 帧 · ${fmtT(f / VE_FPS)}`);
            };
            go(ev);
            const up = () => {
                document.removeEventListener("mousemove", go);
                document.removeEventListener("mouseup", up);
                hideRdo();
                selKind = "seg";
                if (lastK !== active) { active = lastK; renderTimeline(); renderPanel(); }
            };
            document.addEventListener("mousemove", go);
            document.addEventListener("mouseup", up);
        };
        ruler.addEventListener("mousemove", (ev) => {
            const f = frameAt(ev.clientX, ruler.getBoundingClientRect());
            showRdo(ev.clientX, ev.clientY, `第 ${f} 帧 · ${fmtT(f / VE_FPS)}`);
        });
        ruler.addEventListener("mouseleave", hideRdo);
        ruler.addEventListener("mousedown", (ev) => { if (ev.button === 0) startScrub(ev, ruler); });

        // 分段轨（可点击选段、拖动分割线调两段帧数分配）
        const vlane = mkRow("分段", "vlane");
        const GAP = 1.5;
        for (let i = 0; i < n; i++) {
            const a = bd[i], b = bd[i + 1];
            const pe = pl.plan[i];
            const ovTxt = pe.head ? ` (+${pe.head}重叠)` : "";
            const blk = el("div", {
                class: "blk" + (i === active ? " on" : "") + (i === hlSeg ? " hl" : ""),
                title: `第 ${i + 1} 段：长度输出 ${pe.sampled} 帧（${(pe.sampled / VE_FPS).toFixed(2)}s）${ovTxt}；点击选中，拖动上方刻度定位`,
            }, [
                el("span", { text: `第${i + 1}段` }),
                el("small", { text: `${pe.sampled}帧 ${(pe.sampled / VE_FPS).toFixed(2)}s` }),
            ]);
            blk.style.left = `calc(${pct(a)} + ${i === 0 ? 0 : GAP}px)`;
            blk.style.width = `calc(${Math.max(0, ((b - a) / T) * 100)}% - ${(i === 0 ? 0 : GAP) + (i === n - 1 ? 0 : GAP)}px)`;
            blk.style.background = COLORS[i % COLORS.length];
            vlane.appendChild(blk);
        }
        vlane.addEventListener("mousedown", (ev) => {
            if (ev.button !== 0 || ev.target.closest(".cut")) return;
            startScrub(ev, vlane);
        });

        for (let k = 0; k < n - 1; k++) {
            const h = el("div", { class: "cut", title: `分割线 ${k + 1}：${fmtT(bd[k + 1])}，左右拖动分配相邻两段帧数` });
            h.style.left = pct(bd[k + 1]);
            h.addEventListener("mousedown", (ev) => {
                ev.preventDefault();
                ev.stopPropagation();
                const r0 = lanes[0].getBoundingClientRect();
                const eL = pl.plan[k];
                const eR = pl.plan[k + 1];
                const pairDeliv = eL.delivered + eR.delivered;
                const offL = eL.head === 0 ? 5 : 0;
                const minL = eL.head === 0 ? 22 : 17;
                const minR = eR.head === 0 ? 22 : 17;
                const anchors = captureGuideAnchors();
                const move = (e) => {
                    const t = Math.min(T, Math.max(0, ((e.clientX - r0.left) / r0.width) * T));
                    const wantL = Math.round((t - bd[k]) * VE_FPS);
                    const maxL = Math.max(minL, pairDeliv - minR);
                    const newL = Math.max(minL, Math.min(maxL, offL + Math.round((wantL - offL) / 17) * 17));
                    const newR = Math.max(minR, pairDeliv - newL);
                    st.segments[k].frames = eL.head + newL;
                    st.segments[k + 1].frames = eR.head + newR;
                    restoreGuideAnchors(anchors);
                    if (!dragRaf) dragRaf = requestAnimationFrame(() => { dragRaf = 0; renderTimeline(true); });
                };
                const up = () => {
                    document.removeEventListener("mousemove", move);
                    document.removeEventListener("mouseup", up);
                    restoreGuideAnchors(anchors);
                    commit();
                };
                document.addEventListener("mousemove", move);
                document.addEventListener("mouseup", up);
            });
            vlane.appendChild(h);
        }

        const bindMediaDrop = (targetEl, kind, onDropFile) => {
            targetEl.addEventListener("dragover", (e) => {
                if (!e.dataTransfer?.types?.includes("Files")) return;
                e.preventDefault();
                targetEl.classList.add("drag");
            });
            targetEl.addEventListener("dragleave", () => targetEl.classList.remove("drag"));
            targetEl.addEventListener("drop", async (e) => {
                targetEl.classList.remove("drag");
                const files = [...(e.dataTransfer?.files || [])];
                if (!files.length) return;
                e.preventDefault();
                e.stopPropagation();
                try {
                    const rel = await uploadFile(files[0]);
                    if (rel) onDropFile(rel, e);
                } catch (err) {
                    alert(`${files[0].name}：${err?.message || err}`);
                }
            });
        };

        if (isFL()) {
            // ---- 首尾帧视频模式：每段首帧 + 尾帧 + 分割线接力按钮
            const flLane = mkRow("首尾帧", "flane");
            for (let i = 0; i < n; i++) {
                const a = bd[i], b = bd[i + 1];
                const seg = st.segments[i];
                const segBox = el("div", {
                    class: "flseg" + (i === active ? " on" : ""),
                    onclick: () => { if (active !== i) { active = i; renderTimeline(); renderPanel(); } },
                });
                segBox.style.left = `calc(${pct(a)} + ${i === 0 ? 0 : GAP}px)`;
                segBox.style.width = `calc(${Math.max(0, ((b - a) / T) * 100)}% - ${(i === 0 ? 0 : GAP) + (i === n - 1 ? 0 : GAP)}px)`;

                const mkSlot = (key, title) => {
                    const item = seg[key];
                    const slot = el("div", {
                        class: "flslot" + (item ? " has" : ""),
                        title: item ? `${title}：${splitPath(item.file).filename}（点击更换，也可直接拖入图片）` : `点击选择或拖入${title}`,
                        onclick: async (ev) => {
                            if (ev.target.closest(".flx") || ev.target.tagName === "IMG") return;
                            active = i;
                            const picked = await openMediaPicker({ kind: "img", multiple: false, current: item?.file || "", title: `第 ${i + 1} 段 · 选择${title}` });
                            if (picked && picked[0]) {
                                seg[key] = { file: picked[0] };
                                commit();
                            }
                        },
                    });
                    bindMediaDrop(slot, "img", (rel) => {
                        active = i;
                        seg[key] = { file: rel };
                        commit();
                    });
                    if (item) {
                        const img = el("img", {
                            src: viewUrl(item.file), alt: "", title: "点击放大预览",
                            onclick: (ev) => { ev.stopPropagation(); openViewer("img", viewUrl(item.file), splitPath(item.file).filename); },
                        });
                        slot.append(
                            img,
                            el("span", { class: "fltxt", text: `${title}: ${splitPath(item.file).filename}` }),
                            el("span", { class: "flx", text: "×", title: `清除${title}`, onclick: (ev) => { ev.stopPropagation(); seg[key] = null; commit(); } }),
                        );
                    } else {
                        slot.append(el("span", { class: "fltxt", text: `＋ ${title}` }));
                    }
                    return slot;
                };

                segBox.append(mkSlot("first", "首帧"), el("span", { class: "flarr", text: "→" }), mkSlot("last", "尾帧"));
                flLane.appendChild(segBox);
            }

            // 分割线上的关键帧接力按钮：把第 k 段尾帧同步为第 k+1 段首帧
            for (let k = 0; k < n - 1; k++) {
                const sL = st.segments[k];
                const sR = st.segments[k + 1];
                const linked = !!(sL.last?.file && sR.first?.file && sL.last.file === sR.first.file);
                const btn = el("button", {
                    class: "flrelay" + (linked ? " linked" : ""),
                    text: linked ? "🔗 已接力" : "🔗 接力",
                    title: linked
                        ? `第 ${k + 1} 段尾帧与第 ${k + 2} 段首帧已共用同一张图；点击重新同步`
                        : `把第 ${k + 1} 段的尾帧复制为第 ${k + 2} 段的首帧（若尾帧为空则反向同步）`,
                    onclick: (ev) => {
                        ev.stopPropagation();
                        if (sL.last?.file) {
                            sR.first = { file: sL.last.file };
                            commit();
                        } else if (sR.first?.file) {
                            sL.last = { file: sR.first.file };
                            commit();
                        } else {
                            alert(`请先给第 ${k + 1} 段设置「尾帧」，或给第 ${k + 2} 段设置「首帧」。`);
                        }
                    },
                });
                btn.style.left = pct(bd[k + 1]);
                flLane.appendChild(btn);
            }
        } else {
            // ---- 参考生视频模式：图片轨 + 参考视频轨 + 参考音频轨
            const renderMediaGroup = (cfg) => {
                const tracks = st[cfg.field];
                tracks.forEach((track, ti) => {
                    const addBtn = el("button", {
                        text: "＋",
                        title: `添加${cfg.cn}（放在当前选中段，拖动左右边缘可跨多段）`,
                        onclick: async () => {
                            const picked = await openMediaPicker({ kind: cfg.kind, multiple: false, title: `${cfg.label}${ti + 1} · 选择${cfg.cn}` });
                            if (picked && picked[0]) addTrackClipRel(cfg.field, ti, picked[0]);
                        },
                    });
                    const lab = el("span", {}, [addBtn]);
                    if (tracks.length > 1 && !track.length) {
                        lab.appendChild(el("button", {
                            class: "danger", text: "×", title: "删除这条空轨道",
                            onclick: () => { tracks.splice(ti, 1); commit(); },
                        }));
                    }
                    const lane = mkRow(`${cfg.label}${ti + 1}`, cfg.cls, lab);
                    bindMediaDrop(lane, cfg.kind, (rel) => addTrackClipRel(cfg.field, ti, rel));
                    for (let i = 1; i < n; i++) lane.appendChild(Object.assign(el("div", { class: "gap" }), { style: `left:${pct(bd[i])}` }));

                    track.forEach((c, ci) => {
                        const clipChildren = [];
                        if (cfg.kind === "img") {
                            clipChildren.push(el("img", { src: viewUrl(c.file), alt: "" }));
                        } else if (cfg.kind === "vid") {
                            clipChildren.push(el("span", { text: "🎬", style: "font-size:15px;flex:0 0 auto" }));
                        } else {
                            const pb = el("button", {
                                class: "aplay", text: "▶", title: "试听参考音频",
                                onmousedown: (e) => e.stopPropagation(),
                                onclick: (e) => { e.stopPropagation(); toggleAudio(c.file, pb); },
                            });
                            clipChildren.push(pb);
                        }
                        clipChildren.push(
                            el("span", { class: "cn", text: splitPath(c.file).filename }),
                            el("span", { class: "x", text: "×", title: "移除", onmousedown: (e) => e.stopPropagation(), onclick: () => { track.splice(ci, 1); commit(); } }),
                            el("div", { class: "rh l" }),
                            el("div", { class: "rh r" }),
                        );
                        const clip = el("div", {
                            class: `clip ${cfg.kind}` + (c._bad ? " bad" : "") + (clipIs(cfg.field, ti, c) ? " sel" : ""),
                        }, clipChildren);
                        clip.style.left = `calc(${pct(bd[c.a])} + 1px)`;
                        clip.style.width = `calc(${((bd[c.b + 1] - bd[c.a]) / T) * 100}% - 2px)`;

                        if (cfg.kind === "img" || cfg.kind === "vid") {
                            clip.addEventListener("mouseenter", (e) => showGtip(clip, c, `${cfg.label}${ti + 1} · 第${c.a + 1}${c.b > c.a ? `-${c.b + 1}` : ""}段`, e.clientX, cfg.kind));
                            clip.addEventListener("mouseleave", hideGtip);
                        }

                        clip.addEventListener("mousedown", (ev) => {
                            if (ev.button !== 0 || ev.target.classList.contains("x") || ev.target.classList.contains("aplay")) return;
                            ev.preventDefault();
                            hideGtipNow();
                            focusRoot();
                            selClip = { field: cfg.field, ti, file: c.file, a: c.a };
                            selKind = "clip";
                            root.querySelectorAll(".clip.sel").forEach((x) => x.classList.remove("sel"));
                            clip.classList.add("sel");

                            const mode = ev.target.classList.contains("l") ? "l" : ev.target.classList.contains("r") ? "r" : "m";
                            const r0 = lanes[0].getBoundingClientRect();
                            const idxAt = (clientX) => segAt(Math.min(T, Math.max(0, ((clientX - r0.left) / r0.width) * T)), bd);
                            const grab = idxAt(ev.clientX);
                            const a0 = c.a, b0 = c.b, ti0 = tracks.findIndex((t) => t.includes(c));
                            const trackOf = () => tracks.findIndex((t) => t.includes(c));
                            const others = () => tracks[trackOf()].filter((o) => o !== c);
                            const clash = (a, b) => others().some((o) => !(b < o.a || a > o.b));
                            const groupLanes = lanes.filter((l) => l.className === `lane ${cfg.cls}`);
                            const irects = groupLanes.map((l) => l.getBoundingClientRect());
                            const trackAtY = (y) => {
                                let best = 0, bestD = Infinity;
                                irects.forEach((r, k) => {
                                    const d = y < r.top ? r.top - y : y > r.bottom ? y - r.bottom : 0;
                                    if (d < bestD) { bestD = d; best = k; }
                                });
                                return best;
                            };
                            const move = (e) => {
                                const idx = idxAt(e.clientX);
                                if (mode === "l") {
                                    const prev = others().filter((o) => o.b < a0).pop();
                                    c.a = Math.min(b0, Math.max(prev ? prev.b + 1 : 0, idx));
                                } else if (mode === "r") {
                                    const next = others().find((o) => o.a > b0);
                                    c.b = Math.max(a0, Math.min(next ? next.a - 1 : n - 1, idx));
                                } else {
                                    const len = b0 - a0;
                                    const tj = trackAtY(e.clientY), cj = trackOf();
                                    if (tj !== cj && tracks[tj]) {
                                        tracks[cj].splice(tracks[cj].indexOf(c), 1);
                                        tracks[tj].push(c);
                                    }
                                    const na = Math.min(n - 1 - len, Math.max(0, a0 + (idx - grab)));
                                    c.a = na;
                                    c.b = na + len;
                                    c._bad = clash(c.a, c.b);
                                    showRdo(e.clientX, e.clientY, c._bad ? "这里已经有素材了，松开会回到原位" : `${cfg.label}${trackOf() + 1} · 第 ${c.a + 1}${c.b > c.a ? `-${c.b + 1}` : ""} 段`);
                                }
                                if (!dragRaf) dragRaf = requestAnimationFrame(() => { dragRaf = 0; renderTimeline(true); });
                            };
                            const up = () => {
                                document.removeEventListener("mousemove", move);
                                document.removeEventListener("mouseup", up);
                                hideRdo();
                                if (c._bad) {
                                    const cj = trackOf();
                                    if (cj !== ti0) { tracks[cj].splice(tracks[cj].indexOf(c), 1); tracks[ti0].push(c); }
                                    c.a = a0;
                                    c.b = b0;
                                }
                                delete c._bad;
                                if (selClip && selClip.file === c.file) {
                                    const tj = tracks.findIndex((t) => t.includes(c));
                                    if (tj >= 0) selClip = { field: cfg.field, ti: tj, file: c.file, a: c.a };
                                }
                                st[cfg.field] = tracks.map((tr) => fixTrack(tr));
                                commit();
                            };
                            document.addEventListener("mousemove", move);
                            document.addEventListener("mouseup", up);
                        });
                        lane.appendChild(clip);
                    });
                });
            };

            renderMediaGroup(TRACK_CFG.img);
            renderMediaGroup(TRACK_CFG.vid);
            renderMediaGroup(TRACK_CFG.aud);
        }

        // ---- 引导点轨道（参考生视频 & 首尾帧视频共用）
        const gAddBtn = el("button", {
            text: "＋",
            title: "在当前红线位置添加一张引导点图片（接「H3 批量添加引导」）",
            disabled: st.gpoints.length >= MAX_GUIDE_POINTS ? "disabled" : undefined,
            onclick: async () => {
                const picked = await openMediaPicker({ kind: "img", multiple: false, title: "添加引导点图片" });
                if (picked && picked[0]) addGuidePointRel(picked[0]);
            },
        });
        const gl = mkRow("引导", "glane", el("span", {}, [gAddBtn]));
        if (!st.gpoints.length) {
            gl.appendChild(el("div", { class: "ghint", text: "点左侧 ＋、双击轨道位置，或拖入图片添加帧级引导点" }));
        }
        bindMediaDrop(gl, "img", (rel, ev) => {
            const rawF = frameAt(ev.clientX, gl.getBoundingClientRect());
            addGuidePointRel(rel, rawF);
        });
        for (const pe of pl.plan) {
            const gap = safeHeadGap(pe);
            if (gap > 0) {
                gl.appendChild(Object.assign(el("div", {
                    class: "gban",
                    title: `第 ${pe.index + 1} 段开头前 ${gap} 帧接缝禁区：紧贴上一段锁定画面易闪烁，放引导图会自动后移到第 ${pe.story_start + gap} 帧`,
                }), { style: `left:${(pe.story_start / TF) * 100}%;width:${(gap / TF) * 100}%` }));
            }
        }
        for (let i = 1; i < n; i++) gl.appendChild(Object.assign(el("div", { class: "gap" }), { style: `left:${pct(bd[i])}` }));
        const cutFrames = bd.slice(1, -1).map((t) => Math.round(t * VE_FPS));
        const SNAP_PX = 8;
        const gLabel = (f) => {
            const e = guideSeg(f);
            if (!e) return `第 ${f} 帧`;
            const side = f === e.story_start ? " · 首帧" : f === e.story_end - 1 ? " · 末帧" : "";
            return `第 ${e.index + 1} 段${side}（第 ${f} 帧）`;
        };
        st.gpoints.forEach((g) => {
            const se = guideSeg(g.f);
            const isStart = !!se && se.index > 0 && g.f === se.story_start;
            const isEnd = !!se && se.index < n - 1 && g.f === se.story_end - 1;
            const mk = el("div", {
                class: "gmark" + (g === gsel ? " on" : "") + (g.file ? "" : " empty") + (isStart ? " es" : "") + (isEnd ? " ee" : ""),
                text: g.file ? "▣" : "▢",
                title: `第 ${g.f} 帧（${fmtT(g.f / VE_FPS)}）${se ? `；第 ${se.index + 1} 段` : ""}；左右拖动改帧号`,
            });
            mk.addEventListener("mouseenter", () => showGtip(mk, g));
            mk.addEventListener("mouseleave", hideGtip);
            mk.style.left = `${((isEnd ? g.f + 1 : g.f) / TF) * 100}%`;
            if (isStart) mk.style.marginLeft = "1px"; else if (isEnd) mk.style.marginLeft = "-23px";
            if (se) mk.style.borderBottom = `3px solid ${COLORS[se.index % COLORS.length]}`;
            mk.addEventListener("mousedown", (ev) => {
                ev.preventDefault();
                ev.stopPropagation();
                hideGtipNow();
                focusRoot();
                const r0 = gl.getBoundingClientRect();
                selKind = "guide";
                if (gsel !== g) selectPoint(g);
                const pickFrame = (clientX) => {
                    const x = clientX - r0.left;
                    let f = Math.floor((x / r0.width) * TF);
                    for (const c of cutFrames) {
                        const xc = (c / TF) * r0.width;
                        if (Math.abs(x - xc) <= SNAP_PX) { f = x < xc ? c - 1 : clampGuideFrame(c).f; break; }
                    }
                    return clampGuideFrame(Math.max(0, Math.min(TF - 1, f))).f;
                };
                const move = (e) => {
                    const f = pickFrame(e.clientX);
                    const se2 = guideSeg(f);
                    hlSeg = se2 ? se2.index : -1;
                    setPointFrame(g, f);
                    showRdo(e.clientX, e.clientY, gLabel(g.f));
                };
                const up = () => {
                    document.removeEventListener("mousemove", move);
                    document.removeEventListener("mouseup", up);
                    hideRdo();
                    hlSeg = -1;
                    commit();
                };
                document.addEventListener("mousemove", move);
                document.addEventListener("mouseup", up);
            });
            gl.appendChild(mk);
        });
        gl.addEventListener("mousedown", (ev) => { if (!ev.target.closest(".gmark") && ev.button === 0) startScrub(ev, gl); });
        gl.addEventListener("dblclick", async (ev) => {
            if (ev.target.closest(".gmark") || ev.button !== 0) return;
            if (st.gpoints.length >= MAX_GUIDE_POINTS) return alert(`最多 ${MAX_GUIDE_POINTS} 个引导点。`);
            const rawF = frameAt(ev.clientX, gl.getBoundingClientRect());
            playFrame = rawF;
            movePlayhead();
            const picked = await openMediaPicker({ kind: "img", multiple: false, title: `第 ${rawF} 帧 · 选择引导点图片` });
            if (picked && picked[0]) addGuidePointRel(picked[0], rawF);
        });

        // 播放头指示红线
        const overlay = el("div", { class: "row", style: "position:absolute;left:0;right:0;top:4px;bottom:4px;pointer-events:none" }, [
            el("div", { style: "flex:0 0 74px" }),
            el("div", { class: "lane", style: "pointer-events:none;margin-top:0" }, [(headEl = el("div", { class: "head" }, [(headFrame = el("span", { class: "hf", text: String(playFrame) }))]))]),
        ]);
        tl.appendChild(overlay);

        // 新增轨道按钮行（仅参考生视频显示）
        if (!isFL()) {
            tl.appendChild(el("div", { class: "row", style: "margin-top:4px" }, [
                el("div", { class: "lab" }),
                el("div", { class: "lane", style: "margin-top:0;display:flex;gap:6px;flex-wrap:wrap" }, [
                    el("button", { text: "＋ 图片轨", disabled: st.vtracks.length >= TRACK_CFG.img.maxTracks ? "disabled" : undefined, onclick: () => { st.vtracks.push([]); commit(); } }),
                    el("button", { text: "＋ 视频轨", disabled: st.vidtracks.length >= TRACK_CFG.vid.maxTracks ? "disabled" : undefined, onclick: () => { st.vidtracks.push([]); commit(); } }),
                    el("button", { text: "＋ 音频轨", disabled: st.audtracks.length >= TRACK_CFG.aud.maxTracks ? "disabled" : undefined, onclick: () => { st.audtracks.push([]); commit(); } }),
                ]),
            ]));
        }

        const wrap = el("div", { class: "tlwrap" }, [el("div", { class: "tlin", style: `width:${zoom * 100}%` }, [tl])]);
        tlHost.appendChild(wrap);
        if (zoomCenter != null) { wrap.scrollLeft = zoomCenter * wrap.scrollWidth - wrap.clientWidth / 2; zoomCenter = null; } else wrap.scrollLeft = oldScroll;
        movePlayhead();

        // ---- 规划摘要与校验
        infoDetail.textContent = "";
        const info = el("div", { class: "info" });
        info.appendChild(el("div", { text: `共 ${n} 段，成片 ${TF} 帧（${(TF / VE_FPS).toFixed(2)} 秒，${VE_FPS} fps），段间衔接：${st.ve.join}${st.ve.join !== "硬切" ? `（重叠 ${st.ve.head} 帧）` : ""}。每段长度自动吸附到 17k+5 网格。` }));
        const box = el("div", { class: "segtab" });
        for (const e of pl.plan) {
            box.appendChild(el("div", {
                text: `第${e.index + 1}段　${fmtT(e.story_start / VE_FPS)} → ${fmtT(e.story_end / VE_FPS)}　长度输出 ${e.sampled} 帧（${(e.sampled / VE_FPS).toFixed(2)} 秒）`
                    + (e.head ? `（含往前衔接 ${e.head} 帧，合并时自动裁掉）` : ""),
            }));
        }
        info.appendChild(box);
        for (const w of pl.warns) info.appendChild(el("div", { class: "w", text: "⚠ " + w }));
        infoDetail.appendChild(info);
        refreshStatus();
    }

    function applyZoom(z, lbl) {
        const nz = Math.min(10, Math.max(1, Math.round(z * 2) / 2));
        if (nz === zoom) return;
        const w = tlHost.querySelector(".tlwrap");
        zoomCenter = w && w.scrollWidth ? (w.scrollLeft + w.clientWidth / 2) / w.scrollWidth : 0.5;
        zoom = nz;
        if (lbl) { lbl.textContent = `${zoom}×`; renderTimeline(true); }
        else renderTimeline();
    }

    /* ---------------------------------------------------------------- 选中段控制 + 提示词 + 引导框 */
    function renderPanel() {
        panelBox.textContent = "";
        const n = st.segments.length;
        if (active >= n) active = n - 1;
        const pl = curPlan();
        const e = pl.plan[active];
        const seg = st.segments[active];

        let curTa = null;
        const insertTag = (tag) => {
            const ta = curTa;
            if (!ta) return;
            const a = ta.selectionStart ?? ta.value.length, b = ta.selectionEnd ?? a;
            ta.value = ta.value.slice(0, a) + tag + ta.value.slice(b);
            ta.focus();
            ta.selectionStart = ta.selectionEnd = a + tag.length;
            ta.dispatchEvent(new Event("input"));
        };

        const head = el("div", { class: "bar" }, [
            el("b", { text: `第 ${active + 1} 段` }),
            el("span", { class: "hint", text: e ? `${fmtT(e.story_start / VE_FPS)} – ${fmtT(e.story_end / VE_FPS)}　长度输出 ${e.sampled} 帧（${(e.sampled / VE_FPS).toFixed(2)} 秒）` : "" }),
        ]);

        // 单段帧数 / 时长快捷调节
        const frInp = el("input", { type: "number", min: "5", max: String(SYNTH_MAX_SAMPLED), step: "17", value: String(e ? e.sampled : SYNTH_DEFAULT_FRAMES), style: "width:68px" });
        frInp.addEventListener("change", () => setSegFrames(active, parseInt(frInp.value, 10) || SYNTH_DEFAULT_FRAMES));
        const qlen = el("div", { class: "qlen" }, [
            el("span", { class: "hint", text: "本段采样帧数：" }),
            frInp,
            el("button", { text: "-17帧", onclick: () => setSegFrames(active, (e ? e.sampled : SYNTH_DEFAULT_FRAMES) - 17) }),
            el("button", { text: "+17帧", onclick: () => setSegFrames(active, (e ? e.sampled : SYNTH_DEFAULT_FRAMES) + 17) }),
            ...[
                ["4s", 90], ["5s", 124], ["8s", 192], ["10s", 243], ["14s", 345],
            ].map(([lbl, fr]) => el("button", { text: lbl, onclick: () => setSegFrames(active, fr) })),
        ]);

        const getSyMentions = () => {
            if (isFL()) return [];
            const m = collectSplitMedia(st, modeWidget?.value || MODE_REF, active);
            return [
                ...m.images.filter((x) => x.tag).map((x) => ({ kind: "img", tag: x.tag, label: x.label, name: x.name, file: x.file })),
                ...m.videos.filter((x) => x.tag).map((x) => ({ kind: "vid", tag: x.tag, label: x.label, name: x.name, file: x.file })),
                ...m.audios.filter((x) => x.tag).map((x) => ({ kind: "aud", tag: x.tag, label: x.label, name: x.name, file: x.file })),
            ];
        };
        const box = el("div", { class: "pbox" });
        const gta = el("textarea", { placeholder: "全局提示词（支持直接键入 @ 选图/视频/音频）：固定的人物外貌、画风等；某段留空时用它" });
        gta.value = st.common.prompt || "";
        const gLinked = inputLinked(node, GLOBAL_INPUT);
        gta.disabled = gLinked;
        gta.addEventListener("focus", () => { curTa = gta; });
        gta.addEventListener("input", () => { st.common.prompt = gta.value; lastSnap = snapNow(); save(); });
        attachInlineAtMention(gta, getSyMentions);
        box.appendChild(el("div", { class: "hint", text: gLinked ? "全局提示词已由连线提供，这里写的内容不使用。" : "全局提示词（支持键入 @ 或点下方缩略图插标签）：段落留空时直接输出它；下游接「视频提示词（AI当导演）」时，始终作为全片统一基调与大纲一起生效。" }));
        box.appendChild(gta);

        box.appendChild(el("div", { class: "bar" }, [el("b", { text: `第 ${active + 1} 段提示词` })]));
        const ta = el("textarea", { placeholder: `第 ${active + 1} 段的提示词（支持键入 @ 选图/视频/音频）；留空则使用全局提示词` });
        ta.value = seg.prompt || "";
        curTa = ta;
        const sLinked = inputLinked(node, segInputName(active + 1));
        ta.disabled = sLinked;
        ta.addEventListener("focus", () => { curTa = ta; });
        ta.addEventListener("input", () => { seg.prompt = ta.value; lastSnap = snapNow(); save(); });
        attachInlineAtMention(ta, getSyMentions);
        box.appendChild(ta);
        if (sLinked) box.appendChild(el("div", { class: "hint", text: `第 ${active + 1} 段提示词已由连线提供，这里写的内容不使用。` }));

        if (!isFL()) {
            const row = el("div", { class: "refs" }, [el("span", { text: `第 ${active + 1} 段激活的素材（点缩略图插标签，点 🔍 看大图）：` })]);
            const imgs = seg.images || [], vids = seg.videos || [], auds = seg.audios || [];
            if (!imgs.length && !vids.length && !auds.length) {
                row.appendChild(el("span", { text: "（无，请在上方时间轴添加并覆盖本段）" }));
            }
            imgs.forEach((it, j) => {
                const tag = `<Picture ${j + 1}>`;
                row.appendChild(el("div", { class: "rc", title: `${splitPath(it.file).filename}\n点击插入 ${tag}`, style: "cursor:pointer", onmousedown: (ev) => ev.preventDefault(), onclick: () => insertTag(tag) }, [
                    el("img", { src: viewUrl(it.file), alt: "" }),
                    el("b", { text: `图${j + 1}` }),
                    el("i", {
                        text: "🔍", title: "查看大图",
                        style: "position:absolute;right:0;bottom:0;font-size:11px;font-style:normal;background:#000a;padding:0 2px;cursor:zoom-in",
                        onmousedown: (ev) => ev.stopPropagation(),
                        onclick: (ev) => { ev.stopPropagation(); openViewer("img", viewUrl(it.file), splitPath(it.file).filename); },
                    }),
                ]));
            });
            vids.forEach((it, j) => {
                const tag = `<Video ${j + 1}>`;
                row.appendChild(el("button", { text: `🎬 视频${j + 1} ${tag}`, title: splitPath(it.file).filename, onmousedown: (ev) => ev.preventDefault(), onclick: () => insertTag(tag) }));
            });
            auds.forEach((it, j) => {
                const tag = `<Audio ${j + 1}>`;
                row.appendChild(el("button", { text: `🎵 音频${j + 1} ${tag}`, title: splitPath(it.file).filename, onmousedown: (ev) => ev.preventDefault(), onclick: () => insertTag(tag) }));
            });
            box.appendChild(row);
        }

        panelBox.append(head, qlen, box);
        renderGuideBox();
    }

    function renderGuideBox() {
        guideBox.textContent = "";
        const box = el("div", { class: "gbox" });
        const total = totalFrames();
        box.appendChild(el("div", { class: "bar" }, [
            el("b", { text: "引导" }),
            el("button", {
                text: "＋ 添加引导点",
                disabled: st.gpoints.length >= MAX_GUIDE_POINTS ? "disabled" : undefined,
                onclick: async () => {
                    const picked = await openMediaPicker({ kind: "img", multiple: false, title: "添加引导点图片" });
                    if (picked && picked[0]) addGuidePointRel(picked[0]);
                },
            }),
            el("span", { class: "hint", text: "输出口「引导」接「H3 批量添加引导」。" }),
        ]));
        if (!st.gpoints.length) {
            if (guideGuardNote) box.appendChild(el("div", { class: "gwarn", text: guideGuardNote }));
            guideBox.appendChild(box);
            return;
        }
        const chips = el("div", { class: "chips" });
        st.gpoints.forEach((g, i) => chips.appendChild(el("button", {
            class: "chip" + (g === gsel ? " on" : ""),
            text: `${i + 1} · 第${g.f}帧`,
            title: g.file ? splitPath(g.file).filename : "（还没有图片）",
            onclick: () => selectPoint(g),
        })));
        box.appendChild(chips);
        const g = gsel;
        if (!g) {
            box.appendChild(el("div", { class: "hint", text: "点上面的标签（或时间轴上的黄色标记）选中一个引导点。" }));
        } else {
            const num = el("input", { type: "number", min: "0", max: String(Math.max(0, total - 1)), value: String(g.f) });
            num.addEventListener("change", () => setPointFrame(g, parseInt(num.value, 10) || 0));
            const e = guideSeg(g.f);
            box.appendChild(el("div", { class: "gc" }, [
                el("span", { text: "第" }), num, el("span", { text: "帧" }),
                el("button", { text: "◀", onclick: () => setPointFrame(g, g.f - 1) }),
                el("button", { text: "▶", onclick: () => setPointFrame(g, g.f + 1) }),
                el("span", { text: `${fmtT(g.f / VE_FPS)}　${e ? `落在第 ${e.index + 1} 段，段内第 ${g.f - e.story_start + (e.head || 0)} 帧` : "超出时间轴范围"}` }),
            ]));
            box.appendChild(el("div", { class: "gc" }, [
                el("span", { text: g.file ? `图片：${splitPath(g.file).filename}` : "还没有图片" }),
                el("button", {
                    text: g.file ? "换图" : "选择图片",
                    onclick: async () => {
                        const picked = await openMediaPicker({ kind: "img", multiple: false, current: g.file, title: "选择引导图" });
                        if (picked && picked[0]) { g.file = picked[0]; commit(); }
                    },
                }),
                el("button", { class: "danger", text: "删除", onclick: () => { st.gpoints.splice(st.gpoints.indexOf(g), 1); gsel = null; commit(); } }),
            ]));
        }
        guideBox.appendChild(box);
    }

    /* ---------------------------------------------------------------- 键盘快捷键 */
    let hover = false;
    let nudgeTimer = null;
    root.addEventListener("mouseenter", () => { hover = true; });
    root.addEventListener("mouseleave", () => { hover = false; });
    const onKey = (e) => {
        if (!root.isConnected) { window.removeEventListener("keydown", onKey, true); return; }
        if (e.altKey || !(hover || root.contains(document.activeElement))) return;
        if (document.querySelector(".h3ms-lb, .h3ms-pk")) return;
        const t = e.target, tag = t && t.tagName;
        const typing = tag === "TEXTAREA" || tag === "SELECT" || !!(t && t.isContentEditable)
            || (tag === "INPUT" && !["range", "checkbox", "radio", "button", "file"].includes(t.type));
        if (typing) return;
        const k = e.key;
        const mod = e.ctrlKey || e.metaKey;
        if (mod) {
            if (k === "z" || k === "Z" || k === "y" || k === "Y") {
                const wantRedo = k === "y" || k === "Y" || e.shiftKey;
                if (wantRedo ? redo() : undo()) { e.preventDefault(); e.stopPropagation(); }
            }
            return;
        }
        const guideOn = selKind === "guide" && gsel && st.gpoints.includes(gsel);
        const clipOn = selKind === "clip" && !!findSelClip();
        if (clipOn && k === "Escape") {
            selClip = null; selKind = "seg";
            renderTimeline(true);
            e.preventDefault(); e.stopImmediatePropagation();
            return;
        }
        if (k === "Delete" || k === "Backspace") {
            if (clipOn) {
                const cc = findSelClip(), tr = st[selClip.field][selClip.ti];
                tr.splice(tr.indexOf(cc), 1);
                selClip = null; selKind = "seg";
                commit();
            } else if (guideOn) {
                st.gpoints.splice(st.gpoints.indexOf(gsel), 1);
                gsel = null; selKind = "seg";
                commit();
            } else if (st.segments.length > 1) {
                removeSegment();
            } else return;
            e.preventDefault(); e.stopImmediatePropagation();
            return;
        }
        if (guideOn && (k === "ArrowLeft" || k === "ArrowRight")) {
            setPointFrame(gsel, gsel.f + (k === "ArrowLeft" ? -1 : 1) * (e.shiftKey ? 10 : 1));
            clearTimeout(nudgeTimer);
            nudgeTimer = setTimeout(() => { if (root.isConnected) commit(); }, 400);
            e.preventDefault(); e.stopImmediatePropagation();
            return;
        }
        if (guideOn && k === "Escape") {
            gsel = null; selKind = "seg";
            renderTimeline(true); renderGuideBox();
            e.preventDefault(); e.stopImmediatePropagation();
        }
    };
    window.addEventListener("keydown", onKey, true);

    const load = () => {
        let data = null;
        try { data = dataWidget.value ? JSON.parse(dataWidget.value) : null; } catch (_) { data = null; }
        st = parse(data);
        derive();
        active = 0;
        playFrame = 0;
        undoStack.length = 0;
        redoStack.length = 0;
        lastSnap = snapNow();
        renderTimeline();
        renderPanel();
        syncOutputs();
    };

    const destroy = () => {
        clearInterval(headTimer);
        window.removeEventListener("keydown", onKey, true);
        if (playingAudio) { try { playingAudio.pause(); } catch (_) {} playingAudio = null; }
    };

    return {
        root, load, destroy, getState: () => st, validDone, setProgress,
        getTask: () => st.progress?.task || "",
        rerender: () => { save(); renderTimeline(); renderPanel(); },
        refreshLive: () => { syncOutputs(); refreshStatus(); },
        setRunText: (t) => { runText = t || ""; refreshStatus(); },
    };
}


/* ----------------------------------------------------------------- 挂到节点上 */
function hideWidget(w) {
    if (!w) return;
    try {
        w.computeSize = () => [0, -4];
        w.hidden = true;
        if (w.element) w.element.style.display = "none";
        if (w.inputEl) w.inputEl.style.display = "none";
    } catch (_) {}
}

function veDeps() {
    return { app, el, viewUrl, uploadFile, splitPath, openViewer, openMediaPicker, openAiSplitDialog, findActivePrefixWidget, hashText, vePlan, veJoins, veTotalFrames, JOINS, VE_AUDIO, VE_FPS, injectCss };
}

const EDGE_WIDGET = "参考视频最大边长";
const JOIN_WIDGET = "段间衔接";
const HEAD_WIDGET = "重叠帧数";
const FPS_WIDGET = "参考视频帧率";
const JOIN_OPTIONS = ["硬切", "复制", "引导", "图片引导"];
const PREFIX_NODE = "MiniMaxH3LatentPrefixCopy";

/** 显示/隐藏一个控件（隐藏时不占位置） */
function showWidget(w, shown) {
    if (!w) return;
    if (shown) {
        w.hidden = false;
        if (w.__h3Compute !== undefined) {
            if (w.__h3Compute) w.computeSize = w.__h3Compute; else delete w.computeSize;
            w.__h3Compute = undefined;
        }
    } else {
        w.hidden = true;
        if (w.__h3Compute === undefined) w.__h3Compute = Object.prototype.hasOwnProperty.call(w, "computeSize") ? w.computeSize : null;
        w.computeSize = () => [0, -4];
    }
}

function setup(node) {
    const dataWidget = node.widgets?.find((w) => w.name === DATA_WIDGET);
    if (!dataWidget) return;
    const modeWidget = node.widgets?.find((w) => w.name === MODE_WIDGET);
    // 「到最后一段」放在「输出第几段」正下方（显示顺序；旧工作流的值在 onConfigure 里按名字重新对应）
    try {
        const ws = node.widgets, i0 = ws.findIndex((w) => w.name === SEG_WIDGET), j0 = ws.findIndex((w) => w.name === TOEND_WIDGET);
        if (i0 >= 0 && j0 >= 0 && j0 !== i0 + 1) { const [tw] = ws.splice(j0, 1); ws.splice(i0 + (j0 < i0 ? 0 : 1), 0, tw); }
        // 「参考视频帧率」放在「参考视频最大边长」正下方
        const e0 = ws.findIndex((w) => w.name === EDGE_WIDGET), f0 = ws.findIndex((w) => w.name === FPS_WIDGET);
        if (e0 >= 0 && f0 >= 0 && f0 !== e0 + 1) { const [fw] = ws.splice(f0, 1); ws.splice(e0 + (f0 < e0 ? 0 : 1), 0, fw); }
    } catch (_) {}
    const std = buildSynthTimelineEditor(node, dataWidget, modeWidget, veDeps());
    const vid = buildVideoEditEditor(node, dataWidget, veDeps());
    const isVE = () => modeWidget?.value === MODE_VE;
    const cur = () => (isVE() ? vid : std);
    hideWidget(dataWidget);
    hideWidget(node.widgets?.find((w) => w.name === TASK_WIDGET));
    const wrap = el("div", { class: "h3wrap" }, [std.root, vid.root]);
    const applyMode = () => {
        const ve = isVE();
        std.root.style.display = ve ? "none" : "";
        vid.root.style.display = ve ? "" : "none";
        showWidget(getW(node, EDGE_WIDGET), ve || modeWidget?.value !== MODE_FL);  // 首尾帧模式不起作用，隐藏
        showWidget(getW(node, GLOBAL_INPUT), true);
        showWidget(getW(node, JOIN_WIDGET), false);  // 段间衔接已取消（衔接方式在前缀复制节点上选）；控件只为兼容旧工作流而保留
        showWidget(getW(node, FPS_WIDGET), !ve && modeWidget?.value !== MODE_FL);  // 只对「参考生视频」模式的参考视频起作用；视频编辑固定 24 帧、首尾帧没有参考视频
        showWidget(getW(node, HEAD_WIDGET), false);  // 重叠帧数已不在本节点设置（读前缀复制节点）；控件只为兼容旧工作流而保留
        app.graph?.setDirtyCanvas?.(true, true);
    };
    let wasVE = isVE();
    const editor = {
        root: wrap,
        load: () => { wasVE = isVE(); applyMode(); cur().load(); },
        rerender: () => cur().rerender(),
        getState: () => cur().getState(),
        validDone: () => cur().validDone(),
        setProgress: (...a) => cur().setProgress(...a),
        getTask: () => cur().getTask(),
        refreshLive: () => cur().refreshLive(),
        setRunText: (t) => cur().setRunText(t),
    };
    if (modeWidget) {
        const cb = modeWidget.callback;
        modeWidget.callback = function () {
            const r = cb?.apply(this, arguments);
            try {
                applyMode();
                if (isVE() !== wasVE) { wasVE = isVE(); editor.load(); } else cur().rerender();  // 在两种老模式之间切换只重画；进出视频编辑才重新读取数据
            } catch (err) { console.error("[H3 多段输入] 切换生成模式失败：", err); }
            return r;
        };
    }
    const mpw = getW(node, EDGE_WIDGET);
    if (mpw) {
        const cb = mpw.callback;
        mpw.callback = function () {
            const r = cb?.apply(this, arguments);
            try { if (isVE()) { vid.refreshLive(); vid.rerender(); } } catch (_) {}
            return r;
        };
    }
    const dom = node.addDOMWidget("h3ms_editor", "h3ms", wrap, {
        serialize: false,
        hideOnZoom: false,
        getMinHeight: () => 560,
    });
    if (dom) dom.computeSize = (w) => [w, 720];
    const prevRemoved = node.onRemoved;
    node.onRemoved = function () {
        try { std.destroy?.(); vid.destroy?.(); } catch (_) {}
        return prevRemoved?.apply(this, arguments);
    };
    node.__h3ms = editor;
    const curSz = node.size || [0, 0];
    node.setSize?.([Math.max(curSz[0], 760), Math.max(curSz[1], 1000)]);
    editor.load();
}

const SEG_WIDGET = "输出第几段";
const TASK_WIDGET = "任务编号";
const TOEND_WIDGET = "到最后一段";
const sleep = (ms) => new Promise((r) => setTimeout(r, ms));
let runningAll = false;
// 全部运行时，每一段要送给后端的「输出第几段」：直接改发出去的请求，不依赖界面控件的当前值。
const forcedSeg = new Map();
let forcedTask = "";   // 回退到界面逐段提交时，每一段都带上的任务编号
let captureJob = null; // 抓取模式：让官方 queuePrompt 照常序列化整张图，但不真的提交，只把要提交的内容截下来
let submitJob = null; // 正在提交的任务，用来记下每一段的 prompt_id
let partialCall = 0;  // 「执行到选定的输出节点」进行中：不接管，交给官方只跑选中的部分
function getComfyStores() {
    try {
        const pinia = document.querySelector("#vue-app")?.__vue_app__?.config?.globalProperties?.$pinia;
        const map = pinia?._s;
        if (!map || typeof map.get !== "function") return {};
        return {
            execStore: map.get("execution") || null,
            outStore: map.get("nodeOutput") || null,
            wfStore: map.get("workflow") || null,
        };
    } catch (_) {
        return {};
    }
}

function clearVirtualRunJobs() {
    try {
        getComfyStores().execStore?.forgetFinishedJobs?.(["h3-capture", "h3-runall"]);
    } catch (_) {}
}

function computeVisibleNodeSize(node) {
    if (!node || typeof node.computeSize !== "function") return null;
    if (node.showAdvanced) return node.computeSize();
    const patched = [];
    try {
        for (const w of node.widgets || []) {
            if (!w || !w.options?.advanced || w.hidden) continue;
            patched.push([w, Object.prototype.hasOwnProperty.call(w, "computeSize") ? w.computeSize : undefined]);
            w.computeSize = () => [0, -4];
        }
        return node.computeSize();
    } finally {
        for (const [w, prev] of patched) {
            if (prev === undefined) delete w.computeSize;
            else w.computeSize = prev;
        }
    }
}

function hasNodePreview(node) {
    if (!node) return false;
    try {
        const { outStore } = getComfyStores();
        const out = outStore?.getNodeOutputs?.(node);
        if (out && ((Array.isArray(out.images) && out.images.length) || (Array.isArray(out.audio) && out.audio.length))) return true;
        if (Array.isArray(node.imgs) && node.imgs.length) return true;
        if (node.videoContainer || node.widgets?.some((w) => w?.name === "video-preview")) return true;
        const el = document.querySelector(`[data-node-id="${node.id}"] .video-preview, [data-node-id="${node.id}"] [data-testid="node-media-preview"]`);
        return !!el;
    } catch (_) {
        return false;
    }
}

function installApiForce() {
    if (!api || typeof api.queuePrompt !== "function" || api.__h3msForce) return;
    const origQ = api.queuePrompt.bind(api);
    api.queuePrompt = function (number, data, ...rest) {
        if (captureJob) {
            if (!captureJob.data) captureJob.data = data;
            return Promise.resolve({ prompt_id: "h3-capture", number: 0, node_errors: {} });
        }
        // 最底层拦截：不管界面是从哪个入口提交的，只要提交内容里有「输出第几段=0」的 H3 节点，就改成跑全部段。
        try {
            if (!runningAll && !submitJob && !partialCall && !forcedSeg.size && data?.output && !rest[0]?.h3skip && !(rest[0]?.partialExecutionTargets?.length)) {
                const zero = Object.entries(data.output)
                    .filter(([, e]) => e?.class_type === NODE_NAME && e.inputs && (Number(e.inputs[SEG_WIDGET]) === 0
                        || (e.inputs[TOEND_WIDGET] === true && Number(e.inputs[SEG_WIDGET]) >= 1 && !e.inputs[TASK_WIDGET])))
                    .map(([id]) => String(id));
                if (zero.length) {
                    let targets = [];
                    try { targets = runAllTargets().filter((t) => zero.includes(String(t.node.id))); } catch (err) { console.error("[H3 多段输入] 查找要全部运行的节点失败：", err); }
                    if (!targets.length) {
                        try {
                            const live = liveNodes(NODE_NAME);
                            console.warn(`[H3 多段输入] 提交里有 ${zero.length} 个「输出第几段=0」的节点（id ${zero.join(",")}），但界面这边找不到可接管的节点。画面里当前有 ${live.length} 个 H3 多段输入节点：`);
                            for (const n of live) {
                                let parsed = "ok";
                                try { normalizeState(JSON.parse(getW(n, DATA_WIDGET)?.value || "{}")); } catch (e) { parsed = "时间线数据解析失败：" + e; }
                                console.warn(`  节点 ${n.id}：输出第几段=${JSON.stringify(getW(n, SEG_WIDGET)?.value)}，到最后一段=${JSON.stringify(getW(n, TOEND_WIDGET)?.value)}，有时间线数据控件=${!!getW(n, DATA_WIDGET)}，${parsed}`);
                            }
                        } catch (e) { console.warn("[H3 多段输入] 诊断失败：", e); }
                    }
                    if (targets.length) {
                        console.log("[H3 多段输入] 点运行时由最底层接管，开始跑全部段。");
                        doRunAll(targets, async () => data, null, null);
                        setTimeout(clearVirtualRunJobs, 0);
                        return Promise.resolve({ prompt_id: "h3-runall", number: 0, node_errors: {} });
                    }
                }
            }
        } catch (err) { console.error("[H3 多段输入] 接管运行失败：", err); }
        try {
            if (forcedSeg.size && data?.output) {
                for (const [id, k] of forcedSeg) {
                    const e = data.output[id];
                    if (e?.inputs && SEG_WIDGET in e.inputs) {
                        if (e.inputs[SEG_WIDGET] !== k) console.warn(`[H3 多段输入] 提交的「输出第几段」是 ${e.inputs[SEG_WIDGET]}，已改正为 ${k}。`);
                        e.inputs[SEG_WIDGET] = k;
                        if (forcedTask && TASK_WIDGET in e.inputs) e.inputs[TASK_WIDGET] = forcedTask;
                    }
                }
            }
        } catch (err) { console.error("[H3 多段输入] 改写提交内容失败：", err); }
        const ret = origQ(number, data, ...rest);
        if (submitJob && ret && typeof ret.then === "function") {
            const job = submitJob;
            return ret.then((res) => {
                try {
                    if (res?.prompt_id) {
                        job.lastId = res.prompt_id;
                        job.ids.push(res.prompt_id);
                        job.segOf.set(res.prompt_id, job.cur);
                    }
                } catch (_) {}
                return res;
            });
        }
        return ret;
    };
    api.__h3msForce = true;
    console.log("[H3 多段输入] 前端已加载：「输出第几段=0」跑全部段已启用。");
}

/* 工作流存档里控件值是按位置存的，位置一旦和载入时的控件顺序不一致就会整体错位（最大边长变 0 等）。
 * 所以保存时再按名字把这几个控件的值写进「时间线数据」的 cfg 里，载入时按名字放回去，和控件排列顺序无关。 */
const CFG_WIDGETS = () => [SEG_WIDGET, TOEND_WIDGET, EDGE_WIDGET, FPS_WIDGET, TASK_WIDGET, JOIN_WIDGET, HEAD_WIDGET];
function stampCfg(node, o) {
    if (!o || !Array.isArray(o.widgets_values)) return;
    const ser = (node.widgets || []).filter((w) => w.options?.serialize !== false);
    const di = ser.findIndex((w) => w.name === DATA_WIDGET);
    if (di < 0 || typeof o.widgets_values[di] !== "string") return;
    let obj;
    try { obj = o.widgets_values[di].trim() ? JSON.parse(o.widgets_values[di]) : {}; } catch (_) { return; }
    if (!obj || typeof obj !== "object" || Array.isArray(obj)) return;
    const cfg = {};
    for (const nm of CFG_WIDGETS()) { const w = getW(node, nm); if (w) cfg[nm] = w.value; }
    obj.cfg = cfg;
    o.widgets_values[di] = JSON.stringify(obj);
}
function restoreCfg(node) {
    const dw = getW(node, DATA_WIDGET);
    if (!dw || typeof dw.value !== "string" || !dw.value.includes('"cfg"')) return false;
    let obj;
    try { obj = JSON.parse(dw.value); } catch (_) { return false; }
    const cfg = obj && obj.cfg;
    if (!cfg || typeof cfg !== "object") return false;
    const isInt = (v) => typeof v === "number" && Number.isFinite(v) && Math.floor(v) === v;
    const ok = {
        [SEG_WIDGET]: (v) => isInt(v) && v >= 0,
        [TOEND_WIDGET]: (v) => typeof v === "boolean",
        [EDGE_WIDGET]: (v) => typeof v === "number" && Number.isFinite(v) && v >= 0,
        [TASK_WIDGET]: (v) => typeof v === "string",
        [JOIN_WIDGET]: (v) => JOIN_OPTIONS.includes(v),
        [HEAD_WIDGET]: (v) => isInt(v),
        [FPS_WIDGET]: (v) => typeof v === "number" && Number.isFinite(v) && v >= 0,
    };
    for (const nm of CFG_WIDGETS()) {
        const w = getW(node, nm);
        if (w && nm in cfg && ok[nm](cfg[nm])) w.value = cfg[nm];
    }
    delete obj.cfg;           // cfg 只存在于保存的文件里，界面和后端用的数据里不带它
    dw.value = Object.keys(obj).length ? JSON.stringify(obj) : "";
    return true;
}

/** 按类型自修复控件值：旧版本/控件顺序变动造成的错位（例如「到最后一段」里是空文本、「任务编号」里是「复制」）一律纠正。 */
function healWidgets(node, oldFile) {
    const isInt = (v) => typeof v === "number" && Number.isFinite(v) && Math.floor(v) === v;
    const fpsW = getW(node, FPS_WIDGET);
    if (fpsW && !(typeof fpsW.value === "number" && Number.isFinite(fpsW.value) && fpsW.value >= 0)) fpsW.value = 0;  // 旧版本该位置是「延续提示词」(布尔)，一律纠正成 0
    const seg = getW(node, SEG_WIDGET), te = getW(node, TOEND_WIDGET), ed = getW(node, EDGE_WIDGET);
    const tk = getW(node, TASK_WIDGET), jn = getW(node, JOIN_WIDGET), hd = getW(node, HEAD_WIDGET);
    let rescued = null;  // 错位到别的控件里的「段间衔接」选项
    for (const w of [te, tk]) if (w && typeof w.value === "string" && JOIN_OPTIONS.includes(w.value)) rescued = w.value;
    if (seg && !(isInt(seg.value) && seg.value >= 0)) seg.value = 0;
    if (te && typeof te.value !== "boolean") te.value = false;
    if (ed && !(typeof ed.value === "number" && Number.isFinite(ed.value) && ed.value >= 0)) ed.value = 0;
    if (tk && !(typeof tk.value === "string" && /^\d{8}_\d{6}$/.test(tk.value))) tk.value = "";
    if (hd && !isInt(hd.value)) hd.value = 22;
    if (jn && !JOIN_OPTIONS.includes(jn.value)) jn.value = rescued || (oldFile ? "硬切" : "复制");
    else if (jn && oldFile) jn.value = "硬切";
}

const liveNodes = (type) => ((app.rootGraph ?? app.graph)?._nodes || []).filter((n) => n.type === type && n.mode !== 2 && n.mode !== 4);
const getW = (node, name) => node?.widgets?.find((w) => w && (w.name === name || w.label === name));
function setW(node, name, value) {
    const w = getW(node, name);
    if (!w) return false;
    w.value = value;
    try { w.callback?.(value); } catch (_) {}
    return true;
}

/** 递归查找启用的「H3 潜空间前缀复制」节点（含启用子图），优先读取子图外层暴露的代理控件实时值 */
function findActivePrefixWidget(widgetName, isValid) {
    const visited = new Set();
    const walk = (graph, outers) => {
        const nodes = graph?._nodes;
        if (!Array.isArray(nodes)) return null;
        for (const n of nodes) {
            if (!n || n.mode === 2 || n.mode === 4) continue;
            if (n.type === PREFIX_NODE) {
                for (const holder of [...outers, n]) {
                    const w = getW(holder, widgetName);
                    if (w && (!isValid || isValid(w.value))) return w.value;
                }
            }
            const sg = n.subgraph;
            if (sg && !visited.has(sg)) {
                visited.add(sg);
                const hit = walk(sg, [...outers, n]);
                if (hit !== null && hit !== undefined) return hit;
            }
        }
        return null;
    };
    return walk(app.rootGraph ?? app.graph, []);
}

/** 工作流里「H3 潜空间前缀复制」节点上选的衔接方式（没有这个节点返回 null） */
function graphPrefixJoin() {
    try {
        return findActivePrefixWidget("衔接方式", (v) => JOIN_OPTIONS.includes(v));
    } catch (_) {}
    return null;
}

function runAllTargets() {
    const out = [];
    for (const n of liveNodes(NODE_NAME)) {
        const sw = getW(n, SEG_WIDGET);
        const dw = getW(n, DATA_WIDGET);
        const segv = Number(sw?.value);
        const toEnd = !!getW(n, TOEND_WIDGET)?.value;
        if (!sw || !dw || !(segv === 0 || (toEnd && segv >= 1))) continue;
        let st = null;
        try {
            const rawObj = JSON.parse(dw.value || "{}");
            if (rawObj && typeof rawObj === "object" && Array.isArray(rawObj.segments)) st = rawObj;
        } catch (_) {}
        if (!st) continue;
        const pj = graphPrefixJoin();
        const dj = pj ? (pj === "图片引导" ? "硬切" : pj) : (getW(n, MODE_WIDGET)?.value === MODE_FL ? "硬切" : "复制");
        const isve = getW(n, MODE_WIDGET)?.value === MODE_VE;
        out.push({ node: n, sw, orig: segv, from: segv === 0 ? 1 : segv, count: st.segments.length, joins: isve ? veJoins(st) : st.segments.map((_x, k) => (k === 0 ? "硬切" : dj)) });
    }
    return out;
}

// 跑全部段时，自动让「保存/读取/修剪」节点的编号与段号一致（每种节点图里恰好一个才改，否则只提示）。
const evPid = (ev) => ev?.detail?.prompt_id ?? null;
const pad2 = (n) => String(n).padStart(2, "0");
function newTaskId() {
    const d = new Date();
    return `${d.getFullYear()}${pad2(d.getMonth() + 1)}${pad2(d.getDate())}_${pad2(d.getHours())}${pad2(d.getMinutes())}${pad2(d.getSeconds())}`;
}

// 界面上的事件也写到 ComfyUI 终端和任务日志里（失败也不影响运行）
function h3Log(task, msg, level) {
    try { console[level === "error" ? "error" : level === "warn" ? "warn" : "log"](`[H3 多段输入] ${msg}`); } catch (_) {}
    try {
        api.fetchApi("/h3/log", {
            method: "POST",
            headers: { "Content-Type": "application/json" },
            body: JSON.stringify({ task, msg, level: level || "info" }),
        }).catch(() => {});
    } catch (_) {}
}

// 把已排队但还没跑的段从队列里删掉（只删这个任务自己的）
async function dropPending(ids) {
    if (!ids.length) return;
    try {
        await api.fetchApi("/queue", {
            method: "POST",
            headers: { "Content-Type": "application/json" },
            body: JSON.stringify({ delete: ids }),
        });
    } catch (err) {
        console.warn("[H3 多段输入] 删除排队中的后续段失败：", err);
    }
}

// 通过 executionId（兼容顶层与子图路径 a:b）找到画布节点并触发输出更新与刷新
function findNodeByExecutionId(graph, execId) {
    if (!graph || !execId) return null;
    const raw = String(execId);
    const direct = graph.getNodeById?.(raw) ?? graph._nodes_by_id?.[raw] ?? null;
    if (direct) return direct;
    if (!raw.includes(":")) return null;
    let g = graph;
    const parts = raw.split(":");
    for (let i = 0; i < parts.length; i++) {
        const part = parts[i];
        const node = g?.getNodeById?.(part) ?? g?._nodes_by_id?.[part] ?? null;
        if (!node) return null;
        if (i === parts.length - 1) return node;
        g = node.subgraph;
    }
    return null;
}

function applyNodeOutput(execId, output, merge, targetWf) {
    if (!execId || !output) return;
    const idStr = String(execId);
    try {
        const { outStore } = getComfyStores();
        outStore?.setNodeOutputsByExecutionId?.(idStr, output, { merge: !!merge });
        const g = targetWf?.graph ?? app.rootGraph ?? app.graph;
        const n = findNodeByExecutionId(g, idStr);
        if (n) {
            if (Array.isArray(output.images) && output.animated?.some?.(Boolean)) {
                n.previewMediaType = "video";
                n.hideOutputImages = false;
            }
            n.onExecuted?.(output);
        }
        app.graph?.setDirtyCanvas?.(true, true);
    } catch (_) {}
}

function ensureJobRegistered(pid, targetWf, wfId, promptOutput) {
    try {
        const { execStore } = getComfyStores();
        if (!execStore || !pid || !targetWf) return false;
        if (!execStore.queuedJobs?.[pid]?.workflow) {
            const now = performance.now();
            try {
                execStore.storeJob?.({
                    id: pid, nodes: Object.keys(promptOutput || {}), promptOutput: promptOutput || {},
                    startTime: now, submissionAcceptedAt: now, workflow: targetWf, mode: "canvas",
                });
            } catch (_) {
                try { execStore.registerJobOwner?.(pid, targetWf); } catch (_) {}
            }
        }
        if (targetWf.instanceId) {
            try { execStore.ensureSessionWorkflowPath?.(pid, targetWf.path || "__h3_unsaved__", targetWf.instanceId); } catch (_) {}
        }
        if (wfId) {
            try { execStore.registerJobWorkflowIdMapping?.(pid, wfId); } catch (_) {}
        }
        if (execStore.queuedJobs?.[pid]?.executionStartedAt !== undefined && execStore.activeJobId !== pid) {
            try { execStore.focusJob?.(pid); } catch (_) {}
        }
        if (execStore.queuedJobs?.[pid]?.outputs) {
            try { execStore.showJobOutputs?.(pid); } catch (_) {}
        }
        return true;
    } catch (_) {
        return false;
    }
}

async function syncOutputsFromHistory(pid, targetWf) {
    if (!pid) return;
    try {
        const resp = await api.fetchApi("/history/" + encodeURIComponent(pid));
        if (!resp?.ok) return;
        const hist = await resp.json();
        const outs = hist?.[pid]?.outputs;
        if (!outs || typeof outs !== "object") return;
        const { outStore } = getComfyStores();
        const g = targetWf?.graph ?? app.rootGraph ?? app.graph;
        for (const [nid, out] of Object.entries(outs)) {
            if (!out || (!out.images?.length && !out.animated?.length && !out.text?.length)) continue;
            const existing = outStore?.getNodeOutputByExecutionId?.(String(nid));
            const n = findNodeByExecutionId(g, String(nid));
            const isVideoOut = Array.isArray(out.images) && (out.animated?.some?.(Boolean) || n?.type === MERGE_NODE);
            if (!existing || isVideoOut) applyNodeOutput(nid, out, false, targetWf);
        }
    } catch (_) {}
}

// 盯着这个任务的各段：每段成功就记进度；任何一段出错/被停止，弹出明确提示（用后端提交时，后面没跑的段由后端删除）。
function watchJob(job, ed) {
    const finish = () => {
        api.removeEventListener("execution_start", onStart);
        api.removeEventListener("executed", onExec);
        api.removeEventListener("execution_success", onOk);
        api.removeEventListener("execution_error", onErr);
        api.removeEventListener("execution_interrupted", onInt);
        if (ed.__h3msJob === job) { ed.setRunText(""); ed.__h3msJob = null; }
    };
    const mine = (ev) => {
        const id = evPid(ev);
        return id == null ? job.ids.length > job.done : job.ids.includes(id);
    };
    const onStart = (ev) => {
        if (job.over) return;
        if (job.pending) { job.earlyEvents?.push({ type: "start", ev }); return; }
        if (!mine(ev)) return;
        const id = evPid(ev);
        if (!id) return;
        ensureJobRegistered(id, job.workflow, job.workflowId, job.promptOutput);
    };
    const onExec = (ev) => {
        if (job.over) return;
        if (job.pending) { job.earlyEvents?.push({ type: "exec", ev }); return; }
        if (!mine(ev)) return;
        const d = ev?.detail;
        if (!d?.output) return;
        const id = evPid(ev);
        const execId = String(d.display_node || d.node || "");
        if (!execId) return;
        try {
            const { execStore, wfStore } = getComfyStores();
            const owned = id ? execStore?.rememberStampAndCheckOutputOwner?.(id, d.workflow_id) : false;
            if (!owned) {
                const wf = wfStore?.activeWorkflow;
                const sameWf = !job.workflow || !wf || wf === job.workflow
                    || (wf.instanceId && wf.instanceId === job.workflow.instanceId)
                    || (job.workflowId && (wf.activeState?.id ?? wf.initialState?.id) === job.workflowId);
                if (sameWf) applyNodeOutput(execId, d.output, d.merge, job.workflow);
            }
        } catch (_) {}
    };
    const onOk = (ev) => {
        if (job.over) return;
        if (job.pending) { job.earlyEvents?.push({ type: "ok", ev }); return; }
        if (!mine(ev)) return;
        const id = evPid(ev);
        const seg = id != null ? job.segOf.get(id) : job.first + job.done;
        if (!seg) return;
        if (id) syncOutputsFromHistory(id, job.workflow);
        job.done += 1;
        h3Log(job.task, `第 ${seg}/${job.total} 段运行完成`);
        try { ed.setProgress(seg, job.task); } catch (err) { console.error("[H3 多段输入] 记录进度失败：", err); }
        if (job.submissionDone && job.done >= job.ids.length) {
            job.over = true; finish();
        } else if (ed.__h3msJob === job) {
            ed.setRunText(`正在运行……已完成 ${seg}/${job.total} 段`);
        }
    };
    const stop = async (ev, why) => {
        if (job.over || !mine(ev)) return;
        job.over = true;
        const id = evPid(ev);
        const seg = id != null ? job.segOf.get(id) : job.first + job.done;
        const rest = job.ids.filter((x) => x !== id && job.segOf.get(x) > (seg || 0));
        if (!job.viaBackend) await dropPending(rest);
        finish();
        const detail = ev?.detail || {};
        const reason = detail.exception_message ? `\n原因：${String(detail.exception_message).trim().slice(0, 400)}${detail.node_type ? `（节点 ${detail.node_type}）` : ""}` : "";
        const msg = `第 ${seg} 段${why}，已完成 ${(seg || job.first) - 1}/${job.total} 段，后面排队的 ${rest.length} 段已取消。下次把「输出第几段」设为 ${seg}、打开「到最后一段」，可从第 ${seg} 段继续。`;
        h3Log(job.task, msg + reason.replace(/\n/g, " "), "error");
        try { alert(`[H3 多段输入] ${msg}${reason}\n\n任务编号：${job.task}，日志在 output/h3_logs/${job.task}.log`); } catch (_) {}
    };
    const onErr = (ev) => {
        if (job.over) return;
        if (job.pending) { job.earlyEvents?.push({ type: "err", ev }); return; }
        stop(ev, "运行出错");
    };
    const onInt = (ev) => {
        if (job.over) return;
        if (job.pending) { job.earlyEvents?.push({ type: "int", ev }); return; }
        stop(ev, "被停止");
    };
    api.addEventListener("execution_start", onStart);
    api.addEventListener("executed", onExec);
    api.addEventListener("execution_success", onOk);
    api.addEventListener("execution_error", onErr);
    api.addEventListener("execution_interrupted", onInt);
    const replay = () => {
        const list = job.earlyEvents || [];
        job.earlyEvents = [];
        for (const item of list) {
            if (job.over) break;
            if (item.type === "start") onStart(item.ev);
            else if (item.type === "exec") onExec(item.ev);
            else if (item.type === "ok") onOk(item.ev);
            else if (item.type === "err") onErr(item.ev);
            else if (item.type === "int") onInt(item.ev);
        }
    };
    return { finish, replay };
}

// 回退办法：后端接口不可用时，由界面把各段依次提交（不等上一段跑完）
async function submitFromBrowser(original, args, targets, main, ed, start, total, task) {
    const job = { task, ids: [], segOf: new Map(), total, done: 0, first: start + 1, cur: 0, submissionDone: false, over: false, lastId: null, viaBackend: false };
    const watcher = watchJob(job, ed);
    ed.__h3msJob = job;
    submitJob = job;
    forcedTask = task;
    try {
        for (let i = start + 1; i <= total; i++) {
            for (const t of targets) {
                const k = Math.min(i, t.count);
                t.sw.value = k;
                try { t.sw.callback?.(k); } catch (_) {}
                forcedSeg.set(String(t.node.id), k);
            }
            ed.setRunText(`正在提交第 ${i}/${total} 段……`);
            job.lastId = null;
            job.cur = i;
            h3Log(task, `（界面提交）提交第 ${i}/${total} 段`);
            await original(...args);
            if (!job.lastId) {
                h3Log(task, `第 ${i} 段没有成功提交，后面的段不再提交。`, "error");
                await dropPending(job.ids);
                job.over = true; watcher.finish();
                try { alert(`[H3 多段输入] 第 ${i} 段没有成功提交（请看界面上的错误提示）。\n已提交的后续段已取消。`); } catch (_) {}
                return;
            }
        }
        job.submissionDone = true;
        if (!job.over) {
            ed.setRunText(`已提交 ${job.ids.length} 段，运行中……`);
            if (job.done >= job.ids.length) { job.over = true; watcher.finish(); }
        }
    } catch (err) {
        h3Log(task, `提交出现异常：${err?.message || err}`, "error");
        try { await dropPending(job.ids); } catch (_) {}
        job.over = true; watcher.finish();
        try { alert(`[H3 多段输入] 提交时出现异常：${err?.message || err}\n已提交的后续段已取消。`); } catch (_) {}
    } finally {
        submitJob = null;
        forcedTask = "";
        forcedSeg.clear();
    }
}

// 「输出第几段」= 0：点一次运行，由后端把全部段依次放进队列（不依赖浏览器页面一直开着）；
// 后端接口不可用时回退成界面逐段提交。每一段出错/被停止，后面没跑的段自动取消；记录已完成的段数，下次可以继续。
// 「输出第几段」= 0 时跑全部段的主流程：getData() 返回要提交的内容；submitFallback 是后端不可用时的回退。
async function doRunAll(targets, getData, submitFallback, fallbackOriginal) {
        if (runningAll) {
            console.warn("[H3 多段输入] 正在提交上一次的任务，请稍等一两秒再点。");
            return;
        }
        const main = targets[0];
        const total = main.count;
        const ed = main.node.__h3ms;
        if (total < 1 || !ed) return fallbackOriginal ? fallbackOriginal() : undefined;

        // 「输出第几段」= 0：新开任务从第 1 段跑到最后。
        // 「输出第几段」= N 且打开「到最后一段」：沿用上次的任务，从第 N 段跑到最后（前面的段必须已经跑完、内容没改过）。
        let start = 0;
        let task = "";
        const from = Math.max(1, main.from || 1);
        if (from > 1) {
            const done = ed.validDone();
            const oldTask = ed.getTask();
            if (from > total) {
                alert(`[H3 多段输入] 「输出第几段」是 ${from}，但只有 ${total} 段。`);
                return;
            }
            if (!oldTask || done < from - 1) {
                alert(`[H3 多段输入] 要从第 ${from} 段开始，需要前面 ${from - 1} 段已经在同一个任务里跑完、内容没有改过。\n`
                    + `现在只有前 ${done} 段是完整可用的。\n`
                    + (done > 0 ? `请把「输出第几段」设为 ${done + 1} 再运行，或设为 0 从头跑。` : "请把「输出第几段」设为 0，从头跑。"));
                return;
            }
            start = from - 1;
            task = oldTask;
        }
        if (!task) task = newTaskId();
        ed.setProgress(start, task);

        runningAll = true;
        try {
            h3Log(task, `点击运行：任务 ${task}，第 ${start + 1}~${total} 段（共 ${total} 段）${start > 0 ? "（沿用上次的任务，前面的段已完成）" : ""}`);
            const { wfStore } = getComfyStores();
            const targetWf = wfStore?.activeWorkflow ?? null;
            const wfId = targetWf?.activeState?.id ?? targetWf?.initialState?.id ?? undefined;
            let p = null;
            let res;
            const job = { task, ids: [], segOf: new Map(), total, done: 0, first: start + 1, cur: 0, submissionDone: true, over: false, viaBackend: true, workflow: targetWf, workflowId: wfId, promptOutput: {}, pending: true, earlyEvents: [] };
            const watcher = watchJob(job, ed);
            ed.__h3msJob = job;
            try {
                // 拿到要提交的内容：从官方 queuePrompt 截取（Get/Set 之类的虚拟节点也会处理好），或直接用已经拿到的
                p = await getData();
                if (!p?.output) throw new Error("没有截到要提交的内容");
                job.promptOutput = p.output;
                const body = {
                    output: p.output, workflow: p.workflow ?? p.extra_data?.extra_pnginfo?.workflow,
                    extra_data: p.extra_data, workflow_id: wfId, client_id: api.clientId, task,
                    start: start + 1, total, nodes: targets.map((t) => ({ id: String(t.node.id), count: t.count })),
                };
                const resp = await api.fetchApi("/h3/run_all", { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(body) });
                res = resp.ok ? await resp.json() : { ok: false, need_fallback: true, error: `HTTP ${resp.status}` };
            } catch (err) {
                res = { ok: false, need_fallback: true, error: String(err?.message || err) };
            }
            if (res.ok) {
                job.ids = res.ids || [];
                job.ids.forEach((id, k) => job.segOf.set(id, (res.segs || [])[k]));
                for (const pid of job.ids) ensureJobRegistered(pid, targetWf, wfId, p?.output);
                job.pending = false;
                watcher.replay();
                ed.setRunText(`已提交 ${job.ids.length} 段，运行中……`);
                h3Log(task, `已由后端提交 ${job.ids.length} 段。日志：${res.log || ""}`);
            } else if (res.need_fallback) {
                job.over = true;
                watcher.finish();
                h3Log(task, `后端接口不可用（${res.error}），改用界面逐段提交。`, "warn");
                if (submitFallback) await submitFallback({ targets, main, ed, start, total, task });
                else {
                    ed.setRunText("");
                    try { alert(`[H3 多段输入] 后端接口不可用（${res.error}），没法自动跑全部段。请把「输出第几段」改成具体的段号，一段一段运行。`); } catch (_) {}
                }
            } else {
                job.over = true;
                watcher.finish();
                h3Log(task, `提交失败：${res.error}`, "error");
                ed.setRunText("");
                try { alert(`[H3 多段输入] 提交失败：${res.error}\n任务编号：${task}，日志在 output/h3_logs/${task}.log`); } catch (_) {}
            }
        } catch (err) {
            h3Log(task, `运行出现异常：${err?.message || err}`, "error");
            ed.setRunText("");
            try { alert(`[H3 多段输入] 运行出现异常：${err?.message || err}`); } catch (_) {}
        } finally {
            runningAll = false;
            clearVirtualRunJobs();
            for (const t of targets) {
                const o = Number.isFinite(t.orig) ? t.orig : 0;
                t.sw.value = o;
                try { t.sw.callback?.(o); } catch (_) {}
            }
            app.graph?.setDirtyCanvas?.(true, true);
        }
    
}

function installRunAll() {
    installApiForce();  // 最底层的拦截（api.queuePrompt）：不管界面用哪个入口提交，都能接管「输出第几段=0」
    if (!api.__h3msAdopt) {
        api.addEventListener("execution_start", (ev) => {
            const d = ev?.detail;
            const pid = d?.prompt_id;
            if (!pid || !d?.workflow_id) return;
            try {
                const { execStore, wfStore } = getComfyStores();
                const activeWf = wfStore?.activeWorkflow;
                const activeWfId = activeWf?.activeState?.id ?? activeWf?.initialState?.id;
                if (activeWf && activeWfId && activeWfId === d.workflow_id && !execStore?.rememberStampAndCheckActiveWorkflow?.(pid, d.workflow_id)) {
                    ensureJobRegistered(pid, activeWf, d.workflow_id);
                }
            } catch (_) {}
        });
        api.addEventListener("executed", (ev) => {
            const d = ev?.detail;
            const pid = d?.prompt_id;
            const execId = String(d?.display_node || d?.node || "");
            if (!pid || !execId || !d?.output) return;
            try {
                const { execStore, wfStore } = getComfyStores();
                if (execStore?.rememberStampAndCheckOutputOwner?.(pid, d.workflow_id)) return;
                const activeWf = wfStore?.activeWorkflow;
                const activeWfId = activeWf?.activeState?.id ?? activeWf?.initialState?.id;
                if (activeWf && d.workflow_id && activeWfId === d.workflow_id) {
                    ensureJobRegistered(pid, activeWf, d.workflow_id);
                    applyNodeOutput(execId, d.output, d.merge, activeWf);
                }
            } catch (_) {}
        });
        api.__h3msAdopt = true;
    }
    if (app.__h3msRunAll || typeof app.queuePrompt !== "function") return;
    const original = app.queuePrompt.bind(app);
    app.queuePrompt = async function (...args) {
        // 点的是「执行到选定的输出节点」：带着「只执行这些节点」的参数，直接交给官方，只跑选中的部分
        const opt = args[2];
        const onlyIds = Array.isArray(opt) ? opt : opt?.queueNodeIds;
        if (Array.isArray(onlyIds) && onlyIds.length > 0) {
            partialCall++;
            try { return await original(...args); } finally { partialCall--; }
        }
        let targets = [];
        try { targets = runAllTargets(); } catch (err) { console.error("[H3 多段输入] 查找要全部运行的节点失败：", err); }
        if (!targets.length) return original(...args);
        const capture = async () => {
            captureJob = {};
            try { await original(...args); } finally { var cap = captureJob; captureJob = null; clearVirtualRunJobs(); }
            return cap?.data;
        };
        return doRunAll(targets, capture, (ctx) => submitFromBrowser(original, args, ctx.targets, ctx.main, ctx.ed, ctx.start, ctx.total, ctx.task), () => original(...args));
    };
    app.__h3msRunAll = true;
}

/* ----------------------------------------------------------------- 潜空间读取节点：「自动」时隐藏「读取编号」 */
const OLD_LOAD_TYPE = "MiniMaxH3LatentLoad";   // 已并进前缀复制节点；这里只用来迁移旧工作流
/** 前缀复制节点：读取方式选「自动」时，隐藏「读取文件夹或文件」「读取编号」 */
function patchLoadNode(nodeType) {
    const hideW = (w, hide) => {
        if (!w) return;
        if (!hide) {
            w.hidden = false;
            if (w.__h3Compute !== undefined) {
                if (w.__h3Compute) w.computeSize = w.__h3Compute; else delete w.computeSize;
                w.__h3Compute = undefined;
            }
        } else {
            w.hidden = true;
            if (w.__h3Compute === undefined) w.__h3Compute = Object.prototype.hasOwnProperty.call(w, "computeSize") ? w.computeSize : null;
            w.computeSize = () => [0, -4];
        }
    };
    const refresh = (node, mode = "create") => {
        const mw = getW(node, "读取方式");
        if (!mw) return;
        // 旧版保存在工作流里的取值
        if (typeof mw.value === "string") {
            if (mw.value.startsWith("自动") && mw.value !== "自动") mw.value = "自动";
            else if (mw.value.startsWith("手动") && mw.value !== "手动") mw.value = "手动";
        }
        const hide = mw.value !== "手动";
        hideW(getW(node, "读取编号"), hide);
        hideW(getW(node, "control_after_generate"), hide);
        hideW(getW(node, "读取文件夹或文件"), hide);
        try {
            const sz = computeVisibleNodeSize(node);
            if (sz && node.size) {
                const h = Math.max(sz[1], 30);
                if (mode === "create" || mode === "toggle") node.setSize?.([Math.max(node.size[0], sz[0]), h]);
                else if (node.size[1] < h) node.setSize?.([node.size[0], h]);
            }
        } catch (_) {}
        app.graph?.setDirtyCanvas?.(true, true);
    };
    const onCreated = nodeType.prototype.onNodeCreated;
    nodeType.prototype.onNodeCreated = function () {
        const r = onCreated?.apply(this, arguments);
        const mw = getW(this, "读取方式");
        if (mw) {
            const cb = mw.callback;
            mw.callback = (...a) => {
                const ret = cb?.apply(mw, a);
                try { refresh(this, "toggle"); } catch (_) {}
                return ret;
            };
        }
        try { refresh(this, "create"); } catch (_) {}
        return r;
    };
    const onConfigure = nodeType.prototype.onConfigure;
    nodeType.prototype.onConfigure = function () {
        const r = onConfigure?.apply(this, arguments);
        try { refresh(this, "configure"); } catch (_) {}
        return r;
    };
}


// 旧版「H3 潜空间前缀复制」有 conditioning 入口/出口和「音频上下文长度」「音频衔接」两个控件，已删除；
// 打开旧工作流时把控件值和连线顺序一并迁移，免得错位。
function migratePrefixCopyNodes(nodes, links) {
    if (!Array.isArray(nodes)) return;
    const MODES = ["复制", "引导", "图片引导", "硬切"];
    const L = (l) => Array.isArray(l)
        ? { id: l[0], o: l[1], os: l[2], t: l[3], ts: l[4] }
        : { id: l.id, o: l.origin_id, os: l.origin_slot, t: l.target_id, ts: l.target_slot };
    const setTs = (l, v) => { if (Array.isArray(l)) l[4] = v; else l.target_slot = v; };
    const setOs = (l, v) => { if (Array.isArray(l)) l[2] = v; else l.origin_slot = v; };
    for (const n of nodes) {
        if (!n || n.type !== PREFIX_NODE) continue;
        // 目标布局：[重叠帧数, 衔接方式, 音频衔接, 重绘幅度]；下面每一步都只处理旧布局，重复执行不会再改
        const wv = n.widgets_values;
        if (Array.isArray(wv) && wv.length === 5 && ["复制", "引导", "硬切"].includes(wv[2])
            && ["复制", "关键帧"].includes(wv[3])) {
            n.widgets_values = [wv[0], wv[2], "关键帧", wv[4]];       // v12 及更早：重叠帧数、音频上下文长度、衔接方式、音频衔接、重绘幅度
        } else if (Array.isArray(wv) && wv.length === 3 && MODES.includes(wv[1]) && typeof wv[2] === "number") {
            n.widgets_values = [wv[0], wv[1], "关键帧", wv[2]];       // v13~v16：重叠帧数、衔接方式、重绘幅度
        } else if (Array.isArray(wv) && wv.length === 2 && typeof wv[1] === "number") {
            n.widgets_values = [wv[0], "复制", "关键帧", wv[1]];      // v14：重叠帧数、重绘幅度
        }
        // conditioning 输入口：放在「衔接方式 / 音频衔接 / 重绘幅度 / 模型 / sigmas」之前
        if (Array.isArray(n.inputs) && !n.inputs.some((i) => i && i.name === "conditioning")) {
            let at = n.inputs.findIndex((i) => i && ["衔接方式", "音频衔接", "重绘幅度", "模型", "sigmas"].includes(i.name));
            if (at < 0) at = n.inputs.length;
            if (Array.isArray(links)) {
                for (const l of links) { const d = L(l); if (d.t === n.id && d.ts >= at) setTs(l, d.ts + 1); }
            }
            n.inputs.splice(at, 0, { name: "conditioning", type: "CONDITIONING", link: null });
        }
        // conditioning 输出口：第 2 个（latent, conditioning, model）
        if (Array.isArray(n.outputs) && !n.outputs.some((o) => o && o.name === "conditioning")) {
            const at = Math.min(1, n.outputs.length);
            if (Array.isArray(links)) {
                for (const l of links) { const d = L(l); if (d.o === n.id && d.os >= at) setOs(l, d.os + 1); }
            }
            n.outputs.splice(at, 0, { name: "conditioning", type: "CONDITIONING", links: null });
            n.outputs.forEach((o, k) => { if (o && o.slot_index !== undefined) o.slot_index = k; });
        }
    }
}

/** 「H3 潜空间读取」已并进前缀复制：取它的控件值，摘掉它和「上一段原始潜空间」口（重复执行不再变）。 */
function mergeLoadIntoPrefix(nodes, links) {
    if (!Array.isArray(nodes)) return;
    const L = (l) => Array.isArray(l)
        ? { id: l[0], o: l[1], os: l[2], t: l[3], ts: l[4] }
        : { id: l.id, o: l.origin_id, os: l.origin_slot, t: l.target_id, ts: l.target_slot };
    const setTs = (l, v) => { if (Array.isArray(l)) l[4] = v; else l.target_slot = v; };
    const dropLink = (k) => {
        const d = L(links[k]);
        const src = nodes.find((x) => x && x.id === d.o);
        const out = src?.outputs?.[d.os];
        if (out && Array.isArray(out.links)) out.links = out.links.filter((x) => x !== d.id);
        const dst = nodes.find((x) => x && x.id === d.t);
        const inp = dst?.inputs?.[d.ts];
        if (inp && inp.link === d.id) inp.link = null;
        links.splice(k, 1);
    };
    for (const n of nodes) {
        if (!n || n.type !== PREFIX_NODE) continue;
        let loaded = null;
        const idx = Array.isArray(n.inputs) ? n.inputs.findIndex((i) => i && i.name === "上一段原始潜空间") : -1;
        if (idx >= 0) {
            if (Array.isArray(links)) {
                for (let k = links.length - 1; k >= 0; k--) {
                    const d = L(links[k]);
                    if (d.t !== n.id) continue;
                    if (d.ts === idx) {
                        const src = nodes.find((x) => x && x.id === d.o);
                        if (src && src.type === OLD_LOAD_TYPE && Array.isArray(src.widgets_values)) loaded = src.widgets_values;
                        dropLink(k);
                    } else if (d.ts > idx) setTs(links[k], d.ts - 1);
                }
            }
            n.inputs.splice(idx, 1);
        }
        const wv = n.widgets_values;
        if (Array.isArray(wv) && wv.length === 4) {
            // 读取节点的控件值是 [文件夹, 编号, 编号后的自动递增, 读取方式]，和新增的四项顺序一致
            const ok = loaded && loaded.length >= 4 && typeof loaded[0] === "string" && typeof loaded[1] === "number";
            n.widgets_values = [...wv, ...(ok ? [loaded[0], loaded[1], loaded[2] || "fixed", loaded[3]] : ["h3_latent_chain", 0, "fixed", "自动"])];
        }
    }
    for (let i = nodes.length - 1; i >= 0; i--) {
        const n = nodes[i];
        if (!n || n.type !== OLD_LOAD_TYPE) continue;
        if (Array.isArray(links)) {
            for (let k = links.length - 1; k >= 0; k--) if (L(links[k]).o === n.id) dropLink(k);
        }
        nodes.splice(i, 1);
    }
}

function dropPrefixInputs(nodes, links) {
    if (!Array.isArray(nodes)) return;
    for (const n of nodes) {
        if (!n || n.type !== PREFIX_NODE || !Array.isArray(n.inputs)) continue;
        for (const name of ["衔接方式(来自多段输入)"]) {
            const idx = n.inputs.findIndex((i) => i && i.name === name);
            if (idx < 0) continue;
            if (Array.isArray(links)) {
                for (let k = links.length - 1; k >= 0; k--) {
                    const l = links[k];
                    const id = Array.isArray(l) ? l[0] : l.id, o = Array.isArray(l) ? l[1] : l.origin_id, os = Array.isArray(l) ? l[2] : l.origin_slot;
                    const t = Array.isArray(l) ? l[3] : l.target_id, ts = Array.isArray(l) ? l[4] : l.target_slot;
                    if (t !== n.id) continue;
                    if (ts === idx) {
                        const out = nodes.find((x) => x && x.id === o)?.outputs?.[os];
                        if (out && Array.isArray(out.links)) out.links = out.links.filter((x) => x !== id);
                        links.splice(k, 1);
                    } else if (ts > idx) {
                        if (Array.isArray(l)) l[4] = ts - 1; else l.target_slot = ts - 1;
                    }
                }
            }
            n.inputs.splice(idx, 1);
        }
    }
}

// 旧版「H3 多段输入」有「衔接方式」输出口，已删除（衔接方式改在「H3 潜空间前缀复制」的下拉框里选）；
// 打开旧工作流时把它去掉，后面输出口上的连线一起往前挪一位。
function dropMultiSegJoinOutput(nodes, links) {
    if (!Array.isArray(nodes)) return;
    for (const n of nodes) {
        if (!n || n.type !== "H3MultiSegmentInput" || !Array.isArray(n.outputs)) continue;
        const idx = n.outputs.findIndex((o) => o && o.name === "衔接方式");
        if (idx < 0) continue;
        if (Array.isArray(links)) {
            for (let k = links.length - 1; k >= 0; k--) {
                const l = links[k];
                const arr = Array.isArray(l);
                const id = arr ? l[0] : l.id, o = arr ? l[1] : l.origin_id, os = arr ? l[2] : l.origin_slot;
                const t = arr ? l[3] : l.target_id, ts = arr ? l[4] : l.target_slot;
                if (o !== n.id) continue;
                if (os === idx) {
                    const inp = nodes.find((x) => x && x.id === t)?.inputs?.[ts];
                    if (inp && inp.link === id) inp.link = null;
                    links.splice(k, 1);
                } else if (os > idx) {
                    if (arr) l[2] = os - 1; else l.origin_slot = os - 1;
                }
            }
        }
        n.outputs.splice(idx, 1);
    }
}

// 旧版「H3 视频合并」有已停用的「合并文件名」控件，现已删除并新增「手动修剪帧数」；旧版「H3 续接重叠帧修剪」
// 已并进合并节点：打开旧工作流时迁移控件值，并把修剪节点从连线中摘掉（图像/音频直通）。
function migrateMergeAndTrim(nodes, links) {
    if (!Array.isArray(nodes)) return;
    for (const n of nodes) {
        if (!n || n.type !== "H3VideoMerge") continue;
        let wv = n.widgets_values;
        // 每次切换工作流标签页都会重新加载图，所以每一步都只在「确认是那个旧布局」时才迁移，已经迁移好的不会被再挪一次。
        // ① 最旧布局（有「合并文件名」，第 13 个值是开关「合并后删除各段片段」）→ v27 布局
        if (Array.isArray(wv) && wv.length === 14 && typeof wv[12] === "boolean" && typeof wv[3] === "string"
            && ["解码音频", "原视频音频"].includes(wv[13])) {
            wv = n.widgets_values = [...wv.slice(0, 3), ...wv.slice(4, 13), 0, wv[13]];
        }
        // ② v27 布局（14 项，第 13 个值是数字「手动修剪帧数」）→ 现在的布局（16 项，「当前段号」后面带「运行后控制」，「总段数」后面是「衔接方式」）：
        //    帧率/编码格式/保存名称/音频来源/手动/当前段号/运行后控制/总段数/衔接方式/CRF/编码预设/像素格式/音频码率/保存元数据/合并后删除潜空间/合并后删除各段片段
        if (Array.isArray(wv) && wv.length === 14 && typeof wv[12] === "number" && typeof wv[3] === "string"
            && ["解码音频", "原视频音频"].includes(wv[13])) {
            const manual = Number(wv[9]) > 0 || Number(wv[12]) > 0;  // 以前手动填过总段数/修剪帧数的，保持手动开着
            wv = n.widgets_values = [wv[0], wv[3], wv[1], wv[13], manual, wv[2], "fixed", wv[9], "复制", wv[5], wv[6], wv[4], wv[7], wv[8], wv[10], wv[11]];
        }
        // ③ v30 布局（16 项，第 9 个值是「高级功能」开关）→ 现在的布局（16 项）：高级输入改用 ComfyUI 自带的「显示高级输入」，开关去掉
        if (Array.isArray(wv) && wv.length === 16 && typeof wv[4] === "boolean" && typeof wv[8] === "boolean"
            && ["解码音频", "原视频音频"].includes(wv[3])) {
            wv = n.widgets_values = [...wv.slice(0, 6), "fixed", wv[6], "复制", ...wv.slice(9)];
        }
        // ④ v31 布局（15 项，第 8 个值是数字「手动修剪帧数」）→ 现在的布局（16 项）：去掉「手动修剪帧数」（改成自动判断），
        //    「当前段号」后面补上自带的「运行后控制」（固定）
        if (Array.isArray(wv) && wv.length === 15 && typeof wv[4] === "boolean" && typeof wv[6] === "number" && typeof wv[7] === "number"
            && typeof wv[8] === "number" && ["解码音频", "原视频音频"].includes(wv[3])) {
            wv = n.widgets_values = [...wv.slice(0, 6), "fixed", wv[6], "复制", ...wv.slice(8)];
        }
        // ⑤ v32 布局（15 项，「当前段号」后面是运行后控制）→ 现在的布局（16 项）：「总段数」后面补上「衔接方式」（复制）
        if (Array.isArray(wv) && wv.length === 15 && typeof wv[4] === "boolean" && typeof wv[6] === "string" && typeof wv[7] === "number"
            && typeof wv[8] === "number" && ["解码音频", "原视频音频"].includes(wv[3])) {
            n.widgets_values = [...wv.slice(0, 8), "复制", ...wv.slice(8)];
        }
    }
    if (!Array.isArray(links)) return;
    const L = (l) => Array.isArray(l)
        ? { id: l[0], o: l[1], os: l[2], t: l[3], ts: l[4] }
        : { id: l.id, o: l.origin_id, os: l.origin_slot, t: l.target_id, ts: l.target_slot };
    for (const tn of nodes.filter((x) => x && x.type === "MiniMaxH3OverlapTrim")) {
        const inLink = (name) => {
            const i = (tn.inputs || []).findIndex((x) => x && x.name === name);
            if (i < 0) return null;
            const id = tn.inputs[i].link;
            const k = links.findIndex((l) => L(l).id === id);
            return k < 0 ? null : { k, d: L(links[k]) };
        };
        const src = { 0: inLink("图像"), 1: inLink("音频") };
        for (let k = links.length - 1; k >= 0; k--) {
            const d = L(links[k]);
            if (d.o !== tn.id) continue;
            const from = src[d.os];
            const dst = nodes.find((x) => x && x.id === d.t);
            if (from) {
                if (Array.isArray(links[k])) { links[k][1] = from.d.o; links[k][2] = from.d.os; }
                else { links[k].origin_id = from.d.o; links[k].origin_slot = from.d.os; }
                const so = nodes.find((x) => x && x.id === from.d.o)?.outputs?.[from.d.os];
                if (so && Array.isArray(so.links)) so.links.push(d.id);
            } else {
                if (dst?.inputs?.[d.ts]) dst.inputs[d.ts].link = null;
                links.splice(k, 1);
            }
        }
        for (const key of [0, 1]) {
            const f = src[key];
            if (!f) continue;
            const so = nodes.find((x) => x && x.id === f.d.o)?.outputs?.[f.d.os];
            if (so && Array.isArray(so.links)) so.links = so.links.filter((x) => x !== f.d.id);
            const kk = links.findIndex((l) => L(l).id === f.d.id);
            if (kk >= 0) links.splice(kk, 1);
        }
        nodes.splice(nodes.indexOf(tn), 1);
    }
}

function migrateMultiSegDynamicOutputs(nodes, links) {
    if (!Array.isArray(nodes) || !Array.isArray(links)) return;
    const LEGACY_REF = ["提示词"];
    for (let r = 1; r <= 3; r++) LEGACY_REF.push(`参考图${r}`, `参考视频${r}`, `参考视频音轨${r}`, `参考音频${r}`, `引导图片${r}`);
    for (let r = 4; r <= 6; r++) LEGACY_REF.push(`参考图${r}`, `引导图片${r}`);
    for (let r = 7; r <= 9; r++) LEGACY_REF.push(`参考图${r}`);
    const LEGACY_FL = ["首帧", "尾帧", "提示词", "引导图片1", "引导图片2", "引导图片3", "引导图片4", "引导图片5", "引导图片6"];

    const L = (l) => Array.isArray(l)
        ? { id: l[0], o: l[1], os: l[2], t: l[3], ts: l[4] }
        : { id: l.id, o: l.origin_id, os: l.origin_slot, t: l.target_id, ts: l.target_slot };
    const setOs = (l, v) => { if (Array.isArray(l)) l[2] = v; else l.origin_slot = v; };

    for (const n of nodes) {
        if (!n || n.type !== NODE_NAME) continue;
        const wv = Array.isArray(n.widgets_values) ? n.widgets_values : [];
        const modeVal = wv[1] === MODE_VE ? MODE_VE : wv[1] === MODE_FL ? MODE_FL : MODE_REF;
        if (modeVal === MODE_VE) continue;
        // 若 outputs 已经包含「长度」，说明已是新版动态布局，跳过
        if (Array.isArray(n.outputs) && n.outputs.some((o) => o && o.name === "长度")) continue;
        let st = null;
        try { st = typeof wv[0] === "string" && wv[0].trim() ? normalizeState(JSON.parse(wv[0])) : null; } catch (_) {}
        const newSpec = modeVal === MODE_FL ? flLayoutSpec() : refLayoutFromState(st || defaultState());
        const oldNames = Array.isArray(n.outputs) && n.outputs.length
            ? n.outputs.map((o) => o?.name || "")
            : (modeVal === MODE_FL ? LEGACY_FL : LEGACY_REF);

        for (let k = links.length - 1; k >= 0; k--) {
            const d = L(links[k]);
            if (d.o !== n.id) continue;
            const oldNm = oldNames[d.os] || "";
            const newIdx = newSpec.findIndex((s) => s.name === oldNm);
            if (newIdx >= 0) {
                setOs(links[k], newIdx);
            } else {
                const dst = nodes.find((x) => x && x.id === d.t);
                if (dst?.inputs?.[d.ts] && dst.inputs[d.ts].link === d.id) dst.inputs[d.ts].link = null;
                links.splice(k, 1);
            }
        }
        const linksBySlot = new Map();
        for (const l of links) {
            const d = L(l);
            if (d.o === n.id) {
                if (!linksBySlot.has(d.os)) linksBySlot.set(d.os, []);
                linksBySlot.get(d.os).push(d.id);
            }
        }
        n.outputs = newSpec.map((s, idx) => ({
            name: s.name,
            type: s.type,
            links: linksBySlot.get(idx) || null,
            slot_index: idx,
        }));
    }
}

function migrateGraphData(g) {
    if (!g || typeof g !== "object") return;
    migratePrefixCopyNodes(g.nodes, g.links); mergeLoadIntoPrefix(g.nodes, g.links); dropPrefixInputs(g.nodes, g.links); dropMultiSegJoinOutput(g.nodes, g.links); migrateMergeAndTrim(g.nodes, g.links); migrateMultiSegDynamicOutputs(g.nodes, g.links);
    for (const sg of (g.definitions?.subgraphs || [])) { migratePrefixCopyNodes(sg.nodes, sg.links); mergeLoadIntoPrefix(sg.nodes, sg.links); dropPrefixInputs(sg.nodes, sg.links); dropMultiSegJoinOutput(sg.nodes, sg.links); migrateMergeAndTrim(sg.nodes, sg.links); migrateMultiSegDynamicOutputs(sg.nodes, sg.links); }
}


/* ----------------------------------------------------------------- H3 视频合并：手动开关（高级输入由 ComfyUI 自带的「显示高级输入」折叠） */
const MERGE_NODE = "H3VideoMerge";
const MERGE_MANUAL = ["当前段号", "control_after_generate", "总段数", "衔接方式"];   // 「手动」关着时隐藏（后端也不使用）
function patchMergeNode(nodeType) {
    const apply = (node, mode = "create") => {
        const man = !!getW(node, "手动")?.value;
        for (const nm of MERGE_MANUAL) showWidget(getW(node, nm), man);
        try {
            const sz = computeVisibleNodeSize(node);
            if (sz && node.size) {
                if (mode === "create") {
                    node.setSize?.([Math.max(node.size[0], sz[0]), sz[1]]);
                } else if (mode === "toggle") {
                    const nextH = hasNodePreview(node) ? Math.max(node.size[1], sz[1]) : sz[1];
                    node.setSize?.([Math.max(node.size[0], sz[0]), nextH]);
                } else if (man && node.size[1] < sz[1]) {
                    node.setSize?.([Math.max(node.size[0], sz[0]), sz[1]]);
                }
            }
        } catch (_) {}
        app.graph?.setDirtyCanvas?.(true, true);
    };
    const hook = (node) => {
        for (const nm of ["手动"]) {
            const w = getW(node, nm);
            if (!w || w.__h3fold) continue;
            w.__h3fold = true;
            const cb = w.callback;
            w.callback = function () { const r = cb?.apply(this, arguments); try { apply(node, "toggle"); } catch (_) {} return r; };
        }
    };
    const onCreated = nodeType.prototype.onNodeCreated;
    nodeType.prototype.onNodeCreated = function () {
        const r = onCreated?.apply(this, arguments);
        this.previewMediaType = "video";
        this.hideOutputImages = false;
        try {
            const c = getW(this, "control_after_generate");
            if (c && c.value === "randomize") c.value = "fixed";  // 「当前段号」的运行后控制默认固定（读取旧工作流时由保存的值覆盖）
            hook(this); apply(this, "create");
        } catch (err) { console.error("[H3 视频合并] 折叠初始化失败：", err); }
        return r;
    };
    const onCfg = nodeType.prototype.onConfigure;
    nodeType.prototype.onConfigure = function () {
        const r = onCfg?.apply(this, arguments);
        this.previewMediaType = "video";
        this.hideOutputImages = false;
        try { hook(this); apply(this, "configure"); } catch (_) {}
        return r;
    };
}

app.registerExtension({
    name: "H3.MultiSegmentInput",
    async beforeConfigureGraph(graphData) {
        try { migrateGraphData(graphData); } catch (err) { console.error("[H3] 旧工作流迁移失败：", err); }
    },
    afterConfigureGraph() {
        const seen = new Set();
        const walk = (g) => {
            if (!g || seen.has(g)) return;
            seen.add(g);
            for (const n of g.nodes ?? g._nodes ?? []) {
                try {
                    n?.__h3ms?.load?.();
                } catch (err) {
                    console.error("[H3 多段输入] 载入后同步失败：", err);
                } finally {
                    if (n?.__h3Hydrating) n.__h3Hydrating = false;
                }
                if (n?.isSubgraphNode?.() || n?.subgraph) walk(n.subgraph);
            }
            if (g.subgraphs?.values) {
                for (const sg of g.subgraphs.values()) walk(sg);
            }
        };
        walk(app.rootGraph ?? app.graph);
    },
    async setup() {
        try { installRunAll(); } catch (err) { console.error("[H3 多段输入] 「0=全部段」未能启用：", err); }
    },
    async beforeRegisterNodeDef(nodeType, nodeData) {
        if (nodeData?.name === PREFIX_NODE) {
            try { patchLoadNode(nodeType); } catch (err) { console.error("[H3] 前缀复制节点界面初始化失败：", err); }
            return;
        }
        if (nodeData?.name === MERGE_NODE) {
            try { patchMergeNode(nodeType); } catch (err) { console.error("[H3] 视频合并节点界面初始化失败：", err); }
            return;
        }
        if (nodeData?.name !== NODE_NAME) return;
        const onCreated = nodeType.prototype.onNodeCreated;
        nodeType.prototype.onNodeCreated = function () {
            const r = onCreated?.apply(this, arguments);
            try {
                setup(this);
            } catch (err) {
                console.error("[H3 多段输入] 编辑器初始化失败，仍可直接编辑「时间线数据」：", err);
            }
            return r;
        };
        const onSer = nodeType.prototype.onSerialize;
        nodeType.prototype.onSerialize = function (o) {
            const r = onSer?.apply(this, arguments);
            try { stampCfg(this, o); } catch (err) { console.error("[H3 多段输入] 保存控件值失败：", err); }
            return r;
        };
        const onConn = nodeType.prototype.onConnectionsChange;
        nodeType.prototype.onConnectionsChange = function (type, index) {
            const r = onConn?.apply(this, arguments);
            try {
                const nm = this.inputs?.[index]?.name || "";
                if (type === 1 && (nm === GLOBAL_INPUT || /^第\d+段提示词$/.test(nm))) this.__h3ms?.rerender();
            } catch (_) {}
            return r;
        };
        const onConfigure = nodeType.prototype.onConfigure;
        nodeType.prototype.onConfigure = function (info) {
            const r = onConfigure?.apply(this, arguments);
            this.__h3Configured = true;
            this.__h3Hydrating = true;
            try {
                // 旧版工作流（没有「生成模式」，widgets_values 只有 3 项）：把值挪回正确的位置
                const wv = info?.widgets_values;
                if (Array.isArray(wv) && wv.length === 3 && typeof wv[1] === "number") {
                    setW(this, MODE_WIDGET, MODE_REF);
                    setW(this, SEG_WIDGET, wv[1]);
                    setW(this, "参考视频最大边长", wv[2]);
                }
                // v8 及以前保存的工作流：控件顺序是 时间线数据/生成模式/输出第几段/最大边长/任务编号/到最后一段（6 项；更早是 5 项）
                // 判断依据是值的类型：旧顺序 [..., 最大边长(数字), 任务编号(文字), 到最后一段(布尔)]，新顺序 [..., 到最后一段(布尔), 最大边长(数字), 任务编号(文字), ...]
                if (Array.isArray(wv) && wv.length >= 5 && typeof wv[1] === "string" && typeof wv[3] === "number" && typeof wv[4] === "string") {
                    const old = ["时间线数据", "生成模式", SEG_WIDGET, "参考视频最大边长", TASK_WIDGET, TOEND_WIDGET];
                    old.forEach((nm, k) => { if (k < wv.length) setW(this, nm, wv[k]); });
                    if (wv.length < 6) setW(this, TOEND_WIDGET, false);
                }
                // 保存的顺序有两种：
                //   v35 起：时间线数据/生成模式/输出第几段/到最后一段/最大边长/参考视频帧率(数字)/任务编号/段间衔接/重叠帧数
                //   v34 及以前：时间线数据/生成模式/输出第几段/到最后一段/最大边长/任务编号(文字)/段间衔接/重叠帧数/延续提示词(已删除)
                // 判断依据是第 6 项的类型：数字 = 新顺序；文字或没有 = 旧顺序。
                // 这一步按名字把值放回对应控件，不依赖控件在节点上的实际排列顺序——
                // 切换工作流标签页重新加载时，如果控件当时还是后端定义的顺序（最大边长在到最后一段前面），
                // 按位置赋值会让最大边长拿到「到最后一段」的值而被纠正成 0。重复执行结果不变。
                if (Array.isArray(wv) && wv.length >= 5 && typeof wv[1] === "string" && typeof wv[3] === "boolean" && typeof wv[4] === "number") {
                    const cur = typeof wv[5] === "number"
                        ? ["时间线数据", "生成模式", SEG_WIDGET, TOEND_WIDGET, "参考视频最大边长", FPS_WIDGET, TASK_WIDGET, JOIN_WIDGET, HEAD_WIDGET]
                        : ["时间线数据", "生成模式", SEG_WIDGET, TOEND_WIDGET, "参考视频最大边长", TASK_WIDGET, JOIN_WIDGET, HEAD_WIDGET];
                    cur.forEach((nm, k) => { if (k < wv.length) { const w = getW(this, nm); if (w) w.value = wv[k]; } });
                }
                restoreCfg(this);  // 保存时按名字存下的控件值，优先于上面按位置猜的结果
                const mw = getW(this, MODE_WIDGET);
                if (mw && mw.value !== MODE_FL && mw.value !== MODE_REF && mw.value !== MODE_VE) mw.value = MODE_REF;
                // v9 之前保存的工作流（控件值不足 8 项，没有「段间衔接」）：保持硬切，不擅自改成新默认的「复制」
                const oldFile = Array.isArray(wv) && wv.length < 8;
                healWidgets(this, oldFile);
            } catch (_) {}
            try {
                this.__h3ms?.load();
            } catch (err) {
                console.error("[H3 多段输入] 载入失败：", err);
            }
            return r;
        };
    },
});
