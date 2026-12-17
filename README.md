# ComfyUI-Prompt

面向 ComfyUI 与 MiniMax H3 的自研节点套件（共 **15 个节点**），涵盖四大模块：**AI 提示词工程、H3 多段长视频时间轴与潜空间续接、无 SAM3 人脸追踪修复贴回、本地节点 AI 汉化与视频对比审片**。

---

## 依赖边界（是否依赖第三方节点）

本插件 **不依赖任何第三方自定义节点包**（如 SAM3、Impact Pack 等），各模块均自包含或仅对接 ComfyUI 官方内置节点：

| 模块 | 内部机制与外部依赖 |
| :--- | :--- |
| **H3 潜空间读取与保存** | `H3 潜空间前缀复制` + `H3 潜空间保存` 仅操作标准 `LATENT` / `CONDITIONING`（`NestedTensor` 音视频联合潜空间）。将 **保存节点置于一采之后、二采放大之前**，即可与**任意二采/放大/精修节点**完全解耦（二采仅改变放大后潜空间分辨率，不影响一采原始潜空间续接）。 |
| **人脸优化与无痕贴回** | `H3 人脸追踪提取` + `H3 主体还原` **零外部节点依赖**（不依赖 SAM3 或外部 Mask 节点）。底层直接调用 `onnxruntime` 运行 SCRFD + ArcFace + BiSeNet，并内置双层对齐与拉普拉斯融合；中间的修复采样/超分分支可自由串联任意模型（H3 低重绘、SeedVR2、CodeFormer 等）。 |
| **多段编排与视频输出** | 仅 `H3 批量添加引导` 在运行时按类名调用 ComfyUI 官方内置 `MiniMaxH3AddGuide`；其余编排、引导裁切、音视频分轨与编码合成均由本仓库独立实现。 |
| **Python 与系统组件** | 复用 ComfyUI 自带 `torch` / `numpy` / `Pillow` / `opencv-python` / `safetensors`。可选：`onnxruntime-gpu`（或 `onnxruntime`）用于人脸链路，`av`（未装自动回退 OpenCV）与 `ffmpeg`（或 `imageio_ffmpeg`）用于视频编解码。 |

---

## 节点清单（15 个）

> 菜单统一位于 `自定义/` 分类下，`__init__.py` 自动扫描 `nodes/*.py`（忽略 `_` 开头的公共模块）。

### 1. AI 提示词与多行出图
| 显示名 | 内部类名 | 核心功能与关键约定 |
| :--- | :--- | :--- |
| ✨ 提示词翻译（扩写/翻译） | `AIPromptTranslator` | 按目标模型规范（FLUX / Qwen / Z-Image / SDXL / Kontext 等）直出中英双语提示词与负面词；支持最多 10 张参考图反推/改图。 |
| ✨ 提示词翻译（含CLIP编码） | `AIPromptTranslatorCLIP` | 同上，直接输出 `CONDITIONING` 正负条件。 |
| 🎬 视频提示词（AI当导演） | `VideoPromptWriter` | 基于 ComfyUI V3 schema（`io.Autogrow`）。内置六轴全息电影导演指令（宏观微粒光场→微观肤质毛孔→刺绣面料→前中远景→手眼脚重心→DP运镜→远中近三层声景/台词/节奏配乐）；支持 `motion_transfer` 六宫格源视频抽帧迁移、多段滚动记忆（`output/h3_prompt_memory/`）、防死黑词清洗与 `固定` 模式磁盘指纹缓存。 |
| 📝 多行提示词（逐条出图） | `PromptLineList` | 按行批量输出提示词列表，内置中文视角简写转英文（多视图/LoRA 测试）。 |

### 2. H3 多段编排与潜空间续接
| 显示名 | 内部类名 | 核心功能与关键约定 |
| :--- | :--- | :--- |
| H3 多段输入 | `H3MultiSegmentInput` | 集成时间轴面板（上限 20 段），支持 **参考生视频 / 首尾帧视频 / 视频编辑**；按模式动态输出规范端口类型、`@` 呼出素材库、AI 一键拆段、`输出第几段=0` 自动全段入队及第 2 段起前 12 帧禁区防呆。 |
| H3 批量添加引导 | `H3BatchAddGuide` | 按 `17k+5` 像素帧网格（`copy/guide` 向下对齐、`image_guide` 向上对齐 `17m`）批量写入本段帧级引导图与参考视频引导，按目标 `latent` 实际尺寸裁切。 |
| H3 潜空间前缀复制 | `MiniMaxH3LatentPrefixCopy` | 读取上一段潜空间做 `复制 / 引导 / 图片引导 / 硬切` 及音视频 `noise_mask` 前缀锁定（`复制` 采用前段硬锁 0 + 后段 H3 时移余弦渐进释放消除交界断崖），仅清理完全落在锁区内的冲突锚点，保留跨段整段视频引导。 |
| H3 潜空间保存 | `MiniMaxH3LatentSave` | 将当前段潜空间与对齐校验状态写入 `output/h3_latent_chain/` 并登记 `output/h3_tasks/<task>.json`；随后在传给下游的 `latent` 上自动解除前缀时间锁（完整保留 SAM3/MVEx 空间遮罩与音频掩码），放行二采精修。 |
| H3 音视频latent分离 | `H3SeparateAVLatent` | 将 H3 `NestedTensor` 联合潜空间拆分为独立视频潜空间 `[B,24,T,H,W]` 与音频潜空间 `[B,32,2,L]`（按各自流保留 `noise_mask`）。 |
| H3 视频合并 | `H3VideoMerge` | 裁除段间重叠帧，默认开启 `接缝过渡` 做自动光影/色温对齐 + DIS 前向投射光流与宽羽化防重影融合（局部块或全局断崖自动执行最多 14 帧光流桥接）、段内静态背景自动稳光除闪（消除 17 帧 VAE 分块曝光阶跃）与出片局部突刺自检；合成 `output/video/` 成片并内嵌 `prompt`/`workflow` 元数据。 |
| H3 释放内存 | `H3FreeMemory` | 节点串联透传，按开关卸载模型、清理显存缓存、`gc.collect` 与 Linux `malloc_trim`。 |

### 3. 无 SAM3 人脸精修与贴回工具
| 显示名 | 内部类名 | 核心功能与关键约定 |
| :--- | :--- | :--- |
| H3 人脸追踪提取 | `H3FaceExtract` | SCRFD 扫脸（高清自动 2×2 分块）+ ArcFace 认人 + 5 点相似摆正 + **3 帧滑窗中值去尖峰 + 零相位 One-Euro 防抖**。支持多人 `2×2`/`3×3` 宫格提取与 `BORDER_REPLICATE` 越界防镜像；`对齐H3帧网格` 默认 `False` 适配超分与通用修复。 |
| H3 主体还原 | `MVEx_SubjectUncropEnhanced` | 接 `人脸数据包` 走自适应真人肤质精修与无痕贴回：**Tier-1** SCRFD 平滑粗对齐 + 相关性自校验兜底防大角度歪头拉偏；**Tier-2** 256px 内脸五官旋转椭圆欧氏 ECC（四重平滑门控）消除 24Hz 锯齿跳动；`真人肤质精修` 默认分时加载 `FaceUpDAT`（CUDA FP16 + 自动 FP32 回退）3 帧稳像 + 2K 参考脸微浮雕 + 解剖毛孔与去黄牙齿；按实际 `face_px` 自适应工作分辨率（仅大特写 `>520px` 启用 1024）、BiSeNet 纯肤色闭环锁光 + 低频动态收缩的多频融合防透影贴回。不接 `人脸数据包` 走通用 4K 双遍遮罩还原。 |
| H3 视频对比 | `H3VideoCompare` | 支持最多 3 路视频 + 参考图/遮罩/音频同屏审片，提供左右/上下卷帘、并排/三屏、`C` 闪切、热力图增益、`Z` 放大镜、A-B 循环与高分辨率对比 MP4 导出。 |

### 4. 界面汉化
| 显示名 | 内部类名 | 核心功能与关键约定 |
| :--- | :--- | :--- |
| 🌐 节点汉化（AI） | `NodeLocalizerAI` | 扫描本地节点并调用大模型意译节点名/端口/提示/选项/右键菜单，结果存 `translations/zh-CN/`；支持画布右键指定节点手改与热刷新。 |

---

## 核心连线铁律与避坑

1. **H3 多段长视频续接**
   * `H3 多段输入` → 提示词/长度/参考素材按模式接 `视频提示词（AI当导演）` 与官方 `MiniMaxH3ReferenceToVideo` → 末尾 `引导` 接 `H3 批量添加引导`。
   * **二采位置铁律**：`H3 潜空间前缀复制` 放在一采采样前；`H3 潜空间保存` 必须放在**一采之后、二采放大之前**，保证上下段潜空间尺度一致且可任意更换二采节点。
   * **防二采首帧重影铁律**：若一采通过 `H3 批量添加引导` 注入了低分辨率引导帧（如 `1376×768`），二采放大节点的 `positive` **必须直连加引导之前的 `MiniMaxH3ReferenceToVideo` 输出 0**，严禁接入加引导后的低分辨率条件，否则 `1.5×` 放大采样会导致第 1~3 帧产生重影。

2. **无 SAM3 人脸精修与贴回**
   * 原视频帧（VAE 解码输出）→ `H3 人脸追踪提取` → `人脸视频` 送去超分（如 SeedVR2，建议 `resolution >= 768`）或 H3 局部低重绘（若配 `MiniMaxH3SigmaShift(shift=12)`，实测 `denoise` 须控在 `0.05~0.07` 才不易改写五官结构；走 H3 采样可开 `对齐H3帧网格=True`）。
   * 修复后视频 + 原始视频帧 + `人脸数据包` → `H3 主体还原` → `H3 视频合并`。

---

## 前端扩展与 HTTP API 说明

### 前端模块（`web/`）
| 文件 | 职责说明 |
| :--- | :--- |
| `web/h3_multiseg.js` | 时间轴编辑器、轨道拖拽、素材选择器、`afterConfigureGraph` 连线防断守卫、`输出第几段=0` 队列接管（`/h3/run_all`）与任务状态轮询。 |
| `web/custom_nodes.js` | AI 模型列表拉取弹窗、`VideoPromptWriter` V3 动态 `Autogrow` 端口置顶与旧图残余槽位迁移清理。 |
| `web/video_compare.js` | 单 `<canvas>` 多路合成播放器（卷帘、闪切、差分热力、局部放大镜、A-B 循环、全屏审片与原分辨率 PNG 截图）。 |
| `web/autotranslate_logic.js` / `web/autotranslate_ui.js` | 运行期节点名称/端口/菜单词条补丁注入与右键手改汉化浮窗。 |

### 后端 HTTP API 路由（基于 `PromptServer.instance.routes`）
| 路由 | 方法 | 用途 | 所属文件 |
| :--- | :---: | :--- | :--- |
| `/custom_nodes/models` | `POST` | 按指定 Provider/Key 拉取可用模型清单 | `ai_translator.py` |
| `/h3/run_all` | `POST` | 接管多段任务按 `1..N` 顺次入队并在某段失败时清理后续队列 | `h3_multisegment_input.py` |
| `/h3/log` | `POST` | 接收前端队列/调度日志写入 `output/h3_logs/<task>.log` | `h3_multisegment_input.py` |
| `/h3/media` | `GET` | 扫描 `input/` 与 `output/` 返回 `img / vid / aud` 媒体列表 | `h3_multisegment_input.py` |
| `/h3/upload` | `POST` | 媒体上传与 `size + SHA-256` 去重入库 | `h3_multisegment_input.py` |
| `/h3/ai_providers` | `GET` | 列出已配置好凭据的大模型服务商 | `h3_multisegment_input.py` |
| `/h3/ai_models` | `POST` | 获取拆段用 AI 服务商模型列表 | `h3_multisegment_input.py` |
| `/h3/split_prompt` | `POST` | 时间轴 AI 一键拆段（整片重拆 / 续写下一幕 / 局部范围重写） | `h3_multisegment_input.py` |
| `/autotranslate/data` | `GET` | 读取 `translations/zh-CN/` 汉化词库与手动覆盖映射 | `node_localizer.py` |
| `/autotranslate/collect` | `POST` | 上报前端捕获的未翻译节点原始词条至待译队列 | `node_localizer.py` |
| `/autotranslate/target` | `GET` / `POST` | 查询或保存指定目标节点的汉化翻译并触发热更新 | `node_localizer.py` |

---

## 安装与配置

```bash
cd ComfyUI/custom_nodes
git clone https://github.com/beyayyllpe/ComfyUI-Prompt.git
```

* **API 凭据与系统模板**：首次加载会在根目录生成 `ai_prompt_keys.json`（已被 `.gitignore` 忽略，请勿提交公钥），支持 DeepSeek、通义千问、Gemini、OpenAI、Claude、腾讯/百度翻译及任意 OpenAI 兼容端点，亦自动读取环境变量 `DEEPSEEK_API_KEY`、`DASHSCOPE_API_KEY`、`GEMINI_API_KEY`、`OPENAI_API_KEY`、`ANTHROPIC_API_KEY`。提示词系统模板位于 `ai_prompt_templates.json`，按内部版本自动迁移更新。
* **人脸 ONNX 权重路径**：自动检索 `ComfyUI/models/insightface/models/buffalo_l/`，缺失时从 HuggingFace（支持 `HF_ENDPOINT` 镜像变量）下载至 `ComfyUI/models/h3_face/`：
  * `det_10g.onnx`（SCRFD 5 点检测，必需）
  * `w600k_r50.onnx`（ArcFace 身份比对，仅单人模式接参考人脸时使用）
  * `bisenet_resnet_34.onnx`（19 类语义分割防遮挡，缺失时自动降级关键点解剖遮罩）

---

## 许可证

`nodes/h3_video_chain_nodes_v1_7.py` 中音频锚定与渐进遮罩逻辑改编自 `ComfyUI-H3-Motion-Context`（GPL-3.0）与 `ComfyUI_MiniMaxH3_Director`（Apache-2.0），整体仓库按 **GNU GPL v3.0** 协议开源（见 [LICENSE](LICENSE)）。
