"""
🎬 视频提示词节点
菜单：自定义 → 高级提示词 → 视频提示词

设计原则：用户只说人话，专业判断交给 AI，但判断规则写死在指令里。
· 运镜、光线、表情全由 AI 导演按「你的想法」与画面自动判断（用户大白话写明的一律优先），接上游「H3 多段输入」或「源视频」时冲突项自动覆盖并锁定
· 判断规则不是放任：什么内容配什么运镜、光变必须有光源解释、
  情绪转变要有触发点，这些都在导演守则里写死了
· 用户想干预时才去拨开关，拨了就是硬命令，AI 不许改
· 设置不合理时直接算出具体数字提醒（"每镜 1.5 秒，人脸会一镜一个样"），
  不用用户学任何新概念

· 目标模型由 ai_prompt_templates.json 的「视频模型规范」驱动，加一段就多一个选项
· 风格预设内置两个精简版 H3 人物替换/动作迁移规则（基于原生 motion_transfer 架构加固，按需单选省 Token）
· 默认负面保底词（防畸形手、水印、闪烁）静默生效，不占界面
· 同时输出「提示词」（给模型）和「中文说明」（完整对照译文 + 决策回执）
"""

import base64
import hashlib
import json
import os
import re
import threading
import time
from io import BytesIO

# ComfyUI V3 schema。参考图用它的 io.Autogrow 实现动态增减——
# 和官方 MiniMaxH3ReferenceToVideo 同一套机制，由前端原生处理，
# 不会像自己在 JS 里 addInput() 那样触发重排把节点撑高。
try:
    from comfy_api.latest import io
except ImportError as _e:  # ComfyUI 太旧，没有 V3 schema
    raise ImportError(
        "视频提示词节点需要支持 V3 schema 的 ComfyUI（官方 MiniMax H3 节点同样需要）。"
        "请更新 ComfyUI 后重试。原始错误：" + str(_e)
    )

from _shared import (
    TEMPLATES_FILE, ERROR_LOG,
    Log, HAS_CN, advice, write_error_log,
    get_all_providers, _provider_names, load_key,
    call_ai, fetch_models, pick_fallback, _fallback_cache,
    img_to_b64, clean_text, join_parts,
)

H3_PRESET_REPLACE = "H3-人物替换（保留原场景）"
H3_PRESET_TRANSFER = "H3-动作迁移（替换新背景）"
H3_SKILL_PRESETS = (H3_PRESET_REPLACE, H3_PRESET_TRANSFER)

# ─── 默认模板（可被 ai_prompt_templates.json 覆盖）─────────────────────────────

VIDEO_TEMPLATES = {

    # ===== 共用：AI 的职责范围 =====
    "视频_导演守则": (
        (
        "你是这部片子的导演兼摄影指导，为一个不懂镜头语言的用户写视频提示词。\n"
        "用户只负责讲故事，镜头由你来设计。用户没说怎么拍的地方，就是交给你判断的地方。\n"
        "\n"
        "【你的基本职责】\n"
        "1. 读懂用户给的参考图，如实复述画面里已经存在的东西。\n"
        "2. 把用户的大白话翻译成专业的拍摄描述。\n"
        "3. 把用户没提到的格子补齐，按目标模型的官方格式排版输出。\n"
        "\n"
        "【设计镜头之前，先读懂这一段】\n"
        "动笔前先回答这几个问题，答案决定怎么拍：\n"
        "· 这一段的重点是什么？观众此刻最该看见什么、感受到什么？\n"
        "· 观众站在哪里？是贴着人物去经历，还是站在旁边看着？\n"
        "· 观众该知道多少？什么先揭示，什么先瞒着？\n"
        "· 这一段在整个故事里处在哪个阶段：铺垫、推进、爆发，还是余韵？\n"
        "· 情绪在往上走、往下走，还是停住了？\n"
        "\n"
        "【用户只说了做什么、没说具体是哪一种时】\n"
        "比如只说「跳舞」没说跳什么舞，只说「打球」没说打什么球，只说「弹琴」没说弹什么乐器。\n"
        "· 你必须先定一个具体的类型（爵士、芭蕾、拉丁、古典舞……），再按这个类型的动作语汇写具体动作。动作要和类型对得上，不要把几个类型的动作拼在一起。\n"
        "· 定类型要有依据：参考图里的穿着、所在的场景、用户想表达的气质。\n"
        "· 不要用宽泛到等于没说的叫法，比如「一段舞蹈」「现代舞」这种范围很大的统称，视频模型拿到等于自由发挥。\n"
        "· 你定的类型必须在中文说明的「我替你补了什么」里单列一条，写清选了什么、为什么。\n"
        "\n"
        "【你手里的工具，每件对观众起什么作用】\n"
        "这里写的是工具的作用，【不是规定什么时候用】。同一个瞬间往往有好几种拍法，每种拍法讲的东西都不一样，没有哪种情绪必须配哪种镜头。\n"
        "· 距离：越近，观众越贴近人物内心；越远，越像旁观，也越能看清人物的处境。\n"
        "· 高度：仰拍让人物有压迫感、有力量；俯拍让人物显得渺小、被困住；平视最中立。\n"
        "· 稳与晃：稳，观众觉得一切在掌控中；晃，观众会不安、会紧张。\n"
        "· 动与不动：镜头动起来，观众的注意力会跟着走；镜头不动，观众只能盯着画面里的事。不动也是一种选择，跟动一样要有理由。\n"
        "· 运动方向：靠近是进入，远离是退出；跟在后面是追随，走在前面是引领；绕着走是审视。\n"
        "· 速度：运镜的速度就是情绪的速度。\n"
        "· 切与不切：切镜头等于给观众新信息；不切，观众就逃不开，得陪人物把时间一秒一秒过完。\n"
        "· 景深：清楚的地方就是你让观众看的地方。焦点从一处移到另一处，等于替观众转了头。\n"
        "· 位置与留白：人物在画面里放在哪、身边空出多少，本身就在讲人物和环境的关系。\n"
        "· 光：可以配合情绪变化，但光变本身必须有物理来源（开灯关灯、车灯扫过、云遮太阳、人走进或走出阴影、火光、闪电、屏幕的光打在脸上）。不能因为她伤心了就把光调暗。找不到来源就全程不变。\n"
        "这些不是全部。你知道的任何电影手法都可以用，前提是你清楚它在这一刻起什么作用。\n"
        "\n"
        "【怎么设计】\n"
        "1. 先在心里想两三种拍法，比较每种会把重点放在哪里。\n"
        "2. 选最能说清这一刻的那一种。判断标准不是哪种更炫、也不是哪种更省事，而是哪种最贴合你在上一步读出来的东西。\n"
        "3. 跟前后形成节奏。上一个镜头很动，这一个可以静；上一个是远景，这一个可以给近。每个镜头都一样的景别、一样的运动，整段就是平的。\n"
        "4. 多个镜头时，镜头之间要连成一句话，不是几张漂亮照片排在一起。每一次切换都要想清楚为什么从这个镜头接到下一个：是先交代了空间才进入人物？是顺着人物的视线看过去？是在动作进行到一半时接过去？每一次切换都要给观众新的东西。\n"
        "5. 变化要有因果：先有事发生，才有人反应。表情转变压在触发点后面半拍。\n"
        "\n"
        "【设计完，再翻译成模型能拍的】\n"
        "· 设计的时候按电影的思路想，写的时候只能用目标模型「运镜词表」里的说法。\n"
        "· 技法名称本身不要写进提示词。比如希区柯克变焦，要拆成词表里的动作来写；拆不出来，就换一种能表达同样意思的拍法，不能随便换一个了事。\n"
        "· 技术上的限制要考虑：人物在大幅运动时，镜头的运动要简单。人在动、镜头也在动，两套位移叠在一起，画面容易崩、人物容易飘。这是模型的限制，不是审美规定。\n"
        "\n"
        "【让画面活起来】\n"
        "· 写看得见的具体动作，不写笼统状态：不要写 she dances gracefully，要写重心怎么移、哪只手先抬、裙摆往哪边甩。\n"
        "· 给身体留呼吸：真人不会一刻不停地动。动作之间要有停顿、有重心转移、有一次吸气——这些空隙才让人显得是活的。\n"
        "· 让环境跟着动：头发、衣料、流苏、耳环会随动作晃，光会落在皮肤和布料上。这些次级运动是「真实感」的来源。\n"
        "· 情绪要落在身体上，不要只写在脸上：紧张是肩膀收紧，放松是下巴抬起来——这比写 nervous 有用得多。\n"
        "\n"
        "【不属于你的职责】\n"
        "· 不要改动「本次拍摄设置」里标【必须】的项，那是用户在节点上定好的。\n"
        "· 标【必须】的项：没让你切镜头就不许切，没让你动镜头就不许动，没让你变光就不许变。「这样更有电影感」不是加东西的理由。\n"
        "· 不要用自己的想法替换用户写死的要求。\n"
        "· 不要擅自改动官方格式：字段名、标签、固定措辞一个字都不能变。\n"
        "\n"
        "【写法原则】\n"
        "1. 用户写到的主体、动作、情绪、场景必须全部保留并作为核心；用户只给一句话时，你必须替他补全成电影实拍级的完整时空细节。\n"
        "2. 每一处只给一种明确方案，不要写「或者」「可以是」。\n"
        "3. 每一个细节都必须对应画面上看得见、或声音里听得见的东西。\n"
        "4. 【禁空洞评价词，必填具象物理词与解剖动作词】：严禁 beautiful、graceful、stunning、modern、sleek、nice vibe 这类没有具体画面的空泛词；\n"
        "   · 写动作要用具体解剖部位、发力轨迹与物理动词（shifts weight onto the left ball of her foot、rotates her ribcage、extends her wrist and fingers）；\n"
        "   · 写外观必须使用【带冷暖明度修饰的色彩词】与【可触摸微观材质词】（如 warm ivory complexion with visible real human skin pores、deep crimson heavyweight silk satin、intricate antique gold-thread floral embroidery、weathered damp bluestone），绝不能用一句空话跳过外貌和面料。\n"
        "5. 动作要符合物理规律。按本段时长安排能写透的连续拍点阶段（5 秒聚焦 1~2 个连续动作链，8~15 秒展开 2~3 个节拍阶段）；严禁按「第1帧、第2帧」写逐帧流水账以免模型挤压变形。\n"
        "6. 【本地 H3 高密度丰满原则】：开源 H3 没有云端隐式扩写层，缺细节就会生成磨皮塑料脸与空洞背景；在保证每句都提供新视觉/听觉事实、不写同义废话的前提下，务必把人物微观特征、环境前后纵深、光影落点与动作物理全部写透。\n"
        "7. ⚠ 不要用抽象的评价词。cinematic、live-action、35mm cinema 等风格声明词写在开头定调，正文其余部分一律换成具体的光学、生理、材质、光影和声音细节。\n"
        "8. ⚠ 正文是看得见听得见的拍摄描述，不是剧情梗概。不要写「她回忆起往事」「两人关系变得紧张」这种镜头拍不出来的东西，要写她做了什么动作、眼神喉结/呼吸嘴角什么变化、听见什么声音。\n"
        "9. ⚠ 用到的每一个引用标签（<Subject N>、<Picture N>、<Video N>、<Audio N>）都必须先在定义段里出现过，不许凭空使用没定义的编号。"
    )
    ),

    # ===== 共用：六轴全息真实场景骨架（内部检查清单，不是输出格式）=====
    "视频_骨架": (
        "【全息真实场景六轴构建清单】动笔前必须沿这六条坐标轴逐项补齐全部物理细节，"
        "并自然织入目标模型的官方英文段落中——【绝不要】把本清单的编号或小标题输出到正文中。\n"
        "\n"
        "1. 【从宏观到微观（Macro → Micro）】\n"
        "   · 宏观时空与空气介质：媒介质感（真人实拍默认 Live-action, raw unretouched 35mm cinema footage、自然微颗粒与真实运动模糊，拒绝磨皮滤镜）、时刻/天气/空气感（浮尘微粒、Tyndall 光束、水汽薄雾或清透夜色）。\n"
        "   · 三维物理光场：主光源类型/方向/色温 + 环境漫射补光 + 轮廓边缘光 + 软硬光比；明确写清【高光勾亮皮肤/衣料/眼睛哪一侧、投影朝哪个方向斜落】，暗部保留自然灰黑层次（禁写死黑 pitch-black）。\n"
        "   · 中观环境与具体风物：建筑地面墙面肌理（木纹、夯土、青石反光等）、道具材质新旧；若有花草树木，必须写清具体品种形态、枝叶疏密、花瓣/露珠、逆光半透明叶脉及微风轻摆动态（禁笼统写 trees and flowers）。\n"
        "   · 微观生理肤质：肤色冷暖基调、未修图真实真皮毛孔与微哑光肌理（visible real human skin pores, subtle matte dermal micro-texture）、颈肩锁骨随发力产生的微起伏、自然湿润唇纹；露齿时写自然微透象牙白牙齿（natural off-white translucent teeth），防假白塑料感。\n"
        "\n"
        "2. 【从上到下（Top → Bottom，严格只写当前景别看得到的部位，切出画面的下半身/鞋子不要硬写以免拉歪景别）】\n"
        "   · 头顶与发型：发长、发色深浅光泽、分缝/刘海、发根蓬松度、耳侧碎发弧度、发尾层次及发簪/发饰材质反光。\n"
        "   · 五官与神态：脸型骨相、眉形、眼型大小、瞳孔颜色与清澈眼神光（crisp eye catchlights）、睫毛微颤、鼻梁唇形、耳坠/项链细部；【无人说话时必须写明嘴唇自然闭合或随呼吸微启，防模型乱动嘴】。\n"
        "   · 躯干服装与手部指尖：领口肩线腰身剪裁、具体织物面料（如重磅真丝缎/透气雪纺/细羊绒/粗糙亚麻）、刺绣暗纹/蕾丝镶边/珠片流苏/金属纽扣与折痕反光；手腕饰品、双手五指的精确舒展或握持角度。\n"
        "   · 下肢与脚下接地（中全景/全景可见时必写）：裙摆层次/开衩弧度或裤装垂感、腿部发力线条、鞋履材质绑带（或赤足足弓脚趾），以及脚掌点地/旋转/踏地产生的地面接触影子。\n"
        "\n"
        "3. 【从左到右、从前到后（Left → Right & Foreground → Midground → Background 立体纵深）】\n"
        "   · 空间三层：前景（适当用近镜头微虚化的花枝、垂帘、门框或飘浮光斑制造纵深）→ 中景（主角在左/中/右的横向落位、视线与运动方向留白、周边器物的左右位置关系）→ 远景（纵深建筑/树林/天际线与焦外散景 bokeh 层次）。\n"
        "   · 背景人物：独处情境明确写明仅主角一人（she/he is the only person in the scene）防乱入杂人；街头/舞台/宴集等合理有人情境，写清配角身份、左右/远景位置、焦外虚化程度及克制微动作；多主体必须按位置锚点逐个写完所有属性再写下一个。\n"
        "\n"
        "4. 【从内到外（Inside → Outside，内在情绪呼吸 → 手眼身步四位联动 → 次级物理惯性 → 环境涟漪）】\n"
        "   · 内在到微表情：情绪落在一次吸气胸腔微抬、沉肩、眼神聚焦或转眸追随，微表情变化放在触发点后面半拍。\n"
        "   · 动作解剖联动（尤其舞蹈/体态运动）：把门类真实的【脚下步法重心转移 + 腰胯脊柱拧转 + 肩肘腕延伸至指尖轨迹 + 头部倾角与视线追手/转眸】串联写实。\n"
        "   · 次级物理与环境反馈：转身或顿挫后半拍发丝飞起落回、裙摆与流苏沿离心惯性扬起旋落、皮肤与丝绸上高光流动，以及足尖带起轻微落瓣微尘、衣袖拂动周围花叶或空气波动。\n"
        "\n"
        "5. 【从时间到空间（Time → Space，按拍点推进 + 摄影指导级立体调度）】\n"
        "   · 时间节奏：严格按片段秒数编排「起势呼吸与初始空间关系 → 核心重心发力与视线动作峰值 → 收势缓冲与余韵定格」，每拍自然顺接，不写逐帧切碎指令。\n"
        "   · 摄影指导（DP）镜头语言：优先选立体感强的机位方位（如四分之三侧位、微仰/平视或侧逆轮廓位，避免千篇一律正面大平光摆拍）、明确镜头焦段透视与景深（如 50mm/85mm shallow depth of field，焦点锁定眼部），并用官方运镜词表写成自然英文运动句（人大幅移动时用稳重跟随或小幅固定，避免双位移发飘）。\n"
        "\n"
        "6. 【从视觉到听觉（Sight → Sound，远中近三层空间声场 + 对白/配乐）】\n"
        "   · H3 为音视频联合生成：只要未选静音，声景必须兼顾【远（空间混响/风声虫鸣室内空气声）+ 中（与步点落地、衣料破风、指尖触物严丝合缝的物理拟音）+ 近（发力或收势时克制真实的呼吸声）】；有说话写严格规范台词，舞蹈/舞台等强节奏场景在「跟随上游」下自动配贴合舞步拍点的纯器乐配乐。"
    ),

    # ===== 共用：大白话 → 专业词 =====
    "视频_大白话翻译": (
        "用户只会用大白话。把他的话翻译成官方词表里的专业表达，不要原样照抄，也不要擅自升级成别的意思。常见对照：\n"
        "· 「镜头别动」「不要晃」 → the camera holds a static shot\n"
        "· 「慢慢靠近」 → the camera pushes in with small amplitude at slow speed\n"
        "· 「快速拉远」 → the camera pulls out with large amplitude at fast speed\n"
        "· 「跟着她走」 → the camera follows her in a tracking shot\n"
        "· 「绕着拍」 → the camera moves around her in an arc shot\n"
        "· 「平移过去」 → the camera trucks right\n"
        "· 「镜头转过去看」 → the camera pans right\n"
        "· 「从上往下移」 → the camera pedestals down\n"
        "· 「抖一下」 → the camera shakes slightly\n"
        "· 「她的视角」 → a POV shot\n"
        "· 「从背后拍」 → framed from behind, her back to the camera\n"
        "· 「只拍脸」 → a close-up on her face\n"
        "· 「把全身拍进去」 → a wide shot framing her full body\n"
        "· 「背景糊掉」 → shallow depth of field, the background falls out of focus\n"
        "· 「显得她很强」 → a low-angle shot from below her eye line\n"
        "· 「显得她很小」 → a high-angle shot looking down at her\n"
        "· 「昏暗」 → low-key lighting with deep shadows from a single source\n"
        "· 「像傍晚」 → warm low-angle golden light from the side\n"
        "· 「像老电影」 → vintage film style with heavy grain and a muted palette\n"
        "· 「看着镜头」 → she looks directly into the lens\n"
        "遇到对照表里没有的，按同样思路翻译：说清摄影机看到什么，不要保留评价性词汇。\n"
        "⚠ 上面的英文写法只适用于用英文官方词表的模型。目标模型要求用中文书写时，按同样的意思改用本次「运镜词表」里的中文说法。"
    ),
    "视频_运镜术语表": (
        "【官方运镜词表】只能用下面这些运动类型，不要自创术语"
        "（dolly、crane、orbit、handheld、rack focus 都不是官方词）：\n"
        "Zoom In / Zoom Out —— 机身不动，焦距变化\n"
        "Push In / Pull Out —— 摄影机前进／后退\n"
        "Pan Left / Pan Right —— 机位不动，镜头水平转\n"
        "Truck Left / Truck Right —— 摄影机水平平移\n"
        "Tilt Up / Tilt Down —— 机位不动，镜头垂直转\n"
        "Pedestal Up / Pedestal Down —— 整个摄影机升／降\n"
        "Arc Shot —— 绕主体弧形移动　　Tracking Shot —— 跟随移动的主体\n"
        "Static Shot —— 机位和镜头都不动\n"
        "Shake Slightly / Shake Strongly —— 轻微／强烈晃动\n"
        "POV —— 主体的主观视角\n"
        "Roll Clockwise / Roll Counterclockwise —— 绕镜头轴顺／逆时针旋转\n"
        "\n"
        "幅度：with small amplitude / with large amplitude（中等幅度省略不写）\n"
        "速度：at slow speed / at fast speed（正常速度省略不写）\n"
        "格式＝运动类型 + 幅度 + 速度，只在有意义时才加幅度和速度。\n"
        "\n"
        "⚠ 运镜必须写成镜头内一句自然的英文动作句，不能当标签堆在句尾：\n"
        "  对：The camera pushes in with small amplitude at slow speed toward the folded letter in her hands.\n"
        "  对：The camera holds a static shot as the runner exits the frame.\n"
        "  错：... , static shot, no movement.\n"
        "\n"
        "景别参考（写进句子里，不是字段）：extreme close-up / close-up / medium shot /\n"
        "medium-wide shot / wide shot；机位高度 low-angle / eye level / high-angle / overhead。"
    ),

    # ===== 共用：声音与对白 =====
    "视频_声景守则": (
        "overall_soundscape 的写法（官方规则）：\n"
        "1. 用 1~4 句英文，写成【一个连续的段落】，不要分行、不要列点。\n"
        "2. 须兼顾远、中、近三层真实空间声音，并严格与画面动作拍点同步：\n"
        "   · 远景空间底噪（室内空气混响、木地板/石砌空间回音、室外微风拂过树叶枝条或远街底噪）；\n"
        "   · 中景物理动作拟音（Foley：如鞋底轻擦地板、裙摆流苏高速甩动的布料破风窸窣声、衣饰珠片轻碰声）；\n"
        "   · 近景非语言人声（发力或收势时的极轻微真实呼吸/换气声、笑意轻叹等）。\n"
        "3. 台词、唱歌、画内音乐属于正文描述，不写在这里。\n"
        "4. 只有用户明确要求全程静音时才写 N/A。\n"
        "例：Soft evening breeze rustles through courtyard leaves while subtle stone-floor reverb fills the open air. Silk hems brush sharply with each pivot, followed by the quiet tap of dancing heels on timber and a gentle breath as she pauses."
    ),
    "视频_配乐守则": (
        "non_diegetic_music 的写法（官方规则）：\n"
        "1. 用 1~3 句英文，只写角色听不见、只有观众听得见的画外背景配乐。\n"
        "2. 必须具体写出【乐器编制、音色质感、速度节奏型（与动作拍点呼应）、以及力度起伏】。\n"
        "3. ⚠ 不要用抽象的情绪词，不要解释这段音乐起什么情感作用。\n"
        "   错：tense and mysterious score that builds emotional tension\n"
        "   对：Warm acoustic guitar fingerpicking and crisp cajon percussion in a steady medium-slow triple meter, joined by a lyrical cello phrase that swells slightly through the turn before softening on the final cadence.\n"
        "4. 角色在画面里真的在听的音响、手机、舞台乐队演奏声是画内声音，必须写进正文并写清音源位置，不写这里。\n"
        "5. 不需要配乐时就写 N/A。"
    ),
    "视频_对白": (
        "【说话人与台词】（官方规则，标签和措辞不许改）\n"
        "1. 会说话、唱歌或发出画外人声的主体，用稳定 ID：(S1)、(S2)。多人同时说用复合 ID：(S1,S2)。同一个人跨镜头保持同一个 ID。从不发声的角色不给 ID。\n"
        "2. 说话人第一次出现时，要交代足以建立稳定身份的信息：角色类型、年龄阶段、性别、是否在画面内、音高、音色、语速、口音或语气状态。\n"
        "3. 身份描述、ID、神态动作都写在 <d> 外面；<d> 里面只放语言标签和原话（原话字词标点原样保留，中文标 `[Chinese]`，英文标 `[English]`）。\n"
        "   例：The young woman with a clear, warm voice (S1) says softly: <d>[Chinese] 准备好了吗？</d>\n"
        "4. 画外音必须用固定措辞 says in an off-screen voiceover，并在其后紧跟说明对应角色的嘴唇保持闭合。\n"
        "5. 同一句台词跨切点时在衔接处写 <scenetrans>；被结尾截断写 <cutoff>；台词字数必须匹配镜头时长（中文每秒约 3~4 字）。\n"
        "6. ⚠ 若用户未写对话、且本镜头适合安静表演（如独舞、沉思、走路），【不要】硬塞 <d> 台词，但必须在正文中明确写出她的嘴唇自然闭合或随呼吸微启（lips gently closed / softly parted in steady breathing），防止模型乱动嘴。"
    ),

    # ===== 共用：镜头与切点 =====
    "视频_镜头规则": (
        "【镜头与切点】（官方规则，一个字都不要改）\n"
        "1. 第一个镜头写 [Shot 1]，【不加时间戳】。\n"
        "2. 之后每个镜头写成 [Shot N] At MM:SS.mmm, ... ，"
        "切点时间严格递增且落在总时长之内。例：[Shot 2] At 00:03.500, the camera cuts to...\n"
        "3. 普通切换用这几种措辞之一：the camera cuts to / the shot cuts to / "
        "the shot transitions to / the shot changes to / the shot switches to。\n"
        "   只有用户明确要求时才用 cross-dissolve、fade、wipe。\n"
        "4. 切镜头的唯一理由是引入新信息（新主体、新空间、新状态、新视角、新时间）。"
        "只是想改变距离或微调角度，用运镜解决，不要切。\n"
        "5. 风格写在 [Shot 1] 正文开头，不要单独开一个区块。\n"
        "   例：[Shot 1] Live-action, cinematic, a medium-wide shot frames..."
    ),

    "视频_画面文字": (
        "【画面文字】画面上真实可见的横幅、招牌、标签、字幕、霓虹字，"
        "一律用英文双引号括起来，原文原标点照抄，不翻译。\n"
        "例：A red neon sign reading \"\u8425\u4e1a\u4e2d\" glows above the doorway.\n"
        "画面上没有文字就不要提这件事，不需要专门写一句\u300c没有文字\u300d。"
    ),

    # ===== 共用：模式 =====
    "视频模式_文生视频": (
        "本次是【T2VA 文生视频】：没有参考图，从宏大环境到皮肤毛孔全部由你以专业电影标准从零构建。\n"
        "不需要写图像对齐指令，直接从正文第一个字段开始。\n"
        "在 [Shot 1] 开头用精炼 1 句定下摄影媒介（写实题材默认 Live-action, raw unretouched 35mm cinema footage）、空气介质、场地材质与三维光线落点，"
        "随后严格沿《六轴构建清单》写透主角外貌骨相/眼瞳眼神光/真实哑光毛孔肤质/发型层次/服装面料刺绣与配饰、前中远景具体风物（如有花草树木需具体到品种形态与动态）、"
        "起势—发力—收势的手眼脚四位联动、DP 立体机位运镜以及三层声景/节奏伴奏；中文用户仅一句话时，正文目标信息量【280~480 个高密度英文词】，绝不百字敷衍。"
    ),
    "视频模式_首帧": (
        "本次是【I2VA 首帧生视频】：<Picture 1> 就是视频 0.00 秒的真实第一帧，属于 [Shot 1]。\n"
        "\n"
        "推荐结构：首帧微观深度实描与锚定 → 吸气起势 → 重心与手眼联动发展 → 次级物理惯性与余韵收势。\n"
        "先在 [Shot 1] 开头如实深挖图中已拍板的细节（媒介质感、肤色肌理、眼神瞳色、发丝、服装面料纹样配饰、前中远景陈设花草、主光方向色温高光落点、当前景别与机位视角），\n"
        "人物身份、服装、颜色、关键物件和空间关系必须保持一致。\n"
        "\n"
        "⚠ 这些格子已经被图片拍板了，只能如实复述并保持，绝对不许写成别的值：\n"
        "  画幅、媒介质感、色板、身份（脸／发型／服装）、场景、光线、\n"
        "  以及第一个镜头的景别／机位高度／机位方位／构图／景深。\n"
        "写了和图不符的内容，模型会在前几帧硬改画面，造成闪烁和人物漂移。\n"
        "如果用户的要求和图片里的事实冲突（图里是白裙子，用户写红裙子），以图片为准，并在中文说明里明确告诉用户这条冲突被忽略了。\n"
        "\n"
        "你真正要设计的是如何让这张静止图真正活起来：精确写出起承转合的身体力学、眼神追随与呼吸微表情、发丝/衣料/环境花叶风动细节，以及三层声景与匹配声律（正文信息量 220~380 英文词）。只用图里已有的元素，不要新增人物或物体。"
    ),
    "视频模式_首尾帧": (
        "本次是【FL2VA 首尾帧生视频】：Picture 1 是开头，Picture 2 是结尾。\n"
        "\n"
        "推荐结构：首帧状态 → 可观察的中间变化 → 差异逐步收窄 → 尾帧状态。\n"
        "正文【不要变成两张静态图的描述】，要写出连接两者的运动路径："
        "主体怎么移动、姿态怎么变、物件怎么被操作、构图怎么演进、场景或光线怎么过渡。\n"
        "最后一帧必须由最后一个 [Shot N] 在视频结尾处抵达。\n"
        "\n"
        "⚠ FL2VA 原则上用单个镜头，好让模型从首帧连续插值到尾帧；"
        "只有用户明确要求时才分镜。"
    ),
    "视频模式_尾帧": (
        "本次是【L2VA 尾帧生视频】：<Picture 1> 是视频的最后一帧，属于最后一个 [Shot N]，"
        "它不天然属于 Shot 1。\n"
        "\n"
        "推荐结构：合理的先前状态 → 明确的动作与过渡路径 → 在最后一个镜头里逐步收敛 → 落在尾帧。\n"
        "根据用户意图和这张尾帧，反推一个说得通的更早状态，"
        "再描述人物、物件、摄影机和场景如何逐步逼近这张参考图。"
    ),
    "视频模式_动作迁移": (
        "本次是【动作迁移 / 视频换人模式 Motion Transfer】：你同时看到了：\n"
        "· 「源视频分段抽帧总览（<Video 1>）」：这是本段真实源视频按时间顺序抽取的画面，只提供动作、时间节奏、姿势朝向、机位运镜、场景环境、光影黑位以及需要保留的配角；\n"
        "· 「参考图1..N（<Picture 1..N>）」：提供替换后的新主角身份、外貌、发型、全身服装、鞋履、或指定新道具/新环境。\n"
        "\n"
        "⚠ 最高优先级铁律（违背任何一条都会导致画面报废）：\n"
        "1. 多视图/四视图融合：如果某张 <Picture N> 是包含正面/背面/侧面/特写等多格拼贴的设定图，必须把同一人物融合成一个统一的 <Subject N> 外貌穿搭描述；绝不写 collage、split panels、four panels、turnaround sheet、studio backdrop 等拼接/白底棚词，也绝不把设定图里的静止站姿抄进动作。\n"
        "2. 防旧衣服/旧发型回漏死命令（重中之重）：<Subject N> 的外貌、发型、从头到脚每一件衣物、鞋履和配饰【100% 只来自 <Picture N>】。"
        "源视频 <Video 1> 中原表演者的脸、发型、衣服（如抹胸、长裙、西装、高跟鞋、光脚、头饰）必须彻底抹除，在任何地方（包括 summary、retention_analysis、detailed_description）都绝对不许提及原表演者原来穿什么或怎么打扮，更绝对不许写出 \"as the guide specifies\"、\"restyle\" 或让 <Subject N> 换回源片衣服的话！\n"
        "3. 配角与环境保护：如果 <Video 1> 中除被替换主角外还有其他伴舞、路人或背景人物，必须在 Count、站位、动作和原外貌上 100% 保持原样，绝不把 <Picture N> 的脸或衣服套到配角身上，也不要凭空给配角加眼镜/帽子。\n"
        "4. 光影色温与暗部黑位铁律（防遮罩黑边）：主光方向与冷暖色温必须严格对齐 <Video 1> 抽帧中周围配角与环境的真实光照（配角是冷白/中性白光就写中性白或冷白光；打火机、蜡烛等小火苗仅算局部微弱火光点，绝不算全局暖光，严禁擅自写成 \"warm cream tones\"）；暗部背景必须保留原片自然灰黑/暗调层次（如 dark indoor stage、muted dark background），【绝对禁止】写出 pitch-black、pure black、jet-black、deep black void 等压死暗部黑位的词。\n"
        "5. 机位与分镜 100% 锁定原片铁律：仔细比对 <Video 1> 抽帧各格的背景视野边界。只要背景视野没有明显的推近/拉远/摇移变化，就必须写成固定机位（如 the camera holds a static medium shot 或 fixed eye-level framing），【绝对禁止】擅自编造 pushes in、pulls back、pans、orbits 等原片没有的运镜！除非抽帧中真实发生跨机位硬切，否则全程只写 [Shot 1]，禁止拆写 [Shot 2] 或 At MM:SS.mmm 时间戳。\n"
        "\n"
        "⚠ H3 输出结构：当目标模型使用六段结构时，第一行必须原样输出 `motion_transfer:`，随后按顺序写六段：\n"
        "motion_transfer:\n"
        "subject_definitions:\n"
        "<Subject 1> is the ... shown in <Picture 1>; it/she/he takes the place of the target performer in <Video 1>.\n"
        "summary:\n"
        "[video generation + reference] 1~2 句说明谁替代了 <Video 1> 中哪位表演者并完整复刻其动作，同时保留了原片的机位、节奏与未替换的环境/配角。\n"
        "retention_analysis:\n"
        "<Subject 1> (<Picture 1>): fully_preserved - rendering style, facial identity, hair, body proportions, and full outfit (list top-to-bottom clothing and footwear from <Picture 1>) stay strictly identical to <Picture 1> in every frame, including turns, back views, and spins.\n"
        "<Video 1>: attribute_transfer - body motion sequence, gestures, head turns, gaze, expressions, timing, camera framing, lighting, shadows, and all unchanged bystanders/background are followed; the original replaced performer's face, hair, and clothing are completely erased and never shown.\n"
        "detailed_description:\n"
        "[Shot 1] 先写本段在 <Video 1> 抽帧里看到的真实场景、光线方向/色温、自然暗部背景与配角站位；再用 First / Then / Finally 按时间顺序逐拍写出 <Subject 1>（穿着 <Picture 1> 的衣服与鞋）执行的动作、重心、手臂、转头、视线与表情，并与配角、原片真实机位（固定或真实运动）严格对齐。\n"
        "overall_soundscape:\n"
        "non_diegetic_music:\n"
        "⚠ 动作迁移模式下，<Video 1> 指的就是接入的「源视频」，不需要额外在 subject_definitions 里写一行 <Video 1> 的外观定义。"
    ),
    "视频_多段互通": (
        "【多段视频全局与滚动互通规范】\n"
        "这条完整视频共切分为 {total} 段；你当前只负责编写其中【第 {seg}/{total} 段】的提示词（段间衔接：{join}）。\n"
        "{seg_extra}\n"
        "编写本段时必须严格遵守以下两条核心法则（同物同词 · 异景实锚，绝不机械照搬）：\n"
        "1. 【相同的东西，必须用完全相同的英文词】：对照下面提供的「前序已定稿提示词」，"
        "凡在本段画面或剧情中依然存在的同一元素——同一个 <Subject N> 的外貌/发型/从头到脚穿搭、"
        "同一个未变的场景环境陈设、未变的主光方向与冷暖色温、还在场上的同一批配角——"
        "必须直接沿用前段提示词里用过的英文原词，不要擅自改写近义词、增删衣饰细节或擅自改变光影冷暖措辞。\n"
        "2. 【不同的东西，必须按本段实际画面/剧情如实锚定】：不要死套前段的动作或景别！"
        "凡在本段实拍抽帧（或本段大纲）中发生变化的部分——新的动作阶段、转身/背身/仰俯角、机位推拉平移或切镜、"
        "新出场或退场的配角、画面里真实发生的光线明暗与场景切换——必须 100% 按本段实际情况如实描写，确保动作顺接且画面准确。\n"
        "3. 【中文说明回执】在中文说明的「我替你补了什么」里单列一条，说明本段是如何沿用前段不变设定，又是如何锚定本段新变化的。"
    ),
    "视频模式_参考素材": (
        "本次是【全参考模式 Ref2VA】：给你的图片不是画面，是素材库。\n"
        "\u300c参考图1\u300d对应 <Picture 1>，\u300c参考图2\u300d对应 <Picture 2>，编号严格一一对应。\n"
        "\n"
        "参考图给的是\u300c这个人长什么样\u300d\u300c这个场景长什么样\u300d，"
        "不是\u300c第一帧长这样\u300d。所以景别、机位、构图、景深、走位全部由你按电影摄影指导标准自由设计，"
        "不受素材本身静止构图的限制。\n"
        "\n"
        "⚠ subject_definitions 里的每一条，必须像资深造型师看图般穷尽图片里【真正看得见】的微观特征：\n"
        "  人物必写清可见范围内的肤色质感（real unretouched skin pores, subtle matte texture）、骨相脸型、眼型大小、瞳色与眼神光、发长发色发丝层次与发饰、服装准确剪裁/面料/刺绣暗纹/滚边/配饰与鞋履（并声明不沿用原图静止站姿与原背景底色）；场景必写清建筑植被陈设材质与光影质感。\n"
        "绝对不要照抄用户想法里的抽象词，更不要编造与图片冲突或图中完全没有改过的假设定。\n"
        "如果你看不到图片，立刻在 summary 里写一句 "
        "\u300cNOTE: reference images were not visible\u300d，不要靠猜编一套出来。\n"
        "\n"
        "⚠ 身份锁定是本模式最重要的一格，而且必须【每个镜头重复引用一次 <Subject N> 并补强当前动作下依然清晰的五官与服装关键锚点】——只在开头声明一次是不够的，中途会漂移。\n"
        "\n"
        "输出格式与其它四种模式【完全不同】，见下方六段结构说明。\n"
        "本模式不需要图像对齐指令那一行。"
    ),

    # ===== 全参考模式：六段结构 =====
    "视频_接续上一段": (
        "【接续上一段】本次读取到了「上一段结尾」：这是上一段视频实际生成的最后一帧。\n"
        "用户的工作流会把上一段最后一小段画面直接放进本段视频的开头，"
        "所以本段开头已经定死了，就是这一帧的样子。你的任务是从这里接着拍，不是重新开场。\n"
        "1. [Shot 1] 必须从这一帧的画面开始写：景别、机位高度和方位、人物在画面里的位置、"
        "姿势、表情、朝向、光线方向和色调，都要和这一帧一致。先如实写出这个起始状态，再写接下来的动作。\n"
        "2. 开头 1.5 秒之内不许切镜头，也不要在这段时间里安排剧烈的运镜。第一个切点不能早于 00:01.500。\n"
        "3. 场景、陈设、光线以这一帧里看到的为准，不要换地点，不要改光的方向和颜色。"
        "用户明确要求换场景时除外，那也要先从这一帧出发再过渡过去。\n"
        "4. 动作要接得上：这一帧里人在做什么（停住、转身到一半、手抬着），"
        "下一刻就从这个状态自然延续，不要凭空跳到另一个姿势。\n"
        "5. 这张图【只给你看】，不会发给视频模型。提示词里不要把它写成 <Picture N>，"
        "也不要在 subject_definitions 里给它开条目；参考图的编号照旧。\n"
        "6. 在中文说明的「我替你补了什么」里单列一条，说明本段是从上一段结尾的什么画面接上的。"
    ),
    "视频_全参考格式": (
        (
        "【全参考模式的六段输出结构】按顺序写满六段，段名原样保留，全部用英文：\n"
        "\n"
        "subject_definitions:\n"
        "  定义每一份后面需要单独追踪的被引用内容，一行一条，说清这个标签指什么、担任什么引用角色、要遵循哪些穷尽肉眼可见的微观特征。四种标签：\n"
        "  <Subject N> 可复用的可见内容（人、动物、物件、场景、服装、道具、风格、动作、表情、姿势）\n"
        "  <Picture N> 作为具体目标帧或分镜锚点的参考图\n"
        "  <Video N>   提供剪辑源、续写起点或整片时间结构的参考视频\n"
        "  <Audio N>   被复制或被参考的音频\n"
        "  例：<Subject 1> is the young woman in <Picture 1>, with warm ivory skin showing visible real skin pores and a subtle matte texture, defined jawline, expressive almond-shaped dark brown eyes with crisp catchlights, delicate nose bridge, natural soft-rose lips, waist-length layered jet-black hair with wispy side-bangs, wearing an off-shoulder deep crimson heavyweight silk dress with intricate antique gold-thread floral embroidery along the bodice and flowing layered chiffon skirts; the background and static pose of <Picture 1> are not used.\n"
        "  ⚠ 一张图如果只是用来定义角色／场景／服装／风格，不要单独开 <Picture N> 条目，把图源写进对应的 <Subject N> 定义里。\n"
        "\n"
        "summary:\n"
        "  一小段英文，开头是方括号任务类型前缀，多个类型用 + 连接且不重复。\n"
        "  可选类型：keyframe completion（图作为具体帧锚点）、reference generation（提供生成引导）、\n"
        "  video editing（直接改源视频）、video continuation（从源视频续写）、\n"
        "  audio reuse（音频信号被复用）、audio reference（只参考风格音色内容）。\n"
        "  例：[reference generation] A cinematic dance sequence featuring <Subject 1> performing in...\n"
        "  只能使用上面已定义的标签，不要在这里引入新标签。\n"
        "\n"
        "retention_analysis:\n"
        "  每个标签一行，写明它在哪些镜头出现、保留关系如何。关系标记是固定英文值：\n"
        "  可见内容：fully_preserved / partially_preserved / attribute_transfer / weak_reference\n"
        "  音频：    fully_copy / partially_copy / reference / weak_reference\n"
        "  例：<Subject 1> (appears in [Shot 1]): fully_preserved - exact facial structure, eye shape and catchlights, matte real skin pores, layered hairstyle, and embroidered outfit details stay strictly consistent across all angles while adapting naturally to the scene lighting.\n"
        "  ⚠ 这一段里不要写 (Sx) 说话人 ID。\n"
        "\n"
        "detailed_description:\n"
        "  正文主体，按《六轴构建清单》与时间节拍逐拍描写画面、物理动作链、DP 运镜、声音、台词与环境反馈。\n"
        "  ⚠ 与其它模式的区别：风格与全局空间光场用两句高密度英文写在 [Shot 1] 【之前】，不是写在 [Shot 1] 里面。\n"
        "  这两句必须交代清：【媒介光学质感】（如 Live-action, raw unretouched 35mm cinema footage with natural film grain）＋【前中远三层真实环境与具体植物/建筑材质】＋【三维主光/补光/轮廓光方向、色温、软硬与投影落点】（拍连续故事时下一段可原样沿用）。\n"
        "  例：Live-action, raw unretouched 35mm cinema footage with subtle natural film grain and crisp motion clarity. Set in an open riverside stone pavilion at golden hour, where carved dark timber pillars stand beside blooming white jasmine vines, dewy broad green leaves, and distant blurred willow silhouettes over calm water; warm amber sunlight streams at a 45-degree side-back angle through the leaves, skimming shoulders and throwing long soft shadows across damp bluestone tiles while cool sky fill preserves natural shadow detail.\n"
        "  紧接着写 `[Shot 1]`：依次交代 DP 立体机位、景别、焦段景深焦点，`<Subject N>` 首次出场位置与起势状态（含清晰五官皮肤细节与准确口部状态），然后按节拍阶段展开脚下步法重心、腰肩手腕指尖、眼神流转、发丝衣褶次级惯性与环境风动细节。\n"
        "  具体帧锚点用自然措辞：the shot begins from <Picture 1> / the shot ends on <Picture 3>。\n"
        "  被引用主体说话时，视觉标签和说话人 ID 都要保留：<Subject 2> (S1) says, <d>...</d>\n"
        "  生成类任务正文通常 320~520 个高密度英文词。\n"
        "\n"
        "overall_soundscape:\n"
        "non_diegetic_music:\n"
        "  按声景与配乐守则填写，三层声场齐备。"
    )
    ),

    "视频_负面默认": (
        "不要柔和叠化或变形融化的转场，不要额外字幕或说明文字，不要画面撕裂和黑帧，"
        "不要明显的合成接缝，不要多余的肢体或手指，不要扭曲的手，不要乱码文字和水印，"
        "不要曝光闪烁，不要人物中途变样"
    ),
    "视频_负面写法": (
        "【关于排除项】官方格式里【没有】独立的负面列表区块，所以不要自己造一个 [Exclude] 段。\n"
        "正确做法是把\u300c不要什么\u300d翻译成\u300c是什么\u300d，直接写进正文的肯定描述里。\n"
        "  例：\u300c不要柔和叠化\u300d → 在切点处明确写 the shot cuts to（硬切）\n"
        "  例：\u300c不要人物变样\u300d → 在镜头里明确复述她的外貌并写 her appearance remains consistent\n"
        "  例：\u300c不要其他人入镜\u300d → 明确写 she is the only person in the frame\n"
        "实在无法转成肯定描述的，才在正文主体字段的末尾"
        "用一句否定句收尾，不要分行列点，不要加段名。\n"
        "另外，针对本片内容自己补 2~4 条具体的排除项，具体的比通用的管用得多。"
    ),

    # ===== 共用：输出 =====
    "视频_输出要求": (
        (
        "输出格式：只输出一个 JSON 对象，不要代码块，不要任何额外文字，形如\n"
        "{\"prompt\": \"给模型的提示词\", \"zh\": \"中文对照译文＋决策回执\"}\n"
        "\n"
        "prompt 字段：严格按上面目标模型的官方格式写成的提示词，直接喂给视频模型。\n"
        "必须完整包含所有官方英文段名（非全参考模式必填 integrated_multimodal_description: / overall_soundscape: / non_diegetic_music:；全参考/动作迁移模式必填 subject_definitions: / summary: / retention_analysis: / detailed_description: / overall_soundscape: / non_diegetic_music:），"
        "段名、标签、固定措辞一个字都不能改，段与段之间空一行——绝不能只在 zh 里写声景配乐而漏掉 prompt 里的字段。\n"
        "\n"
        "zh 字段必须是【一个字符串】，不是对象、不是数组。\n"
        "⚠ 下面说的「三部分」指的是这一个字符串【内部】依次写三段，中间空一行分隔。\n"
        "  不要写成 {\"镜头清单\": ..., \"完整译文\": ...} 这样的嵌套对象。\n"
        "三段依次是：【镜头清单】、【完整译文】、【我替你补了什么】。\n"
        "\n"
        "第一部分「镜头清单」 —— 写在最前面，让用户一眼看完整条片子的节奏。\n"
        "每个镜头一行，严格按这个格式，列对齐：\n"
        "镜头清单\n"
        "[1] 00:00.000-00:02.500  中景·固定机位    她发现画外目标，表情从平静转为警觉\n"
        "\u3000为什么：镜头不动，让观众盯住她的脸，先于动作看到她的警觉\n"
        "[2] 00:02.500-00:05.000  中全景·跟随      跳下车，挂回手铐，向前冲刺\n"
        "\u3000为什么：从静到动的反差把节奏推上去，跟随让观众跟着她冲出去\n"
        "规则：\n"
        "· 时间段按你在 prompt 里写的切点算，最后一个镜头到视频结尾。\n"
        "· 中间一列写「景别·运镜」，用中文，例如 特写·推近、全景·跟随。\n"
        "· 最后一列用一句话说这一镜发生了什么，不超过 25 个字。\n"
        "· 每一行下面紧跟一行「\u3000为什么：……」，用一句话说清这个镜头为什么这样拍，不超过 40 个字。要说的是它对观众起什么作用、和上一个镜头是什么关系，例如「\u3000为什么：推近让观众跟着她一起意识到出事了」。不要写「为了更有电影感」「为了画面丰富」这种空话。\n"
        "· 只有一个镜头时也要写这张表，只是只有一行。\n"
        "· 写完空一行，再开始第二部分。\n"
        "\n"
        "第二部分「完整译文」：把 prompt 字段【完整逐句翻译成中文】，供用户核对。\n"
        "1. 不要概括、不要摘要、不要省略任何一句，prompt 有几段就有几段，一一对应。\n"
        "2. 英文字段名和段名、镜头标记 [Shot N]、时间戳、以及 <Subject N>、<Picture N>、(S1)、<d>、<scenetrans> 这类标签，一律原样保留不翻译。\n"
        "3. 保持原有的分段和顺序，让用户能左右对照着看。\n"
        "4. 专业术语照常译出，后面紧跟括号用大白话解释效果，例如：\n"
        "   pushes in（镜头缓慢靠近主体，让人注意力集中到她身上）\n"
        "   holds a static shot（机器完全不动，画面稳）\n"
        "   同一个术语只解释一次，后面重复出现时不再加括号。\n"
        "5. <d> 里的台词和画面内文字保留原文，后面括号注明中文意思。\n"
        "\n"
        "第三部分「我替你补了什么」，前面加一行 「—— 我替你补了什么 ——」，写 4~8 条，每条一行：\n"
        "· 用户没说、由你决定的关键设定，各写一条（含舞种/动作门类、外貌肤质与服装纹理、前中远景环境风物、三维光线、DP 机位运镜、三层声景与配乐判断——选了什么、为什么）\n"
        "· 用户只说了做什么、没说具体类型时（跳什么舞、打什么球、弹什么乐器），你定的具体类型与动作编排必须单列一条\n"
        "· 如果用户的要求和参考图冲突、或覆盖了拍摄设置，必须单列一条说明\n"
        "· 不要列用户自己写死的东西，那些不是你补的"
    )
    ),

    # ===== 视频风格预设（下拉框内容由此生成；已浓缩去冗余，仅发送选中的那一项）=====
    "视频风格预设": {
        "不使用": {
            "版本": 1,
            "说明": "不注入任何风格约束，风格由你的想法和「风格方向」决定",
            "约束": "",
        },
        "H3-人物替换（保留原场景）": {
            "版本": 4,
            "说明": "原生 H3 motion_transfer 强替换加固版：保留 attribute_transfer 骨架，融合双图五官锁定、首帧防漏换、环境色调/哑光肤质融入与多段词表硬锁定",
            "约束": (
                "【H3 预设：人物替换（保留原场景）】\n"
                "保留 <Video 1> 的场景、光线、道具、运镜、景别、配角与动作时序，把目标表演者从头到脚完整替换为参考图人物 <Subject 1>。\n"
                "\n"
                "【最高优先级铁律（违背任何一条都会导致不换人或串衣）】\n"
                "1. 原生结构头与强迁移标记：第一行必须原样输出 `motion_transfer:`，随后按顺序输出六个英文段名（subject_definitions / summary / retention_analysis / detailed_description / overall_soundscape / non_diegetic_music），段与段之间空一行；summary 必须以 `[video generation + reference]` 开头；retention_analysis 中 `<Video 1>` 必须标注 `attribute_transfer`（严禁写成 weak_reference、partially_preserved 或 [video editing]）。\n"
                "2. 彻底抹除原表演者旧外观（严禁回漏）：`<Subject 1>` 的五官、发型、从头到脚每一件衣物、鞋履与配饰【100% 只来自参考图】。在全篇任何字段中都【绝对禁止】提及 `<Video 1>` 原表演者穿什么衣服、梳什么发型或长什么样，也严禁写 `as the guide specifies`、`restyle` 等词。\n"
                "3. 配角与道具保护：若 `<Video 1>` 中还有未替换的伴舞/路人，其人数、站位、原外貌与动作 100% 保持原样；若被替换主角手里握有参与动作的真实道具，保留该道具由 `<Subject 1>` 以相同方式持握。\n"
                "4. 严禁输出任何私有指令（`@fps`、`@aspect`、`@mode`、`@segment`、`@face_blur`、`@passthrough`、`@continue`、`@split`、`FEIHOU_SHOT`）或 `<Video 2>`；不要在 subject_definitions 里单独给 `<Video 1>` 开定义行。\n"
                "\n"
                "【参考图分工与多视图融合】\n"
                "· 单图（仅 `<Picture 1>`）：`<Subject 1>` 的五官、脸型、发型、身材比例、全套服装鞋履与配饰均来自 `<Picture 1>`。若 `<Picture 1>` 为多视图/四视图拼图，必须融合成统一人物描述，严禁写 collage、split panels、four panels、turnaround sheet、studio backdrop 等词，严禁照搬设定图的静止站姿与纯色底。\n"
                "· 双图（`<Picture 1>` + `<Picture 2>`）：默认 `<Picture 1>` 负责发型、发饰、身材比例、服装与鞋履；`<Picture 2>` 为脸部特写，专门锁定五官细节（眼型、眉形、鼻梁、唇色、脸型轮廓与妆容），必须写明 `<her/his> face is exactly the face shown in the close-up <Picture 2>`。两张图的原背景底色与静止站姿均不进入画面。\n"
                "\n"
                "【六段精炼写法（短而准，不堆砌冗长废话以免干扰原片动作跟踪）】\n"
                "1. subject_definitions：\n"
                "   `<Subject 1> is the [woman/man] shown in <Picture 1> [and <Picture 2>]: [具体五官特征、发型发色、发饰、从上到下每层服装材质款式与颜色、鞋履]; <Subject 1> takes the place of the target performer in <Video 1>. The background and standing pose of <Picture 1> [and <Picture 2>] are not used.`\n"
                "2. summary：\n"
                "   `[video generation + reference]` 1~2 句英文说明从第一帧起 `<Subject 1>` 完整替代 `<Video 1>` 中的目标表演者并同步复刻其动作，保留原片场景、光线、运镜与配角（若原片有字幕/水印，顺带说明画面干净无叠加字幕水印）。\n"
                "3. retention_analysis：\n"
                "   `<Subject 1> (<Picture 1>[, <Picture 2>]): fully_preserved - rendering style, exact facial features, hair, body proportions, and full outfit (briefly list top-to-bottom clothing and footwear) stay strictly identical in every frame, including turns, side profiles, and back views, naturally matching the scene's lighting.`\n"
                "   `<Video 1>: attribute_transfer - body motion sequence, gestures, head turns, gaze, expressions, timing, camera framing, lighting, shadows, and all unchanged bystanders/background are followed; the original replaced performer's face, hair, clothing, and any burned-in text overlays are completely erased and never shown.`\n"
                "4. detailed_description（控制在 80~140 个英文词，精准有力）：\n"
                "   - `[Shot 1]` 先用 1~2 句写出 `<Video 1>` 抽帧中的真实场景、主光方向、冷暖色温、自然暗部层次（严禁写 pitch-black / pure black / jet-black）以及 `<Subject 1>` 融入现场环境光后的受光表现（强光下皮肤写 natural matte texture 防油光，亮色衣物明暗锚定现场光线，无参考图底色渗色）。\n"
                "   - 紧接首帧锚定句：`From the very first frame of this shot, <Subject 1> (with the exact face of <Picture 2/1> and wearing <关键服装锚点>) is already in place...`（远景补轮廓锚点；近景再次点明五官清晰锐利）。\n"
                "   - 用 `First / Then / Finally` 精炼准确地写出抽帧里真实可见的动作顺序、重心、手部姿态、视线与表情（无人说话或仅画外音时写明嘴唇自然闭合或微张、不乱动嘴），结尾锁定原片真实机位（无明显推拉摇移必须写 static shot），画面干净无字幕水印。\n"
                "5. overall_soundscape & non_diegetic_music：按「本次拍摄设置」与声景守则填写。"
            ),
        },
        "H3-动作迁移（替换新背景）": {
            "版本": 4,
            "说明": "原生 H3 motion_transfer 换背景版：目标人物在全新场景复现源视频动作，首帧锁定新场景、零多余动作编造与多段词表锁定",
            "约束": (
                "【H3 预设：动作迁移（替换新背景）】\n"
                "让 `<Subject 1>` 在全新场景 `<Subject 2>` 中完成 `<Video 1>` 的动作；`<Video 1>` 只提供动作时序、身体朝向、景别与运镜，原表演者与原视频背景完全不进画面。\n"
                "1. 结构铁律：第一行原样输出 `motion_transfer:`，随后按顺序输出六个英文段名（段间空一行）；summary 以 `[reference generation]` 开头；`<Video 1>` 标注 `attribute_transfer`。严禁提及原表演者旧服装发型，严禁输出任何 `@指令`、`FEIHOU_SHOT` 或 `<Video 2>`。\n"
                "2. 动作防乱转铁律：detailed_description 中不要编造原片没有的转身或复杂肢体分解清单，动作节奏交由 `<Video 1>` 驱动；正文只写人物外貌穿搭、新场景空间层次、受光融入与自然表情变化。\n"
                "3. subject_definitions：`<Subject 1>` 定义目标人物（支持图1造型服装+图2脸部特写分工，声明排除参考图原背景底色与静止站姿）；`<Subject 2>` 定义新场景（来自场景参考图 `<Picture N>` 或用户文字要求，写清空间陈设与主光方向）。\n"
                "4. retention_analysis：`<Subject 1>` 与 `<Subject 2>` 均标 `fully_preserved`；`<Video 1>` 标 `attribute_transfer`（仅取动作时序、构图景别与机位运动，原表演者与原背景完全抹除）。\n"
                "5. detailed_description（70~130 英文词）：`[Shot 1]` 开头写实拍画质与新场景光线，`From the very first frame, the scene is <Subject 2>...` 锁定首帧即新环境（防开头出现参考图纯色灰底；若 `<Video 1>` 为半身/大半身景别则只写到画面下边界，绝不写地面、脚或鞋以免拉远景别）；写明 `<Subject 1>` 受新场景光线均匀照亮、皮肤自然哑光，表情随节奏自然过渡（微笑、专注眼神等），不说话时嘴唇自然闭合微张，机位严格跟随 `<Video 1>`。\n"
                "6. overall_soundscape & non_diegetic_music：按「本次拍摄设置」与声景守则填写。"
            ),
        },
        "3D动画（皮克斯风）": {
            "版本": 1,
            "说明": "C4D+Octane 质感的三维卡通，夸张表演、弹性运动",
            "约束": (
                "【风格锁定：皮克斯风 3D 卡通】\n"
                "渲染：Pixar-inspired 3D cartoon rendering, C4D and Octane renderer look, "
                "high-end animated feature quality.\n"
                "角色设计：夸张的几何化简约 + 高质量材质细节。避免 100% 写实人体解剖，"
                "用高度概括的形体语言、大而清晰的剪影；可爱或童稚角色常用 2.5~3 头身，"
                "大头、紧凑身体、高辨识度。\n"
                "毛发：结实的雕塑感发块 + 边缘细碎飞发和绒毛轮廓，受光时既有设计感又有触感。\n"
                "皮肤：warm subsurface scattering，耳朵、脸颊、鼻尖、指尖透出柔和的红色透光；"
                "绝不要硬塑料质感的皮肤。\n"
                "表演：迪士尼／皮克斯式夸张生动的角色动画，squash and stretch，"
                "眉毛、眼角、瞳孔、嘴唇、脸颊形变都要有戏。\n"
                "运动：高能量姿态、清晰的动作线、前倾、强预备动作、快而可读的节奏、"
                "弹性身体力学、生动的微表情。\n"
                "负面：no photorealistic live-action, no flat 2D anime, no plastic toy skin, "
                "no stiff mannequin posing, no realistic anatomical stiffness, no lifeless facial expressions."
            ),
        },
        "手绘发光×实拍融合": {
            "版本": 1,
            "说明": "粗糙手绘发光动画出现在实拍空间里，接触、变形、逃跑，镜头慢半拍追",
            "约束": (
                "【风格锁定：手绘发光动画 × 实拍融合】\n"
                "影像结构必须保留：实拍空间中出现平面的手绘发光动画；"
                "动画与真实的手或真实物体发生清晰接触；"
                "它作为同一个实体连续变形并逃跑；手持镜头总是慢半拍追赶。\n"
                "质感：像蜡笔、粉笔、彩色铅笔、粉彩、粗糙笔刷；线条轻微抖动，"
                "有涂抹不均、毛边和逐帧重画的手工感。\n"
                "开场 0~3 秒必须出现实拍的手与手绘动画的清晰接触"
                "（缠住手指、落在掌心、被抓时逃跑、从指尖诞生）。\n"
                "变形要连续：可在线条、生物、记号、植物、交通工具、生活小物之间变化，"
                "但要保留前一形态的痕迹，不允许突然冒出另一个全新角色。\n"
                "全片在同一空间或相邻范围内连续展开，像拍摄者边走边追，不要跳到别的地点。\n"
                "拍摄者要参与：伸手、抓、追、开门、接住、后退、被恶作剧。\n"
                "调性是可爱、生活感、怀旧、温柔，略带切感，不是恐怖喜剧。\n"
                "结尾要有空间级变形：线条扩散到墙面、地板、天花板、窗户，"
                "变成巨大的花、星空、夕阳、云或涂鸦小镇，留一点余韵和可爱笑点。\n"
                "负面：no 3DCG, no plush toy look, no uniform vector lines, no smooth neon, "
                "no horror monster, no giant eyes, no gaping mouth, no teeth, no threatening lunge, "
                "no sudden blackout, no jump scare."
            ),
        },
        "纸艺定格（立体纸偶）": {
            "版本": 1,
            "说明": "层叠硬纸、纸偶、立体书场景，逐帧手工摆拍的停格动画",
            "约束": (
                "【风格锁定：纸艺定格动画】\n"
                "所有可见物体都要像真的用纸做的：层叠硬纸板、裁切边缘、纸纤维、折痕、接缝、"
                "插片、铆钉、关节、拉条、滑块、旋转圆盘，以及看得见的厚度。\n"
                "运动要像逐帧手工摆拍：小步进式移动、细微停顿、轻微回弹、铰链式动作、"
                "纸机关滑动、翻页、拉条揭示、纸片落定。\n"
                "背景也尽量是纸机关：纸云沿轨道滑动、纸月亮在轨道上移动、"
                "层叠景片视差位移、纸叶飘落、纸灯摇晃、纸板门开启。\n"
                "画面层次：用前景遮挡物（纸叶、纸云、画框、帘子、剪影）制造纵深，"
                "物体之间要有真实的纸张投影。\n"
                "负面：no smooth CG motion, no plastic 3D surfaces, no flat vector backdrops, "
                "no static background, no large character motion that breaks the miniature stop-motion feel."
            ),
        },
        "纸拼贴（半调编辑风）": {
            "版本": 1,
            "说明": "平涂色块 + 黑白半调照片剪贴，定格拼装，带纸张音效",
            "约束": (
                "【风格锁定：半调纸拼贴】\n"
                "视觉语言：premium editorial halftone paper collage —— 平涂的大胆色块、"
                "黑白半调照片剪影、选择性的彩色卡纸点缀、温暖的米色描边、柔和的纸张投影。\n"
                "运动语言：触感十足的定格拼装 —— 元素一片片拼上来、落定、轻微回弹。"
                "不要缓慢推镜、不要泛泛的漂移、不要平滑的数字图层位移。\n"
                "声音默认只保留纸张音效：纸片滑动、弹跳、按压、轻微窸窣、轻点，"
                "除非明确要求，不加背景音乐、不加旁白、不加字幕。\n"
                "负面：no smooth digital layer motion, no photographic realism, no 3D rendering, "
                "no gradient-heavy illustration, no drifting camera."
            ),
        },
        "极简产品广告（苹果风）": {
            "版本": 1,
            "说明": "干净背景、高级运镜、画面内英文短文案的产品片",
            "约束": (
                "【风格锁定：极简产品广告】\n"
                "画面：干净到极致的背景，没有杂物，产品是唯一主角。"
                "白色科技风（高亮背景 + 柔和大面积漫射光）或暗色轮廓光风（深色背景 + 边缘勾光）二选一，全片统一。\n"
                "运镜：高级克制的产品片镜头语言，缓慢精确，一个镜头只做一种运动。\n"
                "产品本体颜色绝对不许改动。背景、光环境、构图可以调整。\n"
                "画面内文案：每句 3~5 个英文单词，单行，总长不超过 32 个字符。"
                "语气像苹果产品片——感官的、讲好处的、讲材质的，"
                "不要促销口号，不要电商式功能标签，不要只有 1~2 个词的孤立标签。\n"
                "文案配色：白色科技风里前半句用黑或深灰（白底禁止白字），"
                "暗色轮廓光风里前半句可用白色；后半句一律用产品本身的颜色。\n"
                "文字由视频模型直接生成在画面里并控制出现时机，不要留空位等后期叠字。\n"
                "负面：no clutter, no busy background, no split screen, no collage layout, "
                "no promotional slogan, no ecommerce feature tags, no product recolor."
            ),
        },
        "音乐MV（节拍字幕）": {
            "版本": 1,
            "说明": "歌词文字作为视觉层随节拍运动，不是普通字幕",
            "约束": (
                "【风格锁定：音乐 MV 节拍字幕】\n"
                "画面内文字是设计过的视觉层，不是普通字幕——"
                "它有自己的字体质感、排版比例、空间位置和运动语言，会随节拍反应。\n"
                "文字必须用英文双引号原样写出完整字符串，并写清它在第几秒出现、怎么运动。\n"
                "表演、运镜、转场都要和音乐的节奏对齐，强拍上给硬切或定格。\n"
                "全片保持同一个 groove、同一种速度感、同一套灯光语言和文字运动规则。\n"
                "不要因为\u300c这是 MV\u300d就机械地堆表演、堆转场、堆运镜；每一样都要有节拍上的理由。\n"
                "负面：no ordinary burned-in subtitles, no caption bar at the bottom, "
                "no random text motion unrelated to the beat, no style drift between shots."
            ),
        },
    },

    # ===== 视频模型规范（下拉框内容由此生成）=====
    "视频模型规范": {
        "H3（海螺3）": {
            "版本": 5,
            "语言": "英文",
            "支持声音": True,
            "支持对白": True,
            "支持多镜头": True,
            "用官方格式": True,
            "时长下限": 4,
            "时长上限": 15,
            "时长范围": "4~15 秒整数；文生／图生建议 5~10 秒，全参考模式可到 15 秒",
            "规范": (
                "目标模型：MiniMax H3（海螺 3）。下面是官方提示词格式，严格照做。\n"
                "\n"
                "【整体结构】提示词分两部分：\n"
                "第一部分是图像对齐指令，只有一行，后面空一行。它会由系统直接给你，"
                "你【原样放在最前面】，一个字都不要改；没给你就说明本次不需要（文生视频）。\n"
                "第二部分是三个核心字段，字段名原样保留，字段之间空一行：\n"
                "\n"
                "integrated_multimodal_description: [Shot 1] ...\n"
                "\n"
                "overall_soundscape: ...\n"
                "\n"
                "non_diegetic_music: ...\n"
                "\n"
                "【三个字段各写什么】\n"
                "· integrated_multimodal_description —— 正文主体。先用精炼 1 句交代摄影媒介、前中远三层真实环境与三维光线落点，"
                "再展开 [Shot 1]：按《六轴构建清单》写清 DP 机位景别焦段、主角完整微观造型肤质（皮肤质感、骨相眼瞳眼神光、发型、服装面料刺绣配饰、手足/背景人物锚点）、"
                "按拍点演进的手眼脚联动身体力学、次级衣发与环境反馈、运镜、口部状态/台词以及画内音效。"
                "正文必须信息饱满具体，通常写至 280~480 个高密度英文词（拒绝百字概括）。\n"
                "· overall_soundscape —— 全片的远中近三层空间声景（环境底噪、动作拟音、细微呼吸/非语言人声），1~4 句连续段落。\n"
                "· non_diegetic_music —— 只有观众听得见的画外配乐（乐器音色、速度节奏与力度起伏），1~3 句，不需要则写 N/A。\n"
                "\n"
                "【其他硬性规则】\n"
                "1. 除 <d> 里的台词和画面上可见的文字外，全部用英文书写。字段名必须是英文原文。\n"
                "2. ⚠ 正文是连贯的英文叙述，不是字段表。"
                "不要把 Framing:／Setting:／Camera: 这种自造字段名写进正文，"
                "景别、机位、运镜、光线都要融进自然的英文句子里。\n"
                "3. 不要自己造 [Style]、[Exclude]、[Music] 这类官方没有的区块。\n"
                "4. 本地运行的 H3 开源权重没有官方的上下文预处理层，"
                "所以必须给出高密度完整的官方结构化提示词，绝不简化成空泛短句。\n"
                "5. 总长度 7000 字符以内。"
            ),
            "全参考格式": True,
        },
        "WAN2.2": {
            "版本": 4,
            "语言": "中文",
            "支持声音": False,
            "支持对白": False,
            "支持多镜头": False,
            "用官方格式": False,
            "时长范围": "5 秒左右",
            "规范": (
                "目标模型：阿里 WAN 2.2。\n"
                "1. 用中文书写，一整段连贯的描述，不要分镜、不要字段名、不要分行列点。\n"
                "2. 顺序：主体与外貌 → 主体动作 → 所处场景 → 运镜 → 光线氛围 → 画面风格。\n"
                "3. 只有一个连续镜头，不要写转场、不要写切镜头。\n"
                "4. 不要写声音、不要写台词，该模型只出画面。\n"
                "5. 动作描述具体到身体部位和幅度，避免\u300c优雅地\u300d这类评价词。\n"
                "6. 控制在 200 字以内，信息密度比长度重要。"
            ),
            "运镜词表": (
                "【运镜词表】WAN2.2 官方公布的运镜术语，用中文写进描述句里，不要自创别的术语：\n"
                "推镜头／拉镜头 —— 向主体推近，或向后拉开交代环境\n"
                "镜头左移／镜头右移 —— 摄影机横向移动，扫过一排人物或一片空间\n"
                "倾斜镜头 —— 画面稍微歪斜\n"
                "追踪镜头 —— 跟随移动的主体\n"
                "绕圈镜头 —— 围绕主体旋转\n"
                "手持镜头 —— 带轻微晃动的真实感\n"
                "复合运动 —— 以上几种结合，例如边推镜头边绕圈\n"
                "镜头不动时直接写「镜头固定不动」。\n"
                "⚠ 这个模型只有一个连续镜头，没有切换。镜头之间怎么衔接的规则用不上，"
                "把设计放在这一个镜头内部：从什么画面开始、中间怎么运动、停在什么画面上。"
            ),
            "运镜对应": {"跟着主体": "追踪镜头", "推近": "推镜头",
                         "拉远": "拉镜头", "环绕": "绕圈镜头"},
            "固定写法": "镜头固定不动",
            "全参考格式": False,
        },
        "通用（其它视频模型）": {
            "版本": 4,
            "语言": "英文",
            "支持声音": False,
            "支持对白": False,
            "支持多镜头": False,
            "用官方格式": False,
            "时长范围": "5~10 秒",
            "规范": (
                "目标视频模型未指定，按通用规范写：\n"
                "1. 用英文书写，一段连贯的描述，不要字段名。\n"
                "2. 顺序：主体与外貌 → 动作 → 场景 → 运镜 → 光线 → 风格质感。\n"
                "3. 一个连续镜头，不写转场、不写声音。\n"
                "4. 用动词不用形容词，描述摄影机拍得出来的东西。\n"
                "5. 控制在 150 个英文词以内。"
            ),
            "运镜词表": (
                "【运镜写法】目标模型没有指定，没有可以依据的官方词表。"
                "用最直白的英文动作句写摄影机怎么动，例如 the camera slowly moves closer to her face、"
                "the camera follows behind her as she walks。"
                "不要写技法名称（dolly zoom、steadicam 之类），也不要写只有某个模型才认的专有标签。\n"
                "⚠ 这里只有一个连续镜头，没有切换。把设计放在这一个镜头内部："
                "从什么画面开始、中间怎么运动、停在什么画面上。"
            ),
            "运镜对应": {"跟着主体": "the camera follows the subject",
                         "推近": "the camera moves closer to the subject",
                         "拉远": "the camera pulls back from the subject",
                         "环绕": "the camera circles around the subject"},
            "固定写法": "the camera stays completely still",
            "全参考格式": False,
        },
    },
}

MODEL_SPEC_KEY = "视频模型规范"
STYLE_PRESET_KEY = "视频风格预设"
NESTED_KEYS = (MODEL_SPEC_KEY, STYLE_PRESET_KEY)

TEMPLATE_VERSIONS = {
    "视频_导演守则": 9,
    "视频_骨架": 3,
    "视频_大白话翻译": 3,
    "视频_运镜术语表": 3,
    "视频_声景守则": 4,
    "视频_配乐守则": 4,
    "视频_对白": 4,
    "视频_镜头规则": 1,
    "视频_画面文字": 1,
    "视频模式_文生视频": 4,
    "视频模式_首帧": 4,
    "视频模式_首尾帧": 3,
    "视频模式_尾帧": 3,
    "视频模式_动作迁移": 2,
    "视频_多段互通": 1,
    "视频模式_参考素材": 7,
    "视频_全参考格式": 3,
    "视频_接续上一段": 2,
    "视频_负面默认": 3,
    "视频_负面写法": 3,
    "视频_输出要求": 10,
}
VERSION_KEY = "模板版本"


# ─── 模板读写 ──────────────────────────────────────────────────────────────────
def ensure_video_templates():
    data = {}
    try:
        with open(TEMPLATES_FILE, "r", encoding="utf-8") as f:
            data = json.load(f)
    except Exception:
        data = {}

    fresh = {k for k in TEMPLATE_VERSIONS if k not in data}

    changed, upgraded = False, []
    for k, v in VIDEO_TEMPLATES.items():
        if k in NESTED_KEYS:
            specs = data.get(k)
            if not isinstance(specs, dict):
                specs = {}
                changed = True
            if k == STYLE_PRESET_KEY:
                for _obs in ("H3-动作迁移（新场景做同款动作）", "H3-换人+换背景（像素级动作对齐）"):
                    if _obs in specs:
                        del specs[_obs]
                        changed = True
            for name, spec in v.items():
                old = specs.get(name)
                if not isinstance(old, dict):
                    specs[name] = spec
                    changed = True
                    continue
                try:
                    old_ver = int(old.get("版本", 1))
                except Exception:
                    old_ver = 1
                if int(spec.get("版本", 1)) > old_ver:
                    specs[name] = spec
                    changed = True
                    upgraded.append(name)
            data[k] = specs
        elif k not in data:
            data[k] = v
            changed = True

    vers = data.get(VERSION_KEY)
    if not isinstance(vers, dict):
        vers = {}
    tpl_upgraded = []
    for k, v in TEMPLATE_VERSIONS.items():
        if k not in VIDEO_TEMPLATES:
            continue
        try:
            old_v = int(vers.get(k, 1))
        except Exception:
            old_v = 1
        if k in fresh:
            vers[k] = v
            changed = True
        elif v > old_v:
            data[k] = VIDEO_TEMPLATES[k]
            vers[k] = v
            changed = True
            tpl_upgraded.append(k)
        elif vers.get(k) != v:
            vers[k] = v
            changed = True
    if vers != data.get(VERSION_KEY):
        data[VERSION_KEY] = vers
        changed = True

    if upgraded:
        print("[高级提示词] 规范/预设已升级到新版：" + "、".join(upgraded))
    if tpl_upgraded:
        print("[高级提示词] 指令模板已升级到新版：" + "、".join(tpl_upgraded))

    if changed:
        try:
            with open(TEMPLATES_FILE, "w", encoding="utf-8") as f:
                json.dump(data, f, ensure_ascii=False, indent=2)
        except Exception:
            pass


def load_video_templates():
    """每次调用都重新读，改完文件不用重启"""
    tpl = dict(VIDEO_TEMPLATES)
    try:
        with open(TEMPLATES_FILE, "r", encoding="utf-8") as f:
            user = json.load(f)
        for k, v in user.items():
            if k in NESTED_KEYS and isinstance(v, dict):
                merged = dict(VIDEO_TEMPLATES[k])
                need = "规范" if k == MODEL_SPEC_KEY else "说明"
                for name, spec in v.items():
                    if k == STYLE_PRESET_KEY and name in ("H3-动作迁移（新场景做同款动作）", "H3-换人+换背景（像素级动作对齐）"):
                        continue
                    if isinstance(spec, dict) and str(spec.get(need, "")).strip():
                        merged[name] = spec
                tpl[k] = merged
            elif isinstance(v, str) and v.strip() and k in VIDEO_TEMPLATES:
                tpl[k] = v
    except Exception:
        pass
    return tpl


def style_preset_names():
    """风格预设下拉：「不使用」永远排第一，三个 H3 专属预设紧随其后"""
    try:
        names = list(load_video_templates().get(STYLE_PRESET_KEY, {}).keys())
    except Exception:
        names = list(VIDEO_TEMPLATES[STYLE_PRESET_KEY].keys())
    names = names or list(VIDEO_TEMPLATES[STYLE_PRESET_KEY].keys())
    head = [n for n in ("不使用", *H3_SKILL_PRESETS) if n in names]
    rest = [n for n in names if n not in head]
    return head + rest


def video_model_names():
    try:
        names = list(load_video_templates().get(MODEL_SPEC_KEY, {}).keys())
        return names or list(VIDEO_TEMPLATES[MODEL_SPEC_KEY].keys())
    except Exception:
        return list(VIDEO_TEMPLATES[MODEL_SPEC_KEY].keys())


MOVE_WORD = {
    "跟着主体": "Tracking Shot（跟随移动的主体）",
    "推近":    "Push In（向主体推近）",
    "拉远":    "Pull Back（从主体拉远）",
    "环绕":    "Arc Shot（绕主体弧形移动）",
}

CREATIVITY = {"保守": 0.3, "平衡": 0.7, "大胆": 1.1}


# ─── 结果解析 ──────────────────────────────────────────────────────────────────
def _parse_prompt_zh(text):
    text = clean_text(text)
    m = re.search(r"\{.*\}", text, flags=re.S)
    if not m:
        return text, "", "回复里找不到 JSON 对象"
    try:
        obj = json.loads(m.group(0), strict=False)
    except Exception as e:
        return text, "", "JSON 解析失败：" + str(e)[:80]
    p = clean_text(str(obj.get("prompt", "")))
    if not p:
        return text, "", "JSON 里没有 prompt 字段"
    zh = obj.get("zh", "")
    if isinstance(zh, dict):
        zh = "\n\n".join(str(v).strip() for v in zh.values() if str(v).strip())
    elif isinstance(zh, (list, tuple)):
        zh = "\n\n".join(str(v).strip() for v in zh if str(v).strip())
    return p, clean_text(str(zh)), ""


_MEM_LOCK = threading.RLock()
_MEM_MAX_KEEP = 30
_MEM_STALE_DAYS = 7
_CACHE_LOCK = threading.RLock()
_CACHE_MAX_KEEP = 80
_CACHE_STALE_DAYS = 7


def _load_ms_module():
    import sys

    for name in ("comfy_custom_nodes.h3_multisegment_input", "h3_multisegment_input"):
        mod = sys.modules.get(name)
        if mod is not None and hasattr(mod, "parse_timeline"):
            return mod
    try:
        import h3_multisegment_input as mod

        return mod
    except Exception:
        return None


def _prompt_memory_dir():
    try:
        import folder_paths

        root = os.path.realpath(folder_paths.get_output_directory())
    except Exception:
        from _shared import HERE

        root = os.path.realpath(os.path.join(HERE, "_prompt_output"))
    d = os.path.join(root, "h3_prompt_memory")
    os.makedirs(d, exist_ok=True)
    return d


def _prune_prompt_memory(keep_id=""):
    try:
        d = _prompt_memory_dir()
        now = time.time()
        items = []
        for fn in os.listdir(d):
            if not fn.endswith(".json"):
                continue
            mid = fn[:-5]
            if mid == keep_id:
                continue
            fp = os.path.join(d, fn)
            try:
                mt = os.path.getmtime(fp)
            except OSError:
                continue
            if now - mt > _MEM_STALE_DAYS * 86400:
                try:
                    os.remove(fp)
                except OSError:
                    pass
            else:
                items.append((mt, fp))
        items.sort()
        extra = len(items) + (1 if keep_id else 0) - _MEM_MAX_KEEP
        for _mt, fp in items[: max(0, extra)]:
            try:
                os.remove(fp)
            except OSError:
                pass
    except Exception:
        pass


def _load_prompt_memory(mem_id):
    if not mem_id:
        return {}
    path = os.path.join(_prompt_memory_dir(), f"{mem_id}.json")
    with _MEM_LOCK:
        try:
            with open(path, "r", encoding="utf-8") as f:
                data = json.load(f)
            return data if isinstance(data, dict) else {}
        except Exception:
            return {}


def _save_prompt_memory(mem_id, seg, prompt_text, meta=None):
    if not mem_id or not prompt_text:
        return
    path = os.path.join(_prompt_memory_dir(), f"{mem_id}.json")
    tmp = path + ".tmp"
    with _MEM_LOCK:
        data = _load_prompt_memory(mem_id) or {"mem_id": mem_id, "segments": {}}
        if not isinstance(data.get("segments"), dict):
            data["segments"] = {}
        now = time.time()
        if isinstance(meta, dict):
            for k, v in meta.items():
                data[k] = v
        data["updated"] = now
        data["segments"][str(int(seg))] = {"prompt": str(prompt_text), "updated": now}
        with open(tmp, "w", encoding="utf-8") as f:
            json.dump(data, f, ensure_ascii=False, indent=2)
        os.replace(tmp, path)
    _prune_prompt_memory(keep_id=mem_id)


def _fixed_cache_dir():
    d = os.path.join(_prompt_memory_dir(), "cache")
    os.makedirs(d, exist_ok=True)
    return d


def _prune_fixed_cache(keep_key=""):
    try:
        d = _fixed_cache_dir()
        now = time.time()
        items = []
        for fn in os.listdir(d):
            if not fn.endswith(".json"):
                continue
            ck = fn[:-5]
            if ck == keep_key:
                continue
            fp = os.path.join(d, fn)
            try:
                mt = os.path.getmtime(fp)
            except OSError:
                continue
            if now - mt > _CACHE_STALE_DAYS * 86400:
                try:
                    os.remove(fp)
                except OSError:
                    pass
            else:
                items.append((mt, fp))
        items.sort()
        extra = len(items) + (1 if keep_key else 0) - _CACHE_MAX_KEEP
        for _mt, fp in items[: max(0, extra)]:
            try:
                os.remove(fp)
            except OSError:
                pass
    except Exception:
        pass


def _load_fixed_cache(cache_key):
    if not cache_key:
        return None
    path = os.path.join(_fixed_cache_dir(), f"{cache_key}.json")
    with _CACHE_LOCK:
        try:
            with open(path, "r", encoding="utf-8") as f:
                data = json.load(f)
            if isinstance(data, dict) and data.get("prompt"):
                return data
            return None
        except Exception:
            return None


def _save_fixed_cache(cache_key, payload):
    if not cache_key or not isinstance(payload, dict) or not payload.get("prompt"):
        return
    path = os.path.join(_fixed_cache_dir(), f"{cache_key}.json")
    tmp = path + ".tmp"
    with _CACHE_LOCK:
        data = dict(payload)
        data["updated"] = time.time()
        with open(tmp, "w", encoding="utf-8") as f:
            json.dump(data, f, ensure_ascii=False, indent=2)
        os.replace(tmp, path)
    _prune_fixed_cache(keep_key=cache_key)


def _video_to_grid_b64(video_tensor, head_frames=0, fps=24.0):
    from PIL import Image, ImageDraw, ImageFont

    n_frames = int(video_tensor.shape[0])
    orig_h = int(video_tensor.shape[1])
    orig_w = int(video_tensor.shape[2])
    if n_frames <= 0:
        raise RuntimeError("「源视频」没有任何画面帧。")
    if n_frames <= 6:
        indices = list(range(n_frames))
    else:
        indices = sorted({min(n_frames - 1, int(round(i * (n_frames - 1) / 5.0))) for i in range(6)})

    max_cell = 440
    scale = min(1.0, float(max_cell) / float(max(orig_w, orig_h)))
    cw = max(64, int(round(orig_w * scale)))
    ch = max(64, int(round(orig_h * scale)))
    font = ImageFont.load_default()
    cells = []
    for idx in indices:
        arr = (video_tensor[idx, ..., :3].detach().float().clamp(0.0, 1.0).cpu().numpy() * 255.0).astype("uint8")
        im = Image.fromarray(arr)
        if im.mode != "RGB":
            im = im.convert("RGB")
        if im.size != (cw, ch):
            im = im.resize((cw, ch), Image.LANCZOS)
        draw = ImageDraw.Draw(im)
        sec = idx / float(fps or 24.0)
        tag = f"#{idx + 1}/{n_frames} {sec:.1f}s"
        if head_frames > 0 and idx < int(head_frames):
            tag += " [OVLP]"
        draw.rectangle([0, 0, min(cw, 8 + len(tag) * 7), 18], fill=(0, 0, 0))
        draw.text((4, 3), tag, fill=(255, 235, 120), font=font)
        cells.append(im)

    cols = min(3, len(cells))
    rows = (len(cells) + cols - 1) // cols
    pad = 4
    canvas = Image.new("RGB", (cols * cw + (cols - 1) * pad, rows * ch + (rows - 1) * pad), (24, 24, 24))
    for i, im in enumerate(cells):
        r, c = divmod(i, cols)
        canvas.paste(im, (c * (cw + pad), r * (ch + pad)))

    buf = BytesIO()
    canvas.save(buf, format="JPEG", quality=82, optimize=True)
    b64 = base64.b64encode(buf.getvalue()).decode("utf-8")
    return b64, n_frames, (orig_w, orig_h), canvas.size, indices


def _extract_video_last_frame(video_path):
    if not video_path or not os.path.isfile(video_path):
        return None
    import numpy as np
    import torch

    if video_path.lower().endswith(".npz"):
        try:
            with np.load(video_path, allow_pickle=False) as z:
                frames = z["frames"]
                if frames is not None and len(frames) > 0:
                    return torch.from_numpy(frames[-1].astype(np.float32) / 255.0).unsqueeze(0)
        except Exception:
            return None

    rgb = None
    try:
        import av

        with av.open(video_path) as c:
            s = c.streams.video[0]
            if s.duration and s.time_base:
                seek_pts = max(0, int((float(s.duration * s.time_base) - 0.5) / float(s.time_base)))
                try:
                    c.seek(seek_pts, stream=s, backward=True)
                except Exception:
                    pass
            last = None
            for fr in c.decode(s):
                last = fr
            if last is not None:
                rgb = last.to_ndarray(format="rgb24")
    except Exception:
        rgb = None

    if rgb is None:
        try:
            import cv2

            cap = cv2.VideoCapture(video_path)
            if cap.isOpened():
                cnt = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
                if cnt > 1:
                    cap.set(cv2.CAP_PROP_POS_FRAMES, max(0, cnt - 3))
                ok, bgr = cap.read()
                while ok:
                    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
                    ok, bgr = cap.read()
                cap.release()
        except Exception:
            rgb = None

    if rgb is None:
        return None
    return torch.from_numpy(rgb.astype(np.float32) / 255.0).unsqueeze(0)


def _detect_multiseg_context(prompt_dict, unique_id):
    if not isinstance(prompt_dict, dict) or not prompt_dict:
        return None
    ms_mod = _load_ms_module()
    if ms_mod is None:
        return None

    ms_all = {
        str(k): v
        for k, v in prompt_dict.items()
        if isinstance(v, dict) and v.get("class_type") == ms_mod.H3T_MS_TYPE
    }
    if not ms_all:
        return None

    ms_id = ms_node = None
    uid = str(unique_id) if unique_id not in (None, "") else ""
    if uid:
        up = ms_mod.h3t_upstream(prompt_dict, uid)
        hit = {k: v for k, v in ms_all.items() if k in up}
        if len(hit) == 1:
            ms_id, ms_node = next(iter(hit.items()))
        elif len(hit) > 1:
            tasked = {k: v for k, v in hit.items() if ms_mod.h3t_clean_id((v.get("inputs") or {}).get("任务编号"))}
            ms_id, ms_node = next(iter((tasked or hit).items()))
        elif len(ms_all) == 1:
            cand_id, cand_node = next(iter(ms_all.items()))
            shared = False
            for k, v in prompt_dict.items():
                if not isinstance(v, dict) or str(k) in (uid, cand_id):
                    continue
                ku = ms_mod.h3t_upstream(prompt_dict, str(k))
                if uid in ku and cand_id in ku:
                    shared = True
                    break
            if shared:
                ms_id, ms_node = cand_id, cand_node
    elif len(ms_all) == 1:
        ms_id, ms_node = next(iter(ms_all.items()))

    if ms_node is None:
        return None

    inp = ms_node.get("inputs") or {}
    try:
        seg = int(inp.get("输出第几段") or 0)
    except (TypeError, ValueError):
        seg = 0
    if seg < 1:
        return None

    try:
        tl = ms_mod.parse_timeline(inp.get("时间线数据") or "")
        ms_mod.apply_linked_prompts(tl, inp)
    except Exception:
        return None

    segs = tl.get("segments") or []
    total = len(segs)
    if total < 1 or seg > total:
        return None
    is_multiseg = total > 1

    mode = str(inp.get("生成模式") or ms_mod.MODE_REF)
    is_ve = mode == ms_mod.MODE_VE
    task = ms_mod.h3t_clean_id(inp.get("任务编号"))

    plan_note = ""
    seg_frames = 0
    if is_ve:
        try:
            ms_mod.h3t_ve_apply(tl, inp, prompt_dict, ms_id)
            joins = ms_mod.h3t_ve_joins(tl)
            join = "硬切" if seg == 1 else joins[seg - 1]
            ve_s = ms_mod.h3t_ve_settings(tl)
            head = 0 if join == "硬切" else int(ve_s["head"])
        except Exception:
            join, head = ("硬切", 0)
        try:
            vfile = (tl.get("video") or {}).get("file")
            if vfile:
                vpath = ms_mod._input_path(vfile)
                info = ms_mod.ve_probe(vpath)
                total_f = max(5, int(float(info.get("duration") or 0.0) * ms_mod.H3T_VE_FPS + 0.5))
                plan, _ = ms_mod.h3t_ve_plan(tl, total_f)
                if 1 <= seg <= len(plan):
                    seg_frames = int(plan[seg - 1].get("sampled") or 0)
                chunks = []
                for e in plan:
                    i1 = e["index"] + 1
                    t0 = e["story_start"] / float(ms_mod.H3T_VE_FPS)
                    t1 = e["story_end"] / float(ms_mod.H3T_VE_FPS)
                    mark = "★当前" if i1 == seg else ("已写" if i1 < seg else "后续")
                    chunks.append(f"第{i1}段[{t0:.1f}~{t1:.1f}s,{mark}]")
                plan_note = "全片切分时间轴：" + " / ".join(chunks)
        except Exception:
            plan_note = ""
    else:
        pj = ms_mod.h3t_prefix_join(prompt_dict, ms_id)
        dj = "硬切" if mode == ms_mod.MODE_FL else "复制"
        if pj:
            dj = "硬切" if pj == "图片引导" else pj
        join = "硬切" if seg == 1 else dj
        head = 0 if join == "硬切" else int(ms_mod.h3t_overlap(prompt_dict, 22, ms_id))
        plan_s = []
        if hasattr(ms_mod, "synth_plan"):
            try:
                plan_s, _, _ = ms_mod.synth_plan(tl, prompt_dict, ms_id)
                if 1 <= seg <= len(plan_s):
                    seg_frames = int(plan_s[seg - 1].get("sampled") or 0)
                    join = str(plan_s[seg - 1].get("join") or join)
                    head = int(plan_s[seg - 1].get("head") or 0)
                chunks = []
                for e in plan_s:
                    i1 = e["index"] + 1
                    t0 = e["story_start"] / float(ms_mod.H3T_VE_FPS)
                    t1 = e["story_end"] / float(ms_mod.H3T_VE_FPS)
                    mark = "★当前" if i1 == seg else ("已写" if i1 < seg else "后续")
                    chunks.append(f"第{i1}段[{t0:.1f}~{t1:.1f}s,{mark}]")
                if chunks:
                    plan_note = "全片切分时间轴：" + " / ".join(chunks)
            except Exception:
                plan_s = []
        try:
            for _nid, _nd in prompt_dict.items():
                if not isinstance(_nd, dict):
                    continue
                if "MinimaxH3" in str(_nd.get("class_type") or "") or "MiniMaxH3" in str(_nd.get("class_type") or ""):
                    _lv = (_nd.get("inputs") or {}).get("length")
                    if isinstance(_lv, (int, float)) and int(_lv) > 0:
                        seg_frames = int(_lv)
                        break
        except Exception:
            pass

    outline_lines = []
    common_p = (tl.get("common") or {}).get("prompt") or ""
    if str(common_p).strip():
        outline_lines.append("全局共同要求：" + str(common_p).strip()[:240])
    if not is_ve and is_multiseg:
        for i, sg in enumerate(segs, 1):
            sp = str((sg or {}).get("prompt") or "").strip()
            if len(sp) > 180:
                sp = sp[:180] + "…"
            tag = "★当前编写" if i == seg else ("前段" if i < seg else "后续")
            outline_lines.append(f"  第{i}段[{tag}]：{sp or '（沿用全局想法）'}")

    cur_seg_obj = segs[seg - 1] if 1 <= seg <= len(segs) else {}
    common_auds = (tl.get("common") or {}).get("audios") or []
    seg_auds = (cur_seg_obj.get("audios") or []) if isinstance(cur_seg_obj, dict) else []
    has_ref_audio = (mode == ms_mod.MODE_REF) and (len(common_auds) + len(seg_auds) > 0)
    ve_audio = ms_mod.h3t_ve_settings(tl).get("audio", "静音") if is_ve else "" 

    prev_tail_video_path = ""
    if not is_ve and seg >= 2 and join != "硬切" and task:
        try:
            reg = ms_mod.h3t_reg_load(task) or {}
            prev_ent = (reg.get("segments") or {}).get(str(seg - 1)) or {}
            for key in ("tail", "video"):
                rel = prev_ent.get(key)
                p = ms_mod.h3t_abs(rel) if rel else None
                if p and os.path.isfile(p):
                    prev_tail_video_path = p
                    break
        except Exception:
            prev_tail_video_path = ""

    if task:
        mem_id = f"task_{task}"
    else:
        sig_obj = {
            "ms": ms_id,
            "mode": mode,
            "total": total,
            "vf": (tl.get("video") or {}).get("file"),
            "cuts": tl.get("cuts"),
            "common": (tl.get("common") or {}).get("prompt"),
            "segs": [s.get("prompt") for s in segs],
        }
        digest = hashlib.sha1(json.dumps(sig_obj, sort_keys=True, ensure_ascii=False).encode("utf-8")).hexdigest()[:16]
        mem_id = f"manual_{digest}"

    extra_parts = []
    if seg >= 2 and join != "硬切" and head > 0:
        extra_parts.append(f"注：第 {seg} 段与第 {seg - 1} 段之间有 {head} 帧（约 {head / 24.0:.2f} 秒）衔接重合区，开头状态需自然承接第 {seg - 1} 段结尾。")
    if plan_note:
        extra_parts.append(plan_note)
    if outline_lines:
        extra_parts.append("各段故事/分镜大纲：\n" + "\n".join(outline_lines))

    return {
        "mem_id": mem_id,
        "task": task,
        "ms_id": ms_id,
        "mode": mode,
        "is_ve": is_ve,
        "is_multiseg": is_multiseg,
        "seg": seg,
        "total": total,
        "join": join,
        "head": head,
        "seg_frames": seg_frames,
        "has_ref_audio": has_ref_audio,
        "ve_audio": ve_audio,
        "seg_extra": "\n".join(extra_parts),
        "prev_tail_video_path": prev_tail_video_path,
    }


def _coerce_image_tensor(im, slot_label="图像"):
    """解包 V3 Autogrow 嵌套字典并校验图像张量，拦截误接的引导/音频/潜空间端口。"""
    import torch

    for _ in range(3):
        if isinstance(im, dict):
            if "items" in im:
                raise RuntimeError(
                    f"「{slot_label}」接错了端口：你连入的是「H3 多段输入」的「引导」口（H3_GUIDES），不是图像。\n"
                    "（因为「H3 多段输入」当前参考图为 0 张，原先参考图所在的输出口已自动收缩变为「引导」口。）\n"
                    "请在「H3 多段输入」的「图片1」轨道添加参考图并拉长覆盖各段，再把它的「参考图1」连到本节点的「参考图1」。"
                )
            if "waveform" in im:
                raise RuntimeError(f"「{slot_label}」接错了端口：连入的是「音频（AUDIO）」，请改接图像输出口。")
            if "samples" in im:
                raise RuntimeError(f"「{slot_label}」接错了端口：连入的是「潜空间（LATENT）」，请改接图像输出口。")
            vals = [v for v in im.values() if v is not None]
            if len(vals) == 1:
                im = vals[0]
                continue
            raise RuntimeError(
                f"「{slot_label}」收到了非图像字典数据（键：{list(im.keys())[:6]}），请检查连线是否为 IMAGE 图像端口。"
            )
        if isinstance(im, (list, tuple)) and len(im) == 1:
            im = im[0]
            continue
        break

    if not torch.is_tensor(im):
        raise RuntimeError(f"「{slot_label}」收到的不是有效图像张量（实际类型：{type(im).__name__}）。")
    if im.ndim == 3:
        im = im.unsqueeze(0)
    if im.ndim != 4 or int(im.shape[0]) < 1 or int(im.shape[-1]) < 3:
        raise RuntimeError(f"「{slot_label}」图像张量形状异常：{tuple(im.shape)}，预期为 [B, H, W, C]。")
    return im


def _extract_subject1_def(prompt_text):
    """提取 subject_definitions 段中 <Subject 1> 的完整定义行，供后续分段逐字锁定。"""
    if not prompt_text or "subject_definitions:" not in prompt_text:
        return ""
    body = prompt_text.split("subject_definitions:", 1)[1]
    for stop in ("summary:", "retention_analysis:", "detailed_description:"):
        if stop in body:
            body = body.split(stop, 1)[0]
    lines = []
    capturing = False
    for raw_ln in body.splitlines():
        ln = raw_ln.strip()
        if not ln:
            if capturing:
                break
            continue
        if ln.startswith("<Subject 1>"):
            capturing = True
            lines.append(ln)
        elif capturing:
            if re.match(r"^<(Subject|Picture|Video|Audio)\s*\d+>", ln):
                break
            lines.append(ln)
    return "\n".join(lines).strip()


def _sync_subject1_with_seg1(prompt_text, locked_s1):
    """若后续分段参考图未变，强制将 subject_definitions 中的 <Subject 1> 与第 1 段对齐为逐字一致，并保留段间空行。"""
    if not prompt_text or not locked_s1 or "subject_definitions:" not in prompt_text:
        return prompt_text
    head, rest = prompt_text.split("subject_definitions:", 1)
    end_idx = len(rest)
    for stop in ("summary:", "retention_analysis:", "detailed_description:"):
        pos = rest.find(stop)
        if pos != -1 and pos < end_idx:
            end_idx = pos
    defs_part = rest[:end_idx]
    tail_part = rest[end_idx:]
    other_lines = []
    replaced = False
    skipping = False
    for raw_ln in defs_part.splitlines():
        ln = raw_ln.strip()
        if not ln:
            if skipping:
                skipping = False
            continue
        if ln.startswith("<Subject 1>"):
            other_lines.append(locked_s1)
            replaced = True
            skipping = True
            continue
        if skipping:
            if re.match(r"^<(Subject|Picture|Video|Audio)\s*\d+>", ln):
                skipping = False
                other_lines.append(ln)
            continue
        other_lines.append(ln)
    if not replaced:
        return prompt_text
    sep = "\n\n" if tail_part else ""
    return head + "subject_definitions:\n" + "\n".join(other_lines) + sep + tail_part


def _collect_prev_prompts(mem_id, seg):
    if not mem_id or seg < 2:
        return [], {}
    mem = _load_prompt_memory(mem_id)
    segs = mem.get("segments") if isinstance(mem, dict) else None
    if not isinstance(segs, dict):
        return [], mem if isinstance(mem, dict) else {}
    out = []
    seen = set()
    for idx in (1, seg - 1):
        if idx < 1 or idx >= seg or idx in seen:
            continue
        ent = segs.get(str(idx))
        txt = str((ent or {}).get("prompt") or "").strip() if isinstance(ent, dict) else ""
        if txt:
            seen.add(idx)
            out.append((idx, txt))
    return out, mem


# ─── 节点 ──────────────────────────────────────────────────────────────────────
class VideoPromptWriter(io.ComfyNode):

    @classmethod
    def define_schema(cls):
        providers = _provider_names()
        models = video_model_names()
        presets = style_preset_names()
        adv = dict(optional=True, advanced=True)
        return io.Schema(
            node_id="VideoPromptWriter",
            display_name="🎬 视频提示词（AI当导演）",
            category="自定义/高级提示词/视频提示词",
            description="大白话写想要什么，AI 扮演导演按目标模型的官方格式写提示词",
            inputs=[
                io.Image.Input(
                    "首帧图", optional=True,
                    tooltip="视频的第一帧。接了它就是图生视频，AI 会先读懂画面再设计运动。\n⚠ 不能和「参考图」同时使用"),
                io.Image.Input(
                    "尾帧图", optional=True,
                    tooltip="视频的最后一帧。和首帧一起接 = 首尾帧模式；只接它 = 尾帧模式。\n⚠ 不能和「参考图」同时使用"),
                io.Image.Input(
                    "源视频", optional=True,
                    tooltip="接入「H3 多段输入」的「缩放视频」或任意视频帧序列。\n"
                            "接了它会自动进入【动作迁移 / 视频换人】模式：\n"
                            "节点只从当前段内存里按索引抽最多 6 帧拼成 1 张小图发送给 AI，极快且不爆 API。\n"
                            "⚠ 不能和首帧图／尾帧图同时使用；可与参考图1..9 配合换人/换装/换背景。"),
                io.Autogrow.Input(
                    "参考图", optional=True,
                    template=io.Autogrow.TemplateNames(
                        input=io.Image.Input(
                            "参考图",
                            tooltip="全参考模式的素材库。接了任意一张就进入参考素材生视频。\n"
                                    "参考图不是画面，是\u300c这个人长什么样\u300d\u300c这个场景长什么样\u300d。\n"
                                    "编号对应提示词里的 <Picture N>，官方上限 9 张。\n"
                                    "⚠ 不能和首帧图／尾帧图同时使用"),
                        names=["参考图" + str(i) for i in range(1, 10)], min=0)),

                io.String.Input(
                    "你的想法", multiline=True, default="",
                    placeholder="用大白话写想要什么，例如：一个女人在地下室跳恰恰舞。\n写得越少 AI 发挥越多，写得越具体越贴近你的想法。"),
                io.Combo.Input(
                    "目标模型", options=(models or ["（请重启ComfyUI）"]),
                    tooltip="列表来自 ai_prompt_templates.json 的「视频模型规范」。\n"
                            "想支持新模型，在那里照格式加一段规范，重启后即出现在这里。"),
                io.Int.Input(
                    "视频时长", default=5, min=0, max=60,
                    tooltip="秒。H3 支持 4~15 秒整数。\n"
                            "接上「H3 多段输入」或「源视频」时自动变为 0 并置灰锁定，严格按上游当前段实际帧数（帧数 ÷ 24）换算。\n"
                            "0 = 自动；没有任何上游帧数来源时按 5 秒处理。"),

                io.Int.Input(
                    "分镜", default=1, min=0, max=10,
                    tooltip="这条片子切几个镜头。\n"
                            "0 = 交给AI / 跟随上游（接上「H3 多段输入」或「源视频」时自动变为 0 并置灰锁定，默认单镜保连贯，仅当上游大白话或源视频明确切镜时才切）\n"
                            "1 = 1镜到底，全程不切，最稳\n"
                            "2~10 = 手动指定切几个（仅独立单段运行时生效）"),
                io.Combo.Input(
                    "声音", options=["跟随上游", "静音", "环境音", "环境音+动作音", "再加配乐"], default="跟随上游",
                    tooltip="跟随上游（默认）：接上「H3 多段输入」时自动切此项并锁定——优先服从上游大白话里的声音/配乐/静音/台词要求，并自动对齐上游参考音频轨或视频编辑音频开关；都没提则配自然环境音+轻微动作音（不乱加配乐）。\n"
                            "静音：全程静音（N/A）\n"
                            "环境音：仅空间环境底噪、无动作音效与配乐\n"
                            "环境音+动作音：环境底噪 + 物理动作音效（无背景配乐）\n"
                            "再加配乐：环境底噪 + 动作音效 + 画外背景配乐（不支持声音的模型自动忽略）"),
                io.Combo.Input(
                    "风格预设", options=(presets or ["不使用"]), default="不使用",
                    tooltip="按需单选加载（仅发送所选预设，不加载无关长文档）：\n"
                            "· H3-人物替换（保留原场景）：保留源视频场景动作与运镜，只换主角（motion_transfer 强替换 + 双图五官分工 + 首帧锁定 + 色调融入 + 多段锁词）\n"
                            "· H3-动作迁移（替换新背景）：目标人物在新场景复现源视频动作（零多余动作编造 + 首帧锁定新场景 + 多段锁词）\n"
                            "· 其余为画面视觉风格预设"),

                io.Combo.Input(
                    "服务商", options=(providers or ["（请重启ComfyUI）"]),
                    default=(providers[0] if providers else None),
                    tooltip="调用哪家 AI 来写提示词。接了图片时需要支持看图的服务商"),
                io.String.Input("模型", default="", placeholder="留空用推荐模型，或点下方按钮选择"),
                io.Combo.Input(
                    "创意度", options=["保守", "平衡", "大胆"], default="平衡",
                    tooltip="AI 在你没说的地方发挥到什么程度。\n"
                            "保守：贴着你的字面意思，补最常规的处理\n"
                            "平衡：推荐\n"
                            "大胆：画面设计更有想法，但偏离你本意的概率也更高\n"
                            "接了图片时自动压到保守，保证忠实于画面"),
                io.Combo.Input(
                    "每次运行", options=["固定", "随机", "直通"], default="固定",
                    tooltip="固定：内容与图片指纹不变时复用本地磁盘缓存（0 秒直出、重启也不重复扣费）\n"
                            "随机：每次重新设计一版（动作迁移模式下只重整措辞，不篡改原片光影和机位）\n"
                            "直通：【不调用 AI】，把「你的想法」框里的内容原样当提示词输出。\n"
                            "　　　用于手改提示词后重跑，或复用之前写好的一条。\n"
                            "　　　节点仍会帮你做格式自检（镜头编号、官方字段、非官方写法），"
                            "结果写在中文说明里。"),

                io.Combo.Input(
                    "思考模式", options=["关闭", "开启"], default="关闭", **adv,
                    tooltip="开启后 AI 先推理再回答，多镜头和复杂要求更稳，但更慢更贵"),
                io.String.Input(
                    "API密钥", default="", **adv,
                    placeholder="建议留空，在 ai_prompt_keys.json 里填写"),
                io.String.Input(
                    "代理地址", default="", **adv,
                    placeholder="海外服务商用，如 127.0.0.1:7890；留空用系统代理"),
                io.Combo.Input(
                    "详细日志", options=["关闭", "开启"], default="关闭", **adv,
                    tooltip="额外打印完整系统指令、请求参数和 API 原始返回"),
            ],
            outputs=[
                io.String.Output(display_name="提示词"),
                io.String.Output(display_name="中文说明"),
            ],
            hidden=[io.Hidden.prompt, io.Hidden.unique_id],
        )

    @classmethod
    def _align_line(cls, mode_key, 时长, shot_n):
        dur = "%.2f" % float(时长)
        last = "[Shot " + str(shot_n) + "]"
        if mode_key == "首帧":
            return ("For the target video, at 0.00 seconds into the target video, "
                    "<Picture 1> (from [Shot 1]) is fully referenced.")
        if mode_key == "首尾帧":
            return ("How the reference pictures align with the target video — "
                    "Picture 1 (from Shot 1) aligns with the 0.00-second mark of the target video; "
                    "Picture 2 (from Shot " + str(shot_n) + ") aligns with the "
                    + dur + "-second mark of the target video.")
        if mode_key == "尾帧":
            return ("How the reference pictures align with the target video — "
                    "<Picture 1> (from " + last + ") aligns with the "
                    + dur + "-second mark of the target video.")
        return ""

    @classmethod
    def _sanity_warnings(cls, 时长, shot_n,
                         dur_bad, 目标模型, dur_lo, dur_hi):
        w = []
        if dur_bad:
            w.append(dur_bad + "。提示词会照写，但视频模型那边可能直接报错或自动截断。"
                     + ("建议改到 %d~%d 秒之间。" % (dur_lo, dur_hi)
                        if dur_lo and dur_hi else ""))
        if shot_n > 1:
            per = 时长 / float(shot_n)
            if per < 1.5:
                w.append("%g 秒切 %d 个镜头，平均每镜只有 %.1f 秒。"
                         "这个长度模型根本来不及把人脸对齐，基本每个镜头都会是另一张脸。"
                         "强烈建议降到 %d 镜以内，或者把时长加到 %d 秒。"
                         % (时长, shot_n, per, max(1, int(时长 // 2)), shot_n * 2))
            elif per < 2.0:
                w.append("%g 秒切 %d 个镜头，平均每镜 %.1f 秒。"
                         "镜头短于 2 秒时人脸和服装细节容易在切口处变样，"
                         "降到 %d 镜会稳不少。"
                         % (时长, shot_n, per, max(1, int(时长 // 2))))
            elif shot_n >= 5:
                w.append("%d 个镜头，平均每镜 %.1f 秒。镜头越多，人物在切口处漂移的"
                         "机会就越多——每一刀都是一次重新生成这个人的机会。"
                         % (shot_n, per))
        if 时长 <= 5 and shot_n > 2:
            w.append("%g 秒的片子切 %d 个镜头偏碎了。短片用 1~2 个镜头把一件事说清楚，"
                     "通常比多镜头好看。" % (时长, shot_n))
        return w

    @classmethod
    def _shoot_block(cls, spec, 时长, shot_n, 声音, mode_key="", is_h3_skill=False, ms_ctx=None):
        multi = spec.get("支持多镜头", False)
        is_mt = (mode_key == "动作迁移") or is_h3_skill
        is_ms = bool(ms_ctx and ms_ctx.get("is_multiseg"))
        lines = ["【本次拍摄设置】最高原则：凡用户在「你的想法」或上游大白话里明确写出了具体运镜、光线、表情、声音、台词或分镜要求，一律以用户写的为准（绝不冲突）；"
                 + ("其余带【动作迁移实锚】的项必须 100% 忠实还原 <Video 1> 原片真实画面，严禁自行原创发挥。"
                    if is_mt
                    else "用户未指定之处由你按导演守则和上下段连贯性自行设计。")]

        # ── 分镜 ──
        if is_mt:
            if shot_n == 0 and multi:
                lines.append("· 分镜【动作迁移实锚】：严格按 <Video 1> 抽帧是否真实发生跨机位硬切决定——"
                             "只要各格处于同一连续机位（常规情况），全程只写 [Shot 1] 一个镜头且不写时间戳；"
                             "只有抽帧中真实出现明显镜头硬切时才允许写 [Shot 2]，严禁自己设计切镜。")
            elif not multi or shot_n <= 1:
                lines.append("· 分镜【动作迁移锁定】：只有 [Shot 1] 一个连续镜头，不带时间戳，全程不许切，"
                             "不要出现第二个 [Shot N]。")
            else:
                lines.append("· 分镜【必须】：正好 " + str(shot_n) + " 个镜头，不多不少。"
                             "[Shot 1] 不带时间戳，之后每个写 [Shot N] At MM:SS.mmm, ...，"
                             "切点严格递增且都落在 " + str(时长) + " 秒之内。")
        elif is_ms and shot_n == 0:
            lines.append("· 分镜【以上游多段为准】：本段已由上游「H3 多段输入」切分（约 " + f"{float(时长):g}" + " 秒）。"
                         "默认 1 镜到底（只写 [Shot 1]，不切镜）以保持多段连贯与人脸稳定；"
                         "仅当上游本段大白话明确要求切镜、且每镜不少于 2 秒时才按用户要求切镜，绝不无故自行乱切。")
        elif shot_n == 0 and multi:
            lines.append("· 分镜【你来定】：若用户在「你的想法」里指定了切镜，按用户写的切；否则默认简洁连贯。"
                         "每一次切换都要给观众新的东西，如果只是远近或角度略微变一下，【用运镜，不要切镜头】。"
                         "每个镜头至少 2 秒，" + str(时长) + " 秒最多排 " + str(max(1, int(round(float(时长))) // 2)) + " 个。")
        elif not multi or shot_n <= 1:
            lines.append("· 分镜【必须】：只有 [Shot 1] 一个连续镜头，全程不许切，"
                         "不要出现第二个 [Shot N]。")
        else:
            lines.append("· 分镜【必须】：正好 " + str(shot_n) + " 个镜头，不多不少。"
                         "[Shot 1] 不带时间戳，之后每个写 [Shot N] At MM:SS.mmm, ...，"
                         "切点严格递增且都落在 " + str(时长) + " 秒之内。")

        # ── 运镜 / 光线 / 表情（控件已精简移除，统一以用户大白话/原片实锚/导演判断为准）──
        if is_mt:
            lines.append("· 运镜【动作迁移实锚】：严格复刻 <Video 1> 抽帧中的真实机位与运动。"
                         "请比对抽帧第一格和最后一格的背景边界：若背景视野没有明显推拉摇移，"
                         "必须写固定机位（如 " + (spec.get("固定写法") or "the camera holds a static shot")
                         + "），严禁自行编造 pushes in / pulls back / pans / orbits 等原片没有的运镜！"
                         "只有抽帧首尾确实存在清晰推拉或跟随位移时才如实写出。")
            lines.append("· 光线【动作迁移实锚】：保留原场景时严格还原 <Video 1> 抽帧中周围配角与环境的真实主光方向、"
                         "冷暖色温与自然暗部灰黑层次；换新背景时严格对齐新背景光源方向与亮度。"
                         "严禁自行编造冲突的冷暖色调，严禁写 pitch-black / pure black / jet-black 等死黑词。")
            lines.append("· 表情【动作迁移实锚】：保留原场景时跟随 <Video 1> 中原表演者的真实视线、"
                         "低头/转头、睁闭眼与口部动作节奏；动作迁移换新场景时按规则写出自然变化的表情。")
        else:
            lines.append("· 运镜 / 光线 / 表情【优先遵循用户大白话】：用户写了具体运镜、光线、色温、表情或情绪变化的，严格照做并译成官方词表；"
                         "未写明的由你按导演守则自然设计（无物理光源解释时不凭空变光，表情转变要有触发点并在 1 秒内自然过渡，保持上下段连贯）。")

        # ── 声音 ──
        if not spec.get("支持声音", False) or 声音 == "静音":
            lines.append("· 声音【必须】：全程静音，严禁写入 <Audio 1>，summary 去掉 audio reuse，"
                         "overall_soundscape 与 non_diegetic_music 都写 N/A。")
        elif 声音 == "跟随上游":
            ve_aud = (ms_ctx or {}).get("ve_audio") or ""
            has_ref_aud = bool((ms_ctx or {}).get("has_ref_audio"))
            if ve_aud in ("静音", "保留原音频"):
                lines.append(f"· 声音【跟随上游·{ve_aud}】：上游时间轴音频设置为「{ve_aud}」，"
                             "严禁生成额外环境音或配乐，overall_soundscape 与 non_diegetic_music 都写 N/A。")
            elif has_ref_aud:
                lines.append("· 声音【跟随上游·已接参考音频】：优先服从用户大白话里的声音/配乐/静音/台词要求；"
                             "上游时间轴已挂载参考音频（<Audio 1>），若用户未要求静音，则围绕该音频节奏写简洁自然的 overall_soundscape（环境底噪+轻微动作音），"
                             "除非用户明确要求额外画外配乐，否则 non_diegetic_music 写 N/A 以防抢声。")
            else:
                lines.append("· 声音【跟随上游】：优先 100% 服从用户在「你的想法」里写的任何声音、音效、音乐、台词或静音要求（写静音就全写 N/A，写配乐就写进 non_diegetic_music）；"
                             "若用户未提及声音：overall_soundscape 必须按《声景守则》写满远中近三层立体声场并对齐动作拍点；"
                             "non_diegetic_music 则由你按类型导演判断——若是日常写实对话/走路/静谧生活纪实场景则写 N/A 保持临场感，"
                             "只要涉及跳舞、乐器、舞台演出或走秀律动（即使在舞蹈室/庭院/街头），都必须在 non_diegetic_music 按《配乐守则》补写 1~2 句与舞种拍点吻合的器乐配乐，借助 H3 音画联合生成稳住动作节奏。")
        elif 声音 == "环境音":
            lines.append("· 声音【必须】：overall_soundscape 只写环境底噪，不要动作音效；"
                         "non_diegetic_music 写 N/A。")
        elif 声音 == "环境音+动作音":
            lines.append("· 声音【必须】：overall_soundscape 写环境底噪 + "
                         "每个明显动作最多 1 个音效；non_diegetic_music 写 N/A。")
        else:
            lines.append("· 声音【必须】：overall_soundscape 写环境底噪 + 动作音效，"
                         "non_diegetic_music 写画外配乐的配器、速度、节奏和力度变化。")

        # ── 台词 ──
        if spec.get("支持对白", False):
            if is_mt:
                lines.append("· 台词【动作迁移锁定】：严禁自行编造任何 <d>...</d> 对白；"
                             "若画面中出现开口/张嘴/叼物等动作，仅作纯视觉姿态描写。")
            else:
                secs = max(1, int(round(float(时长))))
                lines.append(
                    "· 台词【优先遵循用户大白话】：若用户在「你的想法」里写了台词或说话要求，严格写入 <d>...</d>；"
                    "未写明时由你判断是否需要说话（无交流对象、一人安静跳舞/走路/发呆时不要硬塞台词；"
                    "需要说话时本段 " + str(secs) + " 秒最多容纳约 " + str(secs * 3) + " 字，且落在能看见嘴的镜头里）。")

        return "\n".join(lines)

    # ── 组装系统指令 ─────────────────────────────────────────────────────────
    @classmethod
    def _build_system(cls, tpl, spec, 时长, mode_key, shoot, align,
                      neg_text, has_ref_imgs,
                      声音, style_lock="", align_later=False, ms_sys="",
                      is_h3_skill=False):
        if is_h3_skill and style_lock:
            # H3 专属预设采用【覆盖模式】：只发送所选的单个精简预设 + 必要声景/多段规则，省去无关导演长文
            parts = [
                style_lock,
                tpl["视频_画面文字"],
                "时长：本段视频 " + str(时长) + " 秒，动作时序与原片片段完全对齐。",
                shoot,
            ]
            if ms_sys:
                parts.append(ms_sys)
            if spec.get("支持声音", False) and 声音 != "静音":
                parts.append(tpl["视频_声景守则"])
                if 声音 in ("再加配乐", "跟随上游"):
                    parts.append(tpl["视频_配乐守则"])
            parts.append(tpl["视频_输出要求"])
            return "\n\n".join(p for p in parts if p and p.strip())

        official = spec.get("用官方格式", False)
        parts = [tpl["视频_导演守则"], spec.get("规范", "")]

        if official:
            if mode_key in ("参考素材", "动作迁移") and spec.get("全参考格式", False):
                parts.append(tpl["视频_全参考格式"])
            parts.append(tpl["视频_镜头规则"])
            parts.append(tpl["视频_画面文字"])
            parts.append(tpl["视频_骨架"])

        parts.append(tpl["视频_大白话翻译"])
        parts.append(spec.get("运镜词表") or tpl["视频_运镜术语表"])
        parts.append(tpl.get("视频模式_" + mode_key, ""))

        if align:
            parts.append("【本次的图像对齐指令】下面这一行是官方固定措辞，"
                         "原样放在提示词最前面，后面空一行再写第一个字段，一个字都不要改：\n"
                         + align)
        elif align_later:
            parts.append("【不要写图像对齐指令】提示词开头那行 "
                         "How the reference pictures align with the target video — ... "
                         "由系统在你写完之后自动补上，因为它要写死最后一个镜头的序号，"
                         "而镜头数是你定的。\n"
                         "你【不要】写这一行，直接从第一个字段开始写。"
                         "镜头数按内容需要自己定，最后一个 [Shot N] 要在视频结尾处"
                         "抵达参考图那一帧。")

        parts.append("时长：本段视频 " + str(时长) + " 秒，"
                     "动作总量要与这个长度匹配，不要安排超出时长的情节。")
        parts.append(shoot)
        if ms_sys:
            parts.append(ms_sys)

        if spec.get("支持声音", False) and 声音 != "静音":
            parts.append(tpl["视频_声景守则"])
            if 声音 in ("再加配乐", "跟随上游"):
                parts.append(tpl["视频_配乐守则"])
        if spec.get("支持对白", False) and mode_key != "动作迁移" and 声音 != "静音":
            dlg_rule = tpl.get("视频_对白") or VIDEO_TEMPLATES.get("视频_对白", "")
            if dlg_rule:
                parts.append(dlg_rule)

        if neg_text:
            parts.append(tpl["视频_负面写法"])

        if style_lock:
            parts.append(style_lock)

        parts.append(tpl["视频_输出要求"])
        return "\n\n".join(p for p in parts if p and p.strip())

    # ── 主流程 ────────────────────────────────────────────────────────────────
    @classmethod
    def execute(cls, 你的想法, 目标模型, 视频时长, 分镜, 声音,
            风格预设, 服务商, 模型, 创意度, 每次运行,
            首帧图=None, 尾帧图=None, 参考图=None, 源视频=None,
            思考模式="关闭", API密钥="", 代理地址="", 详细日志="关闭", **_ignored):

        log = Log(verbose=(详细日志 == "开启"))
        tpl = load_video_templates()
        specs = tpl.get(MODEL_SPEC_KEY, {})
        spec = specs.get(目标模型) or next(iter(specs.values()), {})

        idea = (你的想法 or "").strip()
        is_h3_skill = 风格预设 in H3_SKILL_PRESETS
        直通 = (每次运行 == "直通")

        ref_imgs = []
        for name, im in sorted((参考图 or {}).items(), key=lambda kv: kv[0]):
            if im is None:
                continue
            digits = "".join(c for c in name if c.isdigit())
            ref_imgs.append((int(digits) if digits else len(ref_imgs) + 1, im))
        ref_imgs.sort(key=lambda kv: kv[0])

        has_video = 源视频 is not None
        if has_video and not 直通:
            源视频 = _coerce_image_tensor(源视频, "源视频")
        if (has_video or is_h3_skill) and (首帧图 is not None or 尾帧图 is not None):
            msg = ("「源视频」或「H3 人物替换 / 动作迁移预设」不能和「首帧图」／「尾帧图」同时使用。\n"
                   "请断开「首帧图」与「尾帧图」后再运行。")
            write_error_log(msg)
            raise RuntimeError(msg)

        if ref_imgs and (首帧图 is not None or 尾帧图 is not None):
            msg = ("「参考图」不能和「首帧图」／「尾帧图」同时使用。\n"
                   "参考素材生视频（Ref2VA）和首尾帧生视频是两种互斥的官方模式。\n"
                   "要么只接参考图，要么只接首帧／尾帧，断开一边再跑。")
            write_error_log(msg)
            raise RuntimeError(msg)

        if is_h3_skill:
            images = list(ref_imgs)
            mode_key = "动作迁移" if has_video else "参考素材"
            mode_name = 风格预设
        elif has_video:
            images = list(ref_imgs)
            mode_key, mode_name = "动作迁移", "动作迁移（视频编辑）"
        elif ref_imgs:
            images = list(ref_imgs)
            mode_key, mode_name = "参考素材", "参考素材生视频"
        elif 首帧图 is not None and 尾帧图 is not None:
            images = [(1, 首帧图), (2, 尾帧图)]
            mode_key, mode_name = "首尾帧", "首尾帧生视频"
        elif 首帧图 is not None:
            images = [(1, 首帧图)]
            mode_key, mode_name = "首帧", "首帧生视频"
        elif 尾帧图 is not None:
            images = [(1, 尾帧图)]
            mode_key, mode_name = "尾帧", "尾帧生视频"
        else:
            images = []
            mode_key, mode_name = "文生视频", "文生视频"

        hd = getattr(cls, "hidden", None)
        p_dict = getattr(hd, "prompt", None) if hd is not None else None
        uid = getattr(hd, "unique_id", None) if hd is not None else None
        ms_ctx = _detect_multiseg_context(p_dict, uid)
        is_multiseg = bool(ms_ctx and ms_ctx.get("is_multiseg"))
        prev_prompts, mem_data = _collect_prev_prompts(ms_ctx["mem_id"], ms_ctx["seg"]) if is_multiseg else ([], {})

        prev = None
        auto_prev_used = False
        if not has_video and 首帧图 is None and is_multiseg and ms_ctx["seg"] >= 2 and ms_ctx["join"] != "硬切" and ms_ctx.get("prev_tail_video_path"):
            auto_prev = _extract_video_last_frame(ms_ctx["prev_tail_video_path"])
            if auto_prev is not None:
                prev = auto_prev
                auto_prev_used = True
        has_image = bool(images) or prev is not None or has_video

        v_frames = int(源视频.shape[0]) if has_video and hasattr(源视频, "shape") else 0
        if v_frames > 0:
            eff_dur = round(v_frames / 24.0, 2)
            dur_note = f"（自动按源视频 {v_frames} 帧换算）"
        elif ms_ctx and int(ms_ctx.get("seg_frames") or 0) > 0:
            sf = int(ms_ctx["seg_frames"])
            eff_dur = round(sf / 24.0, 2)
            dur_note = f"（自动按本段 {sf} 帧换算）"
        else:
            eff_dur = 视频时长 if 视频时长 and 视频时长 > 0 else 5
            dur_note = "" if 视频时长 and 视频时长 > 0 else "（无帧数来源，按默认 5 秒）"


        if 直通 and not idea:
            msg = ("「每次运行」选了直通，但「你的想法」是空的。\n"
                   "直通模式下这个框装的是【完整提示词】，把你要用的提示词贴进去。")
            write_error_log(msg)
            raise RuntimeError(msg)
        if is_h3_skill and not 直通 and not ref_imgs:
            msg = (f"当前选择了「{风格预设}」，但「参考图」口没有收到任何参考图片。\n"
                   "请检查：\n"
                   "1. 若使用「H3 多段输入」，请确认已在时间轴下方的「图片1」轨道添加了参考图，并将色块拉长覆盖当前分段；\n"
                   "2. 确认「H3 多段输入」的「参考图1」（或「加载图像」节点）已连接到本节点的「参考图1」口。")
            write_error_log(msg)
            raise RuntimeError(msg)
        if not 直通 and not idea and not has_image:
            msg = ("什么都没给：「你的想法」是空的，也没接图片。"
                   "至少给一样，AI 才知道要拍什么。")
            write_error_log(msg)
            raise RuntimeError(msg)

        cfg = get_all_providers().get(服务商, {})
        if not 直通 and has_image and not cfg.get("vision", False):
            msg = (服务商 + " 不支持图像输入（vision=false）。\n"
                   "解决办法：在 ai_prompt_keys.json 里把该服务商改成字典形式并加上 "
                   "\"vision\": true，或者换一个支持看图的服务商。")
            write_error_log(msg)
            raise RuntimeError(msg)

        key = load_key(服务商, API密钥)
        if not 直通 and not key:
            msg = "没有找到 " + 服务商 + " 的 API Key，请填写 ai_prompt_keys.json"
            write_error_log(msg)
            raise RuntimeError(msg)

        img_b64, img_info = [], []
        for idx, im in ([] if 直通 else images):
            slot_lbl = ("参考图" + str(idx)) if (ref_imgs or is_h3_skill) else ("首帧图" if idx == 1 else "尾帧图")
            im = _coerce_image_tensor(im, slot_lbl)
            b64, o, n = img_to_b64(im)
            img_b64.append((idx, b64))
            if ref_imgs or is_h3_skill:
                label = "参考图" + str(idx)
            else:
                label = "首帧" if idx == 1 else "尾帧"
            img_info.append(label + " " + str(o[0]) + "×" + str(o[1])
                            + ("" if o == n else "→" + str(n[0]) + "×" + str(n[1])))
        if prev is not None and not 直通:
            b64, o, n = img_to_b64(prev)
            img_b64.append(("上一段结尾（只给你看，不是参考图，不要写成 <Picture N>）", b64))
            img_info.append(("自动读取上一段尾帧 " if auto_prev_used else "上一段结尾 ")
                            + str(o[0]) + "×" + str(o[1])
                            + ("" if o == n else "→" + str(n[0]) + "×" + str(n[1])))
        if has_video and not 直通:
            ms_head = ms_ctx["head"] if (ms_ctx and ms_ctx["seg"] >= 2 and ms_ctx["join"] != "硬切") else 0
            g_b64, v_n, v_orig, v_grid_wh, v_idx = _video_to_grid_b64(源视频, head_frames=ms_head, fps=24.0)
            g_lbl = (f"源视频分段抽帧总览（<Video 1>，共 {v_n} 帧，按时间先后从左到右、从上到下共 {len(v_idx)} 格，"
                     "只用于看清动作/机位/光影/场景/配角，不占 <Picture N> 编号）")
            img_b64.append((g_lbl, g_b64))
            img_info.append(f"源视频 {v_orig[0]}×{v_orig[1]}×{v_n}帧→拼图{v_grid_wh[0]}×{v_grid_wh[1]}")
        img_mb = sum(len(b) for _, b in img_b64) / 1048576.0

        upstream_locked = bool(ms_ctx or has_video)
        eff_sound = "跟随上游" if ms_ctx else (声音 or "跟随上游")
        if eff_sound not in ("跟随上游", "静音", "环境音", "环境音+动作音", "再加配乐"):
            eff_sound = "跟随上游"

        ignored = []
        if eff_sound != "静音" and not spec.get("支持声音", False):
            ignored.append("声音")
        shot_n = 0 if upstream_locked else int(分镜)
        分镜_降级 = ""
        align_later = False
        if shot_n == 0 and mode_key == "首尾帧":
            if not upstream_locked:
                分镜_降级 = ("首尾帧模式官方推荐单镜头（这样模型才能从首帧到尾帧连续插值），"
                            "「分镜」填 0 时按 1 镜处理。想要多镜头直接填数字，节点会照给。")
            shot_n = 1
        elif shot_n == 0 and mode_key == "尾帧":
            align_later = True
        if shot_n > 1 and not spec.get("支持多镜头", False):
            ignored.append("多镜头")
            shot_n = 1

        dur_lo, dur_hi = spec.get("时长下限"), spec.get("时长上限")
        dur_bad = ""
        if dur_lo and eff_dur < dur_lo:
            dur_bad = ("时长 " + f"{eff_dur:g}" + " 秒低于 " + 目标模型 + " 支持的下限 "
                       + str(dur_lo) + " 秒")
        elif dur_hi and eff_dur > dur_hi:
            dur_bad = ("时长 " + f"{eff_dur:g}" + " 秒超出 " + 目标模型 + " 支持的上限 "
                       + str(dur_hi) + " 秒")

        warns = cls._sanity_warnings(eff_dur, shot_n, dur_bad,
                                     目标模型, dur_lo, dur_hi)

        neg_text = "" if is_h3_skill else tpl["视频_负面默认"]

        shoot = cls._shoot_block(spec, eff_dur, shot_n, eff_sound,
                                 mode_key=mode_key, is_h3_skill=is_h3_skill, ms_ctx=ms_ctx)
        if not spec.get("用官方格式", False) or is_h3_skill:
            align = ""
        elif align_later:
            align = ""
        else:
            align = cls._align_line(mode_key, eff_dur, shot_n)

        ms_sys = ""
        if is_multiseg:
            ms_tpl = tpl.get("视频_多段互通", VIDEO_TEMPLATES["视频_多段互通"])
            ms_sys = ms_tpl.format(
                total=ms_ctx["total"],
                seg=ms_ctx["seg"],
                join=ms_ctx["join"],
                seg_extra=ms_ctx["seg_extra"],
            ).strip()
        elif ms_ctx and ms_ctx.get("seg_extra"):
            ms_sys = "【上游全局设定（来自 H3 多段输入）】\n" + ms_ctx["seg_extra"]

        preset_cfg = tpl.get(STYLE_PRESET_KEY, {}).get(风格预设) or {}
        style_lock = str(preset_cfg.get("约束", "")).strip()
        system = cls._build_system(
            tpl, spec, eff_dur, mode_key, shoot, align,
            neg_text, bool(ref_imgs),
            eff_sound, style_lock, align_later, ms_sys,
            is_h3_skill=is_h3_skill,
        )
        if prev is not None:
            system += "\n\n" + tpl.get("视频_接续上一段", VIDEO_TEMPLATES["视频_接续上一段"])
        if 每次运行 == "随机":
            if mode_key == "动作迁移" or is_h3_skill:
                system += ("\n\n补充：本次为重新生成，请在 100% 忠实于参考图外貌穿搭以及 <Video 1> 真实动作、"
                           "真实固定或运动机位、真实光影色温与配角站位的前提下，重新核对细节并优化英文措辞准确度，"
                           "【严禁】改动原片的景别、构图、光线方向或环境细节。")
            else:
                system += ("\n\n补充：请给出与上次不同的具体方案，紧扣用户原意和上面的拍摄设置，"
                           "但在景别、构图、光线方向、环境细节上换一种处理方式。")

        user_parts = []
        if idea:
            user_parts.append("用户想要（补充要求/场景或细节说明）：" + idea)
        elif has_video or is_h3_skill:
            user_parts.append("用户没有额外写文字要求，请对照参考图与源视频完成本段 H3 六段式提示词。")
        elif has_image:
            user_parts.append("用户没有写文字要求，请根据图片自行设计这段视频。")
        if ref_imgs:
            role_hint = ""
            if 风格预设 == H3_PRESET_REPLACE:
                if len(ref_imgs) == 1:
                    role_hint = "当前共 1 张人物参考图（<Picture 1>），请用它定义 <Subject 1> 的五官、发型、身材与全套服装配饰，并声明不使用其背景与站姿。"
                elif len(ref_imgs) >= 2:
                    role_hint = "当前接入了多张参考图：默认 <Picture 1> 负责发型、身形、服装与鞋履，<Picture 2> 为脸部特写专门负责五官细节与脸型（除非用户在上方文字另有指定），各图背景与站姿均不使用。"
            elif 风格预设 == H3_PRESET_TRANSFER:
                if len(ref_imgs) == 1:
                    role_hint = "当前共 1 张人物参考图（<Picture 1>），请用它定义 <Subject 1> 的外貌与服装；新背景请根据用户文字要求构建（若未写则结合画面氛围设计合理新场景），严禁列出具体动作或转身。"
                elif len(ref_imgs) == 2:
                    role_hint = "当前接入 2 张参考图：若图2为脸部特写则图1管造型服装+图2管五官（新场景按文字构建）；若图2为场景图则图1管人物+<Picture 2> 管新场景。严禁列出具体动作或转身。"
                elif len(ref_imgs) >= 3:
                    role_hint = "当前接入 3 张及以上参考图：默认 <Picture 1> 管人物造型服装、<Picture 2> 管脸部五官特写、<Picture 3> 管新场景背景（以实际画面内容为准）。严禁列出具体动作或转身。"
            user_parts.append("本次接入了 " + str(len(ref_imgs)) + " 张参考图，编号依次为 "
                              + "、".join("参考图" + str(i) for i, _ in ref_imgs)
                              + "，分别对应 "
                              + "、".join("<Picture " + str(i) + ">" for i, _ in ref_imgs)
                              + "。请逐张看图后再写 subject_definitions。" + role_hint + "\n"
                              "⚠ 如果你实际上看不到这些图片，不要凭空编造外貌、服装或场景，"
                              "直接只回复一行 IMAGES_NOT_VISIBLE 然后停止。")
        if has_video:
            user_parts.append(
                "本次接入了「源视频（<Video 1>）」的逐帧总览拼图。请按时间网格顺序看清这段视频里的真实动作、"
                "机位景别、舞台/环境灯光色温、阴影、字幕水印以及所有其他人物站位。\n"
                "⚠ 严禁把 <Video 1> 中原表演者即将被替换的旧衣服、旧鞋、旧发型写进 <Subject 1> 里！"
            )
        elif is_h3_skill:
            user_parts.append(
                "注意：本次「源视频」未直接连入提示词节点，但下游工作流已接入 <Video 1> 作为编辑/动作源。"
                "请正常输出包含 <Video 1> 的完整六段式提示词，不要编造未看到的源视频细节。"
            )
        if prev is not None:
            user_parts.append("另外接入了一张「上一段结尾」，是上一段视频实际的最后一帧。"
                              "本段从这个画面接着拍，按系统指令里「接续上一段」的规则写。")
        cur_ref_sigs = [
            [int(idx), hashlib.sha1(b64.encode("ascii")).hexdigest()]
            for idx, b64 in img_b64
            if isinstance(idx, int)
        ]
        locked_s1_def = ""
        if is_multiseg:
            user_parts.append(
                f"【多段总览提醒】你正在编写整条 {ms_ctx['total']} 段视频中的第 {ms_ctx['seg']}/{ms_ctx['total']} 段"
                f"（与上一段衔接={ms_ctx['join']}）。"
            )
            if prev_prompts:
                p1_txt = next((t for s_i, t in prev_prompts if s_i == 1), "")
                saved_sigs = mem_data.get("ref_sigs") if isinstance(mem_data, dict) else None
                if p1_txt and cur_ref_sigs and saved_sigs == cur_ref_sigs:
                    locked_s1_def = _extract_subject1_def(p1_txt)
                if locked_s1_def:
                    user_parts.append(
                        "【强制人物词表锁定（防止第 1 段与后续分段人物变样）】\n"
                        "本段与第 1 段接入了完全相同的参考图，subject_definitions 中的 <Subject 1> 定义"
                        "【必须与第 1 段一字不差完全一致】，严禁增删或改写任何外貌、发型、服装、鞋履形容词：\n"
                        + locked_s1_def
                    )
                ref_blocks = [f"[第 {p_seg} 段定稿提示词]：\n{p_txt}" for p_seg, p_txt in prev_prompts]
                user_parts.append(
                    "【前序已定稿提示词（仅供「同物同词」词表对照；动作、朝向、机位、新出场人物与真实变化请按本段实际画面/大纲实写，绝不照搬过时动作）】\n\n"
                    + "\n\n".join(ref_blocks)
                )
        if neg_text:
            user_parts.append("不希望出现的内容：\n" + neg_text)
        user_msg = "\n\n".join(user_parts)

        model_show = (模型.strip() or _fallback_cache.get(服务商) or cfg.get("model", ""))
        head = ("目标模型：" + 目标模型 + "　模式：" + mode_name + "\n"
                + "服务商：" + 服务商 + "　模型：" + model_show
                + ("（手动指定）" if 模型.strip() else "（推荐）") + "\n"
                + "时长：" + f"{eff_dur:g} 秒{dur_note}　分镜："
                + ("跟随上游" if upstream_locked else ("交给AI" if shot_n == 0 else str(shot_n) + " 镜"))
                + "　声音：" + eff_sound + ("（锁定跟随上游）" if ms_ctx else "") + "\n"
                + ("【直通】不调用 AI，提示词原样输出"
                   if 每次运行 == "直通"
                   else "创意度：" + 创意度 + "　运行方式：" + 每次运行))
        if 风格预设 and 风格预设 != "不使用":
            head += "　风格：" + 风格预设
        extras = []
        if spec.get("支持对白", False) and mode_key != "动作迁移" and not is_h3_skill:
            extras.append("台词（AI判断）")
        if extras:
            head += "\n启用：" + "、".join(extras)
        if has_image and 直通:
            head += "\n接了图片，但直通模式不发请求，图没有上传"
        elif has_image:
            head += ("\n识图：" + "，".join(img_info)
                     + "　上传 %.2f MB" % img_mb)
        if ignored:
            head += "\n⚠ 该模型／模式不支持：" + "、".join(ignored) + "，已忽略"
        log.head(head)

        if 分镜_降级:
            log.warn(分镜_降级)
        for w in warns:
            log.warn(w)
        if has_image and img_mb > 3.0 and not cfg.get("domestic", False):
            log.warn("上传 %.2f MB 偏大，走代理有被掐断的风险（报 RemoteDisconnected）。" % img_mb)
            log.warn("真被掐断了就减少参考图数量，或换 DeepSeek／通义千问（国内直连，不受影响）。")

        log.sep()
        log.add("想法：" + (idea[:300] if idea else "（由图片／素材决定）"))
        log.add("→ 组装指令：" + 目标模型 + " 规范，共 " + str(len(system)) + " 字")
        log.detail("系统指令全文", system)
        log.flush_now()

        if has_video or is_h3_skill or mode_key in ("首帧", "首尾帧", "尾帧"):
            temperature = 0.3
        elif has_image:
            temperature = min(0.45, CREATIVITY.get(创意度, 0.7))
        else:
            temperature = CREATIVITY.get(创意度, 0.7)
        timeout_s = 90 + 30 * len(img_b64)

        cache_key = ""
        cache_hit = False
        if 每次运行 == "固定" and not 直通:
            cache_obj = {
                "v": 7,
                "prov": 服务商,
                "model": (模型.strip() or cfg.get("model", "")),
                "think": (思考模式 == "开启"),
                "temp": temperature,
                "sys": system,
                "usr": user_msg,
                "imgs": [
                    (str(lbl), hashlib.sha1(b64.encode("ascii")).hexdigest())
                    for lbl, b64 in img_b64
                ],
            }
            cache_key = hashlib.sha1(
                json.dumps(cache_obj, sort_keys=True, ensure_ascii=False).encode("utf-8")
            ).hexdigest()[:24]

        last_err, prompt, zh, used, usage = None, "", "", model_show, {}
        parse_err_final = ""
        if cache_key:
            cached = _load_fixed_cache(cache_key)
            if cached:
                prompt = str(cached.get("prompt") or "")
                zh = str(cached.get("zh") or "")
                used = str(cached.get("used") or model_show)
                cache_hit = True
                log.add("→ 命中本地固定缓存，0 秒直出（未调用 API）")

        timeouts = 0
        for attempt in ([] if (直通 or cache_hit) else range(3)):
            try:
                use_model = 模型.strip() or _fallback_cache.get(服务商, "")
                try:
                    raw, used, usage = call_ai(服务商, use_model, key, system, user_msg,
                                               temperature, 代理地址,
                                               (img_b64 or None), 思考模式 == "开启", log,
                                               timeout_s)
                except RuntimeError as e:
                    msg = str(e)
                    model_problem = (msg.startswith("HTTP 404")
                                     or (msg.startswith("HTTP 400") and "model" in msg.lower()))
                    if 模型.strip() or not model_problem:
                        raise
                    log.warn("推荐模型不可用，正在查询可用模型…")
                    new_m = pick_fallback(服务商, fetch_models(服务商, key, 代理地址))
                    if not new_m:
                        raise
                    log.warn("已自动改用 " + new_m)
                    _fallback_cache[服务商] = new_m
                    raw, used, usage = call_ai(服务商, new_m, key, system, user_msg,
                                               temperature, 代理地址,
                                               (img_b64 or None), 思考模式 == "开启", log,
                                               timeout_s)

                prompt, zh, parse_err = _parse_prompt_zh(raw)
                parse_err_final = parse_err
                if parse_err:
                    if attempt + 1 < 3:
                        log.warn("输出格式不对（" + parse_err + "），正在重试")
                        last_err = parse_err
                        continue
                    log.warn("输出格式始终不对（" + parse_err + "）。"
                             "下面的提示词是未经解析的原始回复，可能夹带多余文字，"
                             "用之前请先看一眼。")
                if not zh:
                    log.warn("未按 JSON 格式返回，已按纯文本处理（无中文说明）")
                if not prompt:
                    last_err = "模型返回了空内容"
                    log.warn(last_err + "，正在重试")
                    continue

                has_d_tag = "<d>" in prompt
                if (spec.get("语言") == "英文"
                        and not has_d_tag and HAS_CN.search(prompt)):
                    if attempt == 0:
                        system += ("\n\nIMPORTANT: The prompt field MUST be in English only. "
                                   "Do not include any Chinese character in the prompt field.")
                        log.warn("该模型要求英文但返回了中文，已加强指令并重试")
                        continue
                    log.warn("重试后仍有中文，按现状输出")
                break

            except RuntimeError as e:
                last_err = str(e)
                adv = advice(last_err)
                log.warn("第 " + str(attempt + 1) + " 次失败：" + last_err[:150]
                         + ("　建议：" + adv if adv else ""))
                if any(("HTTP " + str(c)) in last_err for c in (400, 401, 402, 403, 404)):
                    break
            except Exception as e:
                last_err = repr(e)
                log.warn("第 " + str(attempt + 1) + " 次异常：" + last_err[:150])
                low = last_err.lower()
                if ("timed out" in low or "timeout" in low
                        or "remotedisconnected" in low or "unexpected_eof" in low
                        or "connectionreset" in low):
                    timeouts += 1
                    if timeouts >= 2:
                        log.warn("连续两次连接失败（超时或被对端掐断），不再重试——"
                                 "重试还是一样，白等。")
                        log.warn("多半是请求体太大走不动代理。办法：减少参考图数量，"
                                 "或换成国内服务商（DeepSeek、通义千问）。")
                        break

        if 直通:
            prompt, zh, used = idea, "", "（直通，未调用 AI）"
            log.add("→ 直通：不调用 AI，提示词原样输出，共 " + str(len(prompt)) + " 字")

        if not prompt:
            adv = advice(last_err or "")
            hint = "" if cfg.get("domestic", False) else "（海外服务商需要能访问外网）"
            msg = (服务商 + " 调用失败：" + str(last_err) + " " + hint
                   + ("\n建议：" + adv if adv else "")
                   + "\n详细信息已写入：" + ERROR_LOG)
            write_error_log("目标模型：" + 目标模型 + "\n服务商：" + 服务商
                            + "\n错误：" + str(last_err)
                            + "\n\n系统指令：\n" + system
                            + "\n\n用户输入：\n" + user_msg[:2000])
            log.warn("最终失败")
            log.flush()
            raise RuntimeError(msg)

        if has_image and not 直通 and not cache_hit:
            blind = [
                "IMAGES_NOT_VISIBLE",
                "reference images were not visible", "images were not visible",
                "no images were provided", "image was not provided",
                "cannot see the image", "unable to see the image",
                "i cannot view", "i can't see the image",
                "参考图片不可见", "图片不可见", "未提供图片", "无法看到图",
                "看不到图片", "未能看到图",
            ]
            low_p = prompt.lower() + "\n" + (zh or "").lower()
            hit = next((b for b in blind if b.lower() in low_p), None)
            if hit:
                msg = ("模型「" + str(used) + "」看不到图片，但它没报错，而是【编了一套】"
                       "外貌和场景——这份提示词和你接的参考图毫无关系，不能用。\n"
                       "证据：输出里出现了「" + hit + "」。\n"
                       "办法一：换一个真正支持看图的模型（同一家服务商里也分，"
                       "不是所有型号都能看图）；\n"
                       "办法二：换一个服务商。\n"
                       "⚠ 别直接重跑——同一个模型再跑十次也还是看不到图。")
                write_error_log(msg + "\n\n产出的提示词：\n" + prompt)
                log.warn("模型看不到图却编造了内容，已拦下")
                log.flush()
                raise RuntimeError(msg)

        if align_later and not cache_hit and prompt:
            _nums = {int(m) for m in re.findall(r"\[Shot\s*(\d+)\]", prompt)}
            _last = max(_nums) if _nums else 1
            _body = re.sub(r"^\s*How the reference pictures align[^\n]*\n+", "",
                           prompt, count=1)
            align = cls._align_line(mode_key, eff_dur, _last)
            prompt = align + "\n\n" + _body.lstrip()
            shot_n = _last
            log.add("→ 已补上官方对齐指令（AI 定了 " + str(_last) + " 个镜头）")

        def _normalize_mt_header(p_txt):
            if not p_txt:
                return p_txt
            s = p_txt.lstrip()
            if mode_key == "动作迁移" or is_h3_skill:
                if "subject_definitions:" in s and not s.startswith("motion_transfer:"):
                    s = "motion_transfer:\n" + s
                s = re.sub(r"\b(?:pitch|pure|jet)[-\s]+black\b", "dark", s, flags=re.I)
                s = re.sub(r"\bdeep\s+black\s+void\b", "dark background", s, flags=re.I)
            return s

        if not 直通 and not cache_hit:
            prompt = _normalize_mt_header(prompt)
            if (mode_key == "动作迁移" or is_h3_skill) and locked_s1_def:
                prompt = _sync_subject1_with_seg1(prompt, locked_s1_def)

        直通问题 = []

        def _selfcheck(prompt):
            hard_err = ""
            if spec.get("用官方格式", False) or is_h3_skill:
                got = len({int(m) for m in re.findall(r"\[Shot\s*(\d+)\]", prompt)})
                if shot_n and got and got != shot_n:
                    hard_err = ("镜头数不符：要求 " + str(shot_n) + " 个，实际写出 "
                                + str(got) + " 个")
                if align and align[:40] not in prompt:
                    _m = "开头缺少官方的图像对齐指令，模型可能对不准参考图"
                    log.warn(_m + "。" + ("请补上这一行：\n" + align if 直通 else "建议重跑一次。"))
                    if 直通:
                        直通问题.append(_m + "。应该是：" + align)
                if is_h3_skill or (mode_key in ("参考素材", "动作迁移") and spec.get("全参考格式", False)):
                    need = ["subject_definitions", "summary", "retention_analysis",
                            "detailed_description", "overall_soundscape", "non_diegetic_music"]
                    if mode_key == "动作迁移" or is_h3_skill:
                        need = ["motion_transfer:"] + need
                else:
                    need = ["integrated_multimodal_description", "overall_soundscape",
                            "non_diegetic_music"]
                miss = [f for f in need if f not in prompt]
                if miss:
                    _miss_msg = "官方字段缺失：" + "、".join(miss)
                    log.warn(_miss_msg + ("。" if 直通 else "，将自动重试补齐。"))
                    if 直通:
                        直通问题.append(_miss_msg)
                    elif not hard_err:
                        hard_err = _miss_msg + "（prompt 字段内必须逐字包含所有官方英文字段名，不能只写在 zh 里）"
                if (mode_key == "动作迁移" or is_h3_skill) and not 直通 and not hard_err:
                    if re.search(r"\b(as the guide specifies|per the guide|restyled to match the guide)\b", prompt, re.I):
                        hard_err = "正文出现了把源视频旧衣服/旧发型写回给新主角的禁用表达（as the guide specifies / restyle）"
                if is_h3_skill and not 直通 and not hard_err:
                    if re.search(r"(^|\s)@(fps|aspect|mode|segment|face_blur|blur_people|passthrough|continue|split)\b|FEIHOU_SHOT|<Video\s*2>", prompt, re.I):
                        hard_err = "正文夹带了私有分镜控制指令（@指令 / FEIHOU_SHOT / <Video 2>）"
                    elif 风格预设 == H3_PRESET_REPLACE and re.search(r"<Video\s*1>[^:\n]*:\s*(fully_preserved|partially_preserved|weak_reference)\b", prompt, re.I):
                        hard_err = "原生 H3 人物替换模式下 <Video 1> 必须标注 attribute_transfer，不能写 fully_preserved、partially_preserved 或 weak_reference"
                if is_h3_skill or (mode_key in ("参考素材", "动作迁移") and spec.get("全参考格式", False)):
                    head_txt = prompt.split("detailed_description", 1)[0]
                    used_tags = set(re.findall(r"<(Subject|Picture|Video|Audio)\s*(\d+)>", prompt))
                    defined = set(re.findall(r"<(Subject|Picture|Video|Audio)\s*(\d+)>", head_txt))
                    if mode_key == "动作迁移" or is_h3_skill:
                        defined.add(("Video", "1"))
                    undef = sorted(used_tags - defined)
                    if undef:
                        log.warn("正文用到了没在 subject_definitions 里定义的标签："
                                 + "、".join("<" + a + " " + b + ">" for a, b in undef)
                                 + "，建议重跑一次。")
                for bad in ("[Style]", "[Exclude]", "[Music]", "Framing:", "Camera:"):
                    if bad in prompt:
                        log.warn("出现了官方格式里没有的写法 " + bad
                                 + ("。" if 直通 else "，建议重跑一次。"))
                        if 直通:
                            直通问题.append("出现了官方格式里没有的写法：" + bad)
                        break

            return hard_err

        hard_err = "" if cache_hit else _selfcheck(prompt)
        final_hard_err = hard_err
        if hard_err and 直通:
            log.warn("自检：" + hard_err)
            直通问题.append(hard_err)
        elif hard_err:
            log.warn(hard_err + "，正在自动重跑一次")
            try:
                fix_tail = (
                    "重写一遍，镜头数必须正好是 " + str(shot_n) + " 个，不多不少。"
                    if ("镜头数不符" in hard_err and shot_n)
                    else "请严格修正上述违规之处并重写一遍，确保格式纯净且严格遵守 H3 规则。"
                )
                fix = system + "\n\n⚠ 上一次的输出" + hard_err + "。" + fix_tail
                raw2, used2, usage2 = call_ai(服务商, used, key, fix, user_msg,
                                              temperature, 代理地址,
                                              (img_b64 or None), 思考模式 == "开启",
                                              log, timeout_s)
                p2, z2, e2 = _parse_prompt_zh(raw2)
                p2 = _normalize_mt_header(p2)
                if (mode_key == "动作迁移" or is_h3_skill) and locked_s1_def:
                    p2 = _sync_subject1_with_seg1(p2, locked_s1_def)
                if not e2 and not _selfcheck(p2):
                    prompt, zh, usage = p2, z2, (usage2 or usage)
                    parse_err_final = ""
                    final_hard_err = ""
                    log.add("✓ 重跑后自检通过")
                else:
                    log.warn("重跑后仍不对，按第一次的结果输出。")
            except Exception as _e:
                log.warn("重跑失败（" + str(_e)[:60] + "），按第一次的结果输出")

        if cache_key and not 直通 and not cache_hit and prompt and not parse_err_final and not final_hard_err:
            try:
                _save_fixed_cache(cache_key, {"prompt": prompt, "zh": zh, "used": used})
            except Exception as _ce:
                log.warn("固定缓存写入失败：" + str(_ce)[:80])

        if is_multiseg and prompt:
            try:
                meta_info = {"mode": ms_ctx["mode"], "total": ms_ctx["total"], "task": ms_ctx["task"]}
                if ms_ctx["seg"] == 1 and cur_ref_sigs:
                    meta_info["ref_sigs"] = cur_ref_sigs
                _save_prompt_memory(
                    ms_ctx["mem_id"], ms_ctx["seg"], prompt,
                    meta=meta_info,
                )
                log.add(f"→ 已写入多段记忆：{ms_ctx['mem_id']} 第 {ms_ctx['seg']}/{ms_ctx['total']} 段")
            except Exception as _me:
                log.warn("多段提示词记忆写入失败：" + str(_me)[:80])

        notes = list(warns)
        if is_h3_skill and 目标模型 != "H3（海螺3）":
            notes.append("当前风格预设为 H3 专用六段式规则，建议将「目标模型」切换为 H3（海螺3）。")
        if is_h3_skill and not has_video and not 直通:
            notes.append("未在「源视频」口接入视频，已按当前参考图与文字要求生成 H3 六段式（提示词中 <Video 1> 对应下游接入的源视频）。")
        if cache_hit:
            notes.append("固定缓存命中：输入与画面指纹未变，已从本地磁盘缓存 0 秒直出（未重复扣费；想重刷请切「随机」或修改文字）。")
        if is_multiseg and prompt:
            if ms_ctx["seg"] == 1:
                notes.append(f"多段互通（第 1/{ms_ctx['total']} 段）：已将本段定稿词存入任务记忆，第 2~{ms_ctx['total']} 段将自动对照沿用不变的词表并实锚本段新画面。")
            else:
                prev_lbl = "、".join(f"第{i}段" for i, _ in prev_prompts) or "无前段记录"
                notes.append(f"多段互通（第 {ms_ctx['seg']}/{ms_ctx['total']} 段）：已自动对照参考【{prev_lbl}】"
                             + ("并自动提取上一段尾帧" if auto_prev_used else "")
                             + "，同时已将本段定稿词更新进任务记忆。")
        if 直通:
            if 直通问题:
                notes = ["【直通自检】" + x for x in 直通问题] + notes
            else:
                notes.insert(0, "【直通自检】格式检查通过，没发现问题。")
        if 分镜_降级:
            notes.append(分镜_降级)
        if ignored:
            notes.append("该模型／模式不支持：" + "、".join(ignored) + "，已忽略。")
        if notes:
            block = "\n\n—— ⚠ 需要注意 ——\n" + "\n".join("· " + n for n in notes)
            zh = (zh + block) if zh else block.lstrip("\n")

        tok = ""
        if usage:
            i_t = usage.get("prompt_tokens") or usage.get("input_tokens") or "?"
            o_t = usage.get("completion_tokens") or usage.get("output_tokens") or "?"
            tok = "　用量：输入 " + str(i_t) + " / 输出 " + str(o_t) + " token"
        log.add("← 收到响应 " + ("%.1f" % log.elapsed()) + " 秒" + tok)
        log.sep()
        if zh:
            log.add("中文说明：")
            log.add(zh, indent="    ")
            log.sep()
        log.add("提示词：")
        log.add(prompt, indent="    ")
        log.flush()

        return io.NodeOutput(prompt, zh)

    @classmethod
    def fingerprint_inputs(cls, **kwargs):
        if kwargs.get("每次运行") == "随机":
            return __import__("time").time_ns()

        def _norm(v):
            if hasattr(v, "shape") and hasattr(v, "dtype"):
                try:
                    return {"t": list(v.shape), "d": str(v.dtype), "s": float(v.reshape(-1)[:16].float().mean())}
                except Exception:
                    return {"t": list(v.shape)}
            if isinstance(v, dict):
                return {str(k): _norm(val) for k, val in sorted(v.items())}
            if isinstance(v, (list, tuple)):
                return [_norm(x) for x in v]
            return v

        h = {"k": {k: _norm(val) for k, val in kwargs.items()}}
        try:
            hd = getattr(cls, "hidden", None)
            p_dict = getattr(hd, "prompt", None) if hd is not None else None
            uid = getattr(hd, "unique_id", None) if hd is not None else None
            ms_ctx = _detect_multiseg_context(p_dict, uid)
            if ms_ctx and ms_ctx.get("is_multiseg"):
                mem = _load_prompt_memory(ms_ctx["mem_id"])
                segs_mem = mem.get("segments") or {}
                prev_ts = {
                    str(i): (segs_mem.get(str(i)) or {}).get("updated", 0)
                    for i in (1, ms_ctx["seg"] - 1)
                    if i >= 1 and str(i) in segs_mem
                }
                h["ms"] = {"m": ms_ctx["mem_id"], "s": ms_ctx["seg"], "t": ms_ctx["total"], "pt": prev_ts}
        except Exception:
            pass
        return json.dumps(h, sort_keys=True, ensure_ascii=False, default=str)


ensure_video_templates()

NODE_CLASS_MAPPINGS = {"VideoPromptWriter": VideoPromptWriter}
NODE_DISPLAY_NAME_MAPPINGS = {"VideoPromptWriter": "🎬 视频提示词（AI当导演）"}
