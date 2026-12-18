/* ==========================================================================
   comfyui-AICG3D-Image · 节点界面
   版权所有 (C) 2026 JGRFW。Apache-2.0。

   1) AICG3D-Image 加载器：LoRA 区改成一个面板，每路一行
      「序号 + LoRA 搜索选择框 + 强度数值 + 启用开关」，行数可自由增减（1~9 行）。
      选择框支持打字搜索：点一下弹出全部 LoRA，输入关键字即时筛选，点选或回车即加载。
   2) AICG3D-Image 提示词与尺寸：整套控件画成面板
      正面提示词（大框）、负面提示词（两行）、分辨率 / 宽高比、
      宽度 / 高度（只在选「自定义」时出现）、批次、条件重平衡，
      并实时显示换算后的实际输出尺寸。
   3) AICG3D-Image 采样器：顶部「辅助参数」折叠区，把降噪、添加噪声、
      起始步数、结束步数、返回剩余噪声收进一个开关；收起时数值仍生效。
   4) AICG3D-Image 加载器：最顶端「预设风格」下拉，一键套用 16 套预设
      （Krea2 13 套 + MOSS / Qwen 2.1 / Z-Image 各 1 套默认）：先把主模型 / 精度 /
      文本编码器 / 编码器类型 / VAE 换成本预设所属模型（MODEL_PROFILES）的那一套，
      再写好全部 LoRA 与强度（其他模型默认预设会清空 LoRA）。
      手动改动任意一项后自动回到「无（手动调整）」。下拉项带模型名前缀
      （如「Krea2 · 01 人像写真·MJ电影感」），以后加别的模型的预设不会混淆。
   ========================================================================== */

import { app } from "../../../scripts/app.js";

const LOADER_CLASS = "AICG3D_Image_ModelLoader";
const PROMPT_CLASS = "AICG3D_Image_Prompt";
const SAMPLER_CLASS = "AICG3D_Image_Sampler";

const SLOT_COUNT = 9;          // 后端提供的 LoRA 槽位上限
const DEFAULT_ROWS = 3;        // 新节点默认展开几行
const NODE_MIN_WIDTH = 430;

// 与 nodes.py 的 _RES_AREA / _ASPECTS 保持一致，用于实时显示实际输出尺寸
const RES_AREA = {
    "480p": 854 * 480,
    "720p": 1280 * 720,
    "1MP": 1024 * 1024,
    "1080p": 1920 * 1080,
    "2K": 2560 * 1440,
    "4K": 3840 * 2160,
};
const ASPECTS = {
    "1:1 方形": [1, 1],
    "3:4 竖版": [3, 4],
    "4:3 横版": [4, 3],
    "2:3 竖版": [2, 3],
    "3:2 横版": [3, 2],
    "9:16 竖屏": [9, 16],
    "16:9 横屏": [16, 9],
    "4:5 竖版": [4, 5],
    "5:4 横版": [5, 4],
};

/* ---------------- 加载器：预设风格（按模型分组的一键预设） ---------------- */

const PRESET_H = 38;                    // 预设栏自身高度
const PRESET_MANUAL = "无（手动调整）";  // 默认项：不改任何模型与 LoRA

/*
 * 模型档案：每套预设都绑定一个模型档案，套用预设时会把
 * 主模型 / 精度 / 文本编码器 / 编码器类型 / VAE 一起换成该模型对应的一套，
 * 再把 LoRA 按预设写好。所以「预设风格」永远属于某个模型，不会串。
 * 以后加 MOSS、千问等模型的预设：在 MODEL_PROFILES 里新增一份档案（键名如 MOSS、QWEN），
 * 再在模板文件夹 presets/<模型>/ 里放模板 JSON 即可，两边互不干扰。
 */
const MODEL_PROFILES = {
    KREA2: {
        name: "Krea2",
        hint: "推荐 8–10步 · CFG 1.0",
        hintTitle: "Krea2 是蒸馏模型，不挂加速 LoRA 也只需低步数：步数 8–10（默认预设写入 8），CFG 1.0（负面提示词不生效），采样器 euler，调度器 simple。点选 Krea2 默认文生图预设会自动写入采样器推荐值。",
        rec: { steps: "8–10步", cfg: "CFG 1.0", sampler: "euler", scheduler: "simple" },
        template: { steps: 8, cfg: 1.0, sampler: "euler", scheduler: "simple" },
        widgets: {
            "主模型": "Krea2\\Krea2-kreamania_v2_fp8.safetensors",
            "精度": "default",
            "文本编码器": "Krea2\\qwen3vl_4b_fp8_scaled.safetensors",
            "编码器类型": "krea2",
            "VAE": "Wan2_1_VAE_bf16.safetensors",
        },
    },
    MOSS: {
        name: "MOSS",
        hint: "推荐 25步 · CFG 2.5",
        hintTitle: "MOSS 不挂 8 步加速 LoRA 时推荐：步数 25，CFG 2.5，采样器 er_sde，调度器 simple，默认 1080p，倍数 32（8 倍易花屏/畸形）。点选 MOSS 默认预设会自动写入采样器与分辨率推荐值；1080p / 2K / 4K 按所选尺寸实际出图。",
        rec: { steps: "25步", cfg: "CFG 2.5", sampler: "er_sde", scheduler: "simple" },
        // MOSS 专用模板（选中 MOSS 预设时才自动套用到采样器与提示词节点）
        template: { steps: 25, cfg: 2.5, sampler: "er_sde", scheduler: "simple", resolution: "1080p", multiple: 32 },
        widgets: {
            "主模型": "MOSS\\moss_image_sft_int8_convrot.safetensors",
            "精度": "default",
            "文本编码器": "qwen3.5_9b_w4a8_gptq.safetensors",
            "编码器类型": "moss_image",
            "VAE": "flux2-vae_small.safetensors",
        },
    },
    QWEN: {
        name: "Qwen 2.1",
        hint: "推荐 25步 · CFG 1.0",
        hintTitle: "Qwen 2.1 不挂 8 步加速 LoRA 时推荐：步数 25，CFG 1.0，采样器 euler，调度器 simple。点选 Qwen 2.1 默认文生图预设会自动写入采样器推荐值。",
        rec: { steps: "25步", cfg: "CFG 1.0", sampler: "euler", scheduler: "simple" },
        template: { steps: 25, cfg: 1.0, sampler: "euler", scheduler: "simple" },
        widgets: {
            "主模型": "qwen\\qwen_image_2.1_int8_convrot.safetensors",
            "精度": "default",
            "文本编码器": "qwen3vl_8b_int8_convrot.safetensors",
            "编码器类型": "qwen_image",
            "VAE": "qwen_image_2.1_vae_bf16.safetensors",
        },
    },
    ZIMAGE: {
        name: "Z-Image",
        hint: "推荐 8–9步 · CFG 1.0",
        hintTitle: "Z-Image Turbo 不挂加速 LoRA 时推荐：步数 8–9（默认预设写入 8），CFG 1.0，采样器 res_multistep / euler，调度器 simple。点选 Z-Image 默认文生图预设会自动写入采样器推荐值。",
        rec: { steps: "8–9步", cfg: "CFG 1.0", sampler: "res_multistep", scheduler: "simple" },
        template: { steps: 8, cfg: 1.0, sampler: "res_multistep", scheduler: "simple" },
        widgets: {
            "主模型": "Z-Image\\z_image_turbo_bf16.safetensors",
            "精度": "default",
            "文本编码器": ["qwen_3_4b.safetensors", "qwen_3_4b_fp8_mixed.safetensors"],
            "编码器类型": "stable_diffusion",
            "VAE": "ae.sft",
        },
    },
};

// LoRA 文件别名（与本机模型目录一一对应）
const K2_LORAS = {
    REALISM:    "Krea2\\loras\\Krea2-realism-V2.safetensors",
    PORTRAIT:   "Krea2\\loras\\krea2-Cc风情万种-人像.safetensors",
    MJFILTER:   "Krea2\\loras\\krea2-Cc-MJ-风格滤镜.safetensors",
    SOFTLIGHT:  "Krea2\\loras\\krea2-Cc-MJ-影视柔光.safetensors",
    AFTER:      "Krea2\\loras\\K2-MJ美学增强Afterlight_v1.safetensors",
    STYLE_FQ:   "Krea2\\loras\\krea2-Cc风情万种-风格.safetensors",
    BODY:       "Krea2\\loras\\krea2-Cc-天魔-身材.safetensors",
    REFUSAL:    "Krea2\\loras\\Krea2_TextFusion_Refusal_Reduction.safetensors",
    K10000:     "Krea2\\loras\\krea2_10000.safetensors",
    TEXTURE:    "Krea2\\loras\\krea2_xm_k20_texture.safetensors",
    PLASMOID:   "Krea2\\loras\\krea2_plasmoid.safetensors",
    GLOW:       "Krea2\\loras\\GLOWk2_epoch_4.safetensors",
    AURORA:     "Krea2\\极光旧梦\\krea2_auroraNostalgia(极光旧梦)-AURORAL-1.1_rank128_svd.safetensors",
    RETROANIME: "Krea2\\loras\\retroanime.safetensors",
    COOLBLUE:   "Krea2\\loras\\krea2_coolblue.safetensors",
    WARMPASTEL: "Krea2\\loras\\krea2_warmpastel.safetensors",
    PURPLE:     "Krea2\\loras\\Purple_Graphics_KR2.safetensors",
    REBEL:      "Krea2\\loras\\RebelMidjourney_29.safetensors",
};

// 顶部 4 套默认模型文生图（顺序：Krea2 → Qwen 2.1 → Z-Image → MOSS；清空 LoRA，只切模型三件套）
const DEFAULT_PRESETS = [
    { model: "KREA2", label: "默认·Krea2 文生图", loras: [] },
    { model: "QWEN", label: "默认·Qwen 2.1 文生图", loras: [] },
    { model: "ZIMAGE", label: "默认·Z-Image 极速文生图", loras: [] },
    { model: "MOSS", label: "默认·MOSS 写实文生图", loras: [] },
];

// Krea2 的 13 套风格模板：运行时由后端扫描 presets/Krea2 文件夹读取；这里是扫描失败时的兜底
const KREA2_TEMPLATES = [
    { model: "KREA2", label: "01 人像写真·MJ电影感", loras: [["REALISM", 0.8], ["PORTRAIT", 0.45], ["MJFILTER", 0.4], ["SOFTLIGHT", 0.4], ["AFTER", 0.35]] },
    { model: "KREA2", label: "02 风情万种·唯美氛围", loras: [["PORTRAIT", 0.65], ["STYLE_FQ", 0.55], ["BODY", 0.4], ["SOFTLIGHT", 0.45], ["REFUSAL", 0.5]] },
    { model: "KREA2", label: "03 MJ美学·通用质感", loras: [["K10000", 0.55], ["TEXTURE", 0.55], ["MJFILTER", 0.7], ["AFTER", 0.5], ["SOFTLIGHT", 0.5]] },
    { model: "KREA2", label: "04 赛博朋克·霓虹雨夜", loras: [["PLASMOID", 0.6], ["GLOW", 0.5], ["MJFILTER", 0.55], ["SOFTLIGHT", 0.4], ["TEXTURE", 0.4]] },
    { model: "KREA2", label: "05 复古胶片·极光旧梦", loras: [["AURORA", 1.15], ["AFTER", 0.35], ["SOFTLIGHT", 0.35], ["TEXTURE", 0.3]] },
    { model: "KREA2", label: "06 复古动漫·赛璐璐", loras: [["RETROANIME", 1.0], ["AFTER", 0.3], ["SOFTLIGHT", 0.3]] },
    { model: "KREA2", label: "07 动物世界·自然摄影", loras: [["REALISM", 0.85], ["TEXTURE", 0.55], ["AFTER", 0.45], ["GLOW", 0.35]] },
    { model: "KREA2", label: "08 机器人机甲·科幻概念", loras: [["PLASMOID", 0.5], ["GLOW", 0.5], ["MJFILTER", 0.55], ["TEXTURE", 0.5], ["SOFTLIGHT", 0.35]] },
    { model: "KREA2", label: "09 青蓝水彩·治愈插画", loras: [["COOLBLUE", 0.95], ["WARMPASTEL", 0.4], ["AFTER", 0.3]] },
    { model: "KREA2", label: "10 商业产品·静物大片", loras: [["REALISM", 0.75], ["AFTER", 0.5], ["GLOW", 0.45], ["TEXTURE", 0.5], ["SOFTLIGHT", 0.4]] },
    { model: "KREA2", label: "11 粉彩童话·治愈插画", loras: [["WARMPASTEL", 0.8], ["AFTER", 0.35], ["MJFILTER", 0.3]] },
    { model: "KREA2", label: "12 紫色潮流·平面海报", loras: [["PURPLE", 0.85], ["AFTER", 0.4], ["MJFILTER", 0.35]] },
    { model: "KREA2", label: "13 MJ原生·天空之城", loras: [["REBEL", 0.55], ["AFTER", 0.45], ["MJFILTER", 0.4], ["SOFTLIGHT", 0.4]] },
];

/** 4 个模板文件夹：后端扫描失败时也先显示这 4 个文件夹（Krea2 含 13 套内置模板） */
function fallbackPresetFolders() {
    return [
        { name: "Krea2", title: "Krea2 模板", presets: KREA2_TEMPLATES.map((p) => ({ ...p })) },
        { name: "Qwen2.1", title: "Qwen 2.1 模板", presets: [] },
        { name: "Z-Image", title: "Z-Image 模板", presets: [] },
        { name: "MOSS", title: "MOSS 模板", presets: [] },
    ];
}

let PRESET_FOLDERS = fallbackPresetFolders();

/** 实时扫描插件 presets 文件夹：把模板 JSON 拖进去后重新打开下拉即可看到 */
async function refreshPresetFolders() {
    try {
        const response = await fetch("/aicg3d-image/presets", { cache: "no-store" });
        if (!response.ok) return PRESET_FOLDERS;
        const data = await response.json();
        if (data && Array.isArray(data.folders)) {
            PRESET_FOLDERS = data.folders.map((folder) => ({
                name: String(folder.name || ""),
                title: String(folder.title || folder.name || ""),
                presets: Array.isArray(folder.presets) ? folder.presets : [],
            }));
        }
    } catch (error) {
        console.warn("[AICG3D-Image] 预设文件夹扫描失败，使用内置列表", error);
    }
    return PRESET_FOLDERS;
}

/** 全部可选预设：4 套默认模型文生图 + 各模板文件夹里的模板 */
function allPresetList() {
    const list = [...DEFAULT_PRESETS];
    for (const folder of PRESET_FOLDERS) {
        for (const preset of folder.presets || []) list.push(preset);
    }
    return list;
}

function findPreset(value) {
    const presets = allPresetList();
    return presets.find((item) => presetLabel(item) === value) || presets.find((item) => item.label === value) || null;
}

/** 预设在下拉里的显示名：模型名打头，如「Krea2 · 01 人像写真·MJ电影感」，多模型并存时一眼分得清 */
function presetLabel(preset) {
    const modelName = MODEL_PROFILES[preset.model]?.name || preset.model || "";
    return modelName ? `${modelName} · ${preset.label}` : preset.label;
}

/* ------------------------------- 基础工具 ------------------------------- */

function el(tag, cls, text) {
    const node = document.createElement(tag);
    if (cls) node.className = cls;
    if (text != null) node.textContent = text;
    return node;
}

function widgetOf(node, name) {
    return node?.widgets?.find((widget) => widget?.name === name);
}

function setWidgetValue(node, name, value) {
    const widget = widgetOf(node, name);
    if (!widget) return false;
    widget.value = value;
    try {
        widget.callback?.(value, app.canvas, node, [0, 0], null);
    } catch (error) {
        console.error("[AICG3D-Image]", error);
    }
    node?.setDirtyCanvas?.(true, true);
    app.graph?.setDirtyCanvas?.(true, true);
    return true;
}

/** 取 combo 控件的候选列表，新旧前端存放位置不同，两处都认。 */
function comboValues(widget) {
    const values = Array.isArray(widget?.options?.values) ? widget.options.values
        : Array.isArray(widget?.options) ? widget.options : [];
    return values.map((item) => String(item));
}

/** 把候选值灌进 <select>，只在候选变化时重建，避免每帧重建。 */
function fillSelect(select, values, current, emptyLabel) {
    const signature = values.join("|");
    if (select.dataset.signature !== signature) {
        select.innerHTML = "";
        for (const value of values) {
            const option = document.createElement("option");
            option.value = value;
            option.textContent = value === "" ? (emptyLabel || "无") : value;
            select.append(option);
        }
        select.dataset.signature = signature;
    }
    select.value = values.includes(current) ? current : (values[0] ?? "");
}

/* --------------------- 原生控件隐藏（Vue 节点 / 画布双兼容） --------------------- */

function hideWidget(widget) {
    if (!widget) return;
    if (!widget.__k2Native) {
        widget.__k2Native = {
            type: widget.type,
            hidden: widget.hidden,
            computeSize: widget.computeSize,
            optionsHidden: widget.options?.hidden,
            optionsCanvasOnly: widget.options?.canvasOnly,
        };
    }
    widget.options = widget.options || {};
    widget.options.hidden = true;
    widget.options.canvasOnly = true;
    if (widget._state?.options) {
        widget._state.options.hidden = true;
        widget._state.options.canvasOnly = true;
    }
    widget.hidden = true;
    widget.type = "hidden";
    widget.computeSize = () => [0, -4];
    widget.__k2Hidden = true;
}

/** 在原型 addWidget 阶段就藏掉，避免原生控件闪一下。 */
function autoHideWidgets(nodeType, names) {
    const proto = nodeType?.prototype;
    if (!proto || proto.__k2AutoHide || typeof proto.addWidget !== "function") return;
    const list = new Set(names || []);
    if (!list.size) return;
    const original = proto.addWidget;
    proto.__k2AutoHide = true;
    proto.addWidget = function (...args) {
        const widget = original.apply(this, args);
        try {
            const name = widget?.name ?? (typeof args[1] === "string" ? args[1] : "");
            if (name && list.has(name)) hideWidget(widget);
        } catch (error) {
            console.error("[AICG3D-Image]", error);
        }
        return widget;
    };
}

function refreshLayout(node) {
    try {
        node.setDirtyCanvas?.(true, true);
        app.graph?.setDirtyCanvas?.(true, true);
    } catch (error) { /* 节点已移除时忽略 */ }
}

/** 按面板实际需要的高度贴合节点（只放大不缩小）。 */
function fitNode(node, minHeight) {
    try {
        const size = node.computeSize?.();
        const height = Math.max(size?.[1] || 0, minHeight || 0);
        const width = Math.max(node.size?.[0] || 0, NODE_MIN_WIDTH);
        node.setSize?.([width, Math.max(node.size?.[1] || 0, height)]);
    } catch (error) {
        console.error("[AICG3D-Image]", error);
    }
}

/* -------------------------------- 样式 -------------------------------- */

function ensureStyle() {
    if (document.getElementById("img-style")) return;
    const style = document.createElement("style");
    style.id = "img-style";
    style.textContent = `
.k2-panel{display:flex;flex-direction:column;gap:5px;padding:8px 9px;box-sizing:border-box;
  width:100%;font-size:11px;color:#dcdcdc;overflow:hidden}
.k2-panel.k2-fill{height:calc(100% - 16px);pointer-events:none}
.k2-panel.k2-fill > *{pointer-events:auto}
.k2-head{display:flex;align-items:center;gap:6px;padding:0 1px 2px}
.k2-head-title{font-size:10px;letter-spacing:.14em;color:#7fd4ff;font-weight:700}
.k2-head-hint{font-size:10px;color:#777;flex:1 1 auto}
.k2-row{display:flex;align-items:center;gap:6px;height:26px}
.k2-label{flex:0 0 auto;color:#9aa;font-size:10px;min-width:52px}
.k2-badge{flex:0 0 15px;width:15px;height:15px;border-radius:50%;background:#2b5c74;color:#bfe9ff;
  font-size:9px;font-weight:700;display:flex;align-items:center;justify-content:center}
.k2-select{flex:1 1 auto;min-width:0;height:24px;background:#1c1c1c;color:#e2e2e2;
  border:1px solid #383838;border-radius:6px;padding:0 4px;font-size:11px;outline:none}
.k2-select:hover{border-color:#4a6f8a}
.k2-combo{flex:1 1 auto;min-width:0;position:relative;display:flex;align-items:center}
.k2-combo-input{flex:1 1 auto;width:100%;min-width:0;height:24px;box-sizing:border-box;background:#1c1c1c;
  color:#e2e2e2;border:1px solid #383838;border-radius:6px;padding:0 20px 0 6px;font-size:11px;
  outline:none;font-family:inherit;text-overflow:ellipsis}
.k2-combo-input::placeholder{color:#666}
.k2-combo-input:hover,.k2-combo-input:focus{border-color:#4a6f8a}
.k2-combo-caret{position:absolute;right:6px;top:50%;transform:translateY(-50%);pointer-events:none;
  color:#888;font-size:9px;line-height:1}
.k2-combo-list{position:fixed;z-index:100000;background:#1b1b1b;border:1px solid #3d5a6c;border-radius:8px;
  box-shadow:0 8px 24px rgba(0,0,0,.55);overflow-y:auto;padding:3px;box-sizing:border-box;
  font-size:11px;line-height:1.5;color:#dcdcdc;font-family:inherit}
.k2-combo-item{padding:4px 7px;border-radius:5px;cursor:pointer;white-space:nowrap;overflow:hidden;
  text-overflow:ellipsis}
.k2-combo-item:hover,.k2-combo-item.active{background:#264a5e;color:#fff}
.k2-combo-item mark{background:transparent;color:#ffd479;font-weight:700}
.k2-combo-empty{padding:6px 8px;color:#888}
.k2-combo-meta{padding:4px 7px;color:#7f9aa8;font-size:10px;border-top:1px solid #2c2c2c}
.k2-num{flex:0 0 58px;width:58px;height:24px;background:#1c1c1c;color:#ffd479;
  border:1px solid #383838;border-radius:6px;text-align:center;font-size:11px;outline:none;
  font-variant-numeric:tabular-nums;padding:0 2px}
.k2-num:hover{border-color:#4a6f8a}
.k2-switch{flex:0 0 34px;width:34px;height:18px;border-radius:9px;border:1px solid #3a3a3a;
  background:#2a2a2a;position:relative;cursor:pointer;padding:0;transition:background .12s,border-color .12s}
.k2-switch .k2-knob{position:absolute;top:1px;left:1px;width:14px;height:14px;border-radius:50%;
  background:#8a8a8a;transition:left .12s,background .12s}
.k2-switch.on{background:#24603c;border-color:#3c8f5c}
.k2-switch.on .k2-knob{left:17px;background:#6ef2a4}
.k2-row.is-off .k2-select,.k2-row.is-off .k2-num,.k2-row.is-off .k2-combo-input{opacity:.4}
.k2-row.is-off .k2-badge{background:#3a3a3a;color:#888}
.k2-btn{height:20px;min-width:22px;padding:0 7px;border-radius:5px;cursor:pointer;
  background:#242424;color:#cfd8dc;border:1px solid #3a3a3a;font-size:11px;line-height:1}
.k2-btn:hover{border-color:#4a6f8a;color:#fff}
.k2-btn:disabled{opacity:.35;cursor:default}
.k2-foot{display:flex;align-items:center;gap:6px;padding-top:1px}
.k2-count{font-size:10px;color:#777;font-variant-numeric:tabular-nums}
.k2-textarea{width:100%;box-sizing:border-box;background:#1c1c1c;color:#e6e6e6;
  border:1px solid #383838;border-radius:6px;padding:5px 6px;font-size:11px;line-height:1.45;
  outline:none;font-family:inherit}
.k2-textarea:hover{border-color:#4a6f8a}
.k2-textarea.pos{flex:1 1 auto;min-height:96px;height:auto;resize:none}
.k2-textarea.neg{flex:0 0 46px;height:46px;min-height:46px;max-height:46px;resize:none}
.k2-hint{font-size:10px;color:#7f9aa8;font-variant-numeric:tabular-nums;width:fit-content}
.k2-group{display:flex;align-items:center;gap:6px}
.k2-group .k2-select{flex:1 1 0;min-width:0}
.k2-group .k2-num{flex:0 0 72px;width:72px}
.k2-tail .k2-label{min-width:0;white-space:nowrap}
.k2-tail .k2-num{flex:0 0 52px;width:52px;text-align:center}
.k2-tail .k2-select{flex:1 1 0;min-width:0}
.k2-fold-head{display:flex;align-items:center;gap:6px;height:22px}
.k2-fold-title{font-size:10px;letter-spacing:.14em;color:#7fd4ff;font-weight:700}
.k2-fold-hint{font-size:10px;color:#777;flex:1 1 auto;overflow:hidden;text-overflow:ellipsis;white-space:nowrap}
.k2-fold-body{display:flex;flex-direction:column;gap:5px}
.k2-fold-body.is-collapsed{display:none}
.k2-fold-row{display:flex;align-items:center;gap:5px;height:26px}
.k2-fold-row .k2-label{min-width:0;white-space:nowrap}
.k2-fold-row .k2-num{flex:0 0 62px;width:62px}
.k2-fold-row .k2-select{flex:1 1 0;min-width:0}
.k2-preset{padding:6px 9px}
.k2-preset .k2-label{color:#7fd4ff;font-weight:700}
.k2-preset .k2-count{font-size:10px;color:#777;flex:0 0 auto}
.k2-preset-trigger{display:flex;align-items:center;justify-content:space-between;gap:6px;cursor:pointer;text-align:left;box-sizing:border-box;font-family:inherit;overflow:hidden}
.k2-preset-trigger-text{flex:1 1 auto;min-width:0;overflow:hidden;text-overflow:ellipsis;white-space:nowrap;color:#e2e2e2;font-size:11px}
.k2-preset-caret{flex:0 0 auto;color:#8aa;font-size:9px;line-height:1}
.k2-preset-menu{position:fixed;z-index:120000;background:#1b1b1b;border:1px solid #3d5a6c;border-radius:8px;
  box-shadow:0 8px 24px rgba(0,0,0,.6);overflow-y:auto;padding:5px;box-sizing:border-box;
  font-size:11px;line-height:1.5;color:#dcdcdc;font-family:inherit}
.k2-preset-sep{height:1px;background:#2c2c2c;margin:4px 2px}
.k2-preset-item{padding:5px 8px;border-radius:5px;cursor:pointer;white-space:nowrap;overflow:hidden;text-overflow:ellipsis}
.k2-preset-item:hover{background:#264a5e;color:#fff}
.k2-preset-item.is-active{background:#3d3113;color:#ffd479;font-weight:700}
.k2-preset-sub{padding-left:22px;color:#c8c8c8}
.k2-folder-head{display:flex;align-items:center;gap:5px;padding:5px 7px;border-radius:5px;cursor:pointer;color:#7fd4ff}
.k2-folder-head:hover{background:#1f3a4a;color:#bfe9ff}
.k2-folder-arrow{flex:0 0 10px;width:10px;font-size:9px;color:#7f9aa8;text-align:center}
.k2-folder-icon{flex:0 0 auto;font-size:11px}
.k2-folder-name{flex:1 1 auto;min-width:0;overflow:hidden;text-overflow:ellipsis;white-space:nowrap;font-weight:700}
.k2-folder-count{flex:0 0 auto;min-width:18px;padding:0 5px;height:16px;line-height:16px;border-radius:8px;
  background:#243f4f;color:#a9d8ee;font-size:9px;text-align:center;font-variant-numeric:tabular-nums}
.k2-folder-items{display:flex;flex-direction:column;gap:1px;margin:1px 0 3px 12px;padding-left:6px;border-left:1px solid #2f3f48}
.k2-folder-empty{padding:4px 8px;color:#7f8a90;font-size:10px}
.k2-rec{display:flex;align-items:center;gap:6px;height:22px;padding:0 7px;box-sizing:border-box;flex:0 0 22px;
  background:#221d10;border:1px solid #4d3f1b;border-radius:6px;overflow:hidden}
.k2-rec-tag{flex:0 0 auto;font-size:9px;font-weight:700;letter-spacing:.08em;color:#ffd479;
  background:#3d3113;border-radius:4px;padding:1px 4px;line-height:1.3;white-space:nowrap}
.k2-rec-text{flex:1 1 auto;min-width:0;font-size:10px;color:#ffd479;font-variant-numeric:tabular-nums;
  overflow:hidden;text-overflow:ellipsis;white-space:nowrap}
.k2-rec.is-empty{background:transparent;border-color:#2f2f2f}
.k2-rec.is-empty .k2-rec-tag{display:none}
.k2-rec.is-empty .k2-rec-text{color:#6f6f6f}
.k2-toast{position:fixed;top:70px;right:16px;width:300px;max-width:calc(100vw - 32px);z-index:200000;
  background:#1b1b1b;border:1px solid #6b5620;border-radius:10px;padding:10px 12px;box-sizing:border-box;
  box-shadow:0 10px 28px rgba(0,0,0,.6);color:#dcdcdc;font-size:11px;line-height:1.5;
  display:flex;flex-direction:column;gap:6px;animation:k2ToastIn .16s ease-out}
@keyframes k2ToastIn{from{opacity:0;transform:translateY(-6px)}to{opacity:1;transform:none}}
.k2-toast-head{display:flex;align-items:center;gap:6px}
.k2-toast-title{flex:1 1 auto;font-size:12px;font-weight:700;color:#ffd479;letter-spacing:.04em}
.k2-toast-close{flex:0 0 20px;width:20px;height:20px;padding:0;border-radius:5px;cursor:pointer;
  background:#2a2a2a;color:#bbb;border:1px solid #3a3a3a;font-size:13px;line-height:1}
.k2-toast-close:hover{border-color:#8a6f2a;color:#ffd479}
.k2-toast-text{color:#a9a9a9}
.k2-toast-list{display:flex;flex-direction:column;gap:2px;max-height:150px;overflow-y:auto;
  background:#151515;border:1px solid #2f2f2f;border-radius:6px;padding:5px 7px}
.k2-toast-item{color:#ffd479;font-size:10px;word-break:break-all;font-variant-numeric:tabular-nums}
.k2-toast-foot{display:flex;justify-content:flex-end}
.k2-toast-ok{height:22px;padding:0 12px;border-radius:6px;cursor:pointer;font-size:11px;
  background:#332a12;color:#ffd479;border:1px solid #5a4a20}
.k2-toast-ok:hover{background:#3d3113;border-color:#8a6f2a}
`;
    document.head.append(style);
}

/* ------------------- 加载器：可搜索的 LoRA 选择框 ------------------- */

const COMBO_MAX_SHOW = 300;     // 结果列表最多渲染多少项
const COMBO_MAX_HEIGHT = 260;   // 结果列表最大高度（px）

/** 只取文件名部分用于输入框回显（目录不显示，完整路径放在悬浮提示里） */
function shortLoraName(value) {
    const text = String(value ?? "");
    if (!text || text === "无") return "";
    const parts = text.split(/[\\/]/).filter(Boolean);
    return parts.length ? parts[parts.length - 1] : text;
}

function escapeRegExp(text) {
    return text.replace(/[.*+?^${}()|[\]\\]/g, "\\$&");
}

/**
 * 可搜索的 LoRA 选择框：
 * 点输入框 → 弹出全部 LoRA → 直接打字筛选（空格分词，全部命中才保留）→
 * 点一下或回车即写入；Esc 收起恢复原值。
 * 结果列表挂在 body 上（position:fixed），不会被节点面板裁掉。
 */
function createLoraCombo({ getCandidates, getValue, onPick }) {
    const wrap = el("div", "k2-combo");
    const input = document.createElement("input");
    input.className = "k2-combo-input";
    input.type = "text";
    input.spellcheck = false;
    input.autocomplete = "off";
    input.placeholder = "点此搜索 LoRA，输入关键字…";
    wrap.append(input, el("span", "k2-combo-caret", "▾"));

    const list = el("div", "k2-combo-list");
    list.style.display = "none";
    document.body.append(list);

    let open = false;
    let shown = [];
    let active = -1;
    let truncated = 0;

    function render() {
        const tokens = input.value.trim().toLowerCase().split(/\s+/).filter(Boolean);
        const all = (getCandidates?.() || []).map((value) => String(value));
        let matched = tokens.length
            ? all.filter((value) => {
                const low = value.toLowerCase();
                return tokens.every((token) => low.includes(token));
            })
            : all.slice();
        truncated = Math.max(0, matched.length - COMBO_MAX_SHOW);
        if (truncated) matched = matched.slice(0, COMBO_MAX_SHOW);
        shown = matched;
        active = shown.length ? 0 : -1;

        list.innerHTML = "";
        if (!shown.length) {
            list.append(el("div", "k2-combo-empty", "没有匹配的 LoRA，换个关键字试试"));
            return;
        }
        const matcher = tokens.length
            ? new RegExp("(" + tokens.map(escapeRegExp).join("|") + ")", "ig")
            : null;
        const frag = document.createDocumentFragment();
        shown.forEach((value, idx) => {
            const item = el("div", "k2-combo-item");
            item.title = value;
            if (idx === active) item.classList.add("active");
            if (matcher) {
                matcher.lastIndex = 0;
                for (const part of value.split(matcher)) {
                    if (!part) continue;
                    if (tokens.includes(part.toLowerCase())) {
                        const mark = document.createElement("mark");
                        mark.textContent = part;
                        item.append(mark);
                    } else {
                        item.append(document.createTextNode(part));
                    }
                }
            } else {
                item.textContent = value;
            }
            item.addEventListener("pointerdown", (event) => event.preventDefault());
            item.addEventListener("click", (event) => {
                event.preventDefault();
                event.stopPropagation();
                choose(value);
            });
            item.addEventListener("mousemove", () => { if (active !== idx) setActive(idx, false); });
            frag.append(item);
        });
        list.append(frag);
        if (truncated) {
            list.append(el("div", "k2-combo-meta", `仅显示前 ${COMBO_MAX_SHOW} 项，还有 ${truncated} 项，继续输入关键字缩小范围`));
        }
    }

    function setActive(idx, scroll) {
        if (!shown.length) return;
        active = (idx + shown.length) % shown.length;
        const items = list.querySelectorAll(".k2-combo-item");
        items.forEach((node, i) => node.classList.toggle("active", i === active));
        if (scroll && items[active]) items[active].scrollIntoView({ block: "nearest" });
    }

    function position() {
        const rect = input.getBoundingClientRect();
        const width = Math.max(rect.width, 260);
        let left = rect.left;
        if (left + width > window.innerWidth - 8) left = Math.max(8, window.innerWidth - width - 8);
        list.style.left = `${left}px`;
        list.style.width = `${width}px`;
        const below = window.innerHeight - rect.bottom - 8;
        const above = rect.top - 8;
        if (below < 150 && above > below) {
            const height = Math.min(COMBO_MAX_HEIGHT, Math.max(120, above));
            list.style.maxHeight = `${height}px`;
            list.style.top = `${Math.max(8, rect.top - height - 4)}px`;
        } else {
            list.style.maxHeight = `${Math.min(COMBO_MAX_HEIGHT, Math.max(120, below))}px`;
            list.style.top = `${rect.bottom + 4}px`;
        }
    }

    function refreshDisplay() {
        const value = String(getValue?.() ?? "");
        const short = shortLoraName(value);
        input.value = short;
        input.title = short ? value : "点击搜索 LoRA";
    }

    function openList(keepText = false) {
        if (open) return;
        open = true;
        if (!keepText) input.value = "";
        render();
        list.style.display = "";
        position();
        document.addEventListener("pointerdown", onDocDown, true);
        window.addEventListener("resize", close, true);
        window.addEventListener("wheel", onWheel, true);
    }

    function close() {
        if (!open) return;
        open = false;
        list.style.display = "none";
        document.removeEventListener("pointerdown", onDocDown, true);
        window.removeEventListener("resize", close, true);
        window.removeEventListener("wheel", onWheel, true);
        refreshDisplay();
    }

    function onDocDown(event) {
        if (wrap.contains(event.target) || list.contains(event.target)) return;
        close();
    }

    function onWheel(event) {
        if (list.contains(event.target)) return;   // 列表内滚动正常滚列表
        close();                                   // 画布缩放 / 别处滚轮 → 收起
    }

    function choose(value) {
        close();
        onPick?.(value);
        refreshDisplay();
        if (document.activeElement === input) input.blur();
    }

    input.addEventListener("pointerdown", (event) => event.stopPropagation());
    input.addEventListener("focus", () => openList());
    input.addEventListener("click", () => { if (!open) openList(); });
    input.addEventListener("input", () => {
        if (!open) openList(true);
        render();
        position();
    });
    input.addEventListener("keydown", (event) => {
        event.stopPropagation();   // 别让画布快捷键抢走按键
        if (event.key === "ArrowDown") {
            event.preventDefault();
            setActive(active + 1, true);
        } else if (event.key === "ArrowUp") {
            event.preventDefault();
            setActive(active - 1, true);
        } else if (event.key === "Enter") {
            event.preventDefault();
            const value = shown[active] ?? shown[0];
            if (value != null) choose(value);
        } else if (event.key === "Escape") {
            event.preventDefault();
            if (open) close();
            else input.blur();
        } else if (event.key === "Tab") {
            close();
        }
    });
    input.addEventListener("blur", () => {
        // 点选项时 pointerdown 已阻止默认行为，不会提前失焦；这里兜底延迟收起
        setTimeout(() => { if (open && document.activeElement !== input) close(); }, 120);
    });

    refreshDisplay();
    return {
        wrap,
        input,
        /** 外部值变化（预设、清空、载入工作流）后回显；打开状态不打扰正在输入的文字 */
        setValue: () => { if (!open) refreshDisplay(); },
        isOpen: () => open,
    };
}

/* ------------------------- 加载器：LoRA 行（可增删） ------------------------- */

function buildLoraPanel(node, onManual) {
    const panel = el("div", "k2-panel");
    const head = el("div", "k2-head");
    const clearBtn = el("button", "k2-btn", "清空");
    clearBtn.type = "button";
    head.append(
        el("span", "k2-head-title", "LORA"),
        el("span", "k2-head-hint", "点选择框直接打字搜索"),
        clearBtn,
    );
    panel.append(head);

    const rowsHost = el("div", "k2-panel");
    rowsHost.style.padding = "0";
    rowsHost.style.gap = "5px";
    panel.append(rowsHost);

    const foot = el("div", "k2-foot");
    const minus = el("button", "k2-btn", "－");
    const plus = el("button", "k2-btn", "＋");
    const count = el("span", "k2-count", "");
    minus.type = "button";
    plus.type = "button";
    minus.title = "减少一行 LoRA";
    plus.title = "增加一行 LoRA（最多 9 行）";
    foot.append(minus, plus, count);
    panel.append(foot);

    const rows = [];
    for (let index = 1; index <= SLOT_COUNT; index += 1) {
        const row = el("div", "k2-row");
        const badge = el("span", "k2-badge", String(index));
        const combo = createLoraCombo({
            getCandidates: () => comboValues(widgetOf(node, `LoRA_${index}`)),
            getValue: () => String(widgetOf(node, `LoRA_${index}`)?.value ?? "无"),
            onPick: (value) => {
                setWidgetValue(node, `LoRA_${index}`, value);
                const name = String(widgetOf(node, `LoRA_${index}`)?.value ?? "无");
                // 选了具体 LoRA 但开关还是关的，直接帮用户打开，省一步
                if (name !== "无" && name !== "" && !widgetOf(node, `LoRA_${index}_启用`)?.value) {
                    setWidgetValue(node, `LoRA_${index}_启用`, true);
                }
                const target = rows.find((item) => item.index === index);
                if (target) paint(target);
                onManual?.();   // 手动改动 → 预设回到「手动调整」
            },
        });
        const num = document.createElement("input");
        num.className = "k2-num";
        num.type = "number";
        num.step = "0.01";
        num.min = "-100";
        num.max = "100";
        num.title = "LoRA 强度";
        const toggle = document.createElement("button");
        toggle.className = "k2-switch";
        toggle.type = "button";
        toggle.append(el("span", "k2-knob"));
        row.append(badge, combo.wrap, num, toggle);
        rowsHost.append(row);
        rows.push({ index, row, combo, num, toggle });
    }

    const nameWidget = (index) => widgetOf(node, `LoRA_${index}`);
    const strengthWidget = (index) => widgetOf(node, `LoRA_${index}_强度`);
    const enableWidget = (index) => widgetOf(node, `LoRA_${index}_启用`);

    let visible = DEFAULT_ROWS;

    function paint(row) {
        const name = String(nameWidget(row.index)?.value ?? "");
        const enabled = !!enableWidget(row.index)?.value;
        const usable = name !== "" && name !== "无";
        row.toggle.classList.toggle("on", enabled && usable);
        row.row.classList.toggle("is-off", !enabled || !usable);
        row.toggle.title = enabled ? "点击关闭这一路 LoRA" : "点击启用这一路 LoRA";
        row.row.style.display = row.index <= visible ? "" : "none";
    }

    function paintAll() {
        for (const row of rows) paint(row);
        count.textContent = `${visible}/${SLOT_COUNT}`;
        minus.disabled = visible <= 1;
        plus.disabled = visible >= SLOT_COUNT;
        rowsHost.style.display = "";
    }

    function storeRows() {
        node.properties = node.properties || {};
        node.properties.imgLoraRows = visible;
    }

    function setVisible(next) {
        const target = Math.max(1, Math.min(SLOT_COUNT, next));
        // 收起的行必须关掉，否则看不见的 LoRA 还在后台生效
        for (let index = target + 1; index <= SLOT_COUNT; index += 1) {
            if (enableWidget(index)?.value) setWidgetValue(node, `LoRA_${index}_启用`, false);
        }
        visible = target;
        storeRows();
        paintAll();
        fitNode(node, panelHeight());
        refreshLayout(node);
    }

    function panelHeight() {
        return 16 + 18 + visible * 31 + 26;
    }

    function sync() {
        for (const row of rows) {
            const widget = nameWidget(row.index);
            const nameValue = String(widget?.value ?? "无");
            row.combo.setValue();          // 回显当前 LoRA（打开搜索时不打扰输入）
            const strength = Number(strengthWidget(row.index)?.value ?? 1);
            row.num.value = String(Number.isFinite(strength) ? strength : 1);
            paint(row);
        }
        count.textContent = `${visible}/${SLOT_COUNT}`;
        minus.disabled = visible <= 1;
        plus.disabled = visible >= SLOT_COUNT;
    }

    /** 载入工作流后：展开到已填 LoRA 的行数，最少 DEFAULT_ROWS 行。 */
    function restoreRows(preferred) {
        let filled = 0;
        for (const row of rows) {
            const name = String(nameWidget(row.index)?.value ?? "");
            if (name && name !== "无") filled = row.index;
        }
        const saved = Number(preferred ?? node.properties?.imgLoraRows ?? 0);
        const want = Math.max(1, Math.min(SLOT_COUNT, Math.max(filled, saved || DEFAULT_ROWS)));
        visible = want;
        storeRows();
        sync();
        paintAll();
    }

    for (const row of rows) {
        for (const target of [row.num, row.toggle]) {
            target.addEventListener("pointerdown", (event) => event.stopPropagation());
        }
        row.num.addEventListener("change", () => {
            const value = Number(row.num.value);
            if (!Number.isFinite(value)) {
                row.num.value = String(strengthWidget(row.index)?.value ?? 1);
                return;
            }
            setWidgetValue(node, `LoRA_${row.index}_强度`, value);
            onManual?.();
        });
        row.toggle.addEventListener("click", (event) => {
            event.preventDefault();
            setWidgetValue(node, `LoRA_${row.index}_启用`, !enableWidget(row.index)?.value);
            paint(row);
            onManual?.();
        });
    }

    plus.addEventListener("click", () => setVisible(visible + 1));
    minus.addEventListener("click", () => {
        setVisible(visible - 1);
        onManual?.();      // 减行会关掉收起的 LoRA，视为手动改动
    });
    clearBtn.addEventListener("click", () => {
        for (const row of rows) {
            setWidgetValue(node, `LoRA_${row.index}`, "无");
            setWidgetValue(node, `LoRA_${row.index}_强度`, 1.0);
            setWidgetValue(node, `LoRA_${row.index}_启用`, false);
        }
        setVisible(DEFAULT_ROWS);
        sync();
        onManual?.();
    });

    return { panel, sync, restoreRows, panelHeight, setVisible, getVisible: () => visible };
}

/* ---------------- 加载器：预设风格栏（节点最顶端） ---------------- */

/**
 * 在 ComfyUI 当前可用文件列表里挑出预设要用的文件：
 * 1) 完整路径精确匹配 → 2) 忽略大小写 → 3) 只按文件名匹配（自动兼容用户把模型放在
 *    models 根目录 / 自建子文件夹 / 别人自定义文件夹的情况）。
 * wanted 可以是单个字符串或备选文件名数组；都没有匹配返回 null。
 */
function pickModelCandidate(candidates, wanted) {
    const list = (Array.isArray(wanted) ? wanted : [wanted]).map(String).filter(Boolean);
    if (!list.length || !candidates?.length) return null;
    // 1) 完整路径精确匹配
    for (const w of list) {
        if (candidates.includes(w)) return w;
    }
    // 2) 忽略大小写完整路径匹配
    const lowerMap = new Map(candidates.map((c) => [String(c).toLowerCase(), c]));
    for (const w of list) {
        const hit = lowerMap.get(w.toLowerCase());
        if (hit) return hit;
    }
    // 3) 只按文件名匹配（不区分目录；同名多份时优先目录名一致的）
    const base = (value) => String(value || "").split(/[\\/]/).pop().toLowerCase();
    const dir = (value) => {
        const parts = String(value || "").split(/[\\/]/);
        return parts.length > 1 ? parts[0].toLowerCase() : "";
    };
    for (const w of list) {
        const bw = base(w);
        if (!bw) continue;
        const hits = candidates.filter((c) => base(c) === bw);
        if (!hits.length) continue;
        const wantDir = dir(w);
        const sameDir = wantDir
            ? hits.find((c) => dir(c) === wantDir)
            : null;
        return sameDir || hits[0];
    }
    return null;
}

let _k2ToastEl = null;

/** 套用预设时有模型没扫描到：右上角弹出可关闭的小提示窗（不遮挡画布中心，可手动关闭） */
function showMissingModelsToast(presetName, missing) {
    if (!missing?.length) return;
    try { if (_k2ToastEl) _k2ToastEl.remove(); } catch (error) { /* 忽略 */ }
    const wrap = el("div", "k2-toast");
    wrap.setAttribute("role", "alert");

    const head = el("div", "k2-toast-head");
    const title = el("span", "k2-toast-title", "未扫描到这些模型");
    const close = document.createElement("button");
    close.className = "k2-toast-close";
    close.type = "button";
    close.textContent = "×";
    close.title = "关闭提示";
    close.setAttribute("aria-label", "关闭提示");
    head.append(title, close);

    const tip = el("div", "k2-toast-text",
        `预设「${presetName}」缺少以下模型，请自行下载后放入 ComfyUI 的 models 对应文件夹（主模型→diffusion_models，文本编码器→text_encoders，VAE→vae，LoRA→loras）：`);
    const list = el("div", "k2-toast-list");
    for (const item of missing) {
        list.append(el("div", "k2-toast-item", `${item.label}：${item.names.join(" / ")}`));
    }

    const foot = el("div", "k2-toast-foot");
    const ok = document.createElement("button");
    ok.className = "k2-toast-ok";
    ok.type = "button";
    ok.textContent = "关闭";
    foot.append(ok);

    const dismiss = () => {
        wrap.remove();
        if (_k2ToastEl === wrap) _k2ToastEl = null;
    };
    close.addEventListener("click", dismiss);
    ok.addEventListener("click", dismiss);
    wrap.addEventListener("pointerdown", (event) => event.stopPropagation());
    wrap.addEventListener("wheel", (event) => event.stopPropagation());

    wrap.append(head, tip, list, foot);
    document.body.append(wrap);
    _k2ToastEl = wrap;
}

/** 沿输出连线向下游逐级找指定类型的节点（加载器 → 提示词与尺寸 → 采样器） */
function downstreamNodesByType(startNode, targetType) {
    const graph = startNode?.graph;
    if (!graph) return [];
    let links = [];
    try {
        const raw = graph.links;
        if (raw instanceof Map) links = Array.from(raw.values());
        else if (Array.isArray(raw)) links = raw;
        else if (raw && typeof raw === "object") links = Object.values(raw);
    } catch (error) { return []; }
    if (!links.length) return [];

    const found = [];
    const seen = new Set([startNode]);
    const queue = [startNode];
    while (queue.length) {
        const cur = queue.shift();
        for (const link of links) {
            if (!link || link.origin_id !== cur.id) continue;
            const to = graphNodeById(graph, link.target_id);
            if (!to || seen.has(to)) continue;
            seen.add(to);
            if (to.type === targetType) found.push(to);
            queue.push(to);
        }
    }
    return found;
}

/** 模型默认模板：点选默认文生图预设时，把推荐步数 / CFG / 采样器 / 调度器写到下游采样器节点；
 *  模板里额外写了 resolution / multiple 时（如 MOSS）才同步改提示词节点。 */
function applyModelTemplate(loaderNode, template) {
    if (!template) return;
    let changed = 0;
    const set = (target, name, value) => {
        if (value === undefined || value === null || value === "") return;
        const widget = widgetOf(target, name);
        if (!widget) return;
        const options = comboValues(widget);
        if (options.length && !options.map(String).includes(String(value))) return;
        setWidgetValue(target, name, value);
        changed += 1;
    };
    for (const sampler of downstreamNodesByType(loaderNode, SAMPLER_CLASS)) {
        set(sampler, "步数", template.steps);
        set(sampler, "CFG", template.cfg);
        set(sampler, "采样器", template.sampler);
        set(sampler, "调度器", template.scheduler);
    }
    for (const promptNode of downstreamNodesByType(loaderNode, PROMPT_CLASS)) {
        if (template.resolution) {
            const resWidget = widgetOf(promptNode, "分辨率");
            const options = comboValues(resWidget);
            if (resWidget && (!options.length || options.includes(String(template.resolution)))) {
                setWidgetValue(promptNode, "分辨率", String(template.resolution));
                changed += 1;
            }
        }
        if (template.multiple !== undefined && template.multiple !== null) {
            if (widgetOf(promptNode, "倍数")) {
                setWidgetValue(promptNode, "倍数", template.multiple);
                changed += 1;
            }
        }
    }
    if (changed) {
        console.log(`[AICG3D-Image] 已套用默认模板：步数 ${template.steps} / CFG ${template.cfg} / ${template.sampler} / ${template.scheduler}`);
    }
}

function buildPresetPanel(node, built) {
    const panel = el("div", "k2-panel k2-preset");
    const row = el("div", "k2-row");
    const label = el("span", "k2-label", "预设风格");
    const trigger = document.createElement("button");
    trigger.type = "button";
    trigger.className = "k2-select k2-preset-trigger";
    trigger.title = "一键套用预设：先换主模型 / 精度 / 文本编码器 / 编码器类型 / VAE，再写好全部 LoRA 与强度；下方文件夹可展开选择模板";
    const triggerText = el("span", "k2-preset-trigger-text", PRESET_MANUAL);
    const caret = el("span", "k2-preset-caret", "▾");
    trigger.append(triggerText, caret);
    const count = el("span", "k2-count", "");
    row.append(label, trigger, count);
    panel.append(row);

    let currentValue = PRESET_MANUAL;
    let applying = false;   // 套用预设的过程中，屏蔽「手动改动」回调
    let menu = null;        // 展开的下拉菜单（挂在 body 上，避免被节点裁切）
    const openFolders = new Set();

    function updateBadge() {
        count.textContent = `${allPresetList().length} 套`;
        count.classList.remove("k2-hint-on");
        count.removeAttribute("title");
    }
    updateBadge();

    function setCurrent(value) {
        currentValue = value || PRESET_MANUAL;
        triggerText.textContent = currentValue;
        trigger.title = currentValue;
    }
    setCurrent(PRESET_MANUAL);

    /** 手动改动（模型三件套或 LoRA）后，把显示回到「无（手动调整）」 */
    function markManual() {
        if (applying) return;
        if (currentValue === PRESET_MANUAL) return;
        setCurrent(PRESET_MANUAL);
        node.properties = node.properties || {};
        node.properties.imgPreset = PRESET_MANUAL;
        updateBadge();
        refreshGraphSamplerHints(node.graph);
    }

    /** 手动改主模型 / 精度 / 文本编码器 / 编码器类型 / VAE，也回到「无（手动调整）」 */
    for (const profile of Object.values(MODEL_PROFILES)) {
        for (const name of Object.keys(profile.widgets)) {
            const widget = widgetOf(node, name);
            if (!widget || widget.__imgPresetHooked) continue;
            widget.__imgPresetHooked = true;
            const original = widget.callback;
            widget.callback = function (...args) {
                const result = original?.apply(this, args);
                try { markManual(); } catch (error) { /* 忽略 */ }
                return result;
            };
        }
    }

    /** 旧存档里存的是不带模型前缀的名字，这里兼容一下 */
    function resolveSaved(saved) {
        if (!saved) return null;
        if (saved === PRESET_MANUAL) return PRESET_MANUAL;
        const hit = findPreset(saved);
        return hit ? presetLabel(hit) : null;
    }

    /** 载入工作流时，按保存的属性显示当前预设（只显示，不重写模型与 LoRA 值） */
    function show() {
        const resolved = resolveSaved(node.properties?.imgPreset);
        if (resolved) {
            setCurrent(resolved);
            updateBadge();
        }
    }

    /** 套用模板里附带的采样器 / 分辨率 / 倍数（如果模板写了这些字段） */
    function applyTemplateExtras(preset) {
        const sampler = { steps: preset.steps, cfg: preset.cfg, sampler: preset.sampler, scheduler: preset.scheduler };
        if (Object.values(sampler).some((v) => v !== undefined && v !== null && v !== "")) {
            for (const samplerNode of downstreamNodesByType(node, SAMPLER_CLASS)) {
                for (const [name, value] of [["步数", sampler.steps], ["CFG", sampler.cfg], ["采样器", sampler.sampler], ["调度器", sampler.scheduler]]) {
                    if (value === undefined || value === null || value === "") continue;
                    const widget = widgetOf(samplerNode, name);
                    if (!widget) continue;
                    const opts = comboValues(widget);
                    if (opts.length && !opts.map(String).includes(String(value))) continue;
                    setWidgetValue(samplerNode, name, value);
                }
            }
        }
        for (const promptNode of downstreamNodesByType(node, PROMPT_CLASS)) {
            if (preset.resolution) {
                const w = widgetOf(promptNode, "分辨率");
                const opts = comboValues(w);
                if (w && (!opts.length || opts.includes(String(preset.resolution)))) setWidgetValue(promptNode, "分辨率", String(preset.resolution));
            }
            if (preset.multiple !== undefined && preset.multiple !== null) {
                if (widgetOf(promptNode, "倍数")) setWidgetValue(promptNode, "倍数", Number(preset.multiple));
            }
        }
    }

    /** 套用预设：先换模型三件套，再把 9 路 LoRA 全部写成预设值 */
    function apply(value) {
        const preset = findPreset(value);
        if (!preset) return;
        applying = true;
        const missing = [];
        const profile = MODEL_PROFILES[preset.model];
        try {
            // 1) 模型档案：主模型 / 精度 / 文本编码器 / 编码器类型 / VAE
            if (profile) {
                for (const [widgetName, rawValue] of Object.entries(profile.widgets)) {
                    const widget = widgetOf(node, widgetName);
                    if (!widget) continue;
                    const candidates = comboValues(widget);
                    // 档案值可以是单个文件名，也可以是备选文件名数组（本机有哪个用哪个）
                    const wanted = Array.isArray(rawValue) ? rawValue.map(String) : [String(rawValue)];
                    // 先按完整路径找，找不到再按文件名在整个 models 目录里自动搜（兼容自建/不同文件夹）
                    const hit = candidates.length ? pickModelCandidate(candidates, wanted) : null;
                    // 本机模型列表里一个都没有：跳过该控件（不报错），并记下来弹提示
                    if (!hit) {
                        console.warn(`[AICG3D-Image] 预设「${presetLabel(preset)}」需要的模型未安装，已跳过 ${widgetName}：${wanted.join(" / ")}`);
                        missing.push({ label: widgetName, names: wanted.map((n) => shortLoraName(n)) });
                        continue;
                    }
                    setWidgetValue(node, widgetName, hit);
                }
            }
            // 2) LoRA 槽位
            let lastUsed = 0;
            for (let index = 1; index <= SLOT_COUNT; index += 1) {
                const slot = preset.loras?.[index - 1];
                if (slot) {
                    const rawName = String(slot[0] ?? "");
                    // 模板里可以写内置别名（如 REALISM），也可以直接写 LoRA 文件名
                    const name = K2_LORAS[rawName] || (/[\\/]|\.safetensors$/i.test(rawName) ? rawName : "");
                    // 本机模型列表里没有的文件跳过，避免后端校验报错；跨文件夹时按文件名自动匹配
                    const loraHit = name ? pickModelCandidate(comboValues(widgetOf(node, `LoRA_${index}`)), [name]) : null;
                    if (loraHit) {
                        setWidgetValue(node, `LoRA_${index}`, loraHit);
                        setWidgetValue(node, `LoRA_${index}_强度`, slot[1]);
                        setWidgetValue(node, `LoRA_${index}_启用`, true);
                        lastUsed = index;
                    } else {
                        if (name) {
                            console.warn(`[AICG3D-Image] 预设「${presetLabel(preset)}」需要的 LoRA 未安装，已跳过 LoRA_${index}：${name}`);
                            missing.push({ label: `LoRA_${index}`, names: [shortLoraName(name)] });
                        }
                        setWidgetValue(node, `LoRA_${index}`, "无");
                        setWidgetValue(node, `LoRA_${index}_启用`, false);
                    }
                } else {
                    setWidgetValue(node, `LoRA_${index}`, "无");
                    setWidgetValue(node, `LoRA_${index}_强度`, 1.0);
                    setWidgetValue(node, `LoRA_${index}_启用`, false);
                }
            }
            // 行数展开到「最后一个启用的槽位 + 1」，最少默认行数
            built.setVisible(Math.max(DEFAULT_ROWS, Math.min(SLOT_COUNT, lastUsed + 1)));
            built.sync();
            node.properties = node.properties || {};
            node.properties.imgPreset = value;
            setCurrent(value);
            updateBadge();
        } finally {
            applying = false;
        }
        refreshLayout(node);
        refreshGraphSamplerHints(node.graph);
        // 默认文生图预设：自动写入该模型的推荐采样参数（Krea2 / Qwen 2.1 / Z-Image / MOSS 四套一致体验）
        const isDefaultPreset = !preset.loras || preset.loras.length === 0;
        if (profile?.template && (isDefaultPreset || preset.model === "MOSS")) {
            try { applyModelTemplate(node, profile.template); } catch (error) { console.error("[AICG3D-Image] 默认模板套用失败", error); }
        }
        // 模板 JSON 里如果自带采样器/分辨率字段，优先级最高，最后覆盖
        applyTemplateExtras(preset);
        if (missing.length) showMissingModelsToast(presetLabel(preset), missing);
    }

    function choose(value) {
        closeMenu();
        if (value === PRESET_MANUAL) {
            setCurrent(PRESET_MANUAL);
            node.properties = node.properties || {};
            node.properties.imgPreset = PRESET_MANUAL;
            updateBadge();
            refreshGraphSamplerHints(node.graph);
            return;
        }
        apply(value);
    }

    function positionMenu() {
        if (!menu) return;
        const rect = trigger.getBoundingClientRect();
        const width = Math.max(280, rect.width);
        const left = Math.max(8, Math.min(window.innerWidth - width - 8, rect.left));
        menu.style.left = `${left}px`;
        menu.style.width = `${width}px`;
        menu.style.top = `${rect.bottom + 4}px`;
        menu.style.maxHeight = `${Math.max(160, Math.min(420, window.innerHeight - rect.bottom - 16))}px`;
    }

    function renderMenu() {
        if (!menu) return;
        menu.innerHTML = "";
        const addItem = (value, text, active, extraClass) => {
            const item = el("div", `k2-preset-item${active ? " is-active" : ""}${extraClass ? ` ${extraClass}` : ""}`, text);
            item.title = text;
            item.addEventListener("click", (event) => {
                event.preventDefault();
                event.stopPropagation();
                choose(value);
            });
            menu.append(item);
        };

        addItem(PRESET_MANUAL, PRESET_MANUAL, currentValue === PRESET_MANUAL);
        menu.append(el("div", "k2-preset-sep"));

        // 顶部 4 套默认模型文生图
        for (const preset of DEFAULT_PRESETS) {
            const value = presetLabel(preset);
            addItem(value, value, currentValue === value);
        }
        menu.append(el("div", "k2-preset-sep"));

        // 4 个模板文件夹（默认折叠，点开才显示里面的模板，避免下拉太长）
        for (const folder of PRESET_FOLDERS) {
            const presets = folder.presets || [];
            const open = openFolders.has(folder.name);
            const head = el("div", `k2-folder-head${open ? " is-open" : ""}`);
            head.append(
                el("span", "k2-folder-arrow", open ? "▾" : "▸"),
                el("span", "k2-folder-icon", "📁"),
                el("span", "k2-folder-name", folder.title || folder.name),
                el("span", "k2-folder-count", `${presets.length}`),
            );
            head.addEventListener("click", (event) => {
                event.preventDefault();
                event.stopPropagation();
                if (openFolders.has(folder.name)) openFolders.delete(folder.name);
                else openFolders.add(folder.name);
                renderMenu();
            });
            menu.append(head);
            if (open) {
                const box = el("div", "k2-folder-items");
                if (!presets.length) {
                    box.append(el("div", "k2-folder-empty", `空 · 把模板 JSON 放进 presets/${folder.name}`));
                } else {
                    for (const preset of presets) {
                        const value = presetLabel(preset);
                        const item = el("div", `k2-preset-item k2-preset-sub${currentValue === value ? " is-active" : ""}`, preset.label || value);
                        item.title = `模板文件：presets/${preset.source || `${folder.name}/`}`;
                        item.addEventListener("click", (event) => {
                            event.preventDefault();
                            event.stopPropagation();
                            choose(value);
                        });
                        box.append(item);
                    }
                }
                menu.append(box);
            }
        }
    }

    function onDocPointerDown(event) {
        if (!menu) return;
        if (menu.contains(event.target) || trigger.contains(event.target)) return;
        closeMenu();
    }
    function onDocKeyDown(event) {
        if (event.key === "Escape") closeMenu();
    }
    function onWindowMove() { closeMenu(); }

    function closeMenu() {
        if (!menu) return;
        document.removeEventListener("pointerdown", onDocPointerDown, true);
        document.removeEventListener("keydown", onDocKeyDown, true);
        window.removeEventListener("resize", onWindowMove);
        window.removeEventListener("blur", onWindowMove);
        menu.remove();
        menu = null;
    }

    function openMenu() {
        closeMenu();
        menu = el("div", "k2-preset-menu");
        menu.addEventListener("pointerdown", (event) => event.stopPropagation());
        menu.addEventListener("wheel", (event) => event.stopPropagation());
        document.body.append(menu);
        positionMenu();
        renderMenu();
        document.addEventListener("pointerdown", onDocPointerDown, true);
        document.addEventListener("keydown", onDocKeyDown, true);
        window.addEventListener("resize", onWindowMove);
        window.addEventListener("blur", onWindowMove);
        // 每次打开菜单实时扫描文件夹：新拖进去的模板 JSON 不用重启就能出现
        refreshPresetFolders().then(() => {
            updateBadge();
            if (menu) { positionMenu(); renderMenu(); }
            try { show(); } catch (error) { /* 忽略 */ }
        });
    }

    trigger.addEventListener("pointerdown", (event) => event.stopPropagation());
    trigger.addEventListener("click", (event) => {
        event.preventDefault();
        event.stopPropagation();
        if (menu) closeMenu();
        else openMenu();
    });

    refreshPresetFolders().then(() => {
        updateBadge();
        try { show(); } catch (error) { /* 忽略 */ }
    });

    return { panel, select: trigger, show, markManual };
}

function installLoader(nodeType, nodeData) {
    if (nodeData?.name !== LOADER_CLASS) return;
    if (nodeType.prototype.__k2LoaderInstalled) return;
    nodeType.prototype.__k2LoaderInstalled = true;

    const hiddenNames = [];
    for (let index = 1; index <= SLOT_COUNT; index += 1) {
        hiddenNames.push(`LoRA_${index}`, `LoRA_${index}_强度`, `LoRA_${index}_启用`);
    }
    autoHideWidgets(nodeType, hiddenNames);

    const setup = (node) => {
        if (!node || node.__k2LoaderSetup || typeof node.addDOMWidget !== "function") return;

        const missing = hiddenNames.filter((name) => !widgetOf(node, name));
        if (missing.length) {
            node.__k2LoaderSetup = true;
            console.warn(`[AICG3D-Image] 加载器面板已跳过：缺少控件 ${missing.join("、")}`);
            return;
        }

        let presetBuilt = null;
        const markManual = () => { try { presetBuilt?.markManual(); } catch (error) { /* 忽略 */ } };

        let built;
        try {
            built = buildLoraPanel(node, markManual);
        } catch (error) {
            console.error("[AICG3D-Image] LoRA 面板构建失败", error);
            return;
        }

        try {
            presetBuilt = buildPresetPanel(node, built);
        } catch (error) {
            console.error("[AICG3D-Image] 预设面板构建失败", error);
            presetBuilt = null;
        }

        let domWidget = null;
        try {
            domWidget = node.addDOMWidget("k2_lora_panel", "k2_lora_panel", built.panel, {
                serialize: false,
                getMinHeight: () => built.panelHeight(),
            });
        } catch (error) {
            console.error("[AICG3D-Image] LoRA 面板挂载失败", error);
        }
        if (!domWidget) return;

        // 预设风格栏：固定高度，挂到节点最顶端（排在所有原生控件之前）
        let presetWidget = null;
        if (presetBuilt) {
            try {
                presetWidget = node.addDOMWidget("k2_preset_bar", "k2_preset_bar", presetBuilt.panel, {
                    serialize: false,
                    getMinHeight: () => PRESET_H,
                    getMaxHeight: () => PRESET_H,
                });
                presetWidget.serialize = false;
                presetWidget.computeLayoutSize = () => ({
                    minHeight: PRESET_H,
                    maxHeight: PRESET_H,
                    minWidth: 0,
                });
                presetWidget.hidden = false;
                presetWidget.type = "k2_preset_bar";
                const list = node.widgets;
                if (Array.isArray(list)) {
                    const at = list.indexOf(presetWidget);
                    if (at > 0) list.splice(at, 1);
                    if (at !== 0) list.unshift(presetWidget);
                }
            } catch (error) {
                console.error("[AICG3D-Image] 预设面板挂载失败", error);
                presetWidget = null;
            }
        }

        domWidget.serialize = false;
        domWidget.computeLayoutSize = () => ({
            minHeight: built.panelHeight(), maxHeight: undefined, minWidth: 0,
        });

        for (const name of hiddenNames) hideWidget(widgetOf(node, name));
        refreshLayout(node);
        domWidget.hidden = false;
        domWidget.type = "k2_lora_panel";

        node.__k2LoaderSetup = true;
        node.__k2LoaderPanel = built.panel;
        node.__k2LoaderSync = built.sync;
        node.__k2LoaderRestore = built.restoreRows;
        node.__k2PresetShow = presetBuilt ? presetBuilt.show : null;
        built.restoreRows();
        presetBuilt?.show();

        for (const delay of [0, 300, 1200]) {
            setTimeout(() => {
                try {
                    if (node.__k2LoaderPanel && !node.widgets?.includes(domWidget)) {
                        node.widgets.push(domWidget);
                    }
                    if (presetWidget && !node.widgets?.includes(presetWidget)) {
                        node.widgets.unshift(presetWidget);
                    }
                    built.sync();
                    presetBuilt?.show();
                    fitNode(node, built.panelHeight() + PRESET_H + 170);
                } catch (error) {
                    console.error("[AICG3D-Image]", error);
                }
            }, delay);
        }
    };

    const chain = (name, after) => {
        const original = nodeType.prototype[name];
        nodeType.prototype[name] = function (...args) {
            const result = original?.apply(this, args);
            try { after(this, args); } catch (error) { console.error("[AICG3D-Image]", error); }
            return result;
        };
    };

    chain("onNodeCreated", (node) => setup(node));
    chain("onAdded", (node) => setup(node));
    chain("onConfigure", (node, args) => {
        setup(node);
        for (const delay of [0, 200, 800]) {
            setTimeout(() => {
                try {
                    migrateLegacySlots(node);
                    node.__k2LoaderRestore?.(args?.[0]?.properties?.imgLoraRows);
                    node.__k2PresetShow?.();
                } catch (error) {
                    console.error("[AICG3D-Image]", error);
                }
            }, delay);
        }
    });
}

/** 旧存档没写「启用」值时，把已经选了 LoRA 的槽位自动打开。 */
function migrateLegacySlots(node) {
    for (let index = 1; index <= SLOT_COUNT; index += 1) {
        const name = String(widgetOf(node, `LoRA_${index}`)?.value ?? "");
        if (!name || name === "无") continue;
        if (widgetOf(node, `LoRA_${index}_启用`)?.value) continue;
        setWidgetValue(node, `LoRA_${index}_启用`, true);
    }
}

/* ------------------- 提示词节点：整块面板（可控制高度） ------------------- */

function calcSize(resolution, aspect, width, height, multiple = 32) {
    const m = Math.max(8, Math.round(Number(multiple) || 32));
    const align = (value) => Math.max(m, Math.floor(value / m + 0.5) * m);
    if (resolution === "自定义") return [align(width), align(height)];
    const pair = ASPECTS[aspect] || [1, 1];
    const area = RES_AREA[resolution] || 1024 * 1024;
    return [align(Math.sqrt((area * pair[0]) / pair[1])), align(Math.sqrt((area * pair[1]) / pair[0]))];
}

function buildPromptPanel(node) {
    const panel = el("div", "k2-panel k2-fill");

    const posArea = document.createElement("textarea");
    posArea.className = "k2-textarea pos";
    posArea.placeholder = "正面提示词：想画什么就写在这里，支持中文";
    const negArea = document.createElement("textarea");
    negArea.className = "k2-textarea neg";
    negArea.placeholder = "负面提示词：留空则不启用（Krea2 蒸馏模型 CFG=1 不读负面）";

    panel.append(posArea, negArea);

    const resRow = el("div", "k2-group");
    const resLabel = el("span", "k2-label", "分辨率");
    const resSelect = document.createElement("select");
    resSelect.className = "k2-select";
    const ratioLabel = el("span", "k2-label", "宽高比");
    const ratioSelect = document.createElement("select");
    ratioSelect.className = "k2-select";
    resRow.append(resLabel, resSelect, ratioLabel, ratioSelect);
    panel.append(resRow);

    const sizeRow = el("div", "k2-group");
    const wLabel = el("span", "k2-label", "宽度");
    const wInput = document.createElement("input");
    wInput.className = "k2-num";
    wInput.type = "number";
    wInput.step = "8";
    wInput.min = "64";
    const hLabel = el("span", "k2-label", "高度");
    const hInput = document.createElement("input");
    hInput.className = "k2-num";
    hInput.type = "number";
    hInput.step = "8";
    hInput.min = "64";
    sizeRow.append(wLabel, wInput, hLabel, hInput);
    panel.append(sizeRow);

    const tailRow = el("div", "k2-group k2-tail");
    const multLabel = el("span", "k2-label", "倍数");
    const multInput = document.createElement("input");
    multInput.className = "k2-num";
    multInput.type = "number";
    multInput.step = "4";
    multInput.min = "8";
    multInput.max = "128";
    multInput.title = "宽高对齐倍数（默认 32；MOSS 官方实测 8 倍易崩坏，32 倍正常）";
    const batchLabel = el("span", "k2-label", "批次");
    const batchInput = document.createElement("input");
    batchInput.className = "k2-num";
    batchInput.type = "number";
    batchInput.step = "1";
    batchInput.min = "1";
    const rebLabel = el("span", "k2-label", "重平衡");
    const rebSelect = document.createElement("select");
    rebSelect.className = "k2-select";
    tailRow.append(multLabel, multInput, batchLabel, batchInput, rebLabel, rebSelect);
    panel.append(tailRow);

    const hint = el("div", "k2-hint", "");
    panel.append(hint);

    const posWidget = () => widgetOf(node, "正面提示词");
    const negWidget = () => widgetOf(node, "负面提示词");
    const resWidget = () => widgetOf(node, "分辨率");
    const ratioWidget = () => widgetOf(node, "宽高比");
    const wWidget = () => widgetOf(node, "宽度");
    const hWidget = () => widgetOf(node, "高度");
    const batchWidget = () => widgetOf(node, "批次");
    const rebWidget = () => widgetOf(node, "条件重平衡");
    const multWidget = () => widgetOf(node, "倍数");

    function refreshHint() {
        const custom = String(resWidget()?.value ?? "") === "自定义";
        const [w, h] = calcSize(
            String(resWidget()?.value ?? "1080p"),
            String(ratioWidget()?.value ?? "1:1 方形"),
            Number(wWidget()?.value ?? 1024),
            Number(hWidget()?.value ?? 1024),
            Number(multWidget()?.value ?? 32),
        );
        hint.textContent = custom
            ? `自定义输出 ${w} × ${h}`
            : `${String(resWidget()?.value ?? "")} · ${String(ratioWidget()?.value ?? "")} → ${w} × ${h}`;
        sizeRow.style.display = custom ? "" : "none";
    }

    function sync() {
        if (document.activeElement !== posArea) posArea.value = String(posWidget()?.value ?? "");
        if (document.activeElement !== negArea) negArea.value = String(negWidget()?.value ?? "");
        fillSelect(resSelect, comboValues(resWidget()), String(resWidget()?.value ?? ""), "");
        fillSelect(ratioSelect, comboValues(ratioWidget()), String(ratioWidget()?.value ?? ""), "");
        fillSelect(rebSelect, comboValues(rebWidget()), String(rebWidget()?.value ?? ""), "");
        if (document.activeElement !== wInput) wInput.value = String(wWidget()?.value ?? 1024);
        if (document.activeElement !== hInput) hInput.value = String(hWidget()?.value ?? 1024);
        if (document.activeElement !== batchInput) batchInput.value = String(batchWidget()?.value ?? 1);
        if (document.activeElement !== multInput) multInput.value = String(multWidget()?.value ?? 32);
        refreshHint();
    }

    // 最小高度：面板被拉高时，多出来的空间全部给正面提示词框
    function panelHeight() {
        return String(resWidget()?.value ?? "") === "自定义" ? 320 : 292;
    }

    for (const target of [posArea, negArea, resSelect, ratioSelect, wInput, hInput, multInput, batchInput, rebSelect]) {
        target.addEventListener("pointerdown", (event) => event.stopPropagation());
    }

    let timer = null;
    const flush = () => {
        timer = null;
        setWidgetValue(node, "正面提示词", posArea.value);
        setWidgetValue(node, "负面提示词", negArea.value);
    };
    const schedule = () => {
        if (timer) clearTimeout(timer);
        timer = setTimeout(flush, 400);
    };
    posArea.addEventListener("input", schedule);
    negArea.addEventListener("input", schedule);
    posArea.addEventListener("blur", () => { if (timer) { clearTimeout(timer); flush(); } });
    negArea.addEventListener("blur", () => { if (timer) { clearTimeout(timer); flush(); } });

    resSelect.addEventListener("change", () => {
        setWidgetValue(node, "分辨率", resSelect.value);
        refreshHint();
        fitNode(node, panelHeight());
        refreshLayout(node);
    });
    ratioSelect.addEventListener("change", () => {
        setWidgetValue(node, "宽高比", ratioSelect.value);
        refreshHint();
    });
    rebSelect.addEventListener("change", () => setWidgetValue(node, "条件重平衡", rebSelect.value));
    multInput.addEventListener("change", () => {
        const raw = Number(multInput.value);
        const value = Number.isFinite(raw) ? Math.min(128, Math.max(8, Math.round(raw / 4) * 4)) : 32;
        multInput.value = String(value);
        setWidgetValue(node, "倍数", value);
        refreshHint();
    });
    for (const [input, name] of [[wInput, "宽度"], [hInput, "高度"], [batchInput, "批次"]]) {
        input.addEventListener("change", () => {
            const value = Number(input.value);
            if (!Number.isFinite(value)) {
                sync();
                return;
            }
            setWidgetValue(node, name, Math.round(value));
            refreshHint();
        });
    }

    return { panel, sync, panelHeight };
}

function installPrompt(nodeType, nodeData) {
    if (nodeData?.name !== PROMPT_CLASS) return;
    if (nodeType.prototype.__k2PromptInstalled) return;
    nodeType.prototype.__k2PromptInstalled = true;

    const hiddenNames = ["正面提示词", "负面提示词", "分辨率", "宽高比", "宽度", "高度", "批次", "条件重平衡", "倍数"];
    autoHideWidgets(nodeType, hiddenNames);

    const setup = (node) => {
        if (!node || node.__k2PromptSetup || typeof node.addDOMWidget !== "function") return;
        const missing = hiddenNames.filter((name) => name !== "倍数" && !widgetOf(node, name));
        if (missing.length) {
            node.__k2PromptSetup = true;
            console.warn(`[AICG3D-Image] 提示词面板已跳过：缺少控件 ${missing.join("、")}`);
            return;
        }

        let built;
        try {
            built = buildPromptPanel(node);
        } catch (error) {
            console.error("[AICG3D-Image] 提示词面板构建失败", error);
            return;
        }

        let domWidget = null;
        try {
            domWidget = node.addDOMWidget("k2_prompt_panel", "k2_prompt_panel", built.panel, {
                serialize: false,
                getMinHeight: () => built.panelHeight(),
            });
        } catch (error) {
            console.error("[AICG3D-Image] 提示词面板挂载失败", error);
        }
        if (!domWidget) return;

        domWidget.serialize = false;
        domWidget.computeLayoutSize = () => ({
            minHeight: built.panelHeight(), maxHeight: undefined, minWidth: 0,
        });

        for (const name of hiddenNames) hideWidget(widgetOf(node, name));
        refreshLayout(node);
        domWidget.hidden = false;
        domWidget.type = "k2_prompt_panel";

        node.__k2PromptSetup = true;
        node.__k2PromptPanel = built.panel;
        node.__k2PromptSync = built.sync;
        built.sync();

        for (const delay of [0, 300, 1200]) {
            setTimeout(() => {
                try {
                    if (node.__k2PromptPanel && !node.widgets?.includes(domWidget)) {
                        node.widgets.push(domWidget);
                    }
                    built.sync();
                    fitNode(node, built.panelHeight());
                } catch (error) {
                    console.error("[AICG3D-Image]", error);
                }
            }, delay);
        }
    };

    const chain = (name, after) => {
        const original = nodeType.prototype[name];
        nodeType.prototype[name] = function (...args) {
            const result = original?.apply(this, args);
            try { after(this, args); } catch (error) { console.error("[AICG3D-Image]", error); }
            return result;
        };
    };

    chain("onNodeCreated", (node) => setup(node));
    chain("onAdded", (node) => setup(node));
    chain("onConfigure", (node) => {
        setup(node);
        for (const delay of [0, 200, 800]) {
            setTimeout(() => {
                try { node.__k2PromptSync?.(); } catch (error) { console.error("[AICG3D-Image]", error); }
            }, delay);
        }
    });
}

/* ------------------ 采样器节点：辅助参数折叠区（可收起） ------------------ */

const ASSIST_NAMES = ["降噪", "添加噪声", "起始步数", "结束步数", "返回剩余噪声"];
const ASSIST_COLLAPSED = 38;   // 收起时面板高度（仅标题一行）
const ASSIST_ROW = 26;         // 展开后每行高度
const ASSIST_GAP = 5;
const ASSIST_EXPANDED = ASSIST_COLLAPSED + ASSIST_GAP + 3 * ASSIST_ROW + 2 * ASSIST_GAP;
const ASSIST_EXTRA = ASSIST_EXPANDED - ASSIST_COLLAPSED;  // 展开比收起多占的高度
const REC_H = 27;              // 顶部推荐参数提示条高度（22px 行 + 5px 间距）
const NATIVE_ROW = 24;         // 原生控件每行高度（隐藏后把节点收紧）

/* ---------------- 采样器：读取上游加载器的预设风格 → 显示推荐参数 ---------------- */

function graphLinkById(graph, id) {
    if (id == null || !graph) return null;
    try {
        if (typeof graph.getLink === "function") return graph.getLink(id);
        if (graph.links instanceof Map) return graph.links.get(id);
        if (Array.isArray(graph.links)) return graph.links.find((l) => l && l.id === id) || null;
        return graph.links?.[id] || null;
    } catch (error) {
        return null;
    }
}

function graphNodeById(graph, id) {
    if (id == null || !graph) return null;
    try {
        if (typeof graph.getNodeById === "function") return graph.getNodeById(id);
        return (graph.nodes || graph._nodes || []).find((n) => n && n.id === id) || null;
    } catch (error) {
        return null;
    }
}

/** 判断某个节点是不是加载器，并解析出它当前所属的模型档案 */
function profileOfLoaderNode(loader) {
    if (!loader) return null;
    // 1) 优先看加载器保存的预设风格
    const saved = loader.properties?.imgPreset;
    if (saved && saved !== PRESET_MANUAL) {
        const preset = findPreset(saved);
        if (preset && MODEL_PROFILES[preset.model]) return MODEL_PROFILES[preset.model];
    }
    // 2) 兜底：按主模型 / VAE 文件名匹配（旧工作流没存预设属性时）
    const unetW = widgetOf(loader, "主模型");
    const vaeW = widgetOf(loader, "VAE");
    if (!unetW && !vaeW) return null;
    const base = (value) => String(value || "").split(/[\\/]/).pop().toLowerCase();
    const unet = base(unetW?.value);
    const vae = base(vaeW?.value);
    for (const profile of Object.values(MODEL_PROFILES)) {
        const w = profile.widgets || {};
        const rawU = Array.isArray(w["主模型"]) ? w["主模型"] : [w["主模型"]];
        const rawV = Array.isArray(w["VAE"]) ? w["VAE"] : [w["VAE"]];
        if ((unet && rawU.some((u) => base(u) === unet)) || (vae && rawV.some((v) => base(v) === vae))) {
            return profile;
        }
    }
    return null;
}

/** 从采样器沿输入连线向上游逐级查找（采样器 ← 提示词与尺寸 ← 加载器），解析出模型档案 */
function upstreamModelProfile(node) {
    const seen = new Set();
    const queue = [node];
    while (queue.length) {
        const cur = queue.shift();
        if (!cur || seen.has(cur)) continue;
        seen.add(cur);
        for (const input of cur.inputs || []) {
            const link = graphLinkById(cur.graph, input?.link);
            if (!link) continue;
            const from = graphNodeById(cur.graph, link.origin_id);
            if (!from || seen.has(from)) continue;
            const profile = profileOfLoaderNode(from);
            if (profile) return profile;
            queue.push(from);
        }
    }
    return null;
}

function profileRecText(profile) {
    const rec = profile?.rec;
    if (!rec) return "";
    return [rec.steps, rec.cfg, rec.sampler, rec.scheduler].filter(Boolean).join(" · ");
}

/** 通知图里所有采样器节点刷新推荐提示（加载器切换预设时调用） */
function refreshGraphSamplerHints(graph) {
    if (!graph) return;
    const nodes = graph.nodes || graph._nodes || [];
    for (const item of nodes) {
        try {
            if (typeof item?.__k2SamplerRefreshRec === "function") item.__k2SamplerRefreshRec();
        } catch (error) { /* 忽略 */ }
    }
}

function buildAssistPanel(node) {
    const panel = el("div", "k2-panel");

    const head = el("div", "k2-fold-head");
    const title = el("span", "k2-fold-title", "辅助参数");
    const hint = el("span", "k2-fold-hint", "");
    const toggle = document.createElement("button");
    toggle.className = "k2-switch";
    toggle.type = "button";
    toggle.title = "展开 / 收起辅助参数（收起后数值依然生效）";
    toggle.append(el("span", "k2-knob"));
    head.append(title, hint, toggle);
    panel.append(head);

    // 顶部推荐参数提示条（步数 / CFG / 采样器 / 调度器），随上游加载器的预设风格自动变化
    const rec = el("div", "k2-rec is-empty");
    const recTag = el("span", "k2-rec-tag", "推荐");
    const recText = el("span", "k2-rec-text", "");
    rec.append(recTag, recText);
    panel.append(rec);

    function refreshRec() {
        const profile = upstreamModelProfile(node);
        const text = profileRecText(profile);
        if (text) {
            rec.classList.remove("is-empty");
            recTag.textContent = profile.name ? `推荐 · ${profile.name}` : "推荐";
            recText.textContent = text;
            const tip = profile.hintTitle || text;
            rec.title = tip;
            recText.title = tip;
        } else {
            rec.classList.add("is-empty");
            recTag.textContent = "推荐";
            recText.textContent = "按预设风格自动显示推荐参数";
            rec.removeAttribute("title");
            recText.removeAttribute("title");
        }
    }

    const body = el("div", "k2-fold-body");

    const mkNum = (step, min, max) => {
        const input = document.createElement("input");
        input.className = "k2-num";
        input.type = "number";
        input.step = step;
        input.min = min;
        input.max = max;
        return input;
    };
    const mkSelect = () => {
        const select = document.createElement("select");
        select.className = "k2-select";
        return select;
    };

    // 第 1 行：降噪 + 添加噪声
    const row1 = el("div", "k2-fold-row");
    const denoiseInput = mkNum("0.01", "0", "1");
    denoiseInput.title = "降噪：1.0 = 全幅生成，小于 1 = 部分重绘";
    const noiseSelect = mkSelect();
    noiseSelect.title = "添加噪声：关闭后沿用输入潜空间已有噪声";
    row1.append(el("span", "k2-label", "降噪"), denoiseInput, el("span", "k2-label", "添加噪声"), noiseSelect);

    // 第 2 行：起始步数 + 结束步数
    const row2 = el("div", "k2-fold-row");
    const startInput = mkNum("1", "0", "10000");
    startInput.title = "起始步数：从第几步开始采样（高级）";
    const endInput = mkNum("1", "0", "10000");
    endInput.title = "结束步数：到第几步结束采样（高级，默认 10000 = 走完）";
    row2.append(el("span", "k2-label", "起始步数"), startInput, el("span", "k2-label", "结束步数"), endInput);

    // 第 3 行：返回剩余噪声
    const row3 = el("div", "k2-fold-row");
    const leftoverSelect = mkSelect();
    leftoverSelect.title = "返回剩余噪声：开启则不强制完全去噪，供后续节点接力（高级）";
    row3.append(el("span", "k2-label", "返回剩余噪声"), leftoverSelect);

    body.append(row1, row2, row3);
    panel.append(body);

    let open = false;

    function paintFold() {
        body.classList.toggle("is-collapsed", !open);
        toggle.classList.toggle("on", open);
        hint.textContent = open ? "展开中 · 调完可收起" : "收起中 · 点开关展开设置";
    }

    function sync() {
        const denoiseW = widgetOf(node, "降噪");
        const noiseW = widgetOf(node, "添加噪声");
        const startW = widgetOf(node, "起始步数");
        const endW = widgetOf(node, "结束步数");
        const leftoverW = widgetOf(node, "返回剩余噪声");
        if (document.activeElement !== denoiseInput) denoiseInput.value = String(denoiseW?.value ?? 1);
        if (document.activeElement !== startInput) startInput.value = String(startW?.value ?? 0);
        if (document.activeElement !== endInput) endInput.value = String(endW?.value ?? 10000);
        fillSelect(noiseSelect, comboValues(noiseW), String(noiseW?.value ?? ""), "");
        fillSelect(leftoverSelect, comboValues(leftoverW), String(leftoverW?.value ?? ""), "");
        paintFold();
        refreshRec();
    }

    function panelHeight() {
        return REC_H + (open ? ASSIST_EXPANDED : ASSIST_COLLAPSED);
    }

    function setOpen(next, adjustHeight = true) {
        const want = !!next;
        if (open === want) return;
        open = want;
        paintFold();
        if (adjustHeight) {
            const width = node.size?.[0] || NODE_MIN_WIDTH;
            const cur = node.size?.[1] || 0;
            // 展开 / 收起只按面板高度差调整节点高度，不被旧的最小高度卡住
            node.setSize?.([width, Math.max(160, cur + (open ? ASSIST_EXTRA : -ASSIST_EXTRA))]);
        }
        refreshLayout(node);
    }

    toggle.addEventListener("click", (event) => {
        event.preventDefault();
        setOpen(!open);
    });
    denoiseInput.addEventListener("change", () => {
        const value = Number(denoiseInput.value);
        if (!Number.isFinite(value)) { sync(); return; }
        const clamped = Math.max(0, Math.min(1, value));
        setWidgetValue(node, "降噪", clamped);
        denoiseInput.value = String(clamped);
    });
    startInput.addEventListener("change", () => {
        const value = Number(startInput.value);
        if (!Number.isFinite(value)) { sync(); return; }
        setWidgetValue(node, "起始步数", Math.max(0, Math.round(value)));
    });
    endInput.addEventListener("change", () => {
        const value = Number(endInput.value);
        if (!Number.isFinite(value)) { sync(); return; }
        setWidgetValue(node, "结束步数", Math.max(0, Math.round(value)));
    });
    noiseSelect.addEventListener("change", () => setWidgetValue(node, "添加噪声", noiseSelect.value));
    leftoverSelect.addEventListener("change", () => setWidgetValue(node, "返回剩余噪声", leftoverSelect.value));

    for (const target of [denoiseInput, noiseSelect, startInput, endInput, leftoverSelect, toggle]) {
        target.addEventListener("pointerdown", (event) => event.stopPropagation());
    }

    return { panel, sync, setOpen, panelHeight, refreshRec, isOpen: () => open };
}

function installSampler(nodeType, nodeData) {
    if (nodeData?.name !== SAMPLER_CLASS) return;
    if (nodeType.prototype.__k2SamplerInstalled) return;
    nodeType.prototype.__k2SamplerInstalled = true;

    autoHideWidgets(nodeType, ASSIST_NAMES);

    const setup = (node) => {
        if (!node || node.__k2SamplerSetup || typeof node.addDOMWidget !== "function") return;
        const missing = ASSIST_NAMES.filter((name) => !widgetOf(node, name));
        if (missing.length) {
            node.__k2SamplerSetup = true;
            console.warn(`[AICG3D-Image] 采样器辅助面板已跳过：缺少控件 ${missing.join("、")}`);
            return;
        }

        let built;
        try {
            built = buildAssistPanel(node);
        } catch (error) {
            console.error("[AICG3D-Image] 采样器辅助面板构建失败", error);
            return;
        }

        let domWidget = null;
        try {
            domWidget = node.addDOMWidget("k2_sampler_panel", "k2_sampler_panel", built.panel, {
                serialize: false,
                getMinHeight: () => built.panelHeight(),
                getMaxHeight: () => built.panelHeight(),   // 禁止面板随节点拉伸而变高
            });
        } catch (error) {
            console.error("[AICG3D-Image] 采样器辅助面板挂载失败", error);
        }
        if (!domWidget) return;

        domWidget.serialize = false;
        domWidget.computeLayoutSize = () => ({
            minHeight: built.panelHeight(),
            maxHeight: built.panelHeight(),   // 面板高度固定为自身内容高度，拉大节点时不会被撑开
            minWidth: 0,
        });

        for (const name of ASSIST_NAMES) hideWidget(widgetOf(node, name));
        refreshLayout(node);
        domWidget.hidden = false;
        domWidget.type = "k2_sampler_panel";

        // 把「辅助参数」面板挪到节点最顶端（排在原生控件之前）
        try {
            const list = node.widgets;
            if (Array.isArray(list)) {
                const at = list.indexOf(domWidget);
                if (at > 0) list.splice(at, 1);
                if (at !== 0) list.unshift(domWidget);
            }
        } catch (error) { console.error("[AICG3D-Image]", error); }

        node.__k2SamplerSetup = true;
        node.__k2SamplerPanel = built.panel;
        node.__k2SamplerSync = built.sync;
        node.__k2SamplerSetOpen = built.setOpen;
        node.__k2SamplerRefreshRec = built.refreshRec;
        built.sync();

        // 定时轻量刷新推荐提示（应对连线变化 / 切换预设等）
        if (node.__k2RecTimer) clearInterval(node.__k2RecTimer);
        node.__k2RecTimer = setInterval(() => {
            try { built.refreshRec(); } catch (error) { /* 忽略 */ }
        }, 1200);

        // 收起后节点收紧：减去被隐藏的 5 个原生控件行高（只在载入旧工作流时执行一次）
        const tighten = () => {
            if (node.__k2SamplerTightened) return;
            node.__k2SamplerTightened = true;
            try {
                const shrink = NATIVE_ROW * ASSIST_NAMES.length;
                const width = node.size?.[0] || NODE_MIN_WIDTH;
                const next = Math.max(120, (node.size?.[1] || 0) - shrink + ASSIST_COLLAPSED + REC_H);
                node.setSize?.([width, next]);
            } catch (error) { console.error("[AICG3D-Image]", error); }
        };

        for (const delay of [0, 300, 1200]) {
            setTimeout(() => {
                try {
                    if (node.__k2SamplerPanel && !node.widgets?.includes(domWidget)) {
                        node.widgets.unshift(domWidget);
                    }
                    built.sync();
                } catch (error) { console.error("[AICG3D-Image]", error); }
            }, delay);
        }
        node.__k2SamplerTighten = tighten;
    };

    const chain = (name, after) => {
        const original = nodeType.prototype[name];
        nodeType.prototype[name] = function (...args) {
            const result = original?.apply(this, args);
            try { after(this, args); } catch (error) { console.error("[AICG3D-Image]", error); }
            return result;
        };
    };

    chain("onNodeCreated", (node) => setup(node));
    chain("onAdded", (node) => setup(node));
    chain("onConfigure", (node, args) => {
        setup(node);
        for (const delay of [0, 200, 800]) {
            setTimeout(() => {
                try {
                    node.__k2SamplerSync?.();
                    if (delay === 200) node.__k2SamplerTighten?.();
                } catch (error) { console.error("[AICG3D-Image]", error); }
            }, delay);
        }
    });
    chain("onRemoved", (node) => {
        try {
            if (node?.__k2RecTimer) {
                clearInterval(node.__k2RecTimer);
                node.__k2RecTimer = null;
            }
        } catch (error) { /* 忽略 */ }
    });
}

app.registerExtension({
    name: "AICG3D.Image",
    setup() {
        ensureStyle();
        console.info("[AICG3D-Image] 界面已加载：LoRA 可增删（1~9 行）+ 提示词面板");
    },
    beforeRegisterNodeDef(nodeType, nodeData) {
        installLoader(nodeType, nodeData);
        installPrompt(nodeType, nodeData);
        installSampler(nodeType, nodeData);
    },
});