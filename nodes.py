# -*- coding: utf-8 -*-
"""
comfyui-AICG3D-Image —— AICG3D-Image 三节点极速出图工作台

版权所有 (C) 2026 JGRFW（https://github.com/JGRFW）。
本插件全部代码（含文本条件分层调强模块）均为本插件原创实现，依据 Apache License 2.0 发布。

一条线出图：
  AICG3D-Image 加载器 ─模型包→ AICG3D-Image 提示词与尺寸 ─渲染管线→ AICG3D-Image 采样器 ─图像→ 保存图像
"""
import math
import os
import sys
from typing import List, Optional, Sequence

import torch

import comfy.samplers
import folder_paths

from nodes import (
    CLIPLoader,
    CLIPTextEncode,
    EmptyLatentImage,
    KSamplerAdvanced,
    LoraLoaderModelOnly,
    UNETLoader,
    VAEDecode,
    VAELoader,
)

# MOSS 专用模板数据（只有模型是 MOSS 时才调用）
try:
    from .moss_template import MOSS_TEMPLATE
except Exception:
    try:
        _HERE = os.path.dirname(os.path.abspath(__file__))
        if _HERE not in sys.path:
            sys.path.insert(0, _HERE)
        from moss_template import MOSS_TEMPLATE
    except Exception:
        MOSS_TEMPLATE = None

# ---------------------------------------------------------------------------
# 基础配置
# ---------------------------------------------------------------------------
NONE_LORA = "无"
LORA_SLOT_COUNT = 9
CATEGORY = "AICG3D/Image"

# 默认偏好文件（在你的机器上存在则自动选为默认值，不存在则取列表第一项）
_PREFER = {
    "unet": "Krea2\\Krea2-kreamania_v2_fp8.safetensors",
    "clip": "Krea2\\qwen3vl_4b_fp8_scaled.safetensors",
    "vae": "Wan2_1_VAE_bf16.safetensors",
    "lora": "Krea2\\loras\\krea2_10000.safetensors",
}


def _file_list(folder: str) -> List[str]:
    items = folder_paths.get_filename_list(folder)
    return list(items) if items else [""]


def _default_in(items: List[str], prefer: Optional[str]) -> str:
    if prefer and prefer in items:
        return prefer
    return items[0] if items else ""


def _lora_list() -> List[str]:
    items = folder_paths.get_filename_list("loras")
    return [NONE_LORA] + list(items)


# ---------------------------------------------------------------------------
# 文本条件分层调强（本插件原生实现）
#
# 原理：Krea2 用 Qwen3-VL 做文本编码，它吐出的条件向量是把 12 层隐状态
# 首尾相接拼起来的。靠后的几层攥着细节与质感，靠前的层管整体语义。
# 这里给 12 层各配一个增益系数，把需要的层抬一点、不需要的层压一点，
# 最后把整条条件的均方根拉回原值 —— 只改层间比例，不改整体强度。
# ---------------------------------------------------------------------------
LAYER_STACK = 12

LAYER_GAIN_PRESETS = {
    "均衡(推荐)": (1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 2.5, 5.0, 1.1, 4.0, 1.0),
    "细节增强": (0.8, 0.8, 0.9, 0.9, 1.0, 1.0, 1.2, 3.0, 6.0, 1.5, 5.0, 1.2),
    "轻微": (1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.5, 2.0, 1.0, 1.5, 1.0),
}
LAYER_GAIN_MODES = ["均衡(推荐)", "细节增强", "轻微", "关闭"]


def _rms_level(x: torch.Tensor) -> torch.Tensor:
    """逐样本求均方根：把除第 0 维以外的所有维度压平后开方，得到每个样本一个数。"""
    axes = tuple(range(1, x.dim()))
    return torch.sqrt(torch.mean(x * x, dim=axes))


def _gain_one_tensor(t: torch.Tensor, layer_gain: Sequence[float], keep_level: bool = True) -> torch.Tensor:
    """给层堆叠张量的最后一维按层乘增益，并把均方根还原到调强前的水平。"""
    if not layer_gain or len(layer_gain) <= 1:
        return t

    stack = len(layer_gain)
    width = t.shape[-1]
    if width % stack != 0:      # 不是层堆叠结构（如池化输出），原样放行
        return t

    src_dtype = t.dtype
    x = t.float()
    original_shape = x.shape
    level_before = _rms_level(x) if keep_level else None

    # 拆成 [..., 层数, 每层宽度]，逐层乘系数，再拼回去
    gain = torch.as_tensor(list(layer_gain), dtype=x.dtype, device=x.device)
    gain = gain.reshape(*([1] * (x.dim() - 2)), stack, 1)
    x = x.reshape(*original_shape[:-1], stack, width // stack) * gain
    x = x.reshape(original_shape)

    if keep_level and level_before is not None:
        level_after = _rms_level(x).clamp_min(1e-8)
        ratio = (level_before / level_after).reshape(-1, *([1] * (x.dim() - 1)))
        x = x * ratio

    return x.to(src_dtype)


def apply_layer_gain(obj, layer_gain: Optional[Sequence[float]] = None, keep_level: bool = True):
    """把分层增益套到 CONDITIONING 上。

    CONDITIONING 的形态是 [张量, 附加字典] 的列表，也兼容嵌套字典/张量；
    只有张量会变，附加字典（掩码、强度等）原样保留。
    """
    if isinstance(obj, list):
        out = []
        for entry in obj:
            is_pair = (
                isinstance(entry, (list, tuple))
                and len(entry) == 2
                and isinstance(entry[0], torch.Tensor)
                and isinstance(entry[1], dict)
            )
            if is_pair:
                out.append([_gain_one_tensor(entry[0], layer_gain, keep_level), dict(entry[1])])
            else:
                out.append(apply_layer_gain(entry, layer_gain, keep_level))
        return out
    if isinstance(obj, torch.Tensor):
        return _gain_one_tensor(obj, layer_gain, keep_level)
    if isinstance(obj, dict):
        return {k: apply_layer_gain(v, layer_gain, keep_level) for k, v in obj.items()}
    return obj


# ---------------------------------------------------------------------------
# 分辨率 / 宽高比计算（按档位总像素面积换算，对齐到 8 像素）
# ---------------------------------------------------------------------------
RESOLUTION_MODES = ["480p", "720p", "1MP", "1080p", "2K", "4K", "自定义"]
# 各档位以 16:9 为基准的总像素面积，换其它宽高比时保持面积不变
_RES_AREA = {
    "480p": 854 * 480,
    "720p": 1280 * 720,
    "1MP": 1024 * 1024,
    "1080p": 1920 * 1080,
    "2K": 2560 * 1440,
    "4K": 3840 * 2160,
}

ASPECT_MODES = ["1:1 方形", "3:4 竖版", "4:3 横版", "2:3 竖版", "3:2 横版", "9:16 竖屏", "16:9 横屏", "4:5 竖版", "5:4 横版"]
_ASPECTS = {
    "1:1 方形": (1, 1),
    "3:4 竖版": (3, 4),
    "4:3 横版": (4, 3),
    "2:3 竖版": (2, 3),
    "3:2 横版": (3, 2),
    "9:16 竖屏": (9, 16),
    "16:9 横屏": (16, 9),
    "4:5 竖版": (4, 5),
    "5:4 横版": (5, 4),
}


def _align8(v: float) -> int:
    return max(64, int(round(v / 8.0)) * 8)


def _latent_kind(model, unet_name: str, vae_name: str) -> str:
    """判断主模型需要哪种空潜空间。Flux2 架构（MOSS / Flux2 系列）必须用 128 通道 /16 下采样的专用潜空间，
    普通 EmptyLatentImage（4 通道 /8）会让 MOSS 出图出现满屏网格/菱形花屏。"""
    try:
        base = getattr(model, "model", model)
        fmt = getattr(base, "latent_format", None)
        if fmt is not None and fmt.__class__.__name__ == "Flux2":
            return "flux2"
    except Exception:
        pass
    low = f"{unet_name or ''} {vae_name or ''}".lower()
    if "moss" in low or "flux2" in low or "flux-2" in low or "flux_2" in low:
        return "flux2"
    return ""


def _empty_flux2_latent(w: int, h: int, batch: int):
    """等价于官方 EmptyFlux2LatentImage：torch.zeros([batch, 128, h//16, w//16])。"""
    import comfy.model_management as mm

    return {"samples": torch.zeros([batch, 128, h // 16, w // 16], device=mm.intermediate_device())}


def _model_family(unet_name: str, clip_type: str, vae_name: str) -> str:
    """识别模型家族；目前只有 MOSS 走专用模板，其余返回空字符串。"""
    low = f"{unet_name or ''} {vae_name or ''}".lower()
    if (clip_type or "").lower() == "moss_image" or "moss" in low:
        return "moss"
    return ""


def _moss_enhance_prompt(clip, user_prompt: str) -> str:
    """MOSS 专用模板：用同一个 CLIP 当 LLM，按官方 MOSS Prompt Enhancer 规则，
    把简短中文提示词扩写成模型训练时吃的详细英文画面描述（仅 MOSS 调用）。失败返回空串，回退原始提示词。"""
    if MOSS_TEMPLATE is None:
        return ""
    text_in = (user_prompt or "").strip()
    if not text_in:
        return ""
    try:
        tpl = MOSS_TEMPLATE
        tokens = clip.tokenize(
            text_in,
            skip_template=False,
            min_length=1,
            thinking=False,
            system_prompt=tpl["system_prompt"],
        )
        ids = clip.generate(
            tokens,
            do_sample=True,
            max_length=tpl["max_length"],
            temperature=tpl["temperature"],
            top_k=tpl["top_k"],
            top_p=tpl["top_p"],
            min_p=tpl["min_p"],
            repetition_penalty=tpl["repetition_penalty"],
            presence_penalty=tpl["presence_penalty"],
            seed=tpl["seed"],
            mtp=tpl["mtp"],
        )
        generated = clip.decode(ids)
        reasoning, sep, caption = generated.partition("</think>")
        if not sep and not reasoning.lstrip().startswith("<think>"):
            caption = generated
        caption = caption.strip()
        return caption
    except Exception as exc:
        print(f"[AICG3D-Image] MOSS 专用模板提示词扩写失败，已回退为原始提示词：{exc}")
        return ""


def _align_multiple(v: float, multiple: int = 32) -> int:
    """按「倍数」对齐（与官方 ResolutionSelector 同样的四舍五入到最近倍数）。"""
    m = max(8, int(multiple or 32))
    return max(m, int(math.floor(v / m + 0.5)) * m)


def _calc_size(resolution: str, aspect: str, custom_w: int, custom_h: int, multiple: int = 32):
    """分辨率档位 + 宽高比 → 实际宽高；选「自定义」则直接用传入的宽高。
    宽高按「倍数」对齐（默认 32；MOSS 官方 8 倍会出崩坏图，32 倍正常）。"""
    if resolution == "自定义":
        return _align_multiple(custom_w, multiple), _align_multiple(custom_h, multiple)
    a, b = _ASPECTS.get(aspect, (1, 1))
    area = float(_RES_AREA.get(resolution, 1024 * 1024))
    w = _align_multiple(math.sqrt(area * a / b), multiple)
    h = _align_multiple(math.sqrt(area * b / a), multiple)
    return w, h


# ===========================================================================
# 节点一：AICG3D-Image 加载器（主模型 + CLIP + VAE + 最多 9 路 LoRA）
# ===========================================================================
class AICG3D_Image_ModelLoader:
    @classmethod
    def INPUT_TYPES(cls):
        unets = _file_list("diffusion_models")
        clips = _file_list("text_encoders")
        vaes = _file_list("vae")
        loras = _lora_list()

        clip_types = ["krea2", "qwen_image", "moss_image", "flux", "chroma", "lumina2", "wan", "sd3", "stable_diffusion", "hunyuan_image", "flux2", "flux3", "minimax"]

        required = {
            "主模型": (unets, {"default": _default_in(unets, _PREFER["unet"]), "tooltip": "主模型（diffusion_models 目录）"}),
            "精度": (["default", "fp8_e4m3fn", "fp8_e4m3fn_fast", "fp8_e5m2"], {"default": "default", "tooltip": "权重加载精度，显存紧张可改 fp8"}),
            "文本编码器": (clips, {"default": _default_in(clips, _PREFER["clip"]), "tooltip": "CLIP 文本编码器（text_encoders 目录）"}),
            "编码器类型": (clip_types, {"default": "krea2", "tooltip": "按主模型选：Krea2=krea2，千问 2.1=qwen_image，MOSS=moss_image，Z-Image=stable_diffusion"}),
            "VAE": (vaes, {"default": _default_in(vaes, _PREFER["vae"]), "tooltip": "VAE 解码器（vae 目录）"}),
        }

        lora_prefer = _PREFER["lora"] if _PREFER["lora"] in loras else NONE_LORA
        for i in range(1, LORA_SLOT_COUNT + 1):
            required[f"LoRA_{i}"] = (
                loras,
                {
                    "default": lora_prefer if i == 1 else NONE_LORA,
                    "tooltip": f"第 {i} 路 LoRA，选「{NONE_LORA}」表示这一路不用",
                },
            )
            required[f"LoRA_{i}_强度"] = (
                "FLOAT",
                {"default": 1.0, "min": -100.0, "max": 100.0, "step": 0.01, "tooltip": f"第 {i} 路 LoRA 模型强度"},
            )
            required[f"LoRA_{i}_启用"] = (
                "BOOLEAN",
                {"default": False, "tooltip": f"第 {i} 路 LoRA 启用开关：打开才加载，关闭则完全跳过"},
            )

        return {"required": required}

    RETURN_TYPES = ("AICG3D_IMAGE_MODEL",)
    RETURN_NAMES = ("模型包",)
    FUNCTION = "load"
    CATEGORY = CATEGORY
    DESCRIPTION = "AICG3D-Image 一体化模型加载：主模型 + 文本编码器 + VAE + 最多 9 路 LoRA（每路选择/强度/开关一行），一条线输出模型包。"

    def load(self, 主模型, 精度, 文本编码器, 编码器类型, VAE, **kwargs):
        model = UNETLoader().load_unet(主模型, 精度)[0]
        clip = CLIPLoader().load_clip(文本编码器, type=编码器类型, device="default")[0]
        vae = VAELoader().load_vae(VAE)[0]

        # 按槽位顺序依次挂载 LoRA：开关打开且选了具体文件才加载
        loader = LoraLoaderModelOnly()
        for i in range(1, LORA_SLOT_COUNT + 1):
            if not kwargs.get(f"LoRA_{i}_启用", False):
                continue
            lora_name = kwargs.get(f"LoRA_{i}", NONE_LORA)
            strength = kwargs.get(f"LoRA_{i}_强度", 1.0)
            if lora_name == NONE_LORA or lora_name == "" or strength == 0.0:
                continue
            model = loader.load_lora_model_only(model, lora_name, strength)[0]

        return ({"model": model, "clip": clip, "vae": vae,
                 "latent_kind": _latent_kind(model, 主模型, VAE),
                 "model_family": _model_family(主模型, 编码器类型, VAE)},)


# ===========================================================================
# 节点二：AICG3D-Image 提示词与尺寸（提示词编码 + 分辨率/宽高比 + 空潜空间）
# ===========================================================================
class AICG3D_Image_Prompt:
    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "模型包": ("AICG3D_IMAGE_MODEL", {"tooltip": "来自「AICG3D-Image 加载器」的模型包"}),
                "正面提示词": (
                    "STRING",
                    {"multiline": True, "default": "", "tooltip": "想画什么就写什么，支持中文"},
                ),
                "负面提示词": (
                    "STRING",
                    {"multiline": True, "default": "", "tooltip": "留空则自动按空提示词编码（Krea2 / Qwen 等 CFG=1 的模型不读负面）"},
                ),
                "分辨率": (RESOLUTION_MODES, {"default": "1080p", "tooltip": "出图档位；选「自定义」才会显示下面的宽度/高度"}),
                "宽高比": (ASPECT_MODES, {"default": "1:1 方形", "tooltip": "按档位总面积自动换算实际宽高"}),
                "宽度": ("INT", {"default": 1024, "min": 64, "max": 16384, "step": 8, "tooltip": "分辨率选「自定义」时生效"}),
                "高度": ("INT", {"default": 1024, "min": 64, "max": 16384, "step": 8, "tooltip": "分辨率选「自定义」时生效"}),
                "批次": ("INT", {"default": 1, "min": 1, "max": 64, "tooltip": "一次生成的张数"}),
                "条件重平衡": (
                    LAYER_GAIN_MODES,
                    {"default": "均衡(推荐)", "tooltip": "对文本条件做 12 层分层调强，恢复细节与提示词服从度；「关闭」则直出原始编码"},
                ),
                "倍数": (
                    "INT",
                    {
                        "default": 32,
                        "min": 8,
                        "max": 128,
                        "step": 4,
                        "tooltip": "输出宽高对齐到该倍数（像素）。默认 32；MOSS 官方实测 8 倍易花屏/畸形，建议保持 32。",
                    },
                ),
            }
        }

    RETURN_TYPES = ("AICG3D_IMAGE_PIPE",)
    RETURN_NAMES = ("渲染管线",)
    FUNCTION = "run"
    CATEGORY = CATEGORY
    DESCRIPTION = "AICG3D-Image 提示词与尺寸：文本编码 + 分层调强 + 分辨率（480p~4K，可自定义宽高）+ 空潜空间，一条线输出渲染管线。"

    def run(self, 模型包, 正面提示词, 负面提示词, 分辨率, 宽高比, 宽度, 高度, 批次, 条件重平衡, 倍数=32):
        clip = 模型包["clip"]
        model_family = 模型包.get("model_family", "")

        # MOSS 专用模板：只在使用 MOSS 时启用（官方 MOSS Prompt Enhancer 扩写 + 跳过 Krea2 用的分层调强）
        positive_text = 正面提示词
        if model_family == "moss":
            enhanced = _moss_enhance_prompt(clip, 正面提示词)
            if enhanced:
                print(f"[AICG3D-Image] MOSS 专用模板：提示词已按官方规则扩写（{len(正面提示词 or '')} → {len(enhanced)} 字）")
                positive_text = enhanced
            else:
                print("[AICG3D-Image] MOSS 专用模板：未启用提示词扩写，使用原始提示词")

        # 正面条件：编码；MOSS 不套 Krea2 的分层调强
        positive = CLIPTextEncode().encode(clip, positive_text)[0]
        if 条件重平衡 != "关闭" and model_family != "moss":
            positive = apply_layer_gain(
                positive, LAYER_GAIN_PRESETS[条件重平衡], keep_level=True
            )

        # 负面条件：留空时按「空提示词」正常编码（不能用全零张量：MOSS/Flux2 的 CFG 会读负面条件，
        # 全零条件属于分布外输入，会让出图出现满屏网格/菱形杂纹）
        if 负面提示词 is not None and 负面提示词.strip() != "":
            negative = CLIPTextEncode().encode(clip, 负面提示词)[0]
        else:
            negative = CLIPTextEncode().encode(clip, "")[0]

        # 分辨率换算 + 空潜空间（宽高按节点「倍数」对齐，默认 32）
        align_m = max(8, int(倍数 or 32))
        w, h = _calc_size(分辨率, 宽高比, 宽度, 高度, align_m)
        if 模型包.get("latent_kind") == "flux2":
            # Flux2 / MOSS 潜空间要求宽高能被 16 整除（h//16, w//16），对齐步长同时满足「倍数」与 16
            flex_m = max(16, int(math.ceil(align_m / 16.0)) * 16)
            w = max(flex_m, int(math.floor(w / flex_m + 0.5)) * flex_m)
            h = max(flex_m, int(math.floor(h / flex_m + 0.5)) * flex_m)
            if model_family == "moss" and MOSS_TEMPLATE is not None:
                # max_pixels 为 0 表示不封顶：完全按节点所选分辨率出图（1080p / 2K / 4K 都按实际尺寸输出）
                max_px = float(MOSS_TEMPLATE.get("max_pixels") or 0)
                if max_px > 0 and w * h > max_px:
                    scale = math.sqrt(max_px / float(w * h))
                    w = max(flex_m, int(math.floor(w * scale / flex_m + 0.5)) * flex_m)
                    h = max(flex_m, int(math.floor(h * scale / flex_m + 0.5)) * flex_m)
                    print(f"[AICG3D-Image] MOSS 专用模板：分辨率超出上限，已等比缩至 {w}×{h}")
            latent = _empty_flux2_latent(w, h, 批次)
        else:
            latent = EmptyLatentImage().generate(w, h, 批次)[0]

        pipe = {
            "model": 模型包["model"],
            "vae": 模型包["vae"],
            "positive": positive,
            "negative": negative,
            "latent": latent,
            "width": w,
            "height": h,
        }
        return (pipe,)


# ---------------------------------------------------------------------------
# VOSR2 超分放大（运行时从全局节点注册表调用 AICG3D-VOSR2 插件，关闭状态零开销）
# 参数与《22.AICG3D-VOSR2-最强图片视频超分极速流》图像分支完全一致（speed 档）
# ---------------------------------------------------------------------------
_VOSR2_REQUIRED = ("AICG3D_VOSR2Loader", "AICG3D_VOSR2Settings", "AICG3D_VOSR2Image")
_VOSR2_MODEL_CACHE = {"model": None}


def _vosr2_upscale(images, scale: int, seed: int):
    import nodes as core_nodes

    mapping = core_nodes.NODE_CLASS_MAPPINGS
    missing = [k for k in _VOSR2_REQUIRED if k not in mapping]
    if missing:
        raise RuntimeError(
            "「超分放大」需要 AICG3D-VOSR2 插件，未在 custom_nodes 中检测到。"
            "请安装 AICG3D-VOSR2，或把「超分放大」设为「关闭」。缺失节点：" + "、".join(missing)
        )

    # 模型全局缓存：只在首次开启（或缓存失效）时加载，避免每次出图重复读盘
    if _VOSR2_MODEL_CACHE["model"] is None:
        _VOSR2_MODEL_CACHE["model"] = mapping["AICG3D_VOSR2Loader"]().load(
            "VOSR2", "auto", "auto", False, False
        )[0]

    settings = mapping["AICG3D_VOSR2Settings"]().make(
        quality_profile="speed",
        tile_strategy="auto",
        tile_size=512,
        tile_overlap=32,
        vae_tile_size=1024,
        vae_tile_overlap=32,
        image_batch=1,
        frame_batch=2,
        dino_batch=2,
        temporal_cache=False,
        cache_threshold=0.003,
        cache_refresh=4,
        memory_policy="auto",
        color_alignment="wavelet",
    )[0]

    try:
        return mapping["AICG3D_VOSR2Image"]().upscale(
            _VOSR2_MODEL_CACHE["model"], images, scale, seed, settings=settings
        )[0]
    except Exception:
        # 超分失败（例如显存被回收）时清掉缓存，下次重新加载，不再复用坏模型
        _VOSR2_MODEL_CACHE["model"] = None
        raise


# ---------------------------------------------------------------------------
# 采样预览（实时看采样过程）
# 优先用 vae_approx 里的 TAESD 小解码器（清晰、极快）；没有就用潜空间 RGB 投影；
# 两者都不可用时返回 None，此时仍会正常出图，只是没有画面预览。
# ---------------------------------------------------------------------------
PREVIEW_MIN_INTERVAL = 0.25  # 秒，两次预览之间的最小间隔，避免拖慢采样


def _build_previewer(model):
    try:
        import latent_preview as lp
    except Exception:
        return None

    latent_format = getattr(getattr(model, "model", None), "latent_format", None)
    device = getattr(model, "load_device", "cpu")

    # 首选 TAESD：真彩色小图，解码成本极低
    try:
        name = getattr(latent_format, "taesd_decoder_name", None) if latent_format else None
        if name:
            candidate = next(
                (fn for fn in folder_paths.get_filename_list("vae_approx") if fn.startswith(name)),
                "",
            )
            path = folder_paths.get_full_path("vae_approx", candidate) if candidate else None
            if path:
                taesd = lp.TAESD(None, path, latent_channels=latent_format.latent_channels).to(device)
                return lp.TAESDPreviewerImpl(taesd)
    except Exception as error:
        print(f"[AICG3D-Image] TAESD 预览器不可用，改用潜空间投影：{error}")

    # 退路：用潜空间 RGB 投影系数直接上色（标准 auto 预览的做法）
    try:
        if latent_format is not None and getattr(latent_format, "latent_rgb_factors", None) is not None:
            return lp.Latent2RGBPreviewer(
                latent_format.latent_rgb_factors,
                getattr(latent_format, "latent_rgb_factors_bias", None),
                getattr(latent_format, "latent_rgb_factors_reshape", None),
            )
    except Exception as error:
        print(f"[AICG3D-Image] 潜空间预览器不可用：{error}")

    return None


def _make_preview_callback(model, steps):
    """构造带画面预览的采样回调：进度条照常走，同时把当前预测图推给前端。"""
    import time

    import comfy.utils

    previewer = _build_previewer(model)
    pbar = comfy.utils.ProgressBar(steps)
    last_time = [0.0]

    def callback(step, x0, x, total_steps):
        preview_bytes = None
        if previewer is not None:
            now = time.time()
            # 最后一步一定刷新，中间按时间节流
            if now - last_time[0] >= PREVIEW_MIN_INTERVAL or step + 1 >= total_steps:
                last_time[0] = now
                try:
                    latents = x0.tensors[0] if getattr(x0, "is_nested", False) else x0
                    preview_bytes = previewer.decode_latent_to_preview_image("JPEG", latents)
                except Exception:
                    preview_bytes = None
        pbar.update_absolute(step + 1, total_steps, preview_bytes)

    return callback


def _sample_with_preview(model, seed, steps, cfg, sampler_name, scheduler, positive, negative, latent,
                         denoise, disable_noise, start_step, last_step, force_full_denoise):
    """与 ComfyUI 官方 common_ksampler 等价，唯一区别是带上了预览回调。"""
    import comfy.sample
    import comfy.utils

    latent_image = latent["samples"]
    latent_image = comfy.sample.fix_empty_latent_channels(
        model,
        latent_image,
        latent.get("downscale_ratio_spacial", None),
        latent.get("downscale_ratio_temporal", None),
    )

    if disable_noise:
        noise = comfy.sample.prepare_empty_noise(latent_image)
    else:
        batch_inds = latent["batch_index"] if "batch_index" in latent else None
        noise = comfy.sample.prepare_noise(latent_image, seed, batch_inds)

    noise_mask = latent.get("noise_mask", None)

    samples = comfy.sample.sample(
        model, noise, steps, cfg, sampler_name, scheduler, positive, negative, latent_image,
        denoise=denoise,
        disable_noise=disable_noise,
        start_step=start_step,
        last_step=last_step,
        force_full_denoise=force_full_denoise,
        noise_mask=noise_mask,
        callback=_make_preview_callback(model, steps),
        disable_pbar=not comfy.utils.PROGRESS_BAR_ENABLED,
        seed=seed,
    )

    out = latent.copy()
    out.pop("downscale_ratio_spacial", None)
    out.pop("downscale_ratio_temporal", None)
    out["samples"] = samples
    return out


# ===========================================================================
# 节点三：AICG3D-Image 采样器（全部高级采样参数 + 采样预览 + VOSR2 超分放大）+ VAE 解码
# ===========================================================================
class AICG3D_Image_Sampler:
    @classmethod
    def INPUT_TYPES(cls):
        samplers = list(comfy.samplers.KSampler.SAMPLERS)
        schedulers = list(comfy.samplers.KSampler.SCHEDULERS)
        if "heunpp2" in samplers:
            default_sampler = "heunpp2"
        elif samplers:
            default_sampler = samplers[0]
        else:
            default_sampler = "euler"

        return {
            "required": {
                "渲染管线": ("AICG3D_IMAGE_PIPE", {"tooltip": "来自「AICG3D-Image 提示词与尺寸」的渲染管线"}),
                "随机种": (
                    "INT",
                    {"default": 0, "min": 0, "max": 0xFFFFFFFFFFFFFFFF, "control_after_generate": True, "tooltip": "随机种子"},
                ),
                "步数": ("INT", {"default": 10, "min": 1, "max": 10000, "tooltip": "Krea2 蒸馏模型 8~10 步即可"}),
                "CFG": ("FLOAT", {"default": 1.0, "min": 0.0, "max": 100.0, "step": 0.1, "round": 0.01, "tooltip": "蒸馏模型保持 1 即可"}),
                "采样器": (samplers, {"default": default_sampler, "tooltip": "采样算法"}),
                "调度器": (schedulers, {"default": "simple", "tooltip": "噪声调度"}),
                "降噪": ("FLOAT", {"default": 1.0, "min": 0.0, "max": 1.0, "step": 0.01, "tooltip": "1.0 = 全幅生成"}),
                "添加噪声": (["开启", "关闭"], {"default": "开启", "tooltip": "关闭后沿用输入潜空间已有噪声"}),
                "起始步数": ("INT", {"default": 0, "min": 0, "max": 10000, "tooltip": "从第几步开始采样（高级）"}),
                "结束步数": ("INT", {"default": 10000, "min": 0, "max": 10000, "tooltip": "到第几步结束采样（高级）"}),
                "返回剩余噪声": (["关闭", "开启"], {"default": "关闭", "tooltip": "开启则不强制完全去噪，供后续节点接力（高级）"}),
                "超分放大": (
                    ["关闭", "开启"],
                    {"default": "关闭", "tooltip": "开启后调用 AICG3D-VOSR2 对成图做超分高清放大；关闭则按原尺寸输出"},
                ),
                "超分倍数": (
                    "INT",
                    {"default": 2, "min": 1, "max": 4, "step": 1, "tooltip": "VOSR2 放大倍数：2 = 面积 4 倍，4 = 面积 16 倍；1 = 只修复不放大"},
                ),
                "采样预览": (
                    ["关闭", "开启"],
                    {"default": "关闭", "tooltip": "开启后在节点上实时显示每一步采样的画面，便于观察构图成型过程"},
                ),
            }
        }

    RETURN_TYPES = ("IMAGE",)
    RETURN_NAMES = ("图像",)
    FUNCTION = "run"
    CATEGORY = CATEGORY
    DESCRIPTION = "AICG3D-Image 采样器：种子/步数/CFG/采样器/调度器/降噪 + 全部高级采样参数，内部完成采样与 VAE 解码；可开采样预览实时看过程，可开 VOSR2 超分放大直出高清大图。"

    def run(self, 渲染管线, 随机种, 步数, CFG, 采样器, 调度器, 降噪, 添加噪声, 起始步数, 结束步数, 返回剩余噪声, 超分放大, 超分倍数, 采样预览):
        add_noise = "enable" if 添加噪声 == "开启" else "disable"
        leftover = "enable" if 返回剩余噪声 == "开启" else "disable"

        if 采样预览 == "开启":
            # 预览模式：走带回调的采样路径，每一步把画面推给前端
            latent = _sample_with_preview(
                渲染管线["model"],
                随机种,
                步数,
                CFG,
                采样器,
                调度器,
                渲染管线["positive"],
                渲染管线["negative"],
                渲染管线["latent"],
                denoise=降噪,
                disable_noise=(添加噪声 == "关闭"),
                start_step=起始步数,
                last_step=结束步数,
                force_full_denoise=(返回剩余噪声 == "关闭"),
            )
        else:
            latent = KSamplerAdvanced().sample(
                渲染管线["model"],
                add_noise,
                随机种,
                步数,
                CFG,
                采样器,
                调度器,
                渲染管线["positive"],
                渲染管线["negative"],
                渲染管线["latent"],
                起始步数,
                结束步数,
                leftover,
                denoise=降噪,
            )[0]

        images = VAEDecode().decode(渲染管线["vae"], latent)[0]

        # 超分放大：开启才走 VOSR2（speed 档），关闭则原尺寸直出
        if 超分放大 == "开启":
            images = _vosr2_upscale(images, 超分倍数, 随机种)

        return (images,)


# ---------------------------------------------------------------------------
# 注册表
# ---------------------------------------------------------------------------
NODE_CLASS_MAPPINGS = {
    "AICG3D_Image_ModelLoader": AICG3D_Image_ModelLoader,
    "AICG3D_Image_Prompt": AICG3D_Image_Prompt,
    "AICG3D_Image_Sampler": AICG3D_Image_Sampler,
}

NODE_DISPLAY_NAME_MAPPINGS = {
    "AICG3D_Image_ModelLoader": "AICG3D-Image 加载器",
    "AICG3D_Image_Prompt": "AICG3D-Image 提示词与尺寸",
    "AICG3D_Image_Sampler": "AICG3D-Image 采样器",
}
