# -*- coding: utf-8 -*-
"""预设模板文件夹扫描器：presets 下每个模型文件夹里的 *.json 会自动出现在前端「预设风格」文件夹里。"""
import json
from pathlib import Path

PRESETS_DIR = Path(__file__).resolve().parent / "presets"

# 固定顺序与界面标题；另外新建的文件夹会自动排在后面
FOLDER_ORDER = [
    ("Krea2", "Krea2 模板"),
    ("Qwen2.1", "Qwen 2.1 模板"),
    ("Z-Image", "Z-Image 模板"),
    ("MOSS", "MOSS 模板"),
]

MODEL_ALIASES = {
    "krea2": "KREA2",
    "krea": "KREA2",
    "qwen": "QWEN",
    "qwen2.1": "QWEN",
    "qwen 2.1": "QWEN",
    "qwen_image": "QWEN",
    "zimage": "ZIMAGE",
    "z-image": "ZIMAGE",
    "z_image": "ZIMAGE",
    "moss": "MOSS",
}

_FOLDER_MODEL = {
    "Krea2": "KREA2",
    "Qwen2.1": "QWEN",
    "Z-Image": "ZIMAGE",
    "MOSS": "MOSS",
}


def _norm_model(raw, folder_name):
    if raw:
        key = str(raw).strip().lower()
        if key in MODEL_ALIASES:
            return MODEL_ALIASES[key]
        if key.upper() in ("KREA2", "QWEN", "ZIMAGE", "MOSS"):
            return key.upper()
    return _FOLDER_MODEL.get(folder_name, "KREA2")


def _norm_loras(raw):
    result = []
    if not isinstance(raw, list):
        return result
    for slot in raw:
        if isinstance(slot, (list, tuple)) and len(slot) >= 1:
            name = str(slot[0] or "").strip()
            try:
                strength = float(slot[1]) if len(slot) > 1 else 1.0
            except Exception:
                strength = 1.0
        elif isinstance(slot, dict):
            name = str(slot.get("name") or slot.get("lora") or "").strip()
            try:
                strength = float(slot.get("strength", 1.0))
            except Exception:
                strength = 1.0
        else:
            continue
        if name:
            result.append([name, strength])
    return result


def _read_template(path, folder_name):
    try:
        data = json.loads(path.read_text(encoding="utf-8-sig"))
    except Exception as exc:
        print(f"[AICG3D-Image] 模板读取失败（已跳过）{path.name}：{exc}")
        return []
    items = data if isinstance(data, list) else [data]
    out = []
    for item in items:
        if not isinstance(item, dict):
            continue
        label = str(item.get("label") or item.get("name") or path.stem).strip()
        preset = {
            "label": label,
            "model": _norm_model(item.get("model"), folder_name),
            "loras": _norm_loras(item.get("loras")),
            "source": str(path.relative_to(PRESETS_DIR)).replace("\\", "/"),
        }
        for key in ("resolution", "multiple", "steps", "cfg", "sampler", "scheduler"):
            if key in item:
                preset[key] = item[key]
        out.append(preset)
    return out


def load_preset_folders():
    """扫描 presets/<文件夹>/*.json 并返回给前端。每次请求实时扫描，拖入新文件后可立即出现。"""
    folders = []
    seen = set()
    PRESETS_DIR.mkdir(parents=True, exist_ok=True)

    ordered = list(FOLDER_ORDER)
    try:
        for entry in sorted(PRESETS_DIR.iterdir(), key=lambda p: p.name.lower()):
            if entry.is_dir() and entry.name not in _FOLDER_MODEL and all(entry.name != n for n, _ in ordered):
                ordered.append((entry.name, f"{entry.name} 模板"))
    except Exception:
        pass

    for dirname, title in ordered:
        folder = PRESETS_DIR / dirname
        folder.mkdir(parents=True, exist_ok=True)
        seen.add(dirname)
        presets = []
        try:
            for path in sorted(folder.rglob("*.json"), key=lambda p: str(p).lower()):
                presets.extend(_read_template(path, dirname))
        except Exception as exc:
            print(f"[AICG3D-Image] 模板文件夹扫描失败 {dirname}：{exc}")
        folders.append({"name": dirname, "title": title, "presets": presets})

    return {"folders": folders, "dir": str(PRESETS_DIR)}


def register_routes():
    try:
        from aiohttp import web
        from server import PromptServer
    except Exception as exc:
        print(f"[AICG3D-Image] 预设模板路由注册跳过：{exc}")
        return
    if getattr(register_routes, "_registered", False):
        return
    register_routes._registered = True

    @PromptServer.instance.routes.get("/aicg3d-image/presets")
    async def _get_presets(request):
        return web.json_response(load_preset_folders())