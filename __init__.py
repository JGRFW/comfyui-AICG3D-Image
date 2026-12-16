# -*- coding: utf-8 -*-
"""comfyui-AICG3D-K2MJ —— Krea2-K2MJ 三节点极速出图工作台"""
from .nodes import NODE_CLASS_MAPPINGS, NODE_DISPLAY_NAME_MAPPINGS

__all__ = ["NODE_CLASS_MAPPINGS", "NODE_DISPLAY_NAME_MAPPINGS", "WEB_DIRECTORY"]
__version__ = "2.1.0"

# 前端增强脚本（LoRA 横向一行面板、分辨率自定义宽高联动）
WEB_DIRECTORY = "./web"