# -*- coding: utf-8 -*-
"""comfyui-AICG3D-Image —— AICG3D-Image 三节点极速出图工作台"""
from .nodes import NODE_CLASS_MAPPINGS, NODE_DISPLAY_NAME_MAPPINGS

__all__ = ["NODE_CLASS_MAPPINGS", "NODE_DISPLAY_NAME_MAPPINGS", "WEB_DIRECTORY"]
__version__ = "3.3.9"

# 前端增强脚本（LoRA 横向一行面板、分辨率自定义宽高联动）
WEB_DIRECTORY = "./web"

