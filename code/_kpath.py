"""跨平台 K 盘根路径解析: Windows -> 'K:', Linux -> '<K_ROOT>' (PYRA_K_ROOT 可覆盖)."""
import os

def kroot():
    return os.environ.get("PYRA_K_ROOT", "K:" if os.name == "nt" else "<K_ROOT>")

def kpath(rel):
    """rel 以 'ai/...' 或 'ComfyUI-rocm/...' 形式传入, 返回当前系统的绝对路径."""
    return kroot() + "/" + rel.replace("\\", "/").lstrip("/")
