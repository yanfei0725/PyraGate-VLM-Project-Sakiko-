# -*- coding: utf-8 -*-
"""CFG 顺序执行（sequential CFG）——纯数据流/内存生命周期优化，不改数学。

comfy 的 `_calc_cond_batch` 在显存充足时把 cond 与 uncond 拼成 batch=2 一次前向，
使所有激活（ASP-X² 的 q/k/v 各 [2,N,3072]、SXPL 的 p_s/p_f 各 [2,N,3072]）翻倍。
720P 5s 下单分支激活就已 ~1.9GB，双分支叠加是峰值显存的主要来源。

本模块让 `_calc_cond_batch` 的显存预算判定恒为「装不下」，从而每次只跑一个 cond
（batch=1），两条分支顺序执行：
  - 总 FLOPs 不变，层数/token/分辨率/采样步数不变；
  - 每分支的计算与 batch=1 完全一致（GEMM 形状变为 [N,D] 而非 [2N,D]，数值
    差异仅来自 BLAS kernel 选择，实测对比见验证脚本）；
  - 激活峰值近似减半。

回滚：PYRAGATE_SEQ_CFG=0
"""
import os


def install_seq_cfg():
    if os.environ.get("PYRAGATE_SEQ_CFG", "1").strip().lower() in ("0", "false", "no", "off"):
        return {"installed": False, "reason": "env"}
    try:
        import comfy.model_patcher as MP
    except Exception as e:  # noqa: BLE001
        return {"installed": False, "reason": f"import: {e}"}
    cls = MP.ModelPatcher
    if getattr(cls, "_seq_cfg_installed", False):
        return {"installed": True, "already": True}
    orig = cls.get_free_memory

    def get_free_memory(self, device):
        # 让 samplers._calc_cond_batch 的 `memory_required*1.5 < free_memory` 判定失败，
        # 保持 to_batch = to_batch_temp[:1] -> 每次只算一个条件分支。
        return 0.0

    cls._orig_get_free_memory = orig
    cls.get_free_memory = get_free_memory
    cls._seq_cfg_installed = True
    return {"installed": True}
